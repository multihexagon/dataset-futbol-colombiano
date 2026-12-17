"""¿Las alineaciones de la Dimayor le suman algo al Elo base?

Entrada: raw_dimayor/{alineaciones,eventos}.csv (2024-2026), data/partidos_dimayor.csv,
data/elo_predicciones.csv (probabilidades del Elo base, ya fijas, sin fuga).

Variables por equipo y partido. Todas usan solo partidos ANTERIORES, salvo el once titular del
propio partido, que se publica ~1 hora antes del pitazo (información disponible antes del partido):
  continuidad    titulares que repiten respecto al once del partido de liga anterior (0-11)
  regularidad    promedio, sobre los 11 titulares, de la fracción de minutos que jugaron en los
                 últimos 8 partidos del equipo (0-1)
  bajas          de los 11 jugadores con más minutos en esos 8 partidos, cuántos NO son titulares
  nuevos         titulares con 0 minutos con el equipo en esos 8 partidos (fichajes, juveniles)
  arquero_sup    1 si el arquero titular no es el que más minutos tenía en esos 8 partidos
  rapm           suma de las calificaciones de los 11 titulares en un "plus-minus" con ridge:
                 regresión de la diferencia de gol del partido (menos la que ya explica el Elo)
                 sobre los minutos de cada jugador (+ local, - visitante). Se reajusta cada semana
                 solo con partidos anteriores.
Al modelo entran como diferencia local - visitante.

Modelo: logística multinomial (scikit-learn) con las dos log-razones del Elo base
(ln pL/pE, ln pV/pE) más las variables de alineación. Para que la comparación sea justa,
también se ajusta la misma logística solo con el Elo ("Elo recalibrado").
Entrenamiento: fase regular, ambos equipos con 8+ partidos previos en la Dimayor 2024+, antes del
01/07/2025. Prueba: los mismos 575 partidos de code/comparar_cuaderno.py.
Uso: python3 code/alineaciones.py   (necesita pandas, numpy, scikit-learn)
"""
from __future__ import annotations

import math
import sys
import warnings
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from scipy import sparse
from scipy.optimize import minimize

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
DATA, RAW = ROOT / "data", ROOT / "raw_dimayor"
sys.path.insert(0, str(Path(__file__).resolve().parent))
CORTE = "2025-07-01"
N_HIST = 8
CLASES = ["V", "E", "L"]  # visitante, empate, local (orden de elo_predicciones: p_visitante, p_empate, p_local)


# ------------------------------------------------------------------ partidos y probabilidades Elo
def cargar_partidos():
    d = pd.read_csv(DATA / "partidos_dimayor.csv", dtype={"match_api_id": str})
    raw = pd.read_csv(RAW / "partidos.csv", dtype={"match_api_id": str})[["match_api_id", "hora"]]
    d = d.merge(raw, on="match_api_id", how="left")
    d["hora"] = d["hora"].fillna("00:00")
    e = pd.read_csv(DATA / "elo_predicciones.csv")
    p = pd.read_csv(DATA / "partidos.csv", dtype={"match_api_id": str})
    # 2025+: partidos.csv trae match_api_id. 2024: cruzar con RSSSF por torneo+equipos+fecha cercana.
    id_por_api = dict(zip(p.match_api_id.dropna(), p.id_partido[p.match_api_id.notna()]))
    e_idx = e.set_index("id_partido")
    rs = e[e.id_partido.str.startswith("R")].copy()
    rs["f"] = pd.to_datetime(rs.fecha)
    grupos = {k: g for k, g in rs.groupby(["torneo", "local_id", "visitante_id"])}
    ids = []
    for r in d.itertuples():
        if r.match_api_id in id_por_api:
            ids.append(id_por_api[r.match_api_id]); continue
        g = grupos.get((r.torneo, r.local_id, r.visitante_id))
        if g is None:
            ids.append(None); continue
        dif = (g.f - pd.Timestamp(r.fecha)).abs()
        ids.append(g.id_partido.iloc[int(dif.argmin())] if dif.min() <= pd.Timedelta(days=4) else None)
    d["id_partido_elo"] = ids
    d = d.merge(e_idx[["p_local", "p_empate", "p_visitante", "dif_elo_con_localia"]],
                left_on="id_partido_elo", right_index=True, how="left")
    return d.sort_values(["fecha", "hora", "match_api_id"]).reset_index(drop=True)


# ------------------------------------------------------------------ minutos por jugador y partido
def minutos(alin, ev):
    """dict match -> lado -> {person_id: minutos}; titulares salen al cambio/expulsión, si no 90."""
    salida, entrada = {}, {}
    for r in ev.itertuples():
        m = min(int(r.minuto), 90) if not pd.isna(r.minuto) else 90
        if r.tipo == "SUBSTITUTION":
            if not pd.isna(r.sale_person_id):
                salida[(r.match_api_id, int(r.sale_person_id))] = m
            if not pd.isna(r.entra_person_id):
                entrada[(r.match_api_id, int(r.entra_person_id))] = m
        elif r.tipo in ("RED", "SECOND_YELLOW", "EXPULSION") and not pd.isna(r.entra_person_id):
            k = (r.match_api_id, int(r.entra_person_id))
            salida[k] = min(salida.get(k, 90), m)
    out = defaultdict(lambda: defaultdict(dict))
    for r in alin.itertuples():
        k = (r.match_api_id, int(r.person_id))
        if r.titular:
            mins = salida.get(k, 90)
        elif k in entrada:
            mins = max(salida.get(k, 90) - entrada[k], 1)
        else:
            continue
        out[r.match_api_id][r.lado][int(r.person_id)] = mins
    return out


# ------------------------------------------------------------------ variables de alineación
def variables(partidos, alin, mins):
    xi = {(m, lado): set(g.person_id.astype(int)) for (m, lado), g in alin[alin.titular].groupby(["match_api_id", "lado"])}
    arq = {(m, lado): int(g.person_id.iloc[0]) for (m, lado), g in alin[alin.titular & alin.es_arquero].groupby(["match_api_id", "lado"])}
    gk_set = set(alin[alin.es_arquero].person_id.astype(int))
    hist = defaultdict(lambda: deque(maxlen=N_HIST))  # equipo -> [(xi, {pid: min})]
    filas = []
    for r in partidos.itertuples():
        m = int(r.match_api_id)
        fila = {"match_api_id": r.match_api_id}
        for lado, eq in (("home", r.local_id), ("away", r.visitante_id)):
            s = xi.get((m, lado))
            h = hist[eq]
            fila[f"n_hist_{lado}"] = len(h)
            if s is None or not h:
                for c in ("continuidad", "regularidad", "bajas", "nuevos", "arquero_sup"):
                    fila[f"{c}_{lado}"] = np.nan
            else:
                tot = defaultdict(int)
                for _, mm in h:
                    for pid, v in mm.items():
                        tot[pid] += v
                denom = 90 * len(h)
                core = set(sorted(tot, key=lambda p: -tot[p])[:11])
                gk_hab = max((p for p in tot if p in gk_set), key=lambda p: tot[p], default=None)
                fila[f"continuidad_{lado}"] = len(s & h[-1][0])
                fila[f"regularidad_{lado}"] = float(np.mean([min(tot.get(p, 0) / denom, 1) for p in s]))
                fila[f"bajas_{lado}"] = len(core - s)
                fila[f"nuevos_{lado}"] = sum(1 for p in s if tot.get(p, 0) == 0)
                fila[f"arquero_sup_{lado}"] = int(gk_hab is not None and arq.get((m, lado)) != gk_hab)
            if s is not None:
                h.append((s, dict(mins[m][lado])))
        filas.append(fila)
    return pd.DataFrame(filas)


# ------------------------------------------------------------------ plus-minus con ridge, sin fuga
def rapm(partidos, alin, mins, alpha):
    """Para cada partido, suma de calificaciones de los titulares locales menos visitantes,
    usando un modelo ajustado SOLO con partidos de semanas anteriores."""
    jugados = partidos[partidos.goles_local.notna() & (partidos.adjudicado == 0)].copy()
    jugadores = sorted(set(alin.person_id.astype(int)))
    col = {p: i for i, p in enumerate(jugadores)}
    filas, ys, offs, fechas = [], [], [], []
    for r in jugados.itertuples():
        m = int(r.match_api_id)
        row = {}
        for lado, sg in (("home", 1), ("away", -1)):
            for p, v in mins[m][lado].items():
                row[col[p]] = sg * v / 90
        filas.append(row)
        ys.append(r.goles_local - r.goles_visitante)
        offs.append(0.0 if pd.isna(r.dif_elo_con_localia) else r.dif_elo_con_localia)
        fechas.append(r.fecha)
    n = len(filas)
    X = sparse.lil_matrix((n, len(jugadores)))
    for i, row in enumerate(filas):
        for j, v in row.items():
            X[i, j] = v
    X = X.tocsr()
    y, off, fechas = np.array(ys, float), np.array(offs), np.array(fechas)
    # La parte de la diferencia de gol que ya explica el Elo se quita antes (pendiente ajustada en
    # cada corte con mínimos cuadrados, solo con el pasado).
    xi = {(m, lado): [col[int(p)] for p in g.person_id] for (m, lado), g in alin[alin.titular].groupby(["match_api_id", "lado"])}
    semanas = pd.to_datetime(partidos.fecha).dt.to_period("W").astype(str).values
    out = np.full(len(partidos), np.nan)
    cache = {}
    for i, r in enumerate(partidos.itertuples()):
        sem = semanas[i]
        if sem not in cache:
            inicio = pd.Period(sem).start_time.strftime("%Y-%m-%d")
            msk = fechas < inicio
            if msk.sum() < 100:
                cache[sem] = None
            else:
                b = np.polyfit(off[msk], y[msk], 1)
                res = y[msk] - np.polyval(b, off[msk])
                cache[sem] = Ridge(alpha=alpha, fit_intercept=True).fit(X[msk], res).coef_
        w = cache[sem]
        m = int(r.match_api_id)
        if w is None or (m, "home") not in xi or (m, "away") not in xi:
            continue
        out[i] = w[xi[(m, "home")]].sum() - w[xi[(m, "away")]].sum()
    return out


# ------------------------------------------------------------------ evaluación
def ll_por_partido(P, y):
    return -np.log(np.clip(P[np.arange(len(y)), y], 1e-15, None))


def bootstrap(d, seed=7, B=4000):
    rnd = np.random.default_rng(seed)
    bs = np.sort(d[rnd.integers(0, len(d), (B, len(d)))].mean(1))
    return d.mean(), bs[int(.025 * B)], bs[int(.975 * B) - 1]


def desplazamiento(df, cols, elegibles, te, mes, lam=1.0):
    """P = softmax(log p_elo + [-s, 0, +s]), s = X·b. Ajuste por máxima verosimilitud + lam·|b|²,
    con variables estandarizadas, solo con partidos de meses anteriores."""
    logp = np.log(df[["p_visitante", "p_empate", "p_local"]].values)
    y = df.y.values
    X = df[cols].values.astype(float)
    out = np.zeros((int(te.sum()), 3))
    filas_te = np.where(te.values)[0]
    cache = {}
    for k, i in enumerate(filas_te):
        m = mes.iloc[i]
        if m not in cache:
            msk = (elegibles & (df.fecha < m + "-01")).values
            mu, sd = X[msk].mean(0), X[msk].std(0) + 1e-9
            Z = (X[msk] - mu) / sd
            L, yy = logp[msk], y[msk]

            def f(b):
                s = Z @ b
                S = L + np.stack([-s, np.zeros_like(s), s], 1)
                S = S - S.max(1, keepdims=True)
                lp = S - np.log(np.exp(S).sum(1, keepdims=True))
                P = np.exp(lp)
                g_s = (yy == 2).astype(float) - (yy == 0).astype(float) - (P[:, 2] - P[:, 0])
                return -lp[np.arange(len(yy)), yy].sum() + lam * b @ b, -(Z.T @ g_s) + 2 * lam * b

            b = minimize(f, np.zeros(len(cols)), jac=True, method="L-BFGS-B").x
            cache[m] = (mu, sd, b)
        mu, sd, b = cache[m]
        s = ((X[i] - mu) / sd) @ b
        S = logp[i] + np.array([-s, 0, s])
        out[k] = np.exp(S - S.max()) / np.exp(S - S.max()).sum()
    return out, cache


def ids_prueba():
    import comparar_cuaderno as cc
    A = cc.correr("A", cc.cargar(desde_anio=2024), log=lambda s="": None)
    B = cc.correr("B", cc.cargar(), log=lambda s="": None)
    eb = cc.elo_base()
    return set(A["ids"]) & set(B["ids"]) & set(eb)


def main():
    lineas = []
    log = lambda s="": (print(s), lineas.append(s))
    partidos = cargar_partidos()
    alin = pd.read_csv(RAW / "alineaciones.csv")
    ev = pd.read_csv(RAW / "eventos.csv")
    alin["match_api_id"] = alin.match_api_id.astype(int)
    ev["match_api_id"] = ev.match_api_id.astype(int)
    mins = minutos(alin, ev)
    V = variables(partidos, alin, mins)
    df = partidos.merge(V, on="match_api_id")
    feats = ["continuidad", "regularidad", "bajas", "nuevos", "arquero_sup"]

    # resultado
    gl, gv = df.goles_local, df.goles_visitante
    df["y"] = np.where(gl > gv, 2, np.where(gl == gv, 1, 0))
    df["elo_a"] = np.log(df.p_local / df.p_empate)
    df["elo_b"] = np.log(df.p_visitante / df.p_empate)

    base_ok = (df.fase == "regular") & (df.adjudicado == 0) & gl.notna() & df.p_local.notna()
    tr = base_ok & (df.fecha < CORTE) & (df.n_hist_home >= N_HIST) & (df.n_hist_away >= N_HIST)
    test_ids = ids_prueba()
    te = base_ok & df.id_partido_elo.isin(test_ids)
    log(f"Partidos Dimayor 2024-2026: {len(df)}; con prob. Elo: {df.p_local.notna().sum()}")
    log(f"Entrenamiento: {tr.sum()} partidos ({df.fecha[tr].min()} a {df.fecha[tr].max()}); "
        f"prueba: {te.sum()} de los {len(test_ids)} del corte del cuaderno")

    # imputación: si un equipo no tiene historia (recién ascendido), valor medio del entrenamiento
    for f in feats:
        for lado in ("home", "away"):
            c = f"{f}_{lado}"
            df[f"{c}_falta"] = df[c].isna().astype(int)
            df[c] = df[c].fillna(df.loc[tr, c].mean())
        df[f"d_{f}"] = df[f"{f}_home"] - df[f"{f}_away"]
    falta = (df.loc[te, [f"{f}_home_falta" for f in feats]].max(1) | df.loc[te, [f"{f}_away_falta" for f in feats]].max(1))
    log(f"Partidos de prueba con un equipo sin historia previa (imputados): {int(falta.sum())}")

    # plus-minus: elegir alpha solo dentro del entrenamiento (2024 -> ene-jun 2025)
    sub_tr = tr & (df.fecha < "2025-01-01"); sub_va = tr & (df.fecha >= "2025-01-01")
    mejor = None
    for alpha in (3, 10, 30, 100):
        df["rapm"] = rapm(df, alin, mins, alpha)
        ok_tr, ok_va = sub_tr & df.rapm.notna(), sub_va & df.rapm.notna()
        cols = ["elo_a", "elo_b", "rapm"]
        mod = LogisticRegression(C=1.0, max_iter=2000).fit(df.loc[ok_tr, cols], df.y[ok_tr])
        ll = ll_por_partido(mod.predict_proba(df.loc[ok_va, cols]), df.y[ok_va].values).mean()
        log(f"  plus-minus alpha={alpha:<4} log-loss validación interna (ene-jun 2025): {ll:.4f}")
        if mejor is None or ll < mejor[1]:
            mejor = (alpha, ll)
    df["rapm"] = rapm(df, alin, mins, mejor[0])
    log(f"  alpha elegido: {mejor[0]}")
    df["d_rapm"] = df.rapm.fillna(0.0)

    y_te = df.y[te].values
    P_elo = df.loc[te, ["p_visitante", "p_empate", "p_local"]].values
    ll_elo = ll_por_partido(P_elo, y_te)

    def ajustar(cols, C=1.0):
        mod = LogisticRegression(C=C, max_iter=5000).fit(df.loc[tr, cols].values, df.y[tr].values)
        return mod, mod.predict_proba(df.loc[te, cols].values)

    _, P_rec = ajustar(["elo_a", "elo_b"])
    ll_rec = ll_por_partido(P_rec, y_te)

    log("\nPrueba (mismos partidos de fase regular desde 01/07/2025):")
    log(f"{'modelo':<38}{'log-loss':>9}{'acierto':>9}{'  dif. vs Elo base (IC 95%)':>32}")

    def fila(nombre, P, ll):
        acc = (P.argmax(1) == y_te).mean()
        if ll is ll_elo:
            log(f"{nombre:<38}{ll.mean():>9.4f}{acc:>9.1%}")
        else:
            m, lo, hi = bootstrap(ll - ll_elo)
            log(f"{nombre:<38}{ll.mean():>9.4f}{acc:>9.1%}   {m:+.4f} ({lo:+.4f} a {hi:+.4f})")

    fila("Elo base", P_elo, ll_elo)
    fila("Elo recalibrado (misma logística)", P_rec, ll_rec)
    resultados = {}
    for f in feats + ["rapm"]:
        _, P = ajustar(["elo_a", "elo_b", f"d_{f}"])
        resultados[f] = ll_por_partido(P, y_te)
        fila(f"Elo + {f}", P, resultados[f])
    todas = ["elo_a", "elo_b"] + [f"d_{f}" for f in feats + ["rapm"]]
    mod_all, P_all = ajustar(todas)
    ll_all = ll_por_partido(P_all, y_te)
    fila("Elo + todas las de alineación", P_all, ll_all)
    m, lo, hi = bootstrap(ll_all - ll_rec)
    log(f"\nTodas vs Elo recalibrado: {m:+.4f} por partido (IC 95% {lo:+.4f} a {hi:+.4f}; negativo = ayudan)")

    # Modelo con el Elo FIJO como punto de partida: cada variable solo puede correr la balanza
    # hacia el local o el visitante (un coeficiente por variable, con penalización L2), y se
    # reajusta cada mes con TODOS los partidos anteriores (incluidos los de prueba ya jugados).
    log("\nElo fijo + desplazamiento por alineación, reajustado cada mes con todo el pasado:")
    elegibles = base_ok & (df.n_hist_home >= 1) & (df.n_hist_away >= 1)
    mes = df.fecha.str[:7]
    for nombre, cols in [(f, [f"d_{f}"]) for f in feats + ["rapm"]] + [("todas", [f"d_{f}" for f in feats + ["rapm"]])]:
        P, cache = desplazamiento(df, cols, elegibles, te, mes)
        ll = ll_por_partido(P, y_te)
        fila(f"Elo fijo + {nombre}", P, ll)
        if nombre == "todas":
            ll_desp = ll
            ultimo = cache[max(cache)]
            log("   coeficientes del último ajuste (por desviación estándar; + = a favor del local):")
            for c, v in zip(cols, ultimo[2]):
                log(f"      {c:<16}{v:+.4f}")

    # control: las mismas variables con el orden de los partidos barajado dentro de la prueba
    rnd = np.random.default_rng(1)
    perm_ll = []
    for _ in range(200):
        Xs = df.loc[tr, todas].values.copy()
        Xs[:, 2:] = Xs[rnd.permutation(len(Xs)), 2:]
        mod = LogisticRegression(C=1.0, max_iter=5000).fit(Xs, df.y[tr].values)
        perm_ll.append(ll_por_partido(mod.predict_proba(df.loc[te, todas].values), y_te).mean())
    log(f"Control (variables de alineación barajadas en el entrenamiento, 200 veces): log-loss "
        f"medio {np.mean(perm_ll):.4f}; {np.mean(np.array(perm_ll) <= ll_all.mean()):.0%} de las "
        f"veces igual o mejor que con las variables reales")

    log("\nCoeficientes del modelo completo (clase 'gana local' menos promedio; por unidad):")
    w = mod_all.coef_[2] - mod_all.coef_.mean(0)
    for c, v in zip(todas, w):
        log(f"   {c:<16}{v:+.4f}")

    log("\nPromedios en el entrenamiento (por equipo y partido):")
    for f in feats:
        log(f"   {f:<14} local {df.loc[tr, f + '_home'].mean():.2f}  visitante {df.loc[tr, f + '_away'].mean():.2f}")

    # ¿Las alineaciones explican lo que el Elo no? Correlación con el residuo de puntos
    pts_l = np.where(df.y == 2, 3, np.where(df.y == 1, 1, 0))
    esp = 3 * df.p_local + df.p_empate
    resid = pts_l - esp
    log("\nCorrelación con (puntos del local - puntos esperados por el Elo), entrenamiento + prueba:")
    ok = (tr | te)
    for f in feats + ["rapm"]:
        r = np.corrcoef(df.loc[ok, f"d_{f}"], resid[ok])[0, 1]
        log(f"   d_{f:<14} r = {r:+.3f}  (n={ok.sum()}; |r|>{2/math.sqrt(ok.sum()):.3f} sería señal)")

    cols_out = ["id_partido", "id_partido_elo", "match_api_id", "fecha", "torneo", "fase", "local_id",
                "visitante_id", "goles_local", "goles_visitante", "p_local", "p_empate", "p_visitante"]
    cols_out += [f"{f}_{l}" for f in feats for l in ("home", "away")] + ["rapm"]
    df[cols_out].to_csv(DATA / "alineaciones_variables.csv", index=False)
    (DATA / "alineaciones_resultado.txt").write_text("\n".join(lineas) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
