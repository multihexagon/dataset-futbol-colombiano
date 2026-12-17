"""¿Los técnicos le suman algo al Elo base?

Entradas
  raw_tecnicos/wiki_2017.csv ... wiki_2026.csv  cambios de técnico de Wikipedia en inglés
      (páginas "20XX Categoría Primera A season" / "20XX Liga DIMAYOR", transcritas el 17/12/2026;
      2014-2016 no tienen tabla de cambios). Licencia CC BY-SA.
  raw_dimayor/cuerpo_tecnico.csv  técnico ("Head Coach") de cada partido 2024-2026, para validar.
  data/partidos.csv, data/elo_predicciones.csv (probabilidades del Elo base, fijas, sin fuga).

Tabla técnico-equipo-fechas (data/tecnicos_periodos.csv): para cada equipo, una fila por técnico
con inicio = max(fecha de vacante, fecha de nombramiento) (Wikipedia a veces fecha el anuncio
antes de la salida del anterior), fin = inicio del siguiente. El técnico que ya estaba antes de
noviembre de 2016 (o de que el equipo apareciera en Wikipedia) queda como "desconocido, censurado":
se sabe que lleva al menos desde entonces.

Variables por equipo y partido, solo con información anterior al partido:
  pj_cargo      partidos oficiales que el técnico actual lleva dirigiendo al equipo (log1p, tope 40)
  nuevo3        1 si lleva menos de 3 partidos (incluye el debut)
  nuevo8        1 si lleva menos de 8
  interino      1 si Wikipedia lo marca como interino
  cambios_torneo  cambios de técnico del equipo en el torneo en curso antes del partido
  rend_tecnico  rendimiento previo del técnico (todas sus etapas desde 2017): promedio de
                (puntos reales - puntos esperados por el Elo), encogido hacia 0 con 15 partidos
  rend_ciclo    lo mismo, pero solo en la etapa actual con este equipo
  resid5        control de regresión a la media: (puntos - esperados) en los últimos 5 partidos del
                equipo, sin importar el técnico. Si "técnico nuevo" ayuda solo porque los
                despedidos venían de una mala racha que el Elo castigó de más, esta variable se lo
                lleva.
Al modelo entran como diferencia local - visitante.

Modelo: Elo FIJO + desplazamiento (cada variable solo corre la balanza local/visitante, un
coeficiente por variable con L2), reajustado cada mes con todos los partidos anteriores
elegibles desde 2017-II. Es el mismo esquema que mejor funcionó en code/alineaciones.py.
Dos pruebas:
  A) los mismos 575 partidos del corte del cuaderno (fase regular desde 01/07/2025)
  B) toda la fase regular 2021-2026 (más partidos = intervalo más estrecho)
Uso: python3 code/tecnicos.py   (pandas, numpy, scipy)
"""
from __future__ import annotations

import math
import sys
import unicodedata
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
DATA, RAW, WIKI = ROOT / "data", ROOT / "raw_dimayor", ROOT / "raw_tecnicos"
sys.path.insert(0, str(Path(__file__).resolve().parent))

EQUIPOS = {
    "Alianza": "alianza_petrolera", "Alianza Petrolera": "alianza_petrolera", "América de Cali": "america",
    "Atlético Bucaramanga": "bucaramanga", "Atlético Huila": "huila", "Atlético Nacional": "nacional",
    "Boyacá Chicó": "boyaca_chico", "Cortuluá": "cortulua", "Cúcuta Deportivo": "cucuta",
    "Deportes Tolima": "tolima", "Deportivo Cali": "cali", "Deportivo Pasto": "pasto",
    "Deportivo Pereira": "pereira", "Envigado": "envigado", "Fortaleza": "fortaleza",
    "Independiente Medellín": "medellin", "Internacional de Bogotá": "la_equidad", "Jaguares": "jaguares",
    "Junior": "junior", "La Equidad": "la_equidad", "Leones": "leones", "Llaneros": "llaneros",
    "Millonarios": "millonarios", "Once Caldas": "once_caldas", "Patriotas": "patriotas",
    "Rionegro Águilas": "aguilas_doradas", "Santa Fe": "santa_fe", "Unión Magdalena": "magdalena",
    "Águilas Doradas": "aguilas_doradas",
}
INICIO_DATOS = "2016-11-01"
TOPE_PJ = 40
K_ENCOGE = 15


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return s.replace("-", " ").replace(".", " ")


# ------------------------------------------------------------------ tabla técnico-equipo-fechas
def periodos():
    w = pd.concat([pd.read_csv(f) for f in sorted(WIKI.glob("wiki_*.csv"))], ignore_index=True)
    w["equipo_id"] = w.equipo.map(EQUIPOS)
    assert w.equipo_id.notna().all(), w.equipo[w.equipo_id.isna()].unique()
    w["inicio"] = w[["fecha_vacante", "fecha_nombramiento"]].max(axis=1)
    w["orden"] = range(len(w))
    w = w.drop_duplicates(["equipo_id", "entrante", "inicio"]).sort_values(["equipo_id", "inicio", "orden"])
    filas = []
    for eq, g in w.groupby("equipo_id"):
        primero = g.iloc[0]
        filas.append(dict(equipo_id=eq, tecnico=primero.saliente, interino=0, inicio=INICIO_DATOS,
                          censurado=1, fuente="anterior a los datos"))
        for r in g.itertuples():
            filas.append(dict(equipo_id=eq, tecnico=r.entrante, interino=int(r.interino_entrante),
                              inicio=r.inicio, censurado=0, fuente=f"Wikipedia {r.anio}"))
    t = pd.DataFrame(filas)
    t["fin"] = t.groupby("equipo_id").inicio.shift(-1)
    return t, w


def tecnico_en(t, eq, fecha, cache={}):
    g = cache.get(eq)
    if g is None:
        g = cache[eq] = t[t.equipo_id == eq].reset_index(drop=True)
    if len(g) == 0:
        return None
    i = np.searchsorted(g.inicio.values, fecha, side="right") - 1
    return g.iloc[i] if i >= 0 else None


# ------------------------------------------------------------------ validación contra la Dimayor
def validar_dimayor(t, partidos, log):
    c = pd.read_csv(RAW / "cuerpo_tecnico.csv", dtype={"match_api_id": str})
    hc = c[c.rol == "Head Coach"].set_index(["match_api_id", "lado"]).nombre.to_dict()
    p = partidos[partidos.match_api_id.notna() | (partidos.temporada >= 2024)]
    d = pd.read_csv(DATA / "partidos_dimayor.csv", dtype={"match_api_id": str})
    tot = ok = sin = 0
    malos = defaultdict(int)
    for r in d.itertuples():
        for lado, eq in (("home", r.local_id), ("away", r.visitante_id)):
            nom = hc.get((r.match_api_id, lado))
            if nom is None:
                sin += 1
                continue
            w = tecnico_en(t, eq, r.fecha)
            tot += 1
            toks_d = norm(nom).split()
            toks_w = set(norm(w.tecnico).replace("/", " ").split()) if w is not None else set()
            if toks_d and toks_d[0] in toks_w:
                ok += 1
            else:
                malos[(eq, r.torneo, nom, None if w is None else w.tecnico)] += 1
    log(f"Validación con la Dimayor 2024-2026: {ok}/{tot} lados de partido ({ok/tot:.1%}) tienen el "
        f"mismo técnico en Wikipedia; {sin} lados sin técnico en la Dimayor.")
    peores = sorted(malos.items(), key=lambda kv: -kv[1])[:12]
    log("   desacuerdos más repetidos (equipo, torneo, Dimayor, Wikipedia: partidos):")
    for k, v in peores:
        log(f"      {k}: {v}")
    return ok / tot


# ------------------------------------------------------------------ variables por partido
def variables(t, partidos):
    """partidos ordenados por fecha. Devuelve un DataFrame con las variables de cada lado."""
    pj_etapa = defaultdict(int)                      # (equipo, idx etapa) -> partidos dirigidos
    res_etapa = defaultdict(float)
    res_tec = defaultdict(float); n_tec = defaultdict(int)   # técnico -> residuo acumulado
    ultimos = defaultdict(lambda: deque(maxlen=5))           # equipo -> residuos recientes
    filas = []
    tt = {eq: g.reset_index(drop=True) for eq, g in t.groupby("equipo_id")}
    for r in partidos.itertuples():
        fila = {"id_partido": r.id_partido}
        esp = {"home": 3 * r.p_local + r.p_empate, "away": 3 * r.p_visitante + r.p_empate}
        jug = not (pd.isna(r.goles_local) or r.adjudicado == 1)
        if jug:
            gl, gv = r.goles_local, r.goles_visitante
            pts = {"home": 3 if gl > gv else (1 if gl == gv else 0), "away": 3 if gv > gl else (1 if gl == gv else 0)}
        llaves = {}
        for lado, eq in (("home", r.local_id), ("away", r.visitante_id)):
            g = tt.get(eq)
            if g is None or r.fecha < INICIO_DATOS:
                for c in ("conocido", "pj_cargo", "nuevo3", "nuevo8", "interino", "cambios_torneo",
                          "rend_tecnico", "rend_ciclo", "censurado"):
                    fila[f"{c}_{lado}"] = np.nan
            else:
                i = int(np.searchsorted(g.inicio.values, r.fecha, side="right") - 1)
                e = g.iloc[i]
                k = (eq, i)
                pj = pj_etapa[k]
                tec = norm(e.tecnico) if not e.censurado else None
                fila[f"conocido_{lado}"] = 1
                fila[f"censurado_{lado}"] = int(e.censurado)
                fila[f"pj_cargo_{lado}"] = TOPE_PJ if e.censurado else min(pj, TOPE_PJ)
                fila[f"nuevo3_{lado}"] = int(not e.censurado and pj < 3)
                fila[f"nuevo8_{lado}"] = int(not e.censurado and pj < 8)
                fila[f"interino_{lado}"] = int(e.interino)
                ini_torneo = partidos_ini_torneo[r.torneo]
                fila[f"cambios_torneo_{lado}"] = int(((g.inicio > ini_torneo) & (g.inicio <= r.fecha) & (g.censurado == 0)).sum())
                fila[f"rend_tecnico_{lado}"] = (res_tec[tec] / (n_tec[tec] + K_ENCOGE)) if tec else 0.0
                fila[f"rend_ciclo_{lado}"] = res_etapa[k] / (pj + K_ENCOGE)
                llaves[lado] = (k, tec)
            fila[f"resid5_{lado}"] = float(np.mean(ultimos[eq])) if len(ultimos[eq]) else 0.0
        filas.append(fila)
        # actualizar después del partido
        for lado, eq in (("home", r.local_id), ("away", r.visitante_id)):
            if lado in llaves:
                k, tec = llaves[lado]
                pj_etapa[k] += 1
                if jug:
                    res = pts[lado] - esp[lado]
                    res_etapa[k] += res
                    if tec:
                        res_tec[tec] += res; n_tec[tec] += 1
            if jug:
                ultimos[eq].append(pts[lado] - esp[lado])
    return pd.DataFrame(filas)


partidos_ini_torneo = {}


# ------------------------------------------------------------------ modelo y evaluación
def ll_por_partido(P, y):
    return -np.log(np.clip(P[np.arange(len(y)), y], 1e-15, None))


def bootstrap(d, seed=7, B=4000):
    rnd = np.random.default_rng(seed)
    bs = np.sort(d[rnd.integers(0, len(d), (B, len(d)))].mean(1))
    return d.mean(), bs[int(.025 * B)], bs[int(.975 * B) - 1]


def desplazamiento(df, cols, elegibles, te, lam=1.0):
    """P = softmax(log p_elo + [-s, 0, +s]), s = Z·b, reajustado cada mes solo con meses anteriores."""
    logp = np.log(df[["p_visitante", "p_empate", "p_local"]].values)
    y = df.y.values
    X = df[cols].values.astype(float)
    mes = df.fecha.str[:7].values
    filas_te = np.where(te.values)[0]
    out = np.zeros((len(filas_te), 3))
    cache = {}
    for k, i in enumerate(filas_te):
        m = mes[i]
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
            cache[m] = (mu, sd, b, int(msk.sum()))
        mu, sd, b, _ = cache[m]
        s = ((X[i] - mu) / sd) @ b
        S = logp[i] + np.array([-s, 0, s])
        out[k] = np.exp(S - S.max()) / np.exp(S - S.max()).sum()
    return out, cache


def ids_prueba_cuaderno():
    import comparar_cuaderno as cc
    A = cc.correr("A", cc.cargar(desde_anio=2024), log=lambda s="": None)
    B = cc.correr("B", cc.cargar(), log=lambda s="": None)
    eb = cc.elo_base()
    return set(A["ids"]) & set(B["ids"]) & set(eb)


def main():
    lineas = []
    log = lambda s="": (print(s), lineas.append(s))
    t, w = periodos()
    p = pd.read_csv(DATA / "partidos.csv", dtype={"match_api_id": str})
    e = pd.read_csv(DATA / "elo_predicciones.csv")
    p = p.merge(e[["id_partido", "p_local", "p_empate", "p_visitante"]], on="id_partido")
    p = p.sort_values(["fecha", "orden_en_torneo", "id_partido"]).reset_index(drop=True)
    partidos_ini_torneo.update(p.groupby("torneo").fecha.min().to_dict())

    log(f"Tabla de técnicos: {len(w)} cambios de Wikipedia (nov 2016 a dic 2026), "
        f"{t.equipo_id.nunique()} equipos, {len(t)} etapas técnico-equipo "
        f"({int((t.censurado == 1).sum())} anteriores a los datos), "
        f"{int(t.interino.sum())} marcadas como interinas.")
    cambios = w[w.inicio >= "2017-01-01"].groupby(w.anio).size()
    log("   cambios por año: " + ", ".join(f"{a}: {n}" for a, n in cambios.items()))
    t.to_csv(DATA / "tecnicos_periodos.csv", index=False)
    validar_dimayor(t, p, log)

    V = variables(t, p)
    df = p.merge(V, on="id_partido")
    gl, gv = df.goles_local, df.goles_visitante
    df["y"] = np.where(gl > gv, 2, np.where(gl == gv, 1, 0))
    df["pj_log_home"] = np.log1p(df.pj_cargo_home); df["pj_log_away"] = np.log1p(df.pj_cargo_away)
    feats = ["pj_log", "nuevo3", "nuevo8", "interino", "cambios_torneo", "rend_tecnico", "rend_ciclo", "resid5"]
    for f in feats:
        df[f"d_{f}"] = df[f"{f}_home"] - df[f"{f}_away"]

    base_ok = (df.fase == "regular") & (df.adjudicado == 0) & gl.notna() & df.p_local.notna()
    conocido = (df.conocido_home == 1) & (df.conocido_away == 1)
    elegibles = base_ok & conocido & (df.fecha >= "2017-07-01")
    ids_cuad = ids_prueba_cuaderno()
    teA = base_ok & df.id_partido.isin(ids_cuad)
    teB = base_ok & (df.fecha >= "2021-01-01")
    log(f"Partidos elegibles para ajustar (fase regular desde 2017-II, ambos técnicos ubicados): {int(elegibles.sum())}")
    log(f"Prueba A (corte del cuaderno): {int(teA.sum())} de {len(ids_cuad)}; sin técnico ubicado: "
        f"{int((teA & ~conocido).sum())}")
    log(f"Prueba B (fase regular 2021-2026): {int(teB.sum())}; sin técnico ubicado: {int((teB & ~conocido).sum())}")
    for c in [f"d_{f}" for f in feats]:
        df[c] = df[c].fillna(0.0)

    # descriptivo: el "efecto técnico nuevo" crudo y después del Elo
    log("\nDescriptivo por partidos del técnico en el cargo (interinos incluidos), fase regular 2017-2026:")
    filas = []
    for lado, s in (("home", 1), ("away", -1)):
        pts = np.where(df.y == (2 if lado == "home" else 0), 3, np.where(df.y == 1, 1, 0))
        esp = 3 * (df.p_local if lado == "home" else df.p_visitante) + df.p_empate
        filas.append(pd.DataFrame({"pj": df[f"pj_cargo_{lado}"], "cens": df[f"censurado_{lado}"],
                                   "res": pts - esp, "ok": base_ok & conocido & (df.fecha >= "2017-01-01"),
                                   "resid5": df[f"resid5_{lado}"]}))
    L = pd.concat(filas)
    L = L[L.ok]
    for a, b, nom in ((0, 3, "partidos 1-3"), (3, 8, "partidos 4-8"), (8, 20, "partidos 9-20"), (20, 41, "21 o más / desde antes")):
        m = (L.pj >= a) & (L.pj < b) if a < 20 else (L.pj >= 20)
        r = L.res[m]
        log(f"   {nom:<24} n={len(r):>5}  puntos reales - esperados por el Elo: {r.mean():+.3f} "
            f"(± {1.96 * r.std() / math.sqrt(len(r)):.3f})   racha previa (resid5): {L.resid5[m].mean():+.3f}")
    rnd = L[(L.pj >= 20)]
    mala = rnd[rnd.resid5 < -0.6]
    log(f"   control: equipos con técnico estable y mala racha (resid5 < -0,6), n={len(mala)}: "
        f"{mala.res.mean():+.3f} (± {1.96 * mala.res.std() / math.sqrt(len(mala)):.3f})")

    for nombre, te in (("A: corte del cuaderno, fase regular desde 01/07/2025", teA),
                       ("B: fase regular 2021-2026", teB)):
        y_te = df.y[te].values
        P_elo = df.loc[te, ["p_visitante", "p_empate", "p_local"]].values
        ll_elo = ll_por_partido(P_elo, y_te)
        log(f"\nPrueba {nombre} ({int(te.sum())} partidos)")
        log(f"{'modelo':<34}{'log-loss':>9}{'acierto':>9}{'  dif. vs Elo base (IC 95%)':>32}")
        log(f"{'Elo base':<34}{ll_elo.mean():>9.4f}{(P_elo.argmax(1) == y_te).mean():>9.1%}")
        conjuntos = [(f, [f"d_{f}"]) for f in feats] + [
            ("técnico nuevo + racha", ["d_nuevo3", "d_nuevo8", "d_resid5"]),
            ("todas", [f"d_{f}" for f in feats])]
        for nom, cols in conjuntos:
            P, cache = desplazamiento(df, cols, elegibles, te)
            ll = ll_por_partido(P, y_te)
            m, lo, hi = bootstrap(ll - ll_elo)
            log(f"{'Elo fijo + ' + nom:<34}{ll.mean():>9.4f}{(P.argmax(1) == y_te).mean():>9.1%}"
                f"   {m:+.4f} ({lo:+.4f} a {hi:+.4f})")
            if nom == "todas":
                mu, sd, b, n = cache[max(cache)]
                log(f"   coeficientes del último ajuste ({n} partidos; por desviación estándar; + = a favor del local):")
                for c, v in zip(cols, b):
                    log(f"      {c:<18}{v:+.4f}")

    cols_out = ["id_partido", "fecha", "torneo", "fase", "local_id", "visitante_id"]
    cols_out += [f"{f}_{l}" for f in ["pj_cargo", "nuevo3", "nuevo8", "interino", "cambios_torneo",
                                       "rend_tecnico", "rend_ciclo", "resid5", "censurado"] for l in ("home", "away")]
    df[cols_out].to_csv(DATA / "tecnicos_variables.csv", index=False)
    (DATA / "tecnicos_resultado.txt").write_text("\n".join(lineas) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
