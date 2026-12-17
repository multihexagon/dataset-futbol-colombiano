"""Compara el cuaderno prediccion_partidos.ipynb de Juan Pablo con el Elo base (code/elo.py).

Qué se reutiliza tal cual del cuaderno: la función construir_features (Elo K=20 con localía 60 y
regresión 0.75 entre torneos, forma, goles, localía específica, descanso, burn-in de 3 partidos),
el corte por fecha 2025-07-01 y las métricas (acierto, log-loss, referencias "siempre local" y
"frecuencias base").

Qué cambia y por qué:
  * Entrada: en vez de /content/partidos.csv se arma la misma estructura desde data/partidos.csv.
    "apto_analisis" = fase regular, jugado y no adjudicado (lo que el cuaderno describe).
    Los equipos van con el id normalizado del dataset, así que ALIAS queda vacío.
  * Modelo: el cuaderno usa scikit-learn, que no está instalado aquí. La regresión logística
    (StandardScaler + LogisticRegression multinomial, C=0.5) se reimplementa con numpy. Es un
    problema convexo con solución única, así que da los mismos coeficientes que sklearn salvo
    tolerancia numérica. El gradient boosting NO se corrió (no es reproducible sin sklearn).

Dos corridas:
  A) "como lo tienes": solo tus datos de la Dimayor 2024-2026 (el historial arranca en 2024).
  B) "con la tabla 2015-2026": las mismas features, pero con 9 años más de historial.
En las dos se compara contra el Elo base EN LOS MISMOS PARTIDOS de prueba.

Uso: python3 code/comparar_cuaderno.py
"""
from __future__ import annotations

import csv
import math
import random
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CORTE_FECHA = "2025-07-01"

# --------------------------------------------------------------------- copiado del cuaderno
ELO_INICIAL = 1500.0
K = 20.0
VENTAJA_LOCAL = 60.0
REGRESION = 0.75
N_FORMA = 5
N_GOLES = 10
MIN_PJ = 3


def a_fecha(s):
    y, m, d = s.split("-")
    return date(int(y), int(m), int(d))


def resultado(gl, gv):
    return "H" if gl > gv else ("A" if gv > gl else "D")


def construir_features(datos):
    partidos = sorted(
        (f for f in datos if f["fecha"] and f["goles_local"] != ""),
        key=lambda f: (f["fecha"], f["hora"] or "00:00"),
    )
    elo = defaultdict(lambda: ELO_INICIAL)
    hist = defaultdict(list)
    hist_casa = defaultdict(list)
    hist_fuera = defaultdict(list)
    ultimo_dia = {}
    torneo_previo = None
    X, meta = [], []
    for f in partidos:
        torneo = f'{f["anio"]}-{f["competition_id"]}'
        if torneo_previo is not None and torneo != torneo_previo:
            for e in list(elo):
                elo[e] = 1500.0 + REGRESION * (elo[e] - 1500.0)
        torneo_previo = torneo
        loc, vis = f["local"], f["visitante"]
        fecha = a_fecha(f["fecha"])

        def forma(eq, n=N_FORMA):
            h = hist[eq][-n:]
            return sum(p for p, _, _ in h) / len(h) if h else 1.0

        def goles(eq, n=N_GOLES):
            h = hist[eq][-n:]
            if not h:
                return 1.2, 1.2
            return (sum(g for _, g, _ in h) / len(h), sum(c for _, _, c in h) / len(h))

        def pts_contexto(d, eq, n=N_FORMA):
            h = d[eq][-n:]
            return sum(h) / len(h) if h else 1.0

        gf_l, gc_l = goles(loc)
        gf_v, gc_v = goles(vis)
        fila = {
            "elo_local": elo[loc], "elo_visitante": elo[vis], "elo_diff": elo[loc] - elo[vis],
            "forma_local": forma(loc), "forma_visitante": forma(vis),
            "gf_local": gf_l, "gc_local": gc_l, "gf_visitante": gf_v, "gc_visitante": gc_v,
            "pts_local_en_casa": pts_contexto(hist_casa, loc),
            "pts_visitante_fuera": pts_contexto(hist_fuera, vis),
            "descanso_local": min((fecha - ultimo_dia[loc]).days, 30) if loc in ultimo_dia else 7,
            "descanso_visitante": min((fecha - ultimo_dia[vis]).days, 30) if vis in ultimo_dia else 7,
        }
        suficiente = len(hist[loc]) >= MIN_PJ and len(hist[vis]) >= MIN_PJ
        gl, gv = int(f["goles_local"]), int(f["goles_visitante"])
        res = resultado(gl, gv)
        if suficiente:
            X.append(fila)
            meta.append({"id_partido": f["id_partido"], "fecha": f["fecha"], "torneo": torneo,
                         "local": loc, "visitante": vis, "res": res})
        esperado_l = 1.0 / (1.0 + 10 ** (-(elo[loc] + VENTAJA_LOCAL - elo[vis]) / 400.0))
        real_l = 1.0 if res == "H" else (0.5 if res == "D" else 0.0)
        ajuste = K * (real_l - esperado_l)
        elo[loc] += ajuste
        elo[vis] -= ajuste
        pts_l = 3 if res == "H" else (1 if res == "D" else 0)
        pts_v = 3 if res == "A" else (1 if res == "D" else 0)
        hist[loc].append((pts_l, gl, gv))
        hist[vis].append((pts_v, gv, gl))
        hist_casa[loc].append(pts_l)
        hist_fuera[vis].append(pts_v)
        ultimo_dia[loc] = ultimo_dia[vis] = fecha
    return X, meta, dict(elo)


# --------------------------------------------------------------------- logística (equivale a sklearn)
class Logistica:
    """StandardScaler + LogisticRegression(multinomial, L2, C) de sklearn, con numpy.

    Minimiza  C * sum_i CE_i + 0.5 * ||W||^2   (el intercepto no se penaliza), igual que sklearn.
    """

    def __init__(self, C=0.5):
        self.C = C

    def fit(self, X, y):
        self.mu, self.sd = X.mean(0), X.std(0)
        self.sd[self.sd == 0] = 1.0
        Z = (X - self.mu) / self.sd
        self.classes_ = sorted(set(y))
        Y = np.array([[1.0 if v == c else 0.0 for c in self.classes_] for v in y])
        n, p = Z.shape
        k = len(self.classes_)
        Zb = np.hstack([Z, np.ones((n, 1))])
        W = np.zeros((p + 1, k))
        mask = np.ones((p + 1, k)); mask[-1] = 0  # no penalizar intercepto

        def obj(W):
            S = Zb @ W
            S -= S.max(1, keepdims=True)
            P = np.exp(S); P /= P.sum(1, keepdims=True)
            f = -self.C * np.sum(Y * np.log(np.clip(P, 1e-300, None))) + 0.5 * np.sum((W * mask) ** 2)
            g = self.C * Zb.T @ (P - Y) + W * mask
            return f, g

        f, g = obj(W)
        lr = 1.0 / (self.C * n)
        for _ in range(20000):
            while True:
                W2 = W - lr * g
                f2, g2 = obj(W2)
                if f2 <= f - 0.5 * lr * np.sum(g * g):
                    break
                lr /= 2
            W, f, g = W2, f2, g2
            lr *= 1.5
            if np.max(np.abs(g)) < 1e-7:
                break
        self.W = W
        return self

    def predict_proba(self, X):
        Z = (X - self.mu) / self.sd
        S = np.hstack([Z, np.ones((len(Z), 1))]) @ self.W
        S -= S.max(1, keepdims=True)
        P = np.exp(S)
        return P / P.sum(1, keepdims=True)

    def predict(self, X):
        return np.array(self.classes_)[self.predict_proba(X).argmax(1)]


def log_loss(y, P, clases):
    i = {c: j for j, c in enumerate(clases)}
    return -float(np.mean([math.log(max(P[r, i[v]], 1e-15)) for r, v in enumerate(y)]))


def acierto(y, P, clases):
    return float(np.mean(np.array(clases)[P.argmax(1)] == np.array(y)))


# --------------------------------------------------------------------- datos
def cargar(desde_anio=None):
    rows = list(csv.DictReader(open(DATA / "partidos.csv", encoding="utf-8")))
    horas = {}
    raw = ROOT / "raw_dimayor" / "partidos.csv"
    if raw.exists():
        for r in csv.DictReader(open(raw, encoding="utf-8")):
            horas[r["match_api_id"]] = r["hora"]
    datos = []
    for r in rows:
        if desde_anio and int(r["temporada"]) < desde_anio:
            continue
        apto = r["fase"] == "regular" and r["goles_local"] != "" and r["adjudicado"] == "0"
        if not apto:
            continue
        datos.append({
            "id_partido": r["id_partido"], "anio": r["temporada"], "competition_id": r["torneo"],
            "fecha": r["fecha"], "hora": horas.get(r["match_api_id"], ""),
            "local": r["local_id"], "visitante": r["visitante_id"],
            "goles_local": r["goles_local"], "goles_visitante": r["goles_visitante"],
        })
    return datos


def elo_base():
    out = {}
    for r in csv.DictReader(open(DATA / "elo_predicciones.csv", encoding="utf-8")):
        out[r["id_partido"]] = (float(r["p_visitante"]), float(r["p_empate"]), float(r["p_local"]))
    return out


def correr(nombre, datos, ids_comunes=None, log=print):
    X, meta, _ = construir_features(datos)
    cols = list(X[0].keys())
    Xa = np.array([[f[c] for c in cols] for f in X], dtype=float)
    ya = np.array([m["res"] for m in meta])
    fechas = [m["fecha"] for m in meta]
    assert fechas == sorted(fechas)
    tr = [i for i, f in enumerate(fechas) if f < CORTE_FECHA]
    te = [i for i, f in enumerate(fechas) if f >= CORTE_FECHA]
    if ids_comunes is not None:
        te = [i for i in te if meta[i]["id_partido"] in ids_comunes]
    mod = Logistica(C=0.5).fit(Xa[tr], ya[tr])
    clases = mod.classes_
    P = mod.predict_proba(Xa[te])
    yte = ya[te]
    prior = np.array([[Counter(ya[tr])[c] / len(tr) for c in clases]] * len(te))

    # control de etiquetas barajadas (igual que el cuaderno)
    rng = np.random.default_rng(42)
    corte = int(len(Xa) * 0.7)
    ys = ya.copy(); rng.shuffle(ys)
    ms = Logistica(C=0.5).fit(Xa[:corte], ys[:corte])
    acc_shuf = acierto(ys[corte:], ms.predict_proba(Xa[corte:]), ms.classes_)
    mayor = Counter(ys[:corte]).most_common(1)[0][1] / corte

    log(f"\n=== {nombre} ===")
    log(f"entrenamiento: {len(tr)} partidos ({fechas[tr[0]]} a {fechas[tr[-1]]}); "
        f"prueba: {len(te)} partidos")
    log(f"control de fuga (etiquetas barajadas): acierto {acc_shuf:.3f} vs clase mayoritaria {mayor:.3f}")
    return {"ids": [meta[i]["id_partido"] for i in te], "y": yte, "P": P, "clases": clases,
            "prior": prior, "modelo": mod, "cols": cols}


def bootstrap(a, b, seed=7):
    """Diferencia media de log-loss por partido (a - b) con IC 95%."""
    d = np.array(a) - np.array(b)
    rnd = np.random.default_rng(seed)
    bs = sorted(d[rnd.integers(0, len(d), len(d))].mean() for _ in range(2000))
    return d.mean(), bs[50], bs[1949]


def main():
    lineas = []
    log = lambda s="": (print(s), lineas.append(s))
    eb = elo_base()

    A = correr("A) Tu cuaderno con tus datos de la Dimayor 2024-2026", cargar(desde_anio=2024), log=log)
    B = correr("B) Tu cuaderno con la tabla 2015-2026", cargar(), log=log)
    comunes = set(A["ids"]) & set(B["ids"]) & set(eb)
    A = correr("A) mismos partidos", cargar(desde_anio=2024), comunes, log=lambda s: None)
    B = correr("B) mismos partidos", cargar(), comunes, log=lambda s: None)
    assert A["ids"] == B["ids"]
    log(f"\nComparación en los MISMOS {len(A['ids'])} partidos de prueba "
        f"(fase regular, jugados desde {CORTE_FECHA}, ambos equipos con 3+ partidos previos):")

    clases = A["clases"]  # ['A', 'D', 'H']
    idx = {c: j for j, c in enumerate(clases)}
    y = A["y"]
    Pe = np.array([[eb[i][0], eb[i][1], eb[i][2]] for i in A["ids"]])  # (vis, emp, loc) = A, D, H

    def perdidas(P):
        return [-math.log(max(P[r, idx[v]], 1e-15)) for r, v in enumerate(y)]

    filas = [
        ("siempre local", None, float(np.mean(y == "H"))),
        ("frecuencias base (A)", log_loss(y, A["prior"], clases), None),
        ("tu logística, datos 2024-26", log_loss(y, A["P"], clases), acierto(y, A["P"], clases)),
        ("tu logística, datos 2015-26", log_loss(y, B["P"], clases), acierto(y, B["P"], clases)),
        ("Elo base (elo.py)", log_loss(y, Pe, clases), acierto(y, Pe, clases)),
    ]
    log(f"{'modelo':<30}{'log-loss':>10}{'acierto':>10}")
    for n, ll, ac in filas:
        log(f"{n:<30}{('—' if ll is None else f'{ll:.4f}'):>10}{('—' if ac is None else f'{ac:.1%}'):>10}")

    for etiqueta, P in [("tu logística 2024-26", A["P"]), ("tu logística 2015-26", B["P"])]:
        m, lo, hi = bootstrap(perdidas(P), perdidas(Pe))
        log(f"{etiqueta} menos Elo base: {m:+.4f} por partido (IC 95% {lo:+.4f} a {hi:+.4f}; "
            f"negativo = gana tu modelo)")
    m, lo, hi = bootstrap(perdidas(B["P"]), perdidas(A["P"]))
    log(f"más historia (2015-26 menos 2024-26): {m:+.4f} (IC 95% {lo:+.4f} a {hi:+.4f})")

    lin = B["modelo"]
    sd = lin.sd
    log("\nCoeficientes de tu logística con 2015-2026 (escala estandarizada, clase H = gana local):")
    w = lin.W[:-1, idx["H"]] - lin.W[:-1, :].mean(1)
    for c, v in sorted(zip(B["cols"], w), key=lambda x: -abs(x[1]))[:6]:
        log(f"   {c:<22}{v:+.3f}")
    (DATA / "comparacion_cuaderno.txt").write_text("\n".join(lineas) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
