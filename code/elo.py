"""Elo base para la Liga colombiana y su validación temporal.

Idea en una línea: cada equipo tiene un número (rating). Antes de cada partido el modelo dice
qué tan probable es que gane el local; después del partido mueve los ratings según qué tan
sorprendente fue el resultado.

Decisiones (y por qué):
  * K (cuánto se mueve el rating por partido): se ajusta con datos. K alto = reacciona rápido
    pero es ruidoso; K bajo = estable pero lento.
  * Multiplicador por diferencia de gol (estilo World Football Elo): ganar 4-0 dice más que
    ganar 1-0, pero con rendimientos decrecientes.
  * Ventaja de local H (en puntos Elo): se suma al local al calcular la expectativa. En Colombia
    pesa (altura, viajes largos), así que se ajusta con datos en vez de asumirla.
  * Cambio de torneo (I -> II): los planteles cambian mucho entre semestres, así que al arrancar
    cada torneo cada rating se "encoge" hacia 1500 una fracción c. Los ascendidos entran con
    1500 + NUEVO (normalmente negativo: el que sube suele ser más débil).
  * Elo da un "resultado esperado" (0..1), no tres probabilidades. Para tener P(local),
    P(empate), P(visitante) se usa un logit ordenado sobre la diferencia de rating, ajustado
    solo con partidos anteriores al periodo que se evalúa.
  * Penales = empate (el partido terminó igualado). Partidos adjudicados por mesa: si se jugaron,
    el Elo usa el marcador de cancha; si no se jugaron, no se usan. Ninguno entra a la evaluación.

Validación honesta (por tiempo, nunca mezclando futuro con pasado):
  2015          calentamiento (el Elo arranca en 1500 para todos; no se evalúa)
  2016-2018     ajuste del logit dentro de la búsqueda de parámetros
  2019-2020     validación: aquí se eligen K, H, c y NUEVO
  2021-2024     prueba: se mira una sola vez, con todo fijo y el logit reajustado con 2016-2020

Uso:  python3 code/elo.py   (solo librería estándar)
"""
from __future__ import annotations

import csv
import itertools
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


# ----------------------------------------------------------------------------- datos
def cargar_partidos(path: Path = DATA / "partidos.csv") -> list[dict]:
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    torneos = []
    for r in rows:
        if r["torneo"] not in torneos:
            torneos.append(r["torneo"])
    idx = {t: i for i, t in enumerate(torneos)}
    rows.sort(key=lambda r: (r["fecha"], idx[r["torneo"]], int(r["orden_en_torneo"])))
    for r in rows:
        r["anio"] = int(r["temporada"])
        r["adj"] = r["adjudicado"] == "1"
        gl, gv = r["goles_local"], r["goles_visitante"]
        if r["adj"]:  # para el Elo vale lo que pasó en la cancha, si se jugó
            gl, gv = r["goles_local_cancha"], r["goles_visitante_cancha"]
        r["gl"] = int(gl) if gl != "" else None
        r["gv"] = int(gv) if gv != "" else None
    return rows


def resultado(gl: int, gv: int) -> int:
    """0 = gana visitante, 1 = empate, 2 = gana local (penales cuentan como empate)."""
    return 2 if gl > gv else (0 if gl < gv else 1)


# ----------------------------------------------------------------------------- Elo
def mult_gol(dif: int) -> float:
    d = abs(dif)
    return 1.0 if d <= 1 else (1.5 if d == 2 else (11 + d) / 8)


def correr_elo(rows, K=20.0, H=60.0, c=0.2, nuevo=-50.0, base=1500.0):
    """Recorre los partidos en orden y devuelve una lista de (row, diferencia_previa).

    diferencia_previa = (R_local + H - R_visitante) antes del partido.
    """
    R: dict[str, float] = {}
    torneo_actual, equipos_previos = None, set()
    out = []
    for r in rows:
        if r["torneo"] != torneo_actual:
            # equipos de este torneo
            equipos = {x["local_id"] for x in rows if x["torneo"] == r["torneo"]} | \
                      {x["visitante_id"] for x in rows if x["torneo"] == r["torneo"]}
            for e in equipos:
                if torneo_actual is not None and e not in equipos_previos:
                    R[e] = base + nuevo           # ascendido (o regresa)
                elif e in R:
                    R[e] = base + (R[e] - base) * (1 - c)
                else:
                    R[e] = base                   # primer torneo de la serie
            torneo_actual, equipos_previos = r["torneo"], equipos
        L, V = r["local_id"], r["visitante_id"]
        d = R[L] + H - R[V]
        out.append((r, d))
        if r["gl"] is None:
            continue
        esperado = 1 / (1 + 10 ** (-d / 400))
        real = {2: 1.0, 1: 0.5, 0: 0.0}[resultado(r["gl"], r["gv"])]
        delta = K * mult_gol(r["gl"] - r["gv"]) * (real - esperado)
        R[L] += delta
        R[V] -= delta
    return out, R


# ----------------------------------------------------------------------------- logit ordenado
def sig(x: float) -> float:
    if x >= 0:
        return 1 / (1 + math.exp(-x))
    e = math.exp(x)
    return e / (1 + e)


def probs(theta, d):
    a1, a2, b = theta
    x = d / 100
    s1, s2 = sig(a1 - b * x), sig(a2 - b * x)
    return (s1, max(s2 - s1, 1e-12), 1 - s2)  # (P visitante, P empate, P local)


def loglik_grad(theta, datos):
    a1, a2, b = theta
    ll, g = 0.0, [0.0, 0.0, 0.0]
    for d, y in datos:
        x = d / 100
        s1, s2 = sig(a1 - b * x), sig(a2 - b * x)
        if y == 0:
            ll += math.log(max(s1, 1e-12)); du1, du2 = 1 - s1, 0.0
        elif y == 2:
            ll += math.log(max(1 - s2, 1e-12)); du1, du2 = 0.0, -s2
        else:
            p = max(s2 - s1, 1e-12)
            ll += math.log(p); du1, du2 = -s1 * (1 - s1) / p, s2 * (1 - s2) / p
        g[0] += du1; g[1] += du2; g[2] += -x * (du1 + du2)
    return ll, g


def ajustar_logit(datos):
    n = len(datos)
    pa = sum(y == 0 for _, y in datos) / n
    pd = sum(y == 1 for _, y in datos) / n
    logit = lambda p: math.log(p / (1 - p))
    theta = [logit(pa), logit(pa + pd), 0.5]
    ll, g = loglik_grad(theta, datos)
    for _ in range(50):
        # Hessiano numérico a partir del gradiente analítico
        eps, Hm = 1e-4, [[0.0] * 3 for _ in range(3)]
        for j in range(3):
            t2 = theta[:]; t2[j] += eps
            _, g2 = loglik_grad(t2, datos)
            for i in range(3):
                Hm[i][j] = (g2[i] - g[i]) / eps
        try:
            paso = resolver3(Hm, [-x for x in g])
        except ZeroDivisionError:
            break
        lam = 1.0
        while lam > 1e-6:
            nuevo = [theta[i] + lam * paso[i] for i in range(3)]
            if nuevo[1] > nuevo[0]:
                ll2, g2 = loglik_grad(nuevo, datos)
                if ll2 >= ll - 1e-12:
                    break
            lam /= 2
        else:
            break
        if abs(ll2 - ll) < 1e-9:
            theta, ll, g = nuevo, ll2, g2
            break
        theta, ll, g = nuevo, ll2, g2
    return theta


def resolver3(A, b):
    """Gauss para 3x3."""
    M = [A[i][:] + [b[i]] for i in range(3)]
    for c in range(3):
        p = max(range(c, 3), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        if abs(M[c][c]) < 1e-12:
            raise ZeroDivisionError
        for r in range(3):
            if r != c:
                f = M[r][c] / M[c][c]
                for k in range(c, 4):
                    M[r][k] -= f * M[c][k]
    return [M[i][3] / M[i][i] for i in range(3)]


# ----------------------------------------------------------------------------- métricas
def metricas(preds):
    """preds: lista de (p_visit, p_empate, p_local, y). Devuelve log-loss, Brier, acierto."""
    n = len(preds)
    ll = -sum(math.log(max(p[y], 1e-12)) for *p, y in preds) / n
    br = sum(sum((p[k] - (1 if k == y else 0)) ** 2 for k in range(3)) for *p, y in preds) / n
    ac = sum(max(range(3), key=lambda k: p[k]) == y for *p, y in preds) / n
    return ll, br, ac


def evaluables(salida, anios):
    return [(d, resultado(r["gl"], r["gv"]), r) for r, d in salida
            if r["anio"] in anios and r["gl"] is not None and not r["adj"]]


# ----------------------------------------------------------------------------- principal
def main():
    rows = cargar_partidos()
    AJ, VAL, TEST = range(2016, 2019), range(2019, 2021), range(2021, 2027)

    grid = itertools.product([4, 6, 8, 10, 15, 20, 30], [0, 40, 80, 130],
                             [0.0, 0.05, 0.1, 0.2, 0.35], [-250, -175, -100, -50, 0])
    resultados = []
    for K, H, c, nv in grid:
        sal, _ = correr_elo(rows, K, H, c, nv)
        aj = [(d, y) for d, y, _ in evaluables(sal, AJ)]
        th = ajustar_logit(aj)
        val = [(*probs(th, d), y) for d, y, _ in evaluables(sal, VAL)]
        resultados.append((metricas(val)[0], K, H, c, nv))
    resultados.sort()
    print("Mejores combinaciones en validación 2019-2020 (log-loss, K, H, c, nuevo):")
    for x in resultados[:5]:
        print("   ", tuple(round(v, 4) if isinstance(v, float) else v for v in x))
    _, K, H, c, nv = resultados[0]

    # Modelo final: parámetros fijos, logit reajustado con 2016-2020, prueba en 2021-2026
    sal, R = correr_elo(rows, K, H, c, nv)
    th = ajustar_logit([(d, y) for d, y, _ in evaluables(sal, range(2016, 2021))])
    test = evaluables(sal, TEST)
    p_elo = [(*probs(th, d), y) for d, y, _ in test]

    ent = [y for _, y, _ in evaluables(sal, range(2016, 2021))]
    base = [ent.count(k) / len(ent) for k in range(3)]
    p_base = [(*base, y) for _, y, _ in test]
    p_unif = [(1 / 3, 1 / 3, 1 / 3, y) for _, y, _ in test]

    print(f"\nParámetros elegidos: K={K}, H={H}, c={c}, nuevo={nv}")
    print(f"Logit ordenado (a1, a2, b): {[round(t, 3) for t in th]}")
    a1, a2, b = th
    print(f"Localía implícita: equivale a {-(a1 + a2) / (2 * b) * 100:.0f} puntos Elo")
    print(f"Tasas base 2016-2020 (visitante, empate, local): {[round(b, 3) for b in base]}")
    print(f"\nPRUEBA 2021-2026 ({len(test)} partidos jugados):")
    print(f"{'modelo':<22}{'log-loss':>10}{'Brier':>10}{'acierto':>10}")
    for nombre, p in [("Uniforme 1/3", p_unif), ("Tasas base (local)", p_base), ("Elo", p_elo)]:
        ll, br, ac = metricas(p)
        acs = "—" if nombre.startswith("Uniforme") else f"{ac:.1%}"
        print(f"{nombre:<22}{ll:>10.4f}{br:>10.4f}{acs:>10}")

    # Bootstrap pareado: ¿la mejora del Elo sobre tasas base es ruido?
    rnd = random.Random(7)
    difs = [math.log(max(pe[y], 1e-12)) - math.log(max(pb[y], 1e-12))
            for (*pe, y), (*pb, _) in zip(p_elo, p_base)]
    boots = sorted(sum(rnd.choice(difs) for _ in difs) / len(difs) for _ in range(2000))
    print(f"Mejora en log-loss vs tasas base: {sum(difs)/len(difs):.4f} "
          f"(IC 95% bootstrap: {boots[50]:.4f} a {boots[1949]:.4f})")

    for anio in TEST:
        sub = [(*probs(th, d), y) for d, y, r in test if r["anio"] == anio]
        sb = [(*base, y) for d, y, r in test if r["anio"] == anio]
        print(f"   {anio}: n={len(sub):<4} log-loss Elo {metricas(sub)[0]:.4f} vs base {metricas(sb)[0]:.4f}")
    for fase in ("regular", "playoff_y_final"):
        sub = [(*probs(th, d), y) for d, y, r in test
               if (r["fase"] == "regular") == (fase == "regular")]
        if sub:
            ll, br, ac = metricas(sub)
            print(f"   solo {fase:<16} n={len(sub):<5} log-loss {ll:.4f}  acierto {ac:.1%}")

    # Mismo corte que el cuaderno prediccion_partidos.ipynb de Juan Pablo (CORTE_FECHA = 2025-07-01),
    # para poder comparar números cuando él lo corra con los CSV completos.
    corte = [(*probs(th, d), y) for d, y, r in test if r["fecha"] >= "2025-07-01"]
    corte_b = [(*base, y) for d, y, r in test if r["fecha"] >= "2025-07-01"]
    ll, br, ac = metricas(corte)
    print(f"   desde 2025-07-01 (corte de tu cuaderno): n={len(corte)} log-loss Elo {ll:.4f} "
          f"vs base {metricas(corte_b)[0]:.4f}, acierto Elo {ac:.1%}, Brier {br:.4f}")

    # Archivos de salida
    with open(DATA / "elo_predicciones.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id_partido", "fecha", "torneo", "fase", "local_id", "visitante_id",
                    "dif_elo_con_localia", "p_local", "p_empate", "p_visitante",
                    "resultado", "periodo"])
        for r, d in sal:
            pv, pe, pl = probs(th, d)
            y = "" if r["gl"] is None else "VEL"[resultado(r["gl"], r["gv"])]
            per = ("calentamiento" if r["anio"] < 2016 else "ajuste" if r["anio"] < 2019
                   else "validacion" if r["anio"] < 2021 else "prueba")
            w.writerow([r["id_partido"], r["fecha"], r["torneo"], r["fase"], r["local_id"],
                        r["visitante_id"], round(d, 1), round(pl, 4), round(pe, 4), round(pv, 4), y, per])
    with open(DATA / "elo_ratings_final.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["equipo_id", "elo", "despues_de"])
        for e, v in sorted(R.items(), key=lambda kv: -kv[1]):
            w.writerow([e, round(v, 1), rows[-1]["torneo"]])
    print("\nTop 5 Elo al final de la serie:", [(e, round(v)) for e, v in sorted(R.items(), key=lambda kv: -kv[1])[:5]])


if __name__ == "__main__":
    main()
