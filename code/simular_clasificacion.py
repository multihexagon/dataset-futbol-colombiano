"""¿Quién entra a los 8? Pronóstico fecha a fecha de la clasificación a la fase final, 23 torneos.

Qué hace
  Para cada torneo (2015-I a 2026-II) y cada fecha k de la fase regular toma la foto de ese
  momento (partidos ya jugados, tabla real y Elo hasta ese día) y simula N veces los partidos que
  faltan. Cuenta cuántas veces cada equipo termina entre los 8 primeros. Modelos:
    * elo:      el Elo base (K=6, c=0,2, nuevo=-50, logit ordenado 2016-2020), "caliente" (se
                actualiza con los resultados simulados), igual que en code/simular_campeon.py.
    * iguales:  todos los equipos con la misma fuerza: cada partido que falta sale con las tasas
                base L/E/V del mismo logit con diferencia 0 (o sea, con la localía). Mide lo que
                aporta la tabla sola, sin Elo.
    * tabla:    los 8 de arriba de la tabla del momento (sin probabilidades: 1 o 0).
  En la fecha 1 la tabla está vacía: "tabla" e "iguales" equivalen a darle 8/T a cada equipo.

Definición de "fecha k" (la misma en los 23 torneos)
  Los partidos aplazados y adelantados hacen que las rondas de RSSSF se crucen en el calendario y
  la Dimayor no trae número de fecha. Entonces: fecha k = el día del partido número (k-1)·M + 1
  en orden cronológico (M = partidos por fecha = T // 2); "jugado" = partido con día anterior a ese.
  Es "lo que se sabía cuando ya iban (k-1) fechas en partidos". Sin fuga de datos: solo se usa lo
  jugado antes del corte (tabla, Elo) y el calendario de lo que falta, que se conoce de antemano.
  Fuga que sí hay (y por eso la prueba limpia es 2021-I a 2026-II): el logit se ajustó con
  2016-2020 y los marcadores simulados se sortean de los reales de 2015-2020.

Clasificados reales
  Los equipos que jugaron los cuartos (llaves) o los cuadrangulares (2026-II: grupos de prensa).
  En los 23 torneos coinciden con los 8 primeros de la tabla recalculada (lo verifica el script),
  así que no hubo descuentos de puntos ni reglas especiales que reconstruir: la clasificación es
  la tabla de la fase regular. Desempate simulado: pts, dif. de gol, goles a favor, goles de
  visitante, sorteo. Partidos adjudicados: en la tabla vale el marcador oficial; en el Elo, el de
  la cancha (como en code/elo.py).

Salidas
  data/clasificacion_probabilidades.csv  una fila por torneo-fecha-equipo
  data/clasificacion_resultado.txt       métricas por fecha, calibración y ejemplo 2026-II

Uso:  python3 code/simular_clasificacion.py   (numpy; N=10.000 por foto; ~2-4 min)
"""
from __future__ import annotations

import csv
import math
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from elo import DATA, ajustar_logit, cargar_partidos, correr_elo, evaluables, resultado  # noqa: E402
from simular_campeon import (C, FORMATO_LLAVES, GRUPOS_2026_II, H, K, NUEVO,  # noqa: E402
                             componentes, elo_con_fotos, tabla_real)

N = int(os.environ.get("NSIM", 10_000))
SEED = 2027
CORTES_REPORTE = [1, 5, 10, 15]          # más la última fecha de cada torneo


# ----------------------------------------------------------------------------- simulador
class SimTabla:
    def __init__(self, theta, marcadores, rng):
        self.a1, self.a2, self.b = theta
        self.rng = rng
        self.marc = [np.array(m, dtype=np.int16) for m in marcadores]

    def resto(self, R, base, fixture, k_elo):
        """R: (N, T) ratings (se modifican). base: (4, T) pts, dg, gf, gv(goles de visitante) ya
        jugados. fixture: lista (local, visitante) de lo que falta. Devuelve el orden final (N, T)."""
        n, T = R.shape
        tab = np.tile(base[:, None, :], (1, n, 1)).astype(float)   # (4, N, T)
        fila = np.arange(n)
        for h, a in fixture:
            d = R[:, h] - R[:, a] + H
            x = d / 100
            s1 = 1 / (1 + np.exp(-(self.a1 - self.b * x)))
            s2 = 1 / (1 + np.exp(-(self.a2 - self.b * x)))
            u = self.rng.random(n)
            y = np.where(u < s1, 0, np.where(u < s2, 1, 2))
            gl = np.empty(n, dtype=np.int16); gv = np.empty(n, dtype=np.int16)
            for c in range(3):
                m = y == c
                idx = self.rng.integers(0, len(self.marc[c]), m.sum())
                gl[m] = self.marc[c][idx, 0]; gv[m] = self.marc[c][idx, 1]
            tab[0, :, h] += np.where(y == 2, 3, np.where(y == 1, 1, 0))
            tab[0, :, a] += np.where(y == 0, 3, np.where(y == 1, 1, 0))
            tab[1, :, h] += gl - gv; tab[1, :, a] += gv - gl
            tab[2, :, h] += gl; tab[2, :, a] += gv
            tab[3, :, a] += gv
            if k_elo:
                esp = 1 / (1 + 10 ** (-d / 400))
                dif = np.abs(gl - gv)
                mult = np.where(dif <= 1, 1.0, np.where(dif == 2, 1.5, (11 + dif) / 8))
                delta = k_elo * mult * (y / 2 - esp)
                R[fila, h] += delta; R[fila, a] -= delta
        clave = (tab[0] * 1e9 + (tab[1] + 500) * 1e6 + tab[2] * 1e3 + tab[3]
                 + self.rng.random((n, T)) * 0.5)
        return np.argsort(-clave, axis=1)


def tabla_parcial(jugados, ix, T):
    b = np.zeros((4, T))
    for r in jugados:
        gl, gv = int(r["goles_local"]), int(r["goles_visitante"])   # oficial (adjudicados incluidos)
        h, a = ix[r["local_id"]], ix[r["visitante_id"]]
        b[0, h] += 3 if gl > gv else (1 if gl == gv else 0)
        b[0, a] += 3 if gv > gl else (1 if gl == gv else 0)
        b[1, h] += gl - gv; b[1, a] += gv - gl
        b[2, h] += gl; b[2, a] += gv
        b[3, a] += gv
    return b


def clasificados_reales(t, ms):
    po = [r for r in ms if r["fase"] in ("playoff", "final")]
    if t == "2026-II":
        return {e for g in GRUPOS_2026_II for e in g}
    if t in FORMATO_LLAVES:
        qf = [r for r in po if r["ronda"].startswith("Quarterfinals") or "CUARTOS" in r["ronda"]]
        return {r["local_id"] for r in qf} | {r["visitante_id"] for r in qf}
    grupos = componentes([(r["local_id"], r["visitante_id"]) for r in po if r["fase"] == "playoff"])
    return {e for g in grupos for e in g}


# ----------------------------------------------------------------------------- métricas
def clip(p):
    return min(max(p, 1e-3), 1 - 1e-3)


def boot_ic(difs, reps=4000, seed=1):
    rnd = random.Random(seed)
    n = len(difs)
    bs = sorted(sum(rnd.choice(difs) for _ in range(n)) / n for _ in range(reps))
    return bs[int(reps * 0.025)], bs[int(reps * 0.975)]


def main():
    rows = cargar_partidos()
    inicio, antes, _ = elo_con_fotos(rows)
    sal, _ = correr_elo(rows, K, H, C, NUEVO)
    theta = ajustar_logit([(d, y) for d, y, _ in evaluables(sal, range(2016, 2021))])
    marc = [[], [], []]
    for r in rows:
        if 2015 <= r["anio"] <= 2020 and r["gl"] is not None and not r["adj"]:
            marc[resultado(r["gl"], r["gv"])].append((r["gl"], r["gv"]))
    sim = SimTabla(theta, marc, np.random.default_rng(SEED))
    rnd = random.Random(SEED)

    torneos = []
    for r in rows:
        if r["torneo"] not in torneos:
            torneos.append(r["torneo"])

    filas_csv, regs = [], []      # regs: un dict por torneo-fecha
    for t in torneos:
        ms = [r for r in rows if r["torneo"] == t]
        reg = [r for r in ms if r["fase"] == "regular"]          # ya en orden cronológico
        equipos = sorted({r["local_id"] for r in reg} | {r["visitante_id"] for r in reg})
        ix = {e: i for i, e in enumerate(equipos)}
        T = len(equipos); M = T // 2; F = len(reg) // M
        q = clasificados_reales(t, ms)
        assert len(q) == 8 and set(tabla_real(reg)[:8]) == q, (t, "clasificados != top 8 de la tabla")
        y = np.array([e in q for e in equipos], dtype=float)
        for k in range(1, F + 1):
            corte = reg[(k - 1) * M]["fecha"]
            jugados = [r for r in reg if r["fecha"] < corte]
            faltan = [r for r in reg if r["fecha"] >= corte]
            foto = antes[faltan[0]["id_partido"]] if jugados else inicio[t]
            base = tabla_parcial(jugados, ix, T)
            fixture = [(ix[r["local_id"]], ix[r["visitante_id"]]) for r in faltan]
            R0 = np.array([foto[e] for e in equipos])
            o_elo = sim.resto(np.tile(R0, (N, 1)), base, fixture, K)
            p_elo = np.bincount(o_elo[:, :8].ravel(), minlength=T) / N
            o_ig = sim.resto(np.full((N, T), 1500.0), base, fixture, 0.0)
            p_ig = np.bincount(o_ig[:, :8].ravel(), minlength=T) / N
            # tabla del momento (empates en todo: sorteo); en la fecha 1 = 8/T a todos
            if jugados:
                orden = sorted(range(T), key=lambda i: (-base[0, i], -base[1, i], -base[2, i],
                                                        -base[3, i], rnd.random()))
                p_tab = np.zeros(T); p_tab[orden[:8]] = 1.0
                puesto = {i: p + 1 for p, i in enumerate(orden)}
            else:
                p_tab = np.full(T, 8 / T); puesto = {i: "" for i in range(T)}
            pj = np.zeros(T)
            for r in jugados:
                pj[ix[r["local_id"]]] += 1; pj[ix[r["visitante_id"]]] += 1
            top_elo = set(np.argsort(-p_elo, kind="stable")[:8])
            top_ig = set(np.argsort(-p_ig, kind="stable")[:8])
            reales = {ix[e] for e in q}
            regs.append({
                "torneo": t, "k": k, "F": F, "faltan_fechas": F - k + 1, "corte": corte,
                "y": y, "elo": p_elo, "iguales": p_ig, "tabla": p_tab,
                "acierto_elo": len(top_elo & reales), "acierto_iguales": len(top_ig & reales),
                "acierto_tabla": (len(set(np.flatnonzero(p_tab == 1)) & reales) if jugados else 8 * 8 / T),
            })
            for e in equipos:
                i = ix[e]
                filas_csv.append([t, k, F, corte, len(jugados), e, int(pj[i]), int(base[0, i]),
                                  puesto[i], round(R0[i], 1), round(p_elo[i], 4), round(p_ig[i], 4),
                                  int(p_tab[i] == 1) if jugados else "", int(y[i])])
        ult = regs[-1]
        print(f"{t}: {F} fechas; acierto de los 8 (Elo/tabla) fecha 1: "
              f"{[r for r in regs if r['torneo'] == t][0]['acierto_elo']}  fecha 10: "
              f"{[r for r in regs if r['torneo'] == t][9]['acierto_elo']}/"
              f"{[r for r in regs if r['torneo'] == t][9]['acierto_tabla']}  última: "
              f"{ult['acierto_elo']}/{ult['acierto_tabla']}", flush=True)

    with open(DATA / "clasificacion_probabilidades.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["torneo", "fecha", "fechas_totales", "corte", "partidos_jugados", "equipo_id",
                    "pj", "pts", "puesto_actual", "elo", "p_clasifica_elo", "p_clasifica_iguales",
                    "top8_tabla_actual", "clasifico"])
        w.writerows(filas_csv)

    # ------------------------------------------------------------------ informe
    def metricas(sub, modelo):
        br = [float(np.mean((r[modelo] - r["y"]) ** 2)) for r in sub]
        ll = [float(np.mean([-(yy * math.log(clip(p)) + (1 - yy) * math.log(1 - clip(p)))
                             for p, yy in zip(r[modelo], r["y"])])) for r in sub]
        ac = [r[f"acierto_{modelo}"] for r in sub]
        return br, ll, ac

    out = [f"Pronóstico de clasificación a los 8, fecha a fecha (N={N:,} simulaciones por foto; Elo "
           f"K={K:g}, c={C}, nuevo={NUEVO:g}; logit {[round(x, 3) for x in theta]})",
           "Brier y log-loss por equipo (promedio en los T equipos del torneo); acierto = cuántos de los 8 "
           "reales están en los 8 con mayor probabilidad (tabla: los 8 de arriba hoy; en la fecha 1, azar = 8·8/T).",
           "Diferencias: Elo menos referencia, promedio por torneo, IC 95% bootstrap por torneo "
           "(negativo = el Elo es mejor en Brier).", ""]
    for nombre, filtro in (("23 torneos 2015-I a 2026-II", lambda r: True),
                           ("prueba 2021-I a 2026-II (12 torneos)", lambda r: r["torneo"] >= "2021")):
        out.append(f"== {nombre} ==")
        out.append("fecha          | Brier Elo  iguales  tabla | log-loss Elo iguales | acierto Elo iguales tabla "
                   "| Brier Elo−tabla (IC)        | Brier Elo−iguales (IC)       | acierto Elo−tabla (IC)")
        etiquetas = [(f"fecha {k}", lambda r, k=k: r["k"] == k) for k in CORTES_REPORTE] + \
                    [("faltan 5", lambda r: r["faltan_fechas"] == 5), ("faltan 3", lambda r: r["faltan_fechas"] == 3),
                     ("última", lambda r: r["faltan_fechas"] == 1)]
        for et, f in etiquetas:
            sub = [r for r in regs if filtro(r) and f(r)]
            be, le, ae = metricas(sub, "elo")
            bi, li, ai = metricas(sub, "iguales")
            bt, _, at = metricas(sub, "tabla")
            d1 = [a - b for a, b in zip(be, bt)]; d2 = [a - b for a, b in zip(be, bi)]
            d3 = [a - b for a, b in zip(ae, at)]
            i1, i2, i3 = boot_ic(d1), boot_ic(d2), boot_ic(d3)
            n = len(sub)
            out.append(f"{et:<14} | {sum(be)/n:.3f}     {sum(bi)/n:.3f}    {sum(bt)/n:.3f} | "
                       f"{sum(le)/n:.3f}       {sum(li)/n:.3f} | {sum(ae)/n:.2f}       {sum(ai)/n:.2f}    "
                       f"{sum(at)/n:.2f} | {sum(d1)/n:+.3f} ({i1[0]:+.3f} a {i1[1]:+.3f}) | "
                       f"{sum(d2)/n:+.3f} ({i2[0]:+.3f} a {i2[1]:+.3f}) | "
                       f"{sum(d3)/n:+.2f} ({i3[0]:+.2f} a {i3[1]:+.2f})")
        out.append("")

    # curva completa: Brier por fecha (todas), para ver dónde se cruzan
    out.append("Curva por fecha, 23 torneos (Brier Elo / iguales / tabla; acierto Elo / tabla):")
    for k in range(1, 21):
        sub = [r for r in regs if r["k"] == k]
        if not sub:
            continue
        be, _, ae = metricas(sub, "elo"); bi, _, _ = metricas(sub, "iguales"); bt, _, at = metricas(sub, "tabla")
        n = len(sub)
        out.append(f"   fecha {k:>2} (n={n:>2}): {sum(be)/n:.3f} / {sum(bi)/n:.3f} / {sum(bt)/n:.3f}   "
                   f"acierto {sum(ae)/n:.2f} / {sum(at)/n:.2f}")
    out.append("")

    # calibración agrupada (Elo), prueba 2021-2026, todas las fechas y por etapa
    for nombre, f in (("todas las fechas", lambda r: True),
                      ("fechas 1-7", lambda r: r["k"] <= 7),
                      ("fechas 8-14", lambda r: 8 <= r["k"] <= 14),
                      ("fecha 15 en adelante", lambda r: r["k"] >= 15)):
        pares = [(p, yy) for r in regs if r["torneo"] >= "2021" and f(r) for p, yy in zip(r["elo"], r["y"])]
        out.append(f"Calibración Elo, prueba 2021-2026, {nombre} (n={len(pares)} equipo-fecha):")
        out.append("   rango         n   prob. media  % que clasificó")
        for lo, hi in ((0, .02), (.02, .1), (.1, .25), (.25, .4), (.4, .6), (.6, .75), (.75, .9), (.9, .98), (.98, 1.01)):
            s = [(p, yy) for p, yy in pares if lo <= p < hi]
            if s:
                out.append(f"   {lo:>4.0%}–{min(hi, 1):>4.0%}  {len(s):>5}   {sum(p for p, _ in s)/len(s):>9.1%}"
                           f"   {sum(yy for _, yy in s)/len(s):>12.1%}")
        out.append("")

    # ejemplo 2026-II
    t = "2026-II"
    ej = [r for r in regs if r["torneo"] == t]
    eq = sorted({e for r in rows if r["torneo"] == t and r["fase"] == "regular" for e in (r["local_id"], r["visitante_id"])})
    out.append(f"Ejemplo {t} (clasificaron: {', '.join(sorted(e for e, yy in zip(eq, ej[0]['y']) if yy))})")
    for r in ej:
        if r["k"] in (1, 5, 10, 15, r["F"]):
            orden = np.argsort(-r["elo"])
            out.append(f"   fecha {r['k']:>2} ({r['corte']}): acierto Elo {r['acierto_elo']}/8, tabla "
                       f"{r['acierto_tabla'] if isinstance(r['acierto_tabla'], int) else '-'}/8. "
                       + ", ".join(f"{eq[i]} {r['elo'][i]:.0%}{'*' if r['y'][i] else ''}" for i in orden[:11]))
    texto = "\n".join(out)
    print("\n" + texto)
    (DATA / "clasificacion_resultado.txt").write_text(texto + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
