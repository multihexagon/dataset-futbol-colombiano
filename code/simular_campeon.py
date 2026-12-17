"""Del Elo a la probabilidad de campeón: simulación Monte Carlo de los 23 torneos (2015-I a 2026-II).

Qué hace
  Para cada torneo simula N veces el torneo completo con el Elo base (code/elo.py, K=6, H=0,
  c=0,2, nuevo=-50) y el logit ordenado ajustado con 2016-2020, y cuenta cuántas veces sale
  campeón cada equipo. Tres versiones:
    1. "inicio":   desde la fecha 1, con el Elo previo al torneo (ya encogido hacia 1500) y el
                   calendario real de la fase regular. Simula tabla, clasificación, sorteo de
                   llaves o grupos, playoffs y final.
    2. "playoffs": desde el primer partido de playoffs, con la tabla real, las llaves o grupos
                   reales y el Elo a esa fecha.
    3. "final":    solo la final (ida y vuelta) entre los dos finalistas reales, con el Elo a esa
                   fecha.
  Luego mide qué tan bien calibradas están esas probabilidades contra el campeón real.

Supuestos (y por qué)
  * Cada partido: resultado (L/E/V) del logit ordenado sobre la diferencia Elo, así el empate
    sale con la probabilidad del modelo. El marcador se sortea de los marcadores reales de
    2015-2020 que tuvieron ese mismo resultado (hace falta para diferencia de gol y globales).
  * Elo "caliente": dentro de cada simulación el Elo se actualiza con los resultados simulados,
    igual que haría el Elo real (con K=6 el efecto es chico, pero es lo correcto).
  * Formatos (reconstruidos de los propios datos y de la prensa):
      - Llaves (2015-I a 2018-II, 2020-I, 2021-I, 2026-I): 8 clasificados; los 4 primeros son
        cabezas y sus rivales (5.º a 8.º) salen por sorteo; semis ganador(1)-ganador(4) y
        ganador(2)-ganador(3); todo ida y vuelta; global empatado = 50/50 (penales; en
        2015-2018 había alargue antes, que también se trata como 50/50).
      - Cuadrangulares (2019-I a 2025-II sin 2020-I ni 2021-I, y 2026-II): 1.º al grupo A, 2.º
        al B, y las parejas 3-4, 5-6, 7-8 se reparten por sorteo; todos contra todos ida y
        vuelta; desempate pts, dif. de gol, goles, mejor puesto en la tabla; los ganadores de
        grupo juegan la final ida y vuelta (empate = 50/50).
      - Tabla de la fase regular: pts, dif. de gol, goles, y luego al azar.
  * 2026-II: la Dimayor no tiene los cuadrangulares. Los grupos reales salen de prensa
    (Cablenoticias): A = Nacional, Once Caldas, Santa Fe, Medellín; B = América, Bucaramanga,
    Millonarios, Cali. El campeón (Santa Fe, 4-3 en penales) sale de prensa (ver code/unir.py).
    El Elo "antes de la final" de 2026-II no incluye esos 12 partidos de cuadrangulares.
  * Partidos adjudicados por mesa: en la simulación "inicio" se simulan como cualquier otro.

Uso:  python3 code/simular_campeon.py   (numpy; ~1-2 min con N=20.000)
"""
from __future__ import annotations

import csv
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from elo import (DATA, ajustar_logit, cargar_partidos, correr_elo, evaluables,  # noqa: E402
                 mult_gol, resultado)

K, H, C, NUEVO = 6.0, 0.0, 0.2, -50.0
N = int(__import__("os").environ.get("NSIM", 20_000))
SEED = 2026
FORMATO_LLAVES = {"2015-I", "2015-II", "2016-I", "2016-II", "2017-I", "2017-II", "2018-I",
                  "2018-II", "2020-I", "2021-I", "2026-I"}
GRUPOS_2026_II = [["nacional", "once_caldas", "santa_fe", "medellin"],
                  ["america", "bucaramanga", "millonarios", "cali"]]
TITULO = {"regular", "playoff", "final"}   # fuera: liguilla y repechaje Sudamericana de 2020


# ----------------------------------------------------------------------------- Elo con fotos
def elo_con_fotos(rows):
    """Recorre el Elo igual que elo.correr_elo y guarda los ratings:
    inicio[t] = al arrancar el torneo t (ya encogidos); antes[id_partido] = justo antes del partido."""
    R: dict[str, float] = {}
    torneo_actual, previos = None, set()
    equipos_t = defaultdict(set)
    for r in rows:
        equipos_t[r["torneo"]] |= {r["local_id"], r["visitante_id"]}
    inicio, antes = {}, {}
    for r in rows:
        if r["torneo"] != torneo_actual:
            for e in equipos_t[r["torneo"]]:
                if torneo_actual is not None and e not in previos:
                    R[e] = 1500 + NUEVO
                elif e in R:
                    R[e] = 1500 + (R[e] - 1500) * (1 - C)
                else:
                    R[e] = 1500.0
            torneo_actual, previos = r["torneo"], equipos_t[r["torneo"]]
            inicio[torneo_actual] = dict(R)
        antes[r["id_partido"]] = dict(R)
        if r["gl"] is None:
            continue
        L, V = r["local_id"], r["visitante_id"]
        d = R[L] + H - R[V]
        esp = 1 / (1 + 10 ** (-d / 400))
        real = {2: 1.0, 1: 0.5, 0: 0.0}[resultado(r["gl"], r["gv"])]
        delta = K * mult_gol(r["gl"] - r["gv"]) * (real - esp)
        R[L] += delta
        R[V] -= delta
    return inicio, antes, R


# ----------------------------------------------------------------------------- simulador
class Sim:
    def __init__(self, theta, marcadores, rng):
        self.a1, self.a2, self.b = theta
        self.rng = rng
        self.marc = [np.array(m, dtype=np.int16) for m in marcadores]  # por resultado 0,1,2

    def partido(self, R, h, a):
        """R: (N, T) ratings; h, a: (N,) índices de local y visitante. Devuelve goles y actualiza R."""
        n = R.shape[0]
        fila = np.arange(n)
        d = R[fila, h] - R[fila, a] + H
        x = d / 100
        s1 = 1 / (1 + np.exp(-(self.a1 - self.b * x)))
        s2 = 1 / (1 + np.exp(-(self.a2 - self.b * x)))
        u = self.rng.random(n)
        y = np.where(u < s1, 0, np.where(u < s2, 1, 2))
        gl = np.empty(n, dtype=np.int16)
        gv = np.empty(n, dtype=np.int16)
        for k in range(3):
            m = y == k
            idx = self.rng.integers(0, len(self.marc[k]), m.sum())
            gl[m] = self.marc[k][idx, 0]
            gv[m] = self.marc[k][idx, 1]
        esp = 1 / (1 + 10 ** (-d / 400))
        real = y / 2
        dif = np.abs(gl - gv)
        mult = np.where(dif <= 1, 1.0, np.where(dif == 2, 1.5, (11 + dif) / 8))
        delta = K * mult * (real - esp)
        R[fila, h] += delta
        R[fila, a] -= delta
        return gl, gv

    def llave(self, R, alto, bajo):
        """Ida en casa del peor sembrado, vuelta en casa del mejor. Devuelve el ganador (N,)."""
        g1b, g1a = self.partido(R, bajo, alto)
        g2a, g2b = self.partido(R, alto, bajo)
        ga, gb = g1a + g2a, g1b + g2b
        moneda = self.rng.random(R.shape[0]) < 0.5
        return np.where(ga > gb, alto, np.where(gb > ga, bajo, np.where(moneda, alto, bajo)))

    def grupo(self, R, g, puesto):
        """g: (N, 4) índices de equipo; puesto: (N, T) puesto en la tabla (0 = primero)."""
        n = R.shape[0]
        fila = np.arange(n)
        pts = np.zeros((n, 4)); dg = np.zeros((n, 4)); gf = np.zeros((n, 4))
        for i in range(4):
            for j in range(4):
                if i == j:
                    continue
                gl, gv = self.partido(R, g[:, i], g[:, j])
                pts[:, i] += np.where(gl > gv, 3, np.where(gl == gv, 1, 0))
                pts[:, j] += np.where(gv > gl, 3, np.where(gl == gv, 1, 0))
                dg[:, i] += gl - gv; dg[:, j] += gv - gl
                gf[:, i] += gl; gf[:, j] += gv
        pos = np.stack([puesto[fila, g[:, i]] for i in range(4)], axis=1)
        clave = pts * 1e6 + (dg + 500) * 1e3 + gf - pos * 1e-3
        return g[fila, np.argmax(clave, axis=1)]

    def tabla(self, R, fixture, T):
        """Simula la fase regular. Devuelve el orden (N, T) de índices, del primero al último."""
        n = R.shape[0]
        pts = np.zeros((n, T)); dg = np.zeros((n, T)); gf = np.zeros((n, T))
        fila = np.arange(n)
        for h, a in fixture:
            hh = np.full(n, h); aa = np.full(n, a)
            gl, gv = self.partido(R, hh, aa)
            pts[:, h] += np.where(gl > gv, 3, np.where(gl == gv, 1, 0))
            pts[:, a] += np.where(gv > gl, 3, np.where(gl == gv, 1, 0))
            dg[:, h] += gl - gv; dg[:, a] += gv - gl
            gf[:, h] += gl; gf[:, a] += gv
        clave = pts * 1e6 + (dg + 500) * 1e3 + gf + self.rng.random((n, T)) * 0.5
        del fila
        return np.argsort(-clave, axis=1)

    def playoffs_desde_orden(self, R, orden, llaves: bool):
        """orden: (N, T). Sorteo y playoffs. Devuelve el campeón (N,)."""
        n, T = orden.shape
        fila = np.arange(n)
        puesto = np.empty_like(orden)
        puesto[fila[:, None], orden] = np.arange(T)[None, :]
        if llaves:
            sembrados = orden[:, :4]
            rivales = orden[:, 4:8][fila[:, None], np.argsort(self.rng.random((n, 4)), axis=1)]
            w = [self.llave(R, sembrados[:, i], rivales[:, i]) for i in range(4)]
            s1 = self._mejor(puesto, w[0], w[3]); s2 = self._mejor(puesto, w[1], w[2])
            f1 = self.llave(R, s1[0], s1[1]); f2 = self.llave(R, s2[0], s2[1])
            alto, bajo = self._mejor(puesto, f1, f2)
            return self.llave(R, alto, bajo)
        cambia = self.rng.random((n, 3)) < 0.5
        A = [orden[:, 0]]; B = [orden[:, 1]]
        for k, (p, q) in enumerate([(2, 3), (4, 5), (6, 7)]):
            A.append(np.where(cambia[:, k], orden[:, q], orden[:, p]))
            B.append(np.where(cambia[:, k], orden[:, p], orden[:, q]))
        ga = self.grupo(R, np.stack(A, axis=1), puesto)
        gb = self.grupo(R, np.stack(B, axis=1), puesto)
        alto, bajo = self._mejor(puesto, ga, gb)
        return self.llave(R, alto, bajo)

    @staticmethod
    def _mejor(puesto, x, y):
        fila = np.arange(len(x))
        px, py = puesto[fila, x], puesto[fila, y]
        return np.where(px < py, x, y), np.where(px < py, y, x)


# ----------------------------------------------------------------------------- datos de cada torneo
def tabla_real(ms):
    T = defaultdict(lambda: [0, 0, 0])
    for r in ms:
        if r["goles_local"] == "":
            continue
        gl, gv = int(r["goles_local"]), int(r["goles_visitante"])
        for e, a, b in ((r["local_id"], gl, gv), (r["visitante_id"], gv, gl)):
            T[e][0] += 3 if a > b else (1 if a == b else 0)
            T[e][1] += a - b
            T[e][2] += a
    return sorted(T, key=lambda e: (-T[e][0], -T[e][1], -T[e][2]))


def componentes(pares):
    padre = {}
    def raiz(x):
        padre.setdefault(x, x)
        while padre[x] != x:
            x = padre[x]
        return x
    for a, b in pares:
        padre[raiz(a)] = raiz(b)
    grupos = defaultdict(set)
    for x in list(padre):
        grupos[raiz(x)].add(x)
    return [sorted(g) for g in grupos.values()]


def campeon_real(torneos_csv, t):
    for r in torneos_csv:
        if r["torneo"] == t:
            return r["campeon_id"]
    return ""


def finalistas(ms):
    f = [r for r in ms if r["fase"] == "final"]
    if not f:  # en la era de llaves la final está en fase "playoff" (ronda "Final ...")
        idx = [i for i, r in enumerate(ms) if r["fase"] == "playoff" and r["ronda"].startswith("Final")]
        f = ms[idx[0]: idx[0] + 2]
    f = sorted(f, key=lambda r: r["fecha"])
    return f[0], f[1]


# ----------------------------------------------------------------------------- métricas
def resumen(registros, nombre, ref_nombre):
    """registros: lista de dicts con p (dict equipo->prob), campeon, ref (prob ingenua del campeón),
    n_ref (cuántos equipos en la referencia)."""
    ll = [-math.log(max(r["p"].get(r["campeon"], 0), 1e-4)) for r in registros]
    llr = [-math.log(r["ref"]) for r in registros]
    br = [sum((p - (e == r["campeon"])) ** 2 for e, p in r["p"].items()) for r in registros]
    brr = [(1 - r["ref"]) ** 2 + (r["n_ref"] - 1) * r["ref"] ** 2 for r in registros]
    rank = [1 + sum(p > r["p"].get(r["campeon"], 0) for p in r["p"].values()) for r in registros]
    pc = [r["p"].get(r["campeon"], 0) for r in registros]
    rnd = random.Random(1)
    difs = [a - b for a, b in zip(ll, llr)]
    boots = sorted(sum(rnd.choice(difs) for _ in difs) / len(difs) for _ in range(5000))
    n = len(registros)
    lineas = [
        f"{nombre} (n={n} torneos)",
        f"   log-loss del campeón real:  modelo {sum(ll)/n:.3f}   {ref_nombre} {sum(llr)/n:.3f}"
        f"   (dif {sum(difs)/n:+.3f}, IC 95% {boots[125]:+.3f} a {boots[4874]:+.3f}; negativo = mejor)",
        f"   Brier multiclase:           modelo {sum(br)/n:.3f}   {ref_nombre} {sum(brr)/n:.3f}",
        f"   prob. media que le dio al campeón real: {sum(pc)/n:.1%}  (referencia {sum(r['ref'] for r in registros)/n:.1%})",
        f"   puesto del campeón real en el ranking del modelo: medio {sum(rank)/n:.1f}, mediana "
        f"{sorted(rank)[n//2]}, fue el favorito {sum(x == 1 for x in rank)} veces, top 3 {sum(x <= 3 for x in rank)} veces",
    ]
    return lineas, rank


def calibracion(registros, cortes):
    filas = []
    for lo, hi in zip(cortes[:-1], cortes[1:]):
        ps = [(p, e == r["campeon"]) for r in registros for e, p in r["p"].items() if lo <= p < hi]
        if not ps:
            continue
        filas.append((lo, hi, len(ps), sum(p for p, _ in ps), sum(y for _, y in ps)))
    return filas


# ----------------------------------------------------------------------------- principal
def main():
    rows = cargar_partidos()
    torneos_csv = list(csv.DictReader(open(DATA / "torneos.csv", encoding="utf-8")))
    inicio, antes, Rfin = elo_con_fotos(rows)
    _, Rref = correr_elo(rows, K, H, C, NUEVO)
    assert all(abs(Rfin[e] - Rref[e]) < 1e-6 for e in Rref), "el Elo no coincide con elo.py"

    sal, _ = correr_elo(rows, K, H, C, NUEVO)
    theta = ajustar_logit([(d, y) for d, y, _ in evaluables(sal, range(2016, 2021))])
    marc = [[], [], []]
    for r in rows:
        if 2015 <= r["anio"] <= 2020 and r["gl"] is not None and not r["adj"]:
            marc[resultado(r["gl"], r["gv"])].append((r["gl"], r["gv"]))
    rng = np.random.default_rng(SEED)
    sim = Sim(theta, marc, rng)

    torneos = []
    for r in rows:
        if r["torneo"] not in torneos:
            torneos.append(r["torneo"])

    salida_csv, reg = [], {"inicio": [], "playoffs": [], "final": []}
    for t in torneos:
        ms = [r for r in rows if r["torneo"] == t and r["fase"] in TITULO]
        reg_ms = [r for r in ms if r["fase"] == "regular"]
        equipos = sorted({r["local_id"] for r in reg_ms} | {r["visitante_id"] for r in reg_ms})
        ix = {e: i for i, e in enumerate(equipos)}
        T = len(equipos)
        llaves = t in FORMATO_LLAVES
        camp = campeon_real(torneos_csv, t)

        # 1) desde el inicio
        R0 = np.array([inicio[t][e] for e in equipos])
        R = np.tile(R0, (N, 1))
        fixture = [(ix[r["local_id"]], ix[r["visitante_id"]]) for r in reg_ms]
        orden = sim.tabla(R, fixture, T)
        top8 = np.bincount(orden[:, :8].ravel(), minlength=T) / N
        champ = sim.playoffs_desde_orden(R, orden, llaves)
        p_ini = np.bincount(champ, minlength=T) / N

        # 2) desde el inicio de los playoffs, con tabla, llaves o grupos reales
        po = [r for r in ms if r["fase"] != "regular"]
        po.sort(key=lambda r: r["fecha"])
        real_orden = tabla_real(reg_ms)
        puesto_real = {e: i for i, e in enumerate(real_orden)}
        primero = po[0]["id_partido"] if po else None
        foto = antes[primero] if primero else None
        if t == "2026-II":   # sin cuadrangulares en los datos: Elo al cierre de la fase regular
            foto = antes[po[0]["id_partido"]]
        Rp = np.tile(np.array([foto[e] for e in equipos]), (N, 1))
        puesto = np.tile(np.array([puesto_real[e] for e in equipos]), (N, 1))
        if llaves:
            qf = [r for r in po if r["fase"] == "playoff" and r["ronda"].startswith("Quarterfinals")] \
                or [r for r in po if "CUARTOS" in r["ronda"]]
            pares = sorted({tuple(sorted((r["local_id"], r["visitante_id"]), key=puesto_real.get)) for r in qf},
                           key=lambda p: puesto_real[p[0]])
            semis = [r for r in po if r["ronda"].startswith("Semifinals") or "SEMIFINAL" in r["ronda"]]
            # qué llaves de cuartos se cruzan en semis
            de_llave = {e: k for k, p in enumerate(pares) for e in p}
            cruces = sorted({tuple(sorted((de_llave[r["local_id"]], de_llave[r["visitante_id"]]))) for r in semis})
            w = [sim.llave(Rp, np.full(N, ix[a]), np.full(N, ix[b])) for a, b in pares]
            sf = []
            for i, j in cruces:
                alto, bajo = Sim._mejor(puesto, w[i], w[j])
                sf.append(sim.llave(Rp, alto, bajo))
            alto, bajo = Sim._mejor(puesto, sf[0], sf[1])
            champ_p = sim.llave(Rp, alto, bajo)
            clasif = sorted({e for p in pares for e in p})
        else:
            if t == "2026-II":
                grupos = GRUPOS_2026_II
            else:
                cuad = [r for r in po if r["fase"] == "playoff"]
                grupos = componentes([(r["local_id"], r["visitante_id"]) for r in cuad])
            assert len(grupos) == 2 and all(len(g) == 4 for g in grupos), (t, grupos)
            gw = [sim.grupo(Rp, np.tile(np.array([ix[e] for e in g]), (N, 1)), puesto) for g in grupos]
            alto, bajo = Sim._mejor(puesto, gw[0], gw[1])
            champ_p = sim.llave(Rp, alto, bajo)
            clasif = sorted(e for g in grupos for e in g)
        p_po = np.bincount(champ_p, minlength=T) / N

        # 3) solo la final
        ida, vuelta = finalistas(ms)
        Rf = np.tile(np.array([antes[ida["id_partido"]][e] for e in equipos]), (N, 1))
        alto, bajo = ix[vuelta["local_id"]], ix[ida["local_id"]]
        champ_f = sim.llave(Rf, np.full(N, alto), np.full(N, bajo))
        p_fin = np.bincount(champ_f, minlength=T) / N

        reg["inicio"].append({"torneo": t, "p": dict(zip(equipos, p_ini)), "campeon": camp,
                              "ref": 1 / T, "n_ref": T,
                              "top8": [(top8[ix[e]], e in clasif, 8 / T) for e in equipos]})
        reg["playoffs"].append({"torneo": t, "p": {e: p_po[ix[e]] for e in clasif}, "campeon": camp,
                                "ref": 1 / 8, "n_ref": 8})
        reg["final"].append({"torneo": t, "p": {e: p_fin[ix[e]] for e in (vuelta["local_id"], ida["local_id"])},
                             "campeon": camp, "ref": 1 / 2, "n_ref": 2})
        for e in equipos:
            i = ix[e]
            salida_csv.append([t, e, round(inicio[t][e], 1), round(top8[i], 4), round(p_ini[i], 4),
                               round(foto[e], 1), round(p_po[i], 4) if e in clasif else "",
                               round(p_fin[i], 4) if e in (vuelta["local_id"], ida["local_id"]) else "",
                               int(e == camp)])
        fav = equipos[int(np.argmax(p_ini))]
        print(f"{t}: campeón {camp:<14} P(inicio) {p_ini[ix[camp]]:5.1%}  P(playoffs) {p_po[ix[camp]]:5.1%}  "
              f"P(final) {p_fin[ix[camp]]:5.1%}   favorito al inicio: {fav} {p_ini.max():.1%}", flush=True)

    with open(DATA / "campeon_probabilidades.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["torneo", "equipo_id", "elo_inicio", "p_top8_inicio", "p_titulo_inicio",
                    "elo_playoffs", "p_titulo_playoffs", "p_titulo_final", "campeon"])
        w.writerows(salida_csv)

    out = [f"Simulación Monte Carlo de campeón con el Elo base (N={N:,} por torneo y versión; "
           f"K={K:g}, H={H:g}, c={C}, nuevo={NUEVO:g}; logit {[round(x, 3) for x in theta]})", ""]
    refs = {"inicio": "todos iguales (1/20)", "playoffs": "clasificados iguales (1/8)", "final": "50/50"}
    for v in ("inicio", "playoffs", "final"):
        for nombre, sub in (("23 torneos 2015-I a 2026-II", reg[v]),
                            ("prueba 2021-I a 2026-II (fuera de la muestra de ajuste)",
                             [r for r in reg[v] if r["torneo"] >= "2021"])):
            lin, rank = resumen(sub, f"[{v}] {nombre}", refs[v])
            out += lin
        out.append("   puesto del campeón por torneo: " + ", ".join(
            f"{r['torneo']}:{k}" for r, k in zip(reg[v], resumen(reg[v], '', '')[1])))
        out.append("")
    t8 = [x for r in reg["inicio"] for x in r["top8"]]
    b_m = sum((p - y) ** 2 for p, y, _ in t8) / len(t8)
    b_r = sum((q - y) ** 2 for _, y, q in t8) / len(t8)
    out.append(f"¿Quién entra a los 8? (desde el inicio, {len(t8)} equipo-torneo): Brier modelo {b_m:.3f} "
               f"vs {b_r:.3f} de darle 8/20 a todos")
    for lo, hi in ((0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.01)):
        sub = [(p, y) for p, y, _ in t8 if lo <= p < hi]
        if sub:
            out.append(f"   P(top 8) {lo:.0%}–{min(hi, 1):.0%}: n={len(sub):>3}  esperado "
                       f"{sum(p for p, _ in sub):5.1f}  real {sum(y for _, y in sub):>3}")
    out.append("")
    for v, cortes in (("inicio", [0, 0.02, 0.05, 0.1, 0.15, 0.25, 1.01]),
                      ("playoffs", [0, 0.08, 0.12, 0.16, 0.22, 0.35, 1.01]),
                      ("final", [0, 0.4, 0.5, 0.6, 1.01])):
        out.append(f"Calibración [{v}] (todos los equipo-torneo; esperado = suma de probabilidades):")
        out.append("   rango de prob.     n   títulos esperados   títulos reales")
        for lo, hi, n, esp, obs in calibracion(reg[v], cortes):
            out.append(f"   {lo:>5.0%} – {min(hi, 1):>4.0%}  {n:>5}   {esp:>16.1f}   {obs:>14d}")
        out.append("")
    t = "2026-II"
    for v in ("inicio", "playoffs", "final"):
        r = [x for x in reg[v] if x["torneo"] == t][0]
        top = sorted(r["p"].items(), key=lambda kv: -kv[1])[:5]
        out.append(f"{t} [{v}]: Santa Fe {r['p'].get('santa_fe', 0):.1%}; top: "
                   + ", ".join(f"{e} {p:.1%}" for e, p in top))
    texto = "\n".join(out)
    print("\n" + texto)
    (DATA / "campeon_resultado.txt").write_text(texto + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
