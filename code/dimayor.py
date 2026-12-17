"""Normaliza los CSV del scraper de la Dimayor (Juan Pablo) al catálogo de equipos.

Entrada: raw_dimayor/partidos.csv y raw_dimayor/eventos.csv, de la descarga masiva 2024-2026
         que corrió en su Colab el 17/12/2026 (celda "Descarga masiva", 23 fases).
         raw_dimayor/parcial_2026-10/ guarda los CSV viejos (solo 2026-II, octubre), ya reemplazados.
Salida:  data/partidos_dimayor.csv con las mismas columnas que data/partidos_rsssf.csv
         (más match_api_id), para poder unir las dos fuentes.

Decisiones:
  * torneo: "Apertura" o " I " en el nombre de la competición -> AAAA-I; "Clausura" o " II " -> AAAA-II.
  * fase: se deduce del nombre de la fase (la columna es_regular viene en True para las fases de
    eliminación de 2026, así que no sirve). Cuadrangulares, cuartos y semifinales -> "playoff";
    final -> "final"; el resto -> "regular". Son los mismos valores que usa RSSSF.
  * adjudicado: cuando el marcador del calendario (3-0 / 0-3) no coincide con los goles que suman los
    eventos, el partido se ganó en mesa. El marcador oficial queda en goles_*, y lo que pasó en la
    cancha (contado desde los eventos) en goles_*_cancha, igual que en los datos de RSSSF.
  * Un partido sin eventos se queda con el marcador del calendario (pasa con la vuelta de la final
    2026-II, jugada el 16/12/2026, que aún no tenía eventos cargados).
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw_dimayor"
OUT = ROOT / "data"

# Nombre exacto en la Dimayor -> equipo_id del catálogo (code/build_dataset.py)
DIMAYOR_A_ID = {
    "Alianza Valledupar F.C.": "alianza_petrolera",
    "América de Cali": "america",
    "Atlético Bucaramanga": "bucaramanga",
    "Atlético Nacional": "nacional",
    "Boyacá Chicó F.C.": "boyaca_chico",
    "Cúcuta Deportivo": "cucuta",
    "Deportes Tolima": "tolima",
    "Deportivo Cali": "cali",
    "Deportivo Pasto": "pasto",
    "Deportivo Pereira": "pereira",
    "Envigado F.C.": "envigado",
    "Fortaleza": "fortaleza",
    "Independiente Medellín": "medellin",
    "Independiente Santa Fe": "santa_fe",
    "Internacional de Bogotá": "la_equidad",
    "Jaguares F.C.": "jaguares",
    "Junior F.C.": "junior",
    "Llaneros F.C.": "llaneros",
    "Millonarios F.C.": "millonarios",
    "Once Caldas DAF": "once_caldas",
    "Patriotas F.C.": "patriotas",
    "Unión Magdalena": "magdalena",
    "Águilas Doradas": "aguilas_doradas",
}

A_FAVOR = {"GOAL", "PENALTY"}   # suman para el equipo del jugador
EN_CONTRA = {"OWN_GOAL"}        # suman para el rival
TANDA = {"PENALTY_GOAL"}        # goles en la tanda de penales (fase_partido = PEN)


def limpio(nombre: str) -> str:
    return " ".join(nombre.replace("\xa0", " ").split())


def torneo_de(competicion: str, anio: str) -> str:
    c = f" {competicion.upper()} "
    if "APERTURA" in c or " I " in c:
        return f"{anio}-I"
    if "CLAUSURA" in c or " II " in c:
        return f"{anio}-II"
    raise SystemExit(f"No sé a qué torneo pertenece la competición: {competicion}")


def fase_de(fase: str) -> str:
    f = fase.upper()
    if "CUADRANGULAR" in f or "GRUPO" in f or "CUARTOS" in f or "SEMIFINAL" in f:
        return "playoff"
    if "FINAL" in f:
        return "final"
    return "regular"


def goles_por_eventos() -> tuple[dict, dict, set]:
    marcador = defaultdict(lambda: [0, 0])
    tanda = defaultdict(lambda: [0, 0])
    con_eventos = set()
    for e in csv.DictReader(open(RAW / "eventos.csv", encoding="utf-8")):
        m, local = e["match_api_id"], e["es_local"] == "True"
        con_eventos.add(m)
        if e["tipo"] in A_FAVOR and e["fase_partido"] != "PEN":
            marcador[m][0 if local else 1] += 1
        elif e["tipo"] in EN_CONTRA:
            marcador[m][1 if local else 0] += 1
        elif e["tipo"] in TANDA:
            tanda[m][0 if local else 1] += 1
    return marcador, tanda, con_eventos


def cargar() -> list[dict]:
    path = RAW / "partidos.csv"
    if not path.exists():
        return []
    marcador, tanda, con_eventos = goles_por_eventos()
    crudos = list(csv.DictReader(open(path, encoding="utf-8")))
    crudos.sort(key=lambda r: (r["fecha"], r["hora"], r["match_api_id"]))
    orden: dict[str, int] = defaultdict(int)
    filas = []
    for r in crudos:
        loc, vis = limpio(r["local"]), limpio(r["visitante"])
        for nombre in (loc, vis):
            if nombre not in DIMAYOR_A_ID:
                raise SystemExit(f"Equipo de la Dimayor sin id en el catálogo: {nombre!r}")
        t = torneo_de(r["competition"], r["anio"])
        m = r["match_api_id"]
        jugado = r["estado"] == "finalizado"
        gl = r["goles_local"] if jugado else ""
        gv = r["goles_visitante"] if jugado else ""
        adj, glc, gvc, nota = 0, "", "", ""
        if jugado and m in con_eventos and marcador[m] != [int(gl), int(gv)]:
            if {int(gl), int(gv)} == {0, 3}:
                adj, (glc, gvc) = 1, marcador[m]
                nota = f"adjudicado; en cancha {glc}-{gvc} según eventos"
            else:
                nota = f"OJO: eventos suman {marcador[m][0]}-{marcador[m][1]}"
        if jugado and m not in con_eventos:
            nota = "sin eventos cargados; marcador del calendario"
        if r["estado"] != "finalizado":
            nota = f"estado en la Dimayor: {r['estado']}"
        pl, pv = (tanda[m] if m in tanda else ("", ""))
        filas.append({
            "id_partido": f"D{m}",
            "temporada": int(r["anio"]),
            "torneo": t,
            "fase": fase_de(r["phase"]),
            "ronda": limpio(r["phase"]),
            "fecha": r["fecha"],
            "local_id": DIMAYOR_A_ID[loc],
            "visitante_id": DIMAYOR_A_ID[vis],
            "local_fuente": loc,
            "visitante_fuente": vis,
            "goles_local": gl,
            "goles_visitante": gv,
            "prorroga": 0,
            "penales_local": pl,
            "penales_visitante": pv,
            "adjudicado": adj,
            "goles_local_cancha": glc,
            "goles_visitante_cancha": gvc,
            "nota": nota,
            "orden_en_torneo": orden[t],
            "fuente": "dimayor.com.co (scraper de Juan Pablo, 17/12/2026)",
            "match_api_id": m,
        })
        orden[t] += 1
    return filas


def main() -> None:
    filas = cargar()
    with open(OUT / "partidos_dimayor.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0].keys()))
        w.writeheader()
        w.writerows(filas)
    jug = sum(f["goles_local"] != "" for f in filas)
    print(f"Dimayor: {len(filas)} partidos ({jug} jugados), torneos {sorted({f['torneo'] for f in filas})}")
    for f in filas:
        if f["nota"]:
            print(f"   {f['torneo']} {f['fecha']} {f['local_id']}-{f['visitante_id']}: {f['nota']}")


if __name__ == "__main__":
    main()
