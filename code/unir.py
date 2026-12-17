"""Une las dos fuentes en una sola tabla de partidos 2015-2026.

  * 2015-I a 2024-II: RSSSF (data/partidos_rsssf.csv). 2024 está en las dos fuentes y coincide
    partido a partido (ver data/validacion_2024.txt); se deja RSSSF porque trae el Nacional-Tolima
    de 2024-I que la Dimayor tiene sin marcador.
  * 2025-I en adelante: la Dimayor (data/partidos_dimayor.csv), que trae match_api_id para cruzar
    con eventos, alineaciones, cuerpo técnico y árbitros.

Salidas: data/partidos.csv (la tabla que usa el Elo) y data/torneos.csv con los torneos de la Dimayor
agregados (campeón = quien gana la final en el global; si hay empate, la tanda de la vuelta).
Correr después de build_dataset.py y dimayor.py.
"""
from __future__ import annotations

import csv
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
DESDE_DIMAYOR = 2025

# Correcciones manuales verificadas en prensa (la Dimayor aún no carga los eventos de ese partido).
# 2026-II, vuelta de la final (16/12/2026, Bucaramanga 1-3 Santa Fe, global 3-3): Santa Fe ganó 4-3
# en penales. Fuentes: Canal Trece, Infobae y Minuto30 (consultadas el 17/12/2026).
PENALES_MANUALES = {("2026-II", "2026-12-16", "bucaramanga", "santa_fe"): (3, 4,
    "penales 3-4 según prensa (canaltrece.com.co, infobae.com, minuto30.com, 17/12/2026)")}


def campeon(final: list[dict]) -> tuple[str, str]:
    if len(final) != 2 or any(f["goles_local"] == "" for f in final):
        return "", "final incompleta"
    ida, vuelta = sorted(final, key=lambda f: f["fecha"])
    a, b = vuelta["local_id"], vuelta["visitante_id"]
    ga = int(vuelta["goles_local"]) + int(ida["goles_visitante"])
    gb = int(vuelta["goles_visitante"]) + int(ida["goles_local"])
    if ga != gb:
        return (a if ga > gb else b), f"global {ga}-{gb}"
    if vuelta["penales_local"] != "":
        pa, pb = int(vuelta["penales_local"]), int(vuelta["penales_visitante"])
        return (a if pa > pb else b), f"global {ga}-{gb}, penales {pa}-{pb}"
    return "", f"global {ga}-{gb}; la tanda no está en los eventos de la Dimayor"


def main() -> None:
    rs = list(csv.DictReader(open(DATA / "partidos_rsssf.csv", encoding="utf-8")))
    dm = list(csv.DictReader(open(DATA / "partidos_dimayor.csv", encoding="utf-8")))
    cols = ["id_partido", "temporada", "torneo", "fase", "ronda", "fecha", "local_id", "visitante_id",
            "local_fuente", "visitante_fuente", "goles_local", "goles_visitante", "prorroga",
            "penales_local", "penales_visitante", "adjudicado", "goles_local_cancha",
            "goles_visitante_cancha", "nota", "orden_en_torneo", "fuente", "match_api_id"]
    filas = []
    for r in rs:
        if int(r["temporada"]) < DESDE_DIMAYOR:
            r = dict(r, local_fuente=r.pop("local_rsssf"), visitante_fuente=r.pop("visitante_rsssf"), match_api_id="")
            filas.append(r)
    filas += [r for r in dm if int(r["temporada"]) >= DESDE_DIMAYOR]
    for r in filas:
        k = (r["torneo"], r["fecha"], r["local_id"], r["visitante_id"])
        if k in PENALES_MANUALES and r["penales_local"] == "":
            pl, pv, nota = PENALES_MANUALES[k]
            r["penales_local"], r["penales_visitante"] = str(pl), str(pv)
            r["nota"] = (r["nota"] + "; " if r["nota"] else "") + nota
    dm = [r for r in filas if int(r["temporada"]) >= DESDE_DIMAYOR]
    with open(DATA / "partidos.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(filas)

    torneos = [t for t in csv.DictReader(open(DATA / "torneos.csv", encoding="utf-8"))
               if t["fuente"].startswith("https://rsssf")]
    for t in sorted({r["torneo"] for r in dm if int(r["temporada"]) >= DESDE_DIMAYOR}):
        ms = [r for r in dm if r["torneo"] == t]
        c, como = campeon([r for r in ms if r["fase"] == "final"])
        torneos.append({"torneo": t, "campeon_id": c, "partidos": len(ms),
                        "partidos_fase_regular": sum(r["fase"] == "regular" for r in ms),
                        "tabla_valida": "", "fuente": f"dimayor.com.co ({como})"})
    with open(DATA / "torneos.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(torneos[0].keys()))
        w.writeheader()
        w.writerows(torneos)
    print(f"{len(filas)} partidos en data/partidos.csv, {len({r['torneo'] for r in filas})} torneos")
    for t in torneos[-4:]:
        print("  ", t["torneo"], t["campeon_id"] or "?", t["partidos"], t["fuente"])


if __name__ == "__main__":
    main()
