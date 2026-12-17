"""Cruza 2024 entre las dos fuentes: RSSSF (data/partidos_rsssf.csv) y la Dimayor (data/partidos_dimayor.csv).

Son fuentes independientes: si los marcadores coinciden partido a partido, cada una valida a la otra.
Llave del cruce: (torneo, local, visitante, fase regular o no). En la fase regular cada par se cruza
una vez en un sentido; en cuadrangulares y finales, ida y vuelta, así que la llave es única.
Salida: data/validacion_2024.txt
"""
from __future__ import annotations

import csv
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"


def llave(r):
    return (r["torneo"], r["local_id"], r["visitante_id"], r["fase"] == "regular")


def main() -> None:
    rs = [r for r in csv.DictReader(open(DATA / "partidos_rsssf.csv", encoding="utf-8")) if r["temporada"] == "2024"]
    dm = [r for r in csv.DictReader(open(DATA / "partidos_dimayor.csv", encoding="utf-8")) if r["temporada"] == "2024"]
    R = {llave(r): r for r in rs}
    D = {llave(r): r for r in dm}
    assert len(R) == len(rs) and len(D) == len(dm), "llave repetida"
    lineas = [f"RSSSF 2024: {len(rs)} partidos; Dimayor 2024: {len(dm)} partidos"]
    solo_r = sorted(set(R) - set(D))
    solo_d = sorted(set(D) - set(R))
    iguales, distintos = 0, []
    for k in sorted(set(R) & set(D)):
        a, b = R[k], D[k]
        ma = (a["goles_local"], a["goles_visitante"])
        mb = (b["goles_local"], b["goles_visitante"])
        if ma == mb and a["adjudicado"] == str(b["adjudicado"]):
            iguales += 1
        else:
            distintos.append((k, ma, a["adjudicado"], a["nota"], mb, b["adjudicado"], b["nota"]))
    lineas.append(f"Coinciden: {iguales} de {len(set(R) & set(D))} partidos cruzados")
    lineas.append(f"Solo en RSSSF: {len(solo_r)}; solo en la Dimayor: {len(solo_d)}")
    for k in solo_r:
        lineas.append(f"   solo RSSSF: {k} {R[k]['ronda']}")
    for k in solo_d:
        lineas.append(f"   solo Dimayor: {k} {D[k]['ronda']}")
    for k, ma, aa, na, mb, ab, nb in distintos:
        lineas.append(f"   DISTINTO {k}: RSSSF {ma} adj={aa} {na!r} | Dimayor {mb} adj={ab} {nb!r}")
    txt = "\n".join(lineas)
    (DATA / "validacion_2024.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
