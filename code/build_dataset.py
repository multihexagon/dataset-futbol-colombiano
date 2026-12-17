"""Arma los CSV limpios a partir de raw_rsssf/*.txt.

Salidas en data/:
    partidos_rsssf.csv  un partido por fila, con ids de equipo canónicos
    equipos.csv         catálogo de equipos: id canónico + todos los nombres con que aparece
    torneos.csv         un torneo por fila: campeón, cuántos partidos y si la tabla cuadró

Uso:  python3 code/build_dataset.py
Solo usa la librería estándar de Python.
"""
from __future__ import annotations

import csv
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from parse_rsssf import parse_file  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw_rsssf"
OUT = ROOT / "data"

# Catálogo canónico. Clave = nombre corto de RSSSF. Un mismo club puede tener varios nombres
# cortos a lo largo del tiempo (p.ej. Águilas Doradas se mudó de Pereira a Rionegro en 2016).
# "otros" son nombres oficiales o comunes que pueden aparecer en otras fuentes (Dimayor,
# prensa). Los de la Dimayor se confirman cuando crucemos con tu dataset.
CATALOGO = {
    "alianza_petrolera": ("Alianza Petrolera / Alianza FC (Valledupar)", ["Alianza Petrolera", "Alianza"], ["Alianza FC"]),
    "america": ("América de Cali", ["América"], ["América de Cali"]),
    "boyaca_chico": ("Boyacá Chicó", ["Boyacá Chicó"], ["Boyacá Chicó FC"]),
    "bucaramanga": ("Atlético Bucaramanga", ["Bucaramanga"], ["Atlético Bucaramanga"]),
    "cali": ("Deportivo Cali", ["Cali"], ["Deportivo Cali"]),
    "cucuta": ("Cúcuta Deportivo", ["Cúcuta"], ["Cúcuta Deportivo"]),
    "envigado": ("Envigado FC", ["Envigado"], ["Envigado"]),
    "fortaleza": ("Fortaleza CEIF", ["Fortaleza"], ["Fortaleza FC", "Fortaleza CEIF"]),
    "huila": ("Atlético Huila", ["Huila"], ["Atlético Huila"]),
    "jaguares": ("Jaguares de Córdoba", ["Jaguares"], ["Jaguares FC"]),
    "junior": ("Junior de Barranquilla", ["Junior"], ["Atlético Junior", "Junior FC"]),
    "la_equidad": ("La Equidad / Internacional de Bogotá", ["La Equidad"], ["Internacional de Bogotá", "Inter de Bogotá", "La Equidad Seguros"]),
    "leones": ("Leones FC", ["Leones"], ["Leones FC"]),
    "magdalena": ("Unión Magdalena", ["Magdalena"], ["Unión Magdalena"]),
    "medellin": ("Independiente Medellín", ["Medellín"], ["DIM", "Independiente Medellín"]),
    "millonarios": ("Millonarios", ["Millonarios"], ["Millonarios FC"]),
    "nacional": ("Atlético Nacional", ["Nacional"], ["Atlético Nacional"]),
    "once_caldas": ("Once Caldas", ["Once Caldas"], ["Once Caldas"]),
    "pasto": ("Deportivo Pasto", ["Pasto"], ["Deportivo Pasto"]),
    "patriotas": ("Patriotas Boyacá", ["Patriotas"], ["Patriotas FC", "Patriotas Boyacá"]),
    "pereira": ("Deportivo Pereira", ["Pereira"], ["Deportivo Pereira"]),
    "quindio": ("Deportes Quindío", ["Quindío"], ["Deportes Quindío"]),
    "aguilas_doradas": ("Águilas Doradas", ["Águilas Doradas", "Rionegro Águilas"], ["Águilas Doradas Rionegro", "Rionegro Águilas"]),
    "santa_fe": ("Independiente Santa Fe", ["Santa Fe"], ["Independiente Santa Fe"]),
    "tigres": ("Tigres FC", ["Tigres"], ["Tigres FC"]),
    "tolima": ("Deportes Tolima", ["Tolima"], ["Deportes Tolima"]),
    "cortulua": ("Cortuluá", ["Tuluá"], ["Cortuluá", "Corporación Tuluá"]),
    "uniautonoma": ("Uniautónoma", ["Uniautónoma"], ["Uniautónoma FC"]),
    "llaneros": ("Llaneros FC", ["Llaneros"], ["Llaneros FC"]),
}
CORTO_A_ID = {corto: cid for cid, (_, cortos, _) in CATALOGO.items() for corto in cortos}


def torneos_en_orden() -> list[Path]:
    return sorted(RAW.glob("[0-9][0-9][0-9][0-9].txt"))


def main() -> None:
    OUT.mkdir(exist_ok=True)
    filas, resumen = [], []
    largos: dict[str, set[str]] = {}
    n = 0
    for path in torneos_en_orden():
        fuente = f"https://rsssf.org/tablesc/col{path.stem}.html"
        for t, ms, ok, msgs, mapping in parse_file(path):
            anio = int(t.nombre[:4])
            for corto, largo in mapping.items():
                largos.setdefault(CORTO_A_ID[corto], set()).add(largo)
            for m in ms:
                for nombre in (m.local, m.visitante):
                    if nombre not in CORTO_A_ID:
                        raise SystemExit(f"{t.nombre}: equipo sin id en el catálogo: {nombre}")
                n += 1
                f = date(anio, m.mes, m.dia).isoformat() if m.mes else ""
                filas.append({
                    "id_partido": f"R{n:05d}",
                    "temporada": anio,
                    "torneo": t.nombre,
                    "fase": m.fase,
                    "ronda": m.ronda,
                    "fecha": f,
                    "local_id": CORTO_A_ID[m.local],
                    "visitante_id": CORTO_A_ID[m.visitante],
                    "local_rsssf": m.local,
                    "visitante_rsssf": m.visitante,
                    "goles_local": "" if m.gl is None else m.gl,
                    "goles_visitante": "" if m.gv is None else m.gv,
                    "prorroga": int(m.prorroga),
                    "penales_local": "" if m.pen_l is None else m.pen_l,
                    "penales_visitante": "" if m.pen_v is None else m.pen_v,
                    "adjudicado": int(m.adjudicado),
                    "goles_local_cancha": "" if m.gl_cancha is None else m.gl_cancha,
                    "goles_visitante_cancha": "" if m.gv_cancha is None else m.gv_cancha,
                    "nota": m.nota,
                    "orden_en_torneo": m.orden,
                    "fuente": fuente,
                })
            resumen.append({
                "torneo": t.nombre,
                "campeon_id": CORTO_A_ID[t.champion],
                "partidos": len(ms),
                "partidos_fase_regular": sum(m.fase == "regular" for m in ms),
                "tabla_valida": int(ok),
                "fuente": fuente,
            })
            if not ok:
                print(f"OJO {t.nombre}: la tabla no cuadra -> {msgs}")

    cols = list(filas[0].keys())
    with open(OUT / "partidos_rsssf.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(filas)
    with open(OUT / "torneos.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(resumen[0].keys()))
        w.writeheader()
        w.writerows(resumen)
    from dimayor import DIMAYOR_A_ID, cargar as cargar_dimayor
    dim = cargar_dimayor()
    nombre_dim: dict[str, list[str]] = {}
    for nombre, cid in DIMAYOR_A_ID.items():
        nombre_dim.setdefault(cid, []).append(nombre)
    usados = {r["local_id"] for r in filas} | {r["visitante_id"] for r in filas} | \
             {r["local_id"] for r in dim} | {r["visitante_id"] for r in dim}
    with open(OUT / "equipos.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["equipo_id", "nombre", "alias_rsssf_corto", "alias_rsssf_largo", "otros_nombres", "nombre_dimayor"])
        for cid in sorted(usados):
            nombre, cortos, otros = CATALOGO[cid]
            w.writerow([cid, nombre, "; ".join(cortos), "; ".join(sorted(largos.get(cid, []))), "; ".join(otros), "; ".join(nombre_dim.get(cid, []))])
    print(f"{len(filas)} partidos, {len(resumen)} torneos, {len(usados)} equipos -> {OUT}")


if __name__ == "__main__":
    main()
