"""Parser de los textos de RSSSF transcritos en raw_rsssf/AAAA.txt.

Formato de cada archivo (lo armamos nosotros a partir de la página de RSSSF):
    ## 2015-I                  -> inicia un torneo
    names: A; B; C ...         -> nombres cortos que usa RSSSF en los marcadores de ese torneo
    table: 1.Nombre P G E P GF-GC Pts ...   -> tabla final de la fase regular (para validar)
    regular: Round 1 [Jan 30] Tuluá 1-1 Envigado ...   -> fase regular, texto tal cual
    playoff: Quarterfinals First Legs [May 20] ...      -> fase final, texto tal cual
    champion: Cali

Por qué así: el texto de la página llega "aplanado" (sin saltos de línea), así que
"Tolima 4-1 Boyacá Chicó Once Caldas 0-2 Medellín" es ambiguo. Con la lista de nombres
cortos del torneo partimos cada tramo de texto en nombres conocidos (programación
dinámica) y cualquier cosa que no encaje hace fallar el parseo en vez de inventar.

La validación fuerte: recalculamos la tabla de la fase regular a partir de los partidos
y la comparamos con la tabla que publica RSSSF. Si cuadra, los marcadores están bien.
"""
from __future__ import annotations

import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

MONTHS = {m: i for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)}

# Encabezados de fase que aparecen en el texto. El orden importa: primero los más largos.
HEADINGS = [
    r"Round \d+", r"Quarterfinals?", r"Semifinals?", r"Finals?", r"First [Ll]egs?", r"Second [Ll]egs?",
    r"Group [A-H]", r"Grupo [A-H]", r"Play-?off", r"Third Place", r"Repechaje", r"Matchday \d+",
    r"Fecha \d+", r"Clásicos?", r"Additional Round", r"Extra Round", r"Round of 16", r"Replay",
    r"Cuadrangulares", r"Finalisima", r"Final Stage", r"Quadrangular(?:s)?", r"Knockout Stage", r"Group Stage",
]
HEAD_RE = "|".join(f"(?:{h})" for h in HEADINGS)
TOKEN_RE = re.compile(
    rf"(?P<date>\[(?P<mon>Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) (?P<day>\d{{1,2}})(?:,[^\]]*)?\])"
    rf"|(?P<note>\[[^\]]*\])"
    rf"|(?P<score>(?<![\w-])\d+-\d+(?![\w-])|\bawd\b|\bn/p\b|\bppd\b)"
    rf"|(?P<head>\b(?:{HEAD_RE})\b)"
    rf"|(?P<text>[^\[\]]+?)(?=\[|(?<![\w-])\d+-\d+(?![\w-])|\bawd\b|\bn/p\b|\bppd\b|\b(?:{HEAD_RE})\b|$)"
)


@dataclass
class Match:
    torneo: str
    fase: str
    ronda: str
    mes: int | None
    dia: int | None
    local: str
    visitante: str
    gl: int | None
    gv: int | None
    nota: str = ""
    prorroga: bool = False
    pen_l: int | None = None
    pen_v: int | None = None
    adjudicado: bool = False
    gl_cancha: int | None = None   # marcador jugado en cancha si fue adjudicado
    gv_cancha: int | None = None
    orden: int = 0


@dataclass
class Torneo:
    nombre: str
    names: list[str] = field(default_factory=list)
    table: str = ""
    sections: list[tuple[str, str]] = field(default_factory=list)  # (fase, texto)
    champion: str = ""


def read_file(path: Path) -> list[Torneo]:
    torneos: list[Torneo] = []
    cur: Torneo | None = None
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("# "):
            continue
        if line.startswith("## "):
            cur = Torneo(line[3:].strip())
            torneos.append(cur)
            continue
        key, _, val = line.partition(":")
        key = key.strip()
        val = val.strip()
        assert cur is not None, f"{path}: línea fuera de torneo: {line[:60]}"
        if key == "names":
            cur.names = [n.strip() for n in val.split(";") if n.strip()]
        elif key == "table":
            cur.table = val
        elif key == "champion":
            cur.champion = val
        else:
            # cualquier otra clave es una sección de partidos: regular, playoff, groups, final...
            cur.sections.append((key, val))
    return torneos


def segment(chunk: str, names: list[str]) -> list[str]:
    """Parte un tramo de texto en una secuencia de nombres conocidos (DP, el menor número de nombres)."""
    words = chunk.split()
    if not words:
        return []
    known = {tuple(n.split()): n for n in names}
    maxlen = max(len(k) for k in known)
    n = len(words)
    best: list[list[str] | None] = [None] * (n + 1)
    best[0] = []
    for i in range(n):
        if best[i] is None:
            continue
        for L in range(1, min(maxlen, n - i) + 1):
            key = tuple(words[i:i + L])
            if key in known:
                cand = best[i] + [known[key]]
                if best[i + L] is None or len(cand) < len(best[i + L]):
                    best[i + L] = cand
    if best[n] is None:
        raise ValueError(f"No pude partir en nombres conocidos: {chunk!r}")
    return best[n]


def parse_section(t: Torneo, fase: str, text: str, start_order: int) -> list[Match]:
    stream: list[tuple[str, object]] = []
    for m in TOKEN_RE.finditer(text):
        if m.group("date"):
            stream.append(("date", (MONTHS[m.group("mon")], int(m.group("day")))))
        elif m.group("note"):
            stream.append(("note", m.group("note")[1:-1]))
        elif m.group("score"):
            stream.append(("score", m.group("score")))
        elif m.group("head"):
            stream.append(("head", m.group("head")))
        elif m.group("text") and m.group("text").strip():
            for name in segment(m.group("text"), t.names):
                stream.append(("name", name))

    matches: list[Match] = []
    date: tuple[int, int] | None = None
    heads: list[str] = []
    ronda = ""
    i = 0
    last_was_head = False
    while i < len(stream):
        kind, val = stream[i]
        if kind == "date":
            date = val  # type: ignore[assignment]
            last_was_head = False
            i += 1
        elif kind == "head":
            if not last_was_head:
                heads = []
            heads.append(str(val))
            ronda = " ".join(heads)
            last_was_head = True
            i += 1
        elif kind == "note" and last_was_head:
            # nota pegada a un encabezado (p.ej. "Round 10 [derbies]"): va a la ronda
            ronda = f"{ronda} [{val}]"
            i += 1
        elif kind == "note":
            note = str(val)
            if not matches:
                raise ValueError(f"{t.nombre}: nota sin partido: {note}")
            mt = matches[-1]
            mt.nota = (mt.nota + "; " if mt.nota else "") + note
            if re.search(r"\baet\b", note):
                mt.prorroga = True
            pen = re.search(r"(\d+)-(\d+) pen", note)
            if pen:
                mt.pen_l, mt.pen_v = int(pen.group(1)), int(pen.group(2))
            aw = re.search(r"awarded (\d+)-(\d+)", note)
            if aw:
                mt.adjudicado = True
                mt.gl, mt.gv = int(aw.group(1)), int(aw.group(2))
                orig = re.search(r"originally (\d+)-(\d+)", note)
                if orig:
                    mt.gl_cancha, mt.gv_cancha = int(orig.group(1)), int(orig.group(2))
            last_was_head = False
            i += 1
        elif kind == "name":
            if i + 2 >= len(stream) or stream[i + 1][0] != "score" or stream[i + 2][0] != "name":
                ctx = stream[max(0, i - 3): i + 4]
                raise ValueError(f"{t.nombre}/{fase}: estructura inesperada cerca de {ctx}")
            sc = str(stream[i + 1][1])
            if re.fullmatch(r"\d+-\d+", sc):
                gl, gv = (int(x) for x in sc.split("-"))
                adj = False
            else:
                gl = gv = None
                adj = sc == "awd"
            mt = Match(t.nombre, fase, ronda, date[0] if date else None, date[1] if date else None,
                       str(val), str(stream[i + 2][1]), gl, gv, adjudicado=adj,
                       orden=start_order + len(matches))
            if sc in ("n/p", "ppd"):
                mt.nota = sc
            matches.append(mt)
            last_was_head = False
            i += 3
        else:
            raise ValueError(f"{t.nombre}/{fase}: marcador suelto {val} en posición {i}")
    return matches


TABLE_ROW = re.compile(r"(\d+)\.\s*(.+?)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)-\s*(\d+)\s+(-?\d+)(?=\s+\d+\.|\s*$|\s+\[)")


def parse_table(text: str) -> list[dict]:
    rows = []
    for m in TABLE_ROW.finditer(text):
        rows.append(dict(pos=int(m.group(1)), nombre=m.group(2).strip(), pj=int(m.group(3)),
                         g=int(m.group(4)), e=int(m.group(5)), p=int(m.group(6)),
                         gf=int(m.group(7)), gc=int(m.group(8)), pts=int(m.group(9))))
    return rows


def standings(matches: list[Match]) -> dict[str, tuple]:
    s: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0, 0, 0, 0])
    for m in matches:
        if m.gl is None:
            continue
        for team, f, a in ((m.local, m.gl, m.gv), (m.visitante, m.gv, m.gl)):
            r = s[team]
            r[0] += 1
            r[4] += f
            r[5] += a
            if f > a:
                r[1] += 1; r[6] += 3
            elif f == a:
                r[2] += 1; r[6] += 1
            else:
                r[3] += 1
    return {k: tuple(v) for k, v in s.items()}


def validate(t: Torneo, regular: list[Match]) -> tuple[bool, list[str], dict[str, str]]:
    """Compara la tabla recalculada con la de RSSSF. Devuelve (ok, mensajes, corto->nombre largo)."""
    msgs = []
    table = parse_table(t.table)
    calc = standings(regular)
    if len(table) != len(calc):
        msgs.append(f"{t.nombre}: tabla RSSSF tiene {len(table)} equipos, calculada {len(calc)}")
    # Comparamos sin puntos (las sanciones de puntos existen) y aparte los puntos.
    key = lambda r: (r["pj"], r["g"], r["e"], r["p"], r["gf"], r["gc"])
    tab_keys = Counter(key(r) for r in table)
    calc_keys = Counter(v[:6] for v in calc.values())
    ok = tab_keys == calc_keys
    if not ok:
        falta = tab_keys - calc_keys
        sobra = calc_keys - tab_keys
        msgs.append(f"{t.nombre}: NO cuadra la tabla. En RSSSF y no calculado: {dict(falta)}; calculado y no en RSSSF: {dict(sobra)}")
    # Mapeo corto -> largo por coincidencia de la fila completa, desempate por parecido de texto.
    mapping: dict[str, str] = {}
    used = set()
    for short, v in sorted(calc.items()):
        cands = [r for r in table if key(r) == v[:6] and r["nombre"] not in used]
        if len(cands) > 1:
            def sim(r):
                a = set(re.findall(r"\w+", short.lower()))
                b = set(re.findall(r"\w+", r["nombre"].lower()))
                return len(a & b)
            cands.sort(key=sim, reverse=True)
        if cands:
            mapping[short] = cands[0]["nombre"]
            used.add(cands[0]["nombre"])
            r = cands[0]
            if r["pts"] != v[6]:
                msgs.append(f"{t.nombre}: {short} puntos RSSSF {r['pts']} vs calculado {v[6]} (¿sanción?)")
    return ok, msgs, mapping


def parse_file(path: Path):
    out = []
    for t in read_file(path):
        order = 0
        all_m: list[Match] = []
        for fase, text in t.sections:
            ms = parse_section(t, fase, text, order)
            order += len(ms)
            all_m.extend(ms)
        regular = [m for m in all_m if m.fase == "regular"]
        ok, msgs, mapping = validate(t, regular) if t.table else (True, [f"{t.nombre}: sin tabla para validar"], {})
        out.append((t, all_m, ok, msgs, mapping))
    return out


if __name__ == "__main__":
    for p in sys.argv[1:]:
        for t, ms, ok, msgs, mapping in parse_file(Path(p)):
            print(f"{t.nombre}: {len(ms)} partidos ({sum(m.fase=='regular' for m in ms)} fase regular), tabla {'OK' if ok else 'FALLA'}")
            for msg in msgs:
                print("   ", msg)
