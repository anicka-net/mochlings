#!/usr/bin/env python3
"""Read-only diagnostic viewer for `mochi-spatial-history-v1` captures.

Produces one self-contained HTML file (inline SVG, no external assets, no network) from a
recorder snapshot. It is a research/debug viewer, not a renderer for the game: every mark
is traceable to a named field, layers can be switched on and off separately so activity,
food supply and food consumption are never confused, and ambiguous attribution is drawn as
ambiguity instead of being assigned to a creature.

Usage:
    python spatial_viewer.py capture.json.gz --out map.html
    python spatial_viewer.py capture.json --out map.html --title "seed 85, 120 ticks"

The capture may be any object with the `snapshot()` shape:
    {"schema", "grid": {"cell"}, "window": {...}, "categories": {...},
     "routes": [...], "gathering": [...], "events": [...]}
"""

from __future__ import annotations

import argparse
import gzip
import html
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

SCHEMA = "mochi-spatial-history-v1"

#: Layer identifier -> human label, in drawing order (later layers draw on top).
LAYERS: Sequence[Tuple[str, str]] = (
    ("activity", "Where creatures actually spent time (actor_activity)"),
    ("routes", "Where they travelled repeatedly (routes)"),
    ("availability", "Where food appeared (resource_availability)"),
    ("use", "Where food was actually consumed (resource_use)"),
    ("objects", "Where objects arrived or left (object_history)"),
    ("caretaker", "Where the caretaker acted (caretaker_activity)"),
    ("gathering", "Where several creatures were observed (gathering)"),
    ("ambiguity", "Unresolved attribution (? = ambiguous, ! = unattributed)"),
)

PALETTE = {
    "activity": "#7fb2e5",
    "routes": "#c9a227",
    "availability": "#6fae62",
    "use": "#d9605f",
    "objects": "#b58bd9",
    "caretaker": "#e8e2cf",
    "gathering": "#4fb3a5",
    "ambiguity": "#e05a00",
}


def load_capture(path: Path) -> Dict[str, Any]:
    raw = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
    payload = json.loads(raw.decode("utf-8"))
    if payload.get("schema") != SCHEMA:
        raise SystemExit(f"not a {SCHEMA} capture: {payload.get('schema')!r}")
    return payload


def _centre(cell: Sequence[int], cell_size: float) -> Tuple[float, float]:
    return (float(cell[0]) + 0.5) * cell_size, (float(cell[1]) + 0.5) * cell_size


def _bounds(payload: Dict[str, Any], cell_size: float) -> Tuple[float, float, float, float]:
    xs: List[float] = []
    ys: List[float] = []
    for group in payload["categories"].values():
        for key in ("cells", "arrived", "departed"):
            for row in group.get(key) or []:
                cx, cy = _centre(row["cell"], cell_size)
                xs.append(cx)
                ys.append(cy)
    for row in payload.get("gathering") or []:
        cx, cy = _centre(row["cell"], cell_size)
        xs.append(cx)
        ys.append(cy)
    for event in payload.get("events") or []:
        pos = event.get("position") or {}
        if "x" in pos and "y" in pos:
            xs.append(float(pos["x"]))
            ys.append(float(pos["y"]))
    if not xs:
        return (0.0, 0.0, 1.0, 1.0)
    pad = 0.75 * cell_size
    return (min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)


class Canvas:
    """Tiny SVG writer: world metres in, screen pixels out (y flipped)."""

    def __init__(self, bounds: Tuple[float, float, float, float], width: int = 900):
        x0, y0, x1, y1 = bounds
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1
        self.width = width
        span_x = max(1e-6, x1 - x0)
        span_y = max(1e-6, y1 - y0)
        self.scale = width / span_x
        self.height = int(span_y * self.scale) + 1
        self.parts: List[str] = []

    def sx(self, x: float) -> float:
        return (x - self.x0) * self.scale

    def sy(self, y: float) -> float:
        return self.height - (y - self.y0) * self.scale

    def add(self, fragment: str) -> None:
        self.parts.append(fragment)

    def circle(self, x: float, y: float, r: float, fill: str, opacity: float = 1.0,
               stroke: str = "none", stroke_width: float = 0.0, title: str = "",
               dashes: str = "") -> None:
        self.add(
            f'<circle cx="{self.sx(x):.1f}" cy="{self.sy(y):.1f}" r="{r:.1f}" '
            f'fill="{fill}" fill-opacity="{opacity:.2f}" stroke="{stroke}" '
            f'stroke-width="{stroke_width:.1f}"'
            + (f' stroke-dasharray="{dashes}"' if dashes else "")
            + f"><title>{html.escape(title)}</title></circle>")

    def rect(self, x: float, y: float, w: float, h: float, fill: str,
             opacity: float = 1.0, title: str = "", stroke: str = "none",
             stroke_width: float = 0.0) -> None:
        self.add(
            f'<rect x="{self.sx(x):.1f}" y="{self.sy(y + h):.1f}" width="{max(1.0, w * self.scale):.1f}" '
            f'height="{max(1.0, h * self.scale):.1f}" fill="{fill}" fill-opacity="{opacity:.2f}" '
            f'stroke="{stroke}" stroke-width="{stroke_width:.1f}">'
            f"<title>{html.escape(title)}</title></rect>")

    def line(self, x_a: float, y_a: float, x_b: float, y_b: float, stroke: str,
             width: float, opacity: float = 1.0, title: str = "", arrow: bool = True) -> None:
        marker = ' marker-end="url(#arrow)"' if arrow else ""
        self.add(
            f'<line x1="{self.sx(x_a):.1f}" y1="{self.sy(y_a):.1f}" x2="{self.sx(x_b):.1f}" '
            f'y2="{self.sy(y_b):.1f}" stroke="{stroke}" stroke-width="{width:.1f}" '
            f'stroke-opacity="{opacity:.2f}"{marker}><title>{html.escape(title)}</title></line>')

    def text(self, x: float, y: float, label: str, size: int = 11,
             colour: str = "#e8e2cf", anchor: str = "start") -> None:
        self.add(
            f'<text x="{self.sx(x):.1f}" y="{self.sy(y):.1f}" font-size="{size}" '
            f'fill="{colour}" text-anchor="{anchor}" '
            f'font-family="ui-monospace, SFMono-Regular, Menlo, monospace">{html.escape(label)}</text>')

    def svg(self) -> str:
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" '
                f'height="{self.height}" viewBox="0 0 {self.width} {self.height}" '
                f'role="img" aria-label="spatial history map">'
                '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" '
                'markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
                f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{PALETTE["routes"]}"/></marker></defs>'
                f'<rect width="{self.width}" height="{self.height}" fill="#141a17"/>'
                + "".join(self.parts) + "</svg>")


def _group_rows(payload: Dict[str, Any], name: str, key: str = "cells") -> List[Dict[str, Any]]:
    group = payload["categories"].get(name) or {}
    return list(group.get(key) or [])


def _max_count(rows: Iterable[Dict[str, Any]]) -> int:
    return max((int(row.get("count") or 0) for row in rows), default=0)


def render(payload: Dict[str, Any], title: str) -> str:
    """Return the whole self-contained HTML page."""
    cell_size = float((payload.get("grid") or {}).get("cell") or 1.0)
    bounds = _bounds(payload, cell_size)
    canvas = Canvas(bounds)
    window = payload.get("window") or {}

    activity = _group_rows(payload, "actor_activity")
    availability = _group_rows(payload, "resource_availability")
    use = _group_rows(payload, "resource_use")
    arrived = _group_rows(payload, "object_history", "arrived")
    departed = _group_rows(payload, "object_history", "departed")
    caretaker = _group_rows(payload, "caretaker_activity")
    family = _group_rows(payload, "family")
    routes = payload.get("routes") or []
    gathering = payload.get("gathering") or []
    events = payload.get("events") or []

    max_activity = max(1, _max_count(activity))
    max_route = max(1, max((int(r.get("count") or 0) for r in routes), default=1))

    def group_open(key: str) -> None:
        canvas.add(f'<g data-group="{key}">')

    def group_close() -> None:
        canvas.add("</g>")

    # grid reference
    step = max(1, int(round((bounds[2] - bounds[0]) / 12)))
    gx = step
    while gx < bounds[2]:
        canvas.line(gx, bounds[1], gx, bounds[3], "#2a352e", 0.6, opacity=0.5, arrow=False)
        gx += step
    gy = step
    while gy < bounds[3]:
        canvas.line(bounds[0], gy, bounds[2], gy, "#2a352e", 0.6, opacity=0.5, arrow=False)
        gy += step

    group_open("activity")
    for row in activity:
        cx, cy = _centre(row["cell"], cell_size)
        count = int(row.get("count") or 0)
        radius = 4.0 + 20.0 * math.sqrt(count / max_activity)
        canvas.circle(cx, cy, radius, PALETTE["activity"], opacity=0.45,
                      title=f"actor_activity: {count} decisions in cell {row['cell']}, "
                            f"{row.get('distinct_actors')} distinct creatures")
    group_close()

    group_open("routes")
    for row in routes:
        a = _centre(row["from_cell"], cell_size)
        b = _centre(row["to_cell"], cell_size)
        count = int(row.get("count") or 0)
        canvas.line(a[0], a[1], b[0], b[1], PALETTE["routes"],
                    width=0.8 + 4.0 * (count / max_route), opacity=0.75,
                    title=f"routes: {count} traversals from {row['from_cell']} to {row['to_cell']}")
    group_close()

    group_open("availability")
    for row in availability:
        cx, cy = _centre(row["cell"], cell_size)
        count = int(row.get("count") or 0)
        canvas.circle(cx, cy, 7.0 + 1.5 * count, "none", stroke=PALETTE["availability"],
                      stroke_width=2.0, dashes="3 3",
                      title=f"resource_availability: {count} arrival(s) in cell {row['cell']}")
        canvas.text(cx, cy - 0.05, str(count), size=9, colour=PALETTE["availability"],
                    anchor="middle")
    group_close()

    group_open("use")
    for row in use:
        cx, cy = _centre(row["cell"], cell_size)
        count = int(row.get("count") or 0)
        canvas.circle(cx, cy, 5.0 + 2.5 * count, PALETTE["use"], opacity=0.85,
                      title=f"resource_use: {count} meal(s) in cell {row['cell']}")
        canvas.text(cx, cy + 0.05, str(count), size=10, colour="#1a1210", anchor="middle")
    group_close()

    group_open("objects")
    for row in arrived:
        cx, cy = _centre(row["cell"], cell_size)
        canvas.circle(cx, cy, 3.5, PALETTE["objects"],
                      title=f"object_history.arrived: {row.get('count')} arrival(s) in cell {row['cell']}")
    for row in departed:
        cx, cy = _centre(row["cell"], cell_size)
        canvas.circle(cx, cy, 3.5, "none", stroke=PALETTE["objects"], stroke_width=1.5,
                      dashes="1 2",
                      title=f"object_history.departed: {row.get('count')} departure(s) in cell {row['cell']}")
    for row in family:
        cx, cy = _centre(row["cell"], cell_size)
        canvas.rect(cx - 0.11, cy - 0.11, 0.22, 0.22, "none", stroke="#9aa79f",
                    stroke_width=1.4,
                    title=f"family: {row.get('count')} family event(s) in cell {row['cell']}")
        canvas.text(cx + 0.14, cy, "F", size=9, colour="#9aa79f")
    group_close()

    group_open("caretaker")
    for row in caretaker:
        cx, cy = _centre(row["cell"], cell_size)
        canvas.rect(cx - 0.09, cy - 0.09, 0.18, 0.18, PALETTE["caretaker"],
                    title=f"caretaker_activity: {row.get('count')} caretaker action(s) in cell {row['cell']}")
        canvas.text(cx, cy - 0.2, "H", size=9, colour=PALETTE["caretaker"], anchor="middle")
    group_close()

    group_open("gathering")
    for row in gathering:
        cx, cy = _centre(row["cell"], cell_size)
        canvas.circle(cx, cy, 26.0, "none", stroke=PALETTE["gathering"], stroke_width=1.6,
                      dashes="6 4",
                      title=f"gathering: {row.get('distinct_actors')} creatures "
                            f"({', '.join(row.get('actors') or [])}), "
                            f"{row.get('actor_decisions')} decisions in cell {row['cell']}")
        canvas.text(cx + 0.9, cy + 0.9, f"{row.get('distinct_actors')}c", size=10,
                    colour=PALETTE["gathering"])
    group_close()

    ambiguous = [e for e in events if e.get("ambiguous")]
    unattributed = [e for e in events if e.get("actor_id") is None
                    and e.get("kind") == "object_movement" and e.get("cause") == "unattributed"]
    group_open("ambiguity")
    for event in ambiguous:
        pos = event.get("position") or {}
        canvas.text(float(pos.get("x") or 0), float(pos.get("y") or 0), "?", size=16,
                    colour=PALETTE["ambiguity"], anchor="middle")
    for event in unattributed:
        pos = event.get("position") or {}
        canvas.text(float(pos.get("x") or 0), float(pos.get("y") or 0), "!", size=14,
                    colour=PALETTE["ambiguity"], anchor="middle")
    group_close()

    tick = 2.0
    start = math.ceil(bounds[0] / tick) * tick
    while start <= bounds[2]:
        canvas.text(start, bounds[1] + 0.35, f"{start:g}", size=9, colour="#8a968e", anchor="middle")
        start += tick
    start = math.ceil(bounds[1] / tick) * tick
    while start <= bounds[3]:
        canvas.text(bounds[0] + 0.1, start - 0.15, f"{start:g}", size=9, colour="#8a968e")
        start += tick
    canvas.text(bounds[2] - 0.1, bounds[1] + 0.35, f"metres, cell {cell_size:g} m", size=9,
                colour="#8a968e", anchor="end")

    dropped = int(window.get("events_dropped") or 0)
    header = (
        f"<h1>{html.escape(title)}</h1>"
        f'<p class="prov">schema <code>{SCHEMA}</code> · seed <b>{window.get("seed", "—")}</b> · '
        f'window epoch <b>{window.get("epoch", "—")}</b> · ticks '
        f'<b>{window.get("first_tick", "—")}–{window.get("last_tick", "—")}</b> · '
        f'events recorded <b>{window.get("events_recorded", "—")}</b>, retained '
        f'<b>{window.get("events_retained", "—")}</b>, '
        f'<b class="{"warn" if dropped else ""}">dropped {dropped}</b> · '
        f"cell {cell_size:g} m</p>"
    )

    legend = '<div class="layers">' + "".join(
        f'<label class="layer"><input type="checkbox" checked data-layer="{key}">'
        f'<span class="swatch" style="background:{PALETTE[key]}"></span>{html.escape(label)}</label>'
        for key, label in LAYERS) + "</div>"

    notes = (
        '<ul class="notes">'
        "<li>Every mark comes from the field named in its tooltip and its legend entry. "
        "Nothing here is a score, a role or an intention.</li>"
        "<li>Activity is where bodies were; routes are traversals between cells. Neither implies "
        "preference, territory or a tradition.</li>"
        "<li>Food that <i>appeared</i> is a dashed outline; food that was <i>eaten</i> is a filled "
        "disc. They are different fields and must not be merged.</li>"
        "<li><b>?</b> marks an event with two or more successful eaters: the recorder refuses to "
        "pick one. <b>!</b> marks a disappearance no successful action explains.</li>"
        "<li>A caretaker square is a human hand-feeding, never the creature's own meal.</li>"
        f"<li>{len(ambiguous)} ambiguous event(s), {len(unattributed)} unattributed object "
        f"movement(s) in this window.</li>"
        "</ul>"
    )

    toggle = (
        "<script>document.querySelectorAll('input[data-layer]').forEach(function (box) {"
        "box.addEventListener('change', function () {"
        "var g = document.querySelector('[data-group=\"' + box.dataset.layer + '\"]');"
        "if (g) { g.style.display = box.checked ? '' : 'none'; }"
        "});});</script>"
    )

    return (
        "<!doctype html><html><head><meta charset=\"utf-8\">"
        f"<title>{html.escape(title)}</title>"
        "<style>"
        "body{background:#0f1411;color:#e8e2cf;font-family:ui-sans-serif,system-ui,sans-serif;"
        "margin:0;padding:18px 22px;}h1{font-size:17px;margin:0 0 6px;font-weight:600;}"
        ".prov{font-size:12px;color:#9aa79f;margin:0 0 12px;}"
        ".prov code{color:#c9d6cc;}.warn{color:#e05a00;}"
        ".layers{display:flex;flex-wrap:wrap;gap:10px 18px;margin:0 0 12px;font-size:12px;}"
        ".layer{display:flex;align-items:center;gap:6px;cursor:pointer;}"
        ".swatch{width:11px;height:11px;border-radius:2px;display:inline-block;}"
        "svg{display:block;border:1px solid #2a352e;border-radius:6px;max-width:100%;}"
        ".notes{font-size:11.5px;color:#9aa79f;max-width:78ch;line-height:1.5;}"
        ".notes b{color:#e05a00;}"
        "</style></head><body>"
        + header + legend + canvas.svg() + notes + toggle
        + "</body></html>"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, help="snapshot or sidecar JSON (.json or .json.gz)")
    parser.add_argument("-o", "--out", type=Path, required=True)
    parser.add_argument("--title", default=None)
    args = parser.parse_args()

    payload = load_capture(args.capture)
    window = payload.get("window") or {}
    default_title = (f"spatial history — {args.capture.name} · seed {window.get('seed', '—')} · "
                     f"epoch {window.get('epoch', '—')} · ticks "
                     f"{window.get('first_tick', '—')}–{window.get('last_tick', '—')}")
    page = render(payload, args.title or default_title)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page)
    print(f"wrote {args.out} ({len(page)} bytes)")


if __name__ == "__main__":
    main()
