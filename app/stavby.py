"""Stavby z překližky: projekt (JSON) -> díly se zámky -> SVG listy pro laser + 3D scéna.

Projekt popisuje jen tvar (budovy, otvory, střechy, nápisy). Materiál (tloušťka, kerf, tloušťky
jednotlivých stěn) se dá kdykoli změnit a všechno se přepočítá: hloubka zámku na hraně se bere
z tloušťky protější stěny, takže vnější rozměry zůstávají.

Souřadnice budovy: x doprava (šířka), y dozadu (hloubka), z nahoru. Stěna se kreslí tak,
jak ji vidíš zvenku: u doprava, v nahoru, v=0 je spodní hrana stěny.
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import sys
import time
from pathlib import Path

from shapely import affinity
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.ops import unary_union

STENY = ("predni", "zadni", "leva", "prava")
JMENA = {"predni": "přední", "zadni": "zadní", "leva": "levá", "prava": "pravá"}

NAVOD = """FORMÁT PROJEKTU STAVBY (JSON, rozměry v mm, vše kromě "budovy" je volitelné)
{
  "nazev": "Hasičárna",
  "material": {"tloustka": 3, "kerf": 0.15},      // výchozí tloušťka překližky a šířka řezu
  "cep": 10,                                      // cílová délka čepu zámku
  "list": {"sirka": 600, "vyska": 400, "mezera": 4},   // pracovní plocha laseru
  "podstavec": {"okraj": 20, "pred": 60, "tloustka": null,   // false = bez podstavce
                "napisy": [...], "gravir": [{"x":..,"y":..,"sirka":..,"vyska":..}]},  // souřadnice od levého předního rohu
  "budovy": [{
    "nazev": "garáž",
    "x": 70, "y": 0,                              // poloha levého předního rohu (vnější rozměry)
    "sirka": 210, "hloubka": 150, "vyska": 110,   // vnější rozměry; výška = po okap
    "strecha": {"typ": "plocha"}                  // "plocha" | "zadna" | "sedlova"
            // sedlová: {"typ":"sedlova","sklon":35,"presah":8,"hreben":"sirka"|"hloubka","tloustka":null}
            //   hreben "sirka" = hřeben souběžně se šířkou, štíty jsou levá a pravá stěna
    "steny": {                                    // predni, zadni, leva, prava
      "predni": {
        "tloustka": null,                         // jiná tloušťka jen pro tuhle stěnu
        "vynechat": false,                        // true = stěna chybí (otevřená strana)
        "otvory": [                               // x,y = levý dolní roh při pohledu ZVENKU, y od spodní hrany stěny
          {"tvar": "obdelnik", "x": 15, "y": 0, "sirka": 80, "vyska": 80},   // y=0 -> otvor až k zemi (vrata, dveře)
          {"tvar": "oblouk", "x": 30, "y": 50, "sirka": 20, "vyska": 35},    // okno s půlkruhem nahoře
          {"tvar": "kruh", "x": 35, "y": 190, "prumer": 4.2},               // x,y = střed
          {"tvar": "obdelnik", "x": 13, "y": 210, "sirka": 44, "vyska": 4,
           "opakovat": {"pocet": 4, "dx": 0, "dy": 9}}                     // řada štěrbin
        ],
        "napisy": [{"text": "HASIČI", "x": 105, "y": 95, "vyska": 14}],    // gravír, x,y = střed textu
        "gravir": [{"x": 0, "y": 0, "sirka": 10, "vyska": 2}]             // gravírované obdélníky (cihly, čáry)
      }
    }
  }]
}
Stěny jsou spojené zámky v rozích (přední/zadní mají na krajích čep), stojí čepy v drážkách podstavce,
plochá střecha sedí na zámcích, sedlová leží na štítech a štíty jí procházejí čepy.
Otvory drž aspoň ~2 tloušťky od svislých hran (zámky) a mezi otvory nech aspoň 4 mm materiálu.
Budovy se smí dotýkat (třeba věž vedle garáže), drážky v podstavci se spojí."""


# ------------------------------------------------------------------ pomocné
def _num(v, default):
    try:
        return default if v is None else float(v)
    except (TypeError, ValueError):
        return default


def segments(L: float, finger: float):
    n = max(3, round(L / finger))
    if n % 2 == 0:
        n += 1
    s = L / n
    return [(i * s, (i + 1) * s) for i in range(n)]


def recessed(L: float, kind: str, finger: float):
    """A = na krajích čep, B = na krajích drážka. Vrací vybrané (zapuštěné) úseky hrany."""
    return [seg for i, seg in enumerate(segments(L, finger)) if (i % 2 == 1) == (kind == "A")]


def _arch(x, y, w, h, n=24):
    r = w / 2
    hs = max(h - r, 0)
    pts = [(x, y), (x + w, y), (x + w, y + hs)]
    for i in range(1, n):
        a = math.pi * i / n
        pts.append((x + r + r * math.cos(a), y + hs + r * math.sin(a)))
    pts.append((x, y + hs))
    return Polygon(pts)


def _circle(cx, cy, r, n=48):
    return Polygon([(cx + r * math.cos(2 * math.pi * i / n), cy + r * math.sin(2 * math.pi * i / n)) for i in range(n)])


def holes_from(spec_list, warn, where):
    out = []
    for o in spec_list or []:
        try:
            rep = o.get("opakovat") or {}
            n = max(1, int(rep.get("pocet", 1)))
            dx, dy = _num(rep.get("dx"), 0), _num(rep.get("dy"), 0)
            for k in range(n):
                x, y = _num(o.get("x"), 0) + k * dx, _num(o.get("y"), 0) + k * dy
                t = o.get("tvar", "obdelnik")
                if t == "kruh":
                    out.append(_circle(x, y, _num(o.get("prumer"), 5) / 2))
                elif t == "oblouk":
                    out.append(_arch(x, y, _num(o.get("sirka"), 10), _num(o.get("vyska"), 10)))
                else:
                    w, h = _num(o.get("sirka"), 10), _num(o.get("vyska"), 10)
                    y0 = y - 1 if y <= 0.01 else y          # otvor až k zemi: přes spodní hranu
                    out.append(box(x, y0, x + w, y + h))
        except Exception as e:                                 # noqa: BLE001
            warn.append(f"{where}: otvor {o} se nepodařilo načíst ({e})")
    return out


# ------------------------------------------------------------------ text -> obrysy (gravír)
_FONT_CACHE = {}


def _font(px):
    from PIL import ImageFont
    cands = [os.environ.get("PREKLIZKA_FONT", ""), r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\segoeuib.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
             "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]
    for c in cands:
        if c and os.path.exists(c):
            return ImageFont.truetype(c, px)
    return ImageFont.load_default(px)


def text_polys(txt: str, cx: float, cy: float, height: float):
    """Text vyrenderovaný ve vysokém rozlišení a převedený na obrysy (mm). Výška = výška písmen."""
    key = (txt, round(height, 2))
    if key not in _FONT_CACHE:
        import cv2
        import numpy as np
        from PIL import Image, ImageDraw
        ppm = 24                                             # pixelů na mm
        px = max(12, int(height * ppm * 1.4))
        f = _font(px)
        l, t, r, b = f.getbbox(txt)
        img = Image.new("L", (r - l + 20, b - t + 20), 0)
        ImageDraw.Draw(img).text((10 - l, 10 - t), txt, font=f, fill=255)
        a = np.array(img)
        ys, xs = np.nonzero(a > 127)
        if len(ys) == 0:
            _FONT_CACHE[key] = []
        else:
            s = height / (ys.max() - ys.min() + 1)
            mx, my = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
            cs, _ = cv2.findContours((a > 127).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            polys = []
            for c in cs:
                c = cv2.approxPolyDP(c, 0.6, True)
                if len(c) >= 3:
                    polys.append([((p[0][0] - mx) * s, -(p[0][1] - my) * s) for p in c])
            _FONT_CACHE[key] = polys
    return [[(x + cx, y + cy) for x, y in p] for p in _FONT_CACHE[key]]


# ------------------------------------------------------------------ díl
class Part:
    def __init__(self, name, geom, t, basis=None, engrave=None):
        self.name, self.geom, self.t, self.basis = name, geom, t, basis
        self.engrave = engrave or []                          # seznam polygonů (seznam bodů)


def _wall_basis(wall, bx, by, z0, W, D):
    if wall == "predni":
        return ((bx, by, z0), (1, 0, 0), (0, 0, 1), (0, 1, 0))
    if wall == "zadni":
        return ((bx + W, by + D, z0), (-1, 0, 0), (0, 0, 1), (0, -1, 0))
    if wall == "leva":
        return ((bx, by + D, z0), (0, -1, 0), (0, 0, 1), (1, 0, 0))
    return ((bx + W, by, z0), (0, 1, 0), (0, 0, 1), (-1, 0, 0))


def _wall_slot(wall, a, b, bx, by, W, D, t):
    """Drážka v podstavci pro čep stěny na úseku u∈[a,b]."""
    if wall == "predni":
        return box(bx + a, by, bx + b, by + t)
    if wall == "zadni":
        return box(bx + W - b, by + D - t, bx + W - a, by + D)
    if wall == "leva":
        return box(bx, by + D - b, bx + t, by + D - a)
    return box(bx + W - t, by + a, bx + W, by + b)


def _tab_spots(L, avoid, edge_gap, tw=12.0):
    """Čepy do podstavce: rozprostřít po plných úsecích spodní hrany."""
    solid = [(edge_gap, L - edge_gap)]
    for a, b in sorted(avoid):
        nxt = []
        for s0, s1 in solid:
            if b <= s0 or a >= s1:
                nxt.append((s0, s1))
            else:
                if a - 2 > s0:
                    nxt.append((s0, a - 2))
                if b + 2 < s1:
                    nxt.append((b + 2, s1))
        solid = nxt
    out = []
    for s0, s1 in solid:
        ln = s1 - s0
        if ln < 6:
            continue
        w = min(tw, ln - 2)
        k = max(1, round(ln / 45))
        for i in range(k):
            c = s0 + ln * (i + 0.5) / k
            out.append((c - w / 2, c + w / 2))
    return out


def _free_tabs(tabs, mk_slot, slots, L):
    """Posunout čep, jehož drážka by splynula s drážkou sousední budovy (věž těsně u garáže)."""
    if not slots:
        return tabs
    taken = unary_union(slots).buffer(2)
    out = []
    for a, c in tabs:
        w = c - a
        for sh in (0, w + 4, -(w + 4), 2 * (w + 4), -2 * (w + 4)):
            a2, c2 = a + sh, c + sh
            if a2 < 3 or c2 > L - 3:
                continue
            if not mk_slot(a2, c2).intersects(taken):
                out.append((a2, c2))
                break
    return out


def build_parts(p: dict):
    warn: list[str] = []
    mat = p.get("material") or {}
    T = _num(mat.get("tloustka"), 3.0)
    finger = _num(p.get("cep"), 10.0)
    budovy = p.get("budovy") or []
    if not budovy:
        raise ValueError("Projekt nemá žádnou budovu (pole \"budovy\").")
    pod = p.get("podstavec", {})
    if pod is None:
        pod = {}
    use_base = pod is not False
    tb = _num(pod.get("tloustka") if use_base else None, T)
    z0 = tb if use_base else 0.0

    minx = min(_num(b.get("x"), 0) for b in budovy)
    miny = min(_num(b.get("y"), 0) for b in budovy)
    maxx = max(_num(b.get("x"), 0) + _num(b.get("sirka"), 100) for b in budovy)
    maxy = max(_num(b.get("y"), 0) + _num(b.get("hloubka"), 100) for b in budovy)
    okraj = _num(pod.get("okraj"), 20) if use_base else 0
    pred = _num(pod.get("pred"), okraj) if use_base else 0
    ox, oy = okraj - minx, pred - miny                     # posun budov do souřadnic podstavce
    BW, BD = maxx - minx + 2 * okraj, maxy - miny + pred + okraj

    parts: list[Part] = []
    slots = []
    for bi, b in enumerate(budovy):
        bn = b.get("nazev") or f"budova {bi + 1}"
        W, D, H = _num(b.get("sirka"), 100), _num(b.get("hloubka"), 100), _num(b.get("vyska"), 100)
        bx, by = _num(b.get("x"), 0) + ox, _num(b.get("y"), 0) + oy
        st = b.get("steny") or {}
        ws = {w: (st.get(w) or {}) for w in STENY}
        present = {w: not ws[w].get("vynechat") for w in STENY}
        th = {w: _num(ws[w].get("tloustka"), T) for w in STENY}
        roof = b.get("strecha") or {"typ": "plocha"}
        rtype = roof.get("typ", "plocha")
        tr = _num(roof.get("tloustka"), T)
        ridge = roof.get("hreben", "sirka")
        gables = ("leva", "prava") if ridge == "sirka" else ("predni", "zadni")
        ang = math.radians(min(max(_num(roof.get("sklon"), 35), 5), 70))
        over = _num(roof.get("presah"), 8)

        for w in STENY:
            if not present[w]:
                continue
            L = W if w in ("predni", "zadni") else D
            nb_left = {"predni": "leva", "zadni": "prava", "leva": "zadni", "prava": "predni"}[w]
            nb_right = {"predni": "prava", "zadni": "leva", "leva": "predni", "prava": "zadni"}[w]
            kind = "A" if w in ("predni", "zadni") else "B"
            gable = rtype == "sedlova" and w in gables
            if gable:
                apex = H + L / 2 * math.tan(ang)
                g = Polygon([(0, 0), (L, 0), (L, H), (L / 2, apex), (0, H)])
            else:
                g = box(0, 0, L, H)
            cut = []
            for nb, x0 in ((nb_left, 0), (nb_right, None)):
                if not present[nb]:
                    continue
                tn = th[nb]
                xa, xb = (0, tn) if x0 == 0 else (L - tn, L)
                for a, c in recessed(H, kind, finger):
                    cut.append(box(xa, a, xb, c))
            if rtype == "plocha":
                for a, c in recessed(L, "A", finger):
                    cut.append(box(a, H - tr, c, H))
            where = f"{bn} / {w}"
            hl = holes_from(ws[w].get("otvory"), warn, where)
            cut += hl
            g = g.difference(unary_union(cut)) if cut else g
            add = []
            if gable:                                         # čepy na šikmých hranách štítu do střechy
                Ls = (L / 2) / math.cos(ang)
                for side in (0, 1):
                    for f0, f1 in ((0.28, 0.40), (0.62, 0.74)):
                        s0, s1 = Ls * f0, Ls * f1
                        if side == 0:
                            d, n0 = (math.cos(ang), math.sin(ang)), (0, H)
                            nrm = (-math.sin(ang), math.cos(ang))
                        else:
                            d, n0 = (-math.cos(ang), math.sin(ang)), (L, H)
                            nrm = (math.sin(ang), math.cos(ang))
                        P = lambda s, k=0: (n0[0] + d[0] * s + nrm[0] * k, n0[1] + d[1] * s + nrm[1] * k)  # noqa: E731
                        add.append(Polygon([P(s0, -0.01), P(s1, -0.01), P(s1, tr), P(s0, tr)]))
            tabs = []
            if use_base:
                ground = [(h.bounds[0], h.bounds[2]) for h in hl if h.bounds[1] <= 0.01]
                tabs = _tab_spots(L, ground, max(th.values()) + 2)
                tabs = _free_tabs(tabs, lambda a, c, w=w: _wall_slot(w, a, c, bx, by, W, D, th[w]), slots, L)
                if not tabs:
                    warn.append(f"{where}: žádné místo na čep do podstavce (moc velký otvor u země)")
                add += [box(a, -tb, c, 0.01) for a, c in tabs]
                for a, c in tabs:
                    slots.append(_wall_slot(w, a, c, bx, by, W, D, th[w]))
            if add:
                g = unary_union([g] + add)
            eng = []
            for n in ws[w].get("napisy") or []:
                eng += text_polys(str(n.get("text", "")), _num(n.get("x"), L / 2), _num(n.get("y"), H / 2), _num(n.get("vyska"), 10))
            for r in ws[w].get("gravir") or []:
                x, y = _num(r.get("x"), 0), _num(r.get("y"), 0)
                eng.append([(x, y), (x + _num(r.get("sirka"), 5), y), (x + _num(r.get("sirka"), 5), y + _num(r.get("vyska"), 1)), (x, y + _num(r.get("vyska"), 1))])
            parts.append(Part(f"{bn} – {JMENA[w]}" + (" (štít)" if gable else ""), g, th[w], _wall_basis(w, bx, by, z0, W, D), eng))

        # --- střecha
        if rtype == "plocha":
            g = box(0, 0, W, D)
            cut = []
            for a, c in recessed(W, "B", finger):
                if present["predni"]:
                    cut.append(box(a, 0, c, th["predni"]))
                if present["zadni"]:
                    cut.append(box(a, D - th["zadni"], c, D))
            for a, c in recessed(D, "B", finger):
                if present["leva"]:
                    cut.append(box(0, a, th["leva"], c))
                if present["prava"]:
                    cut.append(box(W - th["prava"], a, W, c))
            g = g.difference(unary_union(cut))
            parts.append(Part(f"{bn} – střecha", g, tr, ((bx, by, z0 + H - tr), (1, 0, 0), (0, 1, 0), (0, 0, 1))))
        elif rtype == "sedlova":
            ca, sa = math.cos(ang), math.sin(ang)
            span = D if ridge == "sirka" else W                # šířka štítu
            Lr = (W if ridge == "sirka" else D) + 2 * over     # délka podél hřebene
            Ls = (span / 2) / ca
            Q = Ls + over
            if ridge == "sirka":
                panels = [("přední", (bx - over, by - over * ca, z0 + H - over * sa), (1, 0, 0), (0, ca, sa), (0, -sa, ca)),
                          ("zadní", (bx + W + over, by + D + over * ca, z0 + H - over * sa), (-1, 0, 0), (0, -ca, sa), (0, sa, ca))]
            else:
                panels = [("pravá", (bx + W + over * ca, by - over, z0 + H - over * sa), (0, 1, 0), (-ca, 0, sa), (sa, 0, ca)),
                          ("levá", (bx - over * ca, by + D + over, z0 + H - over * sa), (0, -1, 0), (ca, 0, sa), (-sa, 0, ca))]
            for pname, o, U, V, N in panels:
                g = box(0, 0, Lr, Q)
                cut = []
                for gw in gables:
                    if not present[gw]:
                        continue
                    # poloha štítu podél hřebene (průmět na U)
                    if ridge == "sirka":
                        a0, a1 = (bx, bx + th[gw]) if gw == "leva" else (bx + W - th[gw], bx + W)
                        pa, pb = sorted(((a0 - o[0]) * U[0], (a1 - o[0]) * U[0]))
                    else:
                        a0, a1 = (by, by + th[gw]) if gw == "predni" else (by + D - th[gw], by + D)
                        pa, pb = sorted(((a0 - o[1]) * U[1], (a1 - o[1]) * U[1]))
                    for f0, f1 in ((0.28, 0.40), (0.62, 0.74)):
                        cut.append(box(pa, over + Ls * f0, pb, over + Ls * f1))
                if cut:
                    g = g.difference(unary_union(cut))
                parts.append(Part(f"{bn} – střecha {pname}", g, tr, (o, U, V, N)))

    if use_base:
        g = box(0, 0, BW, BD)
        if slots:
            g = g.difference(unary_union(slots))
        eng = []
        for n in pod.get("napisy") or []:
            eng += text_polys(str(n.get("text", "")), _num(n.get("x"), BW / 2), _num(n.get("y"), 10), _num(n.get("vyska"), 8))
        for r in pod.get("gravir") or []:
            x, y = _num(r.get("x"), 0), _num(r.get("y"), 0)
            w2, h2 = _num(r.get("sirka"), 5), _num(r.get("vyska"), 1)
            eng.append([(x, y), (x + w2, y), (x + w2, y + h2), (x, y + h2)])
        parts.insert(0, Part("podstavec", g, tb, ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)), eng))

    # kontrola slabých míst: po zúžení o 1,2 mm se díl rozpadne -> úzký můstek
    for pt in parts:
        if not pt.geom.is_valid:
            pt.geom = pt.geom.buffer(0)
        if isinstance(pt.geom, MultiPolygon):
            warn.append(f"{pt.name}: díl se rozpadá na {len(pt.geom.geoms)} kusy (otvor přes celou stěnu?)")
            continue
        thin = pt.geom.buffer(-1.2)
        if isinstance(thin, MultiPolygon) and len([q for q in thin.geoms if q.area > 4]) > 1:
            warn.append(f"{pt.name}: místy je materiál užší než ~2,5 mm (otvor moc blízko hrany nebo jiného otvoru)")
    return parts, warn, (BW, BD)


# ------------------------------------------------------------------ SVG
def _rings(g):
    for q in (g.geoms if isinstance(g, MultiPolygon) else [g]):
        if q.is_empty:
            continue
        yield list(q.exterior.coords)
        for i in q.interiors:
            yield list(i.coords)


def _d(coords, ox, oy, H):
    return "M" + " L".join(f"{ox + x:.3f},{H - (oy + y):.3f}" for x, y in coords) + " Z"


def layout(parts, SW, SH, gap, warn):
    items = []
    for pt in parts:
        g, eng = pt.geom, pt.engrave
        x0, y0, x1, y1 = g.bounds
        w, h = x1 - x0, y1 - y0
        rot = w + 2 * gap > SW or h + 2 * gap > SH or h > 2 * w
        if rot and not (h + 2 * gap > SW or w + 2 * gap > SH):
            g = affinity.rotate(g, 90, origin=(0, 0))
            eng = [[(-y, x) for x, y in poly] for poly in eng]
            x0, y0, x1, y1 = g.bounds
            w, h = x1 - x0, y1 - y0
        if w + 2 * gap > SW or h + 2 * gap > SH:
            warn.append(f"{pt.name}: díl {w:.0f}×{h:.0f} mm se nevejde na list {SW:.0f}×{SH:.0f} mm")
        items.append((pt.name, g, eng, w, h, x0, y0))
    items.sort(key=lambda it: -it[4])
    sheets, cur, x, y, row = [], [], gap, gap, 0
    for name, g, eng, w, h, x0, y0 in items:
        if x + w + gap > SW and cur:
            x, y, row = gap, y + row + gap, 0
        if y + h + gap > SH and cur:
            sheets.append(cur)
            cur, x, y, row = [], gap, gap, 0
        cur.append((name, g, eng, x - x0, y - y0))
        x += w + gap
        row = max(row, h)
    if cur:
        sheets.append(cur)
    return sheets


def svg_sheet(placed, W, H, kerf):
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W:g}mm" height="{H:g}mm" viewBox="0 0 {W:g} {H:g}">']
    for name, g, eng, ox, oy in placed:
        out.append(f'<g id="{_esc(name)}">')
        for poly in eng:
            out.append(f'<path d="{_d(poly, ox, oy, H)}" fill="none" stroke="#0000ff" stroke-width="0.1"/>')
        gk = g.buffer(kerf / 2, join_style=2, mitre_limit=5) if kerf > 0 else g
        for r in _rings(gk):
            out.append(f'<path d="{_d(r, ox, oy, H)}" fill="none" stroke="#ff0000" stroke-width="0.1"/>')
        out.append("</g>")
    out.append("</svg>")
    return "\n".join(out)


def _esc(s):
    return str(s).replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;")


def test_svg(T, kerf, finger=10):
    """Malý test zámku a čepu v drážce pro aktuální tloušťku a kerf."""
    a = box(0, 0, 40, 40).difference(unary_union([box(40 - T, s0, 40, s1) for s0, s1 in recessed(40, "A", finger)]))
    a = unary_union([a, box(14, -T, 26, 0.01)])
    b = box(0, 0, 40, 40).difference(unary_union([box(0, s0, T, s1) for s0, s1 in recessed(40, "B", finger)]))
    c = box(0, 0, 40, 25).difference(box(14, 11, 26, 11 + T))
    eng = text_polys(f"{T:g}/{kerf:g}", 20, 6, 4)
    return svg_sheet([("A", a, [], 4, 4 + T), ("B", b, [], 50, 4 + T), ("drazka", c, eng, 96, 4)], 140, 52, kerf)


# ------------------------------------------------------------------ hlavní výpočet
def build(p: dict) -> dict:
    parts, warn, (BW, BD) = build_parts(p)
    mat = p.get("material") or {}
    T = _num(mat.get("tloustka"), 3.0)
    kerf = _num(mat.get("kerf"), 0.15)
    ls = p.get("list") or {}
    SW, SH, gap = _num(ls.get("sirka"), 600), _num(ls.get("vyska"), 400), _num(ls.get("mezera"), 4)
    sheets, sheet_t = [], []
    for t in sorted({round(pt.t, 2) for pt in parts}):       # každá tloušťka na vlastní desky
        grp = layout([pt for pt in parts if round(pt.t, 2) == t], SW, SH, gap, warn)
        sheets += grp
        sheet_t += [t] * len(grp)
    svgs = [svg_sheet(sh, SW, SH, kerf) for sh in sheets]
    where = {name: i + 1 for i, sh in enumerate(sheets) for name, *_ in sh}
    scene = []
    for pt in parts:
        gs = pt.geom.geoms if isinstance(pt.geom, MultiPolygon) else [pt.geom]
        for q in gs:
            scene.append({"nazev": pt.name, "t": pt.t, "baze": pt.basis,
                          "obrys": [list(map(lambda c: [round(c[0], 2), round(c[1], 2)], q.exterior.coords))],
                          "diry": [[[round(x, 2), round(y, 2)] for x, y in i.coords] for i in q.interiors]})
    dily = []
    for pt in parts:
        x0, y0, x1, y1 = pt.geom.bounds
        dily.append({"nazev": pt.name, "tloustka": pt.t, "sirka": round(x1 - x0, 1), "vyska": round(y1 - y0, 1), "list": where.get(pt.name)})
    return {"listy": svgs, "listy_tl": sheet_t, "dily": dily, "varovani": warn, "scena": scene, "podstavec": [round(BW, 1), round(BD, 1)],
            "test": test_svg(T, kerf, _num(p.get("cep"), 10))}


# ------------------------------------------------------------------ náhled PNG (pro MCP)
def render_png(p: dict, view: str = "predni", size=(900, 700)) -> bytes:
    from PIL import Image, ImageDraw
    parts, _, _ = build_parts(p)
    az = math.radians({"predni": -35, "zadni": 145, "leva": -125, "prava": 55}.get(view, -35))
    el = math.radians(28)

    def proj(P):
        x, y, z = P
        xr = x * math.cos(az) - y * math.sin(az)
        yr = x * math.sin(az) + y * math.cos(az)
        return xr, z * math.cos(el) + yr * math.sin(el), yr * math.cos(el) - z * math.sin(el)  # (u, v, hloubka)

    def world(basis, u, v, w=0.0):
        o, U, V, N = basis
        return tuple(o[i] + U[i] * u + V[i] * v + N[i] * w for i in range(3))

    faces = []
    for pt in parts:
        gs = pt.geom.geoms if isinstance(pt.geom, MultiPolygon) else [pt.geom]
        for q in gs:
            ext = [proj(world(pt.basis, u, v)) for u, v in q.exterior.coords]
            holes = [[proj(world(pt.basis, u, v)) for u, v in i.coords] for i in q.interiors]
            depth = sum(e[2] for e in ext) / len(ext)
            col = (190, 60, 55) if "střecha" in pt.name else (200, 165, 115) if pt.name == "podstavec" else (222, 186, 132)
            faces.append((depth, ext, holes, col, [[proj(world(pt.basis, u, v)) for u, v in e] for e in pt.engrave]))
    allp = [(e[0], e[1]) for f in faces for e in f[1]]
    x0, x1 = min(a for a, _ in allp), max(a for a, _ in allp)
    y0, y1 = min(b for _, b in allp), max(b for _, b in allp)
    s = min((size[0] - 40) / max(x1 - x0, 1), (size[1] - 40) / max(y1 - y0, 1))

    def sc(e):
        return (20 + (e[0] - x0) * s, size[1] - 20 - (e[1] - y0) * s)

    img = Image.new("RGB", size, (246, 243, 237))
    dr = ImageDraw.Draw(img)
    for depth, ext, holes, col, eng in sorted(faces, key=lambda f: -f[0]):
        dr.polygon([sc(e) for e in ext], fill=col, outline=(90, 60, 30))
        for h in holes:
            dr.polygon([sc(e) for e in h], fill=(55, 40, 28), outline=(90, 60, 30))
        for e in eng:
            if len(e) > 2:
                dr.polygon([sc(q) for q in e], outline=(40, 70, 170))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


# ------------------------------------------------------------------ uložené projekty
def data_dir() -> Path:
    d = os.environ.get("PREKLIZKA_STAVBY")
    if d:
        p = Path(d)
    elif getattr(sys, "frozen", False):
        p = Path(sys.executable).resolve().parent / "Preklizka_stavby"
    else:
        p = Path.home() / "Preklizka_stavby"
    p.mkdir(parents=True, exist_ok=True)
    return p


def slug(name: str) -> str:
    s = re.sub(r"[^\w\- ]+", "", str(name), flags=re.UNICODE).strip().replace(" ", "_")
    return s[:60] or "stavba"


def list_projects():
    out = []
    for f in sorted(data_dir().glob("*.json")):
        try:
            nm = json.loads(f.read_text(encoding="utf-8")).get("nazev") or f.stem
        except Exception:                                      # noqa: BLE001
            nm = f.stem
        out.append({"id": f.stem, "nazev": nm, "zmeneno": f.stat().st_mtime})
    return sorted(out, key=lambda x: -x["zmeneno"])


def load_project(pid: str):
    f = data_dir() / f"{slug(pid)}.json"
    if not f.exists():
        raise FileNotFoundError(pid)
    return json.loads(f.read_text(encoding="utf-8")), f.stat().st_mtime


def save_project(pid: str, proj: dict) -> tuple[str, float]:
    sid = slug(pid or proj.get("nazev") or "stavba")
    f = data_dir() / f"{sid}.json"
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(proj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, f)
    return sid, f.stat().st_mtime


def png_b64(p, view="predni"):
    return base64.b64encode(render_png(p, view)).decode()


if __name__ == "__main__":                                     # python stavby.py projekt.json -> SVG do aktuální složky
    t0 = time.time()
    pr = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    r = build(pr)
    for i, s in enumerate(r["listy"], 1):
        Path(f"list{i}.svg").write_text(s, encoding="utf-8")
    Path("test_spoje.svg").write_text(r["test"], encoding="utf-8")
    Path("nahled.png").write_bytes(render_png(pr))
    print(len(r["listy"]), "listů", r["varovani"], f"{time.time() - t0:.2f}s")
