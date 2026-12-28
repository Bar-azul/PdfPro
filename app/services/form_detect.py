"""Find the places to fill in on a "flat" PDF form: one with no real form fields, only
lines, boxes and labels (most government and HR forms exported from Word or a design
tool). Works on the vector drawing and the text, not on pixels, so it needs a PDF made
on a computer; a scanned form has no lines to read.

What it returns, per page, in fractions of the page as seen (rotation applied):
- "text": the empty part of a table cell (beside or under its label), or the space
  above a fill-in line. "comb" gives the box edges when the field is a row of digit
  boxes (ID numbers, dates), so each digit can be put in its own box.
- "check": an empty tick box, drawn as a small square or set as a box glyph in a symbol
  font (ZapfDingbats/Wingdings "o"/"q", or ☐).
"""
from __future__ import annotations

import fitz

try:  # OpenCV/numpy come with the OCR stack; without them only lines and boxes are found
    import cv2
    import numpy as np
except Exception:  # pragma: no cover
    cv2 = None
    np = None

_SCALE = 2.0                 # mask pixels per point
_BOX_CHARS = {"o", "q", "n", "p", "r"}  # empty boxes in ZapfDingbats / Wingdings
_BOX_UNICODE = set("☐□❑❒▢◻")
_MAX_FIELDS = 400


def _symbol_font(name: str) -> bool:
    n = name.lower()
    return "dingbat" in n or "wingding" in n or "symbol" in n


def _page_items(page):
    """Text spans (as rects, without the box glyphs) and box glyphs found as text."""
    texts, boxes = [], []
    raw = page.get_text("rawdict", flags=fitz.TEXT_PRESERVE_WHITESPACE)
    for b in raw.get("blocks", []):
        for line in b.get("lines", []):
            for s in line.get("spans", []):
                sym = _symbol_font(s.get("font", ""))
                for ch in s.get("chars", []):
                    c = ch.get("c", "")
                    r = fitz.Rect(ch["bbox"])
                    if (sym and c in _BOX_CHARS) or c in _BOX_UNICODE:
                        # the glyph's box: square, centred on the character cell
                        side = min(max(r.width, r.height * 0.7), 14)
                        cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
                        boxes.append(fitz.Rect(cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2))
                    elif c.strip() and c != "_":
                        texts.append(r)
                    elif c == "_":
                        texts.append(("_", r))
    return texts, boxes


def _segments(page):
    """Line segments of the drawing, with thin filled rectangles counted as lines."""
    segs, rects = [], []
    for path in page.get_drawings():
        filled = path.get("fill") is not None
        stroked = path.get("color") is not None or not filled
        fill = path.get("fill") or (1, 1, 1)
        light = sum(fill) / 3 > 0.92
        for it in path["items"]:
            if it[0] == "l":
                segs.append((it[1], it[2]))
            elif it[0] == "re":
                r = it[1]
                if min(r.width, r.height) < 2.2 and not light:
                    # a rule drawn as a thin filled bar
                    if r.width >= r.height:
                        segs.append((fitz.Point(r.x0, (r.y0 + r.y1) / 2), fitz.Point(r.x1, (r.y0 + r.y1) / 2)))
                    else:
                        segs.append((fitz.Point((r.x0 + r.x1) / 2, r.y0), fitz.Point((r.x0 + r.x1) / 2, r.y1)))
                elif stroked or not light:
                    rects.append(r)
                    segs.extend([(r.tl, r.tr), (r.tr, r.br), (r.br, r.bl), (r.bl, r.tl)])
            elif it[0] == "qu":
                q = it[1]
                pts = [q.ul, q.ur, q.lr, q.ll]
                for i in range(4):
                    segs.append((pts[i], pts[(i + 1) % 4]))
    return segs, rects


def _overlaps(a: fitz.Rect, b: fitz.Rect, pad: float = 0) -> bool:
    return a.x0 - pad < b.x1 and b.x0 - pad < a.x1 and a.y0 - pad < b.y1 and b.y0 - pad < a.y1


def _free_band(cell: fitz.Rect, inside: list[fitz.Rect]):
    """The biggest empty strip of a cell next to its label: under it, beside it, or the
    whole cell when it has no text."""
    pad = 1.2
    c = fitz.Rect(cell.x0 + pad, cell.y0 + pad, cell.x1 - pad, cell.y1 - pad)
    if not inside:
        return c
    t = fitz.Rect(inside[0])
    for r in inside[1:]:
        t |= r
    if t.get_area() > 0.6 * c.get_area():
        return None
    cands = [
        fitz.Rect(c.x0, t.y1 + 1, c.x1, c.y1),    # under the label
        fitz.Rect(c.x0, c.y0, c.x1, t.y0 - 1),    # above
        fitz.Rect(c.x0, c.y0, t.x0 - 2, c.y1),    # left of it (labels in Hebrew sit on the right)
        fitz.Rect(t.x1 + 2, c.y0, c.x1, c.y1),    # right of it
    ]
    best = None
    for b in cands:
        if b.height < 7 or b.width < 16:
            continue
        if any(_overlaps(b, r, -0.5) for r in inside):
            continue
        if best is None or b.get_area() > best.get_area():
            best = b
    return best


def _comb(field: fitz.Rect, segs) -> list[float] | None:
    """Short upright ticks inside a field split it into digit boxes: return the box edges."""
    xs = []
    for a, b in segs:
        if abs(a.x - b.x) > 0.6:
            continue
        y0, y1 = min(a.y, b.y), max(a.y, b.y)
        if y1 - y0 > field.height + 2 or y1 - y0 < 2:
            continue
        x = (a.x + b.x) / 2
        if field.x0 + 1 < x < field.x1 - 1 and y1 > field.y0 + field.height * 0.4 and y0 < field.y1 + 1:
            xs.append(x)
    xs = sorted(set(round(x, 1) for x in xs))
    if len(xs) < 3:
        return None
    gaps = [b - a for a, b in zip(xs, xs[1:])]
    g = sorted(gaps)[len(gaps) // 2]
    if g < 5 or g > 30 or any(abs(x - g) > g * 0.35 for x in gaps):
        return None
    edges = [xs[0] - g] + xs + [xs[-1] + g]
    # the outer edges are the cell walls, just outside the field band
    edges = [min(max(e, field.x0), field.x1) for e in edges if field.x0 - 3.5 <= e <= field.x1 + 3.5]
    return edges if len(edges) >= 4 else None


def detect_page(page) -> list[dict]:
    W, H = page.rect.width, page.rect.height
    texts_raw, box_glyphs = _page_items(page)
    underscores = [r for k, r in (t for t in texts_raw if isinstance(t, tuple))]
    texts = [t for t in texts_raw if not isinstance(t, tuple)]
    segs, rects = _segments(page)
    fields: list[tuple[str, fitz.Rect, dict]] = []

    # tick boxes drawn as small squares
    for r in rects:
        if 5 <= r.width <= 16 and 5 <= r.height <= 16 and abs(r.width - r.height) < 2.5:
            if not any(_overlaps(r, t, -1) for t in texts):
                box_glyphs.append(fitz.Rect(r))
    seen = []
    for r in box_glyphs:
        if any(abs(r.x0 - s.x0) < 2 and abs(r.y0 - s.y0) < 2 for s in seen):
            continue
        seen.append(r)
        fields.append(("check", r, {}))

    cell_fields = []
    if cv2 is not None:
        mw, mh = int(W * _SCALE) + 2, int(H * _SCALE) + 2
        mask = np.zeros((mh, mw), np.uint8)
        for a, b in segs:
            cv2.line(mask, (int(a.x * _SCALE), int(a.y * _SCALE)), (int(b.x * _SCALE), int(b.y * _SCALE)), 255, 2)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(255 - mask, connectivity=4)
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if x <= 1 or y <= 1 or x + w >= mw - 2 or y + h >= mh - 2:
                continue  # the page background
            if area < 0.82 * w * h:
                continue  # not a rectangle
            cell = fitz.Rect(x / _SCALE, y / _SCALE, (x + w) / _SCALE, (y + h) / _SCALE)
            if cell.width < 10 or cell.height < 8 or cell.get_area() > 0.2 * W * H:
                continue
            if any(_overlaps(cell, g, -1) for g in box_glyphs):
                continue  # a row of tick boxes and their options
            inside = [t for t in texts if cell.contains(fitz.Point((t.x0 + t.x1) / 2, (t.y0 + t.y1) / 2))]
            band = _free_band(cell, inside)
            if band is None:
                continue
            extra = {}
            comb = _comb(band, segs)
            if comb:
                extra["comb"] = comb
            cell_fields.append(band)
            fields.append(("text", band, extra))

    # fill-in lines: a long horizontal rule with nothing written above it
    horiz = []
    for a, b in segs:
        if abs(a.y - b.y) < 0.6 and abs(a.x - b.x) >= 18:
            horiz.append((min(a.x, b.x), max(a.x, b.x), (a.y + b.y) / 2))
    for x0, x1, y in horiz:
        band = fitz.Rect(x0 + 1, y - 13, x1 - 1, y - 1)
        hits = [t for t in texts if _overlaps(band, t, -0.5)]
        if hits:
            # the line above can reach into the band: start the band under it
            band.y0 = max(t.y1 for t in hits) + 0.3
            if band.height < 7 or any(_overlaps(band, t, -0.5) for t in texts):
                continue
        if any(_overlaps(band, c, 1) for c in cell_fields):
            continue
        if any(o != (x0, x1, y) and 0 < y - o[2] < 12 and o[0] < x1 and x0 < o[1] for o in horiz):
            continue  # another rule right above: it's a cell, not a fill-in line
        fields.append(("text", band, {}))
        cell_fields.append(band)
    # fill-in lines typed as underscores: "______" (one glyph each; join the runs)
    runs = []
    for r in sorted(underscores, key=lambda q: (round(q.y1), q.x0)):
        last = runs[-1] if runs else None
        if last is not None and abs(last.y1 - r.y1) < 1.5 and -1 < r.x0 - last.x1 < 2.5:
            last |= r
        else:
            runs.append(fitz.Rect(r))
    for r in runs:
        band = fitz.Rect(r.x0, r.y1 - 13, r.x1, r.y1 - 0.5)
        if band.width >= 14 and not any(_overlaps(band, c, 0) for c in cell_fields):
            fields.append(("text", band, {}))

    # into fractions of the page as seen
    m = page.rotation_matrix
    vis = page.rect * m
    VW, VH = abs(vis.width), abs(vis.height)
    out = []
    for kind, r, extra in fields[:_MAX_FIELDS]:
        v = (r * m).normalize()
        f = {"kind": kind, "x": round(v.x0 / VW, 5), "y": round(v.y0 / VH, 5),
             "w": round(v.width / VW, 5), "h": round(v.height / VH, 5)}
        if "comb" in extra and page.rotation == 0:
            f["comb"] = [round(e / VW, 5) for e in extra["comb"]]
        out.append(f)
    return out


def detect(path, max_pages: int = 10) -> list[dict]:
    pages = []
    with fitz.open(path) as doc:
        for i, page in enumerate(doc):
            if i >= max_pages:
                break
            if any(True for _ in (page.widgets() or [])):
                pages.append({"page": i + 1, "fields": []})  # a real form: the editor uses its own fields
                continue
            pages.append({"page": i + 1, "fields": detect_page(page)})
    return pages
