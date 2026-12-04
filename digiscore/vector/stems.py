"""
Stem and beam geometry extraction.
Links each notehead to its own stem, and counts only the beams that touch that stem.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class Stem:
    x: float
    y0: float  # top
    y1: float  # bottom


@dataclass
class Beam:
    points: List[Tuple[float, float]] = field(default_factory=list)
    x0: float = 0.0
    x1: float = 0.0

    def y_range_at(self, x: float) -> Optional[Tuple[float, float]]:
        """Vertical extent of the beam polygon at abscissa x (None if outside)."""
        if x < self.x0 - 0.8 or x > self.x1 + 0.8:
            return None
        x = min(max(x, self.x0), self.x1)
        ys = []
        n = len(self.points)
        for i in range(n):
            (ax, ay), (bx, by) = self.points[i], self.points[(i + 1) % n]
            if abs(bx - ax) < 1e-6:
                if abs(x - ax) < 0.05:
                    ys.extend([ay, by])
                continue
            if min(ax, bx) - 1e-6 <= x <= max(ax, bx) + 1e-6:
                t = (x - ax) / (bx - ax)
                ys.append(ay + t * (by - ay))
        if not ys:
            return None
        return min(ys), max(ys)


def _polygon_points(drawing) -> List[Tuple[float, float]]:
    pts = []
    for it in drawing["items"]:
        if it[0] == "l":
            for p in (it[1], it[2]):
                pt = (p.x, p.y)
                if not pts or abs(pts[-1][0] - pt[0]) > 1e-3 or abs(pts[-1][1] - pt[1]) > 1e-3:
                    pts.append(pt)
        elif it[0] == "re":
            r = it[1]
            pts.extend([(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)])
        elif it[0] == "qu":
            q = it[1]
            pts.extend([(q.ul.x, q.ul.y), (q.ur.x, q.ur.y), (q.lr.x, q.lr.y), (q.ll.x, q.ll.y)])
        else:
            return []
    if len(pts) > 1 and abs(pts[0][0] - pts[-1][0]) < 1e-3 and abs(pts[0][1] - pts[-1][1]) < 1e-3:
        pts.pop()
    return pts


def _rect_dropped(r) -> bool:
    """An intersection result to throw away: PyMuPDF calls any zero-width or
    zero-height rectangle "empty", which would lose every stroke (stems,
    staff lines) under the page's own clip."""
    return r.is_infinite or r.x0 > r.x1 or r.y0 > r.y1


def clipped_page_drawings(page) -> List[dict]:
    """
    The page's drawn paths, each cut down to the clip rectangle in force where
    it is drawn. Some engravers draw a fractional (partial) secondary beam as a
    full-width parallelogram and clip it to the beamlet stub at one stem: the
    raw path claims the whole span while the ink shows only the stub, so a
    dotted eighth + sixteenth would read as two sixteenths.
    """
    import pymupdf

    out: List[dict] = []
    clips: List[Tuple[int, object]] = []  # (nesting depth, Rect)
    for d in page.get_drawings(extended=True):
        dtype = d.get("type", "")
        lvl = d.get("level", 0)
        if dtype == "clip":
            # A clip set at depth lvl is dead once drawing descends back to
            # lvl; entries arrive interleaved, so drop dead ones by level
            clips = [c for c in clips if c[0] < lvl]
            sc = d.get("scissor")
            if sc is not None:
                clips.append((lvl, pymupdf.Rect(sc)))
            continue
        if dtype not in ("f", "fs", "s"):
            continue
        clips = [c for c in clips if c[0] < lvl]
        rect = d.get("rect")
        if rect is None:
            continue
        if clips:
            for _, c in clips:
                rect = rect & c
            if _rect_dropped(rect):
                continue
            d = _clip_drawing(d, rect)
        d["rect"] = rect
        out.append(d)
    return out


def _clip_drawing(d: dict, clip) -> dict:
    """Cuts a path's items down to an axis-aligned clip rectangle."""
    import pymupdf

    items = d.get("items", [])
    if items and all(it[0] == "re" for it in items):
        new = []
        for it in items:
            r = pymupdf.Rect(it[1]) & clip
            if not _rect_dropped(r):
                new.append(("re", r))
        d["items"] = new
        return d
    if d.get("type") == "s":
        new = []
        for it in items:
            if it[0] == "l":
                seg = _clip_segment((it[1].x, it[1].y), (it[2].x, it[2].y), clip)
                if seg:
                    new.append(("l", pymupdf.Point(seg[0][0], seg[0][1]),
                                pymupdf.Point(seg[1][0], seg[1][1])))
            else:
                new.append(it)
        d["items"] = new
        return d
    pts = _polygon_points(d)
    if len(pts) >= 3:
        pts = _clip_polygon(pts, clip)
        if len(pts) >= 3:
            d["items"] = [
                ("l", pymupdf.Point(pts[i][0], pts[i][1]),
                 pymupdf.Point(pts[(i + 1) % len(pts)][0], pts[(i + 1) % len(pts)][1]))
                for i in range(len(pts))
            ]
        else:
            d["items"] = []
    return d


def _clip_segment(a, b, r):
    """Liang-Barsky: the part of segment a-b inside rect r, or None."""
    x0, y0, x1, y1 = a[0], a[1], b[0], b[1]
    dx, dy = x1 - x0, y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x0 - r.x0), (dx, r.x1 - x0), (-dy, y0 - r.y0), (dy, r.y1 - y0)):
        if p == 0:
            if q < 0:
                return None
        else:
            t = q / p
            if p < 0:
                t0 = max(t0, t)
            else:
                t1 = min(t1, t)
    if t0 > t1:
        return None
    return ((x0 + t0 * dx, y0 + t0 * dy), (x0 + t1 * dx, y0 + t1 * dy))


def _clip_polygon(pts, r):
    """Sutherland-Hodgman: a polygon clipped to rect r."""
    def _edge(poly, inside, cross):
        out = []
        n = len(poly)
        for i in range(n):
            cur, nxt = poly[i], poly[(i + 1) % n]
            if inside(cur):
                out.append(cur)
                if not inside(nxt):
                    out.append(cross(cur, nxt))
            elif inside(nxt):
                out.append(cross(cur, nxt))
                out.append(nxt)
        return out

    for inside, cross in (
        (lambda p: p[0] >= r.x0, lambda a, b: (r.x0, a[1] + (b[1] - a[1]) * (r.x0 - a[0]) / (b[0] - a[0]))),
        (lambda p: p[0] <= r.x1, lambda a, b: (r.x1, a[1] + (b[1] - a[1]) * (r.x1 - a[0]) / (b[0] - a[0]))),
        (lambda p: p[1] >= r.y0, lambda a, b: (a[0] + (b[0] - a[0]) * (r.y0 - a[1]) / (b[1] - a[1]), r.y0)),
        (lambda p: p[1] <= r.y1, lambda a, b: (a[0] + (b[0] - a[0]) * (r.y1 - a[1]) / (b[1] - a[1]), r.y1)),
    ):
        pts = _edge(pts, inside, cross)
        if not pts:
            return []
    return pts


def extract_stems_and_beams(drawings, line_spacing: float = 5.0) -> Tuple[List[Stem], List[Beam]]:
    """
    Stems: thin vertical strokes (or thin filled rectangles) shorter than ~8 staff spaces.
    Beams: filled quadrilaterals, wider than about one staff space, about half a space thick.
    """
    sp = line_spacing
    stems: List[Stem] = []
    beams: List[Beam] = []
    hatch: List[tuple] = []
    for d in drawings:
        r = d["rect"]
        dtype = d.get("type", "")
        items = d.get("items", [])

        # Stroked vertical line
        if "s" in dtype and len(items) == 1 and items[0][0] == "l":
            p1, p2 = items[0][1], items[0][2]
            if abs(p1.x - p2.x) < 0.3 and 0.3 * sp <= abs(p1.y - p2.y) <= 8.5 * sp:
                stems.append(Stem(x=(p1.x + p2.x) / 2, y0=min(p1.y, p2.y), y1=max(p1.y, p2.y)))
            elif abs(p2.x - p1.x) >= 0.8 * sp and abs(p2.y - p1.y) < abs(p2.x - p1.x):
                if p1.x > p2.x:
                    p1, p2 = p2, p1
                hatch.append((p1.x, p1.y, p2.x, p2.y, d.get("width") or 0.0))
            continue

        if "f" not in dtype:
            continue
        if r.width > 60 * sp or r.height > 12 * sp:
            continue  # page backgrounds, brackets

        # Thin filled rectangle used as a stem
        if r.width < 0.3 * sp and 0.3 * sp <= r.height <= 8.0 * sp:
            stems.append(Stem(x=(r.x0 + r.x1) / 2, y0=r.y0, y1=r.y1))
            continue

        pts = _polygon_points(d)
        # 4 = a beam; 3 or 5+ = the same beam clipped to a fractional stub
        if not (3 <= len(pts) <= 8):
            continue
        # Thickness: vertical extent at the middle of the shape
        b = Beam(points=pts, x0=min(p[0] for p in pts), x1=max(p[0] for p in pts))
        if b.x1 - b.x0 < 0.8 * sp:
            continue
        yr = b.y_range_at((b.x0 + b.x1) / 2)
        if not yr:
            continue
        thick = yr[1] - yr[0]
        if 0.25 * sp <= thick <= 0.9 * sp:
            beams.append(b)
    beams.extend(_hatched_beams(hatch, sp))
    return [t for t in _chain_stems(stems) if 1.2 * sp <= t.y1 - t.y0 <= 8.5 * sp], beams


def _chain_stems(stems: List[Stem]) -> List[Stem]:
    """
    Joins stem pieces on one line that touch end to end (some programs draw a
    chord's stem from head to head); drops strokes repeated side by side.
    """
    out: List[Stem] = []
    for st in sorted(stems, key=lambda t: (t.y0, t.x)):
        for o in out:
            if abs(o.x - st.x) < 0.6 and st.y0 <= o.y1 + 0.3 and st.y1 >= o.y0 - 0.3:
                o.y0, o.y1 = min(o.y0, st.y0), max(o.y1, st.y1)
                break
        else:
            out.append(Stem(x=st.x, y0=st.y0, y1=st.y1))
    return out


def _hatched_beams(lines: List[tuple], sp: float) -> List[Beam]:
    """
    Some programs (Mozart) fill a beam with a stack of thin parallel strokes:
    lines with the same ends in x, each a little lower than the last.
    """
    groups = {}
    for ln in lines:
        groups.setdefault((round(ln[0], 1), round(ln[2], 1)), []).append(ln)
    out = []
    for g in groups.values():
        g.sort(key=lambda ln: ln[1])
        run = [g[0]]
        for ln in g[1:] + [None]:
            prev = run[-1]
            if ln is not None and ln[1] - prev[1] <= 0.3 and abs((ln[3] - ln[1]) - (prev[3] - prev[1])) < 0.1:
                run.append(ln)
                continue
            if len(run) >= 3:
                a, b = run[0], run[-1]
                w = a[4] / 2
                thick = b[1] - a[1] + 2 * w
                if 0.25 * sp <= thick <= 0.9 * sp:
                    pts = [(a[0], a[1] - w), (a[2], a[3] - w), (b[2], b[3] + w), (b[0], b[1] + w)]
                    out.append(Beam(points=pts, x0=a[0], x1=a[2]))
            if ln is not None:
                run = [ln]
    return out


def find_stem_for_note(note: dict, stems: List[Stem], line_spacing: float) -> Optional[Stem]:
    """The stem attached to the notehead's right edge (stem up) or left edge (stem down)."""
    bbox = note.get("bbox")
    if not bbox:
        return None
    hx0, hx1 = bbox[0], bbox[2]
    hy = note["y"]
    tol_x = max(0.9, 0.2 * line_spacing)
    tol_y = 0.75 * line_spacing
    best, best_d = None, None
    for s in stems:
        if not (s.y0 - tol_y <= hy <= s.y1 + tol_y):
            continue
        # Some fonts (e.g. Sibelius Opus) report the advance width as the glyph box,
        # so the stem can lie inside the box rather than on its edge.
        if not (hx0 - tol_x <= s.x <= hx1 + tol_x):
            continue
        dx = min(abs(s.x - hx1), abs(s.x - hx0))
        # Prefer stems ending at the notehead: a neighbour's stem whose end
        # merely reaches into this head's ink must not win (its own head
        # attaches to it far better)
        dy = min(abs(hy - s.y0), abs(hy - s.y1))
        score = dx + dy
        if best is None or score < best_d:
            best, best_d = s, score
    return best


def count_beams_on_stem(stem: Stem, beams: List[Beam], line_spacing: float) -> int:
    """Number of distinct beams (including partial beam hooks) touching the stem.
    One beam split into two polygons at a stem's own x (LilyPond draws the
    primary beam piecewise) must count once: its parts share the edge at the
    stem and overlap in y."""
    count = 0
    tol = 0.3 * line_spacing
    touched: List[Tuple[float, float]] = []
    for b in beams:
        yr = b.y_range_at(stem.x)
        if yr is None:
            continue
        if yr[1] >= stem.y0 - tol and yr[0] <= stem.y1 + tol:
            # A part of a beam already counted at this stem: same edge, same level
            if any(abs((yr[0] + yr[1]) - (p[0] + p[1])) < 0.6 * line_spacing
                   and max(yr[0], p[0]) <= min(yr[1], p[1]) + 0.1 * line_spacing for p in touched):
                continue
            touched.append(yr)
            count += 1
    return count
