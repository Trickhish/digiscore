"""
Full vector score parser.
Extracts staves, systems, clefs, notes, measures, and lyrics from vector PDF pages.
"""

from typing import Dict, List, Optional, Tuple
import pymupdf

from digiscore.vector.ties import find_arcs, mark_ties
from digiscore.smufl import detect_capella_aliases, detect_named_fonts, glyph_trace, detect_mscore_flavour, get_glyph_name, is_clef, is_notehead, is_rest
from digiscore.vector.duration import resolve_note_durations
from digiscore.vector.lyrics import extract_lyrics_for_staff, extract_text_tokens, find_footer_words, match_syllables_to_notes, styled_tokens
from digiscore.vector.measure import create_measures_for_staff, extract_barlines_for_staff, find_endings, find_repeat_dots, _weak_barline_xs, _span_barline_xs
from digiscore.vector.pitch import calculate_pitch_from_y
from digiscore.vector.staff import Staff, System, detect_staves_on_page, group_staves_into_systems
from digiscore.vector.stems import extract_stems_and_beams, find_stem_for_note, clipped_page_drawings
from digiscore.vector.voices import assign_voices


def _head_staff(head: dict, staves: List[Staff], heads: List[dict], stems) -> Optional[Staff]:
    """
    The staff of a notehead: the nearest, except a head between two staves that
    shares its stem with heads lying inside the other staff (a chord written
    across the gap belongs to the staff holding most of it).
    """
    near = nearest_staff(head, staves)
    if near is None or near.top_y <= head["y"] <= near.bottom_y:
        return near
    sp = near.line_spacing
    stem = find_stem_for_note(head, stems, sp)
    if stem is None:
        return near
    votes: Dict[int, int] = {}
    for h in heads:
        if h is head or abs(h["x"] - head["x"]) > 0.5 * sp:
            continue
        if not (stem.y0 - sp <= h["y"] <= stem.y1 + sp):
            continue
        st = nearest_staff(h, staves)
        if st is not None and st.top_y <= h["y"] <= st.bottom_y:
            votes[id(st)] = votes.get(id(st), 0) + 1
    if votes:
        best = max(votes, key=votes.get)
        for st in staves:
            if id(st) == best:
                return st
    # No head of the chord inside a staff: the staff its stem runs into
    for st in staves:
        if st is near or not (st.x_min - 5 <= head["x"] <= st.x_max + 5):
            continue
        overlap = min(stem.y1, st.bottom_y) - max(stem.y0, st.top_y)
        if overlap >= 1.5 * sp and abs(head["y"] - (st.top_y + st.bottom_y) / 2) < 8 * sp:
            return st
    return near


def nearest_staff(glyph: dict, staves: List[Staff]) -> Optional[Staff]:
    """The staff whose vertical span is closest to the glyph (each symbol belongs to one staff)."""
    best, best_d = None, None
    for s in staves:
        if not (s.x_min - 5 <= glyph["x"] <= s.x_max + 5):
            continue
        y = glyph["y"]
        d = 0.0 if s.top_y <= y <= s.bottom_y else min(abs(y - s.top_y), abs(y - s.bottom_y))
        if best is None or d < best_d:
            best, best_d = s, d
    return best


def _note_out(n: dict, voice: int) -> dict:
    """Copy of a note for the writer, without geometry objects."""
    out = {k: v for k, v in n.items() if k not in ("stem", "bbox")}
    out["voice"] = voice
    return out


_TIME_SYMBOLS = {"timeSigCommon": (4, 4, "common"), "timeSigCutCommon": (2, 2, "cut")}


def read_time_signatures(glyphs: List[dict], staff: Staff, x_lo: float, x_hi: float = float("inf")
                         ) -> List[Tuple[float, int, int, Optional[str]]]:
    """
    Time signatures on a staff between x_lo and x_hi: (x, beats, beat_type, symbol).
    A signature is a common/cut symbol, or a row of digits above the middle line
    over a row below it (each row may hold several digits, e.g. 12 over 8).
    """
    sp = staff.line_spacing
    mid = (staff.top_y + staff.bottom_y) / 2
    found = [
        g for g in glyphs
        if g["name"].startswith("timeSig") and x_lo - 1 <= g["x"] < x_hi
        and staff.top_y - sp <= g["y"] <= staff.bottom_y + sp
    ]
    out = []
    for g in found:
        if g["name"] in _TIME_SYMBOLS:
            out.append((g["x"], *_TIME_SYMBOLS[g["name"]]))
    digits = sorted((g for g in found if g["name"][7:].isdigit()), key=lambda g: g["x"])
    # Cluster digits that overlap horizontally into one signature
    clusters: List[List[dict]] = []
    for g in digits:
        if clusters and g["x"] - max(d["x"] for d in clusters[-1]) < 1.5 * sp:
            clusters[-1].append(g)
        else:
            clusters.append([g])
    for cl in clusters:
        top = sorted((g for g in cl if g["y"] <= mid + 0.5), key=lambda g: g["x"])
        bot = sorted((g for g in cl if g["y"] > mid + 0.5), key=lambda g: g["x"])
        if not top or not bot:
            continue
        beats = int("".join(g["name"][7:] for g in top))
        beat_type = int("".join(g["name"][7:] for g in bot))
        if beats > 0 and beat_type in (1, 2, 4, 8, 16, 32):
            out.append((min(g["x"] for g in cl), beats, beat_type, None))
    return sorted(out)


def find_key_changes(accidentals, staff: Staff, measures, heads, header_end: float) -> Dict[int, Tuple[int, float]]:
    """
    Key signatures at the start of a bar inside the staff: a run of accidentals
    right after the opening barline, none of which belongs to a notehead
    (naturals cancel the old key). Returns {id(measure): (fifths, end x)}.
    """
    sp = staff.line_spacing
    out = {}
    for m in measures:
        if m.x0 <= header_end + sp:
            continue
        first_head = min((h["x"] for h in heads if m.x0 < h["x"] < m.x1), default=m.x1)
        run = sorted(
            (a for a in accidentals
             if m.x0 - 0.5 * sp < a["x"] < first_head
             and staff.top_y - 2 * sp <= a["y"] <= staff.bottom_y + 2 * sp),
            key=lambda a: a["x"],
        )
        if not run:
            continue
        # A note's own accidental sits right against its notehead, at its height
        def _own(a):
            return any(abs(h["y"] - a["y"]) < 0.4 * sp and -0.2 * sp < h["bbox"][0] - a["bbox"][2] < 1.0 * sp
                       for h in heads if m.x0 < h["x"] < m.x1)
        if _own(run[-1]):
            run = run[:-1]
        signed = [a for a in run if "Sharp" in a["name"] or "Flat" in a["name"]]
        naturals = [a for a in run if "Natural" in a["name"]]
        if not signed and len(naturals) < 2:
            continue
        sharps = sum("Sharp" in a["name"] for a in signed)
        flats = sum("Flat" in a["name"] for a in signed)
        if sharps and flats:
            continue
        out[id(m)] = (sharps - flats, run[-1]["x"] + 0.5)
    return out


def find_time_signature_changes(glyphs: List[dict], staff: Staff, after_x: float):
    """Time signatures on the staff right of the staff header."""
    return read_time_signatures(glyphs, staff, after_x)


def _pair_ties(parts: List[dict]) -> None:
    """Keep a tie only when its start and stop are consecutive notes of one voice at the same pitch."""
    def key(n):
        return (n.get("step"), n.get("octave"), n.get("alter", 0))

    for p in parts:
        seqs: Dict[int, List[dict]] = {}
        for m in p["measures"]:
            for v_idx, v in enumerate(m.get("voices", [])):
                for ev in v:
                    if ev:
                        seqs.setdefault(v_idx, []).append(ev)
        for seq in seqs.values():
            ok = set()
            for i in range(len(seq) - 1):
                for a in seq[i]:
                    for b in seq[i + 1]:
                        # An accidental carries through a tie into the next bar
                        if (a.get("tie_start") and b.get("tie_stop") and not a.get("is_rest")
                                and (a.get("step"), a.get("octave")) == (b.get("step"), b.get("octave"))
                                and a.get("alter", 0) != b.get("alter", 0) and not b.get("accidental")):
                            b["alter"] = a.get("alter", 0)
                        if a.get("tie_start") and b.get("tie_stop") and not a.get("is_rest") and key(a) == key(b):
                            ok.update({(id(a), "tie_start"), (id(b), "tie_stop")})
            for ev in seq:
                for n in ev:
                    for flag in ("tie_start", "tie_stop"):
                        if n.get(flag) and (id(n), flag) not in ok:
                            n.pop(flag)


_ink_cache: Dict[Tuple[str, str], Optional[Tuple[float, float]]] = {}
_doc_for_ink: List = []


def _glyph_ink_x(font: str, char: str) -> Optional[Tuple[float, float]]:
    """Horizontal ink extent of a glyph in em units, from the embedded font."""
    key = (font, char)
    if key in _ink_cache:
        return _ink_cache[key]
    _ink_cache[key] = None
    if not _doc_for_ink:
        return None
    doc = _doc_for_ink[0]
    try:
        import io
        for page in doc:
            for f in page.get_fonts():
                if f[3] != font and f[3].split("+", 1)[-1] != font.split("+", 1)[-1]:
                    continue
                _, ext, _, buf = doc.extract_font(f[0])
                from fontTools.pens.boundsPen import BoundsPen
                if ext == "cff":
                    from fontTools.cffLib import CFFFontSet
                    cs = CFFFontSet()
                    cs.decompile(io.BytesIO(buf), None)
                    fnt = cs[cs.fontNames[0]]
                    # Subsets renumber their codes; the glyph names stay
                    from fontTools.agl import UV2AGL
                    name = UV2AGL.get(ord(char))
                    if not name or name not in fnt.CharStrings:
                        return None
                    bp = BoundsPen(None)
                    fnt.CharStrings[name].draw(bp)
                    if bp.bounds:
                        _ink_cache[key] = (bp.bounds[0] / 1000.0, bp.bounds[2] / 1000.0)
                elif ext in ("ttf", "otf"):
                    from fontTools.ttLib import TTFont
                    t = TTFont(io.BytesIO(buf), lazy=True)
                    name = None
                    # Subsets often carry only a symbol (3,0) or Mac (1,0) map: codes F0xx or xx
                    for tbl in t["cmap"].tables:
                        for code in (ord(char), 0xF000 + ord(char)):
                            name = name or tbl.cmap.get(code)
                    if name:
                        upm = t["head"].unitsPerEm
                        try:
                            gs = t.getGlyphSet()
                            bp = BoundsPen(gs)
                            gs[name].draw(bp)
                            bounds = bp.bounds
                        except Exception:
                            # A subset with a damaged hmtx: the glyph's own header has its bounds
                            g = t["glyf"][name]
                            bounds = (g.xMin, g.yMin, g.xMax, g.yMax) if getattr(g, "numberOfContours", 0) else None
                        if bounds:
                            _ink_cache[key] = (bounds[0] / upm, bounds[2] / upm)
                return _ink_cache[key]
    except Exception:
        return None
    return None


def _dot_ink_raster(page, g: dict) -> dict:
    """
    The dot of a font whose glyphs cannot be measured (a subset with a damaged table):
    found as ink, a small round blot on the dot's own height inside the glyph's box.
    """
    import numpy as np
    import cv2
    try:
        x0, x1 = g["bbox"][0], g["bbox"][2]
        sz = g.get("size") or 10.0
        clip = pymupdf.Rect(x0 - 1, g["y"] - 0.2 * sz, x1 + 1, g["y"] + 0.2 * sz)
        pix = page.get_pixmap(dpi=300, clip=clip, colorspace=pymupdf.csGRAY)
        ink = (np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width) < 128).astype(np.uint8)
        n, _, stats, cent = cv2.connectedComponentsWithStats(ink)
        sc = 300 / 72.0
        blobs = []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            wp, hp = w / sc, h / sc
            # A dot: small (under ~0.15 em), round, solid
            if 0.02 * sz < wp < 0.15 * sz and 0.02 * sz < hp < 0.15 * sz and 0.7 < wp / hp < 1.4 and area > 0.6 * w * h:
                blobs.append((clip.x0 + cent[i][0] / sc, clip.y0 + cent[i][1] / sc))
        if blobs:
            bx, by = max(blobs)                       # the rightmost: the head's own blots lie left of it
            out = dict(g)
            out["x"] = bx
            return out
    except Exception:
        pass
    return g


def _dot_ink(g: dict, page=None) -> dict:
    """
    A dot placed by its ink: some fonts (capella) draw the dot well right of
    the glyph origin, which then sits inside the notehead.
    """
    size = g.get("size") or 0.0
    ink = _glyph_ink_x(g.get("font", ""), g.get("char", "")) if size else None
    if ink is None and page is not None and size and g.get("bbox") and g["bbox"][2] - g["bbox"][0] > 0.3 * size:
        return _dot_ink_raster(page, g)
    if not ink or ink[0] < 0.15:
        return g
    out = dict(g)
    out["x"] = g["x"] + ink[0] * size
    return out


def _resolve_grace(notes: List[dict], sp: float) -> None:
    """
    Small heads are grace notes only when packed tightly in front of a
    full-size note (directly or through other grace notes); small notes spaced
    out on their own are cue notes, which take their time.
    """
    heads = sorted((n for n in notes if not n.get("is_rest")), key=lambda n: n["x"])
    for n in heads:
        n["small"] = bool(n.get("grace"))
    xs = sorted({round(n["x"], 1) for n in heads})
    by_x: Dict[float, List[dict]] = {}
    for n in heads:
        by_x.setdefault(round(n["x"], 1), []).append(n)
    grace_x: Dict[float, bool] = {}
    for i in range(len(xs) - 1, -1, -1):
        x = xs[i]
        group = by_x[x]
        if not all(n.get("grace") for n in group):
            grace_x[x] = False
            continue
        ok = False
        if i + 1 < len(xs):
            nx = xs[i + 1]
            d = nx - x
            nxt_small = all(n.get("small") for n in by_x[nx])
            # Led into a full-size note, directly or through a tight run of grace notes
            ok = (not nxt_small and d < 4.0 * sp) or (grace_x.get(nx, False) and d < 2.5 * sp)
        grace_x[x] = ok
        for n in group:
            n["grace"] = ok


_TUPLET_NORMAL = {3: 2, 5: 4, 6: 4, 7: 4}


_MUSIC_TEXT_FONTS = ("opus", "maestro", "emmentaler", "lilypond", "bravura", "petaluma",
                     "gonville", "engraver", "sonata", "jazz", "leland", "stanza", "sequoia")


def _rest_ink_span(page, r: dict, staff) -> Optional[Tuple[float, float]]:
    """
    Vertical ink extent (page y) of a rest glyph: the rectangle's rows, found
    between the staff lines its cell spans (a font whose glyphs cannot be
    measured draws whole and half rests identically in the text layer).
    """
    import numpy as np
    try:
        sp = staff.line_spacing
        clip = pymupdf.Rect(r["x"] - 0.3 * sp, staff.top_y - 0.4 * sp,
                            r["x"] + 1.8 * sp, staff.bottom_y + 0.4 * sp)
        pix = page.get_pixmap(dpi=300, clip=clip, colorspace=pymupdf.csGRAY)
        ink = (np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width) < 128)
        sc = 300 / 72.0
        line_rows = [(staff.top_y + k * sp - clip.y0) * sc for k in range(5)]
        band = [(line_rows[k], line_rows[k + 1]) for k in range(4)]
        # Column band strictly inside the glyph: the rest body, without neighbours
        col0 = int(pix.width * 0.35)
        col1 = int(pix.width * 0.75)
        rows = ink[:, col0:col1].any(axis=1)
        # Runs of dark rows; each run's page-y extent, grown through a staff line
        # it touches (the line's own rows are ink too)
        runs = []
        start = None
        for i, dark in enumerate(rows):
            if dark and start is None:
                start = i
            elif not dark and start is not None:
                runs.append((start, i - 1))
                start = None
        if start is not None:
            runs.append((start, len(rows) - 1))
        best = None
        for a, b in runs:
            ya, yb = clip.y0 + a / sc, clip.y0 + b / sc
            # Grow across a staff line the run ends against (0.15 sp each side)
            g = 0.15 * sp
            for ly in (staff.top_y + k * sp for k in range(5)):
                for edge in (ya, yb):
                    if abs(edge - ly) < g:
                        lo, hi = min(edge, ly) - 0.4 * sp, max(edge, ly) + 0.4 * sp
                        la, lb = int(max(0, (lo - clip.y0) * sc)), int(min(pix.height - 1, (hi - clip.y0) * sc))
                        sub = ink[la:lb + 1, col0:col1].any(axis=1)
                        idx = np.where(sub)[0]
                        if len(idx):
                            base = clip.y0 + la / sc
                            ya = min(ya, base + idx[0] / sc)
                            yb = max(yb, base + idx[-1] / sc)
            # Keep the run nearest the rest's own origin
            if best is None or abs((ya + yb) / 2 - r["y"]) < abs((best[0] + best[1]) / 2 - r["y"]):
                best = (ya, yb)
        return best
    except Exception:
        return None


def _rest_is_half(page, r: dict, staff) -> bool:
    """
    A driver-letter 'm' rest prints whole or half by position: the whole rest
    hangs from the line above the middle one, the half rest sits on the middle
    line. The glyph cell cannot tell them apart, the printed ink can.
    """
    sp = staff.line_spacing
    if not (staff.top_y - 0.5 * sp <= r["y"] <= staff.bottom_y + 0.5 * sp):
        return False
    span = _rest_ink_span(page, r, staff)
    if span is None:
        return False
    ya, yb = span
    # A rest rectangle is about half a space thick; a staff line the band
    # happened to catch (no rectangle found) is not
    if yb - ya < 0.25 * sp:
        return False
    mid = staff.top_y + 2 * sp
    hang = staff.top_y + sp
    sits = abs(yb - mid) < 0.35 * sp and ya - hang > 0.35 * sp
    hangs = abs(ya - hang) < 0.35 * sp and mid - yb > 0.35 * sp
    return sits and not hangs


def _tuplet_marks(raw: Optional[dict], styled) -> List[tuple]:
    """Upright single digits 3, 5, 6, 7 in a text font: (x_centre, y_centre, n, font)."""
    out = []
    if not raw:
        return out
    for block in raw.get("blocks", []):
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                t = "".join(c["c"] for c in span.get("chars", [])).strip()
                if t not in ("3", "5", "6", "7"):
                    continue
                x0, y0, x1, y1 = span["bbox"]
                out.append(((x0 + x1) / 2, (y0 + y1) / 2, int(t), span.get("font", "")))
    return out


def _bracket_span(mx: float, my: float, drawings: List[dict], sp: float) -> Optional[Tuple[float, float]]:
    """
    x extent of a tuplet bracket around a number: a hook (short vertical then
    horizontal) ending left of it and a mirrored one starting right of it, at
    its height.
    """
    left, right = None, None
    for d in drawings:
        items = d.get("items", [])
        if len(items) != 2 or any(it[0] != "l" for it in items):
            continue
        pts = [items[0][1], items[0][2], items[1][2]]
        xs = [q.x for q in pts]
        ys = [q.y for q in pts]
        if max(ys) - min(ys) > 2 * sp or abs((min(ys) + max(ys)) / 2 - my) > 1.5 * sp:
            continue
        x0, x1 = min(xs), max(xs)
        if 0 <= mx - x1 < 3 * sp:
            left = x0 if left is None else min(left, x0)
        elif 0 <= x0 - mx < 3 * sp:
            right = x1 if right is None else max(right, x1)
    if left is not None and right is not None:
        return left, right
    return None


def _apply_tuplets(staff: Staff, notes: List[dict], marks: List[tuple], beams, drawings) -> None:
    """
    A tuplet number with a bracket: the notes under the bracket. Without one,
    a number close to a beam: the notes on that beam. Their values are scaled.
    """
    sp = staff.line_spacing
    heads = [n for n in notes if not n.get("is_rest") and n.get("stem") is not None and not n.get("grace")]
    events = [n for n in notes if not n.get("grace")]
    for mx, my, num, font in marks:
        if not (staff.x_min <= mx <= staff.x_max):
            continue
        if not (staff.top_y - 9 * sp <= my <= staff.bottom_y + 9 * sp):
            continue
        music_font = any(f in (font or "").lower() for f in _MUSIC_TEXT_FONTS)
        br = _bracket_span(mx, my, drawings, sp)
        if br is not None:
            group = [n for n in events if br[0] - 1.5 * sp <= n["x"] <= br[1] + 0.5 * sp
                     and nearest_staff(n, [staff]) is staff]
            # Notes under the bracket on its side of the staff: all of one voice
            n_on = len({round(n["x"], 1) for n in group})
            if 2 <= n_on <= 2 * num:
                normal = _TUPLET_NORMAL[num]
                for n in group:
                    if not n.get("tuplet"):
                        n["tuplet"] = (num, normal)
                        n["duration_quarters"] *= normal / num
            continue
        best = None
        for b in beams:
            if not (b.x0 - 0.5 * sp <= mx <= b.x1 + 0.5 * sp):
                continue
            yr = b.y_range_at(min(max(mx, b.x0), b.x1))
            if yr is None:
                continue
            d = min(abs(my - yr[0]), abs(my - yr[1]))
            if d < 3 * sp and (best is None or d < best[0]):
                best = (d, b)
        if best is None:
            # No bracket, no beam: the number stands over flagged (unbeamed)
            # stems whose near end hangs within a few spaces of it. Only a
            # digit set in a music text font counts (a text font here is
            # fingering or a measure number). The group's
            # x extent then takes in the events of both voices, as a bracket would.
            if not music_font:
                continue
            near = [n for n in heads
                    if abs(n["stem"].x - mx) <= 4.0 * sp
                    and min(abs(my - n["stem"].y0), abs(my - n["stem"].y1)) <= 3.5 * sp]
            if not near:
                continue
            x0 = min(n["stem"].x for n in near)
            x1 = max(n["stem"].x for n in near)
            group = [n for n in events if x0 - 1.5 * sp <= n["x"] <= x1 + 0.5 * sp
                     and nearest_staff(n, [staff]) is staff]
            n_on = len({round(n["x"], 1) for n in group})
            if 2 <= n_on <= 2 * num:
                normal = _TUPLET_NORMAL[num]
                for n in group:
                    if not n.get("tuplet"):
                        n["tuplet"] = (num, normal)
                        n["duration_quarters"] *= normal / num
            continue
        b = best[1]
        group = [n for n in heads if b.x0 - 1 <= n["stem"].x <= b.x1 + 1
                 and b.y_range_at(n["stem"].x) is not None
                 and b.y_range_at(n["stem"].x)[1] >= n["stem"].y0 - sp
                 and b.y_range_at(n["stem"].x)[0] <= n["stem"].y1 + sp]
        if not group:
            continue
        # Chords count once: the tuplet's notes are its distinct stems
        n_stems = len({round(n["stem"].x, 1) for n in group})
        # A bracketless number marks one beam group: a 5 is a quintuplet of
        # five stems, a 3 of three. A fingering digit under the beam must not
        # rescale a group of a different count (a "5" fingering under four
        # eighths made the bar underfull)
        if n_stems != num:
            continue
        normal = _TUPLET_NORMAL[num]
        for n in group:
            if n.get("tuplet"):
                continue
            n["tuplet"] = (num, normal)
            n["duration_quarters"] *= normal / num


def _settle_grace(notes: List[dict], bar_len: float, sp: float, mid: float) -> None:
    """
    Candidate grace notes become grace notes (no time) when the bar is too
    long with them counted; otherwise they are cue notes and keep their value.
    """
    cand = [n for n in notes if n.get("grace")]
    if not cand:
        return
    for n in cand:
        n["grace"] = False
    longest = max((sum(e[0].get("duration_quarters", 0.0) for e in v)
                   for v in assign_voices(notes, sp, mid)), default=0.0)
    if longest <= bar_len + 1e-6:
        return
    for n in cand:
        n["grace"] = True
        n["duration_quarters"] = 0.0
        n["dot_count"] = 0


def _build_voices(notes: List[dict], bar_q: float, sp: float, mid: float) -> List[List[List[dict]]]:
    """Settle graces, split into voices, and give a lone whole rest the bar's length."""
    _settle_grace(notes, bar_q, sp, mid)
    voices = assign_voices(notes, sp, mid, bar_len=bar_q)
    # A whole rest alone in a voice rests the whole bar, whatever its length
    for events in voices:
        if (len(events) == 1 and len(events[0]) == 1 and events[0][0].get("is_rest")
                and "Whole" in events[0][0].get("glyph_name", "")
                and abs(bar_q - 4.0) > 1e-6):
            events[0][0]["duration_quarters"] = bar_q
            events[0][0]["measure_rest"] = True
    return voices


def _fit_meter_from_bars(parts: List[dict], printed_ts: bool) -> None:
    """
    Nothing printed a time signature and the declared default disagrees with
    the bar length most measures fill: the ink decides the meter, and the
    voices are read again with the real bar length. Only longer bars count:
    shorter ones are pickups and partial bars, not a misread meter.
    """
    if printed_ts:
        return
    from collections import Counter
    counts: Counter = Counter()
    for part in parts:
        for m in part["measures"]:
            total = max((sum(e[0].get("duration_quarters", 0.0) for e in v)
                         for v in (m.get("voices") or [])), default=0.0)
            if total:
                counts[round(total, 3)] += 1
    if not counts:
        return
    length, n = counts.most_common(1)[0]
    measures = [m for part in parts for m in part["measures"]]
    if not measures or n < 0.3 * sum(counts.values()):
        return
    first = measures[0]
    declared = first["time_beats"] * 4.0 / first["time_beat_type"]
    if length <= declared + 1e-6 or abs(length - round(length)) > 1e-6:
        return
    # A printed meter stands (Br-120: printed 3/4 with a few longer phrase
    # bars). But a meter contradicted by most of the ink - a misread on a
    # faint scan - yields to the ink
    if printed_ts and n < 0.6 * sum(counts.values()):
        return
    length = int(round(length))
    # Beat unit by the ink: bars filled with long events (halves and more) are
    # read in half notes (6 beats -> 3/2), shorter ones in quarters (6 -> 6/4)
    durs = sorted(e[0].get("duration_quarters", 0.0)
                  for m in measures for v in (m.get("voices") or []) for e in v
                  if e and not e[0].get("is_rest"))
    med = durs[len(durs) // 2] if durs else 1.0
    if med >= 1.5 and length % 2 == 0:
        beats, beat_type = length // 2, 2
    else:
        beats, beat_type = length, 4
    if beats * 4.0 / beat_type != float(length):
        return
    print(f"[*] No time signature printed but most bars hold {beats}/{beat_type}; fitting the meter")
    orig = (first["time_beats"], first["time_beat_type"])
    for m in measures:
        # Only the measures on the default meter change: a printed change stays
        if (m["time_beats"], m["time_beat_type"]) != orig:
            continue
        m["time_beats"], m["time_beat_type"], m["time_symbol"] = beats, beat_type, None
        notes = m.get("notes")
        if not notes:
            continue
        voices = _build_voices(notes, float(length), m.get("line_spacing", 5.0),
                               m.get("staff_mid", 0.0))
        m["voices"] = [
            [[_note_out(note, v_idx + 1) for note in ev] for ev in events]
            for v_idx, events in enumerate(voices)
        ]


def _apply_ottavas(staff: Staff, notes: List[dict], glyphs: List[dict], drawings: List[dict]) -> None:
    """
    8va / 8vb lines: the "8" glyph, then a dashed line to the end of the
    passage. Heads of this staff under (8va) or over (8vb) it move an octave.
    """
    sp = staff.line_spacing
    for g in glyphs:
        name = g["name"]
        if not name.startswith("ottava"):
            continue
        x, y = g["x"], g["y"]
        # A bare "8" says which by where it stands: over the staff 8va, under 8vb
        if staff.top_y - 8 * sp < y < staff.top_y:
            below = "Bassa" in name
        elif staff.bottom_y < y < staff.bottom_y + 8 * sp:
            below = True
        else:
            continue
        if not staff.x_min - 5 <= x <= staff.x_max + 5:
            continue
        x_end = x + 3 * sp
        for d in drawings:
            items = d.get("items", [])
            if len(items) != 1 or items[0][0] != "l":
                continue
            p1, p2 = items[0][1], items[0][2]
            if abs(p1.y - p2.y) > 0.5 or not d.get("dashes") or d.get("dashes") in ("[] 0",):
                continue
            lx0, lx1 = min(p1.x, p2.x), max(p1.x, p2.x)
            if 0 <= lx0 - x < 4 * sp and abs(p1.y - y) < 3 * sp:
                x_end = max(x_end, lx1)
        # A closing hook after the dashes may be a separate short vertical line
        for n in notes:
            if n.get("is_rest") or n.get("octave") is None:
                continue
            if x - 1 <= n["x"] <= x_end + 1:
                n["octave"] += -1 if below else 1


def _staff_signature(staff: Staff, glyphs: List[dict]) -> tuple:
    """(clef, staff size) of a staff, to recognise the same part in another system."""
    cl = [g for g in glyphs if is_clef(g["name"])
          and staff.x_min - 15 <= g["x"] <= staff.x_min + 60
          and staff.top_y - 15 <= g["y"] <= staff.bottom_y + 15]
    cl.sort(key=lambda g: g["x"])
    name = cl[0]["name"] if cl else ""
    sign = "F" if "fClef" in name else "C" if name.startswith("cClef") else "G"
    low = "8vb" in name or bool(cl and any(
        g["name"] == "clef8" and abs(g["x"] - cl[0]["x"]) < 4 * staff.line_spacing
        and staff.bottom_y < g["y"] < staff.bottom_y + 5 * staff.line_spacing for g in glyphs))
    return sign, low, round(staff.line_spacing, 1)


def _align_staves(sig: List[tuple], full: List[tuple]) -> List[int]:
    """
    Order-preserving match of a system's staves to the fullest system's ones:
    the part index of each staff. Staff size weighs most, then the clef; among
    equal matches the most compact one (parts left out together) wins.
    """
    n, m = len(sig), len(full)

    def score(a, b):
        v = 0.0
        if a[0] == b[0]:
            v += 2
            v += 1 if a[1] == b[1] else 0.5
        # A part keeps its staff size; its clef may change between systems
        if abs(a[2] - b[2]) < 0.15 * max(a[2], b[2]):
            v += 3
        return v

    from functools import lru_cache

    @lru_cache(maxsize=None)
    def best(i, j, prev):
        # (score, -gaps, choice list) for staves i.. mapped to template j..
        if i == n:
            return (0.0, 0, 0, ())
        if m - j < n - i:
            return (-1e9, 0, 0, ())
        out = None
        for k in range(j, m - (n - i) + 1):
            sc, _t, gp, ch = best(i + 1, k + 1, k)
            gap = 0 if prev < 0 or k == prev + 1 else 1
            # Equal otherwise: the top staff of a system is the top part's (a
            # shared SA / TB layout after a three-staff first system)
            top = 0 if i or k == 0 else 1
            cand = (sc + score(sig[i], full[k]), -top, gp - gap, (k,) + ch)
            if out is None or cand[:3] > out[:3]:
                out = cand
        return out

    return list(best(0, 0, -1)[3])


def _merge_split_systems(page_data: List[dict]) -> None:
    """
    A system whose staves are not joined by any line (a first system with
    incipits, say) is read as single staves: a run of as many single staves as
    the full systems have, aligned and spaced like them, is one system.
    """
    all_sys = [sy for pd in page_data for sy in pd["systems"]]
    width = max(len(sy.staves) for sy in all_sys)
    if width < 2:
        return
    gaps = [b.top_y - a.top_y for sy in all_sys if len(sy.staves) == width
            for a, b in zip(sy.staves, sy.staves[1:])]
    if not gaps:
        return
    gap = sorted(gaps)[len(gaps) // 2]
    for pd in page_data:
        out, i, systems = [], 0, pd["systems"]
        while i < len(systems):
            run = systems[i:i + width]
            if (len(run) == width and all(len(sy.staves) == 1 for sy in run)
                    and all(abs(a.staves[0].x_min - b.staves[0].x_min) < 2
                            and abs(a.staves[0].x_max - b.staves[0].x_max) < 2
                            and abs((b.staves[0].top_y - a.staves[0].top_y) - gap) < 0.25 * gap
                            for a, b in zip(run, run[1:]))):
                head = run[0]
                head.staves = [sy.staves[0] for sy in run]
                for k, st in enumerate(head.staves):
                    st.part_idx = k
                    st.system_idx = head.system_idx
                head.bottom_y = head.staves[-1].bottom_y
                out.append(head)
                i += width
                continue
            out.append(systems[i])
            i += 1
        pd["systems"] = out


def _staff_label(staff: Staff, words: List[tuple], staves: List[Staff]) -> str:
    """Text left of the staff at its height (an instrument or voice name)."""
    sp = staff.line_spacing
    out = []
    for w in words:
        x0, y0, x1, y1, t = w[0], w[1], w[2], w[3], w[4]
        if x1 > staff.x_min - 0.5 * sp or x1 < staff.x_min - 25 * sp:
            continue
        cy = (y0 + y1) / 2
        if staff.top_y - 2 * sp <= cy <= staff.bottom_y + 2 * sp:
            out.append((x0, t))
    return " ".join(t for _, t in sorted(out))


def _in_brace(staff: Staff, glyphs: List[dict]) -> bool:
    """The staff lies inside a brace drawn at the left of its system."""
    sp = staff.line_spacing
    for g in glyphs:
        if g["name"] != "brace":
            continue
        x0, y0, x1, y1 = g["bbox"]
        if x1 > staff.x_min + sp or x1 < staff.x_min - 6 * sp:
            continue
        if y0 - sp <= staff.top_y and staff.bottom_y <= y1 + sp:
            return True
    return False


def _clef_from_glyph(g, staff, glyphs) -> tuple:
    """(sign, line, octave) of a clef glyph on this staff."""
    c_name = g["name"]
    if "fClef" in c_name:
        return ("F", 4, 0)
    if c_name.startswith("cClef"):
        # The clef's centre marks its line (alto: 3, tenor: 4)
        # (the glyph origin, not the box centre: some fonts, such as
        # MuseScore's, have a box taller than the glyph)
        line = int(round((staff.bottom_y - g["y"]) / staff.line_spacing)) + 1
        return ("C", min(5, max(1, line)), 0)
    if "gClef8vb" in c_name:
        return ("G", 2, -1)
    # Separate small "8" drawn under the clef (Sibelius tenor clef)
    if any(
        g2["name"] == "clef8"
        and abs(g2["x"] - g["x"]) < 4 * staff.line_spacing
        and staff.bottom_y < g2["y"] < staff.bottom_y + 5 * staff.line_spacing
        for g2 in glyphs
    ):
        return ("G", 2, -1)
    return ("G", 2, 0)


def _courtesy_clef(staff: Staff, glyphs: List[dict]) -> bool:
    """A clef drawn at the very end of the staff (announcing a change)."""
    sp = staff.line_spacing
    return any(is_clef(g["name"]) and staff.x_max - 6 * sp <= g["x"] <= staff.x_max + 2
               and staff.top_y - 2 * sp <= g["y"] <= staff.bottom_y + 2 * sp for g in glyphs)


def _union_template(sigs: List[List[tuple]]) -> List[tuple]:
    """Shortest staff list (by clef) that every system's staves fit into in order."""
    def key(t):
        return t[:2]
    tmpl = list(sigs[0])
    for sg in sigs[1:]:
        a, b = [key(t) for t in tmpl], [key(t) for t in sg]
        n, m = len(a), len(b)
        # Shortest common supersequence by dynamic programming
        L = [[0] * (m + 1) for _ in range(n + 1)]
        for i in range(n - 1, -1, -1):
            for j in range(m - 1, -1, -1):
                L[i][j] = L[i + 1][j + 1] + 1 if a[i] == b[j] else max(L[i + 1][j], L[i][j + 1])
        out, i, j = [], 0, 0
        while i < n and j < m:
            if a[i] == b[j]:
                out.append(tmpl[i]); i += 1; j += 1
            elif L[i + 1][j] >= L[i][j + 1]:
                out.append(tmpl[i]); i += 1
            else:
                out.append(sg[j]); j += 1
        out.extend(tmpl[i:]); out.extend(sg[j:])
        tmpl = out
    return tmpl


def _assign_parts(page_data: List[dict]) -> None:
    """Part index of each staff when systems leave some parts out."""
    _merge_split_systems(page_data)
    systems = [(sys, pd["glyphs"]) for pd in page_data for sys in pd["systems"]]
    width = max(len(sys.staves) for sys, _ in systems)
    sigs = [[_staff_signature(st, g) for st in sys.staves] for sys, g in systems]
    # Clefs only (sign, 8vb): staff sizes vary by a hair between systems
    kinds = {tuple(s[:2] for s in sg) for sg in sigs}
    if all(len(sys.staves) == width for sys, _ in systems) and len(kinds) == 1:
        return
    full = next(sg for sg in sigs if len(sg) == width)
    braced = any(g["name"] == "brace" for pd in page_data for g in pd["glyphs"])
    if all(len(sg) == width for sg in sigs) and braced:
        return  # keyboard staves: one instrument whose clefs change freely
    if all(len(sg) == width for sg in sigs):
        # Same staff count but other parts (a soloist's staff replacing one),
        # unless every difference between the systems is only an octave marker
        # (a clef change of the same part) or a courtesy clef at the end of the
        # previous system announces one
        for k in range(1, len(systems)):
            (prev, pg), (cur, _) = systems[k - 1], systems[k]
            for j, (a, b) in enumerate(zip(sigs[k - 1], sigs[k])):
                if a[:2] == b[:2]:
                    continue
                if _courtesy_clef(prev.staves[j], pg):
                    continue
                if a[0] == b[0] and abs(a[2] - b[2]) < 0.15 * max(a[2], b[2]):
                    continue  # only the octave marker moved: a clef change of the same part
                full = _union_template(sigs)
                break
            else:
                continue
            break
        else:
            return
    for (sys, _), sg in zip(systems, sigs):
        if sg == full:
            continue
        idx = _align_staves(sg, full)
        for st, k in zip(sys.staves, idx):
            st.part_idx = k


_STEP_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def _fix_tenor_octave(parts: List[dict]) -> None:
    """
    Tenors are written on a treble clef and sung an octave lower: editions print a
    plain treble clef, or one with a small 8 that is not read. A part that is the
    tenor's (by its label, or the third part of four) on a treble clef with pitches
    well above a tenor's reach gets the clef "treble, 8 below" and its notes an octave down.
    """
    from digiscore.vector.split import _label_voices
    for k, part in enumerate(parts):
        labels = _label_voices(part)
        is_tenor = labels == ["Tenor"] or (not labels and len(parts) == 4 and k == 2)
        if not is_tenor:
            continue
        ms = [m for m in part["measures"] if not m.get("filled")]
        if not ms or any(m.get("clef_sign") != "G" or m.get("clef_octave") for m in ms):
            continue
        pitches = []
        for m in ms:
            for v in m.get("voices") or []:
                for e in v:
                    for n in e:
                        if not n.get("is_rest") and n.get("octave") is not None and n.get("step") in _STEP_PC:
                            pitches.append(12 * (int(n["octave"]) + 1) + _STEP_PC[n["step"]])
        if len(pitches) < 8 or sum(pitches) / len(pitches) < 66:
            continue
        for m in part["measures"]:
            if m.get("clef_sign") == "G":
                m["clef_octave"] = -1
            seen = set()
            for group in (m.get("notes") or [], *[e for v in m.get("voices") or [] for e in v]):
                for n in group:
                    if id(n) in seen or n.get("is_rest") or n.get("octave") is None:
                        continue
                    seen.add(id(n))
                    n["octave"] = int(n["octave"]) - 1


def _fill_absent_parts(parts, counters, next_sys, state) -> None:
    """
    Called before each system (and once at the end): the parts the previous
    system left out get bar rests for each of its bars, so all parts keep the
    same bar count.
    """
    prev = state.get("sys")
    if prev is not None:
        present = {st.part_idx for st in prev.staves}
        n_bars = max((counters[k] - state["start"][k] for k in present), default=0)
        ref = next((parts[k]["measures"][-n_bars:] for k in sorted(present)
                    if n_bars and len(parts[k]["measures"]) >= n_bars), [])
        for k, part in enumerate(parts):
            if k in present or not ref:
                continue
            last = part["measures"][-1] if part["measures"] else None
            for rm in ref:
                beats, bt = rm.get("time_beats") or 4, rm.get("time_beat_type") or 4
                dur = beats * 4.0 / bt
                rest = {"is_rest": True, "measure_rest": True, "x": 0.0, "y": 0.0,
                        "duration_quarters": dur, "type": "whole", "dot_count": 0, "lyrics": []}
                part["measures"].append({
                    "number": counters[k],
                    "key_fifths": rm.get("key_fifths"),
                    "time_beats": rm.get("time_beats"), "time_beat_type": rm.get("time_beat_type"),
                    "time_symbol": rm.get("time_symbol"),
                    "clef_sign": last.get("clef_sign") if last else None,
                    "clef_line": last.get("clef_line") if last else None,
                    "clef_octave": last.get("clef_octave") if last else None,
                    "filled": True,
                    "notes": [rest], "voices": [[[dict(rest, voice=1)]]],
                })
                counters[k] += 1
    state["sys"] = next_sys
    state["start"] = list(counters)


def parse_vector_score(doc: pymupdf.Document) -> dict:
    """
    Parses a vector music PDF and returns the full score dictionary.
    """
    all_systems: List[System] = []
    page_data = []
    page_data_raw: Dict[int, dict] = {}
    detect_mscore_flavour(doc)
    detect_capella_aliases(doc)
    detect_named_fonts(doc)
    _doc_for_ink[:] = [doc]
    _ink_cache.clear()

    # 1. Extract staves and page elements per page
    for page_idx in range(len(doc)):
        page = doc[page_idx]
        staves = detect_staves_on_page(page, page_idx)
        drawings = clipped_page_drawings(page)
        systems = group_staves_into_systems(staves, drawings)
        all_systems.extend(systems)

        raw = page.get_text("rawdict")
        page_data_raw[page_idx] = raw
        words = extract_text_tokens(page)
        styled_words = set(styled_tokens(page))

        # Extract SMuFL / Opus glyphs
        glyphs = []
        for block in raw.get("blocks", []):
            if "lines" in block:
                for line in block["lines"]:
                    for span in line.get("spans", []):
                        font = span.get("font", "")
                        for ch in span.get("chars", []):
                            gname = get_glyph_name(ch["c"], font)
                            if gname:
                                glyphs.append({
                                    "name": gname,
                                    "char": ch["c"],
                                    "font": font,
                                    "size": span.get("size", 0.0),
                                    "x": ch["origin"][0],
                                    "y": ch["origin"][1],
                                    "bbox": ch["bbox"],
                                })

        glyphs.extend(glyph_trace(page))

        # Some programs (capella) draw shared symbols once per voice: the same
        # glyph at the same spot twice would double key signatures and clefs
        seen_g, unique = set(), []
        for g in glyphs:
            k = (g["name"], round(g["x"] * 2), round(g["y"] * 2))
            # Two voices on one unison share a head legitimately
            if k in seen_g and not g["name"].startswith("notehead"):
                continue
            seen_g.add(k)
            unique.append(g)
        glyphs = unique

        page_spacing = (
            sorted(s.line_spacing for s in staves)[len(staves) // 2] if staves else 5.0
        )
        stems, beams = extract_stems_and_beams(drawings, page_spacing)

        page_data.append({
            "page_idx": page_idx,
            "staves": staves,
            "systems": systems,
            "glyphs": glyphs,
            "beams": beams,
            "stems": stems,
            "words": words,
            "styled_words": styled_words,
            "drawings": drawings,
        })

    if not all_systems:
        return {}

    # A licence / distribution line repeats verbatim under the last staff of
    # several pages: drop it before it becomes lyrics of the bottom part
    footer_sets = find_footer_words([
        (pd["words"],
         max(pd["staves"], key=lambda s: s.top_y) if pd["staves"] else None)
        for pd in page_data
    ])
    for pd, fw in zip(page_data, footer_sets):
        pd["footer_words"] = fw

    _assign_parts(page_data)
    all_systems = [sy for pd in page_data for sy in pd["systems"]]

    # Determine number of parts across systems
    part_count = max(st.part_idx for sys in all_systems for st in sys.staves) + 1
    
    # Standard choral part names
    default_names = ["Soprano", "Alto", "Tenor", "Bass"] if part_count == 4 else [f"Voice {i+1}" for i in range(part_count)]
    if part_count == 1:
        default_names = ["Voice"]

    parts = [{"part_id": f"P{p+1}", "name": default_names[p] if p < len(default_names) else f"Part {p+1}", "measures": []} for p in range(part_count)]

    # Global key & time sig defaults
    score_key_fifths = 0
    score_time_beats = 4
    score_time_beat_type = 4
    score_time_symbol = None
    score_time_seen = None
    printed_ts_change = False
    part_time: Dict[int, tuple] = {}
    score_tempo = None

    # Track measure numbers across systems for each part
    part_measure_counters = [1] * part_count
    fill_state: dict = {}
    part_info: Dict[int, dict] = {}

    for p_info in page_data:
        p_idx = p_info["page_idx"]
        glyphs = p_info["glyphs"]
        beams = p_info["beams"]
        stems = p_info["stems"]
        words = p_info["words"]
        styled_words = p_info.get("styled_words", set())
        drawings = p_info["drawings"]
        page = doc[p_idx]
        tie_arcs = find_arcs(drawings)

        # Separate glyph types
        noteheads = [g for g in glyphs if is_notehead(g["name"])]
        tuplet_marks = _tuplet_marks(page_data_raw.get(p_idx), styled_words)
        # Grace notes: heads clearly smaller than the page's usual head size
        head_sizes = sorted(g.get("size", 0.0) for g in noteheads)
        usual_head = head_sizes[len(head_sizes) // 2] if head_sizes else 0.0
        rests = [g for g in glyphs if is_rest(g["name"])]
        clefs = [g for g in glyphs if is_clef(g["name"])]
        accidentals = [g for g in glyphs if "accidental" in g["name"].lower()]
        flags = [g for g in glyphs if "flag" in g["name"].lower()]
        dots = [g for g in glyphs if "dot" in g["name"].lower() and "repeat" not in g["name"].lower()]
        dots = [_dot_ink(g, page) for g in dots]
        repeat_dots = [g for g in glyphs if "repeatdot" in g["name"].lower()]

        page_staves = p_info["staves"]

        for sys in p_info["systems"]:
            _fill_absent_parts(parts, part_measure_counters, sys, fill_state)
            upper_lyrics = []
            # Volta brackets sit above the system's top staff and hold for all
            sys_endings = []
            if sys.staves:
                top_staff = sys.staves[0]
                bxs = [b.x for b in extract_barlines_for_staff(drawings, top_staff)]
                sys_endings = find_endings(page, drawings, words, top_staff, barline_xs=bxs)
            weak_xs = _weak_barline_xs(drawings, sys.staves, top_staff.line_spacing) if sys.staves else set()
            span_xs = _span_barline_xs(drawings, sys.staves) if len(sys.staves) >= 2 else set()
            for s_idx, staff in enumerate(sys.staves):
                p_idx_for_staff = staff.part_idx
                info = part_info.setdefault(p_idx_for_staff, {"labels": [], "braced": 0, "staves": 0})
                info["staves"] += 1
                info["labels"].append(_staff_label(staff, words, page_staves))
                if _in_brace(staff, glyphs):
                    info["braced"] += 1

                # Find clef for this staff (near staff start x, vertically within staff bounds +- 10 pt)
                staff_clefs = [
                    c for c in clefs
                    if staff.x_min - 15 <= c["x"] <= staff.x_min + 60
                    and staff.top_y - 15 <= c["y"] <= staff.bottom_y + 15
                ]
                clef_x = staff.x_min
                if staff_clefs:
                    c_name = staff_clefs[0]["name"]
                    clef_x = staff_clefs[0]["x"]
                    staff.clef_sign, staff.clef_line, staff.clef_octave = _clef_from_glyph(
                        staff_clefs[0], staff, glyphs)

                # Detect key signature and time signature in staff header
                h_glyphs = [
                    g for g in glyphs
                    if staff.x_min - 10 <= g["x"] <= staff.x_min + 120
                    and staff.top_y - 20 <= g["y"] <= staff.bottom_y + 20
                ]
                h_note_xs = [
                    g["x"] for g in h_glyphs
                    if ("notehead" in g["name"] or "rest" in g["name"]) and g["x"] > clef_x + 10
                ]
                first_header_note_x = min(h_note_xs) if h_note_xs else staff.x_min + 120

                # Key signature sharps/flats (an accidental right before a notehead at the
                # same height is that note's accidental, not part of the key signature)
                sp_h = staff.line_spacing
                h_heads = [g for g in h_glyphs if "notehead" in g["name"]]

                def _attached_to_head(a):
                    return any(
                        0 < h["x"] - a["x"] < 2.5 * sp_h and abs(h["y"] - a["y"]) < 0.4 * sp_h
                        for h in h_heads
                    )

                key_accs = [
                    g for g in h_glyphs
                    if clef_x < g["x"] < first_header_note_x
                    and ("Sharp" in g["name"] or "Flat" in g["name"])
                    and not _attached_to_head(g)
                ]
                key_end_x = max((g["x"] for g in key_accs), default=clef_x)
                if key_accs:
                    sharps = sum(1 for g in key_accs if "Sharp" in g["name"])
                    flats = sum(1 for g in key_accs if "Flat" in g["name"])
                    staff.key_fifths = sharps - flats
                    if score_key_fifths == 0:
                        score_key_fifths = staff.key_fifths
                else:
                    staff.key_fifths = score_key_fifths

                # Time signature
                header_ts = read_time_signatures(h_glyphs, staff, clef_x + 1, first_header_note_x)
                if header_ts:
                    _, staff.time_beats, staff.time_beat_type, staff.time_symbol = header_ts[0]
                    if score_time_seen is None:
                        score_time_beats, score_time_beat_type = staff.time_beats, staff.time_beat_type
                        score_time_symbol = staff.time_symbol
                        score_time_seen = True
                else:
                    # The time in force on this part (a change earlier on another staff of the
                    # same system must not leak into this one)
                    staff.time_beats, staff.time_beat_type, staff.time_symbol = part_time.get(
                        p_idx_for_staff, (score_time_beats, score_time_beat_type, score_time_symbol))

                # Stems and beams of this staff: the staff's own line spacing
                # decides what a stem is (the page-wide median misjudges staves
                # of another size, e.g. long chord stems on a normal staff)
                _lo = staff.top_y - 12.0 * staff.line_spacing
                _hi = staff.bottom_y + 12.0 * staff.line_spacing
                _near = [
                    d for d in drawings
                    if d["rect"].y0 < _hi and d["rect"].y1 > _lo
                    and staff.x_min - 40 <= (d["rect"].x0 + d["rect"].x1) / 2 <= staff.x_max + 40
                ]
                stems, beams = extract_stems_and_beams(_near, staff.line_spacing)

                # A clef change inside the staff (after the header, before later
                # notes): notes from there on read in the new clef
                sp_c = staff.line_spacing
                clef_changes = []
                for c in clefs:
                    if c["x"] <= first_header_note_x or nearest_staff(c, page_staves) is not staff:
                        continue
                    if not (staff.top_y - 2 * sp_c <= c["y"] <= staff.bottom_y + 2 * sp_c):
                        continue
                    # An accidental hugs its notehead: a clef-like glyph with a
                    # head right of it at its own height is that note's flat
                    # (or sharp), not a clef
                    if any(0 < h["x"] - c["x"] < 1.5 * sp_c
                           and abs(h["y"] - c["y"]) < 1.2 * sp_c for h in noteheads):
                        continue
                    sign, line, octv = _clef_from_glyph(c, staff, glyphs)
                    clef_changes.append((c["x"], sign, line, octv))
                clef_changes.sort(key=lambda t: t[0])

                # Notes and rests belonging to this staff vertically
                # Between staff.top_y - 30 and staff.bottom_y + 30
                staff_notes_raw = []

                for nh in noteheads:
                    if _head_staff(nh, page_staves, noteheads, stems) is not staff:
                        continue
                    if staff.top_y - 25 <= nh["y"] <= staff.bottom_y + 25 and staff.x_min - 5 <= nh["x"] <= staff.x_max + 5:
                        bb = nh.get("bbox")
                        staff_notes_raw.append({
                            "is_rest": False,
                            "glyph_name": nh["name"],
                            "x": nh["x"],
                            "y": nh["y"],
                            "bbox": nh["bbox"],
                            "grace": bool(usual_head and 0 < nh.get("size", usual_head) < 0.8 * usual_head),
                        })

                # Barline xs for the whole-vs-half rest decision below: a
                # full-measure rest stands alone in its bar
                rest_bar_xs = [b.x for b in extract_barlines_for_staff(
                    drawings, staff,
                    noteheads=[n for n in staff_notes_raw if not n["is_rest"]],
                    weak_xs=weak_xs)]
                for r in rests:
                    if nearest_staff(r, page_staves) is not staff:
                        continue
                    # Rests of an upper or lower voice may sit well outside the
                    # staff (a chord voice's rest hangs under the notes)
                    r_pad = max(15.0, 7.0 * staff.line_spacing)
                    if staff.top_y - r_pad <= r["y"] <= staff.bottom_y + r_pad and staff.x_min - 5 <= r["x"] <= staff.x_max + 5:
                        # A driver-letter whole rest may print as a half rest:
                        # by the ink, the rectangle sits on the middle line.
                        # A full-measure rest stands alone in its bar: only a
                        # rest sharing its bar with a note prints half here
                        if r["name"] == "restWhole" and _rest_is_half(page, r, staff):
                            lo = max((x for x in rest_bar_xs if x <= r["x"]), default=staff.x_min - 5)
                            hi = min((x for x in rest_bar_xs if x > r["x"]), default=staff.x_max + 5)
                            if any(not n.get("is_rest") and lo < n["x"] < hi for n in staff_notes_raw):
                                r["name"] = "restHalf"
                        staff_notes_raw.append({
                            "is_rest": True,
                            "glyph_name": r["name"],
                            "x": r["x"],
                            "y": r["y"],
                            "bbox": r["bbox"],
                        })

                # Sort by x
                staff_notes_raw.sort(key=lambda n: n["x"])

                # Resolve durations
                resolve_note_durations(
                    notes=staff_notes_raw,
                    stems=stems,
                    beams=beams,
                    flags=flags,
                    dots=dots,
                    line_spacing=staff.line_spacing,
                )

                _resolve_grace(staff_notes_raw, staff.line_spacing)
                _apply_tuplets(staff, staff_notes_raw, tuplet_marks, beams, drawings)

                # Next staff top y for lyrics band
                below = [s.top_y for s in page_staves if s.top_y > staff.bottom_y + 1]
                next_top = min(below) if below else staff.bottom_y + 90.0
                
                # Extract lyrics
                lyric_words = words
                if not below:
                    fw = p_info.get("footer_words") or set()
                    if fw:
                        lyric_words = [w for w in words if tuple(w) not in fw]
                lyric_lines = extract_lyrics_for_staff(
                    page_words=lyric_words,
                    staff_bottom_y=staff.bottom_y,
                    next_staff_top_y=next_top,
                    staff_x_min=staff.x_min,
                    staff_x_max=staff.x_max,
                    styled=styled_words,
                )
                # Under the page's last staff, a lone sparse line well below
                # the staff is a footer (copyright, licence), not lyrics
                if not below and len(lyric_lines) == 1:
                    ln = lyric_lines[0]
                    heads = sum(1 for n in staff_notes_raw if not n.get("is_rest"))
                    if (ln.y - staff.bottom_y > 5.0 * staff.line_spacing
                            and 3 * len(ln.syllables) < heads):
                        lyric_lines = []
                # Two-staff choir layout (SA / TB): words printed between the
                # staves are sung by all voices when the lower staff has none
                if (not lyric_lines and s_idx == 1 and len(sys.staves) == 2
                        and upper_lyrics and staff.clef_sign == "F"):
                    lyric_lines = upper_lyrics
                if s_idx == 0:
                    upper_lyrics = lyric_lines
                match_syllables_to_notes(staff_notes_raw, lyric_lines)

                # Extract barlines and create measures
                # Repeat dots seen as ink beside each barline (any font)
                bare = extract_barlines_for_staff(drawings, staff, noteheads=[
                    n for n in staff_notes_raw if not n["is_rest"]], span_xs=span_xs)
                symbol_boxes = [tuple(g["bbox"]) for g in glyphs
                                if g.get("bbox") and not g["name"].lower().startswith(("repeat", "augmentation"))
                                and staff.top_y - 2 <= g["y"] <= staff.bottom_y + 6
                                and g["name"].startswith(("timeSig", "clef", "gClef", "fClef", "cClef", "accidental", "rest"))]
                staff_repeat_dots = repeat_dots + find_repeat_dots(page, staff, bare, exclude=symbol_boxes)
                barlines = extract_barlines_for_staff(
                    drawings, staff, repeat_dots=staff_repeat_dots,
                    # Any head of the page: a stem may cross into this staff
                    # from a note of the staff above or below
                    noteheads=[n for n in staff_notes_raw if not n["is_rest"]] + [
                        {"x": h["x"], "y": h["y"], "bbox": h["bbox"]} for h in noteheads
                        if staff.top_y - 12 * staff.line_spacing <= h["y"] <= staff.bottom_y + 12 * staff.line_spacing],
                    weak_xs=weak_xs,
                    span_xs=span_xs,
                )
                measures = create_measures_for_staff(staff, barlines, staff_notes_raw)

                # Pitch: key signature, then explicit accidentals that persist to the barline
                header_end = key_end_x + 0.5
                sp = staff.line_spacing
                key_changes = find_key_changes(
                    accidentals, staff, measures, [n for n in staff_notes_raw if not n["is_rest"]], header_end)
                cur_key = staff.key_fifths
                for m in measures:
                    if id(m) in key_changes:
                        cur_key = key_changes[id(m)][0]
                    m.key_fifths = cur_key
                    key_zone_end = key_changes[id(m)][1] if id(m) in key_changes else header_end
                    acc_state: Dict = {}
                    for n in m.notes:
                        if n["is_rest"]:
                            continue
                        hx0 = n["bbox"][0] if n.get("bbox") else n["x"]
                        nearby_acc = [
                            a for a in accidentals
                            if a["x"] > key_zone_end
                            and 0 < hx0 - a["x"] < 3.2 * sp
                            and abs(n["y"] - a["y"]) < 0.4 * sp
                        ]
                        nearby_acc.sort(key=lambda a: hx0 - a["x"])
                        exp_acc = nearby_acc[0]["name"] if nearby_acc else None
                        # The clef in force at this note (a mid-staff change)
                        n_sign, n_line, n_oct = staff.clef_sign, staff.clef_line, staff.clef_octave
                        for chx, chs, chl, cho in clef_changes:
                            if chx < n["x"]:
                                n_sign, n_line, n_oct = chs, chl, cho
                            else:
                                break
                        pitch = calculate_pitch_from_y(
                            orig_y=n["y"],
                            staff_bottom_y=staff.bottom_y,
                            line_spacing=sp,
                            clef_sign=n_sign,
                            clef_line=n_line,
                            clef_octave=n_oct,
                            explicit_accidental=exp_acc,
                            key_fifths=cur_key,
                            measure_accidental_state=acc_state,
                        )
                        n["step"] = pitch.step
                        n["octave"] = pitch.octave
                        n["alter"] = pitch.alter
                        n["accidental"] = pitch.accidental

                # Ties (filled arcs joining two noteheads of the same pitch)
                _apply_ottavas(staff, staff_notes_raw, glyphs, drawings)

                mark_ties(staff, staff_notes_raw, tie_arcs)

                # Time signature changes inside the staff (stacked digit pairs after the header)
                ts_changes = find_time_signature_changes(glyphs, staff, first_header_note_x)
                if ts_changes:
                    printed_ts_change = True

                # Renumber measures consecutively
                cur_beats = staff.time_beats or score_time_beats
                cur_beat_type = staff.time_beat_type or score_time_beat_type
                cur_symbol = staff.time_symbol or None
                for m in measures:
                    m.measure_number = part_measure_counters[p_idx_for_staff]
                    part_measure_counters[p_idx_for_staff] += 1
                    for tx, b, bt, sym in ts_changes:
                        # A time signature sits right after the barline that opens its bar
                        if m.x0 - 2 <= tx < m.x0 + 4 * staff.line_spacing:
                            cur_beats, cur_beat_type, cur_symbol = b, bt, sym
                    part_time[p_idx_for_staff] = (cur_beats, cur_beat_type, cur_symbol)

                    # Prepare dict for writer
                    m_dict = {
                        "number": m.measure_number,
                        "key_fifths": getattr(m, "key_fifths", staff.key_fifths),
                        "time_beats": cur_beats,
                        "time_beat_type": cur_beat_type,
                        "time_symbol": cur_symbol,
                        "clef_sign": staff.clef_sign,
                        "clef_line": staff.clef_line,
                        "clef_octave": staff.clef_octave,
                        "notes": m.notes,
                        "line_spacing": staff.line_spacing,
                        "staff_mid": (staff.top_y + staff.bottom_y) / 2,
                        # Every part has a staff of its own in this system (scores
                        # that mix shared SA/TB staves with four-staff passages)
                        "own_staff": len(sys.staves) >= part_count,
                    }
                    bar_q = cur_beats * 4.0 / cur_beat_type
                    voices = _build_voices(m.notes, bar_q, staff.line_spacing,
                                           (staff.top_y + staff.bottom_y) / 2)
                    m_dict["voices"] = [
                        [[_note_out(n, v_idx + 1) for n in ev] for ev in events]
                        for v_idx, events in enumerate(voices)
                    ]
                    if m.end_barline and m.end_barline.repeat_direction == "backward":
                        m_dict["end_barline"] = {"repeat_direction": "backward"}
                    # A barline with dots on both sides ends one repeat and starts
                    # the next: the dots after it open this bar's repeat
                    sb = m.start_barline
                    if sb is not None and (sb.repeat_direction == "forward" or getattr(sb, "forward_too", False)):
                        m_dict["start_repeat"] = True
                    # A volta bracket covers the bars under it: the first such bar
                    # starts the ending, the last one ends it
                    for e in sys_endings:
                        sp_ = staff.line_spacing
                        x1e = e["x1"] if e["x1"] is not None else e["x0"] + 2 * sp_
                        under = [mm for mm in measures if mm.x1 > e["x0"] + sp_ and mm.x0 < x1e - sp_
                                 and (mm.x0 + mm.x1) / 2 > e["x0"] - sp_]
                        if e["x1"] is None:
                            under = under[:1]
                        if not under:
                            continue
                        if m is under[0]:
                            m_dict["ending_start"] = e["number"]
                            m_dict["ending_text"] = e["text"]
                        if m is under[-1]:
                            closed = e.get("closed") or (m.end_barline is not None and
                                                         m.end_barline.repeat_direction == "backward")
                            m_dict["ending_stop"] = (e["number"], "stop" if closed else "discontinue")

                    parts[p_idx_for_staff]["measures"].append(m_dict)

    _fill_absent_parts(parts, part_measure_counters, None, fill_state)
    # Rest bars before a part's first staff take the clef it starts with
    for part in parts:
        first = next((m for m in part["measures"] if not m.get("filled")), None)
        for m in part["measures"]:
            if m.get("clef_sign") is None:
                for k in ("clef_sign", "clef_line", "clef_octave"):
                    m[k] = first.get(k) if first else ("G", 2, 0)[("clef_sign", "clef_line", "clef_octave").index(k)]

    # A signature printed in an unreadable font: the bars' lengths say what it was
    from digiscore.vector.timefix import fix_time_signatures, fix_long_bars
    fix_time_signatures(parts)
    fix_long_bars(parts)

    # Detect title from top text on first page
    title = ""
    composer = ""
    lyricist = ""
    first_page_words = page_data[0]["words"] if page_data else []
    first_staff_top = all_systems[0].top_y if all_systems else 200.0

    header_words = [w for w in first_page_words if w[3] < first_staff_top - 15]
    # Cluster header words by y
    if header_words:
        h_lines = {}
        for w in header_words:
            y = round(w[1], -1)
            h_lines.setdefault(y, []).append(w)
        for y, wlist in sorted(h_lines.items()):
            wlist.sort(key=lambda w: w[0])
            txt = " ".join(w[4] for w in wlist)
            # Largest font / center text is usually title
            if not title and len(txt) > 2 and not txt.startswith("©"):
                title = txt

    _fit_meter_from_bars(parts, printed_ts=score_time_seen is not None or printed_ts_change)

    _pair_ties(parts)
    for k, part in enumerate(parts):
        info = part_info.get(k, {})
        part["labels"] = [x for x in info.get("labels", []) if x]
        part["braced"] = info.get("braced", 0) / max(1, info.get("staves", 1))

    _fix_tenor_octave(parts)

    return {
        "title": title,
        "composer": composer,
        "lyricist": lyricist,
        "key_fifths": score_key_fifths,
        "time_beats": score_time_beats,
        "time_beat_type": score_time_beat_type,
        "tempo": score_tempo,
        "parts": parts,
    }
