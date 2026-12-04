"""
Some engravers draw a fractional (partial) secondary beam as a full-width
parallelogram and clip it to the beamlet stub at one stem. The raw path claims
the whole span while the ink shows only the stub: read the clip, or a dotted
eighth + sixteenth reads as two sixteenths (Psalm_89 bar 12).
"""

import pymupdf

from digiscore.vector.stems import clipped_page_drawings, extract_stems_and_beams, count_beams_on_stem


def _fake_page(drawings):
    class FakePage:
        def get_drawings(self, extended=False):
            if not extended:
                return [dict(d, level=0, scissor=None) for d in drawings]
            return drawings

    return FakePage()


def _rect(x0, y0, x1, y1):
    return {"type": "f", "items": [("re", pymupdf.Rect(x0, y0, x1, y1))],
            "rect": pymupdf.Rect(x0, y0, x1, y1)}


def _para(x0, ytop0, x1, ytop1, thick=2.3):
    pts = [(x0, ytop0), (x1, ytop1), (x1, ytop1 + thick), (x0, ytop0 + thick)]
    items = [("l", pymupdf.Point(pts[i][0], pts[i][1]),
              pymupdf.Point(pts[(i + 1) % 4][0], pts[(i + 1) % 4][1])) for i in range(4)]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return {"type": "f", "items": items, "rect": pymupdf.Rect(min(xs), min(ys), max(xs), max(ys))}


def test_fractional_beam_clipped_to_its_stub():
    # Two full-width beams, the second drawn then clipped to a stub at the
    # right stem: the left note must count one beam (dotted eighth), the
    # right one two (sixteenth).
    clip = {"type": "clip", "level": 0, "scissor": pymupdf.Rect(31.5, 10.2, 36.7, 12.8), "items": []}
    page = _fake_page([
        _rect(4.9, 4.4, 5.4, 19.4),          # left stem
        _para(5.4, 4.4, 36.7, 6.7),          # primary beam
        clip,
        dict(_para(5.4, 8.2, 36.8, 10.5), level=1),   # secondary beam, drawn full width
        _rect(36.2, 6.6, 36.7, 21.7),        # right stem
    ])
    ds = clipped_page_drawings(page)
    stems, beams = extract_stems_and_beams(ds, 4.5)
    assert len(beams) == 2
    left = next(s for s in stems if s.x < 10)
    right = next(s for s in stems if s.x > 30)
    assert count_beams_on_stem(left, beams, 4.5) == 1
    assert count_beams_on_stem(right, beams, 4.5) == 2


def test_unclipped_secondary_beam_still_full():
    page = _fake_page([
        _rect(4.9, 4.4, 5.4, 19.4),
        _para(5.4, 4.4, 36.7, 6.7),
        _para(5.4, 8.2, 36.8, 10.5),
        _rect(36.2, 6.6, 36.7, 21.7),
    ])
    ds = clipped_page_drawings(page)
    stems, beams = extract_stems_and_beams(ds, 4.5)
    left = next(s for s in stems if s.x < 10)
    right = next(s for s in stems if s.x > 30)
    assert count_beams_on_stem(left, beams, 4.5) == 2
    assert count_beams_on_stem(right, beams, 4.5) == 2


def test_clip_scope_ends_at_next_level0_path():
    # A path drawn after the clipped one, back at level 0, must not be cut.
    clip = {"type": "clip", "level": 0, "scissor": pymupdf.Rect(31.5, 10.2, 36.7, 12.8), "items": []}
    page = _fake_page([
        clip,
        dict(_para(5.4, 8.2, 36.8, 10.5), level=1),   # inside the clip
        _rect(4.9, 4.4, 5.4, 19.4),          # level 0 again: untouched
    ])
    ds = clipped_page_drawings(page)
    # The clipped beam stays a stub...
    b = extract_stems_and_beams(ds, 4.5)[1]
    assert len(b) == 1 and b[0].x0 > 30
    # ...but the level-0 stem drawn after it is untouched
    rects = [d["rect"] for d in ds if d["items"] and d["items"][0][0] == "re"]
    assert any(abs(r.x0 - 4.9) < 1e-6 and abs(r.y1 - 19.4) < 1e-6 for r in rects)


def test_page_clip_keeps_zero_width_strokes():
    # A page-wide clip wraps every drawing (q W n at page start): stems drawn
    # as zero-width rectangles must survive the intersection (PyMuPDF calls
    # any zero-width or zero-height rectangle "empty").
    pageclip = {"type": "clip", "level": 0, "scissor": pymupdf.Rect(0, 0, 595, 842), "items": []}
    page = _fake_page([
        pageclip,
        dict(_rect(4.9, 4.4, 5.4, 19.4), level=1),
        dict(_para(5.4, 4.4, 36.7, 6.7), level=1),
    ])
    ds = clipped_page_drawings(page)
    assert len(ds) == 2
    stems, beams = extract_stems_and_beams(ds, 4.5)
    assert len(stems) == 1 and len(beams) == 1


def test_stale_deep_clip_dies_at_shallower_drawing():
    # Clips arrive interleaved (MuseScore wraps each op in save/clip/restore):
    # a clip recorded deeper than a later drawing's own depth is long dead and
    # must not cut it (Bell_A_highland_lad lost every stem to a 29x4pt stale
    # scissor).
    pageclip = {"type": "clip", "level": 0, "scissor": pymupdf.Rect(0, 0, 595, 842), "items": []}
    deepclip = {"type": "clip", "level": 2, "scissor": pymupdf.Rect(155.8, 153.1, 184.7, 157.3), "items": []}
    page = _fake_page([
        pageclip,
        deepclip,
        dict(_rect(4.9, 4.4, 5.4, 19.4), level=1),   # depth 1: the deep clip is dead
    ])
    ds = clipped_page_drawings(page)
    assert len(ds) == 1
    assert abs(ds[0]["rect"].y1 - 19.4) < 1e-6
