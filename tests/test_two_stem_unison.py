"""
A unison of two voices printed as one notehead carrying both stems (up and
down) is sung by both voices: the head is duplicated, the copy taking the
other stem. A single line whose stems merely alternate direction (engraved
to stay inside the staff) must stay one voice.
"""

import pymupdf

from digiscore.vector.duration import resolve_note_durations
from digiscore.vector.stems import Stem


def _line(x: float, y0: float, y1: float) -> dict:
    p1, p2 = pymupdf.Point(x, y0), pymupdf.Point(x, y1)
    return {"type": "s", "items": [("l", p1, p2)], "rect": pymupdf.Rect(x - 0.5, y0, x + 0.5, y1)}


def _head(x: float, y: float, name: str) -> dict:
    # The glyph cell is a full staff tall, as real font boxes are
    return {"glyph_name": name, "x": x, "y": y, "is_rest": False,
            "bbox": (x, y - 18.0, x + 6.3, y + 11.0)}


def _run(notes, drawings, sp=5.0):
    stems = [Stem(x=it[1].x, y0=min(it[1].y, it[2].y), y1=max(it[1].y, it[2].y))
             for d in drawings for it in d["items"]]
    resolve_note_durations(notes, stems, [], [], [], sp)
    return notes


def test_head_with_two_stems_is_sung_twice():
    # One half head on the bottom line, an up stem from its right edge and a
    # down stem from its left edge
    up, down = Stem(x=13.4, y0=16.3, y1=28.4), Stem(x=9.4, y0=29.5, y1=38.8)
    notes = [_head(9.2, 28.9, "noteheadHalf")]
    out = _run(notes, [_line(13.4, 28.4, 16.3), _line(9.4, 29.5, 38.8)])
    dirs = sorted(n["stem_dir"] for n in out if n["stem"] is not None)
    assert dirs == ["down", "up"]
    assert all(n["type"] == "half" and n["duration_quarters"] == 2.0 for n in out)


def test_alternating_stem_line_is_not_duplicated():
    # A single line, engraved with alternating stem directions: the neighbour's
    # stem reaches into each head's ink but ends at its own head
    notes = [
        _head(31.3, 41.5, "noteheadBlack"),
        _head(39.0, 39.4, "noteheadBlack"),
        _head(46.8, 37.4, "noteheadBlack"),
    ]
    drawings = [
        _line(36.9, 26.9, 40.9),   # up stem of the first head
        _line(39.1, 40.1, 54.1),   # down stem of the second head
        _line(46.9, 38.0, 52.0),   # down stem of the third head
    ]
    out = _run(notes, drawings)
    assert len([n for n in out if n["stem"] is not None]) == 3
    assert [n["stem_dir"] for n in sorted(out, key=lambda n: n["x"])] == ["up", "down", "down"]


def test_black_head_copy_recounts_beams():
    # A quarter head shared by both voices: the copy keeps a plain quarter
    notes = [_head(9.2, 28.9, "noteheadBlack")]
    out = _run(notes, [_line(13.4, 28.4, 16.3), _line(9.4, 29.5, 38.8)])
    assert len(out) == 2
    assert all(n["type"] == "quarter" for n in out)


def test_split_unison_second_head_keeps_its_own_stem():
    # Two voices in unison printed with offset heads: the black quarter a
    # little left, the white half a little right, so the quarter's up stem
    # and the half's down stem nearly coincide. The font boxes are wider
    # than the ink, so the half's down stem sits inside the quarter's box:
    # the quarter must not steal it (Duck, Abide with me)
    notes = [
        _head(9.2, 28.9, "noteheadBlack"),
        _head(17.3, 28.9, "noteheadHalf"),
    ]
    for n in notes:
        n["bbox"] = (n["x"], n["y"] - 12.4, n["x"] + 8.3, n["y"] + 7.5)
    out = _run(notes, [
        _line(15.9, 15.3, 28.1),   # up stem of the black quarter
        _line(17.4, 29.7, 46.3),   # down stem of the white half
    ], sp=5.0)
    by = {(n["glyph_name"], n["stem_dir"]) for n in out if n["stem"] is not None}
    assert ("noteheadBlack", "up") in by
    assert ("noteheadHalf", "down") in by
    assert len([n for n in out if n["stem"] is not None]) == 2
    assert all(n["type"] == ("quarter" if n["glyph_name"] == "noteheadBlack" else "half")
               for n in out if n["stem"] is not None)
