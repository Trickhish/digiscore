"""
A chord's stem runs through every head of the chord: its direction comes from
the stem's own geometry (an up stem stands at the lowest head and rises past
the top one, a down stem at the highest head and falls past the bottom one),
not from the relation of its midpoint to each head it passes through. A head
in the middle of a down-stem chord must not take an 'up' direction and scatter
the chord over both voices.
"""

import pymupdf

from digiscore.vector.duration import resolve_note_durations
from digiscore.vector.stems import Stem


def _line(x: float, y0: float, y1: float) -> dict:
    p1, p2 = pymupdf.Point(x, y0), pymupdf.Point(x, y1)
    return {"type": "s", "items": [("l", p1, p2)], "rect": pymupdf.Rect(x - 0.5, y0, x + 0.5, y1)}


def _head(x: float, y: float, name: str = "noteheadBlack") -> dict:
    # The glyph cell is a full staff tall, as real font boxes are
    return {"glyph_name": name, "x": x, "y": y, "is_rest": False,
            "bbox": (x, y - 18.0, x + 6.3, y + 11.0)}


def _run(notes, drawings, sp=5.0):
    stems = [Stem(x=it[1].x, y0=min(it[1].y, it[2].y), y1=max(it[1].y, it[2].y))
             for d in drawings for it in d["items"]]
    resolve_note_durations(notes, stems, [], [], [], sp)
    return notes


def test_mid_stem_head_of_down_chord_takes_the_stems_direction():
    # A down-stem chord: the stem stands at the top head (E3) and falls past
    # the bottom head (E2); the bottom head sits mid-stem, as engravers draw it
    notes = [_head(27.2, 32.2, "noteheadHalf"), _head(27.2, 49.7, "noteheadHalf")]
    out = _run(notes, [_line(27.6, 33.1, 61.6)])
    assert len(out) == 2
    assert all(n["stem_dir"] == "down" for n in out)


def test_mid_stem_head_of_up_chord_takes_the_stems_direction():
    # An up-stem chord: the stem rises from the bottom head (F3) past the top
    # one (F4), which sits mid-stem
    notes = [_head(47.2, 12.2, "noteheadBlack"), _head(47.2, 29.7, "noteheadBlack")]
    out = _run(notes, [_line(47.2, 5.0, 30.6)])
    assert all(n["stem_dir"] == "up" for n in out)


def test_stems_of_different_chords_keep_their_own_direction():
    # A down-stem chord next to an up-stem single note: neither infects the other
    notes = [_head(7.2, 22.2, "noteheadHalf"),        # up-stem single note
             _head(27.2, 32.2, "noteheadHalf"),       # top of the down chord
             _head(27.2, 49.7, "noteheadHalf")]       # mid-stem head of the chord
    out = _run(notes, [_line(13.4, 12.0, 21.5), _line(27.6, 33.1, 61.6)])
    by_y = {round(n["y"], 1): n["stem_dir"] for n in out}
    assert by_y[22.2] == "up"
    assert by_y[32.2] == "down" and by_y[49.7] == "down"
