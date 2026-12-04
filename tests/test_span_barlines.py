"""
Barlines printed only between the staves (span bars, some LilyPond layouts):
they must be picked up as barlines of each staff of the system, although no
stroke crosses the staves themselves.
"""

import pymupdf

from digiscore.vector.measure import Barline, _span_barline_xs, extract_barlines_for_staff
from digiscore.vector.staff import Staff


def _staff(top: float, bottom: float) -> Staff:
    lines = [top + i * (bottom - top) / 4 for i in range(4)] + [bottom]
    return Staff(page_idx=0, staff_idx=0, top_y=top, bottom_y=bottom, lines=lines,
                 line_spacing=5.0, x_min=30.0, x_max=300.0)


def _line(x: float, y0: float, y1: float) -> dict:
    p1, p2 = pymupdf.Point(x, y0), pymupdf.Point(x, y1)
    return {"items": [("l", p1, p2)], "rect": pymupdf.Rect(x - 0.5, y0, x + 0.5, y1)}


def test_span_barline_in_the_gaps():
    up, low = _staff(40.0, 60.0), _staff(100.0, 120.0)
    drawings = [
        _line(150.0, 60.0, 100.0),   # the gap between the two staves
        _line(150.0, 25.0, 38.0),    # an unrelated stroke above
    ]
    assert _span_barline_xs(drawings, [up, low]) == {150.0}


def test_stem_in_the_gap_is_no_span_barline():
    up, low = _staff(40.0, 60.0), _staff(100.0, 120.0)
    # A stem hanging from a note on the upper staff's bottom line: it starts
    # at the staff edge but does not reach the lower staff's top line
    drawings = [_line(150.0, 60.0, 78.0)]
    assert _span_barline_xs(drawings, [up, low]) == set()


def test_span_bars_become_barlines_of_each_staff():
    up, low = _staff(40.0, 60.0), _staff(100.0, 120.0)
    drawings = [_line(150.0, 60.0, 100.0)]
    for st in (up, low):
        bls = extract_barlines_for_staff(drawings, st, span_xs={150.0})
        assert [b.x for b in bls] == [150.0]
        assert all(isinstance(b, Barline) and b.bar_type == "regular" for b in bls)


def test_span_bars_do_not_duplicate_a_real_barline():
    up = _staff(40.0, 60.0)
    drawings = [_line(150.0, 40.0, 60.0)]      # a barline crossing the staff itself
    bls = extract_barlines_for_staff(drawings, up, span_xs={150.0})
    assert [b.x for b in bls] == [150.0]
    assert len(bls) == 1
