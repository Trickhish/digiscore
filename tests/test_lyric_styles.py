"""Lyric band extraction with styled (italic/bold) words.

An edition may italicise single words for emphasis (repeated text such as
"Va-mos"); those are lyrics all the same, and dropping them must not leave a
line of hyphen strokes alone (Morera bass, bars 36-39, lost "Va-mos, Va-mos").
"""
from digiscore.vector.lyrics import extract_lyrics_for_staff, find_footer_words, styled_tokens


def _w(x0, y0, x1, y1, text):
    return (x0, y0, x1, y1, text)


def test_italic_emphasis_words_stay_in_the_line():
    # Upright page (styled is a small minority of the page's words): the lyric
    # line mixes upright and italic syllables - the italic ones are lyrics too
    words = [
        _w(42.1, 855.8, 58.0, 866.8, "Dios"),      # upright
        _w(71.5, 855.8, 84.1, 866.8, "con"),       # italic
        _w(88.4, 855.8, 97.6, 866.8, "no"),        # upright
        _w(105.2, 855.8, 113.0, 866.8, "so"),      # italic
        _w(136.1, 855.8, 150.2, 866.8, "tros"),    # upright
        _w(380.0, 855.8, 392.0, 866.8, "Va"),      # italic
        _w(396.0, 858.8, 399.0, 866.3, "-"),
        _w(402.0, 855.8, 414.0, 866.8, "mos,"),    # italic
    ]
    lines = extract_lyrics_for_staff(
        page_words=words, staff_bottom_y=855.6, next_staff_top_y=875.6,
        staff_x_min=27.0, staff_x_max=580.0,
        styled={tuple(w) for w in words if w[4] in ("con", "so", "Va", "mos,")},
    )
    assert len(lines) == 1
    assert [s.text for s in lines[0].syllables] == [
        "Dios", "con", "no", "so", "tros", "Va", "mos,"]
    assert lines[0].syllables[-1].has_hyphen is False


def test_plain_directions_still_win_over_styled_strays():
    # The original case the styled filter guards: italic performance text
    # ("dolce") between the staves must not join the lyric line
    words = [
        _w(42.1, 855.8, 58.0, 866.8, "Dios"),
        _w(58.4, 858.8, 63.6, 866.3, "-"),
        _w(71.5, 855.8, 84.1, 866.8, "mos"),
        _w(300.0, 855.8, 340.0, 866.8, "dolce"),   # italic, not a lyric
    ]
    lines = extract_lyrics_for_staff(
        page_words=words, staff_bottom_y=855.6, next_staff_top_y=875.6,
        staff_x_min=27.0, staff_x_max=580.0,
        styled={tuple(w) for w in words if w[4] == "dolce"},
    )
    assert len(lines) == 1
    assert [s.text for s in lines[0].syllables] == ["Dios", "mos"]


def test_hyphen_only_plain_falls_back_to_styled():
    # Every real syllable italic, the upright words just hyphen strokes:
    # the plain-only path would leave nothing to cluster
    words = [
        _w(42.1, 855.8, 58.0, 866.8, "Va"),        # italic
        _w(58.4, 858.8, 63.6, 866.3, "-"),         # upright hyphen
        _w(71.5, 855.8, 84.1, 866.8, "mos,"),      # italic
    ]
    lines = extract_lyrics_for_staff(
        page_words=words, staff_bottom_y=855.6, next_staff_top_y=875.6,
        staff_x_min=27.0, staff_x_max=580.0,
        styled={tuple(w) for w in words if w[4] != "-"},
    )
    assert len(lines) == 1
    assert [s.text for s in lines[0].syllables] == ["Va", "mos,"]


def test_styled_directions_without_hyphens_stay_out():
    # Italic dynamics and rehearsal figures sit under the staff but belong to
    # no hyphenated line: they must not become lyrics (Mendelssohn Abendlied)
    words = [
        _w(133.7, 232.0, 150.0, 240.0, "dim."),    # italic
        _w(207.8, 236.6, 214.0, 244.0, "1."),      # italic
        _w(301.6, 232.9, 320.0, 241.0, "Soli"),    # italic
    ] + [
        # The page's upright text elsewhere (lyrics of other staves)
        _w(40.0 + i * 30.0, 300.0, 55.0 + i * 30.0, 308.0, f"w{i}")
        for i in range(12)
    ]
    lines = extract_lyrics_for_staff(
        page_words=words, staff_bottom_y=202.7, next_staff_top_y=250.4,
        staff_x_min=27.0, staff_x_max=580.0,
        styled={tuple(w) for w in words if w[4] in ("dim.", "1.", "Soli")},
    )
    assert lines == []


class _Staff:
    bottom_y = 918.7
    line_spacing = 3.5
    x_min = 27.0
    x_max = 580.0


def test_licence_line_repeated_on_pages_is_a_footer():
    # "This copy may be freely distributed, ..." sits under the last staff of
    # every page and became lyrics of the bottom part (Morera continuo)
    footer = [_w(x, 930.2, x + 20.0, 938.0, t) for x, t in
              ((60.0, "This"), (83.0, "copy"), (106.0, "may"), (129.0, "be"),
               (152.0, "freely"), (175.0, "distributed,"))]
    # Page 0: the footer plus an unrelated line of real lyrics close to the staff
    page0 = [_w(42.1, 921.0, 58.0, 930.0, "Dios")] + footer
    page1 = list(footer)
    out = find_footer_words([(page0, _Staff()), (page1, _Staff()), ([], _Staff())])
    assert {tuple(w) for w in footer} <= out[0]
    assert out[0] and out[1]
    assert tuple(page0[0]) not in out[0]      # real lyric word untouched


def test_a_one_page_line_is_never_a_footer():
    footer = [_w(x, 930.2, x + 20.0, 938.0, t) for x, t in
              ((60.0, "This"), (83.0, "copy"), (106.0, "may"), (129.0, "be"))]
    out = find_footer_words([(footer, _Staff()), ([], _Staff())])
    assert not out[0]


def test_lyrics_close_to_the_staff_are_not_footers():
    # A repeated refrain sung by the bottom part sits at normal lyric height:
    # not a footer
    line = [_w(x, 921.0, x + 15.0, 930.0, t) for x, t in
            ((42.0, "Va"), (60.0, "mos,"), (78.0, "va"), (96.0, "mos,"),
             (114.0, "es"), (132.0, "Dios"))]
    out = find_footer_words([(line, _Staff()), (list(line), _Staff())])
    assert not out[0]
