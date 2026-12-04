"""The result checks: they must flag what is wrong and stay quiet on good scores."""

import pytest

from digiscore.pipeline import convert_score
from digiscore.validate import check


def _score(bars, beats=4, parts=1, names=("Soprano", "Alto")):
    """A tiny MusicXML: `bars` is a list of lists of quarter lengths (per bar, one voice)."""
    pl = "".join(f'<score-part id="P{i+1}"><part-name>{names[i % len(names)]}</part-name></score-part>' for i in range(parts))
    body = ""
    for i in range(parts):
        body += f'<part id="P{i+1}">'
        for k, bar in enumerate(bars):
            attrs = (f"<attributes><divisions>1</divisions><time><beats>{beats}</beats><beat-type>4</beat-type></time></attributes>"
                     if k == 0 else "")
            notes = "".join(f"<note><pitch><step>C</step><octave>5</octave></pitch><duration>{d}</duration><voice>1</voice></note>"
                            for d in bar)
            body += f'<measure number="{k + 1}">{attrs}{notes}</measure>'
        body += "</part>"
    return f'<?xml version="1.0"?><score-partwise version="4.0"><part-list>{pl}</part-list>{body}</score-partwise>'


def test_good_score_is_quiet():
    r = check(_score([[4], [2, 2], [1, 1, 2], [4], [4]]))
    assert r.ok and not r.findings


def test_overfull_bar_is_an_error():
    r = check(_score([[4], [4], [6], [4], [4]]))
    assert any(f.code == "bar-too-long" and "bar 3 (6 beats)" in f.message for f in r.findings)


def test_repeated_excess_means_time_signature():
    r = check(_score([[4]] + [[6]] * 8 + [[4]]))
    assert any(f.code == "time-signature" for f in r.findings)


def test_copied_part_is_flagged():
    r = check(_score([[2, 2]] * 12, parts=2))
    assert any(f.code == "copied-part" for f in r.findings)


def test_out_of_range_for_the_voice():
    # a soprano written an octave and a half too low
    x = _score([[4]] * 10).replace("<octave>5</octave>", "<octave>2</octave>")
    assert any(f.code == "out-of-range" for f in check(x).findings)


def test_bar_counts_differ():
    x = _score([[4]] * 6, parts=2)
    x = x.replace('<measure number="6"><note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice></note></measure></part><part id="P2">', "</part><part id=\"P2\">", 1)
    assert any(f.code == "bar-count" for f in check(x).findings)


@pytest.mark.parametrize("pdf", ["examples/synthetic/synthetic-001-4-4.pdf", "examples/synthetic/synthetic-014-2-4.pdf"])
def test_generated_scores_have_no_findings(pdf, tmp_path):
    out = str(tmp_path / "o.musicxml")
    convert_score(pdf, out, engine="vector", use_ai=False)
    assert check(out).ok


def test_whole_measure_rest_in_short_bar(tmp_path):
    # a whole rest in a 2/4 bar rests two beats, not four
    out = str(tmp_path / "o.musicxml")
    convert_score("examples/synthetic/synthetic-014-2-4.pdf", out, engine="vector", use_ai=False)
    assert not [f for f in check(out).findings if f.code == "bar-too-long"]
