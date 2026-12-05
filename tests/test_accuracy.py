"""
Accuracy checks against the ground-truth MusicXML exported from the original sources,
and structural checks (bar lengths, voices, schema) on the PDFs without a source.
"""

import difflib
import glob
import os
import tempfile
import warnings

import music21
import pytest

from digiscore.pipeline import convert_score

warnings.filterwarnings("ignore")

PAIRS = [
    "examples/source_and_pdf/cantique-a-notre-dame-de-haurt-charlesivandury",
    "examples/source_and_pdf/cheval-baton",
    "examples/source_and_pdf/resurrexit-tanguy-dionis-du-sejour",
]
VECTOR_PDFS = [
    f for d in ("source_and_pdf", "just_pdf", "synthetic")
    for f in sorted(glob.glob(f"examples/{d}/*.pdf")) if "Ding dong" not in f
]


def _events(part):
    out = []
    for n in part.flatten().notesAndRests:
        if n.isRest:
            p = "R"
        elif n.isChord:
            p = ".".join(sorted(x.nameWithOctave for x in n.pitches))
        else:
            p = n.pitch.nameWithOctave
        out.append((p, float(n.quarterLength)))
    return out


def _lyrics(part):
    return [(l.number, l.text, l.syllabic) for n in part.flatten().notes for l in n.lyrics]


def _ratio(a, b):
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    return sum(bl.size for bl in sm.get_matching_blocks()) / max(1, len(b))


def _convert(pdf, tmp_dir):
    out = os.path.join(tmp_dir, os.path.basename(pdf) + ".musicxml")
    return music21.converter.parse(convert_score(pdf, out, engine="vector", use_ai=False))


@pytest.mark.parametrize("stem", PAIRS)
def test_notes_match_ground_truth(stem):
    with tempfile.TemporaryDirectory() as tmp:
        pred = _convert(stem + ".pdf", tmp)
    gt = music21.converter.parse(stem + ".mxl")
    assert len(pred.parts) == len(gt.parts)
    for pp, gp in zip(pred.parts, gt.parts):
        assert len(pp.getElementsByClass("Measure")) == len(gp.getElementsByClass("Measure"))
        assert _ratio(_events(pp), _events(gp)) >= 0.99, gp.partName


@pytest.mark.parametrize("stem", PAIRS)
def test_lyrics_match_ground_truth(stem):
    with tempfile.TemporaryDirectory() as tmp:
        pred = _convert(stem + ".pdf", tmp)
    gt = music21.converter.parse(stem + ".mxl")
    for pp, gp in zip(pred.parts, gt.parts):
        g = _lyrics(gp)
        p = _lyrics(pp)
        if not g:
            assert not p, f"spurious lyrics on {gp.partName}"
            continue
        assert _ratio(p, g) >= 0.98, gp.partName


def _bar_length_errors(part):
    bad = 0
    ms = list(part.getElementsByClass("Measure"))
    for i, m in enumerate(ms):
        own = m.getElementsByClass("TimeSignature")
        ts = own[0] if own else m.getContextByClass("TimeSignature")
        if ts is None or i in (0, len(ms) - 1):
            continue
        for v in (m.voices or [m]):
            if abs(sum(x.quarterLength for x in v.notesAndRests) - ts.barDuration.quarterLength) > 1e-3:
                bad += 1
                break
    return bad


@pytest.mark.parametrize("pdf", VECTOR_PDFS)
def test_every_bar_fills_its_time_signature(pdf):
    with tempfile.TemporaryDirectory() as tmp:
        score = _convert(pdf, tmp)
    for p in score.parts:
        assert _bar_length_errors(p) == 0, p.partName


XSD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "musicxml", "musicxml.xsd")


@pytest.mark.skipif(not os.path.isfile(XSD), reason="MusicXML 4.0 XSD not downloaded")
@pytest.mark.parametrize("pdf", VECTOR_PDFS)
def test_output_validates_against_musicxml_schema(pdf):
    from lxml import etree

    schema = etree.XMLSchema(etree.parse(XSD))
    with tempfile.TemporaryDirectory() as tmp:
        out = convert_score(pdf, os.path.join(tmp, "s.musicxml"), engine="vector", use_ai=False)
        assert schema.validate(etree.parse(out)), schema.error_log


SYNTHETIC = sorted(glob.glob("examples/synthetic/*.pdf"))


@pytest.mark.parametrize("pdf", SYNTHETIC)
def test_synthetic_vector_exact(pdf, tmp_path):
    """MuseScore-rendered scores: notes, ties, lyrics and time signatures all exact."""
    import sys
    sys.path.insert(0, "tools")
    from bench_synthetic import compare
    out = str(tmp_path / "out.musicxml")
    convert_score(pdf, out, engine="vector", use_ai=False)
    r = compare(out, pdf[:-4] + ".mxl")
    a, b = r["ties"].split(" ")[0].split("/")
    assert r["notes"] == 1.0 and r["time"] == "ok" and a == b and "+" not in r["ties"], r
    assert r["lyrics"] in (None, 1.0), r


# Real CPDL editions the vector path already reads (nearly) exactly: guard them
CPDL_GOOD = {
    "Ad_te": 1.0, "D-Ju_MS_33_Ab_Hoc_Familia": 1.0, "Vierendeels-ad_coenam": 1.0,
    "Nh_Aiblinger_VP_01_Dixit": 1.0, "Nh_Reichard_Abends": 1.0, "Selig_sind_die_Toten": 0.99,
    "Ad_te_levavi_Balbi": 0.98, "Nh_SchumannCL_Abendfeier": 0.98, "Nh_Heim_Ade_zur_guten_Nacht": 0.98,
    "Ad_Dominum_Scarlatti": 0.97, "Ad_te_levavi_Witt": 0.99, "Psalm_89.2_Becker_Psalter": 0.96,
    "AcworthHolyoke1803bxm": 0.82,
    "Abisso_e_fuoco_della_tua_carità": 0.96, "Ave_VerumSATB": 0.96, "Nh_Andre_Abendlied": 0.95,
    # capella, LilyPond, driver-renamed and Type3 music fonts
    "Hane-ach": 1.0, "Hassler-Ach_Gott_vom_Himmel": 1.0, "Treue_Liebe": 1.0,
    "Lassus_A_ce_matin": 0.97, "Br-120": 0.95, "Stalnaker_ASpotlessRose_Chants_v03": 0.95,
    "Franck-Ach_herr_mich_armen_Sünder": 0.94, "Bell_A_highland_lad": 0.93, "Ws-brah-abs": 0.91,
    "Acceptabis_sacrificium": 0.95, "Verkaik-Absalom": 0.99, "Clemens-Adieu_delices": 0.98,
    "Morera.ALaPromisionSagrada.440hz": 0.7,
}


@pytest.mark.parametrize("stem", sorted(CPDL_GOOD))
def test_cpdl_vector_notes(stem, tmp_path):
    import sys
    sys.path.insert(0, "tools")
    from bench_synthetic import compare
    pdf = f"examples/cpdl/{stem}.pdf"
    out = str(tmp_path / "out.musicxml")
    convert_score(pdf, out, engine="vector", use_ai=False)
    r = compare(out, pdf[:-4] + ".mxl")
    assert r["notes"] >= CPDL_GOOD[stem], r
    assert r["valid"] in (None, True), r


# MuseTrainer piano pieces (vector engine): minimum note score
MUSETRAINER_GOOD = {
    "Bach_Minuet_in_G_Major_BWV_Anh._114": 1.0, "Fur_Elise_Easy_Piano": 1.0,
    "Happy_Birthday_To_You_Piano": 1.0, "Ode_to_Joy_Easy_variation": 1.0,
    "Greensleeves_for_Piano_easy_and_beautiful": 1.0, "Waltz_in_A_MinorChopin": 1.0,
    "Swan_Lake": 1.0, "Canon_in_D_easy": 0.96, "Carol_of_the_Bells_easy_piano": 0.97,
    "Prelude_I_in_C_major_BWV_846_-_Well_Tempered_Clavier_First_Book": 0.97,
    "J._S._Bach_-_Air_on_the_G_String_Piano_arrangement": 0.93,
}


@pytest.mark.parametrize("stem", sorted(MUSETRAINER_GOOD))
def test_musetrainer_vector_notes(stem, tmp_path):
    import sys
    sys.path.insert(0, "tools")
    from bench_synthetic import compare
    pdf = f"examples/musetrainer/{stem}.pdf"
    out = str(tmp_path / "out.musicxml")
    convert_score(pdf, out, engine="vector", use_ai=False)
    r = compare(out, pdf[:-4] + ".mxl")
    assert r["notes"] >= MUSETRAINER_GOOD[stem], r
    assert r["valid"] in (None, True), r


# Choir mode: accompanied scores keep exactly their sung parts
CHOIR_ACCOMPANIED = {
    "Ave_VerumSATB": 4, "Farrant_High_Evening": 4, "Morera.ALaPromisionSagrada.440hz": 4,
    "Nh_Aiblinger_VP_01_Dixit": 4,
}


@pytest.mark.parametrize("stem", sorted(CHOIR_ACCOMPANIED))
def test_choir_mode_drops_accompaniment(stem, tmp_path):
    import sys
    sys.path.insert(0, "tools")
    from bench_synthetic import compare
    pdf = f"examples/cpdl/{stem}.pdf"
    out = str(tmp_path / "out.musicxml")
    convert_score(pdf, out, engine="vector", use_ai=False, choir=True)
    r = compare(out, pdf[:-4] + ".mxl", choir=True)
    assert r["parts"] == f"{CHOIR_ACCOMPANIED[stem]}/{CHOIR_ACCOMPANIED[stem]}", r
    assert r["notes"] >= 0.75 and r["valid"] in (None, True), r


@pytest.mark.parametrize("stem", ["Hane-ach", "Nh_Mendelssohn_Abendlied_19_4", "Treue_Liebe"])
def test_choir_mode_keeps_unaccompanied(stem, tmp_path):
    import music21
    pdf = f"examples/cpdl/{stem}.pdf"
    a, b = str(tmp_path / "a.musicxml"), str(tmp_path / "b.musicxml")
    convert_score(pdf, a, engine="vector", use_ai=False)
    convert_score(pdf, b, engine="vector", use_ai=False, choir=True)
    assert len(music21.converter.parse(a).parts) == len(music21.converter.parse(b).parts)


def test_choir_mode_leaves_piano_alone(tmp_path):
    import music21
    out = str(tmp_path / "out.musicxml")
    convert_score("examples/musetrainer/Fur_Elise_Easy_Piano.pdf", out, engine="vector", use_ai=False, choir=True)
    assert len(music21.converter.parse(out).parts) == 2


@pytest.mark.parametrize("stem,names", [
    ("Nh_Mendelssohn_Abendlied_19_4", ["Soprano", "Alto", "Tenor", "Bass"]),
    ("Bell_A_highland_lad", ["Soprano", "Alto", "Tenor", "Bass"]),
    ("Nh_Andre_Abendlied", ["Soprano", "Alto", "Voice 2", "Voice 3"]),
])
def test_split_voices(stem, names, tmp_path):
    import music21
    out = str(tmp_path / "out.musicxml")
    convert_score(f"examples/cpdl/{stem}.pdf", out, engine="vector", use_ai=False, choir=True, split_voices=True)
    s = music21.converter.parse(out)
    assert [p.partName for p in s.parts] == names
    # The two parts of one staff keep the same bars
    lens = [[m.duration.quarterLength for m in p.getElementsByClass("Measure")] for p in s.parts[:2]]
    assert lens[0] == lens[1]
    # The upper voice of a shared staff lies above the lower one
    hi = [n.pitches[-1].midi for n in s.parts[0].flatten().notes]
    lo = [n.pitches[0].midi for n in s.parts[1].flatten().notes]
    assert sum(hi) / len(hi) > sum(lo) / len(lo)


def test_split_voices_leaves_satb_alone(tmp_path):
    import music21
    out = str(tmp_path / "out.musicxml")
    convert_score("examples/cpdl/Br-120.pdf", out, engine="vector", use_ai=False, split_voices=True)
    assert len(music21.converter.parse(out).parts) == 4


def test_split_voices_xml_matches_vector_split(tmp_path):
    """The MusicXML-level split (used for scans) agrees with the vector one."""
    import music21
    from digiscore.omr.split import split_voices_xml
    pdf = "examples/cpdl/Bell_A_highland_lad.pdf"
    a, b = str(tmp_path / "a.musicxml"), str(tmp_path / "b.musicxml")
    convert_score(pdf, a, engine="vector", use_ai=False, choir=True)
    (tmp_path / "x.musicxml").write_text(split_voices_xml(open(a).read()))
    convert_score(pdf, b, engine="vector", use_ai=False, choir=True, split_voices=True)
    x, y = music21.converter.parse(str(tmp_path / "x.musicxml")), music21.converter.parse(b)
    assert [p.partName for p in x.parts] == ["Soprano", "Alto", "Tenor", "Bass"]

    def heads(p):
        return [(float(n.offset), n.pitches[-1].midi) for n in p.flatten().notes]
    for px, py in zip(x.parts, y.parts):
        hx, hy = set(heads(px)), set(heads(py))
        assert len(hx & hy) >= 0.95 * len(hy)
        assert sum(1 for n in px.recurse().notes if n.lyrics) >= 0.9 * sum(1 for n in py.recurse().notes if n.lyrics)


@pytest.mark.parametrize("folder,stem,marks", [
    ("cpdl", "Nh_Mendelssohn_Abendlied_19_4", 3),
    ("cpdl", "Izawa_adominofactumestistud", 8),
    ("cpdl", "Franck-Ach_herr_mich_armen_Sünder", 4),
    ("musetrainer", "Waltz_in_A_MinorChopin", 4),
    ("synthetic", "synthetic-004-2-4", 2),
])
def test_repeats_and_endings(folder, stem, marks, tmp_path):
    import sys
    sys.path.insert(0, "tools")
    from bench_synthetic import structure_score
    pdf = f"examples/{folder}/{stem}.pdf"
    out = str(tmp_path / "out.musicxml")
    convert_score(pdf, out, engine="vector", use_ai=False)
    assert structure_score(out, pdf[:-4] + ".mxl") == f"{marks}/{marks}"


FAILED_SCORES = {
    # score: (bars too long allowed, identical part-bars allowed)
    "Je_désire_m_approcher": (0, 4),
    "Jesus_child": (2, 12),
    "Manere_Dominus": (0, 0),
    "Laissons_la_presence": (0, 1),
    "Prière_à_St_Michel": (0, 0),
    "Prière_de_Madame_Elisabeth": (0, 0),
    "Sais-tu_bien_ta_richesse": (0, 0),
}


@pytest.mark.parametrize("stem", sorted(FAILED_SCORES))
def test_shared_staff_bars_are_whole(stem, tmp_path):
    """
    SA / TB scores whose whole notes and rests used to land in both voices of a
    shared staff (a whole note went to the voice above the middle line, the
    other voice copied it): no bar overfull, no voices copied into each other.
    """
    import music21
    out = str(tmp_path / "out.musicxml")
    convert_score(f"examples/failed_scores/{stem}.pdf", out, engine="vector", use_ai=False, split_voices=True)
    sc = music21.converter.parse(out)
    over, sig = 0, []
    for p in sc.parts:
        ts = None
        bars = []
        for m in p.getElementsByClass("Measure"):
            ts = m.timeSignature or ts
            over += m.duration.quarterLength > (ts.barDuration.quarterLength if ts else 4) + 0.01
            bars.append(tuple((n.nameWithOctave if n.isNote else "r", float(n.quarterLength))
                              for n in m.recurse().notesAndRests))
        sig.append(bars)
    dup = sum(1 for i in range(len(sig)) for j in range(i + 1, len(sig))
              for a, b in zip(sig[i], sig[j]) if a == b and any(n[0] != "r" for n in a))
    max_over, max_dup = FAILED_SCORES[stem]
    assert over <= max_over and dup <= max_dup, (over, dup)


def test_chord_voice_rest_below_the_staff_is_read(tmp_path):
    """Gymnopedie: the chord voice's quarter rests hang well below the bass
    staff (about 5 spaces); without them the bar reads as one overfull voice
    instead of bass line + chord voice."""
    import sys
    sys.path.insert(0, "tools")
    from bench_synthetic import compare
    out = str(tmp_path / "out.musicxml")
    convert_score("examples/musetrainer/Erik_Satie_-_Gymnopedie_No.1.pdf", out,
                  engine="vector", use_ai=False)
    r = compare(out, "examples/musetrainer/Erik_Satie_-_Gymnopedie_No.1.mxl")
    assert r["notes"] == 1.0 and r["onsets"] == 1.0 and r["ties"] == "8/8", r


def test_tie_over_a_same_pitch_head_of_another_voice(tmp_path):
    """Air and Gymnopedie: two voices sharing a staff both touch the same staff
    line; the other voice's head between the tied pair must not break the tie
    (a tie stays within one voice, the voices keep their stem directions)."""
    import sys
    sys.path.insert(0, "tools")
    from bench_synthetic import compare
    out = str(tmp_path / "out.musicxml")
    convert_score("examples/musetrainer/Prelude_I_in_C_major_BWV_846_-_Well_Tempered_Clavier_First_Book.pdf",
                  out, engine="vector", use_ai=False)
    r = compare(out, "examples/musetrainer/Prelude_I_in_C_major_BWV_846_-_Well_Tempered_Clavier_First_Book.mxl")
    assert r["notes"] == 1.0 and r["ties"] == "132/132", r


def test_beam_between_staff_lines_does_not_hide_the_staff(tmp_path):
    """Canon: a wide one-bar system whose beam runs between the staff's own
    lines; reading the beam as a staff line made the whole system drop out."""
    import sys
    sys.path.insert(0, "tools")
    from bench_synthetic import compare
    out = str(tmp_path / "out.musicxml")
    convert_score("examples/musetrainer/Canon_in_D_easy.pdf", out,
                  engine="vector", use_ai=False)
    r = compare(out, "examples/musetrainer/Canon_in_D_easy.mxl")
    assert r["notes"] == 1.0 and r["onsets"] == 1.0, r


def test_fingering_under_a_beam_is_not_a_tuplet_and_midstaff_clef_change(tmp_path):
    """Canon: fingering digits under a beam must not rescale the beam's notes;
    Carol: a clef change in the middle of a staff pitches the notes after it
    in the new clef."""
    import sys
    sys.path.insert(0, "tools")
    from bench_synthetic import compare
    out = str(tmp_path / "out.musicxml")
    convert_score("examples/musetrainer/Carol_of_the_Bells_easy_piano.pdf", out,
                  engine="vector", use_ai=False)
    r = compare(out, "examples/musetrainer/Carol_of_the_Bells_easy_piano.mxl")
    assert r["notes"] == 1.0 and r["onsets"] == 1.0 and r["ties"] == "8/8", r


def test_signature_zone_after_a_repeat_is_not_a_bar_and_3_4_is_inferred(tmp_path):
    """
    Verkaik-Absalom: a Finale font draws its 3/4 as one glyph digiScore cannot read,
    after a double barline and a repeat sign. The zone must not become an empty bar,
    the bass staff's two voices must stay two voices, and the 3/4 follows from the bars.
    """
    import sys
    sys.path.insert(0, "tools")
    from bench_synthetic import compare
    out = str(tmp_path / "out.musicxml")
    convert_score("examples/cpdl/Verkaik-Absalom.pdf", out, engine="vector", use_ai=False)
    r = compare(out, "examples/cpdl/Verkaik-Absalom.mxl")
    assert r["notes"] == 1.0 and r["time"] == "ok" and r["repeats"].startswith("6/6"), r


def test_infer_signature_from_uniform_runs():
    from digiscore.vector.timefix import fix_time_signatures

    def bar(q, sig=(4, 4)):
        return {"time_beats": sig[0], "time_beat_type": sig[1], "time_symbol": None,
                "voices": [[[{"duration_quarters": q}]]]}
    parts = [{"measures": [bar(4)] * 3 + [bar(3)] * 6 + [bar(2)]} for _ in range(2)]
    assert fix_time_signatures(parts)
    assert [(m["time_beats"], m["time_beat_type"]) for m in parts[0]["measures"]][3:] == [(3, 4)] * 7
    # alla breve: two whole notes under a 2/2 sign stay as written
    cut = [{"measures": [bar(8, (2, 2))] * 8} for _ in range(2)]
    assert not fix_time_signatures(cut)
    # a few odd bars do not make a run
    odd = [{"measures": [bar(4), bar(3), bar(4), bar(3), bar(4), bar(4), bar(4)]}]
    assert not fix_time_signatures(odd)


def test_two_voices_read_from_timing_when_all_stems_point_one_way():
    from digiscore.vector.voices import assign_voices

    def n(x, dur, rest=False):
        return [{"x": x, "y": 100.0, "duration_quarters": dur, "is_rest": rest, "stem_dir": None if rest else "down",
                 "bbox": [x, 98, x + 5, 103]}]
    # a held note and a rest start together; the other voice moves on under the held note
    bar = [n(10, 2.0), n(10, 0.25, True), n(19, 0.75), n(45, 1.0), n(80, 2.0), n(80, 0.25, True), n(89, 0.75), n(115, 1.0)]
    flat = [e[0] for e in bar]
    voices = assign_voices(flat, 4.4, 150.0, bar_len=4.0)
    assert len(voices) == 2
    assert [sum(e[0]["duration_quarters"] for e in v) for v in voices] == [4.0, 4.0]
    assert [e[0]["duration_quarters"] for e in voices[0]] == [2.0, 2.0]


def test_wide_chord_on_one_stem_stays_whole_in_its_voice():
    """Morera continuo/organ style: a chord an eleventh wide drawn on ONE down
    stem is one voice's harmony. Its top head must not be stolen into the
    up-stem voice - the up voice just rests while the chord sounds."""
    from digiscore.vector.voices import assign_voices

    def n(x, y, dur, stem, sd):
        return {"x": x, "y": y, "duration_quarters": dur, "is_rest": False,
                "stem": stem, "stem_dir": sd, "bbox": [x, y - 2, x + 5, y + 2]}
    s1, s2, s3, s4, s5 = (object() for _ in range(5))
    bar = [
        n(10.0, 113.4, 1.0, s1, "up"),     # voice 1: E4 quarter
        n(10.0, 123.4, 1.0, s2, "down"),   # voice 2: A3 quarter (unison stack)
        n(40.0, 108.4, 2.0, s3, "up"),     # voice 1: A4 half
        n(40.0, 113.4, 1.0, s4, "down"),   # voice 2: chord E4 + A2 ...
        n(40.0, 140.9, 1.0, s4, "down"),   # ... on one down stem, a 4th-octave wide
        n(70.0, 133.4, 2.0, s5, "down"),   # voice 2: D3 half
    ]
    voices = assign_voices([dict(x) for x in bar], 4.4, 150.0, bar_len=4.0)
    assert len(voices) == 2
    down = voices[1]
    chords = [e for e in down if len(e) == 2]
    assert len(chords) == 1 and sorted(h["y"] for h in chords[0]) == [113.4, 140.9]
    assert sum(e[0]["duration_quarters"] for e in down) == 4.0


@pytest.mark.parametrize("stem", ["Lassus_A_ce_matin", "Ad_Dominum_Scarlatti", "Franck-Ach_herr_mich_armen_Sünder", "Ad_te_levavi_Witt"])
def test_tenor_on_treble_clef_sounds_an_octave_lower(stem, tmp_path):
    """The references mark these tenors 'treble, 8 below'; the PDFs print a plain treble clef."""
    from digiscore.validate import check
    import glob
    out = str(tmp_path / "out.musicxml")
    pdf = glob.glob(f"examples/cpdl/{stem}*.pdf")[0]
    convert_score(pdf, out, engine="vector", use_ai=False, choir=True)
    assert "<clef-octave-change>-1</clef-octave-change>" in open(out, encoding="utf-8").read()
    assert not [f for f in check(out).findings if f.code == "out-of-range"]


def test_barline_with_a_note_at_its_end_is_not_taken_for_a_stem(tmp_path):
    """Ad te levavi: a barline matching the staff exactly was dropped as a stem; parts lost a bar."""
    from digiscore.validate import check
    out = str(tmp_path / "out.musicxml")
    convert_score("examples/cpdl/Ad_te_levavi_Balbi.pdf", out, engine="vector", use_ai=False, choir=True)
    assert not [f for f in check(out).findings if f.code == "bar-count"]


@pytest.mark.parametrize("stem", ["Abendlich_schon_rauscht_der_Wald_Hensel", "Franck-Ach_herr_mich_armen_Sünder"])
def test_dots_of_a_font_with_a_damaged_table_are_found_as_ink(stem, tmp_path):
    """capella subsets with a truncated hmtx cannot be measured: their dotted notes lost the dot."""
    import glob, sys
    sys.path.insert(0, "tools")
    from bench_synthetic import compare
    pdf = glob.glob(f"examples/cpdl/{stem}*.pdf")[0]
    out = str(tmp_path / "out.musicxml")
    convert_score(pdf, out, engine="vector", use_ai=False, choir=True)
    assert compare(out, pdf[:-4] + ".mxl", choir=True)["notes"] >= 0.99


def test_single_greek_char_in_maestro_does_not_make_accents_clefs(tmp_path):
    """Selig: one 'π' in a Maestro font flipped the whole font to Greek-Sonata
    decoding, where '>' (an accent) became an F clef and the soprano read in
    the bass clef from that note on."""
    import sys
    sys.path.insert(0, "tools")
    from bench_synthetic import compare
    out = str(tmp_path / "out.musicxml")
    convert_score("examples/cpdl/Selig_sind_die_Toten.pdf", out, engine="vector", use_ai=False)
    r = compare(out, "examples/cpdl/Selig_sind_die_Toten.mxl", choir=True)
    assert r["notes"] >= 0.99, r
