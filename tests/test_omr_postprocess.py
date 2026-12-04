"""Fast tests for OMR post-processing that do not need NoteLite."""

from lxml import etree

from digiscore.omr.notelite import join_movements
from digiscore.omr.postprocess import merge_split_parts


def _score(parts):
    """parts: list of (name, [bar contents]) where a bar is 'N' (note) or 'R' (rest)."""
    pl = "".join(
        f'<score-part id="P{i + 1}"><part-name>{name}</part-name></score-part>'
        for i, (name, _) in enumerate(parts)
    )
    body = ""
    for i, (_, bars) in enumerate(parts):
        ms = ""
        for k, b in enumerate(bars):
            if b == "N":
                note = "<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>whole</type></note>"
            else:
                note = '<note><rest measure="yes"/><duration>4</duration><voice>1</voice></note>'
            attrs = "<attributes><divisions>1</divisions></attributes>" if k == 0 else ""
            ms += f'<measure number="{k + 1}">{attrs}{note}</measure>'
        body += f'<part id="P{i + 1}">{ms}</part>'
    return f'<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0"><part-list>{pl}</part-list>{body}</score-partwise>'


def _usage(xml):
    root = etree.fromstring(xml.encode())
    return [
        "".join("N" if any(n.find("rest") is None for n in m.findall("note")) else "R" for m in p.findall("measure"))
        for p in root.findall("part")
    ]


def test_sparse_parts_merge_into_main_parts():
    # 3 sparse parts stand in for the 3 main parts in bars 3-4 only
    xml = _score([
        ("Voice", "RRNN" + "R" * 6), ("Voice", "RRNN" + "R" * 6), ("Voice", "RRNN" + "R" * 6),
        ("Voice", "NNRRNNNNNN"), ("Voice", "NNRRNNNNNN"), ("Voice", "NNRRNNNNNN"),
    ])
    out = merge_split_parts(xml)
    assert _usage(out) == ["NNNNNNNNNN"] * 3


def test_join_movements_keeps_parts_apart_with_identical_names():
    a = _score([("Voice", "NN"), ("Voice", "NR")])
    b = _score([("Voice", "RN"), ("Voice", "NN")])
    out = join_movements([a, b])
    assert _usage(out) == ["NNRN", "NRNN"]
    root = etree.fromstring(out.encode())
    assert [m.get("number") for m in root.find("part").findall("measure")] == ["1", "2", "3", "4"]


def test_cross_staff_realign_extends_short_note():
    from digiscore.omr.align import realign_from_other_staves
    from digiscore.omr.book import Chord, SheetInfo, StaffInSystem, StaffMeasure, SystemInfo

    def note(step, dur, typ):
        return (f"<note><pitch><step>{step}</step><octave>4</octave></pitch>"
                f"<duration>{dur}</duration><voice>1</voice><type>{typ}</type></note>")

    attrs = "<attributes><divisions>2</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
    # Staff 1 is right (4 quarters); staff 2 read its first half note as a quarter
    p1 = attrs + "".join(note(s, 2, "quarter") for s in "CDEF")
    p2 = attrs + note("A", 2, "quarter") + note("B", 2, "quarter") + note("C", 2, "quarter")
    xml = ('<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0"><part-list>'
           '<score-part id="P1"><part-name>S</part-name></score-part>'
           '<score-part id="P2"><part-name>A</part-name></score-part></part-list>'
           f'<part id="P1"><measure number="1">{p1}</measure></part>'
           f'<part id="P2"><measure number="1">{p2}</measure></part></score-partwise>')

    def staff(pid, xs):
        chords = [Chord(f"{pid}{i}", x - 5, x + 5, 0, 10, voice=1, slot=i + 1) for i, x in enumerate(xs)]
        return StaffInSystem("1", pid, 0, 100, 20.0, [StaffMeasure(0, 0, 500, chords)])

    sheets = [SheetInfo(1, 1000, 1000, [SystemInfo([staff("P1", [100, 200, 300, 400]), staff("P2", [100, 300, 400])])])]
    out, n = realign_from_other_staves(xml, sheets)
    assert n == 1
    alto = etree.fromstring(out.encode()).findall("part")[1]
    assert [x.findtext("duration") for x in alto.iter("note")] == ["4", "2", "2"]
    assert alto.find(".//note").findtext("type") == "half"


def test_fix_measure_rests_gives_full_bar():
    from digiscore.omr.postprocess import fix_measure_rests
    xml = ('<?xml version="1.0"?><score-partwise version="4.0"><part-list><score-part id="P1">'
           '<part-name>S</part-name></score-part></part-list><part id="P1">'
           '<measure number="1"><attributes><divisions>2</divisions><time><beats>3</beats>'
           '<beat-type>4</beat-type></time></attributes><note><rest measure="yes"/><duration>0</duration>'
           '<voice>1</voice></note></measure><measure number="2"/></part></score-partwise>')
    root = etree.fromstring(fix_measure_rests(xml).encode())
    ms = root.findall(".//measure")
    assert ms[0].findtext("note/duration") == "6"
    assert ms[1].findtext("note/duration") == "6"


def test_drop_invalid_sheets(tmp_path):
    import zipfile
    from digiscore.omr.notelite import _drop_invalid_sheets
    p = tmp_path / "b.omr"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("book.xml", '<book><sheet number="1"><x/></sheet><sheet number="2" invalid="true"><x/></sheet></book>')
        z.writestr("sheet#1/sheet#1.xml", "<sheet/>")
        z.writestr("sheet#2/sheet#2.xml", "<sheet/>")
    assert _drop_invalid_sheets(str(p))
    with zipfile.ZipFile(p) as z:
        assert "sheet#2/sheet#2.xml" not in z.namelist()
        assert 'number="2"' not in z.read("book.xml").decode()
    assert not _drop_invalid_sheets(str(p))


def test_tenor_on_a_plain_treble_clef_is_an_octave_lower():
    from digiscore.omr.postprocess import fix_tenor_octave_xml

    def part(pid, octave):
        notes = "".join(f"<note><pitch><step>C</step><octave>{octave}</octave></pitch><duration>4</duration></note>" for _ in range(10))
        return (f'<part id="{pid}"><measure number="1"><attributes><clef><sign>G</sign><line>2</line></clef></attributes>'
                f"{notes}</measure></part>")
    xml = ('<?xml version="1.0"?><score-partwise><part-list>'
           '<score-part id="P1"><part-name>Soprano</part-name></score-part>'
           '<score-part id="P2"><part-name>Tenor</part-name></score-part></part-list>'
           + part("P1", 5) + part("P2", 5) + "</score-partwise>")
    out = fix_tenor_octave_xml(xml)
    from lxml import etree
    root = etree.fromstring(out.encode())
    sop, ten = root.findall("part")
    assert {o.text for o in sop.iter("octave")} == {"5"}
    assert {o.text for o in ten.iter("octave")} == {"4"}
    assert ten.findtext(".//clef/clef-octave-change") == "-1" and sop.find(".//clef/clef-octave-change") is None
    # a tenor already written low is left alone
    low = xml.replace("<octave>5</octave>", "<octave>3</octave>")
    assert fix_tenor_octave_xml(low) == low


def test_garbled_part_names_take_the_known_name():
    from digiscore.omr.postprocess import fix_part_names_xml
    xml = ('<?xml version="1.0"?><score-partwise><part-list><score-part id="P1"><part-name>PiAno</part-name></score-part>'
           '<score-part id="P2"><part-name>Soprano</part-name></score-part><score-part id="P3"><part-name>Voice 3</part-name></score-part>'
           "</part-list></score-partwise>")
    out = fix_part_names_xml(xml)
    assert "<part-name>Piano</part-name>" in out and "Voice 3" in out and "Soprano" in out


def test_two_keyboard_parts_become_one_part_of_two_staves():
    from lxml import etree
    from digiscore.omr.postprocess import merge_keyboard_staves

    def part(pid, clef):
        return (f'<part id="{pid}"><measure number="1"><attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time>'
                f"<clef><sign>{clef}</sign><line>2</line></clef></attributes>"
                '<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice></note></measure></part>')
    xml = ('<?xml version="1.0"?><score-partwise><part-list><score-part id="P1"><part-name>Piano</part-name></score-part>'
           '<score-part id="P2"><part-name>Piano</part-name></score-part></part-list>' + part("P1", "G") + part("P2", "F") + "</score-partwise>")
    root = etree.fromstring(merge_keyboard_staves(xml).encode())
    assert len(root.findall("part")) == 1 and len(root.findall("part-list/score-part")) == 1
    m = root.find("part/measure")
    assert m.findtext("attributes/staves") == "2"
    assert [c.get("number") for c in m.findall("attributes/clef")] == ["1", "2"]
    assert [(e.tag, e.findtext("staff")) for e in m if e.tag in ("note", "backup")] == [("note", "1"), ("backup", None), ("note", "2")]


def test_whole_bar_rest_lasts_the_bar():
    from lxml import etree
    from digiscore.omr.postprocess import fix_measure_rests
    xml = ('<?xml version="1.0"?><score-partwise><part-list><score-part id="P1"><part-name>S</part-name></score-part></part-list>'
           '<part id="P1"><measure number="1"><attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>'
           '<note><rest measure="yes"/><duration>18</duration><voice>1</voice></note></measure></part></score-partwise>')
    root = etree.fromstring(fix_measure_rests(xml).encode())
    assert root.findtext(".//note/duration") == "16"


def test_clef_misread_for_a_stretch_is_read_again_under_the_usual_clef():
    from lxml import etree
    from digiscore.omr.postprocess import fix_clef_misreads_xml

    def bar(n, sign, line, octave):
        notes = "".join(f"<note><pitch><step>C</step><octave>{octave}</octave></pitch><duration>4</duration></note>" for _ in range(4))
        attrs = f"<attributes><clef><sign>{sign}</sign><line>{line}</line></clef></attributes>" if sign else ""
        return f'<measure number="{n}">{attrs}{notes}</measure>'
    # a bass part: F4 clef, then three bars read under a G2 clef (notes a 12th too high), then F4 again
    body = (bar(1, "F", 4, 3) + bar(2, None, 0, 3) + bar(3, "G", 2, 5) + bar(4, None, 0, 5) + bar(5, None, 0, 5)
            + bar(6, "F", 4, 3) + bar(7, None, 0, 3))
    xml = ('<?xml version="1.0"?><score-partwise><part-list><score-part id="P1"><part-name>Bass</part-name></score-part></part-list>'
           f'<part id="P1">{body}</part></score-partwise>')
    root = etree.fromstring(fix_clef_misreads_xml(xml).encode())
    octs = [(m.get("number"), {o.text for o in m.iter("octave")}) for m in root.find("part").findall("measure")]
    assert all(o == {"3"} or o == {"2"} for _, o in octs[:2] + octs[5:])
    assert all(o <= {"2", "3"} for _, o in octs[2:5])        # the G2 stretch moved down into the bass range
    # a part that is not a voice, or whose notes already fit, is left alone
    fine = xml.replace("<octave>5</octave>", "<octave>3</octave>")
    assert fix_clef_misreads_xml(fine) == fine
