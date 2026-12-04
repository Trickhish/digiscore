"""
Does the result make sense? Checks on a converted MusicXML that need no
reference score: the things a good transcription cannot get wrong (bars that
do not add up, a voice copied into another, an empty part, notes far outside a
voice's range, tied notes that go nowhere, lyrics missing from a sung part).

    report = check(xml_text_or_path)
    print(report.summary())      # "2 warnings, 1 note"
    print(report.format())       # every finding, worst first

Findings are `error` (the file is wrong), `warning` (probably wrong) or `info`
(worth a look). Nothing here changes the score.
"""

import os
import re
import zipfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from lxml import etree

_STEPS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

# Generous ranges (MIDI) of sung voices: outside means an octave, clef or part error
_RANGES = {
    "soprano": (57, 88), "alto": (48, 79), "tenor": (43, 74), "baritone": (38, 69),
    "bass": (33, 67),
}
_VOICE_WORDS = {
    "soprano": "soprano", "sopr": "soprano", "alto": "alto", "tenor": "tenor", "bass": "bass",
    "basse": "bass", "baritone": "baritone",
}


@dataclass
class Finding:
    level: str            # "error" | "warning" | "info"
    code: str
    message: str
    part: Optional[str] = None
    measure: Optional[str] = None


@dataclass
class Report:
    findings: List[Finding] = field(default_factory=list)
    stats: Dict[str, float] = field(default_factory=dict)

    def count(self, level: str) -> int:
        return sum(1 for f in self.findings if f.level == level)

    @property
    def ok(self) -> bool:
        return self.count("error") == 0 and self.count("warning") == 0

    def summary(self) -> str:
        e, w, i = self.count("error"), self.count("warning"), self.count("info")
        if not (e or w or i):
            return "no problems found"
        parts = [f"{n} {name}{'s' if n != 1 else ''}" for n, name in ((e, "error"), (w, "warning"), (i, "note")) if n]
        return ", ".join(parts)

    def format(self) -> str:
        order = {"error": 0, "warning": 1, "info": 2}
        lines = []
        for f in sorted(self.findings, key=lambda f: order[f.level]):
            where = " ".join(x for x in (f.part and f"[{f.part}]", f.measure and f"bar {f.measure}") if x)
            lines.append(f"{f.level.upper():7} {f.code}: {f.message}" + (f" ({where})" if where else ""))
        return "\n".join(lines) or "no problems found"


def _load(src: str) -> etree._Element:
    if os.path.isfile(src):
        if zipfile.is_zipfile(src):
            with zipfile.ZipFile(src) as z:
                name = next(n for n in z.namelist() if n.endswith((".xml", ".musicxml")) and not n.startswith("META-INF"))
                return etree.fromstring(z.read(name))
        return etree.parse(src).getroot()
    return etree.fromstring(src.encode("utf-8") if isinstance(src, str) else src)


def _midi(note) -> Optional[int]:
    p = note.find("pitch")
    if p is None:
        return None
    try:
        step = _STEPS[p.findtext("step")]
        alter = int(float(p.findtext("alter") or 0))
        return 12 * (int(p.findtext("octave")) + 1) + step + alter
    except Exception:
        return None


def _voice_kind(name: str) -> Optional[str]:
    words = re.findall(r"[^\W\d_]+", (name or "").lower())
    found = {_VOICE_WORDS[w] for w in words if w in _VOICE_WORDS}
    return next(iter(found)) if len(found) == 1 else None


def _measure_voices(measure, divisions: int) -> Tuple[Dict[str, int], List[tuple]]:
    """Length of each voice in a measure (divisions), and its sounding notes."""
    length: Dict[str, int] = {}
    notes: List[tuple] = []
    for el in measure:
        if el.tag == "note":
            if el.find("grace") is not None or el.find("chord") is not None:
                if el.find("chord") is not None and el.find("rest") is None:
                    notes.append((_midi(el), None))
                continue
            d = int(el.findtext("duration") or 0)
            v = (el.findtext("staff") or "1") + "/" + (el.findtext("voice") or "1")
            length[v] = length.get(v, 0) + d
            if el.find("rest") is None:
                notes.append((_midi(el), d))
            else:
                notes.append((None, d))
        elif el.tag == "forward":
            v = (el.findtext("staff") or "1") + "/" + (el.findtext("voice") or "1")
            length[v] = length.get(v, 0) + int(el.findtext("duration") or 0)
    return length, notes


def check(src: str) -> Report:
    """Checks a MusicXML (text, bytes or a .musicxml / .mxl path)."""
    root = _load(src)
    rep = Report()
    parts = root.findall("part")
    names = {p.get("id"): (p.findtext("part-name") or p.get("id"))
             for p in root.findall("part-list/score-part")}
    if not parts:
        rep.findings.append(Finding("error", "no-parts", "the score has no part"))
        return rep

    timesig: List[tuple] = []
    cut_time = any(t.get("symbol") == "cut" for t in root.iter("time"))
    sigs: Dict[str, List[tuple]] = {}      # per part: per measure, the sounding (midi, dur) tuples
    bar_counts: Dict[str, int] = {}
    for p in parts:
        pid = p.get("id")
        pname = names.get(pid, pid)
        divisions, beats, beat_type = 1, 4, 4
        measures = p.findall("measure")
        bar_counts[pid] = len(measures)
        part_sig, pitched, out_of_range = [], 0, 0
        kind = _voice_kind(pname)
        wrong_len: List[Tuple[str, str]] = []
        too_long: List[Tuple[str, float, float]] = []
        tie_start = tie_stop = 0
        sung = lyric_notes = 0
        for k, m in enumerate(measures):
            attrs = m.find("attributes")
            if attrs is not None:
                if attrs.findtext("divisions"):
                    divisions = int(float(attrs.findtext("divisions")))
                t = attrs.find("time")
                if t is not None and t.findtext("beats") and t.findtext("beat-type"):
                    try:
                        beats, beat_type = int(t.findtext("beats").split("+")[0]), int(t.findtext("beat-type"))
                        if "+" in t.findtext("beats"):
                            beats = sum(int(x) for x in t.findtext("beats").split("+"))
                    except ValueError:
                        pass
            expected = divisions * 4 * beats / beat_type
            lengths, notes = _measure_voices(m, divisions)
            part_sig.append(tuple(notes))
            for n in m.findall("note"):
                for tie in n.findall("tie"):
                    if tie.get("type") == "start":
                        tie_start += 1
                    elif tie.get("type") == "stop":
                        tie_stop += 1
                if n.find("rest") is None and n.find("grace") is None:
                    sung += 1
                    if n.find("lyric") is not None:
                        lyric_notes += 1
                mid = _midi(n)
                if mid is not None:
                    pitched += 1
                    if kind and not (_RANGES[kind][0] <= mid <= _RANGES[kind][1]):
                        out_of_range += 1
            first, last = k == 0, k == len(measures) - 1
            if lengths and m.get("implicit") != "yes":
                longest = max(lengths.values())
                if longest > expected + 0.5:
                    too_long.append((m.get("number"), longest / divisions, expected / divisions))
                elif longest < expected - 0.5 and longest > 0 and not (first or last):
                    wrong_len.append((pname, m.get("number")))
        if too_long:
            lens = [t[1] for t in too_long]
            modal = max(set(lens), key=lens.count)
            exp = too_long[0][2]
            if lens.count(modal) >= max(3, 0.25 * len(measures)):
                # The same excess bar after bar: the time signature, not the notes
                timesig.append((pname, modal, exp, lens.count(modal), len(measures)))
            else:
                first = ", ".join(f"bar {n} ({l:g} beats)" for n, l, _ in too_long[:3])
                rep.findings.append(Finding("error", "bar-too-long",
                    f"{len(too_long)} bar(s) hold more music than the {exp:g}-beat time signature: {first}", pname))
        # Short bars: a few are pickups, volta endings or cuts; many mean lost notes
        if wrong_len:
            share = len(wrong_len) / max(1, len(measures))
            level = "warning" if share > 0.15 else "info"
            rep.findings.append(Finding(level, "bar-too-short",
                f"{len(wrong_len)} bar(s) shorter than the time signature (first: bar {wrong_len[0][1]})", pname))
        sigs[pid] = part_sig
        if pitched == 0:
            rep.findings.append(Finding("warning", "empty-part", "the part has no note", pname))
        elif kind and out_of_range > 0.15 * pitched and out_of_range >= 4:
            rep.findings.append(Finding("warning", "out-of-range",
                f"{out_of_range} of {pitched} notes lie outside the usual range of a {kind} (octave or clef error?)", pname))
        if abs(tie_start - tie_stop) > max(2, 0.1 * max(tie_start, tie_stop)):
            rep.findings.append(Finding("info", "ties", f"{tie_start} ties start, {tie_stop} end", pname))
        rep.stats[f"lyric_share:{pname}"] = lyric_notes / sung if sung else 0.0

    if timesig:
        pname, L, E, n, total = max(timesig, key=lambda t: t[3])
        if abs(L - 2 * E) < 1e-6 and E == 4 and cut_time:
            # Alla breve scores are often written as 2/2 with bars of two whole notes
            # (the source's own convention): worth knowing, not wrong
            rep.findings.append(Finding("info", "alla-breve",
                f"bars hold {L:g} quarter lengths under a cut-time sign ({E:g}): two whole notes per bar, "
                "as alla breve editions write them", pname))
            timesig = []
    if timesig:
        pname, L, E, n, total = max(timesig, key=lambda t: t[3])
        rep.findings.append(Finding("error", "time-signature",
            f"{n} of {total} bars hold {L:g} beats in a {E:g}-beat time signature: the time signature "
            f"(or the note values) is probably misread" + (f"; {len(timesig)} parts affected" if len(timesig) > 1 else ""),
            pname))

    # Bars per part
    counts = set(bar_counts.values())
    if len(counts) > 1:
        rep.findings.append(Finding("error", "bar-count",
            "the parts do not have the same number of bars: " +
            ", ".join(f"{names.get(i, i)} {n}" for i, n in bar_counts.items())))

    # A voice copied into another: identical in most of the bars where both sing
    ids = list(sigs)
    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            same = both = 0
            for x, y in zip(sigs[ids[a]], sigs[ids[b]]):
                if any(n[0] is not None for n in x) and any(n[0] is not None for n in y):
                    both += 1
                    same += x == y
            if both >= 8 and same > 0.5 * both:
                rep.findings.append(Finding("warning", "copied-part",
                    f"{names.get(ids[a])} and {names.get(ids[b])} are identical in {same} of the {both} bars where both sing"))

    # Lyrics: a sung part with none while others have them
    shares = {k.split(":", 1)[1]: v for k, v in rep.stats.items() if k.startswith("lyric_share:")}
    if any(v > 0.3 for v in shares.values()):
        for pname, v in shares.items():
            if v < 0.05 and _voice_kind(pname):
                rep.findings.append(Finding("info", "no-lyrics", "no lyrics while other parts have them", pname))
    return rep
