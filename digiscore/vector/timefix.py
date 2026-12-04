"""
A time signature that is printed in a font digiScore cannot read (some Finale
fonts draw it as one unmapped glyph) leaves the signature of the previous bars in
force. The music still tells: a run of bars that all hold the same, other, length
in every part is written in the signature that fits it (4 bars of 3 beats under
4/4: 3/4). Only exact, unanimous runs are taken, never the alla breve convention
of two whole notes under a cut-time sign.
"""

from typing import List, Optional, Tuple


def _dur(event: List[dict]) -> float:
    return 0.0 if event[0].get("grace") else float(event[0].get("duration_quarters", 1.0))


def _bar_quarters(m: dict) -> float:
    voices = [v for v in m.get("voices") or [] if v]
    return max((sum(_dur(e) for e in v) for v in voices), default=0.0)


def _fit(duration: float, beat_type: int) -> Optional[Tuple[int, int]]:
    for b in (beat_type, beat_type * 2, 4):
        n = duration * b / 4.0
        if abs(n - round(n)) < 1e-6 and 1 <= round(n) <= 32:
            return int(round(n)), b
    return None


def _fit_simple(duration: float) -> Optional[Tuple[int, int]]:
    """The plainest signature that fits: 9 beats as 9/4, 4.5 as 9/8, and so on."""
    for b in (4, 8, 2, 16):
        n = duration * b / 4.0
        if abs(n - round(n)) < 1e-6 and 1 <= round(n) <= 32:
            return int(round(n)), b
    return None


def fix_long_bars(parts: List[dict]) -> List[tuple]:
    """
    A bar that holds a note longer than the signature's bar cannot be written in
    that signature: the meter changes where the page prints no signature (a
    verset between double barlines, say). Unanimous such bars get the signature
    that fits their content.
    """
    real = [p for p in parts if p.get("measures") and not all(m.get("filled") for m in p["measures"])]
    if not real:
        return []
    n_bars = min(len(p["measures"]) for p in real)
    plan: List[Tuple[int, int, int, int, int]] = []
    for i in range(n_bars):
        unfilled = [p for p in real if not p["measures"][i].get("filled")]
        ds = {round(_bar_quarters(p["measures"][i]), 3) for p in unfilled}
        if len(ds) != 1:
            continue
        d = ds.pop()
        beats, beat_type = real[0]["measures"][i].get("time_beats") or 4, real[0]["measures"][i].get("time_beat_type") or 4
        expected = beats * 4.0 / beat_type
        if d <= expected + 1e-6:
            continue
        if beat_type == 2 and abs(d - 2 * expected) < 1e-6:
            continue  # alla breve convention
        # Page evidence: a single note or rest longer than the signature's bar
        # can hold (a breve rest under a 3-beat signature, say)
        oversized = any(
            float(n.get("duration_quarters") or 0.0) > expected + 1e-6
            for p in unfilled for v in p["measures"][i].get("voices") or [] for e in v for n in e)
        if not oversized:
            continue
        fit = _fit_simple(d)
        if not fit:
            continue
        n, b = fit
        plan.append((i, beats, beat_type, n, b))
    planned = {t[0] for t in plan}
    fixes = []
    for i, beats, beat_type, n, b in plan:
        for p in real:
            for j in range(i, len(p["measures"])):
                m = p["measures"][j]
                # The new signature stays in force until a measure carries a
                # printed change of its own or one of its own longer bars
                if j != i and (j in planned or (m.get("time_beats"), m.get("time_beat_type")) != (beats, beat_type)):
                    break
                m["time_beats"], m["time_beat_type"], m["time_symbol"] = n, b, None
        fixes.append((i + 1, beats, beat_type, n, b))
    return fixes


def fix_time_signatures(parts: List[dict], min_run: int = 4) -> List[tuple]:
    real = [p for p in parts if p.get("measures") and not all(m.get("filled") for m in p["measures"])]
    if not real:
        return []
    n_bars = min(len(p["measures"]) for p in real)
    if n_bars < min_run + 2:
        return []
    ref = real[0]["measures"]

    def uniform(i: int) -> Optional[float]:
        ds = {round(_bar_quarters(p["measures"][i]), 3) for p in real if not p["measures"][i].get("filled")}
        return ds.pop() if len(ds) == 1 else None

    fixes = []
    i = 1                                           # bar 0 may be a pickup
    while i < n_bars - 1:                           # the last bar may be short
        d = uniform(i)
        beats, beat_type = ref[i].get("time_beats") or 4, ref[i].get("time_beat_type") or 4
        expected = beats * 4.0 / beat_type
        if d is None or d <= 0 or abs(d - expected) < 1e-6:
            i += 1
            continue
        j = i
        while j + 1 < n_bars - 1 and uniform(j + 1) == d:
            j += 1
        # alla breve: bars of two whole notes under a cut-time or 2/2 sign
        alla_breve = beat_type == 2 and abs(d - 2 * expected) < 1e-6
        fit = _fit(d, beat_type)
        if j - i + 1 >= min_run and fit and not alla_breve:
            n, b = fit
            end = n_bars - 1 if j == n_bars - 2 else j     # a run to the end takes the short last bar
            for p in real:
                for k in range(i, end + 1):
                    m = p["measures"][k]
                    m["time_beats"], m["time_beat_type"], m["time_symbol"] = n, b, None
            fixes.append((i + 1, j + 1, beats, beat_type, n, b))
        i = j + 1
    return fixes
