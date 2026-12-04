"""
Chord grouping and voice separation within a measure.

- Noteheads that share a stem form a chord (one rhythmic event).
- On a staff that carries two voices (e.g. S/A on one staff), stems up are voice 1
  and stems down are voice 2. A staff is treated as two-voiced only when both stem
  directions occur at the same horizontal position somewhere in the measure.
"""

from typing import Dict, List, Optional


def _group_events(notes: List[dict], tol: float) -> List[List[dict]]:
    """Group notes into events: same stem (if any), else same x for whole notes."""
    events: List[List[dict]] = []
    by_stem: Dict[int, List[dict]] = {}
    for n in sorted(notes, key=lambda n: n["x"]):
        stem = n.get("stem")
        if not n.get("is_rest") and stem is not None:
            key = id(stem)
            if key in by_stem:
                by_stem[key].append(n)
                continue
            by_stem[key] = [n]
            events.append(by_stem[key])
            continue
        if (
            not n.get("is_rest")
            and events
            and not events[-1][0].get("is_rest")
            and events[-1][0].get("stem") is None
            and abs(events[-1][0]["x"] - n["x"]) < tol
            and events[-1][0].get("duration_quarters") == n.get("duration_quarters")
        ):
            events[-1].append(n)
            continue
        events.append([n])
    events.sort(key=lambda e: min(n["x"] for n in e))
    return events


def _stem_dir(event: List[dict]) -> Optional[str]:
    return event[0].get("stem_dir")


def _shared_stem(e: List[dict], events: List[List[dict]]) -> bool:
    """
    A chord on one stem is read as both voices only when no other event of the
    other stem direction stands at its x (then that event is the other voice),
    and only when its heads are far enough apart: notes of one voice a second
    or third apart share a stem as an ordinary chord, voices sharing a stem
    stand an octave or more apart.
    """
    d = _stem_dir(e)
    x = _x(e)
    other = "down" if d == "up" else "up"
    sp = abs(e[0]["bbox"][2] - e[0]["bbox"][0]) if e[0].get("bbox") else 6.0
    if any(
        _stem_dir(o) == other and abs(_x(o) - x) < 1.5 * sp for o in events if o is not e):
        return False
    if len(e) >= 2:
        ys = sorted(n["y"] for n in e)
        if ys[-1] - ys[0] < 2.0 * sp:
            return False
    return True


def _polyphony_by_time(events: List[List[dict]], bar_len: float, ls: float) -> Optional[List[List[List[dict]]]]:
    """
    Two voices read from timing alone (stems all one way, say): the bar opens with
    two events side by side, each next event continues the voice that is free
    first, and the voices both come out exactly one bar long. None otherwise.
    """
    evs = sorted(events, key=_x)
    clusters: List[List[List[dict]]] = []
    for e in evs:
        if clusters and abs(_x(e) - _x(clusters[-1][0])) < 2.0 * ls:
            clusters[-1].append(e)
        else:
            clusters.append([e])
    if len(clusters[0]) != 2 or any(len(c) > 2 for c in clusters):
        return None
    ends = [0.0, 0.0]
    voices: List[List[List[dict]]] = [[], []]
    for c in clusters:
        order = sorted(c, key=lambda e: -_dur(e))           # the longer event takes the earlier-free voice
        free = sorted((0, 1), key=lambda k: (ends[k], k))
        for e, k in zip(order, free):
            voices[k].append(e)
            ends[k] += _dur(e)
    if abs(ends[0] - bar_len) > 1e-6 or abs(ends[1] - bar_len) > 1e-6:
        return None
    # The voice that starts with the longer event first (the order bar readers expect)
    voices.sort(key=lambda v: -_dur(v[0]))
    return voices


def assign_voices(notes: List[dict], line_spacing: float, staff_mid_y: float,
                  bar_len: Optional[float] = None) -> List[List[List[dict]]]:
    """
    Returns a list of voices, each a list of events (an event is a list of notes,
    more than one note meaning a chord).
    """
    tol = 0.6 * line_spacing
    events = _group_events(notes, tol)
    # A unison of two voices on a stemless note is drawn as two heads side by side:
    # one event (the second head repeats the first)
    keep: List[List[dict]] = []
    for e in events:
        dup = len(e) == 1 and e[0].get("stem") is None and not e[0].get("is_rest") and any(
            len(o) == 1 and o[0].get("stem") is None and not o[0].get("is_rest")
            and abs(o[0]["y"] - e[0]["y"]) < 0.3 * line_spacing
            and 0 < e[0]["x"] - o[0]["x"] < 2.5 * line_spacing
            and o[0].get("duration_quarters") == e[0].get("duration_quarters")
            for o in keep)
        if not dup:
            keep.append(e)
    events = keep

    # Detect two-voice writing: an up-stem and a down-stem event at the same x
    ups = [e for e in events if _stem_dir(e) == "up"]
    downs = [e for e in events if _stem_dir(e) == "down"]
    two_voices = any(
        abs(min(n["x"] for n in u) - min(n["x"] for n in d)) < 1.5 * line_spacing
        # heads a second apart are set side by side: long notes of opposite stems
        or (abs(min(n["x"] for n in u) - min(n["x"] for n in d)) < 2.8 * line_spacing
            and (min(_dur(u), _dur(d)) >= 2.0 or max(_dur(u), _dur(d)) >= 3.0)
            and abs(u[0]["y"] - d[0]["y"]) < 0.8 * line_spacing)
        for u in ups for d in downs
    )
    if not two_voices:
        # A whole note (no stem) standing with a stemmed note of another pitch is
        # a second voice: notes of one chord share their stem. Only one stem
        # direction is then drawn (the whole note's voice has no stem to show).
        stemless = [e for e in events if _stem_dir(e) is None and not e[0].get("is_rest")
                    and _dur(e) >= 4.0 - 1e-6]
        stemmed = [e for e in events if _stem_dir(e) in ("up", "down")]

        def _ink_overlaps(a: List[dict], b: List[dict]) -> bool:
            ab, bb = a[0].get("bbox"), b[0].get("bbox")
            return bool(ab and bb and bb[0] < ab[2] - 0.3 and ab[0] < bb[2] - 0.3)

        two_voices = any(
            # (heads a second apart are set side by side: up to a head width and more)
            0.4 * line_spacing < abs(a[0]["y"] - b[0]["y"]) < 7.0 * line_spacing
            and (abs(_x(a) - _x(b)) < 1.5 * line_spacing
                 or _ink_overlaps(a, b)
                 or (abs(_x(a) - _x(b)) < 2.8 * line_spacing and abs(a[0]["y"] - b[0]["y"]) < 0.8 * line_spacing
                     and all(_x(a) <= _x(o) + 1e-6 for o in events)))
            for a in stemless for b in stemmed
        )
    if not two_voices and bar_len and ups and downs:
        # Stems up and stems down that each fill the bar alone (rests counted with the
        # stems-down voice) but overfill it together are two voices, whether or not
        # their heads stand at the same place
        t_up = sum(_dur(e) for e in ups if not e[0].get("is_rest"))
        t_down = sum(_dur(e) for e in downs if not e[0].get("is_rest"))
        t_rest = sum(_dur(e) for e in events if e[0].get("is_rest"))
        if (t_up + t_down + t_rest > bar_len + 1e-6 and t_up <= bar_len + 1e-6
                and t_down + t_rest <= bar_len + 1e-6 and abs(t_up - (t_down + t_rest)) < 1e-6
                and len(ups) >= 2 and len(downs) >= 2
                # a second voice starts with the first (a bar that really holds two bars
                # has its stem-up notes and its stem-down notes one after the other)
                and abs(min(_x(e) for e in ups)
                        - min(_x(e) for e in downs + [r for r in events if r[0].get("is_rest")])) < 2.5 * line_spacing):
            two_voices = True
    if not two_voices and bar_len:
        # The notes fill the bar by themselves and the rests add more than the bar
        # holds: the rests are those of a second voice (resting for the bar)
        rests = [e for e in events if e[0].get("is_rest")]
        sung = [e for e in events if not e[0].get("is_rest")]
        def span(evs):
            # Events starting together (heads of one chord) last once
            total, last_x = 0.0, None
            for e in sorted(evs, key=_x):
                if last_x is not None and abs(_x(e) - last_x) < tol:
                    continue
                total += _dur(e)
                last_x = _x(e)
            return total
        # (a rest with notes on both sides of it: one at the edge of the bar is
        # simply the next beat, whatever the bar's length turns out to be)
        if sung:
            lo_x, hi_x = min(_x(e) for e in sung), max(_x(e) for e in sung)
            rests = [r for r in rests if lo_x + tol < _x(r) < hi_x - tol]
        if rests and sung and span(sung) <= bar_len + 1e-6 and span(events) > bar_len + 1e-6 \
                and span(sung) >= bar_len - 1e-6:
            missing = bar_len - sum(_dur(e) for e in rests)
            if missing > 1e-6:
                rests = rests + [[_hidden_rest(missing, _x(rests[-1]) + 1.0)]]
            return [sung, rests]
    if not two_voices and bar_len:
        total = sum(_dur(e) for e in events)
        if total > bar_len + 1e-6:
            res = _polyphony_by_time(events, bar_len, line_spacing)
            if res:
                return res
    if not two_voices:
        return [events]

    v1: List[List[dict]] = []
    v2: List[List[dict]] = []
    pending: List[List[dict]] = []
    for e in events:
        d = _stem_dir(e)
        if d in ("up", "down") and len(e) >= 2 and _shared_stem(e, events):
            # Both voices sharing one stem: top note(s) to voice 1, bottom to voice 2
            e_sorted = sorted(e, key=lambda n: n["y"])
            half = len(e_sorted) // 2
            v1.append(e_sorted[:half])
            v2.append(e_sorted[half:])
        elif d == "up":
            v1.append(e)
        elif d == "down":
            v2.append(e)
        else:
            # Stemless (whole notes, rests): split by height; a shared unison goes to both
            if e[0].get("is_rest"):
                (v1 if e[0]["y"] < staff_mid_y else v2).append(e)
                continue
            if len(e) >= 2:
                e_sorted = sorted(e, key=lambda n: n["y"])
                v1.append(e_sorted[: len(e_sorted) // 2] or e_sorted[:1])
                v2.append(e_sorted[len(e_sorted) // 2:])
            else:
                pending.append(e)
    # A single stemless note (a whole note) has no stem to say which voice it is.
    # The voices must each fill the bar: it goes to the voice that still has room
    # for it, and only when both have room does its height decide.
    def _total(v):
        return sum(_dur(e) for e in v)
    ref_len = max(_total(v1), _total(v2))
    for e in sorted(pending, key=_x):
        d = _dur(e)
        fits1 = _total(v1) + d <= ref_len + 1e-6
        fits2 = _total(v2) + d <= ref_len + 1e-6
        if fits1 != fits2:
            (v1 if fits1 else v2).append(e)
        elif e[0]["y"] <= staff_mid_y:
            v1.append(e)
        else:
            v2.append(e)
        v1.sort(key=_x)
        v2.sort(key=_x)
    # A rest at the same x as a note of the voice it was put in belongs to the
    # other voice (rests of the lower voice are sometimes drawn high, and so on)
    def _move_clashing(src, dst):
        for e in list(src):
            if not e[0].get("is_rest"):
                continue
            if any(not o[0].get("is_rest") and abs(_x(o) - _x(e)) < tol for o in src if o is not e) \
                    and not any(abs(_x(o) - _x(e)) < tol for o in dst):
                src.remove(e)
                dst.append(e)
                dst.sort(key=_x)
    _move_clashing(v1, v2)
    _move_clashing(v2, v1)

    # A rest standing before both voices' first notes is printed once for both
    # (both voices rest). When dropping it from its voice would leave the two
    # voices with equal totals, both voices carry it.
    import copy as _copy

    def _share_rest(src: List[List[dict]], dst: List[List[dict]]) -> None:
        for e in list(src):
            if not e[0].get("is_rest"):
                continue
            if any(abs(_x(o) - _x(e)) < tol for o in dst):
                continue
            if abs((_total(src) - _dur(e)) - _total(dst)) > 1e-6:
                continue
            dst.append([dict(n) for n in e])
            dst.sort(key=_x)
            return
    _share_rest(v1, v2)
    _share_rest(v2, v1)
    if not v2:
        return [v1]
    if not v1:
        return [v2]
    # A down-stem voice that overfills the bar with stem-sharing chords is two
    # voices (divisi): the upper heads of each chord and the lone notes make one,
    # the lower heads of the chords the other, each filling the bar by itself
    if bar_len and _total(v2) > bar_len + 1e-6 and any(len(e) >= 2 for e in v2):
        top: List[List[dict]] = []
        low: List[List[dict]] = []
        for e in sorted(v2, key=_x):
            if len(e) >= 2:
                es = sorted(e, key=lambda n: n["y"])
                top.append(es[:-1])
                low.append(es[-1:])
            else:
                top.append(e)
        if abs(_total(top) - bar_len) < 1e-6 and abs(_total(low) - bar_len) < 1e-6:
            return [v1, top, low]
    return [v1, _fill_gaps(v2, v1, line_spacing), ]


def _dur(event: List[dict]) -> float:
    return max(n.get("duration_quarters", 1.0) for n in event)  # 0 for grace notes


def _x(event: List[dict]) -> float:
    return min(n["x"] for n in event)


def _fill_gaps(voice: List[List[dict]], ref: List[List[dict]], line_spacing: float) -> List[List[dict]]:
    """
    Where `voice` has no notes but `ref` does, the passage is a unison written once
    (choral two-voice staves): copy the ref events. Anything else left becomes a
    hidden rest so both voices span the same time.
    """
    # Onsets of the reference voice, by x
    ref_on = []
    t = 0.0
    for e in ref:
        ref_on.append((_x(e), t, e))
        t += _dur(e)
    ref_total = t

    def onset_at(x: float) -> Optional[float]:
        for rx, rt, _ in ref_on:
            if abs(rx - x) < 1.5 * line_spacing:
                return rt
        return None

    # Place voice events in time: aligned with a ref onset when possible, else after the previous
    placed = []
    t = 0.0
    for e in voice:
        on = onset_at(_x(e))
        start = on if on is not None and on >= t - 1e-6 else t
        placed.append((start, e))
        t = start + _dur(e)

    out: List[List[dict]] = []
    t = 0.0
    for i, (start, e) in enumerate(placed + [(ref_total, None)]):
        if start > t + 1e-6:
            gap_end = start
            # A gap the voice resumes after (or one in a voice without any
            # printed note of its own: the passage is a unison written once)
            # is filled from the reference voice. A gap after the voice's last
            # printed note is no unison: the voice stops singing there.
            last = i == len(placed)
            interior = not placed or not last
            for rx, rt, re_ in ref_on:
                if interior and rt >= t - 1e-6 and rt + _dur(re_) <= gap_end + 1e-6:
                    if rt > t + 1e-6:
                        out.append([_hidden_rest(rt - t, rx)])
                    out.append([dict(n, unison_copy=True, lyrics=[]) for n in re_])
                    t = rt + _dur(re_)
            if gap_end > t + 1e-6:
                out.append([_hidden_rest(gap_end - t, start)])
                t = gap_end
        if e is not None:
            out.append(e)
            t = start + _dur(e)
    return out


_TYPES = [(4.0, "whole", 0), (3.0, "half", 1), (2.0, "half", 0), (1.5, "quarter", 1), (1.0, "quarter", 0),
          (0.75, "eighth", 1), (0.5, "eighth", 0), (0.375, "16th", 1), (0.25, "16th", 0), (0.125, "32nd", 0)]


def _hidden_rest(dur: float, x: float) -> dict:
    ntype, dots = "quarter", 0
    for d, t_, dt in _TYPES:
        if abs(d - dur) < 1e-6:
            ntype, dots = t_, dt
            break
    return {"is_rest": True, "hidden": True, "x": x, "y": 0.0,
            "duration_quarters": dur, "type": ntype, "dot_count": dots, "lyrics": []}
