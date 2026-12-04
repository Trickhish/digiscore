"""
Rhythmic duration and beam analysis.
"""

from typing import Dict, List, Optional, Tuple

from digiscore.vector.stems import Beam, Stem, count_beams_on_stem, find_stem_for_note

BLACK_DURATIONS = {
    0: ("quarter", 1.0),
    1: ("eighth", 0.5),
    2: ("16th", 0.25),
    3: ("32nd", 0.125),
    4: ("64th", 0.0625),
}

FLAG_LEVELS = {"8th": 1, "16th": 2, "32nd": 3, "64th": 4}


def _stem_owned_by_neighbour(n: dict, st: "Stem", notes: List[dict], stems: List["Stem"],
                             line_spacing: float) -> bool:
    """
    A neighbour head printed a space to the right at this head's own pitch,
    whose own stem is this one, owns it: the two voices' heads of a split
    unison are offset (the black quarter a little left, the white half a
    little right) and the second voice's down stem starts at its own left
    edge - inside the first head's font box, which is much wider than its
    ink. This head must not steal that stem.
    """
    if st is None or abs(n["x"] - st.x) <= 0.6 * line_spacing:
        return False  # this head itself stands at the stem
    for m in notes:
        if m is n or m.get("is_rest") or not m.get("bbox"):
            continue
        # A chord mate shares this head's x; a second sits half a space off
        # in pitch; neither is a split unison
        if m["x"] <= n["x"] or abs(m["y"] - n["y"]) > 0.4 * line_spacing:
            continue
        if abs(m["x"] - st.x) > 0.4 * line_spacing:
            continue
        if find_stem_for_note(m, stems, line_spacing) is st:
            return True
    return False


def _flag_levels_on_stem(stem: Stem, flags: List[dict], line_spacing: float) -> int:
    """Flags are drawn with their origin on the stem's free end."""
    best = 0
    for f in flags:
        if abs(f["x"] - stem.x) > 0.6 * line_spacing:
            continue
        if not (stem.y0 - line_spacing <= f["y"] <= stem.y1 + line_spacing):
            continue
        for key, lvl in FLAG_LEVELS.items():
            if key in f["name"]:
                best = max(best, lvl)
    return best


def resolve_note_durations(
    notes: List[dict],
    stems: List[Stem],
    beams: List[Beam],
    flags: List[dict],
    dots: List[dict],
    line_spacing: float = 5.0,
) -> None:
    """
    Computes note duration (in quarter divisions), note type (quarter, eighth, etc.),
    dots, and beam states in-place.
    """
    # A head drawn twice at one spot is a unison of two voices: the second copy
    # takes the other stem when there is one
    taken: dict = {}

    # Heads printed at one x form a chord on one stem: the stem runs through every
    # head of the chord (from the lowest head up past the highest). Per-head best
    # choices can each grab a neighbouring voice's stem instead (a second's stem
    # starts inside the chord's ink), so heads that disagree are resolved jointly.
    by_x: Dict[float, List[dict]] = {}
    for n in notes:
        if not n.get("is_rest") and n.get("bbox") and n.get("x") is not None:
            by_x.setdefault(round(n["x"], 1), []).append(n)
    joint: Dict[Tuple[str, float, float], Stem] = {}
    for group in by_x.values():
        if len(group) < 2 or len({round(n["y"], 1) for n in group}) < 2:
            continue  # a head drawn twice at one spot: the unison logic below
        ys = [n["y"] for n in group]
        top, bot = min(ys), max(ys)
        for s in stems:
            if not all(n["bbox"][0] - 0.9 <= s.x <= n["bbox"][2] + 0.9 for n in group):
                continue
            # A chord stem stands at its outermost head and extends at least a
            # space past the other: up from the lowest head, down from the highest
            if abs(s.y1 - bot) <= 0.75 * line_spacing and s.y0 <= top - 1.0 * line_spacing:
                pass
            elif abs(s.y0 - top) <= 0.75 * line_spacing and s.y1 >= bot + 1.0 * line_spacing:
                pass
            else:
                continue
            for n in group:
                joint[(n.get("glyph_name", ""), round(n["x"], 1), round(n["y"], 1))] = s
            break

    def stem_for(n):
        key = (n.get("glyph_name"), round(n["x"], 1), round(n["y"], 1))
        if key in joint:
            return joint[key]
        used = taken.get(key)
        if used is not None:
            others = [s for s in stems if s is not used]
            st = find_stem_for_note(n, others, line_spacing)
            if st is not None and (st.y0 + st.y1 < 2 * n["y"]) != (used.y0 + used.y1 < 2 * n["y"]):
                return st
            return used
        st = find_stem_for_note(n, stems, line_spacing)
        if st is not None and _stem_owned_by_neighbour(n, st, notes, stems, line_spacing):
            other = find_stem_for_note(n, [s for s in stems if s is not st], line_spacing)
            if other is not None:
                st = other
        if st is not None:
            taken[key] = st
        return st

    def _near(d, m):
        mb = m.get("bbox")
        mr = mb[2] if mb else m["x"] + line_spacing
        return 0 < d["x"] - mr < 2.2 * line_spacing and -0.8 * line_spacing < m["y"] - d["y"] < 0.8 * line_spacing

    # Which head each dot belongs to. Two voices in unison are drawn as two
    # heads side by side: one printed dot then serves them once, and belongs
    # to the nearer head (a second voice dotted as well would print its own)
    owner: dict = {}
    for d in dots:
        cands = [m for m in notes if _near(d, m)]
        if not cands:
            continue
        if any(m.get("is_rest") for m in cands) and any(not m.get("is_rest") for m in cands):
            # A rest sharing its place with a note leaves the dot to the note
            cands = [m for m in cands if not m.get("is_rest")]
        if len(cands) > 1:
            same_y = [m for m in cands if abs(m["y"] - cands[0]["y"]) < 0.5 * line_spacing]
            rights = [round((m.get("bbox") or (0, 0, 0, m["x"] + line_spacing))[2], 1) for m in cands]
            # Two heads side by side at one pitch (a split unison) share one
            # printed dot: it belongs to the nearer head. Heads drawn twice at
            # the same spot (both voices' copy of a unison) keep it each.
            if len(same_y) == len(cands) and max(rights) - min(rights) > 0.5:
                cands = [min(cands, key=lambda m: d["x"] - (m["bbox"][2] if m.get("bbox") else m["x"] + line_spacing))]
        owner[id(d)] = cands

    for n in notes:
        # Check if rest
        is_rest = n.get("is_rest", False)
        glyph_name = n.get("glyph_name", "")

        if is_rest:
            if "Breve" in glyph_name or "DoubleWhole" in glyph_name:
                n["type"] = "breve"
                n["duration_quarters"] = 8.0
            elif "Whole" in glyph_name or "Measure" in glyph_name:
                n["type"] = "whole"
                n["duration_quarters"] = 4.0
            elif "Half" in glyph_name:
                n["type"] = "half"
                n["duration_quarters"] = 2.0
            elif "Quarter" in glyph_name:
                n["type"] = "quarter"
                n["duration_quarters"] = 1.0
            elif "8th" in glyph_name or "Eighth" in glyph_name:
                n["type"] = "eighth"
                n["duration_quarters"] = 0.5
            elif "16th" in glyph_name:
                n["type"] = "16th"
                n["duration_quarters"] = 0.25
            elif "32nd" in glyph_name:
                n["type"] = "32nd"
                n["duration_quarters"] = 0.125
            else:
                n["type"] = "quarter"
                n["duration_quarters"] = 1.0
        else:
            # Notehead
            if "DoubleWhole" in glyph_name:
                n["type"] = "breve"
                n["duration_quarters"] = 8.0
            elif "Whole" in glyph_name:
                n["type"] = "whole"
                n["duration_quarters"] = 4.0
            elif "Half" in glyph_name:
                n["type"] = "half"
                n["duration_quarters"] = 2.0
                stem = stem_for(n)
                n["stem"] = stem
                if stem is not None:
                    n["stem_dir"] = "up" if (stem.y0 + stem.y1) / 2 < n["y"] else "down"
            else:
                # Black notehead: the number of beams or flags on its own stem gives the value
                levels = 0
                stem = stem_for(n)
                n["stem"] = stem
                if stem is not None:
                    n["stem_dir"] = "up" if (stem.y0 + stem.y1) / 2 < n["y"] else "down"
                    levels = count_beams_on_stem(stem, beams, line_spacing)
                    if levels == 0:
                        levels = _flag_levels_on_stem(stem, flags, line_spacing)
                n["beam_levels"] = levels
                n["type"], n["duration_quarters"] = BLACK_DURATIONS[min(levels, 4)]

    # A chord's stem runs through every head of the chord: its direction is the
    # stem's own (an up stem stands at the lowest head and rises past the top
    # one, a down stem at the highest head and falls past the bottom one), not
    # the relation of its midpoint to each head it happens to pass through. A
    # head in the middle of a chord stem otherwise takes an arbitrary
    # direction and the chord is scattered over both voices.
    by_stem: Dict[int, List[dict]] = {}
    for n in notes:
        if not n.get("is_rest") and n.get("stem") is not None:
            by_stem.setdefault(id(n["stem"]), []).append(n)
    for group in by_stem.values():
        if len(group) < 2 or len({round(n["y"], 1) for n in group}) < 2:
            continue  # a unison: the heads agree anyway
        stem = group[0]["stem"]
        top, bot = min(n["y"] for n in group), max(n["y"] for n in group)
        if abs(stem.y0 - top) <= 0.75 * line_spacing and stem.y1 >= bot + 1.0 * line_spacing:
            d = "down"
        elif abs(stem.y1 - bot) <= 0.75 * line_spacing and stem.y0 <= top - 1.0 * line_spacing:
            d = "up"
        else:
            continue
        for n in group:
            n["stem_dir"] = d

    # One printed head carrying two stems, one up and one down, is a unison of
    # two voices sharing the head (a two-voice staff): both sing it, so the
    # head is duplicated and the copy takes the other stem
    used: set = {id(s) for s in list(taken.values()) + list(joint.values())}
    tol_x = max(0.9, 0.2 * line_spacing)
    dupes: List[dict] = []
    for n in notes:
        st = n.get("stem")
        if n.get("is_rest") or st is None:
            continue
        bbox = n.get("bbox")
        if not bbox:
            continue
        up = (st.y0 + st.y1) / 2 < n["y"]
        cx = (bbox[0] + bbox[2]) / 2.0
        for s in stems:
            if id(s) in used:
                continue
            if not (bbox[0] - tol_x <= s.x <= bbox[2] + tol_x):
                continue
            if min(abs(n["y"] - s.y0), abs(n["y"] - s.y1)) > 0.75 * line_spacing:
                continue
            if s.y1 - s.y0 < 1.0 * line_spacing:
                continue
            # Up stems attach at the head's right edge, down stems at its left
            s_up = (s.y0 + s.y1) / 2 < n["y"]
            if s_up == up or (s.x > cx) != s_up:
                continue
            # The stem must serve this head alone: another head in reach of it
            # would own it
            others = [
                m for m in notes
                if m is not n and not m.get("is_rest") and m.get("bbox")
                and m.get("bbox")[0] - tol_x <= s.x <= m.get("bbox")[2] + tol_x
                and min(abs(m["y"] - s.y0), abs(m["y"] - s.y1)) <= 0.75 * line_spacing
            ]
            if others:
                continue
            used.add(id(s))
            copy = dict(n)
            copy["stem"] = s
            copy["stem_dir"] = "up" if s_up else "down"
            if n["type"] not in ("half", "whole", "breve"):
                levels = count_beams_on_stem(s, beams, line_spacing)
                if levels == 0:
                    levels = _flag_levels_on_stem(s, flags, line_spacing)
                copy["beam_levels"] = levels
                copy["type"], copy["duration_quarters"] = BLACK_DURATIONS[min(levels, 4)]
            dupes.append(copy)
            break
    notes.extend(dupes)

    for n in notes:
        dot_count = sum(1 for d in dots if n in owner.get(id(d), ()))
        dot_count = min(dot_count, 2)
        n["dot_count"] = dot_count
        if dot_count == 1:
            n["duration_quarters"] *= 1.5
        elif dot_count == 2:
            n["duration_quarters"] *= 1.75
