"""File-local optimal speaker assignment with continuous-time scoring."""
from collections import Counter, defaultdict


def support(spans, gap=0.0):
    merged = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1] + gap:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def merge_turns(turns, gap=0.0):
    by_label = defaultdict(list)
    for start, end, label in turns:
        by_label[label].append((start, end))
    return sorted((a, b, label) for label, spans in by_label.items()
                  for a, b in support(spans, gap))


def assignment_sum(matrix):
    """Hungarian assignment, maximizing a rectangular nonnegative weight matrix."""
    if not matrix or not matrix[0]:
        return 0.0
    if len(matrix) > len(matrix[0]):
        matrix = list(zip(*matrix))
    m, n = len(matrix), len(matrix[0])
    u, v, matched, previous = [0.] * (m + 1), [0.] * (n + 1), [0] * (n + 1), [0] * (n + 1)
    for row in range(1, m + 1):
        matched[0] = row
        column = 0
        best = [float("inf")] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[column] = True
            active = matched[column]
            delta, next_column = float("inf"), 0
            for j in range(1, n + 1):
                if used[j]:
                    continue
                cost = -matrix[active - 1][j - 1] - u[active] - v[j]
                if cost < best[j]:
                    best[j], previous[j] = cost, column
                if best[j] < delta:
                    delta, next_column = best[j], j
            for j in range(n + 1):
                if used[j]:
                    u[matched[j]] += delta
                    v[j] -= delta
                else:
                    best[j] -= delta
            column = next_column
            if matched[column] == 0:
                break
        while column:
            predecessor = previous[column]
            matched[column] = matched[predecessor]
            column = predecessor
    return sum(matrix[row - 1][j - 1] for j, row in enumerate(matched) if j and row)


def score(reference, hypothesis, uem, skip_overlap=False):
    events = defaultdict(list)
    for side, turns in enumerate((merge_turns(reference), merge_turns(hypothesis),
                                  [(a, b, "") for a, b in support(uem)])):
        for start, end, label in turns:
            events[start].append((side, label, True))
            events[end].append((side, label, False))
    active = [set(), set(), set()]
    ref, hyp, joint = Counter(), Counter(), Counter()
    miss = false_alarm = possible_match = overlap_seconds = scored_seconds = 0.0
    points = sorted(events)
    for start, end in zip(points, points[1:]):
        for side, label, begins in events[start]:
            (active[side].add if begins else active[side].remove)(label)
        r, h, inside = active
        if not inside:
            continue
        delta = end - start
        if len(r) > 1:
            overlap_seconds += delta
            if skip_overlap:
                continue
        scored_seconds += delta
        miss += delta * max(0, len(r) - len(h))
        false_alarm += delta * max(0, len(h) - len(r))
        possible_match += delta * min(len(r), len(h))
        for a in r:
            ref[a] += delta
            for b in h:
                joint[a, b] += delta
        for b in h:
            hyp[b] += delta
    refs, hyps = sorted(ref), sorted(hyp)
    correct = assignment_sum([[joint[a, b] for b in hyps] for a in refs])
    similarity = assignment_sum([
        [joint[a, b] / (ref[a] + hyp[b] - joint[a, b]) for b in hyps] for a in refs
    ])
    return dict(miss_s=miss, false_alarm_s=false_alarm,
                confusion_s=max(0.0, possible_match - correct),
                reference_speaker_s=sum(ref.values()), jer_error_sum=max(0.0, len(refs) - similarity),
                ref_count=len(refs), hyp_count=len(hyps), reference_overlap_s=overlap_seconds,
                scored_s=scored_seconds)


def summarize(scores):
    totals = {key: sum(row[key] for row in scores) for key in (
        "miss_s", "false_alarm_s", "confusion_s", "reference_speaker_s",
        "jer_error_sum", "ref_count", "reference_overlap_s", "scored_s")}
    error = sum(totals[key] for key in ("miss_s", "false_alarm_s", "confusion_s"))
    return {**totals,
            "der_pct": 100 * error / totals["reference_speaker_s"] if totals["reference_speaker_s"] else None,
            "jer_pct": 100 * totals["jer_error_sum"] / totals["ref_count"] if totals["ref_count"] else None}
