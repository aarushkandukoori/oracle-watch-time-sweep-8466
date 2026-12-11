"""Toy oracle for the shortest watched region in temporal grounding.

This is a toy illustration on synthetic data. It is inspired by Asgarov et al.,
"CAPTURE: Minimizing Watch Time for Reliable Temporal Video Grounding"
(arXiv:2611.38466), but it is not the paper's code or method. Here the
distribution of the true moment is KNOWN, so the code can compute the exact
minimum watch time for a target success probability. No grounding model and
no calibration step are involved.

Toy definitions (all choices are the toy's own):
  * The video is n cells of 1 second each. A moment is a span [s, e) of cells.
  * A watched region is a list of pieces [a, b) with at least one unwatched
    cell between neighbouring pieces.
  * A clip must be continuous footage inside one piece. For a piece P and a
    moment G, the best clip is P intersect G, with tIoU |P n G| / |G|.
    So the region succeeds when some piece covers at least tau of G.
  * For tau >= 0.5, two separated pieces can never both succeed on the same
    moment (the gap cell would sit inside G, so the two overlaps add up to
    less than |G|). So piece success probabilities add up, and a small
    dynamic program over cells is exact.
"""

import math

EPS = 1e-9


def make_span_dist(n, modes, min_len=3, max_len=16):
    """Build a synthetic distribution over spans [s, e) inside n cells.

    modes is a list of (weight, center, length, center_sd, length_sd).
    Each span gets weight from a mixture of Gaussians in (center, length).
    Returns a list of (s, e, prob) with probs summing to 1.
    """
    raw = []
    for s in range(n):
        for e in range(s + min_len, min(n, s + max_len) + 1):
            c = 0.5 * (s + e)
            ln = e - s
            w = 0.0
            for wt, cm, lm, sc, sl in modes:
                w += wt * math.exp(-0.5 * ((c - cm) / sc) ** 2
                                   - 0.5 * ((ln - lm) / sl) ** 2)
            raw.append((s, e, w))
    top = max(w for _, _, w in raw)
    kept = [(s, e, w) for s, e, w in raw if w > 1e-12 * top]
    z = sum(w for _, _, w in kept)
    return [(s, e, w / z) for s, e, w in kept]


def covers(a, b, s, e, tau):
    """True when piece [a, b) holds a clip with tIoU >= tau for moment [s, e)."""
    lo = a if a > s else s
    hi = b if b < e else e
    return hi - lo + EPS >= tau * (e - s)


def piece_table(n, spans, tau):
    """table[a][b] = probability that the single piece [a, b) succeeds."""
    need = [(s, e, p, tau * (e - s) - EPS) for s, e, p in spans]
    table = [[0.0] * (n + 1) for _ in range(n + 1)]
    for a in range(n):
        row = table[a]
        for b in range(a + 1, n + 1):
            tot = 0.0
            for s, e, p, nd in need:
                lo = a if a > s else s
                hi = b if b < e else e
                if hi - lo >= nd:
                    tot += p
            row[b] = tot
    return table


def _rebuild(arg, n, length):
    """Walk the stored choices back into a list of pieces."""
    pieces = []
    b = n
    while b > 0:
        a = arg[b][length]
        if a is None:
            b -= 1
        else:
            pieces.append((a, b))
            length -= b - a
            b = a - 1 if a >= 1 else 0
    return pieces[::-1]


def shortest_region(n, table, target):
    """Exact shortest region (any number of pieces) with success >= target.

    best[b][L] is the largest success probability using cells before b with
    total watched length at most L. A new piece [a, b) must leave cell a - 1
    unwatched, so it builds on best[a - 1]. This is valid because piece
    successes add up for tau >= 0.5 in this toy.
    Returns (length in cells, success probability, pieces).
    """
    best = [[0.0] * (n + 1) for _ in range(n + 1)]
    arg = [[None] * (n + 1) for _ in range(n + 1)]
    for b in range(1, n + 1):
        for L in range(n + 1):
            v = best[b - 1][L]
            ch = None
            for a in range(max(0, b - L), b):
                prev = best[a - 1][L - (b - a)] if a >= 1 else 0.0
                cand = table[a][b] + prev
                if cand > v + 1e-15:
                    v = cand
                    ch = a
            best[b][L] = v
            arg[b][L] = ch
    for L in range(n + 1):
        if best[n][L] >= target - EPS:
            pieces = _rebuild(arg, n, L)
            length = sum(b - a for a, b in pieces)
            return length, best[n][L], pieces
    raise ValueError("target not reachable")


def shortest_single_piece(n, table, target):
    """Shortest single continuous piece with success >= target."""
    for length in range(1, n + 1):
        for a in range(n - length + 1):
            if table[a][a + length] >= target - EPS:
                return length, (a, a + length)
    raise ValueError("target not reachable")


def region_success_exact(spans, pieces, tau):
    """Direct success probability of a region, with no additivity shortcut."""
    tot = 0.0
    for s, e, p in spans:
        if any(covers(a, b, s, e, tau) for a, b in pieces):
            tot += p
    return tot


def region_success_mc(spans, pieces, tau, rng, n_samples):
    """Monte Carlo success rate: draw true moments and check the region."""
    cum = []
    acc = 0.0
    for _, _, p in spans:
        acc += p
        cum.append(acc)
    idx = rng.choices(range(len(spans)), cum_weights=cum, k=n_samples)
    hits = 0
    for i in idx:
        s, e, _ = spans[i]
        if any(covers(a, b, s, e, tau) for a, b in pieces):
            hits += 1
    return hits / n_samples


def cell_cover_prob(n, spans):
    """Probability that each cell lies inside the true moment."""
    prob = [0.0] * n
    for s, e, p in spans:
        for c in range(s, e):
            prob[c] += p
    return prob
