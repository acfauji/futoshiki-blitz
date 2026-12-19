"""Futoshiki Blitz: fastest solver for N x N Latin squares with inequality clues.

Reads a batch of puzzles from /input/<id>.in and writes the solved grids to
/output/<id>.out (MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR when the grader runs
outside a container). Standard library only, deterministic.

Solver: bitmask domains, dirty-row/column propagation, bit-parallel hidden
singles, inequality bounds carried through empty cells, MRV branching with a
degree tie-break and least-constraining-value ordering.
"""

import os


MAXV = [m.bit_length() - 1 for m in range(256)]
BITS = [1 << k for k in range(9)]
MINV = [(m & -m).bit_length() - 1 for m in range(256)]


def _propagate(n, cand, pairs, full, dirty_r, dirty_c):
    """Propagate every constraint to a fixpoint. False on a contradiction."""
    sufbuf = [0] * n
    while True:
        # Rows: drop values already placed in the row, find hidden singles.
        while dirty_r:
            lb = dirty_r & -dirty_r
            dirty_r ^= lb
            r = lb.bit_length() - 1
            base = r * n
            used = 0
            for c in range(n):
                m = cand[base + c]
                if m & (m - 1) == 0:
                    if used & m:
                        return False
                    used |= m
            if used:
                for c in range(n):
                    i = base + c
                    m = cand[i]
                    if m & (m - 1):
                        nm = m & ~used
                        if nm != m:
                            if not nm:
                                return False
                            cand[i] = nm
                            dirty_r |= lb
                            dirty_c |= BITS[c]
                if used.bit_count() == n:
                    continue
            pre = 0
            for c in range(n):
                m = cand[base + c]
                sufbuf[c] = pre
                pre |= m
            if pre != full:
                return False
            suf = 0
            for c in range(n - 1, -1, -1):
                m = cand[base + c]
                hs = m & ~(sufbuf[c] | suf)
                if hs:
                    if hs & (hs - 1):
                        return False
                    if m != hs:
                        cand[base + c] = hs
                        dirty_r |= lb
                        dirty_c |= BITS[c]
                suf |= m
        # Columns: the same two rules.
        while dirty_c:
            lb = dirty_c & -dirty_c
            dirty_c ^= lb
            c = lb.bit_length() - 1
            used = 0
            for r in range(n):
                m = cand[r * n + c]
                if m & (m - 1) == 0:
                    if used & m:
                        return False
                    used |= m
            if used:
                for r in range(n):
                    i = r * n + c
                    m = cand[i]
                    if m & (m - 1):
                        nm = m & ~used
                        if nm != m:
                            if not nm:
                                return False
                            cand[i] = nm
                            dirty_c |= lb
                            dirty_r |= BITS[r]
                if used.bit_count() == n:
                    continue
            pre = 0
            for r in range(n):
                m = cand[r * n + c]
                sufbuf[r] = pre
                pre |= m
            if pre != full:
                return False
            suf = 0
            for r in range(n - 1, -1, -1):
                i = r * n + c
                m = cand[i]
                hs = m & ~(sufbuf[r] | suf)
                if hs:
                    if hs & (hs - 1):
                        return False
                    if m != hs:
                        cand[i] = hs
                        dirty_c |= lb
                        dirty_r |= 1 << r
                suf |= m
        # Inequalities: grid[a] < grid[b] trims a above b's largest value and
        # b below a's smallest value.
        changed = False
        for a, b in pairs:
            ma = cand[a]
            mb = cand[b]
            hi = MAXV[mb]
            nm = ma & ((1 << hi) - 1)
            if nm != ma:
                if not nm:
                    return False
                cand[a] = ma = nm
                dirty_r |= 1 << (a // n)
                dirty_c |= 1 << (a % n)
                changed = True
            lo = MINV[ma]
            nm = mb & ~((1 << (lo + 1)) - 1)
            if nm != mb:
                if not nm:
                    return False
                cand[b] = nm
                dirty_r |= 1 << (b // n)
                dirty_c |= 1 << (b % n)
                changed = True
        if not changed and not dirty_r and not dirty_c:
            return True


def _search(n, cand, pairs, full, adj, dirty_r, dirty_c):
    """Depth-first search: propagate, branch on the most constrained cell."""
    if not _propagate(n, cand, pairs, full, dirty_r, dirty_c):
        return None
    best_cnt = n + 1
    for i in range(n * n):
        m = cand[i]
        cnt = m.bit_count()
        if 1 < cnt < best_cnt:
            best_cnt = cnt
            if cnt == 2:
                break
    if best_cnt == n + 1:
        return cand
    best = -1
    best_deg = -1
    best_mask = 0
    for i in range(n * n):
        m = cand[i]
        if m.bit_count() == best_cnt:
            r, c = divmod(i, n)
            deg = 0
            for j in range(r * n, r * n + n):
                deg += cand[j] > 1
            for j in range(c, n * n, n):
                deg += cand[j] > 1
            if deg > best_deg:
                best_deg = deg
                best = i
                best_mask = m
    r, c = divmod(best, n)
    vals = []
    m = best_mask
    while m:
        bit = m & -m
        m ^= bit
        cost = 0
        for j in range(r * n, r * n + n):
            cost += cand[j] & bit != 0
        for j in range(c, n * n, n):
            cost += cand[j] & bit != 0
        for j in adj[best]:
            cost += cand[j] & bit != 0
        vals.append((cost, bit))
    if len(vals) > 1:
        vals.sort()
    for _, bit in vals:
        nxt = cand[:]
        nxt[best] = bit
        res = _search(n, nxt, pairs, full, adj, 1 << (best // n), 1 << (best % n))
        if res is not None:
            return res
    return None


def _solve_puzzle(n, cand, pairs):
    adj = [[] for _ in range(n * n)]
    for a, b in pairs:
        adj[a].append(b)
        adj[b].append(a)
    rr = (1 << n) - 1
    return _search(n, cand, pairs, rr, adj, rr, rr)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = sorted(x for x in os.listdir(in_dir) if x.endswith(".in"))[0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        nums = list(map(int, fh.read().split()))
    pos = 0
    t = nums[pos]
    pos += 1
    chunks = []
    for _ in range(t):
        n = nums[pos]
        k = nums[pos + 1]
        pos += 2
        cand = [0] * (n * n)
        for i in range(n * n):
            v = nums[pos + i]
            cand[i] = ((1 << n) - 1) if v == 0 else (1 << (v - 1))
        pos += n * n
        pairs = []
        for _ in range(k):
            r1 = nums[pos]
            c1 = nums[pos + 1]
            r2 = nums[pos + 2]
            c2 = nums[pos + 3]
            pos += 4
            pairs.append((r1 * n + c1, r2 * n + c2))
        sol = _solve_puzzle(n, cand, pairs)
        lines = []
        for r in range(n):
            lines.append(" ".join(str(sol[r * n + c].bit_length()) for c in range(n)))
        chunks.append("\n".join(lines))
    with open(os.path.join(out_dir, name[:-3] + ".out"), "wb") as fh:
        fh.write(("\n".join(chunks) + "\n").encode())


if __name__ == "__main__":
    main()
