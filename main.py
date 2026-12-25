import sys

sys.setrecursionlimit(10000)


def solve_one(U, masks_in):
    full = (1 << U) - 1
    masks = list({m for m in masks_in if m})
    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1
    if full in masks:
        return 1

    # Drop dominated sets: a set contained in another is never needed.
    masks.sort(key=lambda m: -m.bit_count())
    kept = []
    for m in masks:
        for k in kept:
            if m & ~k == 0:
                break
        else:
            kept.append(m)
    masks = kept

    elem_sets = [[] for _ in range(U)]
    for i, m in enumerate(masks):
        mm = m
        while mm:
            b = mm & -mm
            elem_sets[b.bit_length() - 1].append(i)
            mm ^= b

    # Split into connected components (elements linked by sharing a set);
    # independent components can be solved separately and summed.
    comp_of = [-1] * U
    comps = []
    for e in range(U):
        if comp_of[e] != -1:
            continue
        cid = len(comps)
        stack = [e]
        comp_of[e] = cid
        elems = []
        set_ids = set()
        while stack:
            x = stack.pop()
            elems.append(x)
            for si in elem_sets[x]:
                if si not in set_ids:
                    set_ids.add(si)
                    mm = masks[si]
                    while mm:
                        b = mm & -mm
                        y = b.bit_length() - 1
                        if comp_of[y] == -1:
                            comp_of[y] = cid
                            stack.append(y)
                        mm ^= b
        comps.append((elems, set_ids))
    if len(comps) > 1:
        total = 0
        for elems, set_ids in comps:
            remap = {e: i for i, e in enumerate(elems)}
            sub_masks = []
            for si in set_ids:
                nm = 0
                mm = masks[si]
                while mm:
                    b = mm & -mm
                    nm |= 1 << remap[b.bit_length() - 1]
                    mm ^= b
                sub_masks.append(nm)
            r = solve_one(len(elems), sub_masks)
            if r < 0:
                return -1
            total += r
        return total

    # Drop implied elements: if every set covering f also covers e
    # (cover[f] subset of cover[e]), covering f automatically covers e,
    # so e need not be tracked. For equal cover sets keep one element.
    cover = [0] * U
    for e in range(U):
        c = 0
        for si in elem_sets[e]:
            c |= 1 << si
        cover[e] = c
    keep_elems = []
    for e in range(U):
        redundant = False
        for f in range(U):
            if f != e and cover[f] & ~cover[e] == 0 and (cover[f] != cover[e] or f < e):
                redundant = True
                break
        if not redundant:
            keep_elems.append(e)
    if len(keep_elems) < U:
        remap = {e: i for i, e in enumerate(keep_elems)}
        sub_masks = []
        for m in masks:
            nm = 0
            mm = m
            while mm:
                b = mm & -mm
                e = b.bit_length() - 1
                if e in remap:
                    nm |= 1 << remap[e]
                mm ^= b
            sub_masks.append(nm)
        return solve_one(len(keep_elems), sub_masks)

    # conflict[e] = union of sets containing e: elements that one set can
    # cover together with e. A packing of pairwise non-co-coverable
    # elements is a lower bound on the number of sets still needed.
    conflict = [0] * U
    for e in range(U):
        c = 0
        for si in elem_sets[e]:
            c |= masks[si]
        conflict[e] = c
    max_size = max(m.bit_count() for m in masks)

    # Branch on the uncovered element contained in the fewest sets
    # (static degree order; first uncovered in this order is that element).
    deg_order = sorted(range(U), key=lambda e: len(elem_sets[e]))
    deg_cands = tuple(
        (1 << e, tuple(sorted((masks[si] for si in elem_sets[e]),
                               key=lambda m: -m.bit_count())))
        for e in deg_order
    )
    pack_order = tuple(
        (1 << e, conflict[e])
        for e in sorted(range(U), key=lambda e: conflict[e].bit_count())
    )

    def packing_lb(uncovered, limit):
        cnt = 0
        temp = uncovered
        for bit, conf in pack_order:
            if temp & bit:
                cnt += 1
                if cnt >= limit:
                    return cnt
                temp &= ~conf
                if not temp:
                    break
        return cnt

    def greedy(uncovered, rng=None):
        cnt = 0
        while uncovered:
            best_m = 0
            best_score = -1.0
            for m in masks:
                cov = (m & uncovered).bit_count()
                if cov:
                    score = cov * (0.7 + 0.6 * rng.random()) if rng else cov
                    if score > best_score:
                        best_score = score
                        best_m = m
            uncovered &= ~best_m
            cnt += 1
        return cnt

    best = greedy(full)
    root_lb = packing_lb(full, best)
    if root_lb >= best:
        return best
    # Randomized greedy only when the gap is large enough to matter.
    if best - root_lb >= 2:
        import random
        rng = random.Random(12345 + U * 131 + len(masks))
        for _ in range(40):
            g = greedy(full, rng)
            if g < best:
                best = g
                if best <= root_lb:
                    return best

    memo = {}

    def dfs(uncovered, depth,
            deg_cands=deg_cands, pack_order=pack_order, memo=memo,
            max_size=max_size):
        nonlocal best
        if not uncovered:
            if depth < best:
                best = depth
            return
        if depth + (uncovered.bit_count() + max_size - 1) // max_size >= best:
            return
        prev = memo.get(uncovered)
        if prev is not None and prev <= depth:
            return
        memo[uncovered] = depth
        # Packing lower bound, with early exit once it reaches the limit.
        limit = best - depth
        cnt = 0
        temp = uncovered
        for bit, conf in pack_order:
            if temp & bit:
                cnt += 1
                if cnt >= limit:
                    return
                temp &= ~conf
                if not temp:
                    break
        for bit, cands in deg_cands:
            if uncovered & bit:
                break
        branches = []
        for m in cands:
            em = m & uncovered
            for bem in branches:
                if em & ~bem == 0:
                    break
            else:
                branches.append(em)
                dfs(uncovered & ~m, depth + 1)

    dfs(full, 0)
    return best


def main():
    data = list(map(int, sys.stdin.buffer.read().split()))
    if not data:
        return
    t = data[0]
    idx = 1
    n = len(data)
    out = []
    for _ in range(t):
        if idx + 1 >= n:
            break
        U = data[idx]
        M = data[idx + 1]
        idx += 2
        masks = []
        for _ in range(M):
            k = data[idx]
            idx += 1
            m = 0
            for _ in range(k):
                m |= 1 << data[idx]
                idx += 1
            masks.append(m)
        out.append(str(solve_one(U, masks)))
    sys.stdout.write("\n".join(out))


if __name__ == "__main__":
    main()
