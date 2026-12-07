"""Generalisation test: different rules (B/S), different scene, different horizon T.
Preservation is judged relative to the standard observer's own individuals (no hand labels):
same number of individuals, no individual born in empty space, no merging of two standard ones.
Prediction: preserve  <=>  every elementary touch is below the rule's vacuum-creation threshold
(the smallest 2x2 pattern that, placed in empty space, leaves a change after T steps).
"""
import numpy as np, itertools, json, sys, time
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix

N = 32; n = N * N; NB = (N // 2) ** 2

def make_step(B, S):
    B = np.array(sorted(B)); S = np.array(sorted(S))
    def step(X):
        s = sum(np.roll(np.roll(X, i, -2), j, -1) for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) != (0, 0))
        born = np.isin(s, B) & (X == 0)
        surv = np.isin(s, S) & (X == 1)
        return (born | surv).astype(np.uint8)
    return step

def scene(name):
    x = np.zeros((N, N), np.uint8)
    if name == "A":
        cells = [(1, 2), (2, 3), (3, 1), (3, 2), (3, 3), (1, 21), (2, 20), (3, 20), (3, 21), (3, 22),
                 (21, 5), (21, 6), (22, 5), (22, 6), (22, 21), (22, 22), (22, 23),
                 (12, 13), (12, 14), (13, 12), (13, 15), (14, 13), (14, 14)]
    else:  # scene B: LWSS, toad, boat, pond, glider (other positions / alignments)
        cells = [(5, 4), (5, 7), (6, 8), (7, 4), (7, 8), (8, 5), (8, 6), (8, 7), (8, 8),      # LWSS
                 (6, 22), (6, 23), (6, 24), (7, 21), (7, 22), (7, 23),                         # toad
                 (18, 9), (18, 10), (19, 9), (19, 11), (20, 10),                               # boat
                 (19, 20), (19, 21), (20, 19), (20, 22), (21, 19), (21, 22), (22, 20), (22, 21),  # pond
                 (26, 26), (27, 27), (28, 25), (28, 26), (28, 27)]                             # glider
    for r, c in cells:
        x[r, c] = 1
    return x

blocks = np.array([[br * N + bc, br * N + bc + 1, (br + 1) * N + bc, (br + 1) * N + bc + 1]
                   for br in range(0, N, 2) for bc in range(0, N, 2)])
patterns = [np.array([(p >> k) & 1 for k in range(4)], np.uint8) for p in range(1, 16)]

def gf2_inv4(M):
    aug = np.concatenate([M, np.eye(4, dtype=np.uint8)], 1)
    for c in range(4):
        nz = np.nonzero(aug[c:, c])[0]
        if len(nz) == 0:
            return None
        p = c + nz[0]; aug[[c, p]] = aug[[p, c]]
        for r in range(4):
            if r != c and aug[r, c]:
                aug[r] ^= aug[c]
    return aug[:, 4:]

def run(rule_name, B, S, scn, T):
    step = make_step(B, S)
    def evolve(X, t):
        for _ in range(t):
            X = step(X)
        return X
    x0 = scene(scn)
    baseT = evolve(x0, T).reshape(-1)
    D = np.zeros((15, NB, n), np.uint8)
    for pi, pat in enumerate(patterns):
        X = np.repeat(x0.reshape(1, -1), NB, 0)
        for b in range(NB):
            X[b, blocks[b]] ^= pat
        D[pi] = evolve(X.reshape(NB, N, N), T).reshape(NB, n) ^ baseT[None]
    # vacuum-creation threshold: smallest pattern weight that survives T steps in empty space
    thr = None
    for w in range(1, 5):
        for pat in patterns:
            if pat.sum() != w:
                continue
            v = np.zeros(n, np.uint8); v[blocks[NB // 2 + 8]] = pat
            if evolve(v.reshape(N, N), T).any():
                thr = w; break
        if thr:
            break
    thr = thr or 5

    def individuals(basis):
        Cinv = np.stack([patterns[p] for p in basis], 1)
        Bm = gf2_inv4(Cinv)
        Dsel = np.concatenate([D[p] for p in basis], 0)
        own = (Dsel[:, blocks].astype(np.int32) @ Bm.T.astype(np.int32)) % 2
        Sm = own.reshape(4 * NB, -1).astype(np.float32)
        act = np.nonzero(Sm.sum(1) > 0)[0]
        if len(act) == 0:
            return []
        ov = (Sm[act] @ Sm[act].T) > 0
        k, lab = connected_components(csr_matrix(ov), directed=False)
        return [np.nonzero(Dsel[act[lab == i]].sum(0) > 0)[0] for i in range(k)]

    std = individuals([0, 1, 3, 7])  # patterns 1,2,4,8 = single cells
    std_sets = [set(f.tolist()) for f in std]

    def dilate(f, d=1):
        out = set()
        for c in f:
            r0, c0 = divmod(c, N)
            for dr in range(-d, d + 1):
                for dc in range(-d, d + 1):
                    out.add(((r0 + dr) % N) * N + (c0 + dc) % N)
        return out
    std_zones = [dilate(s) for s in std_sets]

    rows = []
    for basis in itertools.combinations(range(15), 4):
        Cinv = np.stack([patterns[p] for p in basis], 1)
        if gf2_inv4(Cinv) is None:
            continue
        comps = individuals(basis)
        hits = [[i for i, z in enumerate(std_zones) if set(f.tolist()) & z] for f in comps]
        vacuum = sum(1 for h in hits if not h)
        merged = sum(1 for h in hits if len(h) > 1)
        covered = {h[0] for h in hits if len(h) == 1}
        pres = (len(comps) == len(std) and vacuum == 0 and merged == 0 and len(covered) == len(std))
        rows.append((max(int(patterns[p].sum()) for p in basis), pres))
    total = len(rows)
    pred = [w < thr for w, _ in rows]
    agree = sum(p == r for p, (_, r) in zip(pred, rows))
    n_pres = sum(r for _, r in rows)
    out = {"rule": rule_name, "scene": scn, "T": T, "std_individuals": len(std),
           "vacuum_threshold": thr, "bases": total, "preserving": n_pres,
           "predicted_preserving": sum(pred), "prediction_agreement": f"{agree}/{total}"}
    print(out, flush=True)
    return out

if __name__ == "__main__":
    runs = [("Life B3/S23", {3}, {2, 3}, "A", 4),
            ("Life B3/S23", {3}, {2, 3}, "B", 4),
            ("Life B3/S23", {3}, {2, 3}, "A", 8),
            ("HighLife B36/S23", {3, 6}, {2, 3}, "A", 4),
            ("Seeds B2/S", {2}, set(), "A", 2),
            ("Life w/o death B3/S012345678", {3}, set(range(9)), "A", 4),
            ("B4/S234", {4}, {2, 3, 4}, "B", 4)]
    res = [run(*r) for r in runs]
    json.dump(res, open("results/scan2_results.json", "w"))
