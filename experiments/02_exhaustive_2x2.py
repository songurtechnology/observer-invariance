"""Exhaustive scan of all 2x2 block glasses (GL(4,2)).

Key reduction: an observer using block code B touches the world through the 4 columns of B^-1
(4 physical flip-patterns per 2x2 block). Reordering columns = relabelling own coordinates,
so the individuals depend only on the UNORDERED basis {columns of B^-1}: 20160 / 4! = 840 cases.
"""
import numpy as np, itertools, json, time
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix

N = 32; n = N * N; T = 4; NB = (N // 2) ** 2

def life_step(X):
    s = sum(np.roll(np.roll(X, i, -2), j, -1) for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) != (0, 0))
    return ((s == 3) | ((X == 1) & (s == 2))).astype(np.uint8)

def evolve(X, t):
    for _ in range(t):
        X = life_step(X)
    return X

objects = {
    "glider_A": [(1, 2), (2, 3), (3, 1), (3, 2), (3, 3)],
    "glider_B": [(1, 21), (2, 20), (3, 20), (3, 21), (3, 22)],
    "block":    [(21, 5), (21, 6), (22, 5), (22, 6)],
    "blinker":  [(22, 21), (22, 22), (22, 23)],
    "beehive":  [(12, 13), (12, 14), (13, 12), (13, 15), (14, 13), (14, 14)],
}
x0 = np.zeros((N, N), np.uint8)
for v in objects.values():
    for r, c in v:
        x0[r, c] = 1
baseT = evolve(x0, T).reshape(-1)

# block index -> 4 cell indices, order (tl, tr, bl, br)
blocks = []
for br in range(0, N, 2):
    for bc in range(0, N, 2):
        blocks.append([br * N + bc, br * N + bc + 1, (br + 1) * N + bc, (br + 1) * N + bc + 1])
blocks = np.array(blocks)
cell2blk = np.zeros(n, int); cell2pos = np.zeros(n, int)
for b, idx in enumerate(blocks):
    cell2blk[idx] = b; cell2pos[idx] = range(4)

patterns = [np.array([(p >> k) & 1 for k in range(4)], np.uint8) for p in range(1, 16)]

# physical response of every (pattern, block) perturbation: computed once
t0 = time.time()
D = np.zeros((15, NB, n), np.uint8)
for pi, pat in enumerate(patterns):
    X = np.repeat(x0.reshape(1, -1), NB, 0)
    for b in range(NB):
        X[b, blocks[b]] ^= pat
    D[pi] = evolve(X.reshape(NB, N, N), T).reshape(NB, n) ^ baseT[None]
print("precompute", round(time.time() - t0, 1), "s")

obj_cells = {k: np.array([r * N + c for r, c in v]) for k, v in objects.items()}

def torus_near(foot_idx, cells, d=4):
    fr, fc = np.divmod(foot_idx, N)
    for c in cells:
        r0, c0 = divmod(int(c), N)
        dr = np.minimum(abs(fr - r0), N - abs(fr - r0)); dc = np.minimum(abs(fc - c0), N - abs(fc - c0))
        if ((dr <= d) & (dc <= d)).any():
            return True
    return False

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

def analyse(basis):
    Cinv = np.stack([patterns[p] for p in basis], 1)          # columns = physical patterns = B^-1
    B = gf2_inv4(Cinv)
    if B is None:
        return None
    # own-coordinate view of every physical diff: apply B inside each block
    Dsel = np.concatenate([D[p] for p in basis], 0)            # (4*NB, n)
    blk = Dsel[:, blocks]                                       # (4NB, NB, 4)
    own = (blk.astype(np.int32) @ B.T.astype(np.int32)) % 2     # (4NB, NB, 4)
    S = own.reshape(4 * NB, -1).astype(np.float32)
    active = np.nonzero(S.sum(1) > 0)[0]
    if len(active) == 0:
        return {"n": 0}
    Sa = S[active]
    ov = (Sa @ Sa.T) > 0
    ncomp, lab = connected_components(csr_matrix(ov), directed=False)
    comps = []
    for k in range(ncomp):
        foot = np.nonzero(Dsel[active[lab == k]].sum(0) > 0)[0]
        near = [o for o, cells in obj_cells.items() if torus_near(foot, cells)]
        comps.append(near)
    vacuum = sum(1 for c in comps if len(c) == 0)
    merged = sum(1 for c in comps if len(c) > 1)
    resolved = {c[0] for c in comps if len(c) == 1}
    split = sum(1 for o in objects if sum(1 for c in comps if c == [o]) > 1)
    return {"n": ncomp, "vacuum": vacuum, "merged": merged, "resolved": len(resolved), "split": split}

results = []
t0 = time.time()
for basis in itertools.combinations(range(15), 4):
    r = analyse(basis)
    if r is None:
        continue
    r["basis"] = [int(patterns[p] @ (1 << np.arange(4))) for p in basis]
    r["weights"] = sorted(int(patterns[p].sum()) for p in basis)
    r["preserves"] = (r["n"] == 5 and r.get("vacuum", 1) == 0 and r.get("merged", 1) == 0
                      and r.get("resolved", 0) == 5 and r.get("split", 1) == 0)
    results.append(r)
print("scanned", len(results), "bases in", round(time.time() - t0, 1), "s")
json.dump(results, open("results/scan_results.json", "w"))
ok = [r for r in results if r["preserves"]]
print("preserving bases:", len(ok))
for r in ok:
    print(r)
