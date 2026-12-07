"""Task 2: bigger (3x3 linear) and nonlinear (2x2 bijection) glasses.
Two competing predictions:
  P_weight: preserved  <=>  every touch flips <= 2 cells
  P_inert : preserved  <=>  every touch pattern, placed in empty space, vanishes within T  (vacuum-inert)
"""
import numpy as np, json, time, collections, sys
from core import *

T = 4
step = make_step({3}, {2, 3})

def gf2_inv(M):
    k = M.shape[0]
    aug = np.concatenate([M % 2, np.eye(k, dtype=np.uint8)], 1).astype(np.uint8)
    for c in range(k):
        nz = np.nonzero(aug[c:, c])[0]
        if len(nz) == 0:
            return None
        p = c + nz[0]; aug[[c, p]] = aug[[p, c]]
        rows = np.nonzero(aug[:, c])[0]; rows = rows[rows != c]
        aug[rows] ^= aug[c]
    return aug[:, k:]

def inert(pattern_cells, k, N=24):
    v = np.zeros((N, N), np.uint8)
    for idx in pattern_cells:
        i, j = divmod(idx, k); v[10 + i, 10 + j] = 1
    return not evolve(step, v, T).any()

# ---------------- 3x3 linear ----------------
def run_3x3(n_per_group=35, seed=11):
    rng = np.random.default_rng(seed)
    N = 36; n = N * N; k = 3
    blocks = block_index(N, k); NB = len(blocks)
    x0, names = random_scene(rng, N, k_objects=6, gap=6)
    baseT = evolve(step, x0, T).reshape(-1)

    def run_glass(C):  # C: 9x9, columns = physical touch patterns
        M = gf2_inv(C)
        X = np.repeat(x0.reshape(1, -1), 9 * NB, 0)
        for j in range(9):
            for b in range(NB):
                X[j * NB + b, blocks[b]] ^= C[:, j]
        dT = evolve(step, X.reshape(-1, N, N), T).reshape(-1, n) ^ baseT[None]
        own = (dT[:, blocks].astype(np.int32) @ M.T.astype(np.int32)) % 2
        return individuals_from_diffs(dT, own.reshape(len(dT), -1))

    std = run_glass(np.eye(9, dtype=np.uint8))
    cells = np.arange(9)
    inert_cache = {}
    def is_inert(col):
        key = tuple(col.tolist())
        if key not in inert_cache:
            inert_cache[key] = inert(np.nonzero(col)[0], k)
        return inert_cache[key]

    def sample(wmax, force_inert3=False):
        while True:
            cols = []
            for j in range(9):
                w = wmax if j == 0 else rng.integers(1, wmax + 1)
                col = np.zeros(9, np.uint8); col[rng.choice(9, w, replace=False)] = 1
                if force_inert3 and w == 3 and not is_inert(col):
                    break
                cols.append(col)
            if len(cols) < 9:
                continue
            C = np.stack(cols, 1)
            if gf2_inv(C) is not None:
                return C

    rows = []
    groups = [(1, False), (2, False), (3, False), (3, True), (4, False)]
    for wmax, fi in groups:
        for _ in range(n_per_group if wmax > 1 else 3):
            C = sample(wmax, fi)
            pres, info = compare(std, run_glass(C), N)
            ws = C.sum(0)
            rows.append({"group": f"w<={wmax}" + (" (3-cell touches all inert)" if fi else ""),
                         "max_w": int(ws.max()), "all_inert": bool(all(is_inert(C[:, j]) for j in range(9))),
                         "preserved": bool(pres), **info})
    return {"objects": names, "std": len(std), "rows": rows}

# ---------------- 2x2 nonlinear ----------------
def run_nonlinear(n_random=200, n_designed=200, seed=12):
    rng = np.random.default_rng(seed)
    N = 32; n = N * N; k = 2
    blocks = block_index(N, k); NB = len(blocks)
    x0, names = random_scene(rng, N, k_objects=6, gap=6)
    baseT = evolve(step, x0, T).reshape(-1)
    pats = [np.array([(p >> b) & 1 for b in range(4)], np.uint8) for p in range(16)]
    D = np.zeros((16, NB, n), np.uint8)
    for p in range(1, 16):
        X = np.repeat(x0.reshape(1, -1), NB, 0)
        for b in range(NB):
            X[b, blocks[b]] ^= pats[p]
        D[p] = evolve(step, X.reshape(NB, N, N), T).reshape(NB, n) ^ baseT[None]
    w4 = 1 << np.arange(4)
    s0 = (x0.reshape(-1)[blocks] @ w4)             # current block states (NB,)
    sT = (baseT[blocks] @ w4)
    inert_p = {p: inert(np.nonzero(pats[p])[0], 2) for p in range(1, 16)}

    def run_glass(P):
        Pinv = np.argsort(P)
        touch_p = np.zeros((4, NB), int)
        for j in range(4):
            touch_p[j] = s0 ^ Pinv[P[s0] ^ (1 << j)]
        diffs = np.concatenate([D[touch_p[j], np.arange(NB)] for j in range(4)], 0)  # (4NB, n)
        XT = diffs ^ baseT[None]
        stT = XT[:, blocks] @ w4                      # (4NB, NB) block states at T
        own = P[stT] ^ P[sT][None, :]                 # own-bit differences, packed
        own_bits = ((own[..., None] >> np.arange(4)) & 1).reshape(len(diffs), -1)
        comps = individuals_from_diffs(diffs, own_bits)
        used = set(touch_p.reshape(-1).tolist())
        vac = [int(Pinv[P[0] ^ (1 << j)]) for j in range(4)]
        return comps, max(int(pats[p].sum()) for p in used), all(inert_p[p] for p in used), max(int(pats[p].sum()) for p in vac), all(inert_p[p] for p in vac)

    std = run_glass(np.arange(16))[0]
    rows = []
    def designed():
        while True:
            P = rng.permutation(16)
            Pinv = np.argsort(P)
            ok = all(bin(int(Pinv[P[0] ^ (1 << j)])).count("1") <= 2 for j in range(4))
            if ok:
                return P
    for kind, gen, cnt in [("random", lambda: rng.permutation(16), n_random), ("designed<=2", designed, n_designed)]:
        for _ in range(cnt):
            P = gen()
            comps, mw, ai, vw, vi = run_glass(P)
            pres, info = compare(std, comps, N)
            rows.append({"kind": kind, "max_w": mw, "all_inert": ai, "vac_w": vw, "vac_inert": vi, "preserved": bool(pres), **info})
    return {"objects": names, "std": len(std), "rows": rows}

if __name__ == "__main__":
    which = sys.argv[1]
    t0 = time.time()
    res = run_3x3() if which == "3x3" else run_nonlinear()
    json.dump(res, open(f"results/observers_{which}.json", "w"))
    rows = res["rows"]
    print(which, "objects", res["objects"], "std", res["std"], "time", round(time.time() - t0), "s")
    agg = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        key = (r.get("group", r.get("kind")), r["max_w"] <= 2, r["all_inert"])
        agg[key][0] += r["preserved"]; agg[key][1] += 1
    for k_, (p, t) in sorted(agg.items(), key=str):
        print(k_, f"preserved {p}/{t}")
    def acc(pred):
        return sum(pred(r) == r["preserved"] for r in rows), len(rows)
    print("P_weight agreement", acc(lambda r: r["max_w"] <= 2))
    print("P_inert  agreement", acc(lambda r: r["all_inert"]))
    if "vac_inert" in rows[0]:
        print("P_vacuum-weight agreement", acc(lambda r: r["vac_w"] <= 2))
        print("P_vacuum-inert  agreement", acc(lambda r: r["vac_inert"]))
        fl = collections.Counter((r["vac_inert"], r["preserved"], r["vacuum"] > 0, r["merged"] > 0, r["split"] > 0) for r in rows if r["vac_inert"] != r["preserved"])
        print("vacuum-inert mismatches (pred,actual,vac,merge,split):", dict(fl))
    fails = collections.Counter((r["vacuum"] > 0, r["merged"] > 0, r["split"] > 0) for r in rows if r["all_inert"] and not r["preserved"])
    print("inert-but-broken failure types (vac,merge,split):", dict(fails))
