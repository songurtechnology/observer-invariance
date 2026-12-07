"""Task 7: 64x64 grids, native objects harvested from random soups, several Life-like rules, T in {4, 8}.
Objects are placed with separation gap = 2T + 5 (light-cone condition).
Predictor: a glass preserves the standard individuals  <=>  all its touches are vacuum-inert under that rule."""
import numpy as np, itertools, json, sys, time, collections
from scipy.ndimage import label, binary_dilation
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from core import make_step, evolve, block_index, compare

N = 64; n = N * N; k = 2
blocks = block_index(N, k); NB = len(blocks)
pats = [np.array([(p >> b) & 1 for b in range(4)], np.uint8) for p in range(1, 16)]

def inv4(M):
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

BASES = [b for b in itertools.combinations(range(15), 4) if inv4(np.stack([pats[p] for p in b], 1)) is not None]

def canon(a):
    r = np.argwhere(a); a = a[r[:, 0].min():r[:, 0].max() + 1, r[:, 1].min():r[:, 1].max() + 1]
    return a

def harvest(step, rng, want=8, soups=40):
    found = {}
    for _ in range(soups):
        G = np.zeros((64, 64), np.uint8)
        G[22:42, 22:42] = (rng.random((20, 20)) < 0.4)
        G = evolve(step, G, 300)
        lab, m = label(binary_dilation(G, np.ones((3, 3))), np.ones((3, 3)))
        for i in range(1, m + 1):
            piece = (G * (lab == i)).astype(np.uint8)
            if piece.sum() == 0 or piece.sum() > 40:
                continue
            obj = canon(piece)
            if obj.shape[0] > 10 or obj.shape[1] > 10:
                continue
            E = np.zeros((40, 40), np.uint8); E[15:15 + obj.shape[0], 15:15 + obj.shape[1]] = obj
            seen = {canon(E).tobytes(): 0}; ok = False; X = E
            for t in range(1, 31):
                X = step(X)
                if X.sum() == 0 or X.sum() > 60:
                    break
                c = canon(X).tobytes()
                if c in seen:
                    ok = True; break
                seen[c] = t
            if ok:
                found.setdefault(obj.tobytes() + bytes(obj.shape), obj)
        if len(found) >= want:
            break
    return list(found.values())

def scene(objs, rng, gap, count=6):
    x = np.zeros((N, N), np.uint8); boxes = []
    for _ in range(3000):
        if len(boxes) == count:
            break
        o = objs[rng.integers(len(objs))]
        o = np.rot90(o, rng.integers(4))
        h, w = o.shape; r, c = rng.integers(N), rng.integers(N)
        if all(((r - r2) % N >= h2 + gap and (r2 - r) % N >= h + gap) or ((c - c2) % N >= w2 + gap and (c2 - c) % N >= w + gap)
               for r2, c2, h2, w2 in boxes):
            for i in range(h):
                for j in range(w):
                    if o[i, j]:
                        x[(r + i) % N, (c + j) % N] = 1
            boxes.append((r, c, h, w))
    return x, len(boxes)

def run(rule_name, B, S, T, seed):
    rng = np.random.default_rng(seed)
    step = make_step(B, S)
    objs = harvest(step, rng)
    if len(objs) < 2:
        return {"rule": rule_name, "T": T, "note": f"only {len(objs)} native object types found"}
    x0, placed = scene(objs, rng, gap=2 * T + 5)
    baseT = evolve(step, x0, T).reshape(-1)
    D = np.zeros((15, NB, n), np.uint8)
    for pi, pat in enumerate(pats):
        X = np.repeat(x0.reshape(1, -1), NB, 0)
        for b in range(NB):
            X[b, blocks[b]] ^= pat
        D[pi] = evolve(step, X.reshape(NB, N, N), T).reshape(NB, n) ^ baseT[None]
    inert = []
    for p in pats:
        v = np.zeros((24, 24), np.uint8); v[10, 10], v[10, 11], v[11, 10], v[11, 11] = p
        inert.append(not evolve(step, v, T).any())

    def comps(basis):
        Bm = inv4(np.stack([pats[p] for p in basis], 1))
        Ds = np.concatenate([D[p] for p in basis], 0)
        act = np.nonzero(Ds.any(1))[0]
        if len(act) == 0:
            return []
        own = (Ds[act][:, blocks].astype(np.int32) @ Bm.T.astype(np.int32)) % 2
        V = csr_matrix(own.reshape(len(act), -1).astype(np.float32))
        kk, lab = connected_components((V @ V.T) > 0, directed=False)
        return [set(np.nonzero(Ds[act[lab == i]].any(0))[0].tolist()) for i in range(kk)]

    std = comps((0, 1, 3, 7))
    tally = collections.Counter(); fails = collections.Counter()
    for basis in BASES:
        pred = all(inert[p] for p in basis)
        pres, info = compare(std, comps(basis), N)
        tally[(pred, pres)] += 1
        if pred != pres:
            fails[("vac" if info["vacuum"] else "") + ("merge" if info["merged"] else "") + ("split" if info["split"] > 0 else "")] += 1
    out = {"rule": rule_name, "T": T, "native_object_types": len(objs), "objects_placed": placed,
           "std_individuals": len(std), "inert_patterns": int(sum(inert)),
           "agree": tally[(True, True)] + tally[(False, False)], "of": len(BASES),
           "pred_yes_broken": tally[(True, False)], "pred_no_preserved": tally[(False, True)],
           "fail_types": dict(fails)}
    print(out, flush=True)
    return out

RULES = {
    "Life B3/S23": ({3}, {2, 3}), "HighLife B36/S23": ({3, 6}, {2, 3}), "DayNight B3678/S34678": ({3, 6, 7, 8}, {3, 4, 6, 7, 8}),
    "Morley B368/S245": ({3, 6, 8}, {2, 4, 5}), "2x2 B36/S125": ({3, 6}, {1, 2, 5}), "LongLife B345/S5": ({3, 4, 5}, {5}),
    "Pedestrian B38/S23": ({3, 8}, {2, 3}), "Maze-ish B3/S1234": ({3}, {1, 2, 3, 4}),
}
if __name__ == "__main__":
    names = sys.argv[2].split(",") if len(sys.argv) > 2 else list(RULES)
    T = int(sys.argv[1]); res = []
    for i, nm in enumerate(names):
        t0 = time.time()
        res.append(run(nm, *RULES[nm], T, seed=100 + i))
        print("  time", round(time.time() - t0), "s", flush=True)
    json.dump(res, open(f"results/large_grids_T{T}.json", "w"))
