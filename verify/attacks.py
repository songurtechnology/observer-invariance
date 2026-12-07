"""Adversarial attacks on the paper's claims.
A  crowded scenes (little empty space: Theorem 2's hypothesis fails) -> can a NON-inert observer preserve?
B  comparison-radius sensitivity (zone dilation d = 0, 1, 2)
C  other horizons (T = 2, 3, 6)
D  Proposition 1 on 5,000 random Life-like rules, all small patterns in a 3x3 window
E  Theorem 2 directly: every non-inert observer, on a scene with a far empty block, has a footprint outside all zones
F  strength principle on new Morley scenes (different seeds)
"""
import sys, os, json, itertools, collections, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from core import make_step, evolve, block_index, random_scene, LIB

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
assert len(BASES) == 840

class World:
    def __init__(self, x0, B, S, T):
        self.N = x0.shape[0]; self.n = self.N ** 2; self.T = T
        self.blocks = block_index(self.N, 2); NB = len(self.blocks)
        self.step = make_step(B, S)
        baseT = evolve(self.step, x0, T).reshape(-1)
        self.D = np.zeros((15, NB, self.n), np.uint8)
        for pi, pat in enumerate(pats):
            X = np.repeat(x0.reshape(1, -1), NB, 0)
            for b in range(NB):
                X[b, self.blocks[b]] ^= pat
            self.D[pi] = evolve(self.step, X.reshape(NB, self.N, self.N), T).reshape(NB, self.n) ^ baseT[None]
        self.inert = []
        for p in pats:
            v = np.zeros((24, 24), np.uint8); v[10, 10], v[10, 11], v[11, 10], v[11, 11] = p
            self.inert.append(not evolve(self.step, v, T).any())

    def comps(self, basis):
        Bm = inv4(np.stack([pats[p] for p in basis], 1))
        Ds = np.concatenate([self.D[p] for p in basis], 0)
        act = np.nonzero(Ds.any(1))[0]
        if len(act) == 0:
            return []
        own = (Ds[act][:, self.blocks].astype(np.int32) @ Bm.T.astype(np.int32)) % 2
        V = csr_matrix(own.reshape(len(act), -1).astype(np.float32))
        k, lab = connected_components((V @ V.T) > 0, directed=False)
        return [set(np.flatnonzero(Ds[act[lab == i]].any(0)).tolist()) for i in range(k)]

    def zones(self, ref, d):
        N = self.N; out = []
        for f in ref:
            z = set()
            for c in f:
                r0, c0 = divmod(c, N)
                for dr in range(-d, d + 1):
                    for dc in range(-d, d + 1):
                        z.add(((r0 + dr) % N) * N + (c0 + dc) % N)
            out.append(z)
        return out

    def preserved(self, ref, comps, d=1):
        Z = self.zones(ref, d)
        hits = [[i for i, z in enumerate(Z) if f & z] for f in comps]
        vac = sum(1 for h in hits if not h); mer = sum(1 for h in hits if len(h) > 1)
        cov = {h[0] for h in hits if len(h) == 1}
        return len(comps) == len(ref) and vac == 0 and mer == 0 and len(cov) == len(ref)

def is_inert(W, basis):
    return all(W.inert[p] for p in basis)

def attack_A(n_scenes=6):
    rng = np.random.default_rng(31)
    out = collections.Counter()
    for s in range(n_scenes):
        x0, names = random_scene(rng, 32, k_objects=10, gap=2)
        W = World(x0, {3}, {2, 3}, 4)
        ref = W.comps((0, 1, 3, 7))
        for b in BASES:
            out[(is_inert(W, b), W.preserved(ref, W.comps(b)))] += 1
        print("A scene", s, names, "ref", len(ref), dict(out), flush=True)
    return {str(k): v for k, v in out.items()}

def attack_B(n_scenes=10):
    rng = np.random.default_rng(2026)
    res = {d: collections.Counter() for d in (0, 1, 2)}
    for s in range(n_scenes):
        x0, _ = random_scene(rng, 32, 6, 6)
        W = World(x0, {3}, {2, 3}, 4)
        ref = W.comps((0, 1, 3, 7))
        for b in BASES:
            c = W.comps(b); inert = is_inert(W, b)
            for d in (0, 1, 2):
                res[d][(inert, W.preserved(ref, c, d))] += 1
        print("B scene", s, {d: dict(v) for d, v in res.items()}, flush=True)
    return {d: {str(k): v for k, v in c.items()} for d, c in res.items()}

def attack_C():
    out = {}
    for T in (2, 3, 6):
        rng = np.random.default_rng(700 + T)
        cnt = collections.Counter()
        for s in range(3):
            x0, _ = random_scene(rng, 48, 6, gap=2 * T + 5)
            W = World(x0, {3}, {2, 3}, T)
            ref = W.comps((0, 1, 3, 7))
            for b in BASES:
                cnt[(is_inert(W, b), W.preserved(ref, W.comps(b)))] += 1
        out[T] = {str(k): v for k, v in cnt.items()}
        print("C T", T, out[T], flush=True)
    return out

def attack_D(n_rules=5000):
    rng = np.random.default_rng(5)
    window = [(i, j) for i in range(3) for j in range(3)]
    bad = 0; tested = 0
    for _ in range(n_rules):
        B = {int(v) for v in np.flatnonzero(rng.random(9) < 0.3) if v != 0}
        S = {int(v) for v in np.flatnonzero(rng.random(9) < 0.4)}
        if not B:
            continue
        w_star = min(min(B), (min(S) + 1) if S else 99)
        step = make_step(B, S)
        for w in range(1, min(w_star, 5)):
            for cells in itertools.combinations(window, w):
                X = np.zeros((9, 9), np.uint8)
                for i, j in cells:
                    X[3 + i, 3 + j] = 1
                tested += 1
                if step(X).any():
                    bad += 1
    print("D Prop 1:", tested, "patterns tested,", bad, "violations", flush=True)
    return {"tested": tested, "violations": bad}

def attack_E():
    rng = np.random.default_rng(900)
    T = 4; N = 64
    x0, names = random_scene(rng, N, 5, gap=2 * T + 5)
    W = World(x0, {3}, {2, 3}, T)
    ref = W.comps((0, 1, 3, 7))
    R = np.argwhere(x0)
    blocks_far = 0
    for b, idx in enumerate(W.blocks):
        r0, c0 = divmod(int(idx[0]), N)
        dr = np.minimum(abs(R[:, 0] - r0), N - abs(R[:, 0] - r0)); dc = np.minimum(abs(R[:, 1] - c0), N - abs(R[:, 1] - c0))
        if np.maximum(dr, dc).min() > 4 * T + 2 + 3:
            blocks_far += 1
    Z = set().union(*W.zones(ref, 1))
    noninert = [b for b in BASES if not is_inert(W, b)]
    ok = sum(1 for b in noninert if any(f - Z for f in W.comps(b)))
    print("E Theorem 2: far empty blocks", blocks_far, "| non-inert observers", len(noninert),
          "| with a footprint outside all zones", ok, flush=True)
    return {"far_blocks": blocks_far, "noninert": len(noninert), "outside": ok}

if __name__ == "__main__":
    which = sys.argv[1]
    t0 = time.time()
    res = {"A": attack_A, "B": attack_B, "C": attack_C, "D": attack_D, "E": attack_E}[which]()
    json.dump(res, open(f"results/attack_{which}.json", "w"))
    print(which, "done in", round(time.time() - t0), "s")
