"""Do vacuum-inert observers agree with EACH OTHER (rather than with the single-cell observer)?
Partition = which placed objects each individual covers (objects found as clusters of the scene)."""
import numpy as np, collections, sys, json
from scipy.ndimage import label, binary_dilation
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import importlib
big = importlib.import_module("07_large_grids")
from core import make_step, evolve
def run(name,T,seed):
    B,S=big.RULES[name]; rng=np.random.default_rng(seed); step=make_step(B,S)
    objs=big.harvest(step,rng); x0,placed=big.scene(objs,rng,gap=2*T+5)
    lab,m=label(binary_dilation(x0,np.ones((5,5))),np.ones((3,3)))
    zone={}
    for i in range(1,m+1):
        zz=binary_dilation(lab==i,np.ones((2*T+3,2*T+3)))
        for c in np.flatnonzero(zz): zone.setdefault(c,set()).add(i)
    N,n,NB,blocks,pats=big.N,big.n,big.NB,big.blocks,big.pats
    baseT=evolve(step,x0,T).reshape(-1)
    D=np.zeros((15,NB,n),np.uint8)
    for pi,pat in enumerate(pats):
        X=np.repeat(x0.reshape(1,-1),NB,0)
        for b in range(NB): X[b,blocks[b]]^=pat
        D[pi]=evolve(step,X.reshape(NB,N,N),T).reshape(NB,n)^baseT[None]
    inert=[]
    for p in pats:
        v=np.zeros((24,24),np.uint8); v[10,10],v[10,11],v[11,10],v[11,11]=p
        inert.append(not evolve(step,v,T).any())
    def part(basis):
        Bm=big.inv4(np.stack([pats[p] for p in basis],1)); Ds=np.concatenate([D[p] for p in basis],0)
        act=np.nonzero(Ds.any(1))[0]
        own=(Ds[act][:,blocks].astype(np.int32)@Bm.T.astype(np.int32))%2
        V=csr_matrix(own.reshape(len(act),-1).astype(np.float32))
        k,l=connected_components((V@V.T)>0,directed=False)
        comps=[]
        for i in range(k):
            f=np.flatnonzero(Ds[act[l==i]].any(0)); ids=set()
            for c in f: ids|=zone.get(int(c),set())
            comps.append(frozenset(ids))
        return frozenset(collections.Counter(comps).items())
    std=part((0,1,3,7))
    ideal=frozenset({(frozenset({i}),1) for i in range(1,m+1)})
    byw=collections.defaultdict(lambda:[0,0])
    allp=[]
    for b in big.BASES:
        if not all(inert[p] for p in b): continue
        P=part(b); allp.append(P)
        w=sum(int(pats[p].sum()) for p in b)
        byw[w][0]+= (P==ideal); byw[w][1]+=1
    print("   one-individual-per-object rate by total touch strength:",{w:f"{a}/{t}" for w,(a,t) in sorted(byw.items())})
    parts=collections.Counter(allp)
    tot=sum(parts.values()); top,topn=parts.most_common(1)[0]
    def desc(P): return sorted((sorted(k),v) for k,v in P)
    print(name,"T",T,"seed",seed,"objects",m,"| inert observers:",tot,"| share agreeing on the most common partition:",round(topn/tot,3),
          "| std equals consensus:",std==top,"\n   consensus:",desc(top),"\n   single-cell:",desc(std),flush=True)
    return {"rule":name,"T":T,"seed":seed,"object_clusters":m,"inert_observers":tot,"consensus_share":topn/tot,
            "consensus_is_one_per_object":top==ideal,"single_cell_equals_consensus":std==top,
            "single_cell_partition":desc(std),"consensus_partition":desc(top),
            "one_per_object_by_strength":{int(w):[a,t] for w,(a,t) in sorted(byw.items())}}
if __name__ == "__main__":
    names = sys.argv[1].split(",") if len(sys.argv) > 1 else ["Morley B368/S245", "2x2 B36/S125", "LongLife B345/S5", "Life B3/S23"]
    T = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    extra = int(sys.argv[3]) if len(sys.argv) > 3 else 0   # extra seeds = new, independent scenes
    out = []
    for nm in names:
        base = 100 + list(big.RULES).index(nm)
        for sd in [base] + [base + 1000 * (i + 1) for i in range(extra)]:
            out.append(run(nm, T, sd))
    tag = "default" if len(sys.argv) <= 1 else ("_".join(n.split()[0] for n in names) + f"_T{T}_x{extra}")
    json.dump(out, open(f"results/strength_{tag}.json", "w"), indent=1)
