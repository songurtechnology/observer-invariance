"""Task 4 (bridge): reversible (second-order, Fredkin) Life. Prediction (Theorem 4): no touch is ever erased,
so even the standard single-cell observer creates 'individuals' from empty space."""
import numpy as np
from core import *
N=32; n=N*N; T=4
F=make_step({3},{2,3})
rng=np.random.default_rng(5)
x0,names=random_scene(rng,N,6,6)
def rev_evolve(prev,cur,t):
    for _ in range(t):
        prev,cur=cur,F(cur)^prev
    return cur
prev0=x0.copy()   # start as if the scene was static one step before
baseT=rev_evolve(prev0,x0,T).reshape(-1)
X=np.repeat(x0.reshape(1,-1),n,0); X[np.arange(n),np.arange(n)]^=1
P=np.repeat(prev0.reshape(1,N,N),n,0)
d=rev_evolve(P,X.reshape(n,N,N),T).reshape(n,n)^baseT[None]
active=(d.sum(1)>0).sum()
comps=individuals_from_diffs(d,d)
# irreversible Life, same scene, same observer, for contrast
baseI=evolve(F,x0,T).reshape(-1)
dI=evolve(F,X.reshape(n,N,N),T).reshape(n,n)^baseI[None]
compsI=individuals_from_diffs(dI,dI)
print("scene",names)
print("irreversible Life: touches that survive",(dI.sum(1)>0).sum(),"/",n," individuals:",len(compsI))
print("reversible Life  : touches that survive",active,"/",n," individuals:",len(comps))
