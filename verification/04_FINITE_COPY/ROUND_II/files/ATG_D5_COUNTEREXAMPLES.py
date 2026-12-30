#!/usr/bin/env python3
"""Exact arithmetic checks for seven counterexamples to the universal
copy formula at all orders d>=5. Algebraic proof is in the paper (doi:10.5281/zenodo.25802873)."""
from collections import Counter
import json
from pathlib import Path
from ATG_ROUTING_II_verify import balanced
cases=[(51,35),(64,44),(77,53),(139,96),(152,105),(165,114),(240,166)]
out=[]
for k,n in cases:
    w=[1]
    for _ in range(n):
        w=[0]+[s*(w[s] if s<len(w) else 0)+(k-s+1)*w[s-1] for s in range(1,min(k,len(w))+1)]
    w+=[0]*(k+1-len(w))
    N=k**n;Q=(k-1)**n
    assert Q<N<=2*Q and sum(w)==N
    violations=[(t,sum(w[t:])-sum(w[:k-t+1])) for t in range(k//2+1,k+1) if sum(w[t:])>sum(w[:k-t+1])]
    assert violations
    t,gap=violations[0]
    H=Counter({k-s:x for s,x in enumerate(w) if x})
    h=balanced(H,3,N)
    assert min(h)>=k
    out.append(dict(k=k,n=n,N=str(N),local_lower_bound=2,first_violating_t=t,exact_hall_gap=str(gap),min_three_copy_group_missing_sum=min(h),max_three_copy_group_missing_sum=max(h),C_d_ge_5=3))
print(json.dumps(out,indent=2))
Path('ATG_D5_COUNTEREXAMPLES.json').write_text(json.dumps(out,indent=2))
