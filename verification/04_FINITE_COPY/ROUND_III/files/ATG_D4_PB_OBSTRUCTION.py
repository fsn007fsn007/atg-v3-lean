#!/usr/bin/env python3
"""Exact counterexample to using only the PB property and mean < k/2
to infer a 2/4 support-size partition.
This is NOT an occupancy distribution and NOT a counterexample to Problem 10.1 at d=4.
"""
from fractions import Fraction
from pathlib import Path
import json,math
k=7;params=[(19,20),(17,20),(6999,10000)]
w=[1];N=1
for p,q in params:
    a=[0]*(len(w)+1)
    for j,x in enumerate(w):
        a[j]+=(q-p)*x;a[j+1]+=p*x
    w=a;N*=q
assert sum(w)==N
# X=1+sum Bernoulli, positive support sizes 1..4
mu=Fraction(sum((i+1)*x for i,x in enumerate(w)),N)
assert mu<Fraction(k,2)
slots=2*N
slack=k*N-2*sum((i+1)*x for i,x in enumerate(w))
low=2*w[0]
# Every size-block of length 2 containing 1 has sum<=5<7,
# and every size-block of length 4 containing 1 has sum<=13<14.
# At most four size-1 slots per block, so total deficit>=ceil(low/4).
necessary_min_deficit=(low+3)//4
assert slack<necessary_min_deficit
out=dict(k=k,params=params,N=N,one_copy_counts={i+1:x for i,x in enumerate(w)},mean=str(mu),
         two_copy_total_slot_count=slots,available_total_deficit=slack,size_1_slots=low,
         necessary_total_deficit=necessary_min_deficit,verdict='NO 2/4 partition for this PB distribution',
         applicability='not actual occupancy distribution, not a counterexample to the tensor conjecture')
print(json.dumps(out,indent=2));Path('ATG_D4_PB_OBSTRUCTION.json').write_text(json.dumps(out,indent=2))
