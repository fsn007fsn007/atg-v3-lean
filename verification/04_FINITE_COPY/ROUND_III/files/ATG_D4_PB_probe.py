"""Exploratory test: generic Poisson-binomial distributions and four-mixability.
Float LP is hypothesis screening only, not mathematical proof of closure.
"""
import itertools,random,math,json
import numpy as np
from scipy.optimize import linprog
from pathlib import Path

def counts(a,q):
    w=[1]
    for p in a:
        z=[0]*(len(w)+1)
        for i,c in enumerate(w):z[i]+=(q-p)*c;z[i+1]+=p*c
        w=z
    return w

def pairmax(w):
    # Exactly computed run-length histogram of opposite-order rank pairs
    from collections import Counter
    def pair(H):
        l=sorted(H);r=sorted(H,reverse=True);a=H.copy();b=H.copy();i=j=0;out=Counter()
        while i<len(l) and j<len(r):
            x,y=l[i],r[j];z=min(a[x],b[y]);a[x]-=z;b[y]-=z
            if z:out[x+y]+=z
            if not a[x]:i+=1
            if not b[y]:j+=1
        return out
    return max(pair(pair(Counter(dict(enumerate(w))))))

def run():
    rng=random.Random(33133);bad=[];allcnt=0;infeas=[];q=20
    for k in range(3,16):
        patterns=[p for p in itertools.combinations_with_replacement(range(k+1),4) if sum(p)==2*k]
        A=np.array([[p.count(j)/4 for p in patterns] for j in range(k+1)])
        for t in range(300):
            a=[q//2]*k
            for _ in range(3*k):
                i,j=rng.sample(range(k),2);x=rng.randint(0,min(a[i],q-a[j]));a[i]-=x;a[j]+=x
            assert sum(a)==k*q//2
            w=counts(a,q);N=q**k;allcnt+=1
            z=pairmax(w)
            if z>2*k:
                if len(bad)<20:bad.append(dict(k=k,pnumer=a,denominator=q,integer_mass=w,second_reverse_max=z))
                res=linprog(np.zeros(len(patterns)),A_eq=A,b_eq=np.array([x/N for x in w]),bounds=(0,None),method='highs')
                if not res.success:infeas.append(dict(k=k,pnumer=a,denominator=q,status=res.message))
    out=dict(tested=allcnt,double_reverse_fail_examples=bad,fractional_lp_infeasible_examples=infeas,
             note='LP infeasible is candidate only, finite tests not a general proof.')
    Path('ATG_D4_PB_PROBE.json').write_text(json.dumps(out,indent=2));print(allcnt,len(bad),len(infeas),bad[:1],flush=True)
if __name__=='__main__':run()
