#!/usr/bin/env python3
"""Exact max-n frontier test and monotone certificate for order four.
For a size distribution W, pair the sorted list with its reverse to form
the multiset P of pair sums. Pair P with its reverse again. If all resulting
sums <= 2k, disjoint quadruple size blocks exist: for odd |P| the central
pair is kept as a 2-block and its sum is <= k.
If n grows, support-size distributions are stochastically increasing.
After lifting both distributions to a common length k^n, both reverse
pairing stages preserve the coordinatewise <= inequality of sorted lists.
Replication commutes with both operations, so the criterion at the largest
admissible n implies it at all smaller n.
"""
import argparse,json,sys
from collections import Counter
from math import comb
from ATG_COPY_01_verify import first_pairs,partition,check
if hasattr(sys,'set_int_max_str_digits'):sys.set_int_max_str_digits(0)

def reverse_sum_histogram(hist):
    keys=sorted(s for s,c in hist.items() if c)
    L=hist.copy();R=hist.copy();i=0;j=len(keys)-1;out=Counter()
    while i<len(keys) and j>=0:
        a,b=keys[i],keys[j]
        if not L[a]:i+=1;continue
        if not R[b]:j-=1;continue
        c=min(L[a],R[b]);L[a]-=c;R[b]-=c;out[a+b]+=c
    assert not any(L.values()) and not any(R.values())
    return out

def scan(kmax):
    n=0;onto=[1];alln=0;failed=[];count=0;worst=Counter();rows=[]
    for k in range(2,kmax+1):
        while k**(n+1)<=2*(k-1)**(n+1):
            n+=1
            onto=[0]+[s*((onto[s] if s<len(onto) else 0)+onto[s-1]) for s in range(1,len(onto)+1)]
        assert n<=k
        N=k**n
        w=[comb(k,s)*onto[s] for s in range(len(onto))]
        assert sum(w)==N
        p=reverse_sum_histogram(Counter(dict(enumerate(w))))
        pp=reverse_sum_histogram(p)
        assert sum(pp.values())==N
        m=max(pp);worst[m-2*k]+=1;alln+=n;count+=1
        if m>2*k:failed.append([k,n,m-2*k])
        else:
            B,_,_=partition(k,n,w)
            check(k,n,B,w)
        rows.append([k,n,m, int(m<=2*k)])
        if k%250==0: print('k',k,'frontiers',count,'implied cases',alln,'fails',len(failed),flush=True)
    return dict(kmax=kmax,frontier_count=count,all_admissible_cases=alln,unclosed=failed,
                max_excess_histogram=dict(worst),frontiers=rows)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--kmax',type=int,default=1000);ap.add_argument('--out',default='ATG_COPY_02_frontier_results.json')
    a=ap.parse_args();res=scan(a.kmax)
    with open(a.out,'w') as f:json.dump(res,f,indent=2)
    print({k:v for k,v in res.items() if k!="frontiers"})
