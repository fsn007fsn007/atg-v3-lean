#!/usr/bin/env python3
"""Exact, compressed integer certificate for two-copy order-4 restrictions.
Uses no external dependencies. Sizes in a block are the sizes of word supports.
The proof that a size partition lifts to a support partition is in the paper (doi:10.5281/zenodo.25802873).
"""
import argparse
from collections import Counter
from math import comb
import json
import sys
if hasattr(sys,"set_int_max_str_digits"): sys.set_int_max_str_digits(0)

def support_counts(k, n):
    w=[1]
    for _ in range(n):
        w=[0]+[s*(w[s] if s<len(w) else 0)+(k-s+1)*w[s-1] for s in range(1,min(k,len(w))+1)]
    assert sum(w)==k**n
    return w

def first_pairs(w):
    L=w.copy(); R=w.copy(); i=0;j=len(w)-1; P=Counter()
    while i<len(L) and j>=0:
        if not L[i]: i+=1;continue
        if not R[j]: j-=1;continue
        z=min(L[i],R[j]);L[i]-=z;R[j]-=z
        P[tuple(sorted((i,j)))]+=z
    assert not any(L) and not any(R)
    return P

def partition(k,n,w=None):
    w=support_counts(k,n) if w is None else w
    N=k**n
    assert sum(w)==N
    assert k**n<=2*(k-1)**n
    P=first_pairs(w)
    sums=Counter()
    for v,m in P.items():sums[sum(v)]+=m
    P1=P.copy()
    B=Counter()
    if N%2:
        good=[p for p in P if sum(p)<=k and P[p]]
        if not good:return None
        p=max(good,key=sum);P[p]-=1;B[p]+=1
    types=sorted(P,key=lambda a:(sum(a),a))
    i=0;j=len(types)-1
    while i<=j:
        a,b=types[i],types[j]
        if not P[a]:i+=1;continue
        if not P[b]:j-=1;continue
        if sum(a)+sum(b)>2*k:return None
        if i==j:
            if P[a]%2:return None
            B[tuple(sorted(a+b))]+=P[a]//2;P[a]=0
        else:
            z=min(P[a],P[b]);P[a]-=z;P[b]-=z
            B[tuple(sorted(a+b))]+=z
    assert not any(P.values())
    check(k,n,B,w)
    return B,P1,sums

def check(k,n,B,w=None):
    if w is None:w=support_counts(k,n)
    N=k**n
    got=Counter()
    for pat,count in B.items():
        assert isinstance(count,int) and count>0
        assert len(pat) in (2,4)
        assert all(1<=s<=min(k,n) for s in pat)
        assert sum(pat)<=k*(len(pat)//2)
        for s,m in Counter(pat).items():got[s]+=m*count
    assert [got[s] for s in range(len(w))]==[2*x for x in w]
    assert sum(len(p)*c//2 for p,c in B.items())==N
    assert N> (k-1)**n and N<=2*(k-1)**n
    return True

def rows(B):
    return [dict(sizes=list(p),count=str(c)) for p,c in sorted(B.items())]

EXCEPTIONS=[(51,35),(64,44),(77,53),(139,96),(152,105),(165,114),(240,166)]
def verify_saved(path):
    data=json.load(open(path))
    for v in data["cases"]:
        k,n=v["k"],v["n"]
        B=Counter({tuple(b["sizes"]):int(b["count"]) for b in v["blocks"]})
        check(k,n,B)
    print(f'Verified {len(data["cases"])} saved certificates by exact integer conservation.')
def scan(K):
    exceptions=[];unclosed=[];checked=0;byk={}
    for k in range(2,K+1):
        n=0; N=Q=1; w=[1]
        while N*k<=2*Q*(k-1):
            n+=1;N*=k;Q*=k-1
            w=[0]+[s*(w[s] if s<len(w) else 0)+(k-s+1)*w[s-1] for s in range(1,min(k,len(w))+1)]
            checked+=1
            # routing criterion as in paper. Cumulative exact counts.
            W=w+[0]*(k+1-len(w)); pre=[];c=0
            for z in W:c+=z;pre.append(c)
            fail=any(N-pre[t-1]>pre[k-t] for t in range(k//2+1,k+1))
            if fail:
                res=partition(k,n,w)
                exceptions.append((k,n))
                if res is None:unclosed.append((k,n))
        byk[k]=n
    return dict(kmax=K,checked=checked,routing_failures=exceptions,unclosed=unclosed,
                maxn=byk[K])
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--scan',type=int,default=250);ap.add_argument('--out',default='ATG_COPY_01_certificate.json');ap.add_argument('--verify');args=ap.parse_args()
    if args.verify:verify_saved(args.verify);return
    data={"method":"integer support-size blocks and Bahmanian detachment", "cases":[]}
    for k,n in EXCEPTIONS:
        w=support_counts(k,n)
        B,P,S=partition(k,n,w)
        N=k**n
        d=dict(k=k,n=n,N=str(N),blocks=rows(B),pair_sums={str(s):str(c) for s,c in sorted(S.items())},number_of_block_types=len(B),number_of_groups=str(sum(B.values())),max_first_pair_sum=max(S),heavy_pairs=str(sum(c for s,c in S.items() if s>k)),light_pairs=str(sum(c for s,c in S.items() if s<k)),central_pairs=str(S[k]))
        data["cases"].append(d)
        print(k,n,len(B),'block types; 2 copies certified')
    data["scan"]=scan(args.scan)
    print(data["scan"])
    with open(args.out,'w') as f:json.dump(data,f,indent=2)
    verify_saved(args.out)
if __name__=='__main__':main()
