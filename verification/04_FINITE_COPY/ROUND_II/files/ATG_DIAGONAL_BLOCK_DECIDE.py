#!/usr/bin/env python3
"""Exact finite decision algorithm for integral diagonal restrictions (d>=3).
Uses the connected-block criterion proved in the paper (doi:10.5281/zenodo.25802873).
Exponential in m+r; trial division factoring. Intended for small cases.
Returns a partition certificate, or None after complete enumeration.
No tensor coordinates or numerical optimization are used.
"""
from functools import lru_cache
import json,argparse

def primes(x):
    x=abs(x);out=set();p=2
    while p*p<=x:
        if x%p==0:
            out.add(p)
            while x%p==0:x//=p
        p=3 if p==2 else p+2
    if x>1:out.add(x)
    return out

def v(x,p):
    x=abs(x);a=0
    while x%p==0:
        a+=1;x//=p
    return a

def masks(mask):
    s=mask
    while s:
        yield s;s=(s-1)&mask

def idx(mask):return [i for i in range(mask.bit_length()) if mask>>i&1]

def decide(d,a,b):
    if d<3:raise ValueError('d>=3 required')
    a=[(i,x) for i,x in enumerate(a) if x];b=[(i,x) for i,x in enumerate(b) if x]
    m,r=len(a),len(b)
    if r>m:return None
    P=sorted(set().union(*(primes(x) for _,x in a))) if a else []
    av=[[v(x,p) for _,x in a] for p in P];bv=[[v(x,p) for _,x in b] for p in P]
    @lru_cache(None)
    def local(A,B):
        ai,bi=idx(A),idx(B);t=len(bi)
        if len(ai)<(d-1)*(t-1)+1:return False
        for x,y in zip(av,bv):
            xs=sorted(x[i] for i in ai)[:t];ys=sorted(y[i] for i in bi)
            if any(u>w for u,w in zip(xs,ys)):return False
        return True
    @lru_cache(None)
    def solve(A,B):
        if not B:return ()
        if A.bit_count()<B.bit_count():return None
        anchor=B&-B
        for C in masks(B):
            if not C&anchor:continue
            lo=(d-1)*(C.bit_count()-1)+1
            for I in masks(A):
                if I.bit_count()<lo or (A^I).bit_count()<(B^C).bit_count():continue
                if local(I,C):
                    other=solve(A^I,B^C)
                    if other is not None:return ((I,C),)+other
        return None
    sol=solve((1<<m)-1,(1<<r)-1)
    if sol is None:return None
    return [{'source_indices':[a[i][0]+1 for i in idx(A)],'target_indices':[b[i][0]+1 for i in idx(B)]} for A,B in sol]

def test():
    examples=[(4,[30,154,273,715],[1,1],True),(5,[30,154,273,715],[1,1],False),
              (3,[2,3],[1,6],False),(9,[2,3,5,7],[1,1],True),
              (4,[2,3,5,7],[0,1,1],True),(6,[2,3,5],[0,0],True),
              (7,[2,4],[2,4],True),(7,[2,4],[1,4],False)]
    for d,a,b,yes in examples:
        cert=decide(d,a,b);assert (cert is not None)==yes
        print(json.dumps(dict(d=d,a=a,b=b,exists=yes,certificate=cert)))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--d',type=int);ap.add_argument('--a',type=int,nargs='+');ap.add_argument('--b',type=int,nargs='+');z=ap.parse_args()
    if z.d is None:test()
    else:print(json.dumps(decide(z.d,z.a,z.b)))
