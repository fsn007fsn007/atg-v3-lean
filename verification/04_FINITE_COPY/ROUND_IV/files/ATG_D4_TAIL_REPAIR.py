#!/usr/bin/env python3
"""Exact tail cleanup and artificially critical mean stress test.
Actual occupancy sizes are dominated by the lifted histogram with SAME N slots.
The full asymptotic proof is in the paper (doi:10.5281/zenodo.25802873). No floating point arithmetic.
"""
import pathlib,sys,json,time
from collections import Counter
from math import comb
# Self-contained rather than depending on round I.
if hasattr(sys,'set_int_max_str_digits'):sys.set_int_max_str_digits(0)

def reverse_sum(H):
    a=H.copy();b=H.copy();A=sorted(s for s,c in H.items() if c);B=A[::-1];i=j=0;out=Counter()
    while i<len(A) and j<len(B):
        x,y=A[i],B[j];z=min(a[x],b[y]);a[x]-=z;b[y]-=z
        if z:out[x+y]+=z
        if not a[x]:i+=1
        if not b[y]:j+=1
    assert not any(a.values()) and not any(b.values())
    return out

def lift(k,w,N):
    # delta=k/2-E[S]. Raise exactly floor(N delta) entries by 1,
    # distributing integer rounding errors across size bins.
    dd=k*N-2*sum(s*c for s,c in enumerate(w))
    assert dd>=0
    shift,rem=divmod(dd,2*N)
    up=[rem*c//(2*N) for c in w];left=rem//2-sum(up)
    for s,c in enumerate(w):
        if left and rem*c%(2*N) and up[s]<c:up[s]+=1;left-=1
    assert not left
    h=Counter()
    for s,c in enumerate(w):
        h[s+shift]+=c-up[s];h[s+shift+1]+=up[s]
    assert sum(h.values())==N
    assert 0<=k*N-2*sum(s*c for s,c in h.items())<=1
    return h,dd

def cleanup(k,w,N,A=None,B=None,T2=25):
    # Use variance after integer shift + continuous Bernoulli lift;
    # its mean is exactly k/2. A,B retained for old caller compatibility.
    H,dd=lift(k,w,N)
    # Var X numerator over N^2, plus alpha(1-alpha)
    sx=sum(s*c for s,c in enumerate(w));sxx=sum(s*s*c for s,c in enumerate(w))
    rem=dd%(2*N)
    vn=4*(sxx*N-sx*sx)+rem*(2*N-rem)
    vd=4*N*N;assert vn>=0
    # signed doubled deviations, parity k
    d=Counter({2*s-k:c for s,c in H.items() if c})
    tail_patterns=Counter();fail=None
    for t in range(max(abs(x) for x in d),0,-2):
        if t*t*vd<=T2*vn:break
        p,q=d[t],d[-t];c=min(p,q)
        if c:
            tail_patterns[tuple(sorted((t,-t)))]+=c;d[t]-=c;d[-t]-=c
        for sign in (1,-1):
            c=d[sign*t]
            if not c:continue
            u=t//3
            if u%2!=k%2:u-=1
            if u<0 or u>=t:fail=('small_t',t);break
            more=(t-3*u)//2
            assert 0<=more<=2
            triple=[u]*(3-more)+[u+2]*more
            assert sum(triple)==t
            need=Counter(-sign*v for v in triple)
            if any(d[v]<c*x for v,x in need.items()):
                fail=('stock',t,sign,tuple(triple));break
            d[sign*t]-=c
            for v,x in need.items():d[v]-=c*x
            tail_patterns[tuple(sorted([sign*t]+[-sign*v for v in triple]))]+=c
        if fail:break
    # Validate all tail blocks exactly, even if attempted cleanup failed.
    assert all(c>=0 for c in d.values())
    recovered=Counter(d)
    for P,c in tail_patterns.items():
        assert len(P) in (2,4) and sum(P)==0 and c>0
        for x in P:recovered[x]+=c
    assert {x:c for x,c in recovered.items() if c}=={2*s-k:c for s,c in H.items() if c}
    if fail:return dict(status='tail_stock_failure',detail=fail)
    rem=Counter({(x+k)//2:c for x,c in d.items() if c})
    P=reverse_sum(rem) if rem else Counter()
    PP=reverse_sum(P) if P else Counter()
    good=not PP or max(PP)<=2*k
    central=(not P) or min(P)>=k-1 and max(P)<=k+1
    # At exact/near mean, central +/-1 criterion implies success.
    if central:assert good
    return dict(status='success' if good else 'central_failure',central_band=central,
                tail_types=len(tail_patterns),tail_slots=sum(len(p)*c for p,c in tail_patterns.items()),
                remaining_slots=sum(rem.values()),pair_min=min(P) if P else None,pair_max=max(P) if P else None)
def main(K=750,T2=25):
    start=time.monotonic();onto=[1];n=0;res=[];status=Counter();maxbits=0
    for k in range(2,K+1):
        while k**(n+1)<=2*(k-1)**(n+1):
            n+=1;onto=[0]+[s*((onto[s] if s<len(onto) else 0)+onto[s-1]) for s in range(1,len(onto)+1)]
        N=k**n;w=[comb(k,s)*x for s,x in enumerate(onto)]
        assert sum(w)==N
        # Lift to critical mean also for k small (procedure can legitimately fail).
        r=cleanup(k,w,N,(k-1)**n,(k-2)**n,T2)
        status[r['status']]+=1
        if r['status']=='success' and r['central_band']:status['central_band']+=1
        for x in ['tail_slots','remaining_slots']:
            if x in r:r[x]=str(r[x])
        r.update(k=k,n=n);res.append(r)
        if k%100==0:print(k,status,round(time.monotonic()-start,2),flush=True)
    out=dict(kmax=K,T_squared_numerator_over_4=T2,status=dict(status),seconds=time.monotonic()-start,rows=res)
    pathlib.Path('ATG_D4_TAIL_REPAIR_RESULTS.json' if T2==25 else f'ATG_D4_TAIL_REPAIR_T2_{T2}_RESULTS.json').write_text(json.dumps(out,indent=2))
    print('FINAL',status,out['seconds'],flush=True)
if __name__=='__main__':main(int(sys.argv[1]) if len(sys.argv)>1 else 750,int(sys.argv[2]) if len(sys.argv)>2 else 25)
