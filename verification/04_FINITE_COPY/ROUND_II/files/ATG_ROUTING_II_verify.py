#!/usr/bin/env python3
"""Independent exact verifier for Alasmari v2 Problem 10.2.

Standard library only; no floating point, NumPy, SciPy, optimizer, previous
round code, or import from the candidate-generation program.
"""
from collections import Counter
from pathlib import Path
import json, argparse, time

def merge(A,B,N):
    # Given two disjoint sets of slots partitioned into N groups, join pairs
    # of groups at opposite ranks in the respective total-size order.
    assert sum(A.values())==sum(B.values())==N
    aa=iter(sorted(A.items()));bb=iter(sorted(B.items(),reverse=True))
    a,ca=next(aa);b,cb=next(bb)
    out=Counter();left=N
    while left:
        assert ca>0 and cb>0
        z=min(ca,cb)
        out[a+b]+=z;ca-=z;cb-=z;left-=z
        if left and not ca:a,ca=next(aa)
        if left and not cb:b,cb=next(bb)
    assert sum(out.values())==N
    assert sum(s*c for s,c in out.items()) == sum(s*c for s,c in A.items())+sum(s*c for s,c in B.items())
    return out

def balanced(A,c,N):
    # Binary doubling creates disjoint copies even when histograms coincide.
    H=A; ans=None; num=0; power=1
    while c:
        if c%2:
            ans=H if ans is None else merge(ans,H,N); num+=power
        c//=2
        if c:H=merge(H,H,N);power*=2
    assert num>0
    return ans

def exact_binpack(k,N,stock):
    # Start with N empty bins with remaining capacity k. Distribute missing
    # sets of size >=2, never overfill, then fill each residual with size-1 slots.
    room=Counter({k:N})
    total=0
    for s in range(k-1,1,-1):
        rem=stock[s]
        for r in range(s,k+1):
            if rem==0:break
            q=r//s
            z=min(room[r],rem//q)
            room[r]-=z;room[r-q*s]+=z;rem-=q*z;total+=q*z*s
            if room[r]>0 and rem>0:
                assert rem<q
                room[r]-=1;room[r-rem*s]+=1;total+=rem*s;rem=0
        if rem:return False
        assert all(c>=0 for c in room.values()) and sum(room.values())==N
    need=sum(r*c for r,c in room.items())
    assert need+total==k*N
    return need<=stock[1]

def check_saved(k,n,c,N,stock,rec):
    assert (rec['k'],rec['n'],rec['l'])==(k,n,c)
    used=Counter();groups=0;seen=set()
    for p,m in rec['patterns']:
        m=int(m);p=tuple(tuple(x) for x in p)
        assert m>0 and p not in seen;seen.add(p)
        assert all(isinstance(s,int) and isinstance(t,int) and 1<=s<k and t>0 for s,t in p)
        assert len({s for s,t in p})==len(p)
        assert sum(s*t for s,t in p)>=k
        groups+=m
        for s,t in p:used[s]+=t*m
    assert groups==N
    assert all(used[s]<=stock[s] for s in used)
    return True

def run(path,klo=6,khi=50):
    data=json.loads(Path(path).read_text())
    saved={(r['k'],r['n']):r for r in data['closed']}
    assert len(saved)==len(data['closed'])
    checked=set();counts=Counter();frontiers={};start=time.monotonic()
    for k in range(klo,khi+1):
        n=0;N=Q=R=1;w=[1]; local=Counter()
        while True:
            n+=1;N*=k;Q*=k-1;R*=k-2
            if Q>=k*(k-1)//2*R:
                # v2 Theorem 1.8(i): this inequality persists for all larger n.
                frontiers[str(k)]={'analytic_from_n':n,**dict(local)}
                break
            w=[0]+[s*(w[s] if s<len(w) else 0)+(k-s+1)*w[s-1] for s in range(1,min(k,len(w))+1)]
            assert sum(w)==N
            H=Counter({k-s:x for s,x in enumerate(w) if x})
            assert sum(s*x for s,x in H.items())==k*Q
            c=(N+Q-1)//Q
            assert (c-1)*Q<N<=c*Q
            stock=Counter({s:c*x for s,x in H.items()})
            if min(balanced(H,c,N))>=k:
                method='pair' if c==2 else 'balance'
            elif exact_binpack(k,N,stock):
                method='binpack'
            elif (k,n) in saved and check_saved(k,n,c,N,stock,saved[k,n]):
                method='certificate';checked.add((k,n))
            else:
                method='open'
            local[method]+=1
        counts.update(local)
    assert checked=={t for t in saved if klo<=t[0]<=khi}
    result={'klo':klo,'khi':khi,'finite_cases':sum(counts.values()),'counts':dict(counts),'frontiers':frontiers,'seconds':time.monotonic()-start}
    print(json.dumps(result,indent=2))
    if klo==6 and khi==50:
        assert counts['open']==0
        assert counts['pair']==834 and counts['balance']==5431 and counts['binpack']==428 and counts['certificate']==675
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--cert',default='ATG_ROUTING_II_LP_CERT.json');ap.add_argument('--out',default='ATG_ROUTING_II_VERIFIED.json');a=ap.parse_args()
    result=run(a.cert)
    Path(a.out).write_text(json.dumps(result,indent=2))
