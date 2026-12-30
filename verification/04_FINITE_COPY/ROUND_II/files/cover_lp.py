import math,time,sys
from collections import Counter
from fractions import Fraction
import numpy as np
from scipy.optimize import linprog
from explore import combine,balanced,binpack

def best_pattern(k, sz, cost):
    # DP with saturated state (sum >= k)
    dp=[float('inf')]*(k+1);dp[0]=0; paths=[None]*(k+1)
    for s in range(k):
        for i,x in enumerate(sz):
            t=min(k,s+x);v=dp[s]+cost[i]
            if v<dp[t]-1e-13:
                dp[t]=v;paths[t]=(s,i)
    p=[0]*len(sz);s=k
    while s:
        s0,i=paths[s];p[i]+=1;s=s0
    return tuple(p),dp[k]

def exact_extract(k,N,stock,sz,patterns,x):
    # Float optimizer is only a proposal generator. All counts checked exactly.
    cand=Counter()
    for p,y in zip(patterns,x):
        if y>1e-12:
            f=Fraction(float(y));c=N*f.numerator//f.denominator
            if c:
                pat=tuple((s,t) for s,t in zip(sz,p) if t)
                cand[pat]+=c
    use=Counter()
    for pat,c in cand.items():
        for s,t in pat:use[s]+=c*t
    ratio=min([Fraction(1)]+[Fraction(stock[s],u) for s,u in use.items() if u])
    if ratio<1:
        cand=Counter({p:c*ratio.numerator//ratio.denominator for p,c in cand.items()})
    cand=Counter({p:c for p,c in cand.items() if c})
    if sum(cand.values())<N:return None
    excess=sum(cand.values())-N
    for p in list(cand):
        x=min(excess,cand[p]);cand[p]-=x;excess-=x
        if not cand[p]:del cand[p]
        if not excess:break
    assert verify(k,N,stock,cand)
    return cand

def verify(k,N,stock,cand):
    used=Counter()
    assert sum(cand.values())==N
    for pat,c in cand.items():
        assert c>0 and sum(s*t for s,t in pat)>=k
        for s,t in pat:
            assert 1<=s<k and t>0
            used[s]+=t*c
    assert all(used[s]<=stock[s] for s in used)
    return True

def solve(k,N,stock):
    for low in [1e-8,1e-10,1e-12]:
        sz=sorted(s for s in stock if s and stock[s]/N>=low)
        b=np.array([stock[s]/N for s in sz])
        pat=[tuple((k+s-1)//s if i==j else 0 for j in range(len(sz))) for i,s in enumerate(sz)]
        seen=set(pat)
        for it in range(1000):
            a=np.array(pat,dtype=float).T
            res=linprog(-np.ones(len(pat)), A_ub=a,b_ub=b,bounds=(0,None),method='highs',options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})
            if not res.success:break
            if -res.fun>=1:
                c=exact_extract(k,N,stock,sz,pat,res.x)
                if c:return c,it,float(-res.fun)
            p,cost=best_pattern(k,sz,-res.ineqlin.marginals)
            if p in seen or cost>=1-1e-9:break
            pat.append(p);seen.add(p)
        # print errors only after attempts
    return None,it,float(-res.fun) if res.success else -1

def run():
    import json
    start=time.time();ex=[];closed=[];fails=[]
    for k in range(6,51):
        w=[1];N=Q=R=1;n=0;local=Counter()
        while True:
            n+=1;N*=k;Q*=k-1;R*=k-2
            w=[0]+[s*(w[s] if s<len(w) else 0)+(k-s+1)*w[s-1] for s in range(1,min(k,len(w))+1)]
            a=Counter({k-s:c for s,c in enumerate(w) if c})
            if Q>=k*(k-1)//2*R:break
            l=(N+Q-1)//Q
            if min(balanced(a,l))>=k:continue
            stock=Counter({s:c*l for s,c in a.items()})
            if binpack(k,N,stock):continue
            c,it,f=solve(k,N,stock)
            if c is None:
                fails.append([k,n,l,it,f]);local['open']+=1
                print('OPEN',k,n,l,it,f,flush=True)
            else:
                closed.append(dict(k=k,n=n,l=l,patterns=[[list(map(list,p)),str(x)] for p,x in c.items()],iterations=it))
                local['closed']+=1
        print(k,dict(local),len(closed),len(fails),round(time.time()-start,2),flush=True)
    out=dict(closed=closed,open=fails,seconds=time.time()-start)
    with open('ATG_ROUTING_II_LP_CERT.json','w') as f:json.dump(out,f)
    print('FINAL',len(closed),len(fails),time.time()-start,flush=True)
if __name__=='__main__':run()
