from collections import Counter
import sys,math,time
from pathlib import Path
def combine(a,b):
    A=a.copy();B=b.copy();L=sorted(A);R=sorted(B,reverse=True);i=j=0;out=Counter()
    while i<len(L) and j<len(R):
        x,y=L[i],R[j];c=min(A[x],B[y]);A[x]-=c;B[y]-=c
        if c:out[x+y]+=c
        if not A[x]:i+=1
        if not B[y]:j+=1
    return out
def balanced(a,l):
    b=a.copy();r=None
    while l:
        if l&1:r=b if r is None else combine(r,b)
        l//=2
        if l:b=combine(b,b)
    return r
def binpack(k,N,stock):
    # descending best-fit with N bins, exact batch counts
    bins=Counter({k:N})
    for x in range(k-1,1,-1):
        c=stock[x]
        for b in range(x,k+1):
            if not c:break
            # after adding floor(b/x) copies, residual <x;
            # fill existing bin completely before going to next
            q=b//x
            z=min(bins[b],c//q)
            if z:
                bins[b]-=z;bins[b-q*x]+=z;c-=q*z
            if c and bins[b]:
                bins[b]-=1;bins[b-c*x]+=1;c=0
        if c:return False
    return sum(b*c for b,c in bins.items())<=stock[1]
def scan():
    tot=0;ex=[];fails=[];routes=Counter();start=time.time()
    for k in range(6,51):
        w=[1];N=Q=R=1;n=0;local=Counter()
        while True:
            n+=1;N*=k;Q*=k-1;R*=k-2
            w=[0]+[s*(w[s] if s<len(w) else 0)+(k-s+1)*w[s-1] for s in range(1,min(k,len(w))+1)]
            a=Counter({k-s:c for s,c in enumerate(w) if c})
            if Q>=k*(k-1)//2*R:break
            l=(N+Q-1)//Q
            if l==2:
                if min(balanced(a,l))>=k:local['pair']+=1
                else:fails.append((k,n,l,'pair'))
                continue
            tot+=1
            if min(balanced(a,l))>=k:local['balance']+=1;continue
            stock=Counter({s:c*l for s,c in a.items()})
            if binpack(k,N,stock):local['pack']+=1;continue
            ex.append((k,n,l, float(l*Q/N-1)))
            local['open']+=1
        routes.update(local)
        print(k,n,local,flush=True)
    print('tot',tot,'routes',routes,'pairs fail',fails,'open',len(ex),'seconds',time.time()-start)
    print(ex)
if __name__=='__main__':scan()
