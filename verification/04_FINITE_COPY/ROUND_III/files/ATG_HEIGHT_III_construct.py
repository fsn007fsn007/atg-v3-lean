#!/usr/bin/env python3
"""Experimental small-height moment construction (exact certificate verification).
For m>=8H, H=(d-1)(r-1)+1. Uses practical, smaller sampling constants
than the proof; verifies success by integer HNF and full tensor identity.
No floating-point numerical optimization.
"""
import math,random,json,time,argparse
from collections import Counter
from fractions import Fraction
from pathlib import Path
from itertools import product
from sympy import Matrix,ZZ,factorint,primerange
from sympy.matrices.normalforms import hermite_normal_form

def vp(a,p):
    if not a:raise ValueError('nonzero weights required')
    q=0
    while a%p==0:a//=p;q+=1
    return q
def gbinom(n,k):
    if n>=0:return math.comb(n,k) if n>=k else 0
    return (-1)**k*math.comb(-n+k-1,k)
def z(t,r):return [gbinom(t,i)*gbinom(r-1-t,r-1-i) for i in range(r)]
def v(t,H):return [gbinom(t,i) for i in range(H)]
def crt_pair(a,B,x,power):
    return a+B*((x-a)*pow(B,-1,power)%power)
def build_residues(a,b,d,r):
    m=len(a);h=(d-1)*(r-1);H=h+1
    P=set()
    for x in a:P.update(int(p) for p in factorint(abs(x)))
    P.update(int(p) for p in primerange(2,H+1))
    B=1;res=[0]*m;bad=[]
    for p in sorted(P):
        val=[vp(x,p) for x in a]
        order=sorted(range(m),key=lambda j:(val[j],j))
        bo=sorted(range(r),key=lambda i:(vp(b[i],p),i))
        assert all(val[order[j]]<=vp(b[i],p) for j,i in enumerate(bo))
        if p>H and 2*sum(x==0 for x in val)>=m:continue
        Hp=val[order[H-1]]
        mod=p**(Hp+vp(math.factorial(h),p)+1)
        target=[0]*m
        for j,i in enumerate(bo):target[order[j]]=i
        for j in range(r,H):target[order[j]]=j
        res=[crt_pair(x,B,y,mod) for x,y in zip(res,target)]
        B*=mod
        bad.append([p,Hp,mod])
    return B,res,bad

def verify(a,b,mats):
    m=len(a);r=len(b);d=len(mats)
    assert all(len(A)==r and all(len(row)==m for row in A) for A in mats)
    for inds in product(range(r),repeat=d):
        expected=b[inds[0]] if len(set(inds))==1 else 0
        assert sum(a[j]*math.prod(mats[l][i][j] for l,i in enumerate(inds)) for j in range(m))==expected
    return True

def egcd(a,b):
    if b and a%b==0:return 0,1 if b>0 else -1,abs(b)
    if a and b%a==0:return 1 if a>0 else -1,0,abs(a)
    g,u,v=0,0,0
    aa,bb=abs(a),abs(b);s,t=1,0;u,v=0,1
    while bb:
        q=aa//bb;aa,bb=bb,aa-q*bb;s,u=u,s-q*u;t,v=v,t-q*v
    return s*(1 if a>=0 else -1),t*(1 if b>=0 else -1),aa

def small_lattice_solutions(W,rhs,pivots):
    H,m=W.shape;A=W[:,pivots];delta=abs(int(A.det()));assert delta
    J=[j for j in range(m) if j not in pivots];Ainv=A.inv()
    # Column elimination in lattice plus original minor determinant * Z^H.
    # The latter is already contained in W Z^m by the adjugate identity.
    # All upper entries may be reduced mod delta; this controls coefficient
    # swell without changing the lattice with the unused delta*e_i columns.
    cols=[[int(W[i,j])%delta for i in range(H)] for j in range(m)]
    reps=[[int(j==z)%delta for z in range(m)] for j in range(m)]
    C=[];R=[]
    for i in range(H-1,-1,-1):
        p=[0]*H;p[i]=delta;pr=[0]*m
        for j,c in enumerate(cols):
            if not c[i]:continue
            a,b=p[i],c[i];u,v,g=egcd(a,b)
            assert u*a+v*b==g and g>0
            cr=reps[j];pp=p[:];rr=pr[:]
            p=[(u*x+v*y)%delta if k<i else (u*x+v*y) for k,(x,y) in enumerate(zip(pp,c))]
            cnew=[((-b//g)*x+(a//g)*y)%delta if k<i else ((-b//g)*x+(a//g)*y) for k,(x,y) in enumerate(zip(pp,c))]
            pr=[(u*x+v*y)%delta for x,y in zip(rr,cr)]
            reps[j]=[((-b//g)*x+(a//g)*y)%delta for x,y in zip(rr,cr)]
            cols[j]=cnew
            assert p[i]==g and all(x==0 for x in cnew[i:])
        C.append(p);R.append(pr)
    assert all(not any(c) for c in cols)
    C.reverse();R.reverse();G=Matrix(C).T
    assert abs(int(G.det()))==abs(int(hermite_normal_form(W,D=delta).det()))
    assert all((int(x)-int(y))%delta==0 for x,y in zip(W*Matrix(R).T,G))
    assert all(x.is_Integer for x in G.inv()*W)
    Gi=G.inv();X=[]
    for y in rhs:
        eta=Gi*y
        if any(not x.is_Integer for x in eta):return None
        x=Matrix(R).T*eta
        out=[0]*m
        for j in J:out[j]=int(x[j])%delta
        rr=Ainv*(y-W*Matrix(out));assert all(x.is_Integer for x in rr)
        for j,u in zip(pivots,rr):out[j]=int(u)
        assert W*Matrix(out)==y
        K=max(abs(int(z0)) for z0 in W);Y=max(abs(int(z0)) for z0 in y)
        assert max(map(abs,out))<=math.factorial(H)*(K**(H-1)*Y+m*K**H)
        X.append(out)
    return X,delta

def solve(d,a,b,rng,sample=40,max_tries=30):
    m=len(a);r=len(b);h=(d-1)*(r-1);H=h+1
    assert m>=8*H and r>=2 and d>=2 and all(a) and all(b)
    B,res,bad=build_residues(a,b,d,r)
    if B.bit_length()>512:raise ValueError('experimental cap on CRT modulus')
    for attempt in range(1,max_tries+1):
        t=[x+B*rng.randrange(sample) for x in res]
        W=Matrix(H,m,lambda i,j:a[j]*gbinom(t[j],i))
        rhs=[Matrix([b[i]*x for x in v(i,H)]) for i in range(r)]
        pivots=[];seen=set()
        for j,x in enumerate(t):
            if x not in seen:
                pivots.append(j);seen.add(x)
                if len(pivots)==H:break
        if len(pivots)<H:continue
        result=small_lattice_solutions(W,rhs,pivots)
        if result is None:continue
        X,delta=result
        Z=[[z(tj,r)[i] for tj in t] for i in range(r)]
        mats=[X]+[Z]*(d-1)
        assert verify(a,b,mats)
        return dict(d=d,a=a,b=b,crt_modulus=str(B),bad_primes=bad,attempts=attempt,
                    nodes=t,mats=mats,max_entry=max(abs(x) for A in mats for row in A for x in row),
                    tensor_equations=r**d,det_minor=str(delta))
    return None

def run():
    rng=random.Random(23623);start=time.monotonic();certs=[];fails=[]
    configs=[(2,2,16,8),(3,2,24,8),(4,2,32,8),(5,2,40,6),(3,3,40,8),(4,3,56,6)]
    for d,r,m,num in configs:
        for i in range(num):
            # Design dense prime support (rare units at p) in alternating
            # cases, including arbitrary nonzero signed target weights.
            if i%2==0:
                a=[1]*m
                for p in [2,3,5,7,11,13]:
                    unit=set(rng.sample(range(m),r+(i%3)))
                    for j in range(m):
                        if j not in unit:a[j]*=p**rng.randint(1,2)
                for j in range(m):
                    if rng.randrange(3)==0:a[j]*=-1
                b=[1]*r
            else:
                a=[rng.randint(1,100000) for j in range(m)]
                # Multiplying all weights by 30 makes local targets divisible,
                # to exercise the nonunit generalization.
                if i%4==1:a=[30*x for x in a];b=[30]*(r-1)+[-60]
                else:b=[1]*r
                # Guarantee local match by planting r coprime unit values;
                # for weighted target use equally many copies of 30.
                for j in rng.sample(range(m),r):a[j]=(30 if i%4==1 else 1)*(-1 if j%2 else 1)
            try:
                rec=solve(d,a,b,rng)
            except Exception as e:
                fails.append(dict(d=d,r=r,m=m,i=i,error=repr(e)));print('FAIL',fails[-1],flush=True);continue
            if not rec:
                fails.append(dict(d=d,r=r,m=m,i=i,error='sampling limit'));continue
            certs.append(rec)
            print(d,r,m,i,'attempts',rec['attempts'],'max bit',rec['max_entry'].bit_length(),'elapsed',round(time.monotonic()-start,2),flush=True)
    data=dict(seed=23623,cases=certs,failures=fails,seconds=time.monotonic()-start,
              exact_tensor_equations=sum(x['tensor_equations'] for x in certs))
    Path('ATG_HEIGHT_III_CERTIFICATES.json').write_text(json.dumps(data,indent=2))
    print('FINAL',len(certs),len(fails),data['exact_tensor_equations'],data['seconds'],flush=True)
if __name__=='__main__':run()
