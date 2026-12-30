from collections import Counter
from explore import balanced,binpack
from cover_lp import solve
import json,time
def run(lo,hi):
    closed=[];rows=[];fails=[];routing_fails=[];counts=Counter();start=time.monotonic()
    for k in range(lo,hi+1):
        n=0;N=Q=R=1;w=[1];local=Counter();last=None
        def test(info):
            if info is None:return
            n,N,Q,w,c=info
            H=Counter({k-s:x for s,x in enumerate(w) if x})
            stock=Counter({s:x*c for s,x in H.items()})
            if min(balanced(H,c))>=k:method='balance'
            elif c==2:
                # This criterion is also necessary in the two-copy regime.
                method='routing_failure';routing_fails.append([k,n])
            elif binpack(k,N,stock):method='binpack'
            else:
                cert,it,f=solve(k,N,stock)
                if cert:
                    method='certificate'
                    closed.append(dict(k=k,n=n,l=c,patterns=[[list(map(list,p)),str(x)] for p,x in cert.items()],iterations=it))
                else:
                    method='open';fails.append([k,n,c,it,f])
                    print('OPEN',k,n,c,it,f,flush=True)
            local[method]+=1
            rows.append([k,n,c,method])
        while True:
            n+=1;N*=k;Q*=k-1;R*=k-2
            if Q>=k*(k-1)//2*R:
                test(last);break
            w=[0]+[s*(w[s] if s<len(w) else 0)+(k-s+1)*w[s-1] for s in range(1,min(k,len(w))+1)]
            c=(N+Q-1)//Q
            if last is not None and c!=last[4]:test(last)
            last=(n,N,Q,w,c)
        counts.update(local)
        print(k,dict(local),'total',dict(counts),'seconds',round(time.monotonic()-start,2),flush=True)
        # checkpoint every k
        with open('ATG_ROUTING_II_EXTEND.json','w') as f:json.dump(dict(lo=lo,hi=k,rows=rows,certificates=closed,open=fails,routing_failures=routing_fails,counts=dict(counts),seconds=time.monotonic()-start),f)
    print('FINAL',dict(counts),time.monotonic()-start,flush=True)
if __name__=='__main__':run(51,100)
