#!/usr/bin/env python3
"""Independent, exact verification of the exploratory 51..100 FRONTIER run.
No assertion that arbitrary integer packings descend to earlier n."""
from collections import Counter
from pathlib import Path
import json,time
from ATG_ROUTING_II_verify import balanced,exact_binpack,check_saved

def run():
    data=json.loads(Path('ATG_ROUTING_II_EXTEND.json').read_text())
    rr={(k,n):(c,method) for k,n,c,method in data['rows']}
    cert={(r['k'],r['n']):r for r in data['certificates']}
    assert len(rr)==len(data['rows']) and len(cert)==len(data['certificates'])
    counts=Counter();fail=[];all2=[];seen=set();seen_cert=set();start=time.monotonic()
    for k in range(data['lo'],data['hi']+1):
        n=0;N=Q=R=1;w=[1];last=None
        def test(info):
            if info is None:return
            n,N,Q,w,c=info
            c1,method=rr[k,n];assert c1==c;seen.add((k,n))
            H=Counter({k-s:x for s,x in enumerate(w) if x});stock=Counter({s:c*x for s,x in H.items()})
            assert sum(H.values())==N and sum(s*x for s,x in H.items())==k*Q
            if method=='balance':assert min(balanced(H,c,N))>=k
            elif method=='binpack':assert exact_binpack(k,N,stock)
            elif method=='certificate':
                assert check_saved(k,n,c,N,stock,cert[k,n]);seen_cert.add((k,n))
            elif method=='routing_failure':
                assert c==2 and min(balanced(H,c,N))<k
                fail.append([k,n])
            else:raise AssertionError(method)
            counts[method]+=1
        while True:
            n+=1;N*=k;Q*=k-1;R*=k-2
            if Q>=k*(k-1)//2*R:
                test(last);break
            w=[0]+[s*(w[s] if s<len(w) else 0)+(k-s+1)*w[s-1] for s in range(1,min(k,len(w))+1)]
            c=(N+Q-1)//Q
            if c==2:
                H=Counter({k-s:x for s,x in enumerate(w) if x})
                if min(balanced(H,c,N))<k:all2.append([k,n])
            if last is not None and c!=last[4]:test(last)
            last=(n,N,Q,w,c)
    assert seen==set(rr) and seen_cert==set(cert)
    assert counts==Counter(data['counts']) and fail==data['routing_failures']
    result=dict(range=[data['lo'],data['hi']],counts=dict(counts),frontier_cases=len(seen),routing_failures_frontier=fail,all_two_copy_failures=all2,seconds=time.monotonic()-start)
    print(json.dumps(result,indent=2))
    Path('ATG_ROUTING_II_EXTEND_VERIFIED.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':run()
