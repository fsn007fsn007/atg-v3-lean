#!/usr/bin/env python3
"""Independent same-length stochastic dominance stress for shorter words.
Resample by floor CDF, then lift and use exact tail cleanup.
"""
import json,math,time
from pathlib import Path
from ATG_D4_TAIL_REPAIR import cleanup
def resample(w,N):
    M=sum(w);c=prev=0;out=[]
    for z in w:
        c+=z;f=N*c//M;out.append(f-prev);prev=f
    assert sum(out)==N
    return out
def counts(k,n):
    w=[1]
    for i in range(n):
        w=[0]+[s*(w[s] if s<len(w) else 0)+(k-s+1)*w[s-1] for s in range(1,min(k,len(w))+1)]
    assert sum(w)==k**n
    return w
def run():
    start=time.monotonic();rows=[]
    for k in [31,51,100,250,500,1000]:
        n0=0
        while k**(n0+1)<=2*(k-1)**(n0+1):n0+=1
        base=counts(k,n0-1)
        for n in sorted({k//2+1,(k//2+n0)//2,n0-1}):
            if n>=n0 or n<=k//2:continue
            w=counts(k,n);N=k**n;h=resample(base,N)
            x=y=0
            for s in range(max(len(w),len(h))):
                x+=w[s] if s<len(w) else 0;y+=h[s] if s<len(h) else 0
                assert y<=x
            rec=cleanup(k,h,N);rec.update(k=k,n=n,base_n=n0-1)
            for key in ('tail_slots','remaining_slots'):
                if key in rec:rec[key]=str(rec[key])
            rows.append(rec);print(k,n,rec['status'],rec.get('central_band'),flush=True)
    out=dict(rows=rows,tested=len(rows),success=sum(x['status']=='success' for x in rows),seconds=time.monotonic()-start)
    Path('ATG_D4_RESAMPLE_RESULTS.json').write_text(json.dumps(out,indent=2))
    print(out['tested'],out['success'],out['seconds'])
if __name__=='__main__':run()
