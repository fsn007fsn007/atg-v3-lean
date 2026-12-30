#!/usr/bin/env python3
"""Independent certificate checker, Python standard library only."""
from pathlib import Path
from itertools import product
import math,json,time,sys
def verify(path):
    data=json.loads(Path(path).read_text());start=time.monotonic();n=0;eq=0;max_bits=0;nonunit=0;stats={}
    for c in data['cases']:
        d,a,b,A=c['d'],c['a'],c['b'],c['mats'];r,m=len(b),len(a)
        assert all(a) and all(b) and len(A)==d
        assert all(len(M)==r and all(len(row)==m for row in M) for M in A)
        assert all(type(z)==int for M in A for row in M for z in row)
        for ix in product(range(r),repeat=d):
            x=sum(a[j]*math.prod(A[l][i][j] for l,i in enumerate(ix)) for j in range(m))
            assert x==(b[ix[0]] if len(set(ix))==1 else 0)
            eq+=1
        mx=max(abs(z) for M in A for row in M for z in row)
        assert mx==c['max_entry'];max_bits=max(max_bits,mx.bit_length())
        assert r**d==c['tensor_equations']
        nonunit+=int(any(abs(z)>1 for z in b));n+=1
        k=f'd={d},r={r},m={m}';stats[k]=stats.get(k,0)+1
    assert eq==data['exact_tensor_equations']
    return dict(cases=n,nonunit_target_cases=nonunit,tensor_equations=eq,max_entry_bit_length=max_bits,by_configuration=stats,failed_generations=len(data['failures']),seconds=time.monotonic()-start)
if __name__=='__main__':
    res=verify(sys.argv[1] if len(sys.argv)>1 else 'ATG_HEIGHT_III_CERTIFICATES.json')
    Path('ATG_HEIGHT_III_VERIFIED.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2))
