#!/usr/bin/env python3
"""Conservative explicit bit-height bound derived from v2 Props 3.3,3.4,3.6.
Unit targets; not the stronger numerical-height bound of Problem 10.3.
"""
import argparse
def bound(d,r,m,M):
    assert d>=3 and r>=2 and m>=(d-1)*(r-1)+1 and M>=1
    e=d-1; nu=m-1+e*(r-1)
    q=(m-1).bit_length()
    A=max(1,M.bit_length())
    c=1+2*nu*(nu+2)
    g=2*nu*(nu+1)*(nu+e+1)
    hB=m*A*(2*c+g*q)
    hY=(2*m+3).bit_length()+hB+m*r*nu*(q+hB)
    return {"bit_log_crt_modulus_upper":hB,"bit_log_node_upper":hY,
            "bit_log_factor_abs_upper":A+(2*m+3*r-3)*hY}
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    for name in ("d","r","m","M"):ap.add_argument(name,type=int)
    a=ap.parse_args();print(bound(a.d,a.r,a.m,a.M))
