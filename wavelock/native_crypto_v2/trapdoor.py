"""Rejected causal-wave polynomial trapdoor experiment.

Public key is expanded coefficients, never a callable containing secret matrices.
The public inverse below defeats the construction. No KEM API is provided.
"""
from secrets import randbelow
from itertools import product
from dataclasses import dataclass
import numpy as np
from wavelock.curvature_capacity_v1 import spec
from .field import P, inverse, matvec


def _matrix(n):
    while True:
        a = np.array([[randbelow(P) for _ in range(n)] for _ in range(n)], dtype=np.int64)
        try:
            return a, inverse(a)
        except ValueError:
            pass


def _causal(u):
    out = []
    for i, x in enumerate(u):
        a = int(u[i-1]) if i else 0
        b = int(u[i-2]) if i>1 else 0
        out.append((int(x)+spec.D*(a-b)**2-spec.A*a**3)%P)
    return out


@dataclass(frozen=True)
class PublicMap:
    n: int
    # Sorted monomials (tuple of variable indices, length 1..3) and coefficient vectors.
    terms: tuple

    def evaluate(self,x):
        if len(x)!=self.n or any(type(v) is not int or not 0<=v<P for v in x):
            raise ValueError("invalid field vector")
        out=[0]*self.n
        for monomial, coeff in self.terms:
            m=1
            for j in monomial:
                m=m*x[j]%P
            out=[(v+m*c)%P for v,c in zip(out,coeff)]
        return tuple(out)


@dataclass(frozen=True)
class SecretMap:
    a_inv: tuple
    b_inv: tuple

    def invert(self, y):
        z=matvec(self.b_inv,y).tolist()
        u=[]
        for value in z:
            a=u[-1] if u else 0
            b=u[-2] if len(u)>1 else 0
            u.append((value-spec.D*(a-b)**2+spec.A*a**3)%P)
        return tuple(matvec(self.a_inv,u).tolist())


def generate(n=4):
    if type(n) is not int or not 2<=n<=8:
        raise ValueError("bounded research dimension 2..8")
    a,ai=_matrix(n)
    b,bi=_matrix(n)
    coeff={}
    def add(m,i,k):
        v=coeff.setdefault(tuple(sorted(m)),[0]*n)
        for j in range(n):
            v[j]=(v[j]+int(b[j,i])*k)%P
    for i in range(n):
        for j in range(n):
            add((j,),i,int(a[i,j]))
        if not i:
            continue
        prev=[int(c) for c in a[i-1]]
        delta=[c-(int(a[i-2,j]) if i>1 else 0) for j,c in enumerate(prev)]
        for j,k in product(range(n),repeat=2):
            add((j,k),i,spec.D*delta[j]*delta[k])
        for j,k,l in product(range(n),repeat=3):
            add((j,k,l),i,-spec.A*prev[j]*prev[k]*prev[l])
    terms=tuple((m,tuple(c)) for m,c in sorted(coeff.items()) if any(c))
    return PublicMap(n,terms),SecretMap(tuple(map(tuple,ai.tolist())),tuple(map(tuple,bi.tolist())))


def public_inverse(public, y):
    """J=BA is the degree-one coefficient matrix; n public iterations suffice."""
    n=public.n
    if len(y)!=n or any(type(v) is not int or not 0<=v<P for v in y):
        raise ValueError("invalid ciphertext")
    j=np.zeros((n,n),dtype=np.int64)
    for m,c in public.terms:
        if len(m)==1:
            j[:,m[0]]=c
    ji=inverse(j)
    x=(0,)*n
    for _ in range(n):
        fx=public.evaluate(x)
        correction=matvec(ji,[(a-b)%P for a,b in zip(y,fx)]).tolist()
        x=tuple((a+b)%P for a,b in zip(x,correction))
    return x
