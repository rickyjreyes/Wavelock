"""Rejected separable noncommutative wave-stencil key agreement.

The public conjugates admit a polynomial-time intertwiner attack. This module
implements the candidate only as a negative control, not a usable KEM.
"""
from secrets import randbelow
import numpy as np
from wavelock.curvature_capacity_v1 import spec
from wavelock.native_crypto_v2.field import P, inverse, matvec


def mul(a,b):
    a=np.asarray(a,dtype=np.int64)%P; b=np.asarray(b,dtype=np.int64)%P
    return np.stack([matvec(a,b[:,i]) for i in range(b.shape[1])],axis=1)


def conjugate(s,g):
    return mul(mul(s,g),inverse(s))


def stencil(n):
    if type(n) is not int or not 2<=n<=4:
        raise ValueError("research lattice side 2..4")
    g=np.zeros((n*n,n*n),dtype=np.int64)
    for i in range(n*n):
        r,c=divmod(i,n)
        g[i,i]=(1-4*spec.D+3*(i+1)**2)%P
        for rr,cc in ((r-1,c),(r+1,c),(r,c-1),(r,c+1)):
            if 0<=rr<n and 0<=cc<n:
                g[i,rr*n+cc]=spec.D
    return g


def _random_invertible(n):
    while True:
        a=np.array([[randbelow(P) for _ in range(n)] for _ in range(n)],dtype=np.int64)
        try:
            inverse(a)
            return a
        except ValueError:
            pass


def keygen(n):
    g=stencil(n)
    s=np.kron(_random_invertible(n),np.eye(n,dtype=np.int64))
    return s,conjugate(s,g)


def encapsulate_experiment(n,public):
    g=stencil(n)
    t=np.kron(np.eye(n,dtype=np.int64),_random_invertible(n))
    return conjugate(t,public),conjugate(t,g)


def decapsulate_experiment(secret,ciphertext):
    return conjugate(secret,ciphertext)


def _nullspace(a):
    a=np.asarray(a,dtype=np.int64)%P
    rows,n=a.shape; pivots=[]; r=0
    for j in range(n):
        candidates=np.flatnonzero(a[r:,j])
        if not len(candidates):
            continue
        i=r+int(candidates[0]); a[[r,i]]=a[[i,r]]
        a[r]=a[r]*pow(int(a[r,j]),-1,P)%P
        factors=a[:,j].copy(); factors[r]=0
        a=(a-factors[:,None]*a[r])%P
        pivots.append(j); r+=1
        if r==rows:
            break
    basis=[]
    for j in range(n):
        if j in pivots:
            continue
        v=np.zeros(n,dtype=np.int64); v[j]=1
        for i,k in enumerate(pivots):
            v[k]=-a[i,j]%P
        basis.append(v)
    return basis


def recover_public_shared(n,public,ciphertext):
    """Solve public A(S'⊗I)=(S'⊗I)G, then conjugate ciphertext."""
    g=stencil(n); eye=np.eye(n,dtype=np.int64); columns=[]
    for i in range(n*n):
        e=np.zeros((n,n),dtype=np.int64); e.flat[i]=1
        x=np.kron(e,eye)
        columns.append((mul(public,x)-mul(x,g)).reshape(-1)%P)
    basis=_nullspace(np.stack(columns,axis=1))
    if not basis:
        raise ValueError("no intertwiner")
    # The genuine secret is in this linear space; determinant is a nonzero
    # polynomial of degree n. A random combination fails with prob <= n/P.
    for _ in range(16):
        coeff=np.array([randbelow(P) for _ in basis],dtype=np.int64)
        surrogate=np.sum(np.stack(basis)*coeff[:,None]%P,axis=0,dtype=np.int64)%P
        x=np.kron(surrogate.reshape(n,n),eye)
        try:
            return conjugate(x,ciphertext)
        except ValueError:
            continue
    raise RuntimeError("no invertible surrogate sampled")
