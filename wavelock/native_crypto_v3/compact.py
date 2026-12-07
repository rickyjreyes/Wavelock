"""Experimental compact WOTS-4/Merkle signatures over frozen Candidate B.

No security certification. Seed is external, local DB is not rollback-proof.
"""
from dataclasses import dataclass
from pathlib import Path
from contextlib import closing
from hmac import compare_digest
from wavelock.native_crypto.core import _expand,_key,MAX_FIELD
from wavelock.native_crypto_v1.hash_research import keyed_expand
from wavelock.native_crypto_v2.merkle import _connect,_create_db

CHAINS=133
N=32
ROOT=48
MAX_HEIGHT=6
MAGIC=b"WL-COMPACT-WOTS-v3\0"


def _height(h):
    if type(h) is not int or not 1<=h<=MAX_HEIGHT:
        raise ValueError("height 1..6")


def _i(i):
    return i.to_bytes(4,"big")


def _digits(root,h,index,purpose,message):
    if not isinstance(purpose,bytes) or not 1<=len(purpose)<=64:
        raise ValueError("invalid purpose")
    if not isinstance(message,bytes) or len(message)>MAX_FIELD:
        raise ValueError("invalid message")
    digest=_expand(b"v3-wots-message",(root,bytes([h]),_i(index),purpose,message),32)
    d=[(b>>shift)&3 for b in digest for shift in (6,4,2,0)]
    checksum=sum(3-x for x in d)
    return d+[(checksum>>shift)&3 for shift in (8,6,4,2,0)]


def _secrets(seed,index):
    raw=keyed_expand(seed,b"v3-wots-secret",_i(index)+b"\0",4096)
    raw+=keyed_expand(seed,b"v3-wots-secret",_i(index)+b"\1",CHAINS*N-4096)
    return [raw[i:i+N] for i in range(0,len(raw),N)]


def _chain(index,j,value,start,stop):
    for counter in range(start,stop):
        value=_expand(b"v3-wots-chain",(_i(index),j.to_bytes(2,"big"),bytes([counter]),value),N)
    return value


def _leaf(index,endpoints):
    return _expand(b"v3-wots-leaf",(_i(index),b"".join(endpoints)),ROOT)


def _node(level,index,left,right):
    return _expand(b"v3-wots-node",(bytes([level]),_i(index),left,right),ROOT)


@dataclass(frozen=True)
class Signature:
    index: int
    chains: bytes
    path: tuple


def _valid(sig,h):
    return (type(sig) is Signature and type(sig.index) is int and 0<=sig.index<1<<h
            and isinstance(sig.chains,bytes) and len(sig.chains)==CHAINS*N
            and isinstance(sig.path,tuple) and len(sig.path)==h
            and all(isinstance(x,bytes) and len(x)==ROOT for x in sig.path))


def verify(root,h,message,sig,purpose=b"message"):
    _height(h)
    if not isinstance(root,bytes) or len(root)!=ROOT or not _valid(sig,h):
        return False
    try:
        digits=_digits(root,h,sig.index,purpose,message)
    except ValueError:
        return False
    endpoints=[_chain(sig.index,j,sig.chains[j*N:(j+1)*N],d,3) for j,d in enumerate(digits)]
    val=_leaf(sig.index,endpoints); i=sig.index
    for level,sibling in enumerate(sig.path,1):
        left,right=(sibling,val) if i&1 else (val,sibling)
        i//=2
        val=_node(level,i,left,right)
    return compare_digest(root,val)


def encode(h,sig):
    _height(h)
    if not _valid(sig,h):
        raise ValueError("invalid signature")
    return MAGIC+bytes([h])+_i(sig.index)+sig.chains+b"".join(sig.path)


def decode(data):
    n=len(MAGIC)
    if not isinstance(data,bytes) or not data.startswith(MAGIC) or len(data)<=n:
        raise ValueError("invalid wire")
    h=data[n]; _height(h)
    if len(data)!=n+1+4+CHAINS*N+h*ROOT:
        raise ValueError("invalid wire length")
    i=int.from_bytes(data[n+1:n+5],"big"); p=n+5
    sig=Signature(i,data[p:p+CHAINS*N],tuple(data[j:j+ROOT] for j in range(p+CHAINS*N,len(data),ROOT)))
    if not _valid(sig,h):
        raise ValueError("invalid signature")
    return h,sig


class Signer:
    def __init__(self,seed,height,path,create=False):
        _key(seed); _height(height)
        self._seed=seed; self.height=height; self._path=Path(path).resolve()
        if create and self._path.exists():
            raise FileExistsError(self._path)
        if not create and not self._path.is_file():
            raise ValueError("missing signer ledger")
        leaves=[]
        for i in range(1<<height):
            leaves.append(_leaf(i,[_chain(i,j,s,0,3) for j,s in enumerate(_secrets(seed,i))]))
        levels=[tuple(leaves)]
        for level in range(1,height+1):
            prev=levels[-1]
            levels.append(tuple(_node(level,i//2,prev[i],prev[i+1]) for i in range(0,len(prev),2)))
        self._levels=tuple(levels); self.root=levels[-1][0]
        if create:
            _create_db(self._path,[
                ("CREATE TABLE signer(id INTEGER PRIMARY KEY CHECK(id=1), root BLOB NOT NULL, height INTEGER NOT NULL, next_index INTEGER NOT NULL)",()),
                ("INSERT INTO signer VALUES(1,?,?,0)",(self.root,self.height))],4)
        with closing(_connect(self._path)) as db:
            self._row(db)

    def _row(self,db):
        if db.execute("PRAGMA user_version").fetchone()!=(4,):
            raise ValueError("invalid ledger version")
        rows=db.execute("SELECT id,root,height,next_index FROM signer").fetchall()
        if len(rows)!=1 or rows[0][:3]!=(1,self.root,self.height) or type(rows[0][3]) is not int or not 0<=rows[0][3]<=1<<self.height:
            raise ValueError("ledger identity/index mismatch")
        return rows[0][3]

    def sign(self,message,purpose=b"message"):
        # Validate before burn; all computation thereafter fails closed.
        if not isinstance(message,bytes) or len(message)>MAX_FIELD or not isinstance(purpose,bytes) or not 1<=len(purpose)<=64:
            raise ValueError("invalid message or purpose")
        with closing(_connect(self._path)) as db:
            db.execute("BEGIN IMMEDIATE")
            i=self._row(db)
            if i==1<<self.height:
                raise ValueError("tree exhausted")
            db.execute("UPDATE signer SET next_index=? WHERE id=1",(i+1,))
            db.commit()
        d=_digits(self.root,self.height,i,purpose,message)
        chains=b"".join(_chain(i,j,s,0,stop) for j,(s,stop) in enumerate(zip(_secrets(self._seed,i),d)))
        path=tuple(self._levels[level][(i>>level)^1] for level in range(self.height))
        return Signature(i,chains,path)

    def __reduce_ex__(self,protocol):
        raise TypeError("cannot serialize signer")


def rotation_message(new_root,new_height,context):
    _height(new_height)
    if not isinstance(new_root,bytes) or len(new_root)!=ROOT or not isinstance(context,bytes) or len(context)>4096:
        raise ValueError("invalid rotation")
    return new_root+bytes([new_height])+len(context).to_bytes(4,"big")+context


def authorize_rotation(old,new_root,new_height,context):
    return old.sign(rotation_message(new_root,new_height,context),purpose=b"rotate")


def verify_rotation(old_root,old_height,new_root,new_height,context,sig):
    return verify(old_root,old_height,rotation_message(new_root,new_height,context),sig,purpose=b"rotate")
