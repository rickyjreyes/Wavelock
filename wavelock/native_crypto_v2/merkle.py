"""Bounded many-message native Lamport/Merkle research signer.

Seed supplied by caller; never persisted in the local SQLite state.
A single durable DB per seed/root is required. Not rollback resistant.
"""
from dataclasses import dataclass
from contextlib import closing
from pathlib import Path
import sqlite3
from hmac import compare_digest
from wavelock.native_crypto import ots
from wavelock.native_crypto.core import _expand, _key, MAX_FIELD
from wavelock.native_crypto_v1.hash_research import keyed_expand

ROOT_BYTES=48
MAX_HEIGHT=3
MAGIC=b"WL-MERKLE-v2\x00"


def _height(height):
    if type(height) is not int or not 1<=height<=MAX_HEIGHT:
        raise ValueError("height must be 1..3")


def _index(i):
    return i.to_bytes(4,"big")


def _secrets(seed,i):
    raw=b"".join(keyed_expand(seed,b"v2-merkle-leaf-secrets",_index(i)+bytes([j]),4096)
                 for j in range(4))
    return tuple(raw[j:j+32] for j in range(0,len(raw),32))


def _public(secrets):
    return b"".join(ots._commit(i,x) for i,x in enumerate(secrets))


def _leaf(i,public):
    return _expand(b"v2-merkle-leaf",(_index(i),public[:8192],public[8192:]),ROOT_BYTES)


def _node(level,i,left,right):
    return _expand(b"v2-merkle-node",(bytes([level]),_index(i),left,right),ROOT_BYTES)


def _message(root,height,i,message):
    return _expand(b"v2-merkle-message",(root,bytes([height]),_index(i),message),32)


@dataclass(frozen=True)
class Signature:
    index: int
    public: bytes
    path: tuple
    ots_signature: bytes


def _valid_signature(sig,height):
    return (type(sig) is Signature and type(sig.index) is int and 0<=sig.index<1<<height
            and isinstance(sig.public,bytes) and len(sig.public)==ots.PUBLIC_BYTES
            and type(sig.path) is tuple and len(sig.path)==height
            and all(isinstance(x,bytes) and len(x)==ROOT_BYTES for x in sig.path)
            and isinstance(sig.ots_signature,bytes) and len(sig.ots_signature)==ots.SIGNATURE_BYTES)


def verify(root,height,message,sig):
    _height(height)
    if (not isinstance(root,bytes) or len(root)!=ROOT_BYTES
            or not isinstance(message,bytes) or len(message)>MAX_FIELD
            or not _valid_signature(sig,height)):
        return False
    i=sig.index
    val=_leaf(i,sig.public)
    for level,sibling in enumerate(sig.path,1):
        left,right=(sibling,val) if i&1 else (val,sibling)
        i//=2
        val=_node(level,i,left,right)
    return compare_digest(val,root) and ots.verify(
        sig.public,_message(root,height,sig.index,message),sig.ots_signature)


def encode_signature(height,sig):
    _height(height)
    if not _valid_signature(sig,height):
        raise ValueError("malformed signature")
    return (MAGIC+bytes([height])+_index(sig.index)+sig.public+
            b"".join(sig.path)+sig.ots_signature)


def decode_signature(wire):
    p=len(MAGIC)
    if not isinstance(wire,bytes) or not wire.startswith(MAGIC) or len(wire)<=p:
        raise ValueError("invalid signature wire")
    height=wire[p]; _height(height); p+=1
    if len(wire)!=p+4+ots.PUBLIC_BYTES+height*ROOT_BYTES+ots.SIGNATURE_BYTES:
        raise ValueError("invalid signature length")
    i=int.from_bytes(wire[p:p+4],"big"); p+=4
    public=wire[p:p+ots.PUBLIC_BYTES]; p+=ots.PUBLIC_BYTES
    path=tuple(wire[p+j*ROOT_BYTES:p+(j+1)*ROOT_BYTES] for j in range(height))
    p+=height*ROOT_BYTES
    sig=Signature(i,public,path,wire[p:])
    if not _valid_signature(sig,height):
        raise ValueError("malformed signature")
    return height,sig


def _connect(path):
    db=sqlite3.connect(path.as_uri()+"?mode=rw",uri=True,timeout=30,isolation_level=None)
    try:
        db.execute("PRAGMA synchronous=FULL")
        return db
    except Exception:
        db.close()
        raise


def _create_db(path,ddl,version):
    with path.open("xb"):
        pass
    with closing(_connect(path)) as db:
        db.execute("BEGIN IMMEDIATE")
        for statement,args in ddl:
            db.execute(statement,args)
        db.execute(f"PRAGMA user_version={version}")
        db.commit()


class Signer:
    def __init__(self,seed,height,path,create=False):
        _key(seed); _height(height)
        self._seed=seed
        self._height=height
        self._path=Path(path).resolve()
        if not create and not self._path.is_file():
            raise ValueError("missing signing ledger")
        self._publics=tuple(_public(_secrets(seed,i)) for i in range(1<<height))
        levels=[tuple(_leaf(i,p) for i,p in enumerate(self._publics))]
        for level in range(1,height+1):
            prev=levels[-1]
            levels.append(tuple(_node(level,i//2,prev[i],prev[i+1])
                                for i in range(0,len(prev),2)))
        self._levels=tuple(levels)
        self._root=levels[-1][0]
        if create:
            _create_db(self._path,[
                ("CREATE TABLE signer (id INTEGER PRIMARY KEY CHECK(id=1), root BLOB NOT NULL, height INTEGER NOT NULL, next_index INTEGER NOT NULL)",()),
                ("INSERT INTO signer VALUES (1,?,?,0)",(self._root,self._height)),
            ],2)
        with closing(_connect(self._path)) as db:
            self._row(db)

    @property
    def root(self):
        return self._root

    @property
    def height(self):
        return self._height

    def _row(self,db):
        if db.execute("PRAGMA user_version").fetchone()!=(2,):
            raise ValueError("invalid signing ledger")
        rows=db.execute("SELECT id,root,height,next_index FROM signer").fetchall()
        if (len(rows)!=1 or rows[0][:3]!=(1,self._root,self._height)
                or type(rows[0][3]) is not int or not 0<=rows[0][3]<=1<<self._height):
            raise ValueError("signing ledger mismatch")
        return rows[0][3]

    def _claim(self):
        with closing(_connect(self._path)) as db:
            db.execute("BEGIN IMMEDIATE")
            i=self._row(db)
            if i>=1<<self._height:
                raise ValueError("signing tree exhausted")
            db.execute("UPDATE signer SET next_index=? WHERE id=1",(i+1,))
            db.commit()
            return i

    def sign(self,message):
        if not isinstance(message,bytes) or len(message)>MAX_FIELD:
            raise ValueError("invalid message")
        i=self._claim()  # Burn before signature calculation/return, including on failure.
        public=self._publics[i]
        path=tuple(self._levels[level][(i>>level)^1] for level in range(self._height))
        digest=ots._digest(public,_message(self._root,self._height,i,message))
        secrets=_secrets(self._seed,i)
        return Signature(i,public,path,b"".join(secrets[j] for j in ots._indices(digest)))

    def __reduce_ex__(self,protocol):
        raise TypeError("research signing object cannot be serialized")


class ReceiverLedger:
    """Shared local acceptance only; no rollback or cross-host guarantees."""
    def __init__(self,path,create=False):
        self.path=Path(path).resolve()
        if create:
            _create_db(self.path,[
                ("CREATE TABLE accepted (root BLOB NOT NULL, leaf_index INTEGER NOT NULL, PRIMARY KEY(root,leaf_index)) WITHOUT ROWID",()),
            ],3)
        with closing(_connect(self.path)) as db:
            self._validate(db)

    @staticmethod
    def _validate(db):
        if db.execute("PRAGMA user_version").fetchone()!=(3,):
            raise ValueError("invalid receiver ledger")
        if db.execute("PRAGMA table_info(accepted)").fetchall()!=[
            (0,"root","BLOB",1,None,1),(1,"leaf_index","INTEGER",1,None,2)
        ]:
            raise ValueError("invalid receiver schema")

    def accept(self,root,height,message,sig):
        if not verify(root,height,message,sig):
            raise ValueError("signature rejected")
        with closing(_connect(self.path)) as db:
            db.execute("BEGIN IMMEDIATE")
            self._validate(db)
            try:
                db.execute("INSERT INTO accepted VALUES (?,?)",(root,sig.index))
                db.commit()
            except sqlite3.IntegrityError as exc:
                raise ValueError("leaf already accepted") from exc
