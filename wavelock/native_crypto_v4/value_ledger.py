"""Experimental OTS value-level acceptance guard for #41.

Stores already-public decoded openings, not private unrevealed material.
Separate from consensus and the historical append-only replay ledger.
"""
from contextlib import closing
from copy import deepcopy
from pathlib import Path
import sqlite3
from wavelock.crypto import wavelock_ots as ots
from wavelock.native_crypto_v2.merkle import _connect, _create_db

VERSION = 6


class ValueLedger:
    def __init__(self,path,create=False):
        self.path = Path(path).resolve()
        if create:
            _create_db(self.path, [
                ("CREATE TABLE identities(kind TEXT NOT NULL, value TEXT NOT NULL, PRIMARY KEY(kind,value)) WITHOUT ROWID",()),
                ("CREATE TABLE openings(value BLOB PRIMARY KEY NOT NULL CHECK(length(value)=32)) WITHOUT ROWID",()),
            ], VERSION)
        with closing(_connect(self.path)) as db:
            self._check(db)

    @staticmethod
    def _check(db):
        if db.execute("PRAGMA user_version").fetchone() != (VERSION,):
            raise ValueError("invalid value-ledger version")

    def accept(self, public_key, message, signature):
        # Snapshot caller-owned data so verification and storage use the same objects.
        pk, sig, msg = deepcopy((public_key, signature, message))
        if not ots.verify_ots(pk,msg,sig):
            return False
        if type(pk["version"]) is not int or type(sig["version"]) is not int:
            return False
        kid = pk["one_time_key_id"]
        if not isinstance(kid,str) or not kid:
            return False
        values = tuple(bytes.fromhex(x) for x in sig["revealed_slices"])
        # Versioned strict profile: honest openings are 32 bytes;
        # repeated values within one signature are also rejected.
        if any(len(x)!=32 for x in values) or len(set(values))!=len(values):
            return False
        identities = (("kid",kid),("fp",ots.public_key_fingerprint(pk)),
                      ("table",ots.ots_material_id(pk)))
        with closing(_connect(self.path)) as db:
            db.execute("BEGIN IMMEDIATE")
            self._check(db)
            try:
                db.executemany("INSERT INTO identities VALUES (?,?)",identities)
                db.executemany("INSERT INTO openings VALUES (?)",((x,) for x in values))
                db.commit()
            except sqlite3.IntegrityError:
                db.rollback()
                return False
        return True
