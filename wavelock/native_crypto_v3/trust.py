"""Local transactional replay and root rotation; not distributed consensus."""
from pathlib import Path
from contextlib import closing
import sqlite3
from . import compact
from wavelock.native_crypto_v2.merkle import _connect,_create_db


class Receiver:
    def __init__(self,path,root=None,height=None,context=None,create=False):
        self.path=Path(path).resolve()
        if create:
            compact._height(height)
            if not isinstance(root,bytes) or len(root)!=48 or not isinstance(context,bytes) or len(context)>4096:
                raise ValueError("invalid trust anchor")
            _create_db(self.path,[
                ("CREATE TABLE current(id INTEGER PRIMARY KEY CHECK(id=1), root BLOB NOT NULL, height INTEGER NOT NULL, context BLOB NOT NULL)",()),
                ("CREATE TABLE roots(root BLOB PRIMARY KEY NOT NULL) WITHOUT ROWID",()),
                ("CREATE TABLE accepted(root BLOB NOT NULL, leaf INTEGER NOT NULL, PRIMARY KEY(root,leaf)) WITHOUT ROWID",()),
                ("INSERT INTO current VALUES (1,?,?,?)",(root,height,context)),
                ("INSERT INTO roots VALUES (?)",(root,))],5)
        self.current()

    def _current(self,db):
        if db.execute("PRAGMA user_version").fetchone()!=(5,):
            raise ValueError("invalid trust database")
        rows=db.execute("SELECT id,root,height,context FROM current").fetchall()
        if len(rows)!=1 or rows[0][0]!=1:
            raise ValueError("invalid trust row")
        _,root,height,context=rows[0]
        compact._height(height)
        if not isinstance(root,bytes) or len(root)!=48 or not isinstance(context,bytes) or len(context)>4096:
            raise ValueError("invalid trust state")
        if db.execute("SELECT 1 FROM roots WHERE root=?",(root,)).fetchone()!=(1,):
            raise ValueError("missing root history")
        return root,height,context

    def current(self):
        with closing(_connect(self.path)) as db:
            return self._current(db)

    def _commit(self,anchor,sig,new=None):
        with closing(_connect(self.path)) as db:
            db.execute("BEGIN IMMEDIATE")
            if self._current(db)!=anchor:
                raise ValueError("trust root changed during verification")
            try:
                db.execute("INSERT INTO accepted VALUES (?,?)",(anchor[0],sig.index))
                if new is not None:
                    db.execute("INSERT INTO roots VALUES (?)",(new[0],))
                    db.execute("UPDATE current SET root=?,height=? WHERE id=1",new)
                db.commit()
            except sqlite3.IntegrityError as exc:
                raise ValueError("replayed leaf or previously trusted root") from exc

    def accept(self,message,sig,purpose=b"message",expected_height=None):
        anchor=self.current()
        root,h,_=anchor
        if expected_height is not None and expected_height!=h:
            raise ValueError("unexpected tree height")
        if purpose==b"rotate" or not compact.verify(root,h,message,sig,purpose):
            raise ValueError("signature rejected")
        self._commit(anchor,sig)

    def rotate(self,new_root,new_height,sig):
        anchor=self.current()
        root,h,context=anchor
        if not compact.verify_rotation(root,h,new_root,new_height,context,sig):
            raise ValueError("rotation rejected")
        self._commit(anchor,sig,(new_root,new_height))
