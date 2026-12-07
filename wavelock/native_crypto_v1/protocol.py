"""Canonical signed-envelope wire and durable local replay acceptance.

Wire wraps the unchanged v0 primitives. No KEM; pre-shared keys only.
"""
from pathlib import Path
import sqlite3
from contextlib import closing

from wavelock.native_crypto import integration, symmetric, ots

MAGIC = b"WL-NATIVE-WIRE-v1\x00"
MAX_PAYLOAD = 4096
MAX_WIRE = len(MAGIC) + 4 + symmetric.NONCE_BYTES + MAX_PAYLOAD + symmetric.TAG_BYTES + ots.SIGNATURE_BYTES
_SCHEMA_VERSION = 1


def encode(signed: integration.SignedEnvelope) -> bytes:
    if type(signed) is not integration.SignedEnvelope or type(signed.envelope) is not symmetric.Envelope:
        raise ValueError("invalid signed envelope")
    e = signed.envelope
    if e.version != symmetric.VERSION:
        raise ValueError("invalid primitive version")
    symmetric._nonce(e.nonce)
    symmetric._inputs(e.ciphertext, b"")
    if not isinstance(e.tag, bytes) or len(e.tag) != symmetric.TAG_BYTES:
        raise ValueError("invalid tag")
    if not isinstance(signed.signature, bytes) or len(signed.signature) != ots.SIGNATURE_BYTES:
        raise ValueError("invalid signature")
    return (MAGIC + len(e.ciphertext).to_bytes(4, "big") + e.nonce
            + e.ciphertext + e.tag + signed.signature)


def decode(wire: bytes) -> integration.SignedEnvelope:
    minimum = MAX_WIRE - MAX_PAYLOAD
    if not isinstance(wire, bytes) or not minimum <= len(wire) <= MAX_WIRE or not wire.startswith(MAGIC):
        raise ValueError("invalid wire")
    pos = len(MAGIC)
    n = int.from_bytes(wire[pos:pos + 4], "big")
    if n > MAX_PAYLOAD or len(wire) != minimum + n:
        raise ValueError("invalid wire length")
    pos += 4
    nonce = wire[pos:pos + symmetric.NONCE_BYTES]
    pos += symmetric.NONCE_BYTES
    ciphertext = wire[pos:pos + n]
    pos += n
    tag = wire[pos:pos + symmetric.TAG_BYTES]
    pos += symmetric.TAG_BYTES
    return integration.SignedEnvelope(symmetric.Envelope(symmetric.VERSION, nonce, ciphertext, tag), wire[pos:])


class ReplayLedger:
    """Single host / shared local DB, not distributed or rollback resistant.

    Explicit creation avoids silently recreating a missing or deleted ledger.
    Store the complete public key, not a digest of it.
    """
    def __init__(self, path):
        self.path = Path(path).resolve()
        with closing(self._connect()) as db:
            self._validate(db)

    @classmethod
    def create(cls, path):
        path = Path(path).resolve()
        with path.open("xb"):
            pass
        with closing(sqlite3.connect(str(path), isolation_level=None)) as db:
            db.execute("PRAGMA synchronous=FULL")
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE accepted (public_key BLOB PRIMARY KEY NOT NULL CHECK(length(public_key)=16384)) WITHOUT ROWID")
            db.execute("PRAGMA user_version=1")
            db.commit()
        return cls(path)

    def _connect(self):
        db = sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True,
                             timeout=30, isolation_level=None)
        try:
            db.execute("PRAGMA synchronous=FULL")
            return db
        except Exception:
            db.close()
            raise

    @staticmethod
    def _validate(db):
        if db.execute("PRAGMA user_version").fetchone() != (_SCHEMA_VERSION,):
            raise ValueError("invalid ledger version")
        columns = db.execute("PRAGMA table_info(accepted)").fetchall()
        if columns != [(0, "public_key", "BLOB", 1, None, 1)]:
            raise ValueError("invalid ledger schema")

    def _claim(self, public: bytes):
        if not isinstance(public, bytes) or len(public) != ots.PUBLIC_BYTES:
            raise ValueError("invalid public key")
        with closing(self._connect()) as db:
            self._validate(db)
            db.execute("BEGIN IMMEDIATE")
            try:
                db.execute("INSERT INTO accepted(public_key) VALUES (?)", (public,))
                db.commit()
            except sqlite3.IntegrityError as exc:
                db.rollback()
                raise ValueError("one-time key already accepted") from exc

    def accept(self, key: bytes, trusted_public: bytes, wire: bytes, aad: bytes = b"") -> bytes:
        """Authenticate/decrypt, then durably consume key before returning."""
        plaintext = integration.open_signed_envelope(key, trusted_public, decode(wire), aad)
        self._claim(trusted_public)
        return plaintext
