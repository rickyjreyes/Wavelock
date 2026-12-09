"""Actual legacy verifiers accept custom recommitments of identical openings."""
from pathlib import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ThreadPoolExecutor
import unittest
from wavelock.crypto import wavelock_ots as ots
from wavelock.native_crypto_v4.value_ledger import ValueLedger


def custom_objects(label, message, offset=0):
    """Public-verifier-valid custom table, not a generated honest seed key."""
    p_hash = bytes([label])*32
    table = [[(offset+2*i+b).to_bytes(32,"big") for b in range(2)]
             for i in range(ots._N_BITS)]
    commitments = [[ots._public_slice(p_hash,i,b,x).hex() for b,x in enumerate(row)]
                   for i,row in enumerate(table)]
    pk = dict(scheme=ots.SCHEME,version=ots.VERSION,hash_alg=ots.HASH_ALG,
              params_hash=p_hash.hex(),psi_commitment=(bytes([label+1])*32).hex(),
              one_time_key_id=f"custom-{label}",pk_commitments=commitments,
              merkle_root=ots._merkle_root_from_commitments(commitments).hex())
    pk["public_key_fingerprint"] = ots.public_key_fingerprint(pk)
    digest = ots._message_digest(message,p_hash)
    sig = {k:pk[k] for k in ("scheme","version","hash_alg","params_hash",
                              "psi_commitment","one_time_key_id","public_key_fingerprint")}
    sig.update(message_digest=digest.hex(),
               revealed_slices=[table[i][b].hex() for i,b in enumerate(ots._digest_bits(digest))])
    return pk,sig


class ValueLedgerTests(unittest.TestCase):
    def test_actual_compact_checksum(self):
        from wavelock.native_crypto_v3 import compact
        digits = [compact._digits(bytes(48),1,0,b"message",bytes([i])) for i in range(8)]
        for d in digits:
            self.assertEqual(len(d),133)
            self.assertTrue(all(0<=x<4 for x in d))
            checksum = sum(x*4**(4-j) for j,x in enumerate(d[128:]))
            self.assertEqual(sum(d[:128])+checksum,384)
        for a in digits:
            for b in digits:
                if a[:128]!=b[:128]:
                    self.assertTrue(any(x>y for x,y in zip(a,b)))

    def test_recommitment_and_atomic_rejection(self):
        msg = b"scope"
        a,s = custom_objects(1,msg)
        b,t = custom_objects(2,msg)
        c,u = custom_objects(3,msg,1024)
        self.assertTrue(ots.verify_ots(a,msg,s))
        self.assertTrue(ots.verify_ots(b,msg,t))
        self.assertNotEqual(ots.ots_material_id(a),ots.ots_material_id(b))
        self.assertTrue(set(s["revealed_slices"]) & set(t["revealed_slices"]))
        old = ots.OTSReplayLedger()
        self.assertTrue(old.accept(a,msg,s))
        self.assertTrue(old.accept(b,msg,t))
        with TemporaryDirectory() as d:
            path = Path(d)/"values.sqlite"
            ledger = ValueLedger(path,create=True)
            self.assertTrue(ledger.accept(a,msg,s))
            ledger = ValueLedger(path)
            self.assertFalse(ledger.accept(b,msg,t))
            self.assertFalse(ledger.accept(a,msg,s))
            self.assertFalse(ledger.accept(c,b"wrong",u))
            self.assertTrue(ledger.accept(c,msg,u))
            # Failed acceptance didn't burn the second identity or its new values.
            b2,t2 = custom_objects(2,msg,2048)
            self.assertTrue(ledger.accept(b2,msg,t2))

    def test_same_store_concurrent_claim(self):
        msg = b"race"
        a,s = custom_objects(4,msg)
        b,t = custom_objects(5,msg)
        with TemporaryDirectory() as d:
            path = Path(d)/"values.sqlite"
            ValueLedger(path,create=True)
            with ThreadPoolExecutor(max_workers=2) as executor:
                futures = [executor.submit(ValueLedger(path).accept,pk,msg,sig)
                           for pk,sig in ((a,s),(b,t))]
                self.assertEqual(sum(f.result() for f in futures),1)
