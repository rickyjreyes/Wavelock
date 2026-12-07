"""Scoped v3 conformance and actual negative controls."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from wavelock.curvature_capacity_v1 import spec
from wavelock.native_crypto_v2 import candidate_hash,accumulator
from wavelock.native_crypto_v3 import conjugacy,joint,batch,compact,trust,integration


class NativeV3Tests(unittest.TestCase):
    def test_public_intertwiner_break(self):
        for n in (2,3,4):
            with self.subTest(n=n):
                secret,public=conjugacy.keygen(n)
                shared,ciphertext=conjugacy.encapsulate_experiment(n,public)
                self.assertTrue(np.array_equal(shared,conjugacy.decapsulate_experiment(secret,ciphertext)))
                self.assertTrue(np.array_equal(shared,conjugacy.recover_public_shared(n,public.copy(),ciphertext.copy())))

    def test_candidate_c_joint_merger(self):
        rng=np.random.default_rng(42)
        c=rng.integers(0,spec.P,size=(16,16))
        a,b=joint.candidate_c_merger(c,71)
        self.assertFalse(np.array_equal(a[0],b[0]))
        self.assertTrue(all(np.array_equal(x,y) for x,y in zip(accumulator.candidate_round(*a,71),accumulator.candidate_round(*b,71))))

    def test_candidate_d_bijective_round(self):
        for t in (0,71,999):
            with self.subTest(t=t):
                rng=np.random.default_rng(t)
                a,b=[rng.integers(0,spec.P,size=(16,16)) for _ in range(2)]
                u,c=joint.round_d(a,b,t)
                self.assertTrue(all(np.array_equal(x,y) for x,y in zip((a,b),joint.invert_d(u,c,t))))
                ub,cb=batch._round_d(a[None,...],b[None,...],t)
                self.assertTrue(np.array_equal(ub[0],u) and np.array_equal(cb[0],c))

    def test_batch_reference_and_xof(self):
        messages=[b"",b"WaveLock",bytes(180),bytes(256),bytes(1024)]
        self.assertEqual(batch.hash384_batch(messages),[candidate_hash.reference_hash384(m) for m in messages])
        self.assertEqual(batch.xof_c(b"WaveLock",13),batch.xof_c(b"WaveLock",65)[:13])
        self.assertEqual(batch.xof_c(b"WaveLock",0),b"")
        self.assertNotEqual(batch.kdf_c(bytes(32),b"a",b"c"),batch.kdf_c(bytes(32),b"b",b"c"))
        self.assertEqual(batch.hash384_d(b"WaveLock").hex(),("e3b7b025a164c1293ddf008697889cecd33f56e4a1e8a58d"
            "4096fc1e404ec16c390e229243216983628631a0dfc0b743"))
        for m in messages[:4]:
            self.assertEqual(batch.hash384_d(m),joint.reference_hash384_d(m))
        with self.assertRaises(ValueError):
            batch.expand_batch(b"test",[(b"x",)],4097)

    def test_compact_signer_and_rotation(self):
        with TemporaryDirectory() as d:
            path=Path(d); seed=bytes(range(32))
            signer=compact.Signer(seed,1,path/"signer.sqlite",create=True)
            key=b"k"*32
            receiver=trust.Receiver(path/"receiver.sqlite",signer.root,1,b"app",create=True)
            signed=integration.seal(key,signer,b"message",b"aad")
            s=signed.signature; wire=integration.encode(signed)
            self.assertEqual(integration.decode(wire),signed)
            self.assertEqual(len(s.chains),4256)
            self.assertEqual(compact.decode(compact.encode(1,s)),(1,s))
            with self.assertRaises(ValueError):
                integration.open_sealed(key,receiver,wire,b"wrong")
            self.assertEqual(integration.open_sealed(key,receiver,wire,b"aad"),b"message")
            receiver=trust.Receiver(path/"receiver.sqlite")
            with self.assertRaisesRegex(ValueError,"replayed"):
                integration.open_sealed(key,receiver,wire,b"aad")
            self.assertFalse(compact.verify(signer.root,1,b"other",s))
            self.assertFalse(compact.verify(signer.root,1,b"message",replace(s,path=(bytes(48),))))
            next_root=b"r"*48
            rot=compact.authorize_rotation(signer,next_root,2,b"app")
            self.assertEqual(rot.index,1)
            self.assertTrue(compact.verify_rotation(signer.root,1,next_root,2,b"app",rot))
            self.assertFalse(compact.verify_rotation(signer.root,1,next_root,2,b"other",rot))
            self.assertFalse(compact.verify(signer.root,1,compact.rotation_message(next_root,2,b"app"),rot))
            receiver.rotate(next_root,2,rot)
            self.assertEqual(receiver.current(),(next_root,2,b"app"))
            with self.assertRaises(ValueError):
                receiver.rotate(next_root,2,rot)
            with self.assertRaisesRegex(ValueError,"exhausted"):
                signer.sign(b"third")
            with self.assertRaises(ValueError):
                compact.decode(compact.encode(1,s)+b"x")

    def test_siv_chosen_ciphertext_regressions(self):
        from wavelock.native_crypto_v2 import siv
        key=bytes(range(32)); nonce=bytes(24)
        e=siv._seal_with_nonce(key,nonce,b"abcd",b"ctx")
        changed=siv._seal_with_nonce(key,nonce,b"abcd",b"other")
        self.assertNotEqual(e.tag,changed.tag)
        self.assertEqual(siv.open_sealed(key,e,b"ctx"),b"abcd")
        for field in ("nonce","ciphertext","tag"):
            data=getattr(e,field)
            for i in (0,len(data)-1):
                altered=data[:i]+bytes([data[i]^1])+data[i+1:]
                with self.assertRaises(ValueError):
                    siv.open_sealed(key,replace(e,**{field:altered}),b"ctx")
