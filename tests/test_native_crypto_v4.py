"""Functional conformance and reproducible scoped negative controls."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from wavelock.native_crypto_v3 import compact, trust, integration
from wavelock.native_crypto_v4 import primitives, protocol, krylov, binding, reference


class NativeV4Tests(unittest.TestCase):
    def test_krylov_public_recovery(self):
        for side in (2, 3, 4):
            for seed in range(3):
                self.assertTrue(krylov.experiment(side, seed))
        # Nonunique coefficients: G=I, rank-one orbit.
        G = np.eye(4, dtype=np.int64)
        g = np.array([1, 2, 3, 4])
        a, b = [1, 2, 3, 4], [4, 5, 6, 7]
        A, B = krylov.apply_filter(G,g,a), krylov.apply_filter(G,g,b)
        self.assertTrue(np.array_equal(krylov.recover_shared(G,g,A,B), krylov.apply_filter(G,B,a)))
        with self.assertRaises(ValueError):
            krylov.solve_public(krylov.orbit(G,g), [0,0,0,1])

    def test_d_xof_kdf(self):
        k = bytes(range(32))
        self.assertEqual(primitives.xof(b"v4", 13), primitives.xof(b"v4", 64)[:13])
        self.assertEqual(primitives.xof(b"v4", 0), b"")
        self.assertNotEqual(primitives.kdf(k,b"tag",b"ctx"), primitives.kdf(k,b"stream",b"ctx"))
        self.assertNotEqual(primitives.kdf(k,b"tag",b"ctx"), primitives.kdf(k,b"tag",b"other"))
        self.assertNotEqual(primitives.kdf(k,b"tag",b"ctx"), primitives.kdf(k,b"tag",b"ctx",64)[:32])
        with self.assertRaises(ValueError):
            primitives.kdf(k,b"tag",b"ctx",0)

    def test_d_siv(self):
        key, nonce = bytes(range(32)), bytes(24)
        e = primitives.seal_with_nonce(key,nonce,b"hello",b"aad")
        self.assertEqual(e, primitives.seal_with_nonce(key,nonce,b"hello",b"aad"))
        self.assertNotEqual(e.tag, primitives.seal_with_nonce(key,nonce,b"world",b"aad").tag)
        self.assertEqual(primitives.open_sealed(key,e,b"aad"), b"hello")
        for field in ("nonce","ciphertext","tag"):
            v = getattr(e,field)
            with self.assertRaises(ValueError):
                primitives.open_sealed(key,replace(e,**{field:bytes([v[0]^1])+v[1:]}),b"aad")
        with self.assertRaises(ValueError):
            primitives.open_sealed(key,e,b"wrong")
        with self.assertRaises(ValueError):
            primitives.open_sealed(bytes(32),e,b"aad")

    def test_reference_vectors(self):
        key = bytes(range(32))
        fields = (key,b"tag",b"context",(32).to_bytes(4,"big"))
        self.assertEqual(primitives.kdf(key,b"tag",b"context"),reference.expand(b"v4-d-kdf",fields,32))
        self.assertEqual(primitives.kdf(key,b"tag",b"context").hex(),
                         "0b5e9746e2cfcb7819ed8fb0e04493b74eda0fa6817299f7d2f431c8c839ed76")
        self.assertEqual(primitives.xof(b"WaveLock",48),reference.expand(b"v4-d-xof",(b"WaveLock",),48))
        self.assertEqual(primitives.xof(b"WaveLock",48).hex(),
                         "8c85e088cea38e3c4e1766c2e5e91b7e60ef507d0d77d49685159970a40ab9801f34c79aa346f0bb93f5c1e2dd952e25")

    def test_single_block_recovery(self):
        from wavelock.curvature_capacity_v1 import spec
        from wavelock.curvature_capacity_v1.state import initial_state
        initial = initial_state()
        state = tuple(np.array(x,dtype=np.int64).reshape(16,16) for x in (initial.psi,initial.C))
        block = bytes(range(192))
        prefix = binding.absorb_block(state,bytes(192),0,False)
        next_state = binding.absorb_block(prefix,block,1,False)
        final = binding.absorb_block(next_state,b"x"*192,2,True)
        recovered = binding.rewind_known_block(final,b"x"*192,2,True)
        self.assertEqual(binding.recover_block(prefix,recovered,1,False),block)
        self.assertFalse(all(np.array_equal(a,b) for a,b in zip(
            final,binding.absorb_block(binding.absorb_block(prefix,bytes(192),1,False),b"x"*192,2,True))))
        invalid = (recovered[0], (recovered[1]+1)%spec.P)
        with self.assertRaises(ValueError):
            binding.recover_block(prefix,invalid,1,False)

    def test_tree_namespace(self):
        seed, tree = bytes(32), b"a"*32
        base = protocol.tree_seed(seed,tree,1,b"ctx")
        for variants in ((b"b"*32,1,b"ctx"),(tree,2,b"ctx"),(tree,1,b"other")):
            self.assertNotEqual(base,protocol.tree_seed(seed,*variants))
        self.assertEqual(base,protocol.tree_seed(seed,tree,1,b"ctx"))

    def test_context_replay_v3_and_v4(self):
        with TemporaryDirectory() as d:
            p = Path(d)
            key, seed = b"k"*32, bytes(range(32))
            old = compact.Signer(seed,1,p/"old",create=True)
            wire = integration.encode(integration.seal(key,old,b"message",b"aad"))
            for ctx in (b"first",b"second"):
                receiver = trust.Receiver(p/("old-"+ctx.decode()),old.root,1,ctx,create=True)
                # Actual v3 envelope replays across distinct trusted contexts.
                self.assertEqual(integration.open_sealed(key,receiver,wire,b"aad"),b"message")
            new = protocol.Signer(seed,b"t"*32,1,b"first",p/"new",create=True)
            signed = protocol.seal(key,new,b"message",b"aad")
            wire = protocol.encode(signed)
            self.assertEqual(protocol.decode(wire),signed)
            wrong = trust.Receiver(p/"wrong",new.root,1,b"second",create=True)
            with self.assertRaisesRegex(ValueError,"context"):
                protocol.open_sealed(key,wrong,wire,b"aad")
            right = trust.Receiver(p/"right",new.root,1,b"first",create=True)
            self.assertEqual(protocol.open_sealed(key,right,wire,b"aad"),b"message")
            with self.assertRaisesRegex(ValueError,"replayed"):
                protocol.open_sealed(key,right,wire,b"aad")
            with self.assertRaises(ValueError):
                protocol.decode(wire+b"extra")
