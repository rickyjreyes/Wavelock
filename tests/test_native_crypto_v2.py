"""Executable research gates; functional success is not a security claim."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import numpy as np
import pytest
from wavelock.curvature_capacity_v1 import optimized as old, spec
from wavelock.native_crypto import symmetric
from wavelock.native_crypto_v2 import accumulator as acc, candidate_hash, trapdoor, siv, merkle, integration
from wavelock.native_crypto_v2.field import matvec


def test_full_accumulator_merger_family():
    rng=np.random.default_rng(20261207)
    psi=rng.integers(0,spec.P,size=(16,16))
    # Choose d=0 everywhere, avoiding the double-root value.
    c=np.zeros((16,16),dtype=np.int64)
    a=acc.diffusion_matrix(); ai=acc.diffusion_inverse()
    for i in range(256):
        assert np.array_equal(matvec(a,ai[:,i]),np.eye(256,dtype=np.int64)[:,i])
    masks=[np.zeros(256,bool),np.ones(256,bool)]
    for i in range(8):
        mask=np.zeros(256,bool); mask[i]=True; masks.append(mask)
    masks.append(rng.integers(0,2,256).astype(bool))
    outputs=[]
    expected=old._coupled_round(psi,c,41)
    for mask in masks:
        alternative=acc.reflected_preimage(c,mask)
        assert all(np.array_equal(x,y) for x,y in zip(old._coupled_round(psi,alternative,41),expected))
        outputs.append(alternative.tobytes())
    assert len(set(outputs))==len(masks)


def test_candidate_c_removes_reflection_family():
    rng=np.random.default_rng(7)
    psi=rng.integers(0,spec.P,size=(16,16))
    c=rng.integers(0,spec.P,size=(16,16))
    reflected=acc.reflected_preimage(c,np.ones(256,bool))
    _,target=acc.candidate_round(psi,c,9)
    _,other=acc.candidate_round(psi,reflected,9)
    assert not np.array_equal(target,other)
    assert np.array_equal(c,acc.invert_candidate_accumulator(psi,target,9))
    assert np.array_equal(reflected,acc.invert_candidate_accumulator(psi,other,9))


@pytest.mark.parametrize("message",[b"",b"WaveLock",bytes(range(256))])
def test_candidate_hash_reference(message):
    result=candidate_hash.hash384(message)
    assert result==candidate_hash.reference_hash384(message)
    if message==b"WaveLock":
        assert result.hex()==("3918a1f4863ff590c7782952bab92b312a57079f6f3b505bd13085578e7421505a"
                              "766f7482f1db17a0c5de037d8697f3")


@pytest.mark.parametrize("n",[2,4,8])
def test_causal_trapdoor_is_publicly_invertible(n):
    public,secret=trapdoor.generate(n)
    # Copy only public coefficients. No secret keys or closures.
    copied=trapdoor.PublicMap(public.n,public.terms)
    rng=np.random.default_rng(n)
    for _ in range(3):
        x=tuple(rng.integers(0,spec.P,n).tolist())
        y=copied.evaluate(x)
        assert secret.invert(y)==x
        assert trapdoor.public_inverse(copied,y)==x


def test_nonce_reuse_negative_control_and_siv(monkeypatch):
    key=bytes(range(32)); nonce=bytes(24)
    monkeypatch.setattr(symmetric,"token_bytes",lambda n:nonce)
    a=b"abcd"; b=b"wxyz"
    xor=lambda x,y:bytes(i^j for i,j in zip(x,y))
    first=symmetric.seal(key,a); second=symmetric.seal(key,b)
    assert xor(first.ciphertext,second.ciphertext)==xor(a,b)
    first=siv._seal_with_nonce(key,nonce,a,b"ctx")
    second=siv._seal_with_nonce(key,nonce,b,b"ctx")
    assert first.tag!=second.tag
    assert xor(first.ciphertext,second.ciphertext)!=xor(a,b)
    assert siv._seal_with_nonce(key,nonce,a,b"ctx")==first
    assert siv.open_sealed(key,first,b"ctx")==a
    assert siv.open_sealed(key,second,b"ctx")==b
    for bad in (replace(first,tag=bytes(32)),replace(first,nonce=b"x"*24),
                replace(first,ciphertext=b"xxxx")):
        with pytest.raises(ValueError):
            siv.open_sealed(key,bad,b"ctx")
    with pytest.raises(ValueError):
        siv.open_sealed(key,first,b"wrong")
    with pytest.raises(ValueError):
        siv.open_sealed(b"x"*32,first,b"ctx")


def test_many_message_signer_full_workflow(tmp_path):
    seed=bytes(range(32)); key=b"k"*32
    signer_path=tmp_path/"sign.sqlite"
    receiver_path=tmp_path/"recv.sqlite"
    signer=merkle.Signer(seed,1,signer_path,create=True)
    receiver=merkle.ReceiverLedger(receiver_path,create=True)
    root=signer.root
    signed=integration.seal(key,signer,b"first",b"context")
    wire=integration.encode(signed)
    assert integration.decode(wire)==signed
    assert integration.encode(integration.decode(wire))==wire
    with pytest.raises(ValueError):
        integration.decode(wire+b"!")
    with pytest.raises(ValueError):
        integration.open_sealed(key,root,1,receiver,wire,b"wrong")
    assert integration.open_sealed(key,root,1,receiver,wire,b"context")==b"first"
    # Restart sender and receiver and consume distinct leaf.
    signer=merkle.Signer(seed,1,signer_path)
    second=integration.seal(key,signer,b"second",b"context")
    assert signed.signature.index==0 and second.signature.index==1
    assert signer.root==root
    receiver=merkle.ReceiverLedger(receiver_path)
    assert integration.open_sealed(key,root,1,receiver,integration.encode(second),b"context")==b"second"
    with pytest.raises(ValueError,match="already accepted"):
        integration.open_sealed(key,root,1,receiver,wire,b"context")
    with pytest.raises(ValueError,match="exhausted"):
        signer.sign(b"third")
    assert not merkle.verify(root,1,b"bogus",signed.signature)
    assert not merkle.verify(b"x"*48,1,b"bogus",signed.signature)
    assert not merkle.verify(root,1,b"bogus",replace(signed.signature,path=(b"x"*48,)))


def test_claim_concurrency(tmp_path):
    # Real DB transaction and real header validation, isolated from expensive keygen.
    path=tmp_path/"claim.sqlite"
    root=b"r"*48
    merkle._create_db(path,[
        ("CREATE TABLE signer (id INTEGER PRIMARY KEY, root BLOB, height INTEGER, next_index INTEGER)",()),
        ("INSERT INTO signer VALUES (1,?,?,0)",(root,2)),
    ],2)
    signer=object.__new__(merkle.Signer)
    signer._path=path; signer._root=root; signer._height=2
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sorted(pool.map(lambda _:signer._claim(),range(4)))==[0,1,2,3]
    with pytest.raises(ValueError,match="exhausted"):
        signer._claim()


def test_burn_before_signature_failure(tmp_path, monkeypatch):
    path=tmp_path/"burn.sqlite"
    root=b"r"*48
    merkle._create_db(path,[
        ("CREATE TABLE signer (id INTEGER PRIMARY KEY, root BLOB, height INTEGER, next_index INTEGER)",()),
        ("INSERT INTO signer VALUES (1,?,?,0)",(root,1)),
    ],2)
    signer=object.__new__(merkle.Signer)
    signer._path=path; signer._root=root; signer._height=1
    signer._publics=(bytes(16384),bytes(16384))
    signer._levels=((root,root),(root,))
    def fail(*args):
        raise RuntimeError("injected failure after claim")
    monkeypatch.setattr(merkle,"_message",fail)
    with pytest.raises(RuntimeError):
        signer.sign(b"message")
    assert signer._claim()==1
    with pytest.raises(ValueError,match="exhausted"):
        signer._claim()


def test_actual_truncated_collision_witness():
    from wavelock.native_crypto.core import native_hash
    a=native_hash(bytes.fromhex("00000075"))
    b=native_hash(bytes.fromhex("000000d0"))
    assert a[:2]==b[:2]==bytes.fromhex("1309")
    assert a.hex()=="13090616859c1067f48f39824920c4f1e8334ce155d717b2ff3d7d50c2220ca8"
    assert b.hex()=="1309da1edd40027dee520c21bd7d7399b74b7d3ce4238123e3cf244934df4151"
    assert a!=b
