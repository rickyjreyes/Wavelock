"""Lean byte-exact CC-Core-v1-B vectors agree with the Python reference (issue #50).

``lean/byte_exact_vectors_receipt.txt`` is the output of
``lake env lean scripts/ByteExactVectors.lean`` (the Lean CI job re-runs the script and diffs it
against the receipt). This test checks every line of the receipt against Python:

* positive vectors: the digest equals ``reference.cc_hash`` and the optimized ``cc_hash``;
* negative vectors: each mutation (padding without the 0x01 marker, counters not injected,
  final tag not injected) is recomputed by an independent mutation of ``reference.absorb`` here,
  must equal the Lean digest, and must differ from the specified digest; the version line must
  record rejection of ``WaveLock-CC-Core-v0`` and acceptance of ``WaveLock-CC-Core-v1``.

This is executable conformance on finitely many inputs. The universal statement is the
kernel-checked Lean theorem ``ByteExact.ccHash_refines`` (Lean function = algebraic model).
"""
from pathlib import Path

from wavelock.curvature_capacity_v1 import cc_hash, reference, spec
from wavelock.curvature_capacity_v1.evolve import coupled_evolve_T
from wavelock.curvature_capacity_v1.state import initial_state

ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / "lean" / "byte_exact_vectors_receipt.txt"

MESSAGES = {
    "empty": b"",
    "abc": b"abc",
    "zeros191": bytes(191),
    "ff192": bytes([255]) * 192,
    "ramp193": bytes(i % 256 for i in range(193)),
    "ramp400": bytes(i % 256 for i in range(400)),
    "fox": b"The quick brown fox jumps over the lazy dog",
}


def pad_no_marker(message: bytes) -> bytes:
    out = bytearray(message)
    while len(out) % spec.BYTES_PER_BLOCK != 0:
        out.append(0x00)
    lb = bytearray(spec.BYTES_PER_BLOCK)
    lb[0:8] = (len(message) * 8).to_bytes(8, "big")
    out.extend(lb)
    return bytes(out)


def inject_mutated(state, block, k, last, counters, final_tag):
    p = spec.P
    for c in range(spec.RATE):
        state.psi[c] = (state.psi[c] + block[c]) % p
        state.C[c] = (state.C[c] + spec.G * block[c]) % p
    if counters:
        q0, q1 = spec.encode_block_counter(k)
        state.psi[spec.CAP0] = (state.psi[spec.CAP0] + q0 * spec.G) % p
        state.psi[spec.CAP2] = (state.psi[spec.CAP2] + q1 * spec.G) % p
        state.C[spec.CAP0] = (state.C[spec.CAP0] + q0 * spec.G) % p
        state.C[spec.CAP2] = (state.C[spec.CAP2] + q1 * spec.G) % p
    if last and final_tag:
        state.psi[spec.CAP1] = (state.psi[spec.CAP1] + spec.D_TAG) % p
        state.C[spec.CAP1] = (state.C[spec.CAP1] + spec.D_TAG) % p


def mutated_hash(message: bytes, pad_fn, counters: bool, final_tag: bool) -> bytes:
    padded = pad_fn(message)
    nb = len(padded) // spec.BYTES_PER_BLOCK
    state = initial_state()
    ri = 0
    for k in range(nb):
        block = reference.pack_block(padded, k)
        inject_mutated(state, block, k, k == nb - 1, counters, final_tag)
        state, ri = coupled_evolve_T(state, ri)
    return reference.squeeze(state, ri)


MUTATIONS = {
    "pad_no_marker": (pad_no_marker, True, True),
    "no_counter": (reference.pad, False, True),
    "no_final_tag": (reference.pad, True, False),
}


def receipt_lines():
    lines = [ln.split() for ln in RECEIPT.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert lines, "empty receipt"
    return lines


def test_positive_vectors_match_python():
    seen = set()
    for parts in receipt_lines():
        if parts[0] == "neg":
            continue
        name, digest = parts
        message = MESSAGES[name]
        assert reference.cc_hash(message).hex() == digest, name
        assert cc_hash(message).hex() == digest, name
        seen.add(name)
    assert seen == set(MESSAGES)


def test_negative_vectors_match_python_and_differ():
    count = 0
    for parts in receipt_lines():
        if parts[0] != "neg":
            continue
        kind, name = parts[1], parts[2]
        message = MESSAGES[name]
        honest = reference.cc_hash(message).hex()
        if kind == "version_v0":
            assert parts[3:] == ["accept=false", "honest=true"], parts
        else:
            pad_fn, counters, final_tag = MUTATIONS[kind]
            digest = mutated_hash(message, pad_fn, counters, final_tag).hex()
            assert parts[3] == digest, (kind, name)
            assert parts[4] == "differs=true", (kind, name)
            assert digest != honest, (kind, name)
        count += 1
    assert count == 8
