"""Conformance of the Lean slice check ``OTSSlices.slicesSpec`` with ``verify_ots`` (#52).

``lean/WaveLockProofs/OTSSliceCorrespondence.lean`` transcribes the slice loop of
``wavelock.crypto.wavelock_ots.verify_ots`` (``digestBits``, ``committedAt``, ``sliceOK``,
``loop``, ``slicesSpec``) and proves that it accepts exactly the signatures satisfying the
acceptance condition of the one-time reduction. Its byte primitives are opaque there. This module
runs a line-by-line Python transcription of those Lean definitions with the CPython primitives
(``bytes.fromhex``, ``bytes.hex``, ``_public_slice``). On real key pairs and adversarial
``revealed_slices`` it checks that:

* ``slices_spec`` agrees with ``verify_ots`` whenever every other field of the signature is valid;
* ``digest_bits`` agrees with ``_digest_bits``;
* ``committed_at`` agrees with Python indexing of ``pk_commitments``, including every case in
  which ``verify_ots`` raises and therefore rejects.

Agreement on these finite inputs is conformance evidence, not a refinement proof of CPython.
"""

from __future__ import annotations

import copy
import secrets
from pathlib import Path

import pytest

from wavelock.crypto import wavelock_ots as ots

LEAN = Path(__file__).resolve().parents[1] / "lean"


# --- Transcription of the Lean definitions -----------------------------------------------------


def fromhex(s):
    """``Z.fromhex``: ``bytes.fromhex``, ``None`` when it raises."""
    try:
        return bytes.fromhex(s)
    except (ValueError, TypeError):
        return None


def digest_bits(d):
    """``digestBits``: the bits of each byte, most significant first."""
    return [x // 2 ** k % 2 == 1 for x in d for k in reversed(range(8))]


def bit_idx(b):
    """``bitIdx``."""
    return 1 if b else 0


def committed_at(cm, i, b):
    """``committedAt``: ``pk_commitments[i][bit]`` when it is a string, else ``None``."""
    if isinstance(cm, list):
        if i >= len(cm):
            return None
        row = cm[i]
        if isinstance(row, list):
            if bit_idx(b) >= len(row):
                return None
            v = row[bit_idx(b)]
            return v if isinstance(v, str) else None
        if isinstance(row, str):
            return row[bit_idx(b)] if bit_idx(b) < len(row) else None
        return None
    if isinstance(cm, str):
        if i >= len(cm):
            return None
        return None if b else cm[i]
    return None


def slice_ok(p, cm, i, b, r):
    """``sliceOK``."""
    if not isinstance(r, str):
        return False
    sk = fromhex(r)
    if sk is None:
        return False
    return committed_at(cm, i, b) == ots._public_slice(p, i, bit_idx(b), sk).hex()


def loop(p, cm, i, bs, rs):
    """``loop``, by recursion on the bit list as in Lean."""
    if not bs:
        return True
    if not rs:
        return False
    return slice_ok(p, cm, i, bs[0], rs[0]) and loop(p, cm, i + 1, bs[1:], rs[1:])


def slices_spec(p_hex, d_hex, revealed, cm):
    """``slicesSpec``."""
    p, d = fromhex(p_hex), fromhex(d_hex)
    if p is None or d is None or not isinstance(revealed, list):
        return False
    bits = digest_bits(d)
    return len(revealed) == len(bits) and loop(p, cm, 0, bits, revealed)


def spec_for(pk, message, sig):
    """The arguments ``verifyOTS`` passes to ``slicesOK``: the rendered parameter hash, the
    recomputed digest, the revealed list and the commitment table."""
    p_hex = str(pk["params_hash"])
    d_hex = ots._message_digest(message, bytes.fromhex(p_hex)).hex()
    return slices_spec(p_hex, d_hex, sig["revealed_slices"], pk["pk_commitments"])


# --- Fixtures ------------------------------------------------------------------------------------

MESSAGE = "slice conformance"


@pytest.fixture(scope="module")
def keypair():
    kp = ots.generate_ots_keypair()
    sig = ots.sign_ots(copy.deepcopy(kp["secret_key"]), MESSAGE)
    return kp, sig


def other_half(kp, i, bit):
    """The secret slice of the half that the digest bit does not select."""
    sk = kp["secret_key"]
    return ots._secret_slice(bytes.fromhex(sk["seed_hex"]), bytes.fromhex(sk["psi_commitment"]),
                             bytes.fromhex(sk["params_hash"]), i, 1 - bit).hex()


def mutations(kp, sig):
    """Adversarial ``revealed_slices`` values, each with a label."""
    rs = sig["revealed_slices"]
    n = len(rs)
    bits = ots._digest_bits(bytes.fromhex(sig["message_digest"]))
    out = [("valid", rs)]
    out += [("not a list: " + type(v).__name__, v) for v in ({"0": rs[0]}, rs[0], None, 7, True)]
    out += [("drop last", rs[:-1]), ("extra entry", rs + [rs[0]]), ("empty", [])]
    for j in (0, n // 2, n - 1):
        for bad in (None, 5, [rs[j]], {"x": 1}):
            out.append((f"non-string at {j}", rs[:j] + [bad] + rs[j + 1:]))
        for bad in ("zz", rs[j][:-1], "", "0x" + rs[j], rs[j] + "00"):
            out.append((f"bad or wrong hex at {j}", rs[:j] + [bad] + rs[j + 1:]))
        out.append((f"uppercase at {j}", rs[:j] + [rs[j].upper()] + rs[j + 1:]))
        spaced = " ".join(rs[j][k:k + 2] for k in range(0, len(rs[j]), 2))
        out.append((f"whitespace at {j}", rs[:j] + [spaced] + rs[j + 1:]))
        out.append((f"other half at {j}", rs[:j] + [other_half(kp, j, bits[j])] + rs[j + 1:]))
        flipped = format(int(rs[j][0], 16) ^ 1, "x") + rs[j][1:]
        out.append((f"flipped nibble at {j}", rs[:j] + [flipped] + rs[j + 1:]))
    for a, b in ((0, 1), (0, n - 1), (n // 2, n // 2 + 1)):
        swapped = list(rs)
        swapped[a], swapped[b] = swapped[b], swapped[a]
        out.append((f"swap {a} {b}", swapped))
    out.append(("reversed", list(reversed(rs))))
    out.append(("all other halves", [other_half(kp, j, bits[j]) for j in range(n)]))
    return out


# --- Tests ---------------------------------------------------------------------------------------


def test_lean_transcription_is_committed():
    source = (LEAN / "WaveLockProofs" / "OTSSliceCorrespondence.lean").read_text(encoding="utf-8")
    for name in ("def digestBits", "def committedAt", "def sliceOK", "def loop", "def slicesSpec",
                 "theorem slicesSpec_iff", "theorem slicesSpec_iff_accepts",
                 "theorem verifyOTS_slices"):
        assert name in source
    imports = (LEAN / "WaveLockProofs.lean").read_text(encoding="utf-8")
    for module in ("OTSSliceCorrespondence", "OTSReductionCost"):
        assert f"import WaveLockProofs.{module}" in imports


def test_digest_bits_matches_python():
    for _ in range(200):
        d = secrets.token_bytes(secrets.randbelow(40))
        assert [int(b) for b in digest_bits(d)] == ots._digest_bits(d)


def test_valid_signature_accepted_by_both(keypair):
    kp, sig = keypair
    assert ots.verify_ots(kp["public_key"], MESSAGE, sig)
    assert spec_for(kp["public_key"], MESSAGE, sig)


def test_slices_spec_agrees_with_verify_ots(keypair):
    kp, sig = keypair
    pk = kp["public_key"]
    seen = {True: 0, False: 0}
    for label, revealed in mutations(kp, sig):
        variant = dict(sig, revealed_slices=copy.deepcopy(revealed))
        expected = ots.verify_ots(pk, MESSAGE, variant)
        assert spec_for(pk, MESSAGE, variant) == expected, label
        seen[expected] += 1
    # The suite exercises both outcomes, including accepted malleable encodings.
    assert seen[True] >= 7 and seen[False] >= 30


def test_random_slice_lists_agree(keypair):
    kp, sig = keypair
    pk = kp["public_key"]
    n = len(sig["revealed_slices"])
    for _ in range(25):
        revealed = list(sig["revealed_slices"])
        for _ in range(1 + secrets.randbelow(3)):
            revealed[secrets.randbelow(n)] = secrets.token_hex(secrets.choice((0, 16, 32, 33)))
        variant = dict(sig, revealed_slices=revealed)
        assert spec_for(pk, MESSAGE, variant) == ots.verify_ots(pk, MESSAGE, variant)


def test_signature_on_another_message(keypair):
    kp, sig = keypair
    for message in ("another message", MESSAGE + " ", ""):
        digest = ots._message_digest(message, bytes.fromhex(kp["public_key"]["params_hash"]))
        variant = dict(sig, message_digest=digest.hex())
        expected = ots.verify_ots(kp["public_key"], message, variant)
        assert spec_for(kp["public_key"], message, variant) == expected
        assert not expected


def python_committed(cm, i, b):
    """What the slice loop compares against: ``pk_commitments[i][bit]``, or ``None`` when
    indexing raises or ``_ct_eq`` would raise on a non-string."""
    try:
        v = cm[i][bit_idx(b)]
    except (IndexError, KeyError, TypeError):
        return None
    return v if isinstance(v, str) else None


@pytest.mark.parametrize("cm", [
    [["aa", "bb"], ["cc", "dd"]],
    [["aa"], ["cc", "dd", "ee"], []],
    [["aa", 1], [None, "dd"], [["x"], {"k": "v"}]],
    ["ab", "c", ""],
    [{"0": "aa", "1": "bb"}, 3, None, True, 2.5],
    "abc",
    "",
    {"0": [["aa", "bb"]]},
    None,
    17,
    False,
])
def test_committed_at_matches_python_indexing(cm):
    for i in range(5):
        for b in (False, True):
            assert committed_at(cm, i, b) == python_committed(cm, i, b), (cm, i, b)
