# WaveLock native cryptography: isolated v0 research build

**UNVALIDATED. NOT FOR PRODUCTION, FUNDS, OR SECRETS.** This namespace is an
experimental implementation checkpoint for issues #59–#63. It is not a
replacement for the existing encryption/OTS CLI, does not change CC-Core-v1-B
or its vectors, and makes no classical or post-quantum security claim.

## Implemented and blocked

| Issue | Implementation | Security status |
|---|---|---|
| #59 | Native hash, XOF, keyed expansion | Unproved; fixed CC-Core-v1-B parameters |
| #60 | Native pre-shared-key encrypt-then-tag candidate | Unproved PRF, authentication and composition |
| #61 | Naive iteration-count agreement negative control | OPEN: no justified trapdoor or native KEM |
| #62 | Native-hash Lamport OTS, process-local single-use API | Unproved one-time unforgeability; no durable or distributed state |
| #63 | Signed pre-shared-key envelope functional integration | OPEN: no native KEM or quantum security argument |

All five remain open. This is an experimental build, not a proof of security.

## Exact semantics

In `wavelock/native_crypto/core.py`, the byte transcript is
`b"WaveLock-Native-Research-v0" || 0x00 || u8(domain_length) || domain ||
u8(field_count) || (u32be(field_length) || field)*`.
Domain length 1–64; at most 16 fields, each at most 8192 bytes. Outputs are
bounded to 4096 bytes. The underlying absorb/squeeze uses the frozen
CC-Core-v1-B optimized path, with its global round clock and padding unchanged.
The pure-Python core independently reproduces the XOF vector. No conventional
hash is used by these routines.

- Hash: 32 bytes in domain `hash`.
- XOF: prefix-consistent requested bytes in domain `xof`.
- KDF: domain `kdf`, fields (32-byte key, context, u32be(output length)).
  This is a keyed expansion candidate only, not an entropy extractor or a
  password hashing function.
- Encryption: independent candidate keys from KDF contexts
  `etm-encryption` and `etm-authentication`; fresh 24-byte OS-generated nonce;
  stream = domain `etm-stream` over (enc key, version, nonce), XOR plaintext;
  32-byte tag = domain `etm-tag` over (MAC key, version, nonce, AAD, ciphertext).
  Version `WL-NATIVE-ETM-v0`; up to 4096 bytes each of payload and AAD.
  Compare full tag before producing plaintext; no caller-supplied nonce.
  Replays are not prevented by authentication. No secure erasure or
  side-channel resistance is established.
- OTS: 512 independent OS-random 32-byte secret slices; ordered public
  concatenation of 512 commitments in domain `ots-commit`, over
  (u16be(index), secret). Message digest domain `ots-message` binds both
  8192-byte halves of the public key and message. MSB-first digest bit i
  selects slice 2i+bit; concatenate the 256 selected secrets. Public key is
  16384 bytes; signature is 8192 bytes. Verification requires a trusted
  external public key, checks every selected commitment, and rejects malformed
  length. In-memory signing key consumes once with a process lock; ordinary
  copy/serialization and forked-process signing are rejected. This is not
  rollback-resistant, distributed, or a secure key-storage system. Python
  memory cannot guarantee zeroization.
- Integrated workflow: pre-shared key seal, then OTS signs a 32-byte digest
  in domain `signed-envelope` binding (version, nonce, ciphertext, tag, AAD).
  Receiver verifies against a separately trusted public key, then checks
  authentication/decrypts. No key exchange, identity infrastructure, replay
  ledger, or wire codec is provided by v0.

OS entropy and constant-time byte comparison helpers are incidental
dependencies; no RSA, ECC, lattice KEM, AES, SHA or ChaCha primitive is invoked
by the new native namespace.

## Why #61 stays open

A one-way digest does not give a public-key trapdoor. The wave round is not
injective (see #51), which also prevents treating it as a general reversible
trapdoor permutation. A tempting commutative iteration agreement would publish
A = F^a(g), B = F^b(g) and compute F^(a+b)(g). If the honest implementation
computes F^a serially, public orbit enumeration from g reaches A in at most a
rounds, and any matching exponent t yields F^t(B) = F^b(A). Thus the observer
can recover the shared state with work comparable to honest evaluation, even
if the orbit is not injective. The executable bounded negative control in
`kem_research.py` tests this exact construction. It is NOT a general
impossibility theorem for different trapdoor constructions, nor a KEM API.
No fake public-key implementation or hidden conventional fallback is supplied.

## Outstanding security obligations

- CC-Core-v1-B's state mergers and singular reachability are documented in
  #51; the counting result for messages of length >=1984 bytes does not give
  an efficient attack, nor does it establish shorter-message security.
- The XOF's longer output is not evidence of increased security. Native keyed
  expansion is not established pseudorandom; authentication and encryption
  are conditional on new, independent PRF and unforgeability assumptions.
- The OTS inherits unproved native preimage/second-preimage and digest
  properties; index and public-key binding do not establish security.
- No scalable security parameter family or average-case hardness reduction,
  quantum query model/resource analysis, production entropy lifecycle,
  side-channel review, independent cryptanalysis or CCA/unforgeability claim
  has been completed. #32, #35, #37, #51, #52 remain relevant.
- Maintain established cryptography as the production reference. Do not switch
  any default path to these experiments.

## Reproduce

```sh
python -m pytest tests/test_native_crypto_v0.py -q
```

The suite checks fixed hash/XOF/KDF/cipher vectors, reference squeeze parity,
domain framing, length limits, nonce freshness, boundary roundtrips, tag/AAD
tampering, public-only verification, consumed keys, signature/context
tampering and the bounded orbit obstruction. Passing tests establishes
functional conformance only.

### Fixed framing and input validation audit (December 9, 2026)

For #51, fix the bytes before and after one field of length L, including all
length prefixes. Candidate B has at most (2^31−1)^512 field states at the
common final clock. There are 256^L choices of field contents. For L ≥ 1984
the latter exceeds the former. Distinct contents give distinct framed messages
by list cancellation. The Lean statement `Reachable.fixed_context_merger`
compares both fields and the clock and requires admissible total length.
For #59 this applies inside the v0 hash domain even with its 8192-byte field
cap. Domain separation addresses ambiguity between uses. It cannot restore
injectivity within a domain. This argument supplies neither witnesses nor a
bound on the work required to find them.

For #60 and #63 the signed-envelope reader checks the version type and value,
nonce, payload, AAD and tag lengths before processing its OTS transcript.
This is structural validation. Public-key trust, authenticity and resistance
to timing leakage are separate obligations.

At research head a635fb5, the lean4-trojan-horse integrity linter at 827819b
scanned 42 Lean files. Its 61 unmentioned-premise flags require semantic
review. Both other hits (sorryAx and native_decide) occur in deliberate
negative controls. The scanner does not establish Python correspondence.

| Issue | Remaining security obligation |
|---|---|
| #51 | Establish computational binding for the reachable domain, including the digest projection. |
| #52 | Instantiate reduction premises for a growing parameter family with explicit quantum-oracle access. |
| #59 | Establish native collision, preimage and keyed pseudorandomness bounds. KDF inputs require high-entropy keys. |
| #60 | Establish confidentiality and ciphertext integrity under the specified nonce policy. |
| #61 | Supply a trapdoor with a correctness argument and a defensible average-case assumption for a CCA-secure KEM. |
| #62 | Prove public-verifier unforgeability including digest, opening chains, Merkle authentication and key use. |
| #63 | Compose the KEM, authentication, trust establishment, key lifecycle and replay policy. |

SHA-256 and SHAKE256 are the hash and XOF comparators, HKDF is the derivation
comparator, and ChaCha20-Poly1305 is the AEAD comparator. ML-KEM is the
key-establishment comparator. ML-DSA and SLH-DSA are the public-signature
comparators. The deployed experimental encryption wrapper uses X25519, HKDF
and ChaCha20-Poly1305. Its classical key agreement provides no PQ fallback.

The v0 squeeze packer formerly branched in Python on each output bit, which
can be secret-derived during keyed expansion. The packer now performs the
same shift and OR for each bit. Partial-byte and round-boundary vectors check
agreement with the scalar implementation. Python, NumPy, allocation, field
arithmetic, and the complete signing path have no constant-time guarantee.
No timing leakage magnitude has been established.

The #52 audit also inspected three flagged declarations directly.
`ReductionOverhead.poly` uses its flagged bounds via projection and method
notation. `forgery_event_cover` uses both parts of its forgery hypothesis in
the case split. `negligible_of_bound` uses the negligible advantages in its
sum bound. These statements transfer assumptions; their proofs do not
supply negligible advantages for a concrete WaveLock parameter family.

Run `python -m scripts.native_comparator_benchmark` for the 32-byte
single-message comparison. Benchmark-only dependencies and sample counts
are recorded in `audit/artifacts/native_crypto_v0_comparators.json`.
Key generation is outside signing timings. Each native OTS sample uses
a fresh key. All timings include Python call overhead, and the optimized
backends differ. The absence of a native KEM is recorded as null.

For the 256-bit v0 digest, ideal random-function query benchmarks at constant
success probability are of order 2^128 classical and 2^(256/3) coherent
quantum queries for a collision, and 2^256 classical and 2^128 coherent
quantum queries for a random target preimage over a sufficiently large input
domain. These reference exponents exclude memory, gate and oracle
implementation costs. They are not lower bounds for Candidate B. A 32-byte
key specifies a representation size. The random-key experiment samples it
uniformly and independently; a password or low-entropy source does not
instantiate that experiment. With independent uniform 192-bit v0 nonces the
union bound on any repeat among q encryptions is q(q−1)/2^193.

At the verified v4 tag `verified-native-v4-a635fb5`, an independent bounded
check evaluated the first 32 XOF bytes of each unsigned big-endian two-byte
encoding of integers 0 through 255. The D batch path used domain `v4-d-xof`
and one message field. All 256 outputs differed. Over the 128 adjacent pairs
(0,1), (2,3), …, (254,255), output Hamming distance ranged from 109 to 148
bits with mean 127.9140625. This measures one chosen input difference on a
small public set. It places no useful bound on rare differentials or on
preimage, state-recovery, or collision complexity.

CI runs the pinned TrojanAudit theorem and predicate checks over the
imported WaveLock modules and retains the candidate log. The existing
transitive axiom check runs separately. Neither procedure verifies that
every theorem represents its English claim or the executable protocol.
