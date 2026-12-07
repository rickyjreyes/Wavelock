# Native crypto research v1: implementation and failure ledger

**UNVALIDATED — NOT FOR PRODUCTION, FUNDS OR SECRETS.** This increment
preserves the v0 primitive, vectors, and all production/default paths.
It adds an independent 384-bit digest experiment, explicit-purpose
keyed expansion, a canonical v1 wire/acceptance layer over v0, and a
reproducible asymmetric negative result. It is not a native KEM.

## #59 / #51: exact finite-state limitation

For a fixed input length and fixed transcript framing, the clock at the
end of absorption is fixed, and the entire state is two 256-element fields
over p = 2^31 − 1. There are at most p^512 distinct states.
For fixed-length arbitrary native-hash payloads, 256^1983 <= p^512 <
256^1984. Thus at length 1984 bytes and above (within the allowed field
limit), distinct payloads exist with identical absorbed states and
identical entire squeeze streams. This is a pigeonhole result, not a
constructive or efficient attack. It does not establish binding for
shorter messages. The bound applies to hash/XOF even with fixed domain
framing: framing is injective and all equal-length transcripts have the
same clock. The analogous bound cannot be used to infer a collision
among 32-byte fixed-size keys.

The v1 digest calls the frozen native expansion with domain
bytes `v1-hash384`, one message field, 48 output bytes. The purpose-bound
key expansion uses domain `v1-keyed-expand` and fields: 32-byte key,
1–64-byte purpose, context, u32be(output length); output 1–4096 bytes.
Both retain the v0 framing version and exact frozen absorb/squeeze map,
but distinct domain labels. The older hash, KDF, and OTS remain unchanged.
These new outputs are not established random or pseudorandom.

Ideal uniform n-bit oracle benchmarks (query counts, not gate counts):

| Output | Classical preimage | Classical collision | Quantum preimage | Quantum collision |
|---|---:|---:|---:|---:|
| 256 bits | 2^256 | 2^128 | 2^128 | ~2^85.3 |
| 384 bits | 2^384 | 2^192 | 2^192 | 2^128 |

These generic targets assume ideal oracle behavior; structural attacks
can be cheaper and quantum collision search has demanding memory
requirements. No logical qubit, T-gate, or depth estimate is established.
The 384-bit digest does not improve v0 OTS or imply 128-bit quantum
collision resistance for the actual map.

## #61: a second explicit native asymmetric obstruction

Test public oracle G_s(x) = F(x+s) − F(s) over the actual frozen wave
round F. The secret s is any 16×16 array over the field. F consists
of a linear stencil L plus the componentwise term −A u³, A=3.
For the all-ones array e:

    G_s(e) + G_s(−e) = −6 A s (mod p).

All linear and odd-in-e terms cancel, and e²=1 coordinatewise.
Since −18 is invertible modulo p, exactly two public evaluations recover
all 256 secret field elements. No oracle state, timing leakage, brute force
or quantum computer is required. This is a scoped exact break of this
specific hidden-shift candidate only, distinct from the v0 serial-orbit
obstruction. It does not rule out every possible native KEM.

A genuine native KEM still requires a new, explicitly characterized
asymmetry, average-case hardness, correctness and IND-CCA analysis.
There is deliberately no native encapsulate/decapsulate API masquerading
as a solution.

The optional external control uses the ML-KEM-768 backend from
`cryptography` when available. Key generation, public encapsulation and
private decapsulation operate on the FIPS 203 1184-byte encapsulation key,
1088-byte ciphertext and 32-byte shared secret. Incorrect-size input is
rejected; a same-size invalid ciphertext uses the backend's implicit
rejection semantics. It is **not native**, not a full encryption protocol,
and never selected as an implicit fallback. Unsupported versions fail
explicitly. References:
https://csrc.nist.gov/pubs/fips/203/final
and https://cryptography.io/en/latest/hazmat/primitives/asymmetric/mlkem/.

## #60 / #62 / #63: wire and durable local authenticated acceptance

Wire bytes are ASCII magic `WL-NATIVE-WIRE-v1` plus NUL,
u32be(ciphertext_length), 24-byte nonce, ciphertext (0..4096 bytes),
32-byte tag, 8192-byte OTS signature. No trailing bytes. The primitive
version is fixed to v0 `WL-NATIVE-ETM-v0`; decode reconstructs that exact
version. Associated data and trusted public key are supplied separately.
No wire negotiation; version mismatch fails closed. Signature and tag
are checked before plaintext leaves the acceptance API.

Create a fresh SQLite ledger explicitly using ReplayLedger.create(path).
Reopen via ReplayLedger(path); missing ledger does not get automatically
recreated. A unique row stores the complete 16384-byte trusted OTS public
key (not an unproved hash). After authentication and before returning
plaintext, the implementation commits its insertion under SQLite
transaction exclusion with synchronous=FULL. Failed auth never consumes
the key; successful acceptance consumes the key even if the process
crashes before returning plaintext. Duplicate or database failures reject.
The creation path is exclusive; a failed initialization requires operator
recovery, never silent replacement.

This protects a shared local ledger against concurrent/restarted receiver
acceptance, assuming the DB is not deleted, restored, replaced or
maliciously altered. It does not secure distributed consensus, rollback,
secret backup, malicious local database writers, or application side
effects after acceptance. Signing remains process-local, non-exportable
v0 OTS. No many-message signature or identity infrastructure claim.

## Games and dependency inventory

- Hash collision: output two distinct legal messages with equal digest.
  Second-preimage: given a particular message, find a distinct equal-digest
  message. Preimage: given a sampled digest, find a legal preimage.
- Keyed expansion: distinguish secret-key outputs from a random function
  on allowed purpose/context/length queries. Extraction from low-entropy
  sources is a distinct, unimplemented task.
- Symmetric confidentiality: distinguish chosen equal-length messages
  encrypted under fresh nonces, with a chosen-ciphertext decryption oracle
  excluding the challenge for IND-CCA. Integrity: produce a fresh accepted
  ciphertext/AAD. Neither follows from correctness or a hash collision bound.
- OTS: after at most one signing query, forge a signature on a new message
  under the same public key. Many-message security and quantum-access
  signing oracles require separate definitions and reductions.
- KEM: distinguish the real encapsulated secret from uniform, with
  decapsulation of nonchallenge ciphertexts in IND-CCA. The native
  hidden-shift proposal fails before there is a viable KEM to analyze.
- For QPT adversaries distinguish classical query access from coherent
  superposition oracle access; actual circuit/resource estimates and
  average-case reductions are outstanding. Do not imply security from
  nonlinear evolution, lack of Shor's classical target, or P vs NP.

Load-bearing production dependencies remain unchanged:
`wavelock/crypto/wavelock_encrypt.py` uses X25519, HKDF and
ChaCha20-Poly1305; `wavelock/crypto/wavelock_ots.py` uses hashlib/SHAKE;
chain hash families, consensus commitments, Merkle, migration and
artifacts use hashlib and/or HMAC; RCA reference kernel/memory also use
conventional hashing. Native v0/v1 research uses CC-Core-v1-B, OS entropy,
byte comparisons, NumPy and SQLite (local state), not conventional
cryptographic primitives. The separate optional ML-KEM control is an
explicit external cryptographic dependency, not a native component.

## Verify

    python -m pytest tests/test_native_crypto_v0.py tests/test_native_crypto_v1.py -q

All six issues remain open. #51's Lean obligations are not modified here.
No production default was changed. Passing these tests establishes
scoped conformance and the explicit negative controls, not security.
