# WaveLock native crypto v2: causal trapdoor falsification and hardening

**UNVALIDATED; NOT FOR PRODUCTION OR FUNDS.** Stacked on PR #65. No
existing version, production path, default, or Lean file is changed.
The actual executable software is the focus. All six P0s remain open.

## #61 — Causal polynomial trapdoor: implemented and refuted

A candidate central map T on n field coordinates uses a causal version
of the wave reaction and a squared nearest-predecessor difference:

    T_i(u) = u_i + D (u_(i-1)-u_(i-2))^2 - A u_(i-1)^3

Missing predecessors are zero. A and D are the frozen Design A
coefficients. Secret invertible matrices M,N mix the input and output:
the public map P(x)=N T(M x) is supplied as expanded degree-1, degree-2
and degree-3 coefficient vectors. The secret inverse unmasks N,
recovers u sequentially and unmasks M. Key generation and public
evaluation are implemented in `trapdoor.py`; bounded n=2..8. This is an
algebraic experiment, not production PKE or a KEM.

**Exact public inverse:** The degree-one coefficient matrix is J=NM; it
is invertible and immediately recoverable from public coefficients.
Starting with x_0=0, form

    x_(k+1) = x_k + J^-1 (y - P(x_k)).

In masked input coordinates u_k=M x_k this is
u_(k+1)=N^-1 y - (T(u_k)-u_k). Coordinate i depends only on earlier
coordinates of u_k. Inductively the first k coordinates are correct
after k steps; after n the entire inverse is obtained. This requires
one public matrix inversion and at most n evaluations of the public
polynomial, with polynomial arithmetic/size. It recovers the complete
preimage without either secret matrix. This eliminates this particular
causal-affine construction for any n, not all nonlinear or curvature
trapdoors. No IND-CPA/CCA KEM can be justified using this map as its
one-way trapdoor. The actual key recovery of the prior hidden-shift
proposal and serial orbit break are preserved.

No valid native KEM or justified average-case quantum-hard problem has
been established. ML-KEM-768 remains a separate external control
(FIPS 203, https://csrc.nist.gov/pubs/fips/203/final), never a silent
fallback or a claimed native replacement.

## #51 — Explicit full-state merger family in Candidate B

Let L_C = I+D_C Laplacian, and d=L_C C, componentwise over p. Candidate
B's accumulator is A_C d²+MU d+drive(psi,psi_next,t). For each cell,

    A_C d² + MU d = A_C (-MU/A_C-d)² + MU (-MU/A_C-d).

The frozen 256×256 diffusion matrix has full field rank. The executable
test verifies every column of L_C times its computed inverse equals
the identity. This allows independent reflection of each coordinate
of d and recovery of C via L_C^-1. If no d equals the double-root
value, all 2^256 masks yield distinct C states with the exact same
next (wave,accumulator) pair, for a fixed previous wave and clock.
Concrete representative masks are checked against the frozen optimized
coupled round at clock 41, including d=0 (no double root).

This is an exact arbitrary-state, one-round merger family, not a
byte-level message collision. No evidence that arbitrary reflected
accumulator states are reachable from the normative IV by legal
messages is claimed. The prior 1984-byte counting bound does not
provide such a witness either.

## #59 / #51 — Candidate C revision and bounded search

Candidate C retains the frozen F wave round, absorption, clock, padding,
rate, IV and squeeze comparisons; uses a distinct framed domain
`v2-candidate-c-hash384`. It replaces the accumulator step by

    C_next = d^5 + W(t)*(u + GAMMA*v) + rho(t) mod p.

Since gcd(5,p-1)=1, d^5 is bijective over the field (including zero).
With the verified invertibility of L_C, C_next determines C uniquely
conditional on previous psi and t; explicit inverse is implemented
and tested. The additive injection also removes the multiplicative
singular hyperplane in the injection for fixed v. This repair does
not imply joint (psi,C) injectivity or digest hardness: the wave
map remains non-injective, and fixed-width counting still applies.
It also demonstrates that conditional inversion of C becomes cheap;
this tradeoff is preserved for adversarial follow-up.

Pure integer per-cell and NumPy round implementations reproduce the
same 48-byte digests on independent test inputs. Absorption and
squeeze specification are shared. Frozen WaveLock vector:
3918a1f4863ff590c7782952bab92b312a57079f6f3b505bd13085578e7421505a766f7482f1db17a0c5de037d8697f3.

The bounded native hash256 search of 4-byte big-endian counters found
a 16-bit prefix collision after 209 queries: 00000075 / 000000d0
share prefix 1309 but **different full 256-bit digests**. This is
consistent with a birthday search on a truncated digest, not a full
hash break. Frozen full-digest regression included. The finite
32-bit-flip sample produced mean Hamming distances 128.84/256,
192.72/384 and 193.50/384 for native256, native384 and Candidate C
respectively; descriptive only, not a pseudorandomness test or proof.

The quantum generic ideal-oracle targets remain 2^(n/2) preimage and
2^(n/3) collision queries for n output bits, not security lower bounds.
No coherent oracle circuit, logical-qubit count, gate complexity or
quantum reduction is established for Candidate C.

## #60 — Nonce-reuse regression and native synthetic-IV candidate

The v0 stream XORs a plaintext with a stream dependent on key and nonce,
so forcing a nonce repeat gives ciphertext XOR = plaintext XOR. A
regression witnesses it. New `siv.py` independently derives 32-byte
tag and stream keys via purpose-bound native expansion. Tag is native
expansion over tag key, version, 24-byte nonce, AAD, plaintext;
stream is native expansion over stream key, version, nonce, tag.
Tag is 32 bytes, payload/AAD bounded to 4096 bytes each. Encryption
generates the nonce from OS randomness. Decryption computes plaintext
internally, checks full tag, and only returns on successful verification.

Changing plaintext or AAD changes the tested tags and stream when a
nonce repeats; identical inputs repeat ciphertext and leak equality.
The structure is SIV-inspired (RFC 9771/RFC 5297), not standardized
AES-SIV, and depends on unproved native PRF and composition assumptions.
It is not established nonce-misuse resistant, IND-CCA or INT-CTXT secure.
The experimental tag/stream primitives still use Candidate B, not
Candidate C. No migration of established encryption is made.

## #62 — Stateful many-message Lamport/Merkle prototype

The bounded research signer uses height 1..3 (2..8 signatures). The
caller supplies a random 32-byte secret seed from trusted external
storage. Four independent 4096-byte purpose-bound native expansions
per leaf produce 512 32-byte Lamport slices. Leaf commitments reuse
the frozen native OTS; a 48-byte leaf digest binds index and both
public key halves, and 48-byte node digests bind level, node index,
left and right. Domains are v2-merkle-leaf-secrets, v2-merkle-leaf,
v2-merkle-node and v2-merkle-message. Message digest binds root,
height, index and message. The 48-byte trusted public root and
height must be provided independently to verification.

A local SQLite ledger stores root, height and next unused index.
Creation is exclusive; opening missing/mismatched state fails.
Atomic claim commits with synchronous=FULL before deriving or exposing
a signature. An exception after claim burns the leaf. Concurrent
processes sharing one intact DB cannot claim the same index. The
receiver uses a separate unique (root,index) acceptance record only
after verification; replay across receiver restarts is rejected.

This requires one intact database per seed/root and external
protection of seed and root. The seed is not persisted by this code.
Restoring a database snapshot, creating another DB from the same seed,
or independent receivers on different hosts can still reuse/accept
leaves. A master seed compromise exposes all leaves. No hardware
key storage, distributed consensus, automatic secure rotation or
formal EUF-CMA/quantum security claim. Use a fresh seed/root for a new
tree; trust distribution remains out of scope. The leaf/message
hash is 256 bits; the 384-bit tree root alone cannot establish level
128 quantum signature security.

Signature wire: ASCII WL-MERKLE-v2 followed by NUL, height byte,
u32be leaf index, 16384-byte leaf public key, height×48-byte
authentication nodes in leaf-to-root order, 8192-byte OTS signature.
Strict lengths and index range enforced. This is deliberately large.

## #63 — Integrated native symmetric workflow, not public-key

Signed SIV wire: ASCII WL-SIGNED-SIV-v2 followed by NUL,
u32be ciphertext length, 24-byte nonce, ciphertext, 32-byte tag,
then the exact Merkle signature wire. The signature transcript binds
SIV version, nonce, ciphertext, tag and external AAD. Receiver
authenticates both encryption and signature, consumes leaf before
returning plaintext; no fallback to another version. External trusted
root/height and pre-shared encryption key are required. No key exchange
or distributed identity system.

The existing deployed X25519, SHA-family, HKDF and ChaCha20-Poly1305
dependencies remain exactly as before. The native research namespace
uses OS entropy, NumPy, SQLite and byte comparison; independent
standard comparison modules are explicitly external. The benchmark
script scans executable Python imports and records the matching
files; this is a static inventory, not a transitive dynamic audit.

## Reproduction

    python -m pytest tests/test_native_crypto_v0.py tests/test_native_crypto_v1.py tests/test_native_crypto_v2.py -q
    python -m scripts.native_crypto_v2_benchmark

See audit/artifacts/native_crypto_v2_benchmark.json for the observed
median of five timings and all static import hits. In one Linux Python
3.12 environment, native 1 KiB hash256 was ~27 ms, Candidate C hash384
~34 ms, SIV sealing ~491 ms, and the external AES-GCM control ~0.004 ms.
ML-KEM-768 encapsulation ~0.035 ms; rejected n=8 public polynomial
inversion ~2.5 ms. Timing controls are incomparable in security level
and measured under a shared runtime; do not infer attack costs from
these timings. Timing, bounded diagnostics and correctness do not
establish quantum or classical security. No issue is closed.
