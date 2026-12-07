# Native crypto v3: joint reversibility, noncommutative obstruction, compact signatures

**Unvalidated research. Not for production, funds, or secrets.** This
checkpoint extends PRs #65/#66; no existing production path, version,
Lean file, round count or historical regression was modified.
All six P0 issues remain open.

## #61: independent noncommutative construction rejected

Use a finite, boundary-conditioned wave-stencil matrix G over the frozen
prime p on an n×n lattice (n=2..4 in the bounded implementation).
Its diagonal varies with position; nearest-neighbor entries use the
wave diffusion coefficient. Let S=M⊗I and T=I⊗N, for independently
sampled invertible n×n field matrices M,N. These two conjugation
actions commute even though arbitrary conjugation actions do not.

Key generation publishes A=S G S^-1. Encapsulation experiment publishes
B=T G T^-1 and computes K=T A T^-1. Authorized recovery computes
S B S^-1=K. These functions operate on actual public matrices, not
closures carrying the private key. No byte-level KEM API is advertised.

Attack: solve A X = X G with X=M'⊗I. This is a public homogeneous
linear system with n² unknowns and n^4 scalar equations. The true M
is an invertible member of the solution space. Its determinant as a
polynomial in nullspace-basis coefficients is nonzero and degree n,
so a uniformly sampled combination is singular with probability at
most n/p (Schwartz-Zippel). For any invertible solution X, X commutes
with T, thus X B X^-1 = T A T^-1. Recovery never needs M or N.
Exact agreement and public recovery for n=2,3,4. Complexity is
polynomial field arithmetic. This rejects this particular separable
conjugation mechanism independently of the earlier orbit, hidden-shift
and causal trapdoor failures. A genuine quantum-hard native asymmetric
mechanism is unresolved. ML-KEM remains an external control (FIPS 203).

## #51: Candidate C has exact joint-state mergers

The known constant wave fields 1 and 504492578 have identical
wave-next fields under the frozen wave round. Candidate C can conditionally
invert its accumulator given any prior wave and target accumulator.
For any accumulator C and round clock, compute the next accumulator
from wave 1, then invert the accumulator step for wave 504492578.
The resulting two distinct joint inputs have identical next joint state.
The executable test verifies exact forward equality on the frozen
16×16 lattice. This refutes arbitrary-state joint injectivity of C
even though its conditional accumulator is bijective. It does not
exhibit a reachable byte-message collision.

### Candidate D: reversible joint lifting

Let H_t(x)=W_t F(x)+rho_t, where F is the frozen wave round.
D performs C1=C+H_(2t)(psi), psi1=psi+H_(2t+1)(C1). Inversion
requires only psi=psi1-H_(2t+1)(C1), C=C1-H_(2t)(psi).
Every fixed-clock round is bijective on the entire two-field state
regardless of whether F itself is bijective. The inverse and NumPy
implementation agree with scalar per-cell reference evaluation.
The new 384-bit digest domain is v3-d-hash384; shared absorption/pad
and squeeze semantics, frozen T rounds per step. This removes the
identified arbitrary-state round merger mechanism, but not the
pigeonhole bound on fixed-width absorbed state. Public inversion is
not security; no claim that D is a pseudorandom permutation,
collision-resistant hash, or suitable cryptographic sponge.
D is not substituted into encryption or signatures.

## #59: batch implementation and explicit Candidate C XOF/KDF

Batch evaluation groups up to 64 independent framed records by padded
length and vectorizes identical finite-field operations and clocks.
C hash384 preserves the v2 domain and bit-exact outputs; D has its own
domain. Both reference implementations agree on mixed input lengths.
New C domains v3-c-xof and v3-c-kdf are isolated: XOF prefix
consistency (0..4096 bytes) and KDF binding to key, purpose, context
and requested length. These are unproved constructions,
not entropy extractors, password KDFs or quantum security claims.

The reproducible 32-message benchmark recorded a 6.31× speedup
(0.642 s serial versus 0.102 s batched, medians of three runs).
This is throughput for independent messages, not single-message latency
or assurance of security. Prior 256-bit/384-bit generic quantum query
targets remain only ideal-oracle reference estimates. Full-digest
collision search, state reconstruction and PRF reductions remain open.

## #62: compact Winternitz-style Merkle research signatures

The separate WOTS-4 design uses 128 base-4 message digits and 5
base-4 digits of checksum sum(3-d_i), with 133 32-byte chains.
Each chain has three domain-separated steps, bound to leaf, chain
index, and step. Message hash binds tree root, height, leaf index,
purpose and message. The signer derives leaf secrets from an
externally supplied seed; endpoints compress to a 48-byte leaf;
Merkle nodes bind level/index/children. Receiver reconstructs
endpoints from signature and verifies against trusted root and path.
The checksum prevents increasing all digits to form a distinct valid
digit vector conditional on no digest collision; not a full EUF-CMA
or quantum reduction.

Inspired by hash-based signatures such as RFC 8391
(https://www.rfc-editor.org/rfc/rfc8391.html), but NOT standardized
WOTS+, XMSS or SLH-DSA. Relies on unvalidated Candidate B
hash, keyed secret expansion and chain/preimage assumptions.
No independent assurance, hardware key storage, side-channel
resistance or secure erasure claimed.

API tree height 1..6 (2..64 leaves); only height 1 exercised end-to-end.
Creation computes every leaf and opening recomputes the tree, so larger
heights remain expensive. Signer commits next index to SQLite before
producing a signature. Same-intact-DB concurrent claims are serialized;
seed reuse across independent DBs, file snapshot rollback, or compromised
seed remain unsafe. No distributed one-time-state guarantee.

Wire: ASCII WL-COMPACT-WOTS-v3 + NUL, height byte, u32be index,
4256-byte chain signature, height×48-byte path. At height 1 the
wire is 4328 bytes versus v2 Lamport/Merkle's 24642 bytes,
an 82.44% reduction. Public root remains 48 bytes.

## #60/#63: compact signed SIV and local trust rotation

The new protocol encrypts with unchanged unvalidated v2 SIV and signs
the domain-separated v3-compact-siv envelope transcript under purpose
siv-envelope. Same nonce/different AAD and modified nonce/ciphertext/tag
regression cases tested. No chosen-ciphertext security proof or key
recovery lower bound established. Wire: ASCII WL-COMPACT-SIV-v3 + NUL,
u32be ciphertext length, 24-byte nonce, ciphertext (<=4096), 32-byte tag,
canonical compact signature wire. Plaintext returned only after both
authentication and receiver ledger commit. Pre-shared key required.

Initial root, height and application context explicitly trusted.
Receiver commits accepted (root,leaf) once using a transaction
that rechecks verified current root. Rotation has separate signing
purpose rotate and binds new root, new height and context.
Commit atomically consumes old leaf, records new root and updates
current trust state. Previously trusted roots rejected by intact local
ledger. Rotation authorizes a supplied root; it does not prove new
key possession. Tested restart, replay rejection, context binding,
root update and leaf exhaustion. No cross-host consensus, rollback-proof
storage, key exchange or secure remote identity distribution.

## Verification

    python -m unittest discover -s tests -p test_native_crypto_v3.py -v
    python -m scripts.native_crypto_v3_benchmark

Benchmark artifact records timings, wire sizes and public-intertwiner
attack timings. Tests are functional and scoped negative controls,
not security certification. Existing conventional production
dependencies and historical benchmark/inventory remain unchanged.
No issue closed. Tag current working master remotely before any merge;
earlier PRs must be merged in order.
