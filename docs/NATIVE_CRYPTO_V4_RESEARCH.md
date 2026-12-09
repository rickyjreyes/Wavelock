# Native crypto v4: context binding, reversible block binding, spectral obstruction

**Research only; no production, secret, fund, or post-quantum security claim.**
Parent: v3 commit `0bfeffda9b3037639c0e539d6a3b4eb120b1d10e`.
All eight P0 issues remain open. No deployed implementation or existing Lean theorem is changed. New
scoped Lean conclusions are isolated in NativeV4Scope.

## #61: fifth asymmetric candidate rejected

Let G be the public boundary-conditioned wave stencil of v3, viewed as an
n by n matrix over the frozen prime field, and g a public vector.
Private polynomial coefficients a,b of degree < n define public vectors
A=a(G)g and B=b(G)g. Authorized shared state is a(G)B=b(G)A.

Form the public Krylov matrix K=[g,Gg,...,G^(n-1)g]. Solve Kc=A by
field Gaussian elimination. There is a solution because the honest a
is one. Even if K is rank deficient and c differs from a,

    (c(G)-a(G))g = 0
    (c(G)-a(G))B = b(G)(c(G)-a(G))g = 0.

Thus c(G)B recovers the exact shared vector, without recovering either
private coefficient vector. The attack is polynomial in n, not bounded
exponent enumeration. Cayley-Hamilton also reduces higher polynomial
degrees to this span. The executable test covers nine seeded instances
on 2x2, 3x3 and 4x4 wave lattices plus a rank-one example where coefficients
are nonunique. This rules out this commuting *linear spectral filter*
construction, not nonlinear noisy or noncommuting constructions generally.
No KEM key API is advertised.

## #51: reversible full-state binding for one varied block (Candidate D)

For a fixed clock, the two additive shears in v3 D have explicit inverses.
For a fixed block index and finalization flag, injection adds a known
counter/tag offset and a vector of the form (m,7m) on the rate coordinates.
Each packed m_i lies in [0,2^24), strictly below p.

Fix a common full prefix state. If two block outputs agree, invert all
32 rounds. Subtract the prefix and fixed offsets. Equality of wave rate
coordinates implies equality of each m_i in the packed range, hence
equality of the original 192-byte blocks. Every later *identical* packed
block is itself an invertible state translation followed by reversible
rounds, so it can be rewound. This proves distinct final **full states**
for messages with aligned equal prefix and suffix blocks and exactly one
different packed block, even if the differing block is not the last.

Executable inverse/recovery tests include an internal varied block and
a known final suffix. The frozen frame, padding, and length blocks must
be included in the equality condition. This is not an injectivity theorem
for the projected digest, arbitrary distinct prefixes, or variable
lengths. It does not repair Candidate B or C, solve the pigeonhole
obstruction, or assert an attack cost. The derivation is mathematical
and tested; the new Lean module checks frozen-field rate-cell binding,
round inversion, and arbitrary fixed-clock round-sequence injectivity.
The Python drive functions and byte framing have not been refined into
this module.

## #59/#60: Candidate D standalone XOF, KDF and SIV

The separate v4 API uses the same frozen D rounds and framing and new
domains. XOF: expand(v4-d-xof, [message], length).
KDF: expand(v4-d-kdf, [32-byte key, purpose, context, u32be(length)],
length). Outputs are limited to 4096 bytes. The scalar reference uses
independent per-cell round evaluation with the shared framing and padding.
Tests pin reference parity and exact XOF/KDF vectors.

SIV uses distinct derived 32-byte tag and stream keys, purpose tags
"tag" and "stream" and context WL-NATIVE-D-SIV-v4. The tag input is
[mac-key, version, 24-byte nonce, aad, plaintext], output 32 bytes.
The stream input is [stream-key, version, nonce, tag], output exactly
the plaintext length. Ciphertext is plaintext XOR stream. Decrypt checks
a recomputed tag using compare_digest before returning plaintext.
The identical (key,nonce,aad,plaintext) tuple leaks equality by design.

Ideal-function conditional argument (classical): replace the two keyed
maps with independent ideal random functions, and the KDF outputs with
independent random keys. For q distinct encryption tuples, except for
a collision in the tag outputs (probability at most q(q-1)/2^257),
every (nonce,tag) stream input is distinct. Fresh stream masks are
uniform and independent, hence hide equal-length plaintexts apart from
equality of complete repeated tuples. This establishes only an ideal
encryption-oracle privacy argument; it is not a native PRF reduction,
a full adaptive CCA or authenticity proof, or a quantum oracle proof.
Candidate D reversibility alone does not instantiate the ideal functions.
Wrong-key, modified tag/nonce/ciphertext/AAD rejection and deterministic
nonce-reuse cases are functional regressions only.

## #41/#62/#63: concrete context replay and isolation

v3 stores the application context in the receiver trust row, but neither
its SIV transcript nor Receiver.accept compares that context to an
authenticated message field. A single genuine v3 signed envelope is
accepted in two local databases initialized with the same key/root and
different contexts, when external AAD is unchanged. This is a cross-context
replay in the stated shared-root model; it is not a signature forgery
or distributed consensus failure. The regression reproduces both accepts.

v4 binds the context and the complete SIV transcript into a distinct
48-byte Candidate D digest and compact signing purpose. Verification
uses a single exact receiver snapshot and commits against that snapshot
after authentication. No plaintext is returned before commit. Wire magic
is WL-COMPACT-SIV-v4 followed by NUL; the remaining layout is u32be
ciphertext length, 24-byte nonce, ciphertext, 32-byte tag, compact
signature wire. v3 and v4 are not silently interchangeable.

v3 compact leaf secret generation also depends only on the seed and
leaf index, not height or context. Reusing a seed across roots with
different heights reuses opening chains. v4 derives a tree-specific
seed from a caller-provided 32-byte unique tree identifier, height and
context, using Candidate D KDF. Reopening requires the same metadata;
creating independent stores for the same identifier is still unsafe.
This is domain separation conditional on KDF security, not proof of
secret uniqueness. Compact Winternitz chains and Merkle commitments
still use Candidate B. OS randomness and SQLite remain external
operational dependencies; compare_digest is a comparison utility.
No conventional cryptographic hash is introduced.

v4 has no native KEM, remote trust establishment, authenticated v4
rotation API, rollback-protection mechanism or distributed single-use
guarantee. v3 historical behavior and signatures remain unchanged.

### Legacy OTS revealed-value consumption (#41)

A second set of experiments creates public-verifier-valid custom tables
over identical 32-byte opening values with different parameter tags,
fingerprints, key IDs and commitment roots. The existing reference
OTSReplayLedger accepts both signatures even when revealed openings
overlap. The separate ValueLedger v6 stores decoded, already-public
opening bytes (not unexposed seed values), as unique BLOB keys in an
intact local SQLite store. Identity and opening insertion occur in
one transaction. Conflicts roll back the whole transaction. Strict
32-byte openings and no duplicate values within a signature are
required; this changes the acceptance profile and is not migrated
into production or consensus. Tests cover custom recommitment,
restart, invalid signatures, conflict rollback and simultaneous claims.
No historical ledger migration, trusted rollback anchor, or full
Python-to-Lean refinement is established.

### Lean scope and reduction evidence (#41/#51/#52/#61/#62)

NativeV4Scope.lean uses Lean 4.23.0 with no new assumptions beyond
standard arithmetic and explicitly stated algebra. It proves exact
modular cancellation for p=2147483647, D-round inverse, arbitrary
fixed-clock round-sequence injectivity, packed rate-block binding,
the commuting surrogate identity, rejection of reused disclosed
values in an abstract atomic transition, and the WOTS checksum
antichain property. The latter means if every digest digit and
checksum digit can only be increased, and both checksums satisfy
sum(digits)+base4(checksum)=384, then the digest digits are identical.
The Python test checks this relation on actual compact digests.
This does not establish native digest collision resistance or chain
preimage resistance and is not an EUF-CMA reduction.

Standalone kernel compilation and strict declaration audit passed
for 67 constants. All dependencies are among propext and Quot.sound
(or none). The new module is imported into the project with a
separate strict audit in CI; the historical receipt is unchanged.
Full project verification is tracked separately.


## Reproduction

    python -m pytest tests/test_native_crypto_v4*.py -q
    python -m pytest tests/ -m "not slow" -q

The tests include actual v3 replay, v4 rejection, v4 local replay
rejection, exact spectral attack, full-state block recovery, scalar
XOF/KDF parity, key separation, and SIV functional checks.

Local receipts: full fast suite on initial v4 (672 passed, 10 skipped; 6 subtests passed), complete seven-test v4 file (7 passed), additional value-ledger/checksum file (3 passed). These runs overlap and are not summed.
