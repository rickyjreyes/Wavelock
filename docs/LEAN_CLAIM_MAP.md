# WaveLock formalization map: issues #37 and #32

**Status:** Partial, rigorously scoped verification track. **Not** a cryptographic security proof.
**Historical publication:** [Release 22](https://doi.org/10.5281/zenodo.19122146), the published PDE-derived one-way-function proposal. Its exact historical assertions must be independently inventoried from the archived release; this mapping does **not** certify their original wording.
**Current experimental protocols:** `WaveLock-PDE-256-v0`, `CC-Core-v0-A`, `CC-Core-v1-B`, and `WaveLock-OTS` are separate and remain frozen.

| Source statement / category | Lean declaration | Required assumptions | Assessment |
| --- | --- | --- | --- |
| Candidate B injection `j_B(u,v)=u(1+γv)` (algebraic identity) | `candidateB_factor` | Field | Formalized |
| Candidate B injective for fixed nonsingular `v` (theorem) | `candidateB_injective` | Field; `1+γv ≠ 0` | Formalized |
| Zero injection on singular hyperplane (theorem) | `candidateB_singular`, `candidateB_zero_iff` | Field; for the former, zero factor | Formalized |
| Opposite-sign wave states and first-round injection separation (theorem) | `waveRound_odd`, `torusLap_odd`, `torusSignPair_injection_difference`, `candidateB_sign_separated` | Odd Laplacian; `2 ≠ 0`; nonzero amplitude | Formalized |
| One-round accumulator separation (conditional theorem) | `accumulator_sign_difference`, `accumulator_sign_separated` | Same starting accumulator/diffused value; nonzero weight; `2 ≠ 0`; nonzero amplitude | Formalized |
| Design A structured zero eigenmode collapse (symbolic theorem) | `waveRound_collapse` | Eigenvalue, squared amplitude, exact balance | Formalized conditionally; no exact 47-state enumeration |
| Global internal wave-round injectivity (false when witness exists) | `waveRound_not_injective_of_collapse` | A nonzero collapse witness and `2 ≠ 0` | Formalized conditional counterexample theorem |
| Deterministic Candidate B coupled round (definition) | `candidateBRound`, `runFrom`, `NormativeConstants.ccCoreRho0`, `ccCoreRho1` | Field; exact Python hexadecimal and modular constants | Corrected algebraic model; the byte-level function refines it (`ByteExact.ccHash_refines`, issue #50) |
| Byte-exact CC-Core-v1-B digest: IVs, padding, packing, counters, final tag, global round clock, `% p` placement, four-read squeeze with re-evolution, MSB-first serialization, invalid lengths (issue #50) | `ByteExact.ccHash`, `ccHashChecked`, `ccHash_refines`, `absorbExec_refines`, `toS_runExec`, `toF_waveExec`, `toF_accExec`, `toS_injectExec`, `squeezeExec_refines`, `ccHashChecked_valid`, `ccHashChecked_invalid`, `verify_rejects_version`, `verify_honest`, `absorbExec_clock`, `ccHash_length`, `tagPsi_ascii`, `tagAcc_ascii` | none | **Formalized for every message.** The executable Lean function mirrors `reference.py` statement by statement; its agreement with the CPython execution is executable conformance on the normative vectors (`lean/byte_exact_vectors_receipt.txt`, `tests/test_lean_byte_exact.py`), not a proof about the Python interpreter |
| Replay verifier acceptance (logical correctness) | `replay_accepts_honest`, `replay_rejects_wrong_version` | Same deterministic model/output supplied | Formalized for abstract output, **not** cryptographic authenticity |
| Abstract version/length framing (mathematical model) | `versionFrame_payload_injective`, `versionFrame_separates_versions` | List of natural-number symbols | Formalized; **not** byte encoder |
| Collision/second-preimage/inversion games (definitions) | `Collision`, `SecondPreimage`, `Inverts`, `SecondPreimageGame`, `InversionGame` | Explicit `H`, challenge, adversary | Specified; no security advantage bound |
| Intermediate separation cannot imply digest-level separation (counterexample) | `intermediate_injective_does_not_imply_digest_injective` | Noninjective downstream map | Formalized counterexample |
| Global injectivity fails if message set is larger than digest range (theorem) | `finite_output_collision` | Finite input/output with `n+1>n` | Formalized, **not** an efficient attack |
| Digest collision from equal reachable states (theorem) | `collision_if_same_absorbed_state`, `collision_if_same_evolved_state` | **Two distinct valid messages** reach same intermediate state | Formalized conditional bridge |
| 47-state digest separation / HD ≥ 105 (finite verification result) | None | Frozen dataset and complete replay / reflection | **Open Lean obligation**; documented exhaustive computational finding only |
| First-block singular-value exclusion for all 256 wave sites (restricted theorem) | `firstBlockRate_below_singular`, `firstAbsorbedWave_not_singular`, `absorbWaveBlock_first_matches_initial` | Bounded IV < 375; 3 byte rate elements; first block is not last | Full 256-site **pre-evolution** wave state formalized; later rounds and messages remain open |
| Exact two-digit counter arithmetic (theorem) | `counterDigits_injective` | Natural-number digits, prior to field reduction | Formalized, with field encoding bound still open |
| At least two padded blocks; no first-block finalization tag (theorem) | `paddedBlockCount_at_least_two`, `firstBlock_not_last` | Normative marker, zero-fill and length-block rule | Formalized integer-level count |
| Inductive reachability along the normative protocol (issue #51) | `Reachable.Reach`, `reach_iff`, `pre`, `mid`, `lift_mid_end`, `absorb_eq_pre` | none | **Formalized** |
| Round-0 `v_star` exclusion with the normative IV, every message | `Reachable.round0_unreachable` | none | **Formalized** (closes the field-valued IV gap of Theorem 1) |
| Pinned round-1 single-coordinate witness `m★` (`vstar_message_solver.json`, task D) | `Reachable.round1_witness`, `round1_unique`, `mStar_round1`, `mStar_reach`; `tests/test_lean_reachable_binding.py` ties `mStar` to the pinned hex | kernel evaluation (`decide +kernel`) | **Formalized** (was computer-assisted) |
| Its limited consequence: erased round-0 wave-injection, bytes committed to `C`, round-0 binding | `Reachable.round0_injection_erased`, `commitment_at_absorption`, `commitment_binds_rate_element`, `round0_binding`, `erasure_merges_nothing_at_round0` | none | **Formalized** for round 0 only; later rounds open |
| One-coordinate erasure vs full-state merger vs digest equality | `Reachable.Erasure`, `Merger`, `DigestEq`, `digestEq_of_final_merger`, `pre_eq_of_merger`, `digestEq_of_merger_suffix`, `pre_ne_of_ne`, `digest_collisions_exist` | equal block counts and equal later blocks where stated | **Formalized** implications; digest equality does not imply a merger |
| Step injectivity, the premise of the former sufficient binding condition | `Reachable.not_stepInjective`, `card_state_lt_step` | none | **Refuted**: the block step maps `p^576` (state, block) pairs into `p^512` states. `binding_of_stepInjective` (PR #55) assumed it and was therefore vacuous; withdrawn on 3 December 2026 |
| Full-state merger after absorption at every admissible length `L ≥ 1984` bytes (scoped counterexample) | `Reachable.absorbed_merger_exists`, `not_binding_at_length`, `card_state_lt_messages` | none | **Refuted** binding: two distinct messages of length `L` reach the same absorbed state, so these digest collisions arise in absorption. Counting proof; no explicit pair |
| Injectivity of the wave round | `Reachable.wave_not_injective` | none | **Refuted**: the constant fields `1` and `504492578` have the same image |
| Absorbed-state binding for messages shorter than 1984 bytes | None | — | **Open**: counting does not decide it and no merger is known |
| Multi-coordinate, full-lattice, persistent `v_star` reachability | None | solver `UNKNOWN` (timeouts) | **Open** |
| Normative reference vectors (implementation regression), with negative vectors for version, padding, counter and finalization mismatches | `scripts/ByteExactVectors.lean`, receipt `lean/byte_exact_vectors_receipt.txt` (diffed in CI); `tests/test_lean_byte_exact.py` | Python reference and optimized `cc_hash` | **Conformance**: 7 positive and 8 negative vectors agree between Lean and Python; each mutated digest differs from the specified one |
| Security-parameter games: preimage, second preimage, keyed collision, one-time EUF-CMA, sequential work (issue #52) | `AsymptoticSecurity.preimageAdv`, `secondPreimageAdv`, `collisionAdv`, `OTSHybrid.advReal`, `SeqWorkGame`; `Negligible`, `PolyBounded`, `Negligible.add`, `Negligible.mul_poly`, `ReductionOverhead.poly` | finite uniform coins; explicit cost bounds | **Specified** (sequential work: specification only) |
| WaveLock-OTS one-time reduction: `Adv_real ≤ Adv_joint + Adv_coll + 2n·Adv_pre` with explicit reductions (issue #52) | `OTSHybrid.ots_reduction`, `real_le_ideal`, `sim`, `tagged_count`, `sum_unopened_le`; asymptotic form `AsymptoticSecurity.ots_negligible` | joint leakage indistinguishability, digest collision resistance, tagged preimage resistance (named premises, not proved); `ReductionOverhead` for costs (derived in `OTSCost`, below) | **Formalized conditional reduction** |
| Marginal pseudorandomness of the seed-derived table does not suffice | `OTSHybrid.marginal_insufficient` | none | **Formalized counterexample** |
| Worst-case hardness (in particular `P ≠ NP`) does not give average-case one-wayness | `AsymptoticSecurity.worst_case_not_average` | none | **Formalized separation of notions** |
| Reduction costs derived from a cost semantics: the three reductions as programs over hash, digest, leakage, forger, read and comparison operations; exact costs; `ReductionOverhead`; polynomial time for every execution and polynomial memory (issue #52) | `OTSCost.distProg_val`, `collProg_val`, `invProg_val`, `distProg_cost`, `collProg_cost`, `invProg_cost`, `distProg_le`, `collProg_le`, `invProg_le`, `reductionOverhead_derived`, `polyTime_pointwise`, `polySpace_derived` | per-operation bounds `Bounds`, including the forger's cost `cA` and the cost `cV` of hashing its adversarial openings | **Formalized**. The distinguisher's verification pass (one digest, `n` hashes of the forged openings, `n + 1` comparisons) is not among the "`2n` commitment evaluations"; it is counted in `costS`. The forger's own cost is a hypothesis |
| The slice loop of `verify_ots` and `OTSCrypto.slicesOK`: acceptance is the reduction's condition `∀ i, H(i, D m i)(σ i) = pk(i, D m i)` for the parsed openings (issue #52) | `OTSSlices.slicesSpec_iff`, `slicesSpec_iff_accepts`, `withSlices`, `verifyOTS_slices`; `tests/test_ots_slice_conformance.py` | opaque `bytes.fromhex`, `bytes.hex`, `_public_slice`; CPython round trip `bytes.fromhex(b.hex()) == b` | **Formalized transcription**; conformance against `verify_ots` on real keys and adversarial slice lists (finite evidence, not a refinement proof) |
| A digest collision is a one-time forgery; existence of collisions versus their discovery (issues #52, #51) | `OTSCost.collisionForger_advReal`, `collisionForger_advColl`, `exists_collision`, `exhaustive_attack` | `m ≠ m'`, `D m = D m'` | **Formalized**: the collision forger wins with probability 1 with one signing query, so the non-uniform reading of one-time unforgeability and of the premise `hC` fails for every compressing digest. Generic discovery upper bound: `2^n + 1` digest evaluations. **No lower bound** on any attack cost |
| One-wayness, second-preimage resistance, collision resistance of the actual SHAKE256/PDE primitives | None | — | **Open research questions** (assumptions only) |
| Sequential work lower bound / no shortcut | None | Restricted computational cost model or complexity assumption | **Open research question** |
| WaveLock-OTS same-host single use: no accepted transition consumes an already-consumed `one_time_key_id`, fingerprint or commitment table, any interleaving, crashes, restarts, side-file loss (theorem) | `inv_run`, `chain_single_use`, `consume_fresh`, `at_most_one_acceptance`, `wavelock_ots_single_use`, `wavelock_ots_material_single_use`, `wavelock_ots_fresh_triple` | Trusted durable single-host store; `AcceptSound`; `LosslessRecon` ∨ no side-file loss (both proved for the Python instance) | Formalized; see [OTS formal verification](WAVELOCK_OTS_FORMAL_VERIFICATION.md) |
| One commitment table authorises at most one accepted block (theorem) | `distinct_material_distinct_tables`, `materialId_eq_of_decode_eq`, `relabelled_replays_keep_material`, `psi_relabel_verifies` | None for this direction; the converse needs Merkle-root collision resistance (`material_binding`) | Formalized; model ↔ `ots_material_id` by conformance traces |
| OTS acceptance never makes the node's own files unloadable (liveness theorem) | `loadable_run`, `wavelock_ots_no_self_dos` | No torn writes; `RecordAdmissible`, `ReconTotal` | Formalized; false at `b310ea5` (`legacy_*_key_id_*`), corrected |
| `verify_ots` fails closed and binds replay identities to the verified key (theorem) | `verifyOTS_sound`, `verifyOTS_identity`, `fingerprint_binding` | Opaque hashes; uniqueness only modulo an explicit fingerprint `Collision` | Formalized |
| OTS block signature binds the received block (theorem) | `verifyOTSBlock_binds`, `block_binding`, `block_relabel_needs_second_message` | Opaque transcript digest; conclusions are disjunctions with `Collision` / `TableUsedTwice` | Formalized, conditional |
| Global one-time use; rollback or cross-host safety; secret values recommitted under a new table (counterexample / boundary) | `rollback_reaccepts_identity`, `independent_nodes_both_accept`; PR #47 `copied_key_material_accepted_twice` (closed by `copied_key_material_rejected`) | — | **Counterexamples**; not provided by the implementation |
| WaveLock-OTS signing guard: no two signatures leave `sign_ots` with the same key id or the same signing material `(params_hash, seed)`, any interleaving, claim failures, crashes, restarts, POSIX power loss (theorem) | `signer_single_use`, `durable_markers_monotone` | One registry directory; no `allow_reuse`; registry not deleted; POSIX directory `fsync` | Formalized; 14 traces against `sign_ots`; see [signer guard](WAVELOCK_OTS_SIGNER_GUARD.md) |
| No two signatures reveal the same secret table through `sign_ots` (conditional theorem) | `signer_values_distinct` | Injective slice derivation (SHAKE-256 collision resistance) | Formalized, conditional |
| Signer boundaries: `allow_reuse`, a second registry, a wiped registry, Windows power loss, material signed before the change; one seed under two key ids at `c3cb0d1` (counterexamples) | `allow_reuse_bypasses_guard`, `second_registry_bypasses_guard`, `wiped_registry_forgets`, `windows_power_loss_forgets`, `legacy_material_signs_once_more`, `c3cb0d1_material_reused` | — | **Counterexamples**; the last is corrected (`current_material_refused`) |
| RCA reference kernel (PROPOSED, `wavelock/rca_reference`): inductive invariant and Theorems A–D (validity, memory preservation, restart consistency, replay) (theorem) | `inv_run`, `state_validity`, `safety_memory_preserved`, `log_prefix_step`, `restart_consistency`, `replay_is_inert`, `credential_bound` | In-boundary trace (no direct effect, rollback or tamper); honest `fsync`; credentials name exact prefixes | Formalized for the proposed reference; 25 traces; see [RCA formalization](RCA_FORMALIZATION.md) |
| RCA: every effect is preceded by a guarded decision on the then-current durable memory, with nothing written in between; unauthorized requests and effects are blocked; inductive safety (theorem) | `authorized_before_execution`, `effect_step_source`, `step_enters_committed`, `pre_action_intervention`, `effect_blocked`, `safe_run`, `load_refines_spec`, `authorizes_iff_spec` | As above | Formalized for the proposed reference |
| RCA drift metrics: L1 metric, accumulated-drift bound, prediction soundness, noise-band FP/FN freedom (theorem) | `l1_triangle`, `dev_le_path`, `predict_sound`, `no_false_negative_outside_band`, `no_false_positive_outside_band`, `tighten_restricts` | Same dimension; per-step rate bound (prediction); measurement error ≤ ε (band) | Formalized, conditional where stated; **no empirical detection claim** |
| RCA adversarial cases 1–12 and rollback (counterexamples and theorems) | `ce1_*` … `ce12_*`, `load_take`, `rollback_below_anchor_fails_closed`, `anchor_retains_prohibitions`, `anchor_retains_latch` | — | Counterexamples for each removed hypothesis; rollback is invisible without an external anchor |
| OTS unforgeability (EUF-CMA, one-time) | None | Adversary oracle model, explicit reduction to SHAKE256 properties | **Open research question** |

## CC-Core constant mismatch correction, October 29, 2026

The normative Python expressions have **not** changed. The earlier Lean model and
several written decimal annotations used incorrect conversions:

| Parameter | Normative Python expression | Correct decimal | Previously used incorrect decimal |
| --- | --- | ---: | ---: |
| RHO0 | `0x57434330` | 1464025904 | 1463898160 |
| RHO1 | `2654435761 % 2147483647` | 506952114 | 507468114 |
| Candidate B D_TAG | `0x57434332` | 1464025906 | 1463898162 |
| Candidate A D_TAG | `0x57434331` | 1464025905 | 1463898161 |

New `NormativeConstants.lean` certifies the exact integer equalities
and `gcd(RHO1, p-1)=186`. The previously documented claim that
the affine additive `rho_t` schedule has period `p-1` because its
slope is coprime to `p-1` was incorrect. Its actual standalone period
modulo `p` is `p`, because `p` is prime and RHO1 is nonzero.

`Protocol.lean` now draws the round constant from those exact expressions;
`BlockAbsorption.lean` now uses the correct finalization tag.
Python regression tests lock down the literal values and schedule.

**Scope:** correcting literal parameters is necessary but insufficient for
source-level verification. Historic prior CI runs with the wrong Lean
parameters do not prove the round model matches the frozen Python program.
The corrected source must pass full Lean and Python CI at its own final
commit. Full message processing, multi-block replay and comparison-squeeze
correspondence remain open.

## Distinguishing the different levels

A proof of `candidateB_injective` establishes a **single-coordinate** algebraic fact with fixed `v`. It does not establish injectivity of the coupled round or of the digest. The experimental 47-state result documents a *restricted family*, not a universal proof. A proof that the internal wave map merges arbitrary chosen states does not supply two valid byte-string messages that reach those states. Any reduction must explicitly connect the relevant layers and account for the adversary's computation and observables.

## Remaining work for #37

1. Retrieve the immutable Release 22 PDF, inventory all original mathematical claims and distinguish their historical definitions from later code revisions.
2. Extend the formal model to exact `ZMod 2147483647` constants and full byte-oriented padding, initialized IVs, counter/tag field injection and comparison squeeze (building on the proved packing and block-count lemmas); prove a trace relation to executable reference vectors.
3. Obtain a green pinned Lean CI run and keep CI's theorem checking separate from simulation tests.

## Remaining work for #32

1. Define parameterized families, attacker randomness/distributions, oracle interfaces and explicit work/memory accounting **separately** for PDE-256-v0, CC-Core-v1-B and OTS.
2. Bridge wave collisions to **valid-message reachable** collisions, or prove a quantified obstruction under exact protocol bounds. Neither has been done for the full field.
3. Prove a genuine conditional security reduction under auditable assumptions, or give a constructive full-protocol attack. Do not equate first-round binding with final digest binding.
4. Prove a sequential lower bound in a stated computational model, if possible. Deterministic iteration alone is not a complexity lower bound.

This checkpoint must not close #32 or #37 as complete.
