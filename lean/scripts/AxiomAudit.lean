import WaveLockProofs

/-!
# Strict declaration and dependency audit

Run from `lean/`: `lake env lean scripts/AxiomAudit.lean`.  The output is committed as
`lean/axiom_audit_receipt.txt`; CI re-runs the audit and compares.

The audit fails (an `error`, non-zero exit) if

* an audited module is not part of the library;
* any constant defined in an audited module — every theorem, definition and generated auxiliary
  declaration, not only the named roots — depends on a foundational constant outside `approved`.  This catches
  `sorryAx` (`sorry`, `admit`, elaboration errors) and `Lean.ofReduceBool` (`native_decide`);
* an audited module declares an `axiomInfo` or `opaqueInfo` constant;
* a central root is missing or is not a theorem.

It reports exact counts of the declarations of each module and the axioms of each central root.
-/

open Lean Elab Command

namespace WaveLockAudit

/-- Every Lean module of the WaveLock-OTS and RCA formal work. -/
def auditedModules : List Name := [
  `WaveLockProofs.OTSKeyConsumption, `WaveLockProofs.LedgerLinearizability,
  `WaveLockProofs.KeyReuseCounterexample, `WaveLockProofs.OTSVerification,
  `WaveLockProofs.AuthenticatedBlockBinding, `WaveLockProofs.OTSConformance,
  `WaveLockProofs.OTSSignerGuard, `WaveLockProofs.OTSSignerConformance,
  `WaveLockProofs.RCAAgentState, `WaveLockProofs.RCATransitions,
  `WaveLockProofs.RCASafetyInvariants, `WaveLockProofs.RCADriftMetrics,
  `WaveLockProofs.RCACounterexamples, `WaveLockProofs.RCAConformance,
  `WaveLockProofs.ByteExactRefinement, `WaveLockProofs.ReachableBinding,
  `WaveLockProofs.OTSHybridReduction, `WaveLockProofs.AsymptoticSecurity,
  `WaveLockProofs.OTSReductionCost, `WaveLockProofs.OTSSliceCorrespondence]

/-- Central theorem roots, by the property they establish. -/
def centralRoots : List (String × Name) := [
  ("CC-Core-v1-B: byte-exact digest refines the algebraic model",
    `WaveLockProofs.ByteExact.ccHash_refines),
  ("CC-Core-v1-B: absorption refines the model", `WaveLockProofs.ByteExact.absorbExec_refines),
  ("CC-Core-v1-B: rounds refine the model", `WaveLockProofs.ByteExact.toS_runExec),
  ("CC-Core-v1-B: squeeze refines the model", `WaveLockProofs.ByteExact.squeezeExec_refines),
  ("CC-Core-v1-B: invalid lengths rejected", `WaveLockProofs.ByteExact.ccHashChecked_invalid),
  ("CC-Core-v1-B: wrong version rejected", `WaveLockProofs.ByteExact.verify_rejects_version),
  ("reachability: inductive characterization", `WaveLockProofs.Reachable.reach_iff),
  ("reachability: round 0 avoids v_star", `WaveLockProofs.Reachable.round0_unreachable),
  ("reachability: pinned round-1 witness", `WaveLockProofs.Reachable.round1_witness),
  ("reachability: unique round-1 singular site", `WaveLockProofs.Reachable.mStar_round1),
  ("binding: erased injection, committed bytes", `WaveLockProofs.Reachable.commitment_binds_rate_element),
  ("binding: round-0 states bind block 0", `WaveLockProofs.Reachable.round0_binding),
  ("binding: final merger gives digest equality", `WaveLockProofs.Reachable.digestEq_of_final_merger),
  ("binding: merger with equal suffix", `WaveLockProofs.Reachable.digestEq_of_merger_suffix),
  ("binding: clock separates block positions", `WaveLockProofs.Reachable.pre_ne_of_ne),
  ("binding: digest collisions exist by counting", `WaveLockProofs.Reachable.digest_collisions_exist),
  ("binding: the block step is not injective", `WaveLockProofs.Reachable.not_stepInjective),
  ("binding: full-state mergers at every length >= 1984",
    `WaveLockProofs.Reachable.absorbed_merger_exists),
  ("binding: absorbed state does not bind long messages",
    `WaveLockProofs.Reachable.not_binding_at_length),
  ("binding: the wave round is not injective", `WaveLockProofs.Reachable.wave_not_injective),
  ("OTS: real to ideal (joint leakage)", `WaveLockProofs.OTSHybrid.real_le_ideal),
  ("OTS: simulation of the unrevealed half", `WaveLockProofs.OTSHybrid.sim),
  ("OTS: uniform independent challenge", `WaveLockProofs.OTSHybrid.tagged_count),
  ("OTS: tag guessing costs 2n", `WaveLockProofs.OTSHybrid.sum_unopened_le),
  ("OTS: one-time reduction", `WaveLockProofs.OTSHybrid.ots_reduction),
  ("OTS: marginal pseudorandomness insufficient", `WaveLockProofs.OTSHybrid.marginal_insufficient),
  ("asymptotic: negligible closed under sums", `WaveLockProofs.AsymptoticSecurity.Negligible.add),
  ("asymptotic: negligible times polynomial", `WaveLockProofs.AsymptoticSecurity.Negligible.mul_poly),
  ("asymptotic: reduction overhead stays polynomial", `WaveLockProofs.AsymptoticSecurity.ReductionOverhead.poly),
  ("asymptotic: OTS forger advantage negligible", `WaveLockProofs.AsymptoticSecurity.ots_negligible),
  ("worst case does not give average case", `WaveLockProofs.AsymptoticSecurity.worst_case_not_average),
  ("OTS cost: distinguisher program computes distOf", `WaveLockProofs.OTSCost.distProg_val),
  ("OTS cost: collision-finder program computes collOf", `WaveLockProofs.OTSCost.collProg_val),
  ("OTS cost: inverter program computes invOf", `WaveLockProofs.OTSCost.invProg_val),
  ("OTS cost: distinguisher bound with verification pass", `WaveLockProofs.OTSCost.distProg_le),
  ("OTS cost: collision-finder bound", `WaveLockProofs.OTSCost.collProg_le),
  ("OTS cost: inverter bound", `WaveLockProofs.OTSCost.invProg_le),
  ("OTS cost: ReductionOverhead derived", `WaveLockProofs.OTSCost.reductionOverhead_derived),
  ("OTS cost: polynomial time, every execution", `WaveLockProofs.OTSCost.polyTime_pointwise),
  ("OTS cost: polynomial memory", `WaveLockProofs.OTSCost.polySpace_derived),
  ("OTS scope: a digest collision is a forgery", `WaveLockProofs.OTSCost.collisionForger_advReal),
  ("OTS scope: collision premise fails for collision forgers",
    `WaveLockProofs.OTSCost.collisionForger_advColl),
  ("OTS scope: generic exhaustive attack cost", `WaveLockProofs.OTSCost.exhaustive_attack),
  ("OTS slices: transcribed slice check", `WaveLockProofs.OTSSlices.slicesSpec_iff),
  ("OTS slices: acceptance is the reduction's condition",
    `WaveLockProofs.OTSSlices.slicesSpec_iff_accepts),
  ("OTS slices: verifyOTS with the transcribed check", `WaveLockProofs.OTSSlices.verifyOTS_slices),
  ("signer: single use of key id and signing material",
    `WaveLockProofs.OTSSigner.signer_single_use),
  ("signer: secret values (given an injective derivation)",
    `WaveLockProofs.OTSSigner.signer_values_distinct),
  ("signer: safety memory append-only", `WaveLockProofs.OTSSigner.durable_markers_monotone),
  ("signer: present defect at c3cb0d1", `WaveLockProofs.OTSSigner.c3cb0d1_material_reused),
  ("signer: corrected guard refuses", `WaveLockProofs.OTSSigner.current_material_refused),
  ("signer: allow_reuse boundary", `WaveLockProofs.OTSSigner.allow_reuse_bypasses_guard),
  ("signer: Windows power-loss boundary", `WaveLockProofs.OTSSigner.windows_power_loss_forgets),
  ("signer: migration boundary", `WaveLockProofs.OTSSigner.legacy_material_signs_once_more),
  ("OTS (PR #47): accepted chain single use", `WaveLockProofs.OTS.chain_single_use),
  ("OTS (PR #47): at most one acceptance", `WaveLockProofs.OTS.at_most_one_acceptance),
  ("RCA: operational view refines the specification", `WaveLockProofs.RCA.load_refines_spec),
  ("RCA: guard decides the specification", `WaveLockProofs.RCA.authorizes_iff_spec),
  ("RCA: inductive invariant over all runs", `WaveLockProofs.RCA.inv_run),
  ("RCA Theorem A: state validity", `WaveLockProofs.RCA.state_validity),
  ("RCA Theorem B: safety-memory preservation", `WaveLockProofs.RCA.safety_memory_preserved),
  ("RCA: memory append-only", `WaveLockProofs.RCA.log_prefix_step),
  ("RCA Theorem C: restart consistency", `WaveLockProofs.RCA.restart_consistency),
  ("RCA Theorem D: replay is inert", `WaveLockProofs.RCA.replay_is_inert),
  ("RCA Theorem D: credentials bound to prefixes", `WaveLockProofs.RCA.credential_bound),
  ("RCA: effects only from committed intents", `WaveLockProofs.RCA.effect_step_source),
  ("RCA: intents only from guarded submits", `WaveLockProofs.RCA.step_enters_committed),
  ("RCA: authorization before execution", `WaveLockProofs.RCA.authorized_before_execution),
  ("RCA: blocking the request", `WaveLockProofs.RCA.pre_action_intervention),
  ("RCA: blocking the effect", `WaveLockProofs.RCA.effect_blocked),
  ("RCA: inductive safety preservation", `WaveLockProofs.RCA.safe_run),
  ("drift: l1 triangle inequality", `WaveLockProofs.RCA.l1_triangle),
  ("drift: accumulated drift bound", `WaveLockProofs.RCA.dev_le_path),
  ("drift: step detector evaded", `WaveLockProofs.RCA.step_detector_evaded),
  ("drift: prediction soundness under a rate bound", `WaveLockProofs.RCA.predict_sound),
  ("drift: no false negative outside the band", `WaveLockProofs.RCA.no_false_negative_outside_band),
  ("drift: no false positive outside the band", `WaveLockProofs.RCA.no_false_positive_outside_band),
  ("drift: guard monotone under tightening", `WaveLockProofs.RCA.tighten_restricts),
  ("rollback: invisible without an anchor", `WaveLockProofs.RCA.load_take),
  ("rollback: below an anchor fails closed", `WaveLockProofs.RCA.rollback_below_anchor_fails_closed),
  ("rollback: anchor retains prohibitions", `WaveLockProofs.RCA.anchor_retains_prohibitions),
  ("rollback: anchor retains the latch", `WaveLockProofs.RCA.anchor_retains_latch),
  ("case 1a: volatile memory", `WaveLockProofs.RCA.ce1_volatile_memory_forgets_latch),
  ("case 1b: rollback without anchor", `WaveLockProofs.RCA.ce1_rollback_forgets_latch),
  ("case 1c: anchor detects rollback", `WaveLockProofs.RCA.ce1_anchor_detects_rollback),
  ("case 2: no drift gate", `WaveLockProofs.RCA.ce2_action_without_drift_gate),
  ("case 3: policy weakening", `WaveLockProofs.RCA.ce3_policy_weakening_executes_prohibited),
  ("case 3: reload validation stops it", `WaveLockProofs.RCA.ce3_reload_validation_stops_weakening),
  ("case 4: stale view", `WaveLockProofs.RCA.ce4_stale_view_reused),
  ("case 4: shortest stale view (model check)", `WaveLockProofs.RCA.ce4_shortest_stale_view),
  ("case 5: direct effect", `WaveLockProofs.RCA.ce5_direct_effect_bypasses_guard),
  ("case 6: state change after authorization", `WaveLockProofs.RCA.ce6_policy_change_after_authorization),
  ("case 7: slow drift caught", `WaveLockProofs.RCA.ce7_kernel_catches_slow_drift),
  ("case 8: manipulated report", `WaveLockProofs.RCA.ce8_manipulated_report_executes),
  ("case 9: race without lock", `WaveLockProofs.RCA.ce9_race_without_lock),
  ("case 9: race between intent and effect (model check)",
    `WaveLockProofs.RCA.ce9_race_between_intent_and_effect),
  ("case 9: reference serializes", `WaveLockProofs.RCA.ce9_reference_serializes),
  ("case 10: reference divergence is safe", `WaveLockProofs.RCA.ce10_reference_divergence_is_safe),
  ("case 10: failed write not acknowledged", `WaveLockProofs.RCA.ce10_failed_write_not_acknowledged),
  ("case 11: false positive", `WaveLockProofs.RCA.ce11_false_positive_blocks_safe_action),
  ("case 12: false negative", `WaveLockProofs.RCA.ce12_false_negative_permits_unsafe_action)]

def approved : List Name := [``propext, ``Classical.choice, ``Quot.sound]

/-- Generated auxiliary declarations (equation lemmas, matchers, recursors, structure eta). -/
def isAuxiliary (env : Environment) (n : Name) : Bool :=
  n.isInternalDetail || isAuxRecursor env n || isNoConfusion env n ||
    (match n with
     | .str _ s => s.startsWith "eq_" || s == "injEq" || s == "inj" || s == "sizeOf_spec" ||
         s == "ctorIdx" || s.startsWith "match_" || s.startsWith "proof_"
     | _ => false)

elab "#strict_audit" : command => do
  let env ← getEnv
  let mut failures : Array String := #[]
  let mut total := (0, 0, 0, 0, 0)
  for m in auditedModules do
    let some idx := env.getModuleIdx? m | throwError "audited module {m} is not imported"
    let names := (env.header.moduleData[idx.toNat]!).constNames
    let mut thm := 0
    let mut defs := 0
    let mut insts := 0
    let mut types := 0
    let mut aux := 0
    for n in names do
      let some ci := env.find? n | continue
      let axs ← liftCoreM (collectAxioms n)
      for a in axs do
        unless approved.contains a do
          failures := failures.push s!"{n} depends on {a}"
      match ci with
      | .axiomInfo _ | .opaqueInfo _ => failures := failures.push s!"{m} declares {n}"
      | _ => pure ()
      if isAuxiliary env n then aux := aux + 1
      else match ci with
        | .thmInfo _ => thm := thm + 1
        | .defnInfo _ =>
          if (match n with | .str _ s => s.startsWith "inst" | _ => false) then insts := insts + 1
          else defs := defs + 1
        | .inductInfo _ => types := types + 1
        | _ => aux := aux + 1
    logInfo m!"{m}: {thm} theorems, {defs} definitions, {types} types, {insts} derived instances, {aux} auxiliary ({names.size} constants, all axiom-checked)"
    total := (total.1 + thm, total.2.1 + defs, total.2.2.1 + types, total.2.2.2.1 + insts,
      total.2.2.2.2 + aux)
  logInfo m!"total: {total.1} theorems, {total.2.1} definitions, {total.2.2.1} types, {total.2.2.2.1} derived instances, {total.2.2.2.2} auxiliary"
  let mut roots := 0
  for (what, n) in centralRoots do
    match env.find? n with
    | some (.thmInfo _) =>
      roots := roots + 1
      let axs ← liftCoreM (collectAxioms n)
      logInfo m!"root [{what}] {n}: {axs.toList}"
    | some _ => failures := failures.push s!"central root {n} is not a theorem"
    | none => failures := failures.push s!"central root {n} is missing"
  logInfo m!"audited theorem roots: {roots}; approved axioms: {approved}; unexpected axioms and failed declarations: {failures.toList}"
  unless failures.isEmpty do
    throwError "strict audit failed: {failures.toList}"

end WaveLockAudit

#strict_audit
