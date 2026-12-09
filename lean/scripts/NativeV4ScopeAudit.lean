import Lean
import WaveLockProofs.NativeV4Scope

open Lean Elab Command

elab "#audit_native_v4" : command => do
  let env ← getEnv
  let some idx := env.getModuleIdx? `WaveLockProofs.NativeV4Scope |
    throwError "v4 module not imported"
  let names := (env.header.moduleData[idx.toNat]!).constNames
  let approved : List Name := [``propext, ``Classical.choice, ``Quot.sound]
  for n in names do
    let some ci := env.find? n | continue
    let axs ← liftCoreM (collectAxioms n)
    for a in axs do
      unless approved.contains a do
        throwError "{n} depends on unapproved assumption {a}"
    match ci with
    | .axiomInfo _ | .opaqueInfo _ => throwError "unexpected declaration {n}"
    | _ => pure ()
  for n in [`WaveLockProofs.NativeV4.dRoundInverse,
      `WaveLockProofs.NativeV4.packedBlockBinding,
      `WaveLockProofs.NativeV4.commutingSurrogate,
      `WaveLockProofs.NativeV4.noSecondConsumption,
      `WaveLockProofs.NativeV4.wotsChecksumAntichain] do
    match env.find? n with
    | some (.thmInfo _) =>
      let axs ← liftCoreM (collectAxioms n)
      logInfo m!"{n}: {axs.toList}"
    | _ => throwError "missing theorem {n}"
  logInfo m!"Native v4 strict audit passed: {names.size} constants"

#audit_native_v4
