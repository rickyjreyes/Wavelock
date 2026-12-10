import WaveLockProofs
import TrojanAudit

open Lean Meta Elab Command

/-- Inspect each imported WaveLock theorem and each local predicate definition.
The upstream inspector reports candidates. Interpretation requires the intended
security game and, for executable correspondence, the implementation. -/
elab "#inspect_wavelock" : command => do
  liftTermElabM do
    let env ← getEnv
    let mut theoremCount := 0
    let mut definitionCount := 0
    for modName in env.header.moduleNames do
      if modName.getRoot != `WaveLockProofs then continue
      let some idx := env.getModuleIdx? modName | throwError "missing module {modName}"
      for n in env.header.moduleData[idx.toNat]!.constNames do
        let ci ← getConstInfo n
        match ci with
        | .thmInfo _ =>
          TrojanAudit.inspectTheorem n ci
          theoremCount := theoremCount + 1
        | .defnInfo d =>
          TrojanAudit.inspectPredicate n ci d.value
          definitionCount := definitionCount + 1
        | _ => pure ()
    if theoremCount == 0 then throwError "empty project theorem inventory"
    TrojanAudit.emit [("event", toJson "inventory_complete"),
      ("theorems", toJson theoremCount), ("definitions", toJson definitionCount)]

set_option maxHeartbeats 0 in
#inspect_wavelock
