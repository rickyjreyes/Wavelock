import WaveLockProofs.MultiBlock

/-!
# Byte-exact CC-Core-v1-B reference function and its refinement (#50)

This module defines the complete executable byte-level function `ccHash : List Byte → List Byte`
of CC-Core-v1-B and proves that, for **every** message and every block, it equals the algebraic
model of `Protocol`/`MultiBlock` composed with the squeeze (`ccHash_refines`).

**The executable function** mirrors `wavelock/curvature_capacity_v1/reference.py` statement by
statement on flat arrays of natural numbers, with every `% p` exactly where Python has it:

| Lean | Python (`curvature_capacity_v1`) |
|---|---|
| `waveCell`, `waveExec` | `evolve.wave_one_round` |
| `lapCell`, `lapExec` | `commit._laplacian` |
| `accCell`, `accExec` | `commit.accumulator_step` (with `commit.injection`, `weight`, `spec.round_constant`) |
| `roundExec`, `runExec` | `evolve.coupled_one_round`, `coupled_evolve_T` |
| `ivExec tagPsi`, `ivExec tagAcc` | `state._iv_from_tag(IV_TAG_PSI / IV_TAG_C)` |
| `injectComp`, `injectExec` | `reference._inject_block` |
| `BytePadding.pad`, `BytePadding.packBlockNat` | `reference.pad`, `reference.pack_block` |
| `absorbExec` | `reference.absorb` |
| `squeezeBits`, `squeezeExec`, `packBits` | `reference.squeeze` (pairs `(t, t+128)`, re-evolution between reads, MSB-first) |
| `ccHash`, `ccHashChecked` | `reference.cc_hash` (`ValueError` above `MAX_INPUT_BITS` ↦ `none`) |

**The refinement** (`ccHash_refines`). The model side is `MultiBlock.absorb concreteEvolveT ivModel`
followed by `squeezeModel`, whose round map is `Protocol.candidateBRound` over `ZMod (2^31-1)` on
the torus layout. The proof is cell by cell: every executable cell is the canonical
representative of the model's field value (`toF_waveExec`, `toF_accExec`, `toS_runExec`,
`toS_injectExec`), all executable states are reduced (`Red`), and the squeeze comparisons of
canonical representatives agree (`squeezeBits_eq`).

**What remains conformance, not proof.** Agreement of this Lean function with the *Python
interpreter's* execution is checked on the normative vectors in `bytes_exact_vectors.json` by
`scripts/ByteExactVectors.lean` and `tests/test_lean_byte_exact.py` (executable cross-checks, plus
negative vectors for version, padding, counter and finalization mismatches). Universal equivalence
with CPython is not claimed: it would require a semantics of Python.
-/

namespace WaveLockProofs
namespace ByteExact

/-- `spec.P = 2^31 - 1`. -/
abbrev P : Nat := 2147483647

/-- Read cell `i` of a flat field (out-of-range reads give `0`; they never occur on 256 cells). -/
def rd (c : Array Nat) (i : Nat) : Nat := c.getD i 0

theorem rd_ofFn (f : Fin 256 → Nat) (i : Fin 256) : rd (Array.ofFn f) i = f i := by
  simp [rd]

theorem rd_ofFn_lt {f : Fin 256 → Nat} (hf : ∀ i, f i < P) (k : Nat) : rd (Array.ofFn f) k < P := by
  unfold rd
  by_cases hk : k < 256
  · simpa [hk] using hf ⟨k, hk⟩
  · simp [hk]

/-! ## The executable reference (mirrors `reference.py`) -/

/-- `evolve.wave_one_round`, cell `idx = 16 i + j`, with Python's exact reductions. -/
def waveCell (c : Array Nat) (idx : Nat) : Nat :=
  let i := idx / 16
  let j := idx % 16
  let row := i * 16
  let up := ((i + 15) % 16) * 16
  let down := ((i + 1) % 16) * 16
  let psi := rd c idx
  let t := psi * psi % P
  let bm := (1431655765 + (P - t)) % P
  let react := 3 * (psi * bm % P) % P
  let jl := (j + 15) % 16
  let jr := (j + 1) % 16
  let lap := (rd c (down + j) + rd c (up + j) + rd c (row + jr) + rd c (row + jl) +
    (P - 4) * psi % P) % P
  (psi + 5 * lap % P + react) % P

/-- `commit._laplacian`, cell `idx`. -/
def lapCell (c : Array Nat) (idx : Nat) : Nat :=
  let i := idx / 16
  let j := idx % 16
  let row := i * 16
  let up := ((i + 15) % 16) * 16
  let down := ((i + 1) % 16) * 16
  let jl := (j + 15) % 16
  let jr := (j + 1) % 16
  (rd c (down + j) + rd c (up + j) + rd c (row + jr) + rd c (row + jl) + (P - 4) * rd c idx % P) % P

/-- `commit.accumulator_step`, cell `x`, at global round `t`; `Cd` is the Laplacian of `C`. -/
def accCell (C psi pn Cd : Array Nat) (t x : Nat) : Nat :=
  let rho := (0x57434330 + 2654435761 % 2147483647 * t) % P
  let u := rd psi x
  let v := rd pn x
  let j := (u + 11 * (u * v % P)) % P
  let cd := (rd C x + 3 * rd Cd x % P) % P
  let w := (1 + (t + 1) * 40503 + (x + 1) * 50021 + (t + 1) * (x + 1) * 60013) % P
  (5 * cd + 2 * (cd * cd % P) % P + w * j % P + rho) % P

def waveExec (c : Array Nat) : Array Nat := Array.ofFn (n := 256) fun i => waveCell c i

def lapExec (c : Array Nat) : Array Nat := Array.ofFn (n := 256) fun i => lapCell c i

def accExec (C psi pn : Array Nat) (t : Nat) : Array Nat :=
  let Cd := lapExec C
  Array.ofFn (n := 256) fun x => accCell C psi pn Cd t x

/-- `evolve.coupled_one_round`. -/
def roundExec (t : Nat) (s : Array Nat × Array Nat) : Array Nat × Array Nat :=
  let pn := waveExec s.1
  (pn, accExec s.2 s.1 pn t)

/-- `evolve.coupled_evolve_T` for `n` rounds from global round `t`. -/
def runExec : Nat → Nat → Array Nat × Array Nat → Array Nat × Array Nat
  | _, 0, s => s
  | t, n + 1, s => runExec (t + 1) n (roundExec t s)

/-- `spec.IV_TAG_PSI = b"WaveLock-CC-Core-v0:psi"`. -/
def tagPsi : List Nat :=
  [87, 97, 118, 101, 76, 111, 99, 107, 45, 67, 67, 45, 67, 111, 114, 101, 45, 118, 48, 58, 112, 115, 105]

/-- `spec.IV_TAG_C = b"WaveLock-CC-Core-v0:acc"`. -/
def tagAcc : List Nat :=
  [87, 97, 118, 101, 76, 111, 99, 107, 45, 67, 67, 45, 67, 111, 114, 101, 45, 118, 48, 58, 97, 99, 99]

theorem tagPsi_ascii : tagPsi = "WaveLock-CC-Core-v0:psi".toList.map Char.toNat := by decide

theorem tagAcc_ascii : tagAcc = "WaveLock-CC-Core-v0:acc".toList.map Char.toNat := by decide

/-- `state._iv_from_tag`: cell `idx` is `(1 + idx + tag[idx mod 23]) mod p`. -/
def ivExec (tag : List Nat) : Array Nat :=
  Array.ofFn (n := 256) fun i => (1 + i.val + tag.getD (i.val % 23) 0) % P

/-- `reference._inject_block` on one field, with rate gain `gain` (`1` for `ψ`, `G = 7` for `C`). -/
def injectComp (gain : Nat) (st : Array Nat) (blk : Fin 64 → Nat) (k : Nat) (last : Bool) :
    Array Nat :=
  Array.ofFn (n := 256) fun i =>
    if h : i.val < 64 then (rd st i + gain * blk ⟨i.val, h⟩) % P
    else if i.val = 64 then (rd st i + (k + 1) % P * 7) % P
    else if i.val = 66 then (rd st i + (k + 1) / P * 7) % P
    else if i.val = 65 ∧ last = true then (rd st i + 0x57434332) % P
    else rd st i

def injectExec (s : Array Nat × Array Nat) (blk : Fin 64 → Nat) (k : Nat) (last : Bool) :
    Array Nat × Array Nat :=
  (injectComp 1 s.1 blk k last, injectComp 7 s.2 blk k last)

/-- `reference.absorb`, processing the remaining `n` of `nb` blocks. -/
def absorbExecAux (Pd : List Byte) (nb : Nat) :
    Nat → (Array Nat × Array Nat) × Nat → (Array Nat × Array Nat) × Nat
  | 0, st => st
  | n + 1, st =>
    absorbExecAux Pd nb n
      (runExec st.2 32 (injectExec st.1 (packBlockNat Pd (nb - (n + 1))) (nb - (n + 1))
        (nb - (n + 1) == nb - 1)), st.2 + 32)

def absorbExec (m : List Byte) : (Array Nat × Array Nat) × Nat :=
  absorbExecAux (pad m) ((pad m).length / 192) ((pad m).length / 192) ((ivExec tagPsi, ivExec tagAcc), 0)

/-- One squeeze read: bit `t` is `C[t] > C[t+128]`. -/
def squeezeBits (C : Array Nat) : List Bool :=
  List.ofFn fun t : Fin 64 => decide (rd C (t.val + 128) < rd C t.val)

/-- `reference.squeeze` with `n` reads and `T = 32` re-evolution rounds between reads. -/
def squeezeExec : Nat → Array Nat × Array Nat → Nat → List Bool
  | 0, _, _ => []
  | 1, s, _ => squeezeBits s.2
  | n + 2, s, ri => squeezeBits s.2 ++ squeezeExec (n + 1) (runExec ri 32 s) (ri + 32)

/-- MSB-first packing of a byte's bits. -/
def bitsByte (bs : List Bool) : Nat := bs.foldl (fun acc b => 2 * acc + if b then 1 else 0) 0

/-- `out[i >> 3] |= 1 << (7 - (i & 7))` over 256 bits: 32 digest bytes. -/
def packBits (bits : List Bool) : List Byte :=
  (List.range 32).map fun b =>
    ⟨bitsByte ((bits.drop (8 * b)).take 8) % 256, Nat.mod_lt _ (by norm_num)⟩

/-- **The byte-exact CC-Core-v1-B digest** (`reference.cc_hash`). -/
def ccHash (m : List Byte) : List Byte :=
  let st := absorbExec m
  packBits (squeezeExec 4 st.1 st.2)

/-- Python raises `ValueError` when `8·len(m) > 2^64 - 1`; such inputs are invalid. -/
def ccHashChecked (m : List Byte) : Option (List Byte) :=
  if 8 * m.length < 2 ^ 64 then some (ccHash m) else none

theorem ccHashChecked_valid {m : List Byte} (h : admissible m) : ccHashChecked m = some (ccHash m) := by
  rw [ccHashChecked, if_pos (show 8 * m.length < 2 ^ 64 from h)]

theorem ccHashChecked_invalid {m : List Byte} (h : ¬ admissible m) : ccHashChecked m = none := by
  rw [ccHashChecked, if_neg (show ¬ 8 * m.length < 2 ^ 64 from h)]

/-- The verifier contract: accept iff the version identifier and the recomputed digest match. -/
def verify (version : String) (m : List Byte) (claimed : List Byte) : Bool :=
  version == "WaveLock-CC-Core-v1" && ccHashChecked m == some claimed

theorem verify_rejects_version {v : String} (hv : v ≠ "WaveLock-CC-Core-v1") (m d : List Byte) :
    verify v m d = false := by
  simp [verify, hv]

theorem verify_honest {m : List Byte} (h : admissible m) :
    verify "WaveLock-CC-Core-v1" m (ccHash m) = true := by
  simp [verify, ccHashChecked_valid h]

/-! ## The algebraic model side -/

/-- `ψ_IV` and `C_IV` in the field. -/
def ivModel : CCState :=
  (fun i => ((1 + i.val + tagPsi.getD (i.val % 23) 0 : Nat) : CCField),
   fun i => ((1 + i.val + tagAcc.getD (i.val % 23) 0 : Nat) : CCField))

/-- The model squeeze: `n` reads of `squeezeRound`, with `concreteEvolveT` between reads. -/
noncomputable def squeezeModel : Nat → CCState → Nat → List Bool
  | 0, _, _ => []
  | 1, s, _ => List.ofFn (squeezeRound s.2)
  | n + 2, s, ri => List.ofFn (squeezeRound s.2) ++ squeezeModel (n + 1) (concreteEvolveT ri s) (ri + 32)

/-- The algebraic model's digest: `MultiBlock.absorb` with the round map of `Protocol`, then the
squeeze and the same MSB-first serialization. -/
noncomputable def ccHashModel (m : List Byte) : List Byte :=
  let st := absorb concreteEvolveT ivModel m
  packBits (squeezeModel 4 st.1 st.2)

/-! ## Cell-level refinement -/

/-- The field value of an executable flat field. -/
def toF (c : Array Nat) : Fin 256 → CCField := fun i => ((rd c i : Nat) : CCField)

def toS (s : Array Nat × Array Nat) : CCState := (toF s.1, toF s.2)

theorem cast_mod (a : Nat) : ((a % P : Nat) : CCField) = a := ZMod.natCast_mod a 2147483647

theorem cast_P_sub {t : Nat} (h : t ≤ P) : ((P - t : Nat) : CCField) = -(t : CCField) := by
  rw [Nat.cast_sub h, show ((P : Nat) : CCField) = 0 from ZMod.natCast_self 2147483647, zero_sub]

/-- The four torus neighbours of flat cell `i` (`flatIdx` of the shifted sites). -/
theorem nbr_down : ∀ i : Fin 256,
    (flatIdx (((i.val / 16 : Nat) : ZMod 16) + 1, ((i.val % 16 : Nat) : ZMod 16))).val =
      ((i.val / 16 + 1) % 16) * 16 + i.val % 16 := by decide +kernel

theorem nbr_up : ∀ i : Fin 256,
    (flatIdx (((i.val / 16 : Nat) : ZMod 16) - 1, ((i.val % 16 : Nat) : ZMod 16))).val =
      ((i.val / 16 + 15) % 16) * 16 + i.val % 16 := by decide +kernel

theorem nbr_right : ∀ i : Fin 256,
    (flatIdx (((i.val / 16 : Nat) : ZMod 16), ((i.val % 16 : Nat) : ZMod 16) + 1)).val =
      (i.val / 16) * 16 + (i.val % 16 + 1) % 16 := by decide +kernel

theorem nbr_left : ∀ i : Fin 256,
    (flatIdx (((i.val / 16 : Nat) : ZMod 16), ((i.val % 16 : Nat) : ZMod 16) - 1)).val =
      (i.val / 16) * 16 + (i.val % 16 + 15) % 16 := by decide +kernel

theorem flatIdx_self : ∀ i : Fin 256,
    flatIdx (((i.val / 16 : Nat) : ZMod 16), ((i.val % 16 : Nat) : ZMod 16)) = i := by decide +kernel

theorem cell_val : ∀ i : Fin 256,
    (((i.val / 16 : Nat) : ZMod 16).val * 16 + ((i.val % 16 : Nat) : ZMod 16).val) = i.val := by
  decide +kernel

theorem toTorus_fromTorus (f : TorusSite → CCField) : toTorus (fromTorus f) = f := by
  funext x
  simp only [toTorus, fromTorus, flatIdx]
  congr 1
  obtain ⟨a, b⟩ := x
  have key : ∀ a b : ZMod 16, (((a.val * 16 + b.val) / 16 : Nat) : ZMod 16) = a ∧
      (((a.val * 16 + b.val) % 16 : Nat) : ZMod 16) = b := by decide +kernel
  exact Prod.ext (key a b).1 (key a b).2

theorem fromTorus_toTorus (f : Fin 256 → CCField) : fromTorus (toTorus f) = f := by
  funext i
  simp only [toTorus, fromTorus]
  rw [flatIdx_self i]

/-- Reading a torus neighbour of the flat field. -/
theorem toTorus_toF (c : Array Nat) (x : TorusSite) : toTorus (toF c) x = ((rd c (flatIdx x).val : Nat) : CCField) := rfl

theorem toF_waveExec (c : Array Nat) :
    toF (waveExec c) = fromTorus (candidateBWave (toTorus (toF c))) := by
  funext i
  simp only [toF, waveExec, rd_ofFn, fromTorus, candidateBWave, waveRound, torusLap, toTorus_toF]
  rw [nbr_down, nbr_up, nbr_right, nbr_left, flatIdx_self]
  simp only [waveCell]
  have ht : rd c i * rd c i % P ≤ P := (Nat.mod_lt _ (by norm_num)).le
  have h4 : (4 : Nat) ≤ P := by norm_num
  simp only [cast_mod, Nat.cast_add, Nat.cast_mul, cast_P_sub ht, cast_P_sub h4, Nat.cast_ofNat]
  ring

theorem toF_lapExec (c : Array Nat) : toF (lapExec c) = fromTorus (torusLap (toTorus (toF c))) := by
  funext i
  simp only [toF, lapExec, rd_ofFn, fromTorus, torusLap, toTorus_toF]
  rw [nbr_down, nbr_up, nbr_right, nbr_left, flatIdx_self]
  simp only [lapCell]
  have h4 : (4 : Nat) ≤ P := by norm_num
  simp only [cast_mod, Nat.cast_add, Nat.cast_mul, cast_P_sub h4, Nat.cast_ofNat]
  ring

theorem toF_accExec (C psi pn : Array Nat) (t : Nat) :
    toF (accExec C psi pn t) =
      fromTorus (candidateBAccumulator t (toTorus (toF psi)) (toTorus (toF pn)) (toTorus (toF C))) := by
  funext i
  have hlap := congrFun (toF_lapExec C) i
  simp only [toF, fromTorus] at hlap
  simp only [toF, accExec, rd_ofFn, fromTorus, candidateBAccumulator, candidateBWeight,
    candidateBRoundConstant, candidateBInjection, toTorus_toF, flatIdx_self]
  rw [← hlap, cell_val]
  simp only [accCell, cast_mod, Nat.cast_add, Nat.cast_mul, Nat.cast_ofNat, Nat.cast_one,
    ccCoreRho0, ccCoreRho1]
  ring

/-- The torus-layout lift of a flat state pair. -/
def lower (s : CCState) : CoupledState CCField := (toTorus s.1, toTorus s.2)
def lift (s : CoupledState CCField) : CCState := (fromTorus s.1, fromTorus s.2)

theorem lower_lift (s : CoupledState CCField) : lower (lift s) = s := by
  simp [lower, lift, toTorus_fromTorus]

theorem toS_roundExec (t : Nat) (s : Array Nat × Array Nat) :
    toS (roundExec t s) = lift (candidateBRound t (lower (toS s))) := by
  simp only [toS, roundExec, lift, candidateBRound, lower, toF_waveExec, toF_accExec,
    toTorus_fromTorus]

theorem toS_runExec : ∀ (n t : Nat) (s : Array Nat × Array Nat),
    toS (runExec t n s) = lift (runFrom t n (lower (toS s)))
  | 0, t, s => by simp [runExec, runFrom, lift, lower, toS, fromTorus_toTorus]
  | n + 1, t, s => by
    rw [runExec, runFrom, toS_runExec n (t + 1), toS_roundExec, lower_lift]

theorem toS_evolve (t : Nat) (s : Array Nat × Array Nat) :
    toS (runExec t 32 s) = concreteEvolveT t (toS s) := by
  rw [toS_runExec]
  rfl

theorem toF_injectComp (gain : Nat) (st : Array Nat) (blk : Fin 64 → Nat) (k : Nat) (last : Bool) :
    toF (injectComp gain st blk k last) =
      absorbBlockComponent (gain : CCField) (toF st) (fun c => (blk c : CCField)) k last := by
  funext i
  simp only [toF, injectComp, rd_ofFn, absorbBlockComponent, ccCounter, counterDigits, ccCoreFinalTag]
  split_ifs <;> simp only [cast_mod, Nat.cast_add, Nat.cast_mul, Nat.cast_ofNat] <;> ring

theorem toS_injectExec (s : Array Nat × Array Nat) (blk : Fin 64 → Nat) (k : Nat) (last : Bool) :
    toS (injectExec s blk k last) = injectBlock (toS s) (fun c => (blk c : CCField)) k last := by
  simp only [toS, injectExec, injectBlock, absorbWaveBlock, absorbAccumulatorBlock,
    toF_injectComp, Nat.cast_one, Nat.cast_ofNat]

theorem packBlockNat_cast (Pd : List Byte) (k : Nat) :
    (fun c => (packBlockNat Pd k c : CCField)) = packBlockField Pd k := rfl

theorem toS_ivExec : toS (ivExec tagPsi, ivExec tagAcc) = ivModel := by
  simp only [toS, ivModel]
  refine Prod.ext ?_ ?_ <;> funext i <;> simp only [toF, ivExec, rd_ofFn, cast_mod]

theorem absorbExecAux_refines (Pd : List Byte) (nb : Nat) :
    ∀ (n : Nat) (st : (Array Nat × Array Nat) × Nat),
      ((toS (absorbExecAux Pd nb n st).1), (absorbExecAux Pd nb n st).2) =
        absorbAux concreteEvolveT Pd nb n (toS st.1, st.2)
  | 0, st => rfl
  | n + 1, st => by
    rw [absorbExecAux, absorbAux, absorbExecAux_refines Pd nb n]
    simp only [absorbStep, toS_evolve, toS_injectExec, packBlockNat_cast]

theorem absorbExec_refines (m : List Byte) :
    (toS (absorbExec m).1, (absorbExec m).2) = absorb concreteEvolveT ivModel m := by
  simp only [absorbExec, absorb]
  rw [absorbExecAux_refines]
  simp only [toS_ivExec]

/-! ## Reduced states and the squeeze -/

/-- Every cell is a canonical representative in `[0, p)`. -/
def Red (c : Array Nat) : Prop := ∀ k, rd c k < P

theorem red_waveExec (c : Array Nat) : Red (waveExec c) :=
  rd_ofFn_lt fun _ => by simp only [waveCell]; exact Nat.mod_lt _ (by norm_num)

theorem red_accExec (C psi pn : Array Nat) (t : Nat) : Red (accExec C psi pn t) :=
  rd_ofFn_lt fun _ => by simp only [accCell]; exact Nat.mod_lt _ (by norm_num)

theorem red_runExec_succ (t n : Nat) (s : Array Nat × Array Nat) :
    Red (runExec t (n + 1) s).1 ∧ Red (runExec t (n + 1) s).2 := by
  induction n generalizing t s with
  | zero =>
    simp only [runExec, roundExec]
    exact ⟨red_waveExec _, red_accExec _ _ _ _⟩
  | succ n ih => rw [runExec]; exact ih (t + 1) _

theorem red_absorbExecAux (Pd : List Byte) (nb : Nat) :
    ∀ (n : Nat) (st : (Array Nat × Array Nat) × Nat), Red st.1.2 → Red (absorbExecAux Pd nb n st).1.2
  | 0, _, h => h
  | n + 1, st, _ => by
    rw [absorbExecAux]
    exact red_absorbExecAux Pd nb n _ (red_runExec_succ st.2 31 _).2

theorem red_ivExec (tag : List Nat) : Red (ivExec tag) :=
  rd_ofFn_lt fun _ => Nat.mod_lt _ (by norm_num)

theorem red_absorbExec (m : List Byte) : Red (absorbExec m).1.2 := by
  unfold absorbExec
  refine red_absorbExecAux _ _ _ ((ivExec tagPsi, ivExec tagAcc), 0) ?_
  dsimp only
  exact red_ivExec tagAcc

theorem squeezeBits_eq {C : Array Nat} (h : Red C) : squeezeBits C = List.ofFn (squeezeRound (toF C)) := by
  simp only [squeezeBits]
  congr 1
  funext t
  simp only [squeezeRound, toF, ZMod.val_natCast_of_lt (h (t.val + 128)),
    ZMod.val_natCast_of_lt (h t.val)]

theorem squeezeExec_refines : ∀ (n : Nat) (s : Array Nat × Array Nat) (ri : Nat), Red s.2 →
    squeezeExec n s ri = squeezeModel n (toS s) ri
  | 0, _, _, _ => rfl
  | 1, s, _, h => by simp only [squeezeExec, squeezeModel, toS, squeezeBits_eq h]
  | n + 2, s, ri, h => by
    simp only [squeezeExec, squeezeModel]
    rw [squeezeBits_eq h, squeezeExec_refines (n + 1) _ _ (red_runExec_succ ri 31 s).2, toS_evolve]
    rfl

/-- **Refinement theorem (#50).** For every message, the byte-exact executable digest equals the
algebraic model's digest: `MultiBlock.absorb` with `Protocol.candidateBRound` over `ZMod (2^31-1)`,
the four-read squeeze with re-evolution, and MSB-first serialization. -/
theorem ccHash_refines (m : List Byte) : ccHash m = ccHashModel m := by
  have h := absorbExec_refines m
  simp only [ccHash, ccHashModel]
  rw [← h, squeezeExec_refines 4 _ _ (red_absorbExec m)]

/-- The digest has 32 bytes. -/
theorem ccHash_length (m : List Byte) : (ccHash m).length = 32 := by
  simp [ccHash, packBits]

/-- The global round index after absorption and the number of absorbed blocks. -/
theorem absorbExec_clock (m : List Byte) : (absorbExec m).2 = 32 * paddedBlockCount m.length := by
  rw [← absorb_clock concreteEvolveT ivModel m, ← absorbExec_refines m]

end ByteExact
end WaveLockProofs
