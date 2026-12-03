import WaveLockProofs.OTSVerification
import WaveLockProofs.OTSHybridReduction

/-!
# The slice loop of `verify_ots`, `OTSCrypto.slicesOK`, and the acceptance condition of the
# one-time reduction (#52)

`OTSVerification` keeps `OTSCrypto.slicesOK` opaque, and `OTSHybrid` proves the one-time
reduction for an abstract scheme whose acceptance condition is
`∀ i, H (i, D m i) (σ i) = pk (i, D m i)`. This module transcribes the slice part of
`wavelock/crypto/wavelock_ots.py :: verify_ots` (revision `8c2f33c`) and connects the two.

```
p_hash = bytes.fromhex(p_hash_hex)
bits = _digest_bits(digest)
revealed = signature["revealed_slices"]
if not isinstance(revealed, list) or len(revealed) != len(bits): return False
for i, bit in enumerate(bits):
    try: sk = bytes.fromhex(revealed[i])
    except (ValueError, TypeError): return False
    expected_pk = _public_slice(p_hash, i, bit, sk).hex()
    committed_pk = pk_commitments[i][bit]
    if not _ct_eq(expected_pk, committed_pk): return False
return True
```

**Primitives** (`SliceEnv`). `bytes.fromhex`, `bytes.hex` and `_public_slice`
(`SHAKE256("WL-OTS-PK-v1", p, i, b, sk)`) are opaque. The only property assumed is the CPython
round trip `bytes.fromhex(b.hex()) == b` (`fromhex_hex`). `bytes.fromhex` is not injective: it
accepts both letter cases and whitespace between bytes, which is the malleability recorded in
`tests/test_ots_formal_conformance.py`.

**Python failure semantics.** Every exception inside `verify_ots` returns `False`.
* A revealed entry that is not a string raises `TypeError`.
* A table row that is not a list or string raises `TypeError` or `KeyError`, and a short row
  raises `IndexError`.
* A committed entry that is not a string raises `AttributeError` in `_ct_eq`.
* A committed entry that is not a string raises `AttributeError` in `_ct_eq`.
* A row that is a string is indexed by character, and so is a table that is a string.

`committedAt` returns `none` exactly in the raising cases. `_ct_eq` is equality of the UTF-8
encodings, that is, string equality. (A JSON string with an unpaired surrogate makes `encode`
raise; `JVal` strings cannot contain one, so that case is outside the model.)

**Results.**
* `loop_iff`, `slicesSpec_iff`: the transcribed check accepts iff the revealed value is a list
  of the digest's bit length, and every entry is a string that parses to an opening whose
  public slice is the committed string.
* `slicesSpec_iff_accepts`: for the scheme with `H (i, b) x = hex (publicSlice p i b x)`, a
  table whose entries are `pk sc T`, and digest bits `D m`, acceptance is exactly
  `∀ i, Hc i (D m i) (σ i) = Hc i (D m i) (secretOf T i (D m i))` for the parsed openings `σ`.
  This is the second conjunct of `OTSSecurityReduction.Forgery`, so `OTSHybrid.ots_reduction`
  applies to the transcribed verifier.
* `withSlices`, `verifyOTS_slices`: `slicesSpec` instantiates the opaque field. An accepted
  signature of `verifyOTS` then carries parsed openings for every digest position, each opening
  the committed half that the digest bit selects.

The conformance suite `tests/test_ots_slice_conformance.py` runs a Python transcription of
`slicesSpec` against `verify_ots` on real keys and adversarial revealed lists. That is finite
evidence, not a refinement proof of CPython. Nothing here assumes or proves preimage or
collision resistance of SHAKE256.
-/

namespace WaveLockProofs
namespace OTSSlices

open OTS OTSHybrid

/-- The byte primitives of the slice loop. `publicSlice p i b sk` is `_public_slice`. -/
structure SliceEnv where
  /-- `bytes.fromhex(s)`; `none` when it raises -/
  fromhex : String → Option (List ℕ)
  /-- `b.hex()` -/
  hex : List ℕ → String
  /-- CPython: `bytes.fromhex(b.hex()) == b` for byte strings -/
  fromhex_hex : ∀ b : List ℕ, (∀ x ∈ b, x < 256) → fromhex (hex b) = some b
  /-- `_public_slice(p_hash, i, b, sk)` -/
  publicSlice : List ℕ → ℕ → Bool → List ℕ → List ℕ

/-- `_digest_bits`: the bits of each byte, most significant first. -/
def digestBits (d : List ℕ) : List Bool :=
  d.flatMap fun x => (List.range 8).reverse.map fun k => x / 2 ^ k % 2 == 1

theorem length_digestBits (d : List ℕ) : (digestBits d).length = 8 * d.length := by
  induction d with
  | nil => rfl
  | cons x d ih =>
    simp only [digestBits, List.flatMap_cons, List.length_append, List.length_map,
      List.length_reverse, List.length_range, List.length_cons] at ih ⊢
    rw [ih]
    ring

/-- The list index of a bit (`0` or `1`). -/
def bitIdx (b : Bool) : ℕ := if b then 1 else 0

/-- `pk_commitments[i][b]` when it is a string; `none` exactly when Python raises. -/
def committedAt (cm : JVal) (i : ℕ) (b : Bool) : Option String :=
  match cm with
  | .arr cs =>
    match (cs[i]? : Option JVal) with
    | some (.arr row) =>
      match (row[bitIdx b]? : Option JVal) with
      | some (.str s) => some s
      | _ => none
    | some (.str s) => (s.toList[bitIdx b]?).map String.singleton
    | _ => none
  | .str s =>
    -- `s[i]` is a one-character string; indexing it by `bit` succeeds only for `bit = 0`.
    match s.toList[i]? with
    | some c => if b then none else some (String.singleton c)
    | none => none
  | _ => none

/-- The body of the loop at index `i` with bit `b` and revealed entry `r`. -/
def sliceOK (Z : SliceEnv) (p : List ℕ) (cm : JVal) (i : ℕ) (b : Bool) : JVal → Bool
  | .str s =>
    match Z.fromhex s with
    | some sk => committedAt cm i b == some (Z.hex (Z.publicSlice p i b sk))
    | none => false
  | _ => false

/-- `for i, bit in enumerate(bits)`, starting at index `i`, over the revealed entries. -/
def loop (Z : SliceEnv) (p : List ℕ) (cm : JVal) : ℕ → List Bool → List JVal → Bool
  | _, [], _ => true
  | i, b :: bs, r :: rs => sliceOK Z p cm i b r && loop Z p cm (i + 1) bs rs
  | _, _ :: _, [] => false

/-- The slice part of `verify_ots`, from the parameter-hash and digest hex strings. -/
def slicesSpec (Z : SliceEnv) (pHex dHex : String) (revealed cm : JVal) : Bool :=
  match Z.fromhex pHex, Z.fromhex dHex, revealed with
  | some p, some d, .arr rs => rs.length == (digestBits d).length && loop Z p cm 0 (digestBits d) rs
  | _, _, _ => false

/-- One loop step accepts iff the entry is a string parsing to an opening whose public slice is
the committed string. -/
theorem sliceOK_iff (Z : SliceEnv) (p : List ℕ) (cm : JVal) (i : ℕ) (b : Bool) (r : JVal) :
    sliceOK Z p cm i b r = true ↔
      ∃ s sk, r = .str s ∧ Z.fromhex s = some sk ∧
        committedAt cm i b = some (Z.hex (Z.publicSlice p i b sk)) := by
  cases r with
  | str s =>
    simp only [sliceOK]
    cases h : Z.fromhex s <;> simp [h]
  | _ => simp [sliceOK]

/-- **The loop.** On lists of equal length it accepts iff every step accepts. -/
theorem loop_iff (Z : SliceEnv) (p : List ℕ) (cm : JVal) :
    ∀ (i : ℕ) (bs : List Bool) (rs : List JVal) (_ : rs.length = bs.length),
      (loop Z p cm i bs rs = true ↔
        ∀ j (hj : j < bs.length), sliceOK Z p cm (i + j) bs[j] (rs[j]'(by omega)) = true)
  | i, [], rs, _ => by simp [loop]
  | i, b :: bs, [], h => by simp at h
  | i, b :: bs, r :: rs, h => by
    simp only [List.length_cons, Nat.add_right_cancel_iff] at h
    simp only [loop, Bool.and_eq_true, loop_iff Z p cm (i + 1) bs rs h]
    constructor
    · rintro ⟨h0, hs⟩ j hj
      cases j with
      | zero => simpa using h0
      | succ j =>
        have := hs j (by simpa using hj)
        simpa [Nat.add_assoc, Nat.add_comm 1 j] using this
    · intro hall
      refine ⟨by simpa using hall 0 (by simp), fun j hj => ?_⟩
      have := hall (j + 1) (by simpa using hj)
      simpa [Nat.add_assoc, Nat.add_comm 1 j] using this

/-- **The transcribed slice check.** It accepts iff both hex strings parse, the revealed value is
a list of the digest's bit length, and at every position the revealed entry is a string parsing
to an opening whose public slice is the committed string selected by the digest bit. -/
theorem slicesSpec_iff (Z : SliceEnv) (pHex dHex : String) (revealed cm : JVal) :
    slicesSpec Z pHex dHex revealed cm = true ↔
      ∃ p d rs, Z.fromhex pHex = some p ∧ Z.fromhex dHex = some d ∧ revealed = .arr rs ∧
        ∃ hlen : rs.length = (digestBits d).length,
          ∀ j (hj : j < (digestBits d).length), ∃ s sk, rs[j]'(by omega) = .str s ∧
            Z.fromhex s = some sk ∧
            committedAt cm j (digestBits d)[j] =
              some (Z.hex (Z.publicSlice p j (digestBits d)[j] sk)) := by
  unfold slicesSpec
  cases hp : Z.fromhex pHex with
  | none => simp
  | some p =>
    cases hd : Z.fromhex dHex with
    | none => simp
    | some d =>
      cases revealed with
      | arr rs =>
        simp only [Bool.and_eq_true, beq_iff_eq]
        constructor
        · rintro ⟨hlen, hl⟩
          refine ⟨p, d, rs, rfl, rfl, rfl, hlen, fun j hj => ?_⟩
          have := ((loop_iff Z p cm 0 _ rs hlen).1 hl j hj)
          simpa [sliceOK_iff] using this
        · rintro ⟨p', d', rs', hp', hd', hrs, hlen, hall⟩
          cases hp'; cases hd'; cases hrs
          refine ⟨hlen, (loop_iff Z p cm 0 _ rs hlen).2 fun j hj => ?_⟩
          obtain ⟨s, sk, hs, hsk, hc⟩ := hall j hj
          simpa using (sliceOK_iff Z p cm j _ _).2 ⟨s, sk, hs, hsk, hc⟩
      | _ => simp

/-! ## The abstract acceptance condition -/

section Abstract

variable {n : ℕ} {Msg Seed Leak S : Type}

/-- The parsed openings of a revealed list: entry `j` parses to `σ j`. -/
def Parses (Z : SliceEnv) (rs : List JVal) (σ : Fin n → List ℕ) : Prop :=
  ∃ hlen : rs.length = n, ∀ j : Fin n, ∃ s, rs[j.val]'(by omega) = .str s ∧ Z.fromhex s = some (σ j)

/-- **Acceptance is the condition of the one-time reduction.** Let the scheme's slot commitments
be the public slices, `H (i, b) x = hex (publicSlice p i b x)`, let the committed table hold the
public table `pk sc T` of a secret table `T`, and let the digest bits be `D m`. Then the
transcribed slice check accepts iff the revealed list parses to openings `σ` with
`Hc i (D m i) (σ i) = Hc i (D m i) (secretOf T i (D m i))` for every `i`, which is the second
conjunct of `OTSSecurityReduction.Forgery`. -/
theorem slicesSpec_iff_accepts (Z : SliceEnv) (pHex dHex : String) (rs : List JVal) (cm : JVal)
    (p d : List ℕ) (hp : Z.fromhex pHex = some p) (hd : Z.fromhex dHex = some d)
    (hn : (digestBits d).length = n)
    (sc : Scheme n Msg Seed Leak S (List ℕ) String)
    (hH : ∀ (q : Slot n) (x : List ℕ), sc.H q x = Z.hex (Z.publicSlice p q.1 q.2 x))
    (T : Slot n → S) (hcm : ∀ q : Slot n, committedAt cm q.1 q.2 = some (pk sc T q))
    (m : Msg) (hD : ∀ i : Fin n, sc.D m i = (digestBits d)[i.val]'(by omega)) :
    slicesSpec Z pHex dHex (.arr rs) cm = true ↔
      ∃ σ : Fin n → List ℕ, Parses Z rs σ ∧
        ∀ i, Hc sc i (sc.D m i) (σ i) = Hc sc i (sc.D m i) (secretOf sc T i (sc.D m i)) := by
  rw [slicesSpec_iff]
  constructor
  · rintro ⟨p', d', rs', hp', hd', hrs, hlen, hall⟩
    rw [hp] at hp'; rw [hd] at hd'
    cases hp'; cases hd'; cases hrs
    choose s sk hs hsk hc using hall
    refine ⟨fun i => sk i.val (by omega), ⟨by omega, fun j => ⟨s j.val (by omega), hs _ _, hsk _ _⟩⟩,
      fun i => ?_⟩
    have h1 := hc i.val (by omega)
    have h2 := hcm (i, sc.D m i)
    rw [hD i] at h2 ⊢
    rw [h1] at h2
    simp only [Hc, secretOf, hH]
    simpa [pk, hH] using h2
  · rintro ⟨σ, ⟨hlen, hpar⟩, hacc⟩
    refine ⟨p, d, rs, hp, hd, rfl, by omega, fun j hj => ?_⟩
    obtain ⟨s, hs, hsk⟩ := hpar ⟨j, by omega⟩
    refine ⟨s, σ ⟨j, by omega⟩, hs, hsk, ?_⟩
    have h1 := hacc ⟨j, by omega⟩
    have h2 := hcm (⟨j, by omega⟩, sc.D m ⟨j, by omega⟩)
    rw [hD ⟨j, by omega⟩] at h1 h2
    simp only [Hc, secretOf, hH] at h1
    rw [h2]
    simp only [pk, hH, Option.some.injEq]
    exact h1.symm

end Abstract

/-! ## Instantiating the opaque field -/

section Instance

variable {Msg : Type} (E : PyEnv)

/-- `OTSCrypto` with the transcribed slice check in place of the opaque field. -/
def withSlices (C : OTSCrypto Msg) (Z : SliceEnv) : OTSCrypto Msg :=
  { C with slicesOK := slicesSpec Z }

/-- **An accepted signature opens the selected halves.** With the transcribed slice check,
acceptance by `verifyOTS` gives a parameter hash `p`, a recomputed digest `d` carried by the
signature, and a revealed list of the digest's bit length. At every position the revealed entry
is a string parsing to an opening whose public slice is the committed string that the digest
bit selects. -/
theorem verifyOTS_slices (C : OTSCrypto Msg) (Z : SliceEnv) {pk sig : JObj} {m : Msg}
    (h : verifyOTS E (withSlices C Z) (.obj pk) m (.obj sig) = true) :
    ∃ dHex, C.digest (E.render (JObj.field pk "params_hash")) m = some dHex ∧
      E.render (JObj.field sig "message_digest") = dHex ∧
      ∃ p d rs, Z.fromhex (E.render (JObj.field pk "params_hash")) = some p ∧
        Z.fromhex dHex = some d ∧ JObj.field sig "revealed_slices" = .arr rs ∧
        ∃ hlen : rs.length = (digestBits d).length,
          ∀ j (hj : j < (digestBits d).length), ∃ s sk, rs[j]'(by omega) = .str s ∧
            Z.fromhex s = some sk ∧
            committedAt (JObj.field pk "pk_commitments") j (digestBits d)[j] =
              some (Z.hex (Z.publicSlice p j (digestBits d)[j] sk)) := by
  obtain ⟨pk', sig', hpk, hsig, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, d, hd, hmd, hs⟩ :=
    verifyOTS_sound E (withSlices C Z) h
  cases hpk; cases hsig
  exact ⟨d, hd, hmd, (slicesSpec_iff Z _ d _ _).1 hs⟩

end Instance

end OTSSlices
end WaveLockProofs
