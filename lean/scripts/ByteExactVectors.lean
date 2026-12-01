import WaveLockProofs.ByteExactRefinement

/-!
# Normative CC-Core-v1-B vectors from the Lean byte-exact reference (#50)

`lake env lean scripts/ByteExactVectors.lean` prints one line per vector: a name and the 32-byte
digest in hexadecimal. CI compares the output with `lean/byte_exact_vectors_receipt.txt`, and
`tests/test_lean_byte_exact.py` checks every line of that receipt against the Python reference
(`reference.cc_hash` and the optimized `cc_hash`), and recomputes each negative vector with an
independent Python mutation of `reference.absorb`.

These are executable conformance checks on finitely many inputs. The universal statement is the
kernel-checked `ByteExact.ccHash_refines` (Lean function = algebraic model).

Negative vectors (each must differ from the specified digest of the same message):
* `pad_no_marker`: padding without the `0x01` domain byte;
* `no_counter`: block counters `CAP0`/`CAP2` not injected;
* `no_final_tag`: `D_TAG` not injected on the last block;
* `version_v0`: the verifier with version `WaveLock-CC-Core-v0` rejects the honest digest.
-/

open WaveLockProofs WaveLockProofs.ByteExact

def hexByte (b : Byte) : String :=
  let d := "0123456789abcdef".toList
  String.mk [d.getD (b.val / 16) '0', d.getD (b.val % 16) '0']

def hex (bs : List Byte) : String := String.join (bs.map hexByte)

def bytes (l : List Nat) : List Byte := l.map fun n => ⟨n % 256, Nat.mod_lt _ (by norm_num)⟩

/-- Mutated block injection: counters and the final tag can be switched off. -/
def injectCompV (ctr tagOn : Bool) (gain : Nat) (st : Array Nat) (blk : Fin 64 → Nat) (k : Nat)
    (last : Bool) : Array Nat :=
  Array.ofFn (n := 256) fun i =>
    if h : i.val < 64 then (rd st i + gain * blk ⟨i.val, h⟩) % P
    else if i.val = 64 ∧ ctr = true then (rd st i + (k + 1) % P * 7) % P
    else if i.val = 66 ∧ ctr = true then (rd st i + (k + 1) / P * 7) % P
    else if i.val = 65 ∧ last = true ∧ tagOn = true then (rd st i + 0x57434332) % P
    else rd st i

def absorbVAux (ctr tagOn : Bool) (Pd : List Byte) (nb : Nat) :
    Nat → (Array Nat × Array Nat) × Nat → (Array Nat × Array Nat) × Nat
  | 0, st => st
  | n + 1, st =>
    let k := nb - (n + 1)
    let blk := packBlockNat Pd k
    let s := (injectCompV ctr tagOn 1 st.1.1 blk k (k == nb - 1),
      injectCompV ctr tagOn 7 st.1.2 blk k (k == nb - 1))
    absorbVAux ctr tagOn Pd nb n (runExec st.2 32 s, st.2 + 32)

/-- A mutated digest: padding function `padF`, counters on/off, final tag on/off. -/
def ccHashV (padF : List Byte → List Byte) (ctr tagOn : Bool) (m : List Byte) : List Byte :=
  let Pd := padF m
  let st := absorbVAux ctr tagOn Pd (Pd.length / 192) (Pd.length / 192)
    ((ivExec tagPsi, ivExec tagAcc), 0)
  packBits (squeezeExec 4 st.1 st.2)

/-- Padding without the `0x01` domain byte. -/
def padNoMarker (m : List Byte) : List Byte :=
  m ++ List.replicate ((192 - m.length % 192) % 192) 0 ++ lengthBlock m.length

def positives : List (String × List Byte) :=
  [("empty", []),
   ("abc", bytes [97, 98, 99]),
   ("zeros191", bytes (List.replicate 191 0)),
   ("ff192", bytes (List.replicate 192 255)),
   ("ramp193", bytes (List.range 193)),
   ("ramp400", bytes (List.range 400)),
   ("fox", bytes ("The quick brown fox jumps over the lazy dog".toList.map Char.toNat))]

#eval do
  for (name, m) in positives do
    IO.println s!"{name} {hex (ccHash m)}"
  for (name, m) in [("abc", bytes [97, 98, 99]), ("ramp193", bytes (List.range 193))] do
    let spec := ccHash m
    let a := ccHashV padNoMarker true true m
    let b := ccHashV pad false true m
    let c := ccHashV pad true false m
    IO.println s!"neg pad_no_marker {name} {hex a} differs={a != spec}"
    IO.println s!"neg no_counter {name} {hex b} differs={b != spec}"
    IO.println s!"neg no_final_tag {name} {hex c} differs={c != spec}"
    IO.println s!"neg version_v0 {name} accept={verify "WaveLock-CC-Core-v0" m spec} honest={verify "WaveLock-CC-Core-v1" m spec}"
