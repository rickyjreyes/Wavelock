import WaveLockProofs.OTSSecurityReduction

/-!
# WaveLock-OTS: the hybrid and simulation steps of the one-time reduction (#52)

`OTSSecurityReduction` proves the event cover: an accepted forgery on a new message is a digest
collision or opens a half that the signing query did not reveal. This module mechanizes the
remaining steps of the reduction in `docs/OTS_SECURITY_REDUCTION_2026-11-24.md`, over finite
uniform coin spaces, for the actual structure of WaveLock-OTS v1:

* digest bits `D : Msg → Fin n → Bool` (v1: `n = 256`, `D_p(m) = SHAKE256(WL-OTS-MSG-v1, p, m)`);
* domain-separated commitments `H : Slot n → X → Commit`, one function per slot `(i, b)`
  (v1: `H_{i,b}(x) = SHAKE256(WL-OTS-PK-v1, p, i, b, x)`), accepting arbitrary openings `x : X`;
* honest slices `S` embedded in openings (`emb`), a seed-derived secret table `K : Seed → Slot n → S`
  and the public seed leakage `L : Seed → Leak` (v1: the psi commitment).

**The one-query game** (`Adversary`, `run`, `Forge`, `advReal`). The adversary sees the leakage and
the public commitment table, makes exactly one signing query, and wins with an accepted signature
on a different message (single-use scope; key consumption is proved in `OTSKeyConsumption`).

**Steps.**
1. *Real to ideal* (`real_le_ideal`): replacing `K(s)` by an independent uniform table, with the
   leakage `L(s)` kept, changes the forging probability by at most the advantage of the explicit
   distinguisher `distOf A` against the joint pair `(L(s), K(s))`.
2. *Event cover* (`OTSSecurityReduction.finite_forgery_count`, reused).
3. *Simulation* (`sim`, `unopened_count_le`): the explicit inverter `invOf A` embeds the challenge
   at a slot, samples the other halves, runs the forger, aborts if the signing query asks for the
   embedded half, and otherwise returns the forged opening. Whenever the ideal experiment opens
   that unrevealed half, the inverter wins on the same coins. The challenge is uniform and
   independent of the inverter's coins (`tagged_count`, a bijection splitting the table).
4. *Tag guessing* (`sum_unopened_le`): a uniform slot costs the factor `2n`.

**Theorem** (`ots_reduction`). For every one-query adversary `A`,

  `Adv_real(A) ≤ Adv_joint(distOf A) + Adv_coll(collOf A) + 2n · Adv_pre(invOf A)`.

**Assumptions, named and not asserted.** The three right-hand advantages are hypotheses about
SHAKE256 and the psi commitment: joint indistinguishability of `(L(s), K(s))` from `(L(s), U)`,
collision resistance of the message digest, and tagged preimage resistance of the slot
commitments for uniform honest slices. `marginal_insufficient` shows that the joint assumption
cannot be weakened to pseudorandomness of `K(s)` alone. Nothing here proves any of these
assumptions, and none follows from `P ≠ NP`.
-/

namespace WaveLockProofs
namespace OTSHybrid

open OTSSecurityReduction

/-- A slot: a digest position and a bit. -/
abbrev Slot (n : ℕ) := Fin n × Bool

/-- WaveLock-OTS over its primitives. -/
structure Scheme (n : ℕ) (Msg Seed Leak S X Commit : Type) where
  /-- message digest bits -/
  D : Msg → Fin n → Bool
  /-- domain-separated slot commitments, accepting arbitrary openings -/
  H : Slot n → X → Commit
  /-- honest slices as openings -/
  emb : S → X
  /-- public leakage of the seed -/
  L : Seed → Leak
  /-- seed-derived secret table -/
  K : Seed → Slot n → S

/-- A one-query adversary: it sees the leakage and the commitment table, asks one signature,
and outputs a message and a candidate signature. Its coins are an explicit argument. -/
structure Adversary (n : ℕ) (Msg Leak X Commit Coins : Type) where
  query : Leak → (Slot n → Commit) → Coins → Msg
  forge : Leak → (Slot n → Commit) → (Fin n → X) → Coins → Msg × (Fin n → X)

variable {n : ℕ} {Msg Seed Leak S X Commit Coins : Type}

/-- The public commitment table of a secret table. -/
def pk (sc : Scheme n Msg Seed Leak S X Commit) (T : Slot n → S) : Slot n → Commit :=
  fun p => sc.H p (sc.emb (T p))

/-- The signature reveals, at each position, the half selected by the digest bit. -/
def sign (sc : Scheme n Msg Seed Leak S X Commit) (T : Slot n → S) (m : Msg) : Fin n → X :=
  fun i => sc.emb (T (i, sc.D m i))

/-- The experiment: the query message, the forged message and the forged signature. -/
def run (sc : Scheme n Msg Seed Leak S X Commit) (A : Adversary n Msg Leak X Commit Coins)
    (ℓ : Leak) (T : Slot n → S) (c : Coins) : Msg × Msg × (Fin n → X) :=
  let P := pk sc T
  let m₁ := A.query ℓ P c
  let f := A.forge ℓ P (sign sc T m₁) c
  (m₁, f.1, f.2)

/-- Curried slot commitments and secrets, in the form used by `OTSSecurityReduction`. -/
def Hc (sc : Scheme n Msg Seed Leak S X Commit) : Fin n → Bool → X → Commit :=
  fun i b => sc.H (i, b)

def secretOf (sc : Scheme n Msg Seed Leak S X Commit) (T : Slot n → S) : Fin n → Bool → X :=
  fun i b => sc.emb (T (i, b))

/-- An accepted signature on a message different from the queried one. -/
def Forge (sc : Scheme n Msg Seed Leak S X Commit) (A : Adversary n Msg Leak X Commit Coins)
    (ℓ : Leak) (T : Slot n → S) (c : Coins) : Prop :=
  Forgery sc.D (Hc sc) (secretOf sc T) (run sc A ℓ T c).1 (run sc A ℓ T c).2.1 (run sc A ℓ T c).2.2

/-- The probability of an event on a finite uniform sample space. -/
noncomputable def prob {Ω : Type} [Fintype Ω] (E : Ω → Prop) : ℚ :=
  (eventCount E : ℚ) / Fintype.card Ω

theorem eventCount_mono {Ω : Type} [Fintype Ω] {E F : Ω → Prop} (h : ∀ w, E w → F w) :
    eventCount E ≤ eventCount F := by
  classical
  unfold eventCount
  exact Finset.sum_le_sum fun w _ => by
    by_cases hE : E w
    · simp [hE, h w hE]
    · simp [hE]

theorem eventCount_equiv {α β : Type} [Fintype α] [Fintype β] (e : α ≃ β) (E : β → Prop) :
    eventCount (fun a => E (e a)) = eventCount E := by
  classical
  unfold eventCount
  exact Fintype.sum_equiv e _ _ fun a => rfl

theorem eventCount_prod_fst {α β : Type} [Fintype α] [Fintype β] (E : α → Prop) :
    eventCount (fun w : α × β => E w.1) = eventCount E * Fintype.card β := by
  classical
  unfold eventCount
  rw [Fintype.sum_prod_type, Finset.sum_mul]
  refine Finset.sum_congr rfl fun a _ => ?_
  by_cases h : E a <;> simp [h]

theorem eventCount_prod_sum {α β : Type} [Fintype α] [Fintype β] (E : α × β → Prop) :
    eventCount E = ∑ a : α, eventCount (fun b => E (a, b)) := by
  classical
  unfold eventCount
  rw [Fintype.sum_prod_type]

section Experiments

variable [Fintype Seed] [Fintype S] [Fintype Coins] [DecidableEq S]

/-- The real one-time unforgeability advantage: the table is derived from the seed. -/
noncomputable def advReal (sc : Scheme n Msg Seed Leak S X Commit)
    (A : Adversary n Msg Leak X Commit Coins) : ℚ :=
  prob fun w : Seed × Coins => Forge sc A (sc.L w.1) (sc.K w.1) w.2

/-- The ideal-table advantage: real leakage, independent uniform table. -/
noncomputable def advIdeal (sc : Scheme n Msg Seed Leak S X Commit)
    (A : Adversary n Msg Leak X Commit Coins) : ℚ :=
  prob fun w : Seed × (Slot n → S) × Coins => Forge sc A (sc.L w.1) w.2.1 w.2.2

/-- **Joint-leakage game.** The advantage of a distinguisher with coins between `(L(s), K(s))`
and `(L(s), U)`. -/
noncomputable def advJoint (sc : Scheme n Msg Seed Leak S X Commit)
    (Dst : Leak → (Slot n → S) → Coins → Prop) : ℚ :=
  |prob (fun w : Seed × Coins => Dst (sc.L w.1) (sc.K w.1) w.2) -
    prob (fun w : Seed × (Slot n → S) × Coins => Dst (sc.L w.1) w.2.1 w.2.2)|

/-- The explicit distinguisher: run the forgery experiment on the given leakage and table. -/
def distOf (sc : Scheme n Msg Seed Leak S X Commit) (A : Adversary n Msg Leak X Commit Coins) :
    Leak → (Slot n → S) → Coins → Prop :=
  fun ℓ T c => Forge sc A ℓ T c

/-- **Step 1.** -/
theorem real_le_ideal (sc : Scheme n Msg Seed Leak S X Commit)
    (A : Adversary n Msg Leak X Commit Coins) :
    advReal sc A ≤ advIdeal sc A + advJoint sc (distOf sc A) := by
  unfold advReal advIdeal advJoint distOf
  have := le_abs_self ((prob fun w : Seed × Coins => Forge sc A (sc.L w.1) (sc.K w.1) w.2) -
    prob fun w : Seed × (Slot n → S) × Coins => Forge sc A (sc.L w.1) w.2.1 w.2.2)
  linarith

/-- **Collision game** for a finder with coins `R`. -/
noncomputable def advColl {R : Type} [Fintype R] (sc : Scheme n Msg Seed Leak S X Commit)
    (C : R → Msg × Msg) : ℚ :=
  prob fun r => (C r).1 ≠ (C r).2 ∧ sc.D (C r).1 = sc.D (C r).2

/-- The explicit collision finder: run the ideal experiment and output the forged and queried
messages. -/
def collOf (sc : Scheme n Msg Seed Leak S X Commit) (A : Adversary n Msg Leak X Commit Coins) :
    Seed × (Slot n → S) × Coins → Msg × Msg :=
  fun w => ((run sc A (sc.L w.1) w.2.1 w.2.2).2.1, (run sc A (sc.L w.1) w.2.1 w.2.2).1)

/-- **Tagged preimage game.** A uniform slot `j` and a uniform honest slice `u`; the inverter gets
`j` and `H_j(u)` and wins by returning any accepted opening, not necessarily `u`. -/
noncomputable def advPre {R : Type} [Fintype R] (sc : Scheme n Msg Seed Leak S X Commit)
    (B : Slot n → Commit → R → X) : ℚ :=
  prob fun w : Slot n × S × R =>
    sc.H w.1 (B w.1 (sc.H w.1 (sc.emb w.2.1)) w.2.2) = sc.H w.1 (sc.emb w.2.1)

/-- **The explicit inverter.** Embed the challenge `y` at slot `j`, use its own uniform table for
the other slots (its slot `j` is overwritten by the fixed `u₀`), run the forger, abort if the
signing query asks for slot `j`, and otherwise return the forged opening at `j`. -/
def invOf (sc : Scheme n Msg Seed Leak S X Commit) (A : Adversary n Msg Leak X Commit Coins)
    (u₀ : S) (j : Slot n) (y : Commit) (w : Seed × (Slot n → S) × Coins) : X :=
  let T' := Function.update w.2.1 j u₀
  let P : Slot n → Commit := fun p => if p = j then y else sc.H p (sc.emb (T' p))
  let m₁ := A.query (sc.L w.1) P w.2.2
  if sc.D m₁ j.1 = j.2 then sc.emb u₀ else (A.forge (sc.L w.1) P (sign sc T' m₁) w.2.2).2 j.1

/-- The inverter never reads slot `j` of its own table. -/
theorem invOf_update (sc : Scheme n Msg Seed Leak S X Commit)
    (A : Adversary n Msg Leak X Commit Coins) (u₀ : S) (j : Slot n) (y : Commit) (s : Seed)
    (T : Slot n → S) (v : S) (c : Coins) :
    invOf sc A u₀ j y (s, Function.update T j v, c) = invOf sc A u₀ j y (s, T, c) := by
  simp only [invOf, Function.update_idem]

/-- The unrevealed-half event of the ideal experiment at slot `j`. -/
def UnopenedAt (sc : Scheme n Msg Seed Leak S X Commit) (A : Adversary n Msg Leak X Commit Coins)
    (j : Slot n) (w : Seed × (Slot n → S) × Coins) : Prop :=
  Unopened sc.D (Hc sc) (secretOf sc w.2.1) (run sc A (sc.L w.1) w.2.1 w.2.2).1
    (run sc A (sc.L w.1) w.2.1 w.2.2).2.1 (run sc A (sc.L w.1) w.2.1 w.2.2).2.2 j

/-- **Simulation.** If the ideal experiment opens the unrevealed half at `j`, the inverter, run on
the same coins with the challenge `H_j(T j)`, returns a valid opening. -/
theorem sim (sc : Scheme n Msg Seed Leak S X Commit) (A : Adversary n Msg Leak X Commit Coins)
    (u₀ : S) (j : Slot n) (w : Seed × (Slot n → S) × Coins) (h : UnopenedAt sc A j w) :
    sc.H j (invOf sc A u₀ j (sc.H j (sc.emb (w.2.1 j))) w) = sc.H j (sc.emb (w.2.1 j)) := by
  obtain ⟨s, T, c⟩ := w
  obtain ⟨hq, -, hopen⟩ := h
  simp only [run] at hq hopen
  -- the simulated public table is the real one
  have hP : (fun p => if p = j then sc.H j (sc.emb (T j)) else
      sc.H p (sc.emb (Function.update T j u₀ p))) = pk sc T := by
    funext p
    by_cases hp : p = j
    · subst hp; simp [pk]
    · simp [pk, hp, Function.update_of_ne hp]
  -- the simulated signature is the real one
  have hS : sign sc (Function.update T j u₀) (A.query (sc.L s) (pk sc T) c) =
      sign sc T (A.query (sc.L s) (pk sc T) c) := by
    funext i
    have hne : (i, sc.D (A.query (sc.L s) (pk sc T) c) i) ≠ j := by
      intro he
      apply hq
      rw [← he]
    simp [sign, Function.update_of_ne hne]
  simp only [invOf, hP, if_neg hq, hS]
  simpa [Hc, secretOf] using hopen

/-- **Simulation, counted.** -/
theorem unopened_count_le (sc : Scheme n Msg Seed Leak S X Commit)
    (A : Adversary n Msg Leak X Commit Coins) (u₀ : S) (j : Slot n) :
    eventCount (UnopenedAt sc A j) ≤ eventCount (fun w : Seed × (Slot n → S) × Coins =>
      sc.H j (invOf sc A u₀ j (sc.H j (sc.emb (w.2.1 j))) w) = sc.H j (sc.emb (w.2.1 j))) :=
  eventCount_mono fun w h => sim sc A u₀ j w h

/-- Splitting a table at slot `j`: a uniform challenge and uniform coins are a uniform table
together with a uniform value. -/
def splitAt (j : Slot n) : S × (Seed × (Slot n → S) × Coins) ≃ (Seed × (Slot n → S) × Coins) × S where
  toFun x := ((x.2.1, Function.update x.2.2.1 j x.1, x.2.2.2), x.2.2.1 j)
  invFun y := (y.1.2.1 j, (y.1.1, Function.update y.1.2.1 j y.2, y.1.2.2))
  left_inv := fun ⟨u, s, T, c⟩ => by simp
  right_inv := fun ⟨⟨s, T, c⟩, v⟩ => by simp

/-- **The challenge is uniform and independent of the inverter's coins.** -/
theorem tagged_count (sc : Scheme n Msg Seed Leak S X Commit)
    (A : Adversary n Msg Leak X Commit Coins) (u₀ : S) (j : Slot n) :
    eventCount (fun x : S × (Seed × (Slot n → S) × Coins) =>
        sc.H j (invOf sc A u₀ j (sc.H j (sc.emb x.1)) x.2) = sc.H j (sc.emb x.1)) =
      eventCount (fun w : Seed × (Slot n → S) × Coins =>
        sc.H j (invOf sc A u₀ j (sc.H j (sc.emb (w.2.1 j))) w) = sc.H j (sc.emb (w.2.1 j))) *
        Fintype.card S := by
  set Ψ := fun w : Seed × (Slot n → S) × Coins =>
    sc.H j (invOf sc A u₀ j (sc.H j (sc.emb (w.2.1 j))) w) = sc.H j (sc.emb (w.2.1 j))
  rw [← eventCount_prod_fst (β := S) Ψ, ← eventCount_equiv (splitAt j) (fun w => Ψ w.1)]
  congr 1
  funext x
  obtain ⟨u, s, T, c⟩ := x
  simp only [Ψ, splitAt, Equiv.coe_fn_mk, Function.update_self, invOf_update]

theorem arith_aux {a N s w m : ℚ} (hs : 0 < s) (hw : 0 < w) (hm : 0 < m) (h : a * s ≤ N) :
    a / w ≤ 2 * m * (N / (m * 2 * (s * w))) := by
  rw [show 2 * m * (N / (m * 2 * (s * w))) = N / (s * w) by field_simp]
  rw [div_le_div_iff₀ hw (mul_pos hs hw)]
  nlinarith

/-- **Tag guessing.** The unrevealed-half events cost at most `2n` times the tagged preimage
advantage of the explicit inverter. -/
theorem sum_unopened_le (sc : Scheme n Msg Seed Leak S X Commit)
    (A : Adversary n Msg Leak X Commit Coins) (u₀ : S) :
    (∑ j : Slot n, (eventCount (UnopenedAt sc A j) : ℚ)) /
        Fintype.card (Seed × (Slot n → S) × Coins) ≤
      (2 * n : ℚ) * advPre sc (invOf sc A u₀) := by
  set Ω := Seed × (Slot n → S) × Coins
  have hcount : (∑ j : Slot n, eventCount (UnopenedAt sc A j)) * Fintype.card S ≤
      eventCount (fun w : Slot n × S × Ω =>
        sc.H w.1 (invOf sc A u₀ w.1 (sc.H w.1 (sc.emb w.2.1)) w.2.2) = sc.H w.1 (sc.emb w.2.1)) := by
    rw [eventCount_prod_sum, Finset.sum_mul]
    refine Finset.sum_le_sum fun j _ => ?_
    rw [tagged_count]
    exact Nat.mul_le_mul_right _ (unopened_count_le sc A u₀ j)
  have hpos : (0 : ℚ) ≤ advPre sc (invOf sc A u₀) := by unfold advPre prob; positivity
  rcases Nat.eq_zero_or_pos (Fintype.card Ω) with hΩ | hΩ
  · rw [hΩ, Nat.cast_zero, div_zero]
    positivity
  rcases Nat.eq_zero_or_pos n with hn | hn
  · subst hn
    simp
  have hS : 0 < Fintype.card S := by
    obtain ⟨w⟩ := Fintype.card_pos_iff.1 hΩ
    exact Fintype.card_pos_iff.2 ⟨w.2.1 (⟨0, hn⟩, false)⟩
  have hslot : Fintype.card (Slot n) = n * 2 := by simp
  have hcard : Fintype.card (Slot n × S × Ω) = (n * 2) * (Fintype.card S * Fintype.card Ω) := by
    rw [← hslot, ← Fintype.card_prod, ← Fintype.card_prod]
  have hΩq : (0 : ℚ) < Fintype.card Ω := by exact_mod_cast hΩ
  have hSq : (0 : ℚ) < Fintype.card S := by exact_mod_cast hS
  have hnq : (0 : ℚ) < n := by exact_mod_cast hn
  have hc : ((∑ j : Slot n, eventCount (UnopenedAt sc A j) : ℕ) : ℚ) * Fintype.card S ≤
      (eventCount (fun w : Slot n × S × Ω =>
        sc.H w.1 (invOf sc A u₀ w.1 (sc.H w.1 (sc.emb w.2.1)) w.2.2) = sc.H w.1 (sc.emb w.2.1)) : ℚ) := by
    exact_mod_cast hcount
  unfold advPre prob
  rw [hcard]
  push_cast at hc ⊢
  exact arith_aux hSq hΩq hnq hc

/-- **The one-time reduction for WaveLock-OTS.** For every one-query adversary,
`Adv_real ≤ Adv_joint(distOf A) + Adv_coll(collOf A) + 2n · Adv_pre(invOf A)`. -/
theorem ots_reduction (sc : Scheme n Msg Seed Leak S X Commit)
    (A : Adversary n Msg Leak X Commit Coins) (u₀ : S) :
    advReal sc A ≤ advJoint sc (distOf sc A) + advColl sc (collOf sc A) +
      (2 * n : ℚ) * advPre sc (invOf sc A u₀) := by
  set Ω := Seed × (Slot n → S) × Coins
  have hcov := finite_forgery_count (Ω := Ω) sc.D (Hc sc) (fun w => secretOf sc w.2.1)
    (fun w => (run sc A (sc.L w.1) w.2.1 w.2.2).1) (fun w => (run sc A (sc.L w.1) w.2.1 w.2.2).2.1)
    (fun w => (run sc A (sc.L w.1) w.2.1 w.2.2).2.2)
  have hideal : advIdeal sc A ≤ advColl sc (collOf sc A) +
      (∑ j : Slot n, (eventCount (UnopenedAt sc A j) : ℚ)) / Fintype.card Ω := by
    unfold advIdeal advColl prob
    rw [← add_div]
    apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
    exact_mod_cast hcov
  have h1 := real_le_ideal sc A
  have h3 := sum_unopened_le sc A u₀
  linarith

end Experiments

/-! ## The joint assumption cannot be weakened to marginal pseudorandomness -/

/-- A scheme whose secret table is exactly uniform (perfect marginal pseudorandomness) but whose
leakage reveals the table. -/
def leaky (D : Msg → Fin n → Bool) (H : Slot n → X → Commit) (emb : S → X) :
    Scheme n Msg (Slot n → S) (Slot n → S) S X Commit :=
  ⟨D, H, emb, id, id⟩

/-- The adversary that reads the leakage: query `a`, then sign `b` from the leaked table. -/
def leakForger (D : Msg → Fin n → Bool) (emb : S → X) (a b : Msg) :
    Adversary n Msg (Slot n → S) X Commit Unit :=
  ⟨fun _ _ _ => a, fun ℓ _ _ _ => (b, fun i => emb (ℓ (i, D b i)))⟩

/-- **Marginal pseudorandomness is insufficient.** The table `K(s) = s` is exactly uniform, yet
the leakage-reading forger wins with probability one. -/
theorem marginal_insufficient [Fintype S] [DecidableEq S] [Nonempty S]
    (D : Msg → Fin n → Bool) (H : Slot n → X → Commit) (emb : S → X) {a b : Msg} (hab : a ≠ b) :
    advReal (leaky D H emb) (leakForger (Commit := Commit) D emb a b) = 1 := by
  classical
  unfold advReal prob
  have hall : ∀ w : (Slot n → S) × Unit,
      Forge (leaky D H emb) (leakForger (Commit := Commit) D emb a b) ((leaky D H emb).L w.1)
        ((leaky D H emb).K w.1) w.2 := by
    intro w
    refine ⟨Ne.symm hab, fun i => rfl⟩
  have hcount : eventCount (fun w : (Slot n → S) × Unit =>
      Forge (leaky D H emb) (leakForger (Commit := Commit) D emb a b) ((leaky D H emb).L w.1)
        ((leaky D H emb).K w.1) w.2) = Fintype.card ((Slot n → S) × Unit) := by
    unfold eventCount
    simp [hall]
  rw [hcount]
  have hpos : (0 : ℚ) < Fintype.card ((Slot n → S) × Unit) := by
    exact_mod_cast Fintype.card_pos
  exact div_self hpos.ne'

end OTSHybrid
end WaveLockProofs
