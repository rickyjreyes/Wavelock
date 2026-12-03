import WaveLockProofs.OTSHybridReduction

/-!
# Security-parameter families, negligible functions and the asymptotic OTS statement (#52)

**Negligible functions** (`Negligible`): eventually below every inverse polynomial. They are
closed under addition (`Negligible.add`) and under multiplication by a polynomially bounded
factor (`Negligible.mul_poly`).

**Games, separately.** Each is over a finite uniform sample space, with the adversary's coins as
an explicit argument; success probability is `OTSHybrid.prob`:
* `preimageAdv`: uniform input `u`, the adversary gets `f u`, wins with any preimage;
* `secondPreimageAdv`: uniform input `u`, the adversary gets `u`, wins with `v ≠ u`, `f v = f u`;
* `collisionAdv`: keyed family `f k`, uniform key, the adversary wins with a collision;
* one-time EUF-CMA: `OTSHybrid.advReal`;
* `SeqWorkGame`: a sequential-work game with an explicit (width, depth) cost model. It is only
  *specified*; no sequential-work property of any WaveLock primitive is claimed.

For an unkeyed fixed function such as SHAKE256 with a fixed domain tag, collisions exist and a
non-uniform adversary can contain one (`MultiBlock.no_universal_collision_freedom`). Collision
resistance is therefore meaningful only for a keyed family, or as an explicit reduction: the
collision finder `OTSHybrid.collOf A` is explicit.

**Efficient adversaries.** Lean functions carry no cost, so efficiency is an explicit cost bound
attached to an adversary family (`PolyBounded`). The reductions of `OTSHybrid` run the forger once
and add `2n` commitment evaluations, one table sample and one signing response. That overhead is
the resource-accounting obligation `ReductionOverhead`, and polynomial bounds pass through it
(`ReductionOverhead.poly`). It is stated here. `OTSReductionCost` derives it from a cost
semantics of the three reductions (`OTSCost.reductionOverhead_derived`). The distinguisher also
pays a verification pass that "`2n` commitment evaluations" does not count: one more digest, `n`
hashes of the forged openings and `n + 1` comparisons. That pass goes into `costS`.

**The asymptotic theorem** (`ots_negligible`). Along a security-parameter family, if the joint,
collision and tagged-preimage advantages of the three explicit reductions are negligible and the
digest length `n(λ)` is polynomially bounded, the forger's advantage is negligible.

**Worst case versus average case** (`worst_case_not_average`). For every function `g`, the padded
function `padFn g (b, x) = (b, if b then g x else x)` is at least as hard as `g` to invert on every
output, yet the identity inverter succeeds on at least half of all uniform inputs. Worst-case
hardness, and in particular `P ≠ NP`, does not by itself give the average-case hardness that
one-way functions and the assumptions above require. Nothing here derives one-way functions from
`P ≠ NP`.
-/

namespace WaveLockProofs
namespace AsymptoticSecurity

open OTSHybrid OTSSecurityReduction

/-! ## Negligible and polynomially bounded functions -/

/-- `ε` is negligible: for every `c`, eventually `|ε λ| ≤ 1 / λ^c`. -/
def Negligible (ε : ℕ → ℚ) : Prop := ∀ c : ℕ, ∃ N, ∀ k ≥ N, |ε k| ≤ 1 / (k : ℚ) ^ c

/-- A polynomially bounded natural function. -/
def PolyBounded (f : ℕ → ℕ) : Prop := ∃ d C : ℕ, ∀ k, f k ≤ C * (k + 1) ^ d

theorem Negligible.add {ε δ : ℕ → ℚ} (hε : Negligible ε) (hδ : Negligible δ) :
    Negligible (fun k => ε k + δ k) := by
  intro c
  obtain ⟨N₁, h₁⟩ := hε (c + 1)
  obtain ⟨N₂, h₂⟩ := hδ (c + 1)
  refine ⟨max (max N₁ N₂) 2, fun k hk => ?_⟩
  have hk2 : (2 : ℚ) ≤ k := by exact_mod_cast le_of_max_le_right hk
  have hkpos : (0 : ℚ) < k := by linarith
  have hk0 : (k : ℚ) ≠ 0 := hkpos.ne'
  have a := h₁ k (le_of_max_le_left (le_of_max_le_left hk))
  have b := h₂ k (le_of_max_le_right (le_of_max_le_left hk))
  calc |ε k + δ k| ≤ |ε k| + |δ k| := abs_add_le _ _
    _ ≤ 1 / (k : ℚ) ^ (c + 1) + 1 / (k : ℚ) ^ (c + 1) := add_le_add a b
    _ = (2 / k) * (1 / (k : ℚ) ^ c) := by rw [pow_succ]; field_simp; ring
    _ ≤ 1 * (1 / (k : ℚ) ^ c) := by
        apply mul_le_mul_of_nonneg_right _ (by positivity)
        rw [div_le_one hkpos]; exact hk2
    _ = 1 / (k : ℚ) ^ c := one_mul _

theorem Negligible.mul_poly {ε : ℕ → ℚ} {f : ℕ → ℕ} (hε : Negligible ε) (hf : PolyBounded f) :
    Negligible (fun k => (f k : ℚ) * ε k) := by
  obtain ⟨d, C, hC⟩ := hf
  intro c
  obtain ⟨N, hN⟩ := hε (c + d + 1)
  refine ⟨max (max N (C * 2 ^ d)) 2, fun k hk => ?_⟩
  have hk2 : (2 : ℚ) ≤ k := by exact_mod_cast le_of_max_le_right hk
  have hkpos : (0 : ℚ) < k := by linarith
  have hk0 : (k : ℚ) ≠ 0 := hkpos.ne'
  have hkC : (C : ℚ) * 2 ^ d ≤ k := by exact_mod_cast le_of_max_le_right (le_of_max_le_left hk)
  have he := hN k (le_of_max_le_left (le_of_max_le_left hk))
  have hfk : (f k : ℚ) ≤ C * ((k : ℚ) + 1) ^ d := by exact_mod_cast hC k
  have hk1 : (k : ℚ) + 1 ≤ 2 * k := by linarith
  show |(f k : ℚ) * ε k| ≤ 1 / (k : ℚ) ^ c
  rw [abs_mul, abs_of_nonneg (by positivity : (0 : ℚ) ≤ f k)]
  calc (f k : ℚ) * |ε k| ≤ (C * ((k : ℚ) + 1) ^ d) * (1 / (k : ℚ) ^ (c + d + 1)) :=
        mul_le_mul hfk he (abs_nonneg _) (by positivity)
    _ ≤ (C * (2 * (k : ℚ)) ^ d) * (1 / (k : ℚ) ^ (c + d + 1)) := by
        apply mul_le_mul_of_nonneg_right _ (by positivity)
        exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hk1 d) (by positivity)
    _ = (C * 2 ^ d) * (1 / (k : ℚ) ^ (c + 1)) := by
        rw [mul_pow, show (k : ℚ) ^ (c + d + 1) = (k : ℚ) ^ (c + 1) * (k : ℚ) ^ d by ring]
        field_simp
    _ ≤ k * (1 / (k : ℚ) ^ (c + 1)) := mul_le_mul_of_nonneg_right hkC (by positivity)
    _ = 1 / (k : ℚ) ^ c := by rw [pow_succ]; field_simp

theorem PolyBounded.add {f g : ℕ → ℕ} (hf : PolyBounded f) (hg : PolyBounded g) :
    PolyBounded (fun k => f k + g k) := by
  obtain ⟨d₁, C₁, h₁⟩ := hf
  obtain ⟨d₂, C₂, h₂⟩ := hg
  refine ⟨d₁ + d₂, C₁ + C₂, fun k => ?_⟩
  have e1 : (k + 1) ^ d₁ ≤ (k + 1) ^ (d₁ + d₂) := Nat.pow_le_pow_right (by omega) (by omega)
  have e2 : (k + 1) ^ d₂ ≤ (k + 1) ^ (d₁ + d₂) := Nat.pow_le_pow_right (by omega) (by omega)
  calc f k + g k ≤ C₁ * (k + 1) ^ d₁ + C₂ * (k + 1) ^ d₂ := Nat.add_le_add (h₁ k) (h₂ k)
    _ ≤ C₁ * (k + 1) ^ (d₁ + d₂) + C₂ * (k + 1) ^ (d₁ + d₂) :=
        Nat.add_le_add (Nat.mul_le_mul_left _ e1) (Nat.mul_le_mul_left _ e2)
    _ = (C₁ + C₂) * (k + 1) ^ (d₁ + d₂) := by ring

theorem PolyBounded.mul {f g : ℕ → ℕ} (hf : PolyBounded f) (hg : PolyBounded g) :
    PolyBounded (fun k => f k * g k) := by
  obtain ⟨d₁, C₁, h₁⟩ := hf
  obtain ⟨d₂, C₂, h₂⟩ := hg
  refine ⟨d₁ + d₂, C₁ * C₂, fun k => ?_⟩
  calc f k * g k ≤ (C₁ * (k + 1) ^ d₁) * (C₂ * (k + 1) ^ d₂) := Nat.mul_le_mul (h₁ k) (h₂ k)
    _ = C₁ * C₂ * (k + 1) ^ (d₁ + d₂) := by ring

theorem PolyBounded.const (C : ℕ) : PolyBounded (fun _ => C) := ⟨0, C, fun k => by simp⟩

theorem PolyBounded.mono {f g : ℕ → ℕ} (hg : PolyBounded g) (h : ∀ k, f k ≤ g k) :
    PolyBounded f := by
  obtain ⟨d, C, hC⟩ := hg
  exact ⟨d, C, fun k => (h k).trans (hC k)⟩

/-! ## The games -/

variable {α β K R : Type}

/-- Preimage game: uniform `u`, the adversary gets `f u`, wins with any preimage. -/
noncomputable def preimageAdv [Fintype α] [Fintype R] (f : α → β) (B : β → R → α) : ℚ :=
  prob fun w : α × R => f (B (f w.1) w.2) = f w.1

/-- Second-preimage game: uniform `u`, the adversary gets `u`, wins with `v ≠ u`, `f v = f u`. -/
noncomputable def secondPreimageAdv [Fintype α] [Fintype R] (f : α → β) (B : α → R → α) : ℚ :=
  prob fun w : α × R => B w.1 w.2 ≠ w.1 ∧ f (B w.1 w.2) = f w.1

/-- Collision game for a keyed family: uniform key, the adversary wins with a collision. -/
noncomputable def collisionAdv [Fintype K] [Fintype R] (f : K → α → β) (C : K → R → α × α) : ℚ :=
  prob fun w : K × R => (C w.1 w.2).1 ≠ (C w.1 w.2).2 ∧ f w.1 (C w.1 w.2).1 = f w.1 (C w.1 w.2).2

/-- A sequential-work game: compute the `T`-fold iterate of `F`; an adversary with a stated depth
wins if its depth is below `depthBound` and its output is correct. Specification only. -/
structure SeqWorkGame (α : Type) where
  F : α → α
  T : ℕ
  depthBound : ℕ

def SeqWorkGame.Wins (G : SeqWorkGame α) (depth : ℕ) (x out : α) : Prop :=
  depth < G.depthBound ∧ out = G.F^[G.T] x

/-! ## Resource accounting for the OTS reductions -/

/-- The cost of each explicit reduction is the forger's cost plus `2n` commitment evaluations,
one table sample and one signing response. An obligation on the cost model, not a theorem. -/
structure ReductionOverhead (costA costD costC costB n costH costS : ℕ → ℕ) : Prop where
  dist : ∀ k, costD k ≤ costA k + 2 * n k * costH k + costS k
  coll : ∀ k, costC k ≤ costA k + 2 * n k * costH k + costS k
  inv : ∀ k, costB k ≤ costA k + 2 * n k * costH k + costS k

/-- Polynomial bounds pass through the reductions. -/
theorem ReductionOverhead.poly {costA costD costC costB n costH costS : ℕ → ℕ}
    (h : ReductionOverhead costA costD costC costB n costH costS) (hA : PolyBounded costA)
    (hn : PolyBounded n) (hH : PolyBounded costH) (hS : PolyBounded costS) :
    PolyBounded costD ∧ PolyBounded costC ∧ PolyBounded costB := by
  have hsum : PolyBounded (fun k => costA k + 2 * n k * costH k + costS k) :=
    (hA.add ((PolyBounded.const 2 |>.mul hn).mul hH)).add hS
  exact ⟨hsum.mono h.dist, hsum.mono h.coll, hsum.mono h.inv⟩

/-! ## The asymptotic statement -/

/-- A bound `adv ≤ a + b + 2n·c` with `a, b, c` negligible and `n` polynomial makes `adv`
negligible. -/
theorem negligible_of_bound {adv a b c : ℕ → ℚ} {n : ℕ → ℕ} (hadv : ∀ k, 0 ≤ adv k)
    (hbound : ∀ k, adv k ≤ a k + b k + (2 * n k : ℚ) * c k) (ha : Negligible a)
    (hb : Negligible b) (hc : Negligible c) (hn : PolyBounded n) : Negligible adv := by
  have h2n : PolyBounded (fun k => 2 * n k) := (PolyBounded.const 2).mul hn
  have hsum : Negligible (fun k => a k + b k + ((2 * n k : ℕ) : ℚ) * c k) :=
    (ha.add hb).add (hc.mul_poly h2n)
  intro e
  obtain ⟨N, hN⟩ := hsum e
  refine ⟨N, fun k hk => ?_⟩
  have := hN k hk
  rw [abs_of_nonneg (hadv k)]
  push_cast at this
  exact (hbound k).trans ((le_abs_self _).trans this)

/-- **Asymptotic one-time unforgeability of WaveLock-OTS, conditional.** If the three explicit
reductions have negligible advantage and `n(λ)` is polynomially bounded, every forger family has
negligible advantage. -/
theorem ots_negligible {n : ℕ → ℕ} {Msg Seed Leak S X Commit Coins : ℕ → Type}
    [∀ k, Fintype (Seed k)] [∀ k, Fintype (S k)] [∀ k, Fintype (Coins k)] [∀ k, DecidableEq (S k)]
    (sc : ∀ k, Scheme (n k) (Msg k) (Seed k) (Leak k) (S k) (X k) (Commit k))
    (A : ∀ k, Adversary (n k) (Msg k) (Leak k) (X k) (Commit k) (Coins k)) (u₀ : ∀ k, S k)
    (hJ : Negligible fun k => advJoint (sc k) (distOf (sc k) (A k)))
    (hC : Negligible fun k => advColl (sc k) (collOf (sc k) (A k)))
    (hP : Negligible fun k => advPre (sc k) (invOf (sc k) (A k) (u₀ k)))
    (hn : PolyBounded n) : Negligible fun k => advReal (sc k) (A k) :=
  negligible_of_bound (fun k => by unfold advReal prob; positivity)
    (fun k => ots_reduction (sc k) (A k) (u₀ k)) hJ hC hP hn

/-! ## Worst case versus average case -/

/-- Padding `g` with a trivially invertible half. -/
def padFn {γ : Type} (g : γ → γ) : Bool × γ → Bool × γ :=
  fun p => (p.1, if p.1 then g p.2 else p.2)

/-- Inverting `padFn g` on every output of its image inverts `g` on every output of its image. -/
theorem padFn_worst_case {γ : Type} (g : γ → γ) (I : Bool × γ → Bool × γ)
    (hI : ∀ p, padFn g (I (padFn g p)) = padFn g p) (x : γ) : g (I (true, g x)).2 = g x := by
  have h := hI (true, x)
  simp only [padFn, if_true] at h
  rcases hq : I (true, g x) with ⟨b, y⟩
  rw [hq] at h
  simp only [Prod.mk.injEq] at h
  obtain ⟨rfl, h2⟩ := h
  simpa using h2

/-- The identity inverter succeeds on at least half of all uniform inputs of `padFn g`. -/
theorem padFn_average_easy {γ : Type} [Fintype γ] [Nonempty γ] (g : γ → γ) :
    1 / 2 ≤ preimageAdv (R := Unit) (padFn g) (fun y _ => y) := by
  classical
  unfold preimageAdv prob
  have hsub : eventCount (fun w : (Bool × γ) × Unit => w.1.1 = false) ≤
      eventCount (fun w : (Bool × γ) × Unit => padFn g (padFn g w.1) = padFn g w.1) :=
    eventCount_mono fun w h => by
      obtain ⟨⟨b, x⟩, u⟩ := w
      simp only at h
      subst h
      simp [padFn]
  have hcount : eventCount (fun w : (Bool × γ) × Unit => w.1.1 = false) = Fintype.card γ := by
    unfold eventCount
    rw [Fintype.sum_prod_type, Fintype.sum_prod_type]
    simp
  have hcard : Fintype.card ((Bool × γ) × Unit) = 2 * Fintype.card γ := by simp
  rw [hcard]
  have hγ : (0 : ℚ) < Fintype.card γ := by exact_mod_cast Fintype.card_pos
  rw [le_div_iff₀ (by positivity)]
  have : (Fintype.card γ : ℚ) ≤ eventCount (fun w : (Bool × γ) × Unit =>
      padFn g ((fun y (_ : Unit) => y) (padFn g w.1) w.2) = padFn g w.1) := by
    rw [← hcount]; exact_mod_cast hsub
  push_cast
  linarith

/-- **Worst-case hardness does not give average-case hardness.** For every `g`, a worst-case
inverter of `padFn g` yields one of `g`, yet `padFn g` is inverted on half of all uniform inputs
by the identity. -/
theorem worst_case_not_average {γ : Type} [Fintype γ] [Nonempty γ] (g : γ → γ) :
    (∀ I : Bool × γ → Bool × γ, (∀ p, padFn g (I (padFn g p)) = padFn g p) →
      ∃ J : γ → γ, ∀ x, g (J (g x)) = g x) ∧
    1 / 2 ≤ preimageAdv (R := Unit) (padFn g) (fun y _ => y) :=
  ⟨fun I hI => ⟨fun y => (I (true, y)).2, padFn_worst_case g I hI⟩, padFn_average_easy g⟩

end AsymptoticSecurity
end WaveLockProofs
