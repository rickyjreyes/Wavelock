import WaveLockProofs.AsymptoticSecurity

/-!
# A cost semantics for the three OTS reductions (#52)

`AsymptoticSecurity.ReductionOverhead` *states* that each reduction of `OTSHybrid` costs the
forger plus `2n` commitment evaluations, one table sample and one signing response. This module
derives the costs instead. Each reduction is written as a program over the primitive operations,
and the program text determines both its value and its cost.

**Programs** (`Op`, `Prog`). The operations are:
* one slot commitment `H (i, b) x`;
* one message digest `D m`;
* the seed leakage `L s`;
* the forger's query and forging phases;
* reading a table entry as an opening;
* message and commitment comparisons.

A program is a tree of operations (`bind`) and finite loops (`each`). `Prog.val` runs it with
the scheme and the forger. `Prog.cost κ` adds the cost `κ` of every operation executed, and
operation costs may depend on their arguments. Pure bookkeeping (pairing, Boolean
combinations) is free.

**Correspondence.** The programs compute the existing definitions exactly:
* `distProg_val`: the distinguisher `distOf`;
* `collProg_val`: the collision finder `collOf`;
* `invProg_val`: the inverter `invOf`.

**Exact costs** (`distProg_cost`, `collProg_cost`, `invProg_cost`) are sums over the operations
actually executed.

**Derived bounds** (`distProg_le`, `collProg_le`, `invProg_le`). Assume the forger's two phases
cost at most `cA` in total, and give separate bounds for honest commitments, the queried and the
forged digests, verification of the forged openings, leakage, reads and comparisons
(`Bounds`). Then
* the collision finder and the inverter cost at most `cA + 2n·cH + cL + cD + 3n·cR`;
* the distinguisher costs at most `cA + 2n·cH + cV + cD + cDf + 3n·cR + (n + 1)·cE`.

The distinguisher must check the forgery: one more digest, `n` hash evaluations of the forged
openings and `n + 1` comparisons. So "`2n` commitment evaluations" undercounts it by that
verification pass. `cV` bounds the cost of hashing the forged openings. Openings are
adversarial and of unbounded length, so `cV` must come from a size-linear hash cost and the
forger's output length, not from the honest bound `cH`.

**`ReductionOverhead`, derived** (`reductionOverhead_derived`). With `costS` the sum of these
side costs, the worst-case program costs satisfy the stated obligation. Polynomial bounds then
pass through (`polyTime_derived`, via `ReductionOverhead.poly`).

**Memory.** `Prog.cost` with a table of result sizes plus working space is an upper bound on
the peak memory of an execution that frees nothing. It is the same additive semantics, so the
same theorems give polynomial memory (`polySpace_derived`).

**Pointwise bounds** (`polyTime_pointwise`, `le_worstDist`, `le_worstColl`, `le_worstInv`). In
`ℕ` the supremum of an unbounded family is `0`, so `worstDist` means something only under
`Bounds`. The `le_worst*` lemmas show that it is then a genuine upper bound on every execution.
`polyTime_pointwise` states one polynomial bound for every execution, without a supremum.

**Scope of the collision assumption** (section `Scope`).
* A digest collision is a forgery: query `m`, then output `m' ≠ m` with `D m' = D m` and the same
  signature. This wins with probability one, using one signing query and no hash evaluation
  (`collisionForger_advReal`). Its collision finder also wins with probability one
  (`collisionForger_advColl`).
* An `n`-bit digest on more than `2 ^ n` messages has a collision (`exists_collision`). That is
  existence only.
* So against forgers that may contain a collision (non-uniform families), one-time
  unforgeability fails for every compressing digest, and so does the premise `hC` of
  `ots_negligible`. `hC` is a statement about efficient collision discovery by the given forger
  family, not about the existence of collisions.
* The only discovery cost proved here is the generic upper bound of `exhaustive_attack`:
  `2 ^ n + 1` digest evaluations on distinct messages, then one signing query.

No lower bound on any attack cost is proved.

Nothing here bounds the cost of the forger itself. Nothing proves any of the three assumptions
of `ots_negligible` (joint pseudorandomness of leakage and table, collision resistance of the
digest, tagged preimage resistance of the slot commitments) for WaveLock's hash.
-/

namespace WaveLockProofs
namespace OTSCost

open OTSHybrid AsymptoticSecurity

/-! ## Programs -/

section Syntax

variable (n : ℕ) (Msg Seed Leak S X Commit Coins : Type)

/-- The primitive operations of the reductions, indexed by their result type. -/
inductive Op : Type → Type
  /-- one slot commitment `H q x` -/
  | hash (q : Slot n) (x : X) : Op Commit
  /-- one message digest `D m` -/
  | digest (m : Msg) : Op (Fin n → Bool)
  /-- the seed leakage `L s` -/
  | leak (s : Seed) : Op Leak
  /-- the forger's query phase -/
  | query (ℓ : Leak) (P : Slot n → Commit) (c : Coins) : Op Msg
  /-- the forger's forging phase -/
  | forge (ℓ : Leak) (P : Slot n → Commit) (σ : Fin n → X) (c : Coins) : Op (Msg × (Fin n → X))
  /-- read a table entry and embed it as an opening -/
  | read (u : S) : Op X
  /-- compare two messages -/
  | eqMsg (m m' : Msg) : Op Bool
  /-- compare two commitments -/
  | eqCommit (a b : Commit) : Op Bool

/-- Programs: operations in sequence and finite loops. -/
inductive Prog : Type → Type 1
  | ret {α : Type} (a : α) : Prog α
  | bind {α β : Type} (o : Op n Msg Seed Leak S X Commit Coins β) (k : β → Prog α) : Prog α
  | each {α β : Type} (ι : Type) (fι : Fintype ι) (body : ι → Prog β) (k : (ι → β) → Prog α) :
      Prog α

end Syntax

/-! ## Values and costs -/

section Semantics

variable {n : ℕ} {Msg Seed Leak S X Commit Coins : Type}
  (sc : Scheme n Msg Seed Leak S X Commit) (A : Adversary n Msg Leak X Commit Coins)
  [DecidableEq Msg] [DecidableEq Commit]

/-- The value of an operation, with the scheme and the forger. -/
def Op.val : ∀ {β : Type}, Op n Msg Seed Leak S X Commit Coins β → β
  | _, .hash q x => sc.H q x
  | _, .digest m => sc.D m
  | _, .leak s => sc.L s
  | _, .query ℓ P c => A.query ℓ P c
  | _, .forge ℓ P σ c => A.forge ℓ P σ c
  | _, .read u => sc.emb u
  | _, .eqMsg m m' => decide (m = m')
  | _, .eqCommit a b => decide (a = b)

/-- The value of a program. -/
def Prog.val : ∀ {α : Type}, Prog n Msg Seed Leak S X Commit Coins α → α
  | _, .ret a => a
  | _, .bind o k => (k (o.val sc A)).val
  | _, .each _ _ body k => (k fun i => (body i).val).val

/-- Operation costs; each may depend on the operation's arguments. -/
structure Costs (n : ℕ) (Msg Seed Leak S X Commit Coins : Type) where
  hash : Slot n → X → ℕ
  digest : Msg → ℕ
  leak : Seed → ℕ
  query : Leak → (Slot n → Commit) → Coins → ℕ
  forge : Leak → (Slot n → Commit) → (Fin n → X) → Coins → ℕ
  read : S → ℕ
  eqMsg : Msg → Msg → ℕ
  eqCommit : Commit → Commit → ℕ

variable (κ : Costs n Msg Seed Leak S X Commit Coins)

/-- The cost of one operation. -/
def Op.cost : ∀ {β : Type}, Op n Msg Seed Leak S X Commit Coins β → ℕ
  | _, .hash q x => κ.hash q x
  | _, .digest m => κ.digest m
  | _, .leak s => κ.leak s
  | _, .query ℓ P c => κ.query ℓ P c
  | _, .forge ℓ P σ c => κ.forge ℓ P σ c
  | _, .read u => κ.read u
  | _, .eqMsg m m' => κ.eqMsg m m'
  | _, .eqCommit a b => κ.eqCommit a b

/-- **The cost of a program**: the sum of the costs of the operations it executes. -/
def Prog.cost : ∀ {α : Type}, Prog n Msg Seed Leak S X Commit Coins α → ℕ
  | _, .ret _ => 0
  | _, .bind o k => o.cost κ + (k (o.val sc A)).cost
  | _, .each ι fι body k =>
    (@Finset.sum ι ℕ _ (@Finset.univ ι fι) fun i => (body i).cost) +
      (k fun i => (body i).val sc A).cost

/-- Sequential composition. -/
def Prog.seq {α β : Type} :
    Prog n Msg Seed Leak S X Commit Coins α → (α → Prog n Msg Seed Leak S X Commit Coins β) →
      Prog n Msg Seed Leak S X Commit Coins β
  | .ret a, f => f a
  | .bind o k, f => .bind o fun b => (k b).seq f
  | .each ι fι body k, f => .each ι fι body fun v => (k v).seq f

theorem Prog.val_seq {α β : Type} (p : Prog n Msg Seed Leak S X Commit Coins α)
    (f : α → Prog n Msg Seed Leak S X Commit Coins β) :
    (p.seq f).val sc A = (f (p.val sc A)).val sc A := by
  induction p with
  | ret a => rfl
  | bind o k ih => exact ih _ f
  | each ι fι body k _ ihk => exact ihk _ f

theorem Prog.cost_seq {α β : Type} (p : Prog n Msg Seed Leak S X Commit Coins α)
    (f : α → Prog n Msg Seed Leak S X Commit Coins β) :
    (p.seq f).cost sc A κ = p.cost sc A κ + (f (p.val sc A)).cost sc A κ := by
  induction p with
  | ret a => simp [Prog.seq, Prog.cost, Prog.val]
  | bind o k ih =>
    simp only [Prog.seq, Prog.cost, Prog.val]
    rw [ih _ f]
    ring
  | each ι fι body k _ ihk =>
    simp only [Prog.seq, Prog.cost, Prog.val]
    rw [ihk _ f]
    ring

end Semantics

/-! ## The reductions as programs -/

section Programs

variable {n : ℕ} {Msg Seed Leak S X Commit Coins : Type}

/-- `pk sc T`: read and commit each of the `2n` slots. -/
def pkProg (T : Slot n → S) : Prog n Msg Seed Leak S X Commit Coins (Slot n → Commit) :=
  .each (Slot n) inferInstance (fun q => .bind (.read (T q)) fun x => .bind (.hash q x) .ret) .ret

/-- `sign sc T m`, given the digest bits `d = D m`: `n` reads. -/
def signProg (T : Slot n → S) (d : Fin n → Bool) : Prog n Msg Seed Leak S X Commit Coins (Fin n → X) :=
  .each (Fin n) inferInstance (fun i => .bind (.read (T (i, d i))) .ret) .ret

/-- The experiment of `run` with the public table `P`: query, digest, sign, forge. -/
def expProg (ℓ : Leak) (T : Slot n → S) (c : Coins) (P : Slot n → Commit) :
    Prog n Msg Seed Leak S X Commit Coins (Msg × Msg × (Fin n → X)) :=
  .bind (.query ℓ P c) fun m₁ =>
    .bind (.digest m₁) fun d =>
      (signProg T d).seq fun σ =>
        .bind (.forge ℓ P σ c) fun f => .ret (m₁, f.1, f.2)

/-- The check of `Forgery` against the public table `P`: one message comparison, one digest,
and per position one hash of the forged opening and one commitment comparison. -/
def checkProg (P : Slot n → Commit) (m₁ m₂ : Msg) (σ' : Fin n → X) :
    Prog n Msg Seed Leak S X Commit Coins Bool :=
  .bind (.eqMsg m₂ m₁) fun e =>
    .bind (.digest m₂) fun d =>
      .each (Fin n) inferInstance
        (fun i => .bind (.hash (i, d i) (σ' i)) fun h => .bind (.eqCommit h (P (i, d i))) .ret)
        fun oks => .ret (!e && decide (∀ i, oks i = true))

/-- **The distinguisher** `distOf`. -/
def distProg (ℓ : Leak) (T : Slot n → S) (c : Coins) : Prog n Msg Seed Leak S X Commit Coins Bool :=
  (pkProg T).seq fun P => (expProg ℓ T c P).seq fun r => checkProg P r.1 r.2.1 r.2.2

/-- **The collision finder** `collOf`. -/
def collProg (s : Seed) (T : Slot n → S) (c : Coins) :
    Prog n Msg Seed Leak S X Commit Coins (Msg × Msg) :=
  .bind (.leak s) fun ℓ =>
    (pkProg T).seq fun P => (expProg ℓ T c P).seq fun r => .ret (r.2.1, r.1)

/-- The inverter's table: slot `j` holds the challenge `y`, the others are committed. -/
def invTableProg (j : Slot n) (y : Commit) (T' : Slot n → S) :
    Prog n Msg Seed Leak S X Commit Coins (Slot n → Commit) :=
  .each (Slot n) inferInstance
    (fun q => if q = j then .ret y else .bind (.read (T' q)) fun x => .bind (.hash q x) .ret) .ret

/-- **The inverter** `invOf`. -/
def invProg (u₀ : S) (j : Slot n) (y : Commit) (s : Seed) (T : Slot n → S) (c : Coins) :
    Prog n Msg Seed Leak S X Commit Coins X :=
  .bind (.leak s) fun ℓ =>
    (invTableProg j y (Function.update T j u₀)).seq fun P =>
      .bind (.query ℓ P c) fun m₁ =>
        .bind (.digest m₁) fun d =>
          if d j.1 = j.2 then .bind (.read u₀) .ret
          else (signProg (Function.update T j u₀) d).seq fun σ =>
            .bind (.forge ℓ P σ c) fun f => .ret (f.2 j.1)

end Programs

/-! ## Correspondence -/

section Correspondence

variable {n : ℕ} {Msg Seed Leak S X Commit Coins : Type}
  (sc : Scheme n Msg Seed Leak S X Commit) (A : Adversary n Msg Leak X Commit Coins)
  [DecidableEq Msg] [DecidableEq Commit]

theorem pkProg_val (T : Slot n → S) :
    (pkProg (Msg := Msg) (Seed := Seed) (Leak := Leak) (Coins := Coins) T).val sc A = pk sc T := by
  rfl

theorem signProg_val (T : Slot n → S) (m : Msg) :
    (signProg (Msg := Msg) (Seed := Seed) (Leak := Leak) (Commit := Commit) (Coins := Coins) T
      (sc.D m)).val sc A = sign sc T m := by
  rfl

theorem expProg_val (ℓ : Leak) (T : Slot n → S) (c : Coins) :
    (expProg (Seed := Seed) ℓ T c (pk sc T)).val sc A = run sc A ℓ T c := by
  simp only [expProg, Prog.val, Op.val, Prog.val_seq]
  rfl

theorem checkProg_val (T : Slot n → S) (m₁ m₂ : Msg) (σ' : Fin n → X) :
    (checkProg (Seed := Seed) (Leak := Leak) (Coins := Coins) (pk sc T) m₁ m₂ σ').val sc A = true ↔
      OTSSecurityReduction.Forgery sc.D (Hc sc) (secretOf sc T) m₁ m₂ σ' := by
  simp [checkProg, Prog.val, Op.val, OTSSecurityReduction.Forgery, Hc, secretOf, pk]

/-- **The distinguisher program computes `distOf`.** -/
theorem distProg_val (ℓ : Leak) (T : Slot n → S) (c : Coins) :
    (distProg (Seed := Seed) ℓ T c).val sc A = true ↔ distOf sc A ℓ T c := by
  simp only [distProg, Prog.val_seq, pkProg_val, expProg_val]
  exact checkProg_val sc A T _ _ _

/-- **The collision-finder program computes `collOf`.** -/
theorem collProg_val (s : Seed) (T : Slot n → S) (c : Coins) :
    (collProg s T c).val sc A = collOf sc A (s, T, c) := by
  simp only [collProg, Prog.val, Op.val, Prog.val_seq, pkProg_val, expProg_val]
  rfl

theorem invTableProg_val (j : Slot n) (y : Commit) (T' : Slot n → S) :
    (invTableProg (Msg := Msg) (Seed := Seed) (Leak := Leak) (Coins := Coins) j y T').val sc A =
      fun p => if p = j then y else sc.H p (sc.emb (T' p)) := by
  funext p
  simp only [invTableProg, Prog.val]
  split_ifs <;> rfl

/-- **The inverter program computes `invOf`.** -/
theorem invProg_val (u₀ : S) (j : Slot n) (y : Commit) (s : Seed) (T : Slot n → S) (c : Coins) :
    (invProg u₀ j y s T c).val sc A = invOf sc A u₀ j y (s, T, c) := by
  simp only [invProg, Prog.val, Op.val, Prog.val_seq, invTableProg_val, invOf]
  split_ifs with h
  · rfl
  · simp only [Prog.val_seq, Prog.val, Op.val]
    rfl

end Correspondence

/-! ## Exact costs -/

section ExactCosts

variable {n : ℕ} {Msg Seed Leak S X Commit Coins : Type}
  (sc : Scheme n Msg Seed Leak S X Commit) (A : Adversary n Msg Leak X Commit Coins)
  [DecidableEq Msg] [DecidableEq Commit] (κ : Costs n Msg Seed Leak S X Commit Coins)

theorem pkProg_cost (T : Slot n → S) :
    (pkProg (Msg := Msg) (Seed := Seed) (Leak := Leak) (Coins := Coins) T).cost sc A κ =
      ∑ q, (κ.read (T q) + κ.hash q (sc.emb (T q))) := by
  simp [pkProg, Prog.cost, Op.cost, Op.val]

theorem signProg_cost (T : Slot n → S) (d : Fin n → Bool) :
    (signProg (Msg := Msg) (Seed := Seed) (Leak := Leak) (Commit := Commit) (Coins := Coins) T
      d).cost sc A κ = ∑ i, κ.read (T (i, d i)) := by
  simp [signProg, Prog.cost, Op.cost]

theorem expProg_cost (ℓ : Leak) (T : Slot n → S) (c : Coins) (P : Slot n → Commit) :
    (expProg (Seed := Seed) ℓ T c P).cost sc A κ =
      κ.query ℓ P c + κ.digest (A.query ℓ P c) +
        (∑ i, κ.read (T (i, sc.D (A.query ℓ P c) i))) +
        κ.forge ℓ P (sign sc T (A.query ℓ P c)) c := by
  simp only [expProg, Prog.cost, Op.cost, Op.val, Prog.cost_seq, signProg_cost]
  have : (signProg (Msg := Msg) (Seed := Seed) (Leak := Leak) (Commit := Commit) (Coins := Coins)
      T (sc.D (A.query ℓ P c))).val sc A = sign sc T (A.query ℓ P c) := rfl
  rw [this]
  ring

theorem checkProg_cost (P : Slot n → Commit) (m₁ m₂ : Msg) (σ' : Fin n → X) :
    (checkProg (Seed := Seed) (Leak := Leak) (Coins := Coins) P m₁ m₂ σ').cost sc A κ =
      κ.eqMsg m₂ m₁ + κ.digest m₂ +
        ∑ i, (κ.hash (i, sc.D m₂ i) (σ' i) +
          κ.eqCommit (sc.H (i, sc.D m₂ i) (σ' i)) (P (i, sc.D m₂ i))) := by
  simp [checkProg, Prog.cost, Op.cost, Op.val]
  ring

/-- **Exact cost of the distinguisher**: the public table, the experiment, and the check. -/
theorem distProg_cost (ℓ : Leak) (T : Slot n → S) (c : Coins) :
    (distProg (Seed := Seed) ℓ T c).cost sc A κ =
      (∑ q, (κ.read (T q) + κ.hash q (sc.emb (T q)))) +
        (expProg (Seed := Seed) ℓ T c (pk sc T)).cost sc A κ +
        (checkProg (Seed := Seed) (Leak := Leak) (Coins := Coins) (pk sc T) (run sc A ℓ T c).1
          (run sc A ℓ T c).2.1 (run sc A ℓ T c).2.2).cost sc A κ := by
  simp only [distProg, Prog.cost_seq, pkProg_cost, pkProg_val, expProg_val]
  ring

/-- **Exact cost of the collision finder**: leakage, the public table and the experiment. -/
theorem collProg_cost (s : Seed) (T : Slot n → S) (c : Coins) :
    (collProg s T c).cost sc A κ =
      κ.leak s + (∑ q, (κ.read (T q) + κ.hash q (sc.emb (T q)))) +
        (expProg (Seed := Seed) (sc.L s) T c (pk sc T)).cost sc A κ := by
  simp only [collProg, Prog.cost, Op.cost, Op.val, Prog.cost_seq, pkProg_cost, pkProg_val]
  ring

/-- **Exact cost of the inverter**: leakage, `2n - 1` committed slots, the query and its digest,
and either one read (abort) or the signing response and the forging phase. -/
theorem invProg_cost (u₀ : S) (j : Slot n) (y : Commit) (s : Seed) (T : Slot n → S) (c : Coins) :
    (invProg u₀ j y s T c).cost sc A κ =
      let T' := Function.update T j u₀
      let P : Slot n → Commit := fun p => if p = j then y else sc.H p (sc.emb (T' p))
      let m₁ := A.query (sc.L s) P c
      κ.leak s + (∑ q, if q = j then 0 else κ.read (T' q) + κ.hash q (sc.emb (T' q))) +
        κ.query (sc.L s) P c + κ.digest m₁ +
        (if sc.D m₁ j.1 = j.2 then κ.read u₀
          else (∑ i, κ.read (T' (i, sc.D m₁ i))) + κ.forge (sc.L s) P (sign sc T' m₁) c) := by
  simp only [invProg, Prog.cost, Op.cost, Op.val, Prog.cost_seq, invTableProg_val]
  have htab : (invTableProg (Msg := Msg) (Seed := Seed) (Leak := Leak) (Coins := Coins) j y
      (Function.update T j u₀)).cost sc A κ =
      ∑ q, if q = j then 0 else κ.read (Function.update T j u₀ q) +
        κ.hash q (sc.emb (Function.update T j u₀ q)) := by
    simp only [invTableProg, Prog.cost]
    simp only [add_zero]
    refine Finset.sum_congr rfl fun q _ => ?_
    split_ifs <;> simp [Prog.cost, Op.cost, Op.val]
  rw [htab]
  split_ifs with h
  · simp [Prog.cost, Op.cost]
    ring
  · simp only [Prog.cost_seq, signProg_cost, Prog.cost, Op.cost]
    have : (signProg (Msg := Msg) (Seed := Seed) (Leak := Leak) (Commit := Commit) (Coins := Coins)
        (Function.update T j u₀) (sc.D (A.query (sc.L s)
          (fun p => if p = j then y else sc.H p (sc.emb (Function.update T j u₀ p))) c))).val sc A =
        sign sc (Function.update T j u₀) (A.query (sc.L s)
          (fun p => if p = j then y else sc.H p (sc.emb (Function.update T j u₀ p))) c) := rfl
    rw [this]
    ring

/-- Costs add over weights: the cost under `κ₁ + κ₂` is the sum of the costs. Memory, as the
results kept plus the working space, is the cost under the sum of those two weight tables. -/
def Costs.add (κ₁ κ₂ : Costs n Msg Seed Leak S X Commit Coins) : Costs n Msg Seed Leak S X Commit Coins where
  hash q x := κ₁.hash q x + κ₂.hash q x
  digest m := κ₁.digest m + κ₂.digest m
  leak s := κ₁.leak s + κ₂.leak s
  query ℓ P c := κ₁.query ℓ P c + κ₂.query ℓ P c
  forge ℓ P σ c := κ₁.forge ℓ P σ c + κ₂.forge ℓ P σ c
  read u := κ₁.read u + κ₂.read u
  eqMsg m m' := κ₁.eqMsg m m' + κ₂.eqMsg m m'
  eqCommit a b := κ₁.eqCommit a b + κ₂.eqCommit a b

omit [DecidableEq Msg] [DecidableEq Commit] in
theorem Op.cost_add (κ₁ κ₂ : Costs n Msg Seed Leak S X Commit Coins) {β : Type}
    (o : Op n Msg Seed Leak S X Commit Coins β) : o.cost (κ₁.add κ₂) = o.cost κ₁ + o.cost κ₂ := by
  cases o <;> rfl

theorem Prog.cost_add (κ₁ κ₂ : Costs n Msg Seed Leak S X Commit Coins) {α : Type}
    (p : Prog n Msg Seed Leak S X Commit Coins α) :
    p.cost sc A (κ₁.add κ₂) = p.cost sc A κ₁ + p.cost sc A κ₂ := by
  induction p with
  | ret a => rfl
  | bind o k ih =>
    simp only [Prog.cost, Op.cost_add, ih]
    ring
  | each ι fι body k ihb ihk =>
    simp only [Prog.cost, ihb, ihk, Finset.sum_add_distrib]
    ring

end ExactCosts

/-! ## Uniform bounds -/

section Bounded

variable {n : ℕ} {Msg Seed Leak S X Commit Coins : Type}
  (sc : Scheme n Msg Seed Leak S X Commit) (A : Adversary n Msg Leak X Commit Coins)
  (κ : Costs n Msg Seed Leak S X Commit Coins)

/-- **Uniform cost bounds** at one parameter, for one forger:
* `cA` bounds its two phases together;
* `cH` bounds commitments of honest openings;
* `cD` bounds the digest of the queried message and `cDf` that of the forged one;
* `cV` bounds hashing the forged openings, which are adversarial and of unbounded length;
* `cL`, `cR`, `cE` bound leakage, reads and comparisons. -/
structure Bounds (cA cH cD cDf cV cL cR cE : ℕ) : Prop where
  adv : ∀ ℓ P σ c, κ.query ℓ P c + κ.forge ℓ P σ c ≤ cA
  hash : ∀ q u, κ.hash q (sc.emb u) ≤ cH
  digest : ∀ ℓ P c, κ.digest (A.query ℓ P c) ≤ cD
  digestF : ∀ ℓ P σ c, κ.digest (A.forge ℓ P σ c).1 ≤ cDf
  verify : ∀ ℓ P σ c,
    (∑ i, κ.hash (i, sc.D (A.forge ℓ P σ c).1 i) ((A.forge ℓ P σ c).2 i)) ≤ cV
  leak : ∀ s, κ.leak s ≤ cL
  read : ∀ u, κ.read u ≤ cR
  eqMsg : ∀ m m', κ.eqMsg m m' ≤ cE
  eqCommit : ∀ a b, κ.eqCommit a b ≤ cE

theorem card_slot : Fintype.card (Slot n) = 2 * n := by
  simp [Slot, Fintype.card_prod]
  ring

theorem sum_slot_le {f : Slot n → ℕ} {b : ℕ} (h : ∀ q, f q ≤ b) : ∑ q, f q ≤ 2 * n * b :=
  calc ∑ q, f q ≤ ∑ _q : Slot n, b := Finset.sum_le_sum fun q _ => h q
    _ = 2 * n * b := by rw [Finset.sum_const, Finset.card_univ, card_slot, smul_eq_mul]

theorem sum_fin_le {f : Fin n → ℕ} {b : ℕ} (h : ∀ i, f i ≤ b) : ∑ i, f i ≤ n * b :=
  calc ∑ i, f i ≤ ∑ _i : Fin n, b := Finset.sum_le_sum fun i _ => h i
    _ = n * b := by simp

variable [DecidableEq Msg] [DecidableEq Commit] {sc A κ}
  {cA cH cD cDf cV cL cR cE : ℕ} (hB : Bounds sc A κ cA cH cD cDf cV cL cR cE)
include hB

theorem pkProg_le (T : Slot n → S) :
    (pkProg (Msg := Msg) (Seed := Seed) (Leak := Leak) (Coins := Coins) T).cost sc A κ ≤
      2 * n * (cR + cH) := by
  rw [pkProg_cost]
  exact sum_slot_le fun q => Nat.add_le_add (hB.read _) (hB.hash _ _)

theorem expProg_le (ℓ : Leak) (T : Slot n → S) (c : Coins) (P : Slot n → Commit) :
    (expProg (Seed := Seed) ℓ T c P).cost sc A κ ≤ cA + cD + n * cR := by
  rw [expProg_cost]
  have h1 := hB.adv ℓ P (sign sc T (A.query ℓ P c)) c
  have h2 := hB.digest ℓ P c
  have h3 : ∑ i, κ.read (T (i, sc.D (A.query ℓ P c) i)) ≤ n * cR := sum_fin_le fun i => hB.read _
  omega

/-- The forgery check costs at most `cE + cDf + cV + n·cE`. -/
theorem checkProg_le (P : Slot n → Commit) (m₁ : Msg) (ℓ : Leak) (P' : Slot n → Commit)
    (σ : Fin n → X) (c : Coins) :
    (checkProg (Seed := Seed) (Leak := Leak) (Coins := Coins) P m₁ (A.forge ℓ P' σ c).1
      (A.forge ℓ P' σ c).2).cost sc A κ ≤ cE + cDf + cV + n * cE := by
  rw [checkProg_cost, Finset.sum_add_distrib]
  have h3 := hB.eqMsg (A.forge ℓ P' σ c).1 m₁
  have h4 := hB.digestF ℓ P' σ c
  have h5 := hB.verify ℓ P' σ c
  have h6 : ∑ i, κ.eqCommit (sc.H (i, sc.D (A.forge ℓ P' σ c).1 i) ((A.forge ℓ P' σ c).2 i))
      (P (i, sc.D (A.forge ℓ P' σ c).1 i)) ≤ n * cE := sum_fin_le fun i => hB.eqCommit _ _
  omega

/-- **The distinguisher** costs at most `cA + 2n·cH + cV + cD + cDf + 3n·cR + (n + 1)·cE`. The
`2n` honest commitments are those of `ReductionOverhead`. `cV`, the forged digest `cDf` and the
`n + 1` comparisons are the verification pass of the forgery check. -/
theorem distProg_le (ℓ : Leak) (T : Slot n → S) (c : Coins) :
    (distProg (Seed := Seed) ℓ T c).cost sc A κ ≤
      cA + 2 * n * cH + cV + cD + cDf + 3 * n * cR + (n + 1) * cE := by
  rw [distProg_cost]
  have h1 : ∑ q, (κ.read (T q) + κ.hash q (sc.emb (T q))) ≤ 2 * n * (cR + cH) :=
    sum_slot_le fun q => Nat.add_le_add (hB.read _) (hB.hash _ _)
  have h2 := expProg_le hB ℓ T c (pk sc T)
  have h3 : (checkProg (Seed := Seed) (Leak := Leak) (Coins := Coins) (pk sc T) (run sc A ℓ T c).1
      (run sc A ℓ T c).2.1 (run sc A ℓ T c).2.2).cost sc A κ ≤ cE + cDf + cV + n * cE :=
    checkProg_le hB (pk sc T) _ ℓ (pk sc T) (sign sc T (A.query ℓ (pk sc T) c)) c
  have : 2 * n * (cR + cH) = 2 * n * cR + 2 * n * cH := by ring
  have : (n + 1) * cE = n * cE + cE := by ring
  have : 3 * n * cR = 2 * n * cR + n * cR := by ring
  omega

/-- **The collision finder** costs at most `cA + 2n·cH + cL + cD + 3n·cR`. -/
theorem collProg_le (s : Seed) (T : Slot n → S) (c : Coins) :
    (collProg s T c).cost sc A κ ≤ cA + 2 * n * cH + cL + cD + 3 * n * cR := by
  rw [collProg_cost]
  have h1 : ∑ q, (κ.read (T q) + κ.hash q (sc.emb (T q))) ≤ 2 * n * (cR + cH) :=
    sum_slot_le fun q => Nat.add_le_add (hB.read _) (hB.hash _ _)
  have h2 := expProg_le hB (sc.L s) T c (pk sc T)
  have h3 := hB.leak s
  have : 2 * n * (cR + cH) = 2 * n * cR + 2 * n * cH := by ring
  have : 3 * n * cR = 2 * n * cR + n * cR := by ring
  omega

/-- **The inverter** costs at most `cA + 2n·cH + cL + cD + 3n·cR`. -/
theorem invProg_le (u₀ : S) (j : Slot n) (y : Commit) (s : Seed) (T : Slot n → S) (c : Coins) :
    (invProg u₀ j y s T c).cost sc A κ ≤ cA + 2 * n * cH + cL + cD + 3 * n * cR := by
  rw [invProg_cost]
  simp only
  have hn : 1 ≤ n := Nat.one_le_iff_ne_zero.2 fun h => by subst h; exact j.1.elim0
  set T' := Function.update T j u₀
  set P : Slot n → Commit := fun p => if p = j then y else sc.H p (sc.emb (T' p))
  set m₁ := A.query (sc.L s) P c
  have h1 : (∑ q, if q = j then 0 else κ.read (T' q) + κ.hash q (sc.emb (T' q))) ≤
      2 * n * (cR + cH) := sum_slot_le fun q => by
    split_ifs
    · exact Nat.zero_le _
    · exact Nat.add_le_add (hB.read _) (hB.hash _ _)
  have h2 := hB.adv (sc.L s) P (sign sc T' m₁) c
  have h3 : κ.digest m₁ ≤ cD := hB.digest (sc.L s) P c
  have h4 := hB.leak s
  have h5 : cR ≤ n * cR := Nat.le_mul_of_pos_left cR hn
  have : 2 * n * (cR + cH) = 2 * n * cR + 2 * n * cH := by ring
  have : 3 * n * cR = 2 * n * cR + n * cR := by ring
  split_ifs
  · have := hB.read u₀
    omega
  · have h6 : ∑ i, κ.read (T' (i, sc.D m₁ i)) ≤ n * cR := sum_fin_le fun i => hB.read _
    omega

end Bounded

/-! ## `ReductionOverhead`, derived; polynomial time and memory -/

section Asymptotic

variable {n : ℕ → ℕ} {Msg Seed Leak S X Commit Coins : ℕ → Type}
  [∀ k, DecidableEq (Msg k)] [∀ k, DecidableEq (Commit k)]
  (sc : ∀ k, Scheme (n k) (Msg k) (Seed k) (Leak k) (S k) (X k) (Commit k))
  (A : ∀ k, Adversary (n k) (Msg k) (Leak k) (X k) (Commit k) (Coins k))
  (κ : ∀ k, Costs (n k) (Msg k) (Seed k) (Leak k) (S k) (X k) (Commit k) (Coins k))

/-- The worst-case cost of the distinguisher at parameter `k`, over all its inputs. -/
noncomputable def worstDist (k : ℕ) : ℕ :=
  ⨆ w : Leak k × (Slot (n k) → S k) × Coins k,
    (distProg (Seed := Seed k) w.1 w.2.1 w.2.2).cost (sc k) (A k) (κ k)

/-- The worst-case cost of the collision finder at parameter `k`. -/
noncomputable def worstColl (k : ℕ) : ℕ :=
  ⨆ w : Seed k × (Slot (n k) → S k) × Coins k, (collProg w.1 w.2.1 w.2.2).cost (sc k) (A k) (κ k)

/-- The worst-case cost of the inverter at parameter `k`. -/
noncomputable def worstInv (u₀ : ∀ k, S k) (k : ℕ) : ℕ :=
  ⨆ w : Slot (n k) × Commit k × Seed k × (Slot (n k) → S k) × Coins k,
    (invProg (u₀ k) w.1 w.2.1 w.2.2.1 w.2.2.2.1 w.2.2.2.2).cost (sc k) (A k) (κ k)

/-- The side costs that `ReductionOverhead` collects in `costS`: hashing and digesting the
forgery, the queried digest, leakage, `3n` reads and `n + 1` comparisons. -/
def sideCost (n cD cDf cV cL cR cE : ℕ → ℕ) (k : ℕ) : ℕ :=
  cV k + cD k + cDf k + cL k + 3 * n k * cR k + (n k + 1) * cE k

/-- **`ReductionOverhead`, derived from the programs.** Under uniform bounds at every parameter,
the worst-case costs of the three reduction programs satisfy the obligation with
`costS = sideCost`. -/
theorem reductionOverhead_derived (u₀ : ∀ k, S k) {cA cH cD cDf cV cL cR cE : ℕ → ℕ}
    (hB : ∀ k, Bounds (sc k) (A k) (κ k) (cA k) (cH k) (cD k) (cDf k) (cV k) (cL k) (cR k) (cE k)) :
    ReductionOverhead cA (worstDist sc A κ) (worstColl sc A κ) (worstInv sc A κ u₀) n cH
      (sideCost n cD cDf cV cL cR cE) where
  dist k := ciSup_le' fun w => (distProg_le (hB k) w.1 w.2.1 w.2.2).trans (by unfold sideCost; omega)
  coll k := ciSup_le' fun w => (collProg_le (hB k) w.1 w.2.1 w.2.2).trans (by unfold sideCost; omega)
  inv k := ciSup_le' fun w =>
    (invProg_le (hB k) (u₀ k) w.1 w.2.1 w.2.2.1 w.2.2.2.1 w.2.2.2.2).trans (by unfold sideCost; omega)

theorem sideCost_poly {n cD cDf cV cL cR cE : ℕ → ℕ} (hn : PolyBounded n) (hD : PolyBounded cD)
    (hDf : PolyBounded cDf) (hV : PolyBounded cV) (hL : PolyBounded cL) (hR : PolyBounded cR)
    (hE : PolyBounded cE) : PolyBounded (sideCost n cD cDf cV cL cR cE) :=
  ((((hV.add hD).add hDf).add hL).add (((PolyBounded.const 3).mul hn).mul hR)).add
    ((hn.add (PolyBounded.const 1)).mul hE)

/-- **Polynomial running time.** If the forger, the digest length and every operation bound are
polynomially bounded, so are the worst-case costs of the three reductions. -/
theorem polyTime_derived (u₀ : ∀ k, S k) {cA cH cD cDf cV cL cR cE : ℕ → ℕ}
    (hB : ∀ k, Bounds (sc k) (A k) (κ k) (cA k) (cH k) (cD k) (cDf k) (cV k) (cL k) (cR k) (cE k))
    (hA : PolyBounded cA) (hn : PolyBounded n) (hH : PolyBounded cH) (hD : PolyBounded cD)
    (hDf : PolyBounded cDf) (hV : PolyBounded cV) (hL : PolyBounded cL) (hR : PolyBounded cR)
    (hE : PolyBounded cE) :
    PolyBounded (worstDist sc A κ) ∧ PolyBounded (worstColl sc A κ) ∧
      PolyBounded (worstInv sc A κ u₀) :=
  (reductionOverhead_derived sc A κ u₀ hB).poly hA hn hH (sideCost_poly hn hD hDf hV hL hR hE)

/-- **Polynomial memory.** Take as weights the size of each operation's result plus its working
space (`Costs.add size work`). The cost under these weights is the memory of an execution that
keeps every result, plus the sum of the working spaces, so it bounds that execution's peak
memory (`Prog.cost_add` separates the two parts). The time theorem then gives polynomial memory
under polynomial size and working-space bounds. -/
theorem polySpace_derived (u₀ : ∀ k, S k)
    (size work : ∀ k, Costs (n k) (Msg k) (Seed k) (Leak k) (S k) (X k) (Commit k) (Coins k))
    {cA cH cD cDf cV cL cR cE : ℕ → ℕ}
    (hB : ∀ k, Bounds (sc k) (A k) ((size k).add (work k)) (cA k) (cH k) (cD k) (cDf k) (cV k)
      (cL k) (cR k) (cE k))
    (hA : PolyBounded cA) (hn : PolyBounded n) (hH : PolyBounded cH) (hD : PolyBounded cD)
    (hDf : PolyBounded cDf) (hV : PolyBounded cV) (hL : PolyBounded cL) (hR : PolyBounded cR)
    (hE : PolyBounded cE) :
    PolyBounded (worstDist sc A fun k => (size k).add (work k)) ∧
      PolyBounded (worstColl sc A fun k => (size k).add (work k)) ∧
      PolyBounded (worstInv sc A (fun k => (size k).add (work k)) u₀) :=
  polyTime_derived sc A _ u₀ hB hA hn hH hD hDf hV hL hR hE

/-- Under uniform bounds the supremum is a genuine upper bound: every execution of the
distinguisher costs at most `worstDist`. (In `ℕ` an unbounded supremum is `0`; `hB` rules that
out.) -/
theorem le_worstDist {cA cH cD cDf cV cL cR cE : ℕ → ℕ}
    (hB : ∀ k, Bounds (sc k) (A k) (κ k) (cA k) (cH k) (cD k) (cDf k) (cV k) (cL k) (cR k) (cE k))
    (k : ℕ) (ℓ : Leak k) (T : Slot (n k) → S k) (c : Coins k) :
    (distProg (Seed := Seed k) ℓ T c).cost (sc k) (A k) (κ k) ≤ worstDist sc A κ k := by
  unfold worstDist
  exact le_ciSup (f := fun w : Leak k × (Slot (n k) → S k) × Coins k =>
      (distProg (Seed := Seed k) w.1 w.2.1 w.2.2).cost (sc k) (A k) (κ k))
    ⟨_, Set.forall_mem_range.2 fun w => distProg_le (hB k) w.1 w.2.1 w.2.2⟩ (ℓ, T, c)

/-- Every execution of the collision finder costs at most `worstColl`. -/
theorem le_worstColl {cA cH cD cDf cV cL cR cE : ℕ → ℕ}
    (hB : ∀ k, Bounds (sc k) (A k) (κ k) (cA k) (cH k) (cD k) (cDf k) (cV k) (cL k) (cR k) (cE k))
    (k : ℕ) (s : Seed k) (T : Slot (n k) → S k) (c : Coins k) :
    (collProg s T c).cost (sc k) (A k) (κ k) ≤ worstColl sc A κ k := by
  unfold worstColl
  exact le_ciSup (f := fun w : Seed k × (Slot (n k) → S k) × Coins k =>
      (collProg w.1 w.2.1 w.2.2).cost (sc k) (A k) (κ k))
    ⟨_, Set.forall_mem_range.2 fun w => collProg_le (hB k) w.1 w.2.1 w.2.2⟩ (s, T, c)

/-- Every execution of the inverter costs at most `worstInv`. -/
theorem le_worstInv (u₀ : ∀ k, S k) {cA cH cD cDf cV cL cR cE : ℕ → ℕ}
    (hB : ∀ k, Bounds (sc k) (A k) (κ k) (cA k) (cH k) (cD k) (cDf k) (cV k) (cL k) (cR k) (cE k))
    (k : ℕ) (j : Slot (n k)) (y : Commit k) (s : Seed k) (T : Slot (n k) → S k) (c : Coins k) :
    (invProg (u₀ k) j y s T c).cost (sc k) (A k) (κ k) ≤ worstInv sc A κ u₀ k := by
  unfold worstInv
  exact le_ciSup (f := fun w : Slot (n k) × Commit k × Seed k × (Slot (n k) → S k) × Coins k =>
      (invProg (u₀ k) w.1 w.2.1 w.2.2.1 w.2.2.2.1 w.2.2.2.2).cost (sc k) (A k) (κ k))
    ⟨_, Set.forall_mem_range.2 fun w =>
      invProg_le (hB k) (u₀ k) w.1 w.2.1 w.2.2.1 w.2.2.2.1 w.2.2.2.2⟩ (j, y, s, T, c)

/-- **Polynomial running time, for every execution.** A single polynomially bounded `B` bounds
every run of the three reductions, on every input. Unlike `polyTime_derived`, this statement
does not depend on the supremum. -/
theorem polyTime_pointwise (u₀ : ∀ k, S k) {cA cH cD cDf cV cL cR cE : ℕ → ℕ}
    (hB : ∀ k, Bounds (sc k) (A k) (κ k) (cA k) (cH k) (cD k) (cDf k) (cV k) (cL k) (cR k) (cE k))
    (hA : PolyBounded cA) (hn : PolyBounded n) (hH : PolyBounded cH) (hD : PolyBounded cD)
    (hDf : PolyBounded cDf) (hV : PolyBounded cV) (hL : PolyBounded cL) (hR : PolyBounded cR)
    (hE : PolyBounded cE) :
    ∃ B : ℕ → ℕ, PolyBounded B ∧ ∀ k,
      (∀ ℓ T c, (distProg (Seed := Seed k) ℓ T c).cost (sc k) (A k) (κ k) ≤ B k) ∧
      (∀ s T c, (collProg s T c).cost (sc k) (A k) (κ k) ≤ B k) ∧
      (∀ j y s T c, (invProg (u₀ k) j y s T c).cost (sc k) (A k) (κ k) ≤ B k) := by
  refine ⟨fun k => cA k + 2 * n k * cH k + sideCost n cD cDf cV cL cR cE k,
    (hA.add (((PolyBounded.const 2).mul hn).mul hH)).add (sideCost_poly hn hD hDf hV hL hR hE),
    fun k => ⟨fun ℓ T c => ?_, fun s T c => ?_, fun j y s T c => ?_⟩⟩
  · exact (distProg_le (hB k) ℓ T c).trans (by simp only [sideCost]; omega)
  · exact (collProg_le (hB k) s T c).trans (by simp only [sideCost]; omega)
  · exact (invProg_le (hB k) (u₀ k) j y s T c).trans (by simp only [sideCost]; omega)

end Asymptotic

/-! ## Scope of the collision assumption; a generic attack cost -/

section Scope

variable {n : ℕ} {Msg Seed Leak S X Commit Coins : Type}

theorem prob_of_forall {Ω : Type} [Fintype Ω] [Nonempty Ω] {E : Ω → Prop} (h : ∀ w, E w) :
    prob E = 1 := by
  classical
  unfold prob OTSSecurityReduction.eventCount
  simp only [h, if_true, Finset.sum_const, Finset.card_univ, smul_eq_mul, mul_one]
  have hpos : (0 : ℚ) < Fintype.card Ω := by exact_mod_cast Fintype.card_pos
  exact div_self hpos.ne'

/-- **The collision forger**: query `m`, then output `m'` with the signature received. -/
def collisionForger (m m' : Msg) : Adversary n Msg Leak X Commit Coins :=
  ⟨fun _ _ _ => m, fun _ _ σ _ => (m', σ)⟩

/-- **A digest collision is a forgery.** If `m ≠ m'` and `D m = D m'`, the collision forger wins
on every seed and every coin sequence, because the signature on `m` opens exactly the slots that
`D m'` selects. The attack makes one signing query and evaluates no hash. -/
theorem collisionForger_advReal [Fintype Seed] [Fintype Coins] [Nonempty Seed] [Nonempty Coins]
    (sc : Scheme n Msg Seed Leak S X Commit) {m m' : Msg} (hne : m ≠ m') (hD : sc.D m = sc.D m') :
    advReal sc (collisionForger (Leak := Leak) (X := X) (Commit := Commit) (Coins := Coins) m m')
      = 1 := by
  unfold advReal
  refine prob_of_forall fun w => ⟨Ne.symm hne, fun i => ?_⟩
  simp only [run, collisionForger, Hc, secretOf, sign, hD]

/-- For the collision forger, the collision finder of `ots_reduction` succeeds with probability
one. So the premise `hC` of `ots_negligible` fails for every forger family that contains a digest
collision at each parameter. -/
theorem collisionForger_advColl [Fintype Seed] [Fintype S] [Fintype Coins] [Nonempty Seed]
    [Nonempty S] [Nonempty Coins] (sc : Scheme n Msg Seed Leak S X Commit) {m m' : Msg}
    (hne : m ≠ m') (hD : sc.D m = sc.D m') :
    advColl sc (collOf sc
      (collisionForger (Leak := Leak) (X := X) (Commit := Commit) (Coins := Coins) m m')) = 1 := by
  unfold advColl
  exact prob_of_forall fun _ => ⟨Ne.symm hne, hD.symm⟩

/-- Pigeonhole: a digest of `n` bits on more than `2 ^ n` messages has a collision. This is
existence only. It does not say how to find one. -/
theorem exists_collision [Fintype Msg] (D : Msg → Fin n → Bool) (h : 2 ^ n < Fintype.card Msg) :
    ∃ m m', m ≠ m' ∧ D m = D m' :=
  Fintype.exists_ne_map_eq_of_card_lt D (by simpa using h)

/-- A colliding pair among the digests `ds`, if any. -/
noncomputable def pickPair {N : ℕ} (ms : Fin N → Msg) (ds : Fin N → Fin n → Bool) :
    Option (Msg × Msg) := by
  classical
  exact if h : ∃ p : Fin N × Fin N, p.1 ≠ p.2 ∧ ds p.1 = ds p.2 then
    some (ms h.choose.1, ms h.choose.2) else none

/-- **Exhaustive collision search** over the messages `ms 0, …, ms (N - 1)`: `N` digest
evaluations, then the choice of a colliding pair among their results. The cost model counts the
digest evaluations; comparing and storing the `N` digests is not one of the operations of `Op`,
so it is not counted. -/
noncomputable def searchProg {N : ℕ} (ms : Fin N → Msg) :
    Prog n Msg Seed Leak S X Commit Coins (Option (Msg × Msg)) :=
  .each (Fin N) inferInstance (fun i => .bind (.digest (ms i)) .ret) fun ds => .ret (pickPair ms ds)

variable (sc : Scheme n Msg Seed Leak S X Commit) (A : Adversary n Msg Leak X Commit Coins)
  [DecidableEq Msg] [DecidableEq Commit] (κ : Costs n Msg Seed Leak S X Commit Coins)

theorem searchProg_cost {N : ℕ} (ms : Fin N → Msg) :
    (searchProg (Seed := Seed) (Leak := Leak) (S := S) (X := X) (Commit := Commit)
      (Coins := Coins) ms).cost sc A κ = ∑ i, κ.digest (ms i) := by
  simp [searchProg, Prog.cost, Op.cost]

/-- The search returns only collisions, given distinct messages. -/
theorem searchProg_sound {N : ℕ} {ms : Fin N → Msg} (hms : Function.Injective ms) {m m' : Msg}
    (h : (searchProg (Seed := Seed) (Leak := Leak) (S := S) (X := X) (Commit := Commit)
      (Coins := Coins) ms).val sc A = some (m, m')) : m ≠ m' ∧ sc.D m = sc.D m' := by
  classical
  simp only [searchProg, Prog.val, Op.val, pickPair] at h
  split_ifs at h with hex
  obtain ⟨hne, heq⟩ := hex.choose_spec
  simp only [Option.some.injEq, Prod.mk.injEq] at h
  obtain ⟨rfl, rfl⟩ := h
  exact ⟨hms.ne hne, heq⟩

/-- **Generic attack cost.** On `2 ^ n + 1` distinct messages, the search finds a collision with
`2 ^ n + 1` digest evaluations, and the collision forger then wins with probability one using one
signing query. This is an upper bound on the cost of forging WaveLock-OTS with an `n`-bit digest.
Nothing here gives a lower bound. -/
theorem exhaustive_attack [Fintype Seed] [Fintype Coins] [Nonempty Seed] [Nonempty Coins]
    (ms : Fin (2 ^ n + 1) → Msg) (hms : Function.Injective ms) {cD : ℕ}
    (hcD : ∀ i, κ.digest (ms i) ≤ cD) :
    ∃ m m', (searchProg (Seed := Seed) (Leak := Leak) (S := S) (X := X) (Commit := Commit)
        (Coins := Coins) ms).val sc A = some (m, m') ∧
      advReal sc (collisionForger (Leak := Leak) (X := X) (Commit := Commit) (Coins := Coins) m m')
        = 1 ∧
      (searchProg (Seed := Seed) (Leak := Leak) (S := S) (X := X) (Commit := Commit)
        (Coins := Coins) ms).cost sc A κ ≤ (2 ^ n + 1) * cD := by
  classical
  have hex : ∃ p : Fin (2 ^ n + 1) × Fin (2 ^ n + 1), p.1 ≠ p.2 ∧
      sc.D (ms p.1) = sc.D (ms p.2) := by
    obtain ⟨i, j, hij, h⟩ := Fintype.exists_ne_map_eq_of_card_lt (fun i => sc.D (ms i))
      (by simp)
    exact ⟨(i, j), hij, h⟩
  have hval : (searchProg (Seed := Seed) (Leak := Leak) (S := S) (X := X) (Commit := Commit)
      (Coins := Coins) ms).val sc A = some (ms hex.choose.1, ms hex.choose.2) := by
    simp only [searchProg, Prog.val, Op.val, pickPair]
    rw [dif_pos hex]
  obtain ⟨hne, hD⟩ := searchProg_sound sc A hms hval
  refine ⟨_, _, hval, collisionForger_advReal sc hne hD, ?_⟩
  rw [searchProg_cost]
  exact sum_fin_le hcD

end Scope

end OTSCost
end WaveLockProofs
