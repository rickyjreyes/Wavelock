import Init
import Init.Omega

/-!
Scoped algebraic results for the v4 research candidate. The operations
are abstract; their finite-field instantiation and Python refinement are
separate obligations. No computational hardness is inferred.
-/
namespace WaveLockProofs.NativeV4

def shear {A : Type} (add : A → A → A) (f g : A → A) (s : A × A) : A × A :=
  let c := add s.2 (f s.1)
  (add s.1 (g c), c)

def unShear {A : Type} (sub : A → A → A) (f g : A → A) (s : A × A) : A × A :=
  let u := sub s.1 (g s.2)
  (u, sub s.2 (f u))

theorem inverseShear {A : Type} (add sub : A → A → A)
    (cancel : ∀ x y, sub (add x y) y = x) (f g : A → A) (s : A × A) :
    unShear sub f g (shear add f g s) = s := by
  cases s with
  | mk u c => simp [shear, unShear, cancel]

theorem shearInjective {A : Type} (add sub : A → A → A)
    (cancel : ∀ x y, sub (add x y) y = x) (f g : A → A)
    {s t : A × A} (h : shear add f g s = shear add f g t) : s = t := by
  have h' := congrArg (unShear sub f g) h
  rw [inverseShear add sub cancel f g s, inverseShear add sub cancel f g t] at h'
  exact h'

/-- The surrogate need not equal the secret action, only its public value. -/
theorem commutingSurrogate {A : Type} (a b c : A → A) (x : A)
    (ha : ∀ y, a (b y) = b (a y))
    (hc : ∀ y, c (b y) = b (c y))
    (hp : c x = a x) : c (b x) = a (b x) := by
  rw [hc x, hp, ha x]

/-- Fixed-block translations and reversible rounds preserve state distinction.
The hypotheses are separate algebraic properties of the component maps. -/
theorem fixedPrefixBinding {A B : Type} (inject : B → A)
    (next tail : A → A)
    (hi : ∀ {x y}, inject x = inject y → x = y)
    (hn : ∀ {x y}, next x = next y → x = y)
    (ht : ∀ {x y}, tail x = tail y → x = y)
    {m n : B} (h : tail (next (inject m)) = tail (next (inject n))) : m = n :=
  hi (hn (ht h))

/-- Exact scalar arithmetic for the frozen 31-bit field, without an
assumption of invertibility of the wave driving functions. -/
abbrev Cell := Fin 2147483647

def addCell (x y : Cell) : Cell :=
  ⟨(x.val + y.val) % 2147483647, Nat.mod_lt _ (by decide)⟩

def subCell (x y : Cell) : Cell :=
  ⟨(x.val + 2147483647 - y.val) % 2147483647, Nat.mod_lt _ (by decide)⟩

theorem cellCancel (x y : Cell) : subCell (addCell x y) y = x := by
  apply Fin.ext
  have hx := x.isLt
  have hy := y.isLt
  change ((x.val + y.val) % 2147483647 + 2147483647 - y.val) % 2147483647 = x.val
  omega

abbrev Field := Fin 256 → Cell

def addField (x y : Field) : Field := fun i => addCell (x i) (y i)
def subField (x y : Field) : Field := fun i => subCell (x i) (y i)

theorem fieldCancel (x y : Field) : subField (addField x y) y = x := by
  funext i
  exact cellCancel (x i) (y i)

/-- Every two-shear D round is invertible on its 512-cell state regardless
of the choice of deterministic driving maps. -/
theorem dRoundInverse (f g : Field → Field) (s : Field × Field) :
    unShear subField f g (shear addField f g s) = s :=
  inverseShear addField subField fieldCancel f g s

/-- Each packed 24-bit cell is represented injectively in this field. -/
def packCell (x : Fin 16777216) : Cell := ⟨x.val, by have h := x.isLt; omega⟩

theorem rateCellBinding (prior : Cell) {x y : Fin 16777216}
    (h : addCell prior (packCell x) = addCell prior (packCell y)) : x = y := by
  apply Fin.ext
  have hp := prior.isLt
  have hx := x.isLt
  have hy := y.isLt
  have h' := congrArg Fin.val h
  change (prior.val + x.val) % 2147483647 =
    (prior.val + y.val) % 2147483647 at h'
  omega

/-- The 64 packed rate cells bind the entire varying packed block
when the prior wave field and block metadata are fixed. -/
def injectWave (prior : Field) (block : Fin 64 → Fin 16777216) : Field :=
  fun i => if h : i.val < 64 then addCell (prior i) (packCell (block ⟨i.val,h⟩))
    else prior i

theorem injectWaveBinding (prior : Field) {a b : Fin 64 → Fin 16777216}
    (h : injectWave prior a = injectWave prior b) : a = b := by
  funext i
  let j : Fin 256 := ⟨i.val, by have hi := i.isLt; omega⟩
  have hj : j.val < 64 := i.isLt
  have hv := congrFun h j
  simp only [injectWave, dif_pos hj] at hv
  exact rateCellBinding (prior j) hv

/-- Arbitrary sequences of exact D shears with fixed clocks/maps. -/
def runD (drives : List ((Field → Field) × (Field → Field)))
    (s : Field × Field) : Field × Field :=
  match drives with
  | [] => s
  | fg :: rest => runD rest (shear addField fg.1 fg.2 s)

theorem runDInjective (drives : List ((Field → Field) × (Field → Field)))
    {s t : Field × Field} (h : runD drives s = runD drives t) : s = t := by
  induction drives generalizing s t with
  | nil => exact h
  | cons fg rest ih =>
    exact shearInjective addField subField fieldCancel fg.1 fg.2 (ih h)

/-- The accumulator injection may depend on the packed block in any way.
The wave injection alone binds the block after any number of D rounds. -/
theorem packedBlockBinding (prior : Field) (acc : (Fin 64 → Fin 16777216) → Field)
    (drives : List ((Field → Field) × (Field → Field)))
    {a b : Fin 64 → Fin 16777216}
    (h : runD drives (injectWave prior a, acc a) =
      runD drives (injectWave prior b, acc b)) : a = b :=
  injectWaveBinding prior (congrArg Prod.fst (runDInjective drives h))

/-- Atomic abstract replay transition with membership checks on disclosed values.
Only this list-level state machine is proved; SQLite/Python refinement is separate. -/
def consume (spent fresh : List Nat) : Option (List Nat) :=
  if fresh.any (fun x => spent.contains x) then none else some (fresh ++ spent)

theorem noSecondConsumption {spent fresh next later : List Nat}
    {v : Nat} (h : consume spent fresh = some next)
    (hv : v ∈ fresh) (hl : v ∈ later) : consume next later = none := by
  unfold consume at h
  split at h
  · contradiction
  · have hn : next = fresh ++ spent := (Option.some.inj h).symm
    have hm : v ∈ next := by
      rw [hn, List.mem_append]
      exact Or.inl hv
    have ha : later.any (fun x => next.contains x) = true :=
      List.any_eq_true.mpr ⟨v, hl, List.contains_iff_mem.mpr hm⟩
    unfold consume
    rw [if_pos ha]

/-- Digitwise order on equal-length base-4 vectors. -/
inductive DigitLE : List Nat → List Nat → Prop where
  | nil : DigitLE [] []
  | cons {x y : Nat} {xs ys : List Nat} :
      x ≤ y → DigitLE xs ys → DigitLE (x :: xs) (y :: ys)

theorem digitSumLE {a b : List Nat} (h : DigitLE a b) : a.sum ≤ b.sum := by
  induction h with
  | nil => simp
  | cons hxy hrest ih =>
    simp only [List.sum_cons]
    omega

theorem digitSumEq {a b : List Nat} (h : DigitLE a b) (hs : a.sum = b.sum) : a = b := by
  induction h with
  | nil => rfl
  | @cons x y xs ys hxy hrest ih =>
    have hsum := digitSumLE hrest
    simp only [List.sum_cons] at hs
    have heq : x = y := by omega
    have hr : xs.sum = ys.sum := by omega
    rw [heq, ih hr]

/-- Interpret most-significant digit first, as in compact._digits. -/
def base4 : List Nat → Nat
  | [] => 0
  | x :: xs => x * 4 ^ xs.length + base4 xs

theorem digitLengthEq {a b : List Nat} (h : DigitLE a b) : a.length = b.length := by
  induction h with
  | nil => rfl
  | cons _ _ ih => simp [ih]

theorem base4LE {a b : List Nat} (h : DigitLE a b) : base4 a ≤ base4 b := by
  induction h with
  | nil => simp [base4]
  | @cons x y xs ys hxy hrest ih =>
    simp only [base4, digitLengthEq hrest]
    exact Nat.add_le_add (Nat.mul_le_mul_right _ hxy) ih

/-- No distinct digest digit vector with a correct checksum can be
obtained solely by advancing every public chain. This is not a forgery
reduction: digest collisions and chain inversion still matter. -/
theorem wotsChecksumAntichain {a b ca cb : List Nat} (total : Nat)
    (hm : DigitLE a b) (hc : DigitLE ca cb)
    (ha : a.sum + base4 ca = total) (hb : b.sum + base4 cb = total) : a = b := by
  have hs := digitSumLE hm
  have hv := base4LE hc
  exact digitSumEq hm (by omega)

end WaveLockProofs.NativeV4
