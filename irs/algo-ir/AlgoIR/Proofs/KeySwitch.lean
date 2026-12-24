import AlgoIR.Algorithms.KeySwitch
import AlgoIR.Eval

/-!
# `KeySwitch` as ordinary arithmetic

`keySwitch_eval` turns the interpreted algorithm into closed formulas over `ℤ`. Correctness
proofs of a scheme and equivalence proofs of implementations start from this statement.
-/

namespace AlgoIR.Algorithms.KeySwitch

open AlgoIR.Comp

/-- Digit `k` in base `B` of `c / D` rounded to the nearest integer, halves up. -/
def digit (B D : ℕ) (c : ℤ) (k : ℕ) : ℤ := (c + D / 2) / D / (B : ℤ) ^ k % B

theorem digit_nonneg {B D : ℕ} (hB : 0 < B) (c : ℤ) (k : ℕ) : 0 ≤ digit B D c k :=
  Int.emod_nonneg _ (by omega)

theorem digit_lt {B D : ℕ} (hB : 0 < B) (c : ℤ) (k : ℕ) : digit B D c k < B :=
  Int.emod_lt_of_pos _ (by omega)

theorem program_names : (program.map Fun.name).Nodup := by decide

theorem decompose_eval {B l D : ℕ} (hB : 0 < B) (hD : 0 < D) {c : ℤ} (h0 : 0 ≤ c)
    (h1 : c < D * B ^ l) :
    program.eval "Decompose" [.int B, .int l, .int D, .int c] =
      ret (.tab l fun k => .int (digit B D c k)) := by
  rw [show program = [] ++ decompose :: [keySwitch] from rfl,
    show "Decompose" = decompose.name from rfl, Program.eval_split _ _ _ (by decide)]
  refine Fun.apply_eq (bindParams_cons ?_ <| bindParams_cons ?_ <| bindParams_cons ?_ <|
    bindParams_cons ?_ rfl) rfl (Stmt.execAll_note.trans <|
      Stmt.execAll_assign (v := .int ((c + D / 2) / D)) ?_ <| Stmt.execAll_note.trans rfl)
    (Expr.eval_family ?_ fun k _ => ?_) (Ty.admit_vec ?_ fun k _ =>
      Ty.admit_zmod (m := B) ?_ (digit_nonneg hB c k) (digit_lt hB c k))
  all_goals eval_simp [h0, h1, hB, hD, digit]

/-- `∑ i < N, ∑ k < ℓ, d i k * x i k` for the digits `d` of the mask `c`. -/
def digitSum (B l D N : ℕ) (c : ℕ → ℤ) (x : ℕ → ℕ → ℤ) : ℤ :=
  ∑ i ∈ Finset.range N, ∑ k ∈ Finset.range l, digit B D (c i) k * x i k

theorem keySwitch_eval {N n B l D q : ℕ} (hB : 0 < B) (hD : 0 < D) (hq : q = D * B ^ l)
    {c : ℕ → ℤ} {A : ℕ → ℕ → ℕ → ℤ} {b : ℕ → ℕ → ℤ} (hc : ∀ i < N + 1, 0 ≤ c i ∧ c i < q)
    (hA : ∀ i < N, ∀ k < l, ∀ j < n, 0 ≤ A i k j ∧ A i k j < q)
    (hb : ∀ i < N, ∀ k < l, 0 ≤ b i k ∧ b i k < q) :
    program.eval "KeySwitch" [.int N, .int n, .int B, .int l, .int D, .int q,
        .tab (N + 1) fun i => .int (c i),
        .tab N fun i => .tab l fun k => .tab n fun j => .int (A i k j),
        .tab N fun i => .tab l fun k => .int (b i k)] =
      ret (.pair (.tab n fun j => .int ((0 - digitSum B l D N c fun i k => A i k j) % q))
        (.int ((c N - digitSum B l D N c b) % q))) := by
  have hq0 : 0 < q := hq ▸ Nat.mul_pos hD (Nat.pow_pos hB)
  have hq' : (0 : ℤ) < q := by exact_mod_cast hq0
  have hqz : (q : ℤ) = D * B ^ l := by exact_mod_cast hq
  have digits : ∀ i < N, Program.eval [decompose] "Decompose"
      [.int B, .int l, .int D, .int (c i)] = ret (.tab l fun k => .int (digit B D (c i) k)) :=
    fun i hi => by
      rw [← Program.eval_append _ [keySwitch] _ (by decide)]
      exact decompose_eval hB hD (hc i (by omega)).1 (hqz ▸ (hc i (by omega)).2)
  rw [show program = [decompose] ++ keySwitch :: [] from rfl,
    show "KeySwitch" = keySwitch.name from rfl, Program.eval_split _ _ _ (by decide)]
  refine Fun.apply_eq (bindParams_cons ?_ <| bindParams_cons ?_ <| bindParams_cons ?_ <|
    bindParams_cons ?_ <| bindParams_cons ?_ <| bindParams_cons ?_ <|
    bindParams_cons (Ty.admit_vec ?_ fun i hi =>
      Ty.admit_zmod (m := q) ?_ (hc i hi).1 (hc i hi).2) <|
    bindParams_cons (Ty.admit_vec ?_ fun i hi => Ty.admit_vec ?_ fun k hk =>
      Ty.admit_vec ?_ fun j hj =>
        Ty.admit_zmod (m := q) ?_ (hA i hi k hk j hj).1 (hA i hi k hk j hj).2) <|
    bindParams_cons (Ty.admit_vec ?_ fun i hi => Ty.admit_vec ?_ fun k hk =>
      Ty.admit_zmod (m := q) ?_ (hb i hi k hk).1 (hb i hi k hk).2) rfl) ?requires
    (Stmt.execAll_note.trans <| Stmt.execAll_assign (v := .tab N fun i => .tab l fun k => .int (digit B D (c i) k))
      (Expr.eval_family ?_ fun i hi => (Expr.eval_call (us := [.int B, .int l, .int D])
        ?_ ?coeff).trans (digits i hi)) <|
    Stmt.execAll_note.trans <|
    Stmt.execAll_assign (v := .tab n fun j => .int (digitSum B l D N c fun i k => A i k j))
      (Expr.eval_family ?_ fun j hj => Expr.eval_sum ?_ fun i hi =>
        Expr.eval_sum ?_ fun k hk => ?maskTerm) <|
    Stmt.execAll_assign (v := .int (digitSum B l D N c b))
      (Expr.eval_sum ?_ fun i hi => Expr.eval_sum ?_ fun k hk => ?bodyTerm) <|
    Stmt.execAll_assign
      (v := .tab n fun j => .int ((0 - digitSum B l D N c fun i k => A i k j) % q))
      (Expr.eval_family ?_ fun j hj => ?mask) <|
    Stmt.execAll_assign (v := .int ((c N - digitSum B l D N c b) % q)) ?body rfl)
    (v := .pair (.tab n fun j => .int ((0 - digitSum B l D N c fun i k => A i k j) % q))
        (.int ((c N - digitSum B l D N c b) % q))) ?ret ?result
  case ret =>
    change (Expr.pair (.var _) (.var _)).eval _ _ = _
    eval_simp []
  case result =>
    change (Ty.pair _ _).admit _ _ _ = _
    rw [Ty.admit]
    rw [Ty.admit_vec ?_ fun j _ => Ty.admit_zmod (m := q) ?_ (Int.emod_nonneg _ hq'.ne')
      (Int.emod_lt_of_pos _ hq'), ret_bind, Ty.admit_zmod (m := q) ?_ (Int.emod_nonneg _ hq'.ne')
      (Int.emod_lt_of_pos _ hq')]
    all_goals eval_simp []
  case requires => eval_simp [checkRequires, keySwitch, hqz, Val.ofBool]
  case coeff => eval_simp [show i < N + 1 by omega]
  case maskTerm => eval_simp [hi, hk, hj]
  case bodyTerm => eval_simp [hi, hk]
  case mask => eval_simp [hj, hq0]
  case body => eval_simp [hq0]
  all_goals eval_simp []

end AlgoIR.Algorithms.KeySwitch
