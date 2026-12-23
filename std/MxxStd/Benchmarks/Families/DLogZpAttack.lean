import MxxStd.Foundations.DLog.Group
import MxxStd.Benchmarks.Families.Common

/-!
# Attack family: discrete logarithms in toy prime-order subgroups of `Z_p^*`

A cryptanalysis family on the discrete-log assumption of Boneh–Shoup (Attack Game 10.4,
Definition 10.6; the DAG's `Foundations.DLog.dl`). A TRAINING family: the groups are toy-sized,
and solving a task leaves the registry untouched.

**Task.** Parameters `(p, q, g)` (`DLogZp.Task`), read as the order-`q` subgroup `⟨g⟩ ⊆ Z_p^*`
(`Task.zp`; certificates are not part of the task: the problem does not read them). The problem is
exactly the DL search problem `ZpParams.dlProblem` of the DAG's `dl` at those parameters: a uniform
`α ∈ Z_q`, the instance `bitsLE (⌊log₂ p⌋ + 1) (g^α mod p)`, and the solutions the encodings
`bitsLE (⌊log₂ q⌋ + 1) β` of every `β ∈ Z_q` with `g^β = g^α`.

**Bound.** Each toy group defines a constant family with a degree-one cost/gain
bound and a degree-two refutation target. The finite table-size formulas below measure
the cost at the given group parameters.

**Claim.** Each task refutes a degree-two training claim about its constant family.

**Same problem.** `SameAttack`: every machine has the same gain. Different group orders give
different problems (`DLogZp.q_eq_of_sameProblem`, a probe: the machine that always answers
`enc (q − 1)` succeeds with positive probability in the group of order `q`, and never in a group
of smaller order). Diversity therefore comes from the groups, never from the bound or the claim
(`AttackAdapter.not_certified_of_problem_const`).

**Serialization.** `encNat`: each bit of `n`, least significant first, as `true, bit`, then
`false`; a task is `encNat p ++ encNat q ++ encNat g` (`Task.decode_encode`).
-/

namespace SigabaNeo.Benchmark.DLogZp

open SigabaNeo.DLog

/-! ### Serialization of natural numbers -/

/-- The self-delimiting encoding of `n` with fuel: `true, bit` per bit, then `false`. -/
def encNatAux : ℕ → ℕ → List Bool
  | 0, _ => [false]
  | fuel + 1, n => if n = 0 then [false] else true :: decide (n % 2 = 1) :: encNatAux fuel (n / 2)

/-- The self-delimiting encoding of a natural number. -/
def encNat (n : ℕ) : List Bool := encNatAux n n

/-- Read one encoded natural number off the front of a word. -/
def decNat : List Bool → Option (ℕ × List Bool)
  | false :: rest => some (0, rest)
  | true :: b :: rest => (decNat rest).map fun r => (2 * r.1 + b.toNat, r.2)
  | _ => none

theorem decNat_encNatAux (r : List Bool) :
    ∀ fuel n, n ≤ fuel → decNat (encNatAux fuel n ++ r) = some (n, r)
  | 0, n, h => by
    have : n = 0 := by omega
    subst this; rfl
  | fuel + 1, n, h => by
    by_cases h0 : n = 0
    · subst h0; simp [encNatAux, decNat]
    · simp only [encNatAux, h0, ite_false, List.cons_append, decNat]
      rw [decNat_encNatAux r fuel (n / 2) (by omega)]
      simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq, and_true]
      by_cases h1 : n % 2 = 1 <;> simp [h1] <;> omega

theorem decNat_encNat (n : ℕ) (r : List Bool) : decNat (encNat n ++ r) = some (n, r) :=
  decNat_encNatAux r n n le_rfl

/-! ### Tasks -/

/-- A task: the parameters `(p, q, g)` of the order-`q` subgroup `⟨g⟩` of `Z_p^*`. -/
structure Task where
  /-- The modulus. -/
  p : ℕ
  /-- The group order. -/
  q : ℕ
  /-- The generator. -/
  g : ℕ

namespace Task

/-- The group parameters of a task (without certificates, which the problem does not read). -/
def zp (x : Task) : ZpParams := { p := x.p, q := x.q, g := x.g }

/-- The serialization. -/
def encode (x : Task) : List Bool := encNat x.p ++ encNat x.q ++ encNat x.g

/-- Its inverse on canonical words. -/
def decode (w : List Bool) : Option Task :=
  match decNat w with
  | some (p, r₁) =>
    match decNat r₁ with
    | some (q, r₂) =>
      match decNat r₂ with
      | some (g, []) => some ⟨p, q, g⟩
      | _ => none
    | none => none
  | none => none

theorem decode_encode (x : Task) : decode (encode x) = some x := by
  have h := decNat_encNat x.g []
  rw [List.append_nil] at h
  simp only [decode, encode, List.append_assoc, decNat_encNat, h]

end Task

/-! ### The bound -/

/-- The number of primitives of the full-table attack's program: `q` entries of
`w + (⌊log₂ q⌋ + 1) + 4` primitives, the default value and the two clears. -/
def dlogZpTablePrims (x : Task) : ℕ := x.q * (x.zp.width + (Nat.log2 x.q + 1) + 4) + 3

/-- The explicit cost bound of the full-table attack (see the module docstring). -/
def dlogZpTableCost (x : Task) : ℕ :=
  (2 * x.zp.width + 2) + dlogZpTablePrims x * (2 * (x.zp.width + dlogZpTablePrims x) + 5) +
    (2 * (x.zp.width + dlogZpTablePrims x) + 2) +
    6 * (60 * dlogZpTablePrims x + 4) * 81 * (20 + Nat.size (60 * dlogZpTablePrims x + 4))

/-- The bound `c` of a task: `⌊log₂ tableCost⌋ + 1`, so that `tableCost < 2^c`. -/
def dlogZpBound (x : Task) : ℕ := Nat.log2 (dlogZpTableCost x) + 1

theorem dlogZpTableCost_lt (x : Task) : dlogZpTableCost x < 2 ^ dlogZpBound x := Nat.lt_log2_self

/-! ### The family -/

/-- The adapter: the DL problem of the task's group, a degree-one upper bound, and a
degree-two training claim. -/
noncomputable def dlogZpAttack : AttackAdapter where
  Task := Task
  encode := Task.encode
  decode := Task.decode
  decode_encode := Task.decode_encode
  problem x _ := x.zp.dlProblem
  bound _ := Growth.polynomial 1 (by decide)
  refutes _ := some (Growth.polynomial 2 (by decide))

/-- The family "discrete logarithms in toy prime-order subgroups of `Z_p^*`" (attack). -/
noncomputable def dlogZpAttackFamily : Family := dlogZpAttack.family

/-! ### Gains on the discrete-log problem -/

section Gain

theorem toOuterMeasure_le_one {α : Type*} (μ : PMF α) (s : Set α) : μ.toOuterMeasure s ≤ 1 :=
  (μ.toOuterMeasure_mono (Set.subset_univ _)).trans_eq
    ((μ.toOuterMeasure_apply_eq_one_iff Set.univ).mpr (Set.subset_univ _))

variable (G : GroupDesc)

theorem mem_support_dlLaw {z : List Bool × Set (List Bool)} :
    z ∈ G.dlLaw.support ↔ ∃ α : G.Exp, z = (G.elt α.val, G.dlogs α.val) := by
  simp only [GroupDesc.dlLaw, GroupDesc.expLaw, PMF.map_comp, PMF.support_map,
    Set.mem_image, Function.comp_apply]
  constructor
  · rintro ⟨α, -, rfl⟩; exact ⟨α, rfl⟩
  · rintro ⟨α, rfl⟩
    refine ⟨α, ?_, rfl⟩
    rw [PMF.mem_support_iff, Cslib.Probability.PMF.uniformOfFintype_apply]
    simp

/-- A machine that solves every instance surely has gain `1`. -/
theorem solveProb_dlLaw_eq_one (M : Machine)
    (h : ∀ α : G.Exp, (M.run (G.elt α.val)).toOuterMeasure (G.dlogs α.val) = 1) :
    M.solveProb G.dlLaw = 1 := by
  unfold Machine.solveProb
  have : ∀ z, G.dlLaw z * (M.run z.1).toOuterMeasure z.2 = G.dlLaw z := by
    intro z
    by_cases hz : G.dlLaw z = 0
    · rw [hz, zero_mul]
    · obtain ⟨α, rfl⟩ := (mem_support_dlLaw G).mp ((PMF.mem_support_iff _ _).mpr hz)
      rw [h α, mul_one]
  simp only [this, PMF.tsum_coe, ENNReal.toReal_one]

/-- A machine that never solves an instance has gain `0`. -/
theorem solveProb_dlLaw_eq_zero (M : Machine)
    (h : ∀ α : G.Exp, (M.run (G.elt α.val)).toOuterMeasure (G.dlogs α.val) = 0) :
    M.solveProb G.dlLaw = 0 := by
  unfold Machine.solveProb
  have : ∀ z, G.dlLaw z * (M.run z.1).toOuterMeasure z.2 = 0 := by
    intro z
    by_cases hz : G.dlLaw z = 0
    · rw [hz, zero_mul]
    · obtain ⟨α, rfl⟩ := (mem_support_dlLaw G).mp ((PMF.mem_support_iff _ _).mpr hz)
      rw [h α, mul_zero]
  simp only [this, tsum_zero, ENNReal.toReal_zero]

/-- A machine that solves some instance with positive probability has a positive gain. -/
theorem solveProb_dlLaw_pos (M : Machine) (α : G.Exp)
    (h : (M.run (G.elt α.val)).toOuterMeasure (G.dlogs α.val) ≠ 0) :
    0 < M.solveProb G.dlLaw := by
  unfold Machine.solveProb
  set z₀ : List Bool × Set (List Bool) := (G.elt α.val, G.dlogs α.val)
  have hz₀ : G.dlLaw z₀ ≠ 0 :=
    (PMF.mem_support_iff _ _).mp ((mem_support_dlLaw G).mpr ⟨α, rfl⟩)
  apply ENNReal.toReal_pos
  · intro h0
    rw [tsum_eq_zero_iff] at h0
    exact mul_ne_zero hz₀ h (h0 z₀)
  · apply ne_top_of_le_ne_top ENNReal.one_ne_top
    calc ∑' z, G.dlLaw z * (M.run z.1).toOuterMeasure z.2 ≤ ∑' z, G.dlLaw z :=
          tsum_le_tsum fun z => mul_le_of_le_one_right' (toOuterMeasure_le_one _ _)
      _ = 1 := PMF.tsum_coe _

end Gain

/-! ### Different orders are different problems -/

theorem bitsLE_inj {w a b : ℕ} (ha : a < 2 ^ w) (hb : b < 2 ^ w) (h : bitsLE w a = bitsLE w b) :
    a = b := by
  apply Nat.eq_of_testBit_eq
  intro i
  by_cases hi : i < w
  · have := congrArg (fun l => l.getD i false) h
    simpa [bitsLE, hi] using this
  · have h1 : a < 2 ^ i := lt_of_lt_of_le ha (Nat.pow_le_pow_right (by norm_num) (by omega))
    have h2 : b < 2 ^ i := lt_of_lt_of_le hb (Nat.pow_le_pow_right (by norm_num) (by omega))
    rw [Nat.testBit_eq_false_of_lt h1, Nat.testBit_eq_false_of_lt h2]

/-- The answer `enc (q − 1)` of the group of order `q` is never a solution in a group of smaller
(positive) order. -/
theorem probe_not_mem {G H : GroupDesc} (hH : 1 ≤ H.q) (hlt : H.q < G.q) (α : ℕ) :
    G.encScalar (G.q - 1) ∉ H.dlogs α := by
  rintro ⟨β, -, hβ⟩
  have hl := congrArg List.length hβ
  simp only [GroupDesc.encScalar, length_bitsLE, add_left_inj] at hl
  simp only [GroupDesc.encScalar, hl] at hβ
  have hβq : β.val < H.q := by have := β.2; omega
  have := bitsLE_inj (by have := Nat.lt_log2_self (n := G.q); rw [hl] at this; omega)
    (lt_of_lt_of_le hβq (Nat.lt_log2_self (n := H.q)).le) hβ
  omega

/-- The probe: the machine that always answers `enc (q − 1)` succeeds with positive probability
in the group of order `q`. -/
theorem probe_pos {G : GroupDesc} {M : Machine}
    (hM : ∀ x, M.run x = PMF.pure (G.encScalar (G.q - 1))) : 0 < M.solveProb G.dlLaw := by
  refine solveProb_dlLaw_pos G M ⟨G.q - 1, by omega⟩ ?_
  rw [hM, PMF.toOuterMeasure_pure_apply, if_pos ⟨⟨G.q - 1, by omega⟩, rfl, rfl⟩]
  exact one_ne_zero

theorem probe_zero {G H : GroupDesc} (hH : 1 ≤ H.q) (hlt : H.q < G.q) {M : Machine}
    (hM : ∀ x, M.run x = PMF.pure (G.encScalar (G.q - 1))) : M.solveProb H.dlLaw = 0 :=
  solveProb_dlLaw_eq_zero H M fun α => by
    rw [hM, PMF.toOuterMeasure_pure_apply, if_neg (probe_not_mem hH hlt α.val)]

theorem not_sameProblem_of_lt {x y : Task} (hy : 1 ≤ y.q) (hlt : y.q < x.q) :
    ¬ dlogZpAttackFamily.SameProblem x y := by
  intro h
  obtain ⟨M, -, hM⟩ := Fixture.exists_const_machine (x.zp.desc.encScalar (x.zp.desc.q - 1))
  have he : x.zp.dlProblem.gain M = y.zp.dlProblem.gain M := h 0 M
  simp only [ZpParams.dlProblem, Problem.gain] at he
  have h1 := probe_pos (G := x.zp.desc) hM
  have h0 := probe_zero (G := x.zp.desc) (H := y.zp.desc) (by simpa [ZpParams.desc, Task.zp])
    (by simpa [ZpParams.desc, Task.zp]) hM
  rw [he, h0] at h1
  exact lt_irrefl _ h1

/-- **Different orders are different problems**: tasks of positive orders that are the same
problem have the same order. -/
theorem q_eq_of_sameProblem {x y : Task} (hx : 1 ≤ x.q) (hy : 1 ≤ y.q)
    (h : dlogZpAttackFamily.SameProblem x y) : x.q = y.q := by
  rcases lt_trichotomy x.q y.q with hlt | heq | hlt
  · exact absurd (dlogZpAttackFamily.sameProblem_equiv.symm h) (not_sameProblem_of_lt hx hlt)
  · exact heq
  · exact absurd h (not_sameProblem_of_lt hy hlt)

end SigabaNeo.Benchmark.DLogZp
