import MxxStd.Machines.ExecutionWords
import MxxStd.Foundations.MerklePuzzle.MachineSpec
import MxxStd.Machines.OracleQuery
import MxxStd.Machines.Prog.FrameSelect
import MxxStd.Machines.Prog.LeadingDegree

/-!
# The machine of Alice₂ in the Merkle-puzzle protocol

`alice₂Machine κ : Machine 2` is the closed tape program `pickP`
(`SigabaNeoStd.Machines.Prog.FrameSelect`) compiled with `FramedKit.machineC` and the clock
`alice₂Clock κ = 200000 (alice₂InLen κ + 1)³`, lifted to the two channels of the submission with
`Machine.liftOps`. On `encodeTuple [pw κ, st, m₂]` it outputs `encodeTuple [[]]` if `m₂ = []`, and
`encodeTuple [es[i]]` if `st = encodeTuple es` and `m₂ = true :: Nat.bits i`. The program does not
depend on `κ`; only the clock does.

## Main results

* `alice₂Machine_realizes`: the third conjunct of `MachineSpec.HasLaws`: on
  `encodeTuple [pw κ, if κ < N₀ then [] else state xs, if κ < N₀ then [] else msg₂ r]` the machine
  realizes `pure (alice₂ κ xs r)`, against every stateful oracle, for every `xs` and `r`.
* `alice₂Machine_deterministic`: the machine ignores its coin (Alice₂ is not randomized in
  `KeyAgreement.sig`).
* `alice₂Machine_executionCost`: its cost, whatever the queries are charged (it makes none):
  `alice₂Clock κ + descA₂`, with `descA₂` a constant.
* `alice₂_tightCost`: the cost is `Θ̃(κ³)`: `TightCost` at the degree `3`.

**Input length.** `alice₂InLen κ = 8 κ s + 4 κ + 2 s + 5` with `s = Nat.size κ` bounds the input (a
point `x ≤ κ²` has at most `2 s` bits; `length_input_le`).
-/

namespace SigabaNeo.MerklePuzzle.MachineSpec

open Cslib SigabaNeo SigabaNeo.Tape Filter

/-! ### Input lengths -/

/-- The input length bound at index `κ`. -/
def alice₂InLen (κ : ℕ) : ℕ := 8 * κ * Nat.size κ + 4 * κ + 2 * Nat.size κ + 5

theorem length_encodeTuple_le_of_forall (B : ℕ) :
    ∀ l : List (List Bool), (∀ u ∈ l, u.length ≤ B) →
      (encodeTuple l).length ≤ l.length * (2 * B + 1)
  | [], _ => by simp [encodeTuple]
  | u :: l, h => by
    rw [Prog.encodeTuple_cons, List.length_append, Prog.length_frame, List.length_cons]
    have h1 := h u (by simp)
    have h2 := length_encodeTuple_le_of_forall B l (fun v hv => h v (by simp [hv]))
    nlinarith

theorem length_encodePoint_le {κ : ℕ} (x : Point κ) : (encodePoint x).length ≤ 2 * Nat.size κ := by
  show (Nat.bits x.val).length ≤ _
  rw [Nat.size_eq_bits_len, Nat.size_le]
  have hx : x.val ≤ κ ^ 2 := Nat.lt_succ_iff.mp x.isLt
  have hκ : κ < 2 ^ Nat.size κ := Nat.lt_size_self κ
  calc x.val ≤ κ ^ 2 := hx
    _ < (2 ^ Nat.size κ) ^ 2 := Nat.pow_lt_pow_left hκ (by norm_num)
    _ = 2 ^ (2 * Nat.size κ) := by rw [← pow_mul, mul_comm]

theorem length_state_le {κ : ℕ} (xs : Points κ) :
    (state xs).length ≤ κ * (2 * (2 * Nat.size κ) + 1) := by
  have h := length_encodeTuple_le_of_forall (2 * Nat.size κ) (List.ofFn fun i => encodePoint (xs i))
    (fun u hu => by
      obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hu
      exact length_encodePoint_le (xs i))
  simpa [state] using h

theorem length_msg₂_le {κ : ℕ} (r : Option (Fin κ × Fin κ)) :
    (msg₂ r).length ≤ Nat.size κ + 1 := by
  rcases r with _ | ⟨i, j⟩
  · simp [msg₂]
  · show (Nat.bits i.val).length + 1 ≤ _
    rw [Nat.size_eq_bits_len]
    exact Nat.add_le_add_right (Nat.size_le_size i.isLt.le) 1

theorem length_input_le (κ : ℕ) (xs : Points κ) (r : Option (Fin κ × Fin κ)) :
    (encodeTuple [pw κ, if κ < N₀ then [] else state xs, if κ < N₀ then [] else msg₂ r]).length ≤
      alice₂InLen κ := by
  have hs : (if κ < N₀ then [] else state xs).length ≤ κ * (2 * (2 * Nat.size κ) + 1) := by
    split_ifs
    · simp
    · exact length_state_le xs
  have hm : (if κ < N₀ then [] else msg₂ r).length ≤ Nat.size κ + 1 := by
    split_ifs
    · simp
    · exact length_msg₂_le r
  simp only [Prog.encodeTuple_cons, Prog.encodeTuple_nil, List.length_append, Prog.length_frame,
    List.length_nil, pw, List.length_replicate, alice₂InLen]
  nlinarith

/-! ### The machine -/

/-- The clock of Alice₂ at index `κ`. -/
def alice₂Clock (κ : ℕ) : ℕ := 200000 * (alice₂InLen κ + 1) ^ 3

/-- The closed machine of Alice₂: `pickP` with the clock `alice₂Clock κ`, input on tape `0`, output on
tape `1`. -/
noncomputable def alice₂Base (κ : ℕ) : Machine :=
  FramedKit.machineC (.prog Prog.pickP) 0 1 (alice₂Clock κ)

/-- **The machine of Alice₂**: `alice₂Base κ` with the two channels of the submission, which it
never uses. -/
noncomputable def alice₂Machine (κ : ℕ) : Machine 2 := (alice₂Base κ).liftOps 2

theorem alice₂_totalTime_le_clock (κ : ℕ) :
    XProg.totalTimeT (.prog Prog.pickP) 0 1 (alice₂InLen κ) ≤ alice₂Clock κ :=
  (FramedKit.totalTimeT_le (FramedKit.xubp_prog (Prog.ubp_pickP (alice₂InLen κ))) 0 1).trans
    (Prog.pickT_total_le _)

/-- The output of the closed machine on an input at most `alice₂InLen κ` long: the word on tape `1`
after `pickP`. -/
theorem alice₂Base_run (κ : ℕ) (x : List Bool) (hx : x.length ≤ alice₂InLen κ) :
    (alice₂Base κ).run x = PMF.pure (Prog.run Prog.pickP (inputStore 0 x) 1) := by
  rw [alice₂Base, FramedKit.run_machineC (.prog Prog.pickP) Prog.pickP_wf 0 1 (alice₂_totalTime_le_clock κ) x hx,
    FramedKit.law_eq_run_flat_of_coinFree (.prog Prog.pickP) Prog.pickP_coinFree, PMF.pure_map]
  rfl

/-- The output word of `pickP` on the honest input is `alice₂ κ xs r`. -/
theorem pickP_alice₂ (κ : ℕ) (xs : Points κ) (r : Option (Fin κ × Fin κ)) :
    Prog.run Prog.pickP (inputStore 0
      (encodeTuple [pw κ, if κ < N₀ then [] else state xs, if κ < N₀ then [] else msg₂ r])) 1 =
      alice₂ κ xs r := by
  by_cases hκ : κ < N₀
  · simp only [hκ, ↓reduceIte, alice₂]
    exact Prog.run_pickP_none _ _
  · simp only [hκ, ↓reduceIte, alice₂]
    rcases r with _ | ⟨i, j⟩
    · exact Prog.run_pickP_none _ _
    · have h := Prog.run_pickP_some (pw κ) (List.ofFn fun i => encodePoint (xs i)) i.val
        (by simp) (by simp [pw, i.isLt.le])
      simp only [List.getElem_ofFn] at h
      exact h

/-- **The law of Alice₂** (the third conjunct of `HasLaws`). -/
theorem alice₂Machine_realizes (κ : ℕ) (xs : Points κ) (r : Option (Fin κ × Fin κ)) :
    Realizes (alice₂Machine κ)
      (encodeTuple [pw κ, if κ < N₀ then [] else state xs, if κ < N₀ then [] else msg₂ r])
      (pure (alice₂ κ xs r)) := by
  intro σ oracle s
  rw [alice₂Machine, Machine.runWith_liftOps, alice₂Base_run κ _ (length_input_le κ xs r),
    pickP_alice₂, PMF.pure_map, ProbOracleComp.runWith_pure]

/-- Alice₂ ignores its coin. -/
theorem alice₂Machine_deterministic (κ : ℕ) : (alice₂Machine κ).Deterministic :=
  Machine.deterministic_liftOps _ 2
    (FramedKit.deterministic_machineC (.prog Prog.pickP) Prog.pickP_coinFree 0 1 _)

/-! ### The cost -/

/-- The number of states of Alice₂'s machine (independent of the clock). -/
noncomputable def statesA₂ : ℕ := (FramedKit.machineC (.prog Prog.pickP) 0 1 0).states

/-- The description length of Alice₂'s machine with two channels (independent of `κ`). -/
noncomputable def descA₂ : ℕ :=
  6 * statesA₂ * 3 ^ 11 * 3 ^ 2 * Machine.entryBits 11 statesA₂ 2

theorem executionCost_machineC_pickP (T : ℕ) (c : Fin 2 × List Bool → ℕ) :
    ((FramedKit.machineC (.prog Prog.pickP) 0 1 T).liftOps 2).executionCost c = T + descA₂ := by
  rw [(Trace.full_machineC _ _ _ _).liftCost]
  rfl

/-- **The cost of Alice₂**, whatever the queries are charged: `alice₂Clock κ + descA₂`. -/
theorem alice₂Machine_executionCost (κ : ℕ) (c : Fin 2 × List Bool → ℕ) :
    (alice₂Machine κ).executionCost c = alice₂Clock κ + descA₂ :=
  executionCost_machineC_pickP (alice₂Clock κ) c

theorem alice₂Clock_add_le (κ : ℕ) :
    alice₂Clock κ + descA₂ ≤ 200000 * 20 ^ 3 * ((κ + 1) * (Nat.size κ + 1) *
      ((κ + 1) * (Nat.size κ + 1)) * ((κ + 1) * (Nat.size κ + 1))) + descA₂ := by
  have hi : alice₂InLen κ + 1 ≤ 20 * ((κ + 1) * (Nat.size κ + 1)) := by
    simp only [alice₂InLen]; nlinarith
  have h3 := Nat.pow_le_pow_left hi 3
  have e : (20 * ((κ + 1) * (Nat.size κ + 1))) ^ 3 = 20 ^ 3 * ((κ + 1) * (Nat.size κ + 1) *
      ((κ + 1) * (Nat.size κ + 1)) * ((κ + 1) * (Nat.size κ + 1))) := by ring
  rw [e] at h3
  unfold alice₂Clock
  rw [Nat.mul_assoc]
  exact Nat.add_le_add_right (Nat.mul_le_mul_left _ h3) _

theorem leadingDegree_alice₂Clock : LeadingDegree (fun κ => alice₂Clock κ + descA₂) 3 := by
  have hid : LeadingDegree (fun κ => κ + 1) 1 :=
    LeadingDegree.of_polyCost ⟨1, fun n => by simp⟩
  have hsz : LeadingDegree (fun κ => Nat.size κ + 1) 0 :=
    (LeadingDegree.size.add (LeadingDegree.of_polyCost (PolyCost.const 1))).mono fun _ => le_rfl
  have hb : LeadingDegree (fun κ => (κ + 1) * (Nat.size κ + 1)) (1 + 0) := hid.mul hsz
  have hb3 : LeadingDegree (fun κ => (κ + 1) * (Nat.size κ + 1) *
      ((κ + 1) * (Nat.size κ + 1)) * ((κ + 1) * (Nat.size κ + 1))) (1 + 0 + (1 + 0) + (1 + 0)) :=
    (hb.mul hb).mul hb
  have hc : LeadingDegree (fun _ => 200000 * 20 ^ 3) 0 :=
    LeadingDegree.of_polyCost (PolyCost.const _)
  have hd : LeadingDegree (fun _ => descA₂) 0 := LeadingDegree.of_polyCost (PolyCost.const _)
  have h := (hc.mul hb3).add hd
  have e : max (0 + (1 + 0 + (1 + 0) + (1 + 0))) 0 = 3 := rfl
  rw [e] at h
  exact h.mono alice₂Clock_add_le

/-- **Alice₂ costs `Θ̃(κ³)`.** -/
theorem alice₂_tightCost (c : ℕ → Fin 2 × List Bool → ℕ) :
    TightCost (fun κ => (alice₂Machine κ).executionCost (c κ)) (.polynomial 3 (by norm_num)) := by
  simp only [alice₂Machine_executionCost]
  refine TightCost.of_polynomial (a := 3) (by norm_num) ?_ 1 ?_
  · exact_mod_cast leadingDegree_alice₂Clock.costLe (by norm_num)
  · refine Eventually.of_forall fun κ => ?_
    have h : κ ^ 3 ≤ alice₂Clock κ + descA₂ := by
      have : κ ≤ alice₂InLen κ + 1 := by simp only [alice₂InLen]; omega
      have := Nat.pow_le_pow_left this 3
      simp only [alice₂Clock]; omega
    norm_num only [Rat.cast_ofNat, one_mul]
    exact_mod_cast h

end SigabaNeo.MerklePuzzle.MachineSpec
