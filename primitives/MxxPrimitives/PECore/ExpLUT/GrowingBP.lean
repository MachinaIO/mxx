import MxxPrimitives.PECore.GrowingBranchingProgram
import MxxPrimitives.PECore.ExpLUT.Eval

namespace AdvancedEncryption.ExpLUT.GrowingBP
open AdvancedEncryption.PE.BranchingProgram

variable {S t : ℕ} (hS : 0 < S) (F : LayeredProgram (Symbol w8) S t)

/-- Lift the typed read-once tables into ExpLUT's natural-number lookup interface. -/
def program : BP (Fin (t+1)) where
  T := t+1
  w := S
  nsym := 256
  read i := ⟨i % (t+1), Nat.mod_lt _ (by omega)⟩
  step i z a :=
    let state : Fin S := ⟨z % S, Nat.mod_lt _ hS⟩
    let byte : Symbol w8 := ⟨a % (2 ^ w8.bits), Nat.mod_lt _ (by decide)⟩
    if hi : i < t then (F.step ⟨i, hi⟩ state byte).val else if F.out state byte then 1 else 0

theorem wellFormed {W : ℕ} (capacity : S * 256 ≤ W) : (program hS F).WF W where
  T_pos := Nat.succ_pos _
  w_pos := hS
  le_W := capacity
  step_lt i z a hi _ _ := by
    have h : i < t := by change i+1 < t+1 at hi; omega
    simp only [program, dite_eq_left h]
    exact Fin.isLt _

/-- A dyadic table sized from the state count suffices at every positive layer count. -/
theorem wellFormed_dyadic :
    (program hS F).WF (2 ^ Nat.clog 2 (S * 256)) :=
  wellFormed hS F (Nat.le_pow_clog (by decide) _)

private def runPrefix (x : Growing.Attribute (t+1)) (i : ℕ) (hi : i ≤ t) : Fin S :=
  Fin.foldl i (fun z j => F.step (j.castLE hi) z (x ⟨j.val, by omega⟩)) ⟨0, hS⟩

private theorem state_prefix (x : Growing.Attribute (t+1)) (i : ℕ) (hi : i ≤ t) :
    (program hS F).state (fun j => (x j).val) i = (runPrefix hS F x i hi).val := by
  induction i with
  | zero => rfl
  | succ i ih =>
    have h : i < t := by omega
    have prev := ih (by omega)
    unfold runPrefix
    rw [Fin.foldl_succ_last]
    simp only [BP.state, program, dite_eq_left h] at *
    rw [prev]
    simp only [Nat.mod_eq_of_lt (Fin.isLt _), Nat.mod_eq_of_lt (show i < t+1 by omega)]
    rfl

theorem state_lt (x : Growing.Attribute (t+1)) (i : ℕ) (hi : i ≤ t) :
    (program hS F).state (fun j => (x j).val) i < S :=
  (state_prefix hS F x i hi).symm ▸ (runPrefix hS F x i hi).isLt

theorem output_at_last (x : Growing.Attribute (t+1)) :
    F.out ⟨(program hS F).state (fun j => (x j).val) t,state_lt hS F x t le_rfl⟩ (x (Fin.last t)) =
      Growing.output hS (t+1) F x := by
  simp only [state_prefix hS F x t le_rfl]
  rfl

theorem eval (x : Growing.Attribute (t+1)) :
    (program hS F).eval (fun j => (x j).val) =
      if Growing.output hS (t+1) F x then 1 else 0 := by
  change (program hS F).step t ((program hS F).state _ t) _ = _
  rw [state_prefix hS F x t le_rfl]
  simp only [program, dite_eq_right (Nat.lt_irrefl t), Nat.mod_eq_of_lt (Fin.isLt _),
    Nat.mod_eq_of_lt (Nat.lt_succ_self t)]
  rfl

end AdvancedEncryption.ExpLUT.GrowingBP
