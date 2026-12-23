import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyTables
import SigabaNeoStd.Lattices.ProgAlgo.MatAdd

namespace AdvancedEncryption.ExpLUT.LayerFamily.TableFormat
open SigabaNeo.Lattices.Algo PE.BranchingProgram
variable {S : ℕ}

abbrev Transition (S : ℕ) := Fin S → Symbol w8 → Fin S
abbrev Output (S : ℕ) := Fin S → Symbol w8 → Bool

private def state (hS : 0 < S) (j : ℕ) : Fin S := ⟨j%S,Nat.mod_lt _ hS⟩
private def byte (S j : ℕ) : Symbol w8 := ⟨(j/S)%(2^w8.bits),Nat.mod_lt _ (by decide)⟩

def transitionWord (hS : 0 < S) (f : Transition S) :=
  concatN (2^address S) fun j => toBits (address S) (f (state hS j) (byte S j)).val

def outputWord (hS : 0 < S) (f : Output S) :=
  (List.range (2^address S)).map fun j => f (state hS j) (byte S j)

theorem transition_length (hS : 0 < S) (f : Transition S) :
    (transitionWord hS f).length = 2^address S*address S := length_concatN (by simp)

private theorem concat_eq_rows (n : ℕ) (f : ℕ → List Bool) :
    concatN n f = (List.ofFn fun i : Fin n => f i.val).flatten := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [concatN,ih,List.ofFn_succ',List.concat_eq_append,List.flatten_append]
    simp

/-- The complete encoding consists of independently chosen transition rows and one output row. -/
theorem encode_rows (hS : 0 < S) {t : ℕ} (F : Growing.Program S (t+1)) :
    matrixTableWord hS F =
      (List.ofFn F.step).flatMap (transitionWord hS) ++ outputWord hS F.out := by
  unfold matrixTableWord
  apply congrArg₂ List.append
  · rw [SigabaNeo.Tape.concatN_mul,concat_eq_rows]
    rw [List.flatMap_def,List.map_ofFn]
    apply congrArg List.flatten
    congr 1
    funext i
    apply concatN_congr
    intro j hj
    let W := 2^address S
    have pos : 0 < W := Nat.two_pow_pos _
    have div : (i.val*W+j)/W = i.val := by rw [Nat.mul_comm i.val W,Nat.mul_add_div pos,Nat.div_eq_of_lt hj,Nat.add_zero]
    have mod : (i.val*W+j)%W = j := by rw [Nat.mul_comm i.val W,Nat.mul_add_mod_self_left,Nat.mod_eq_of_lt hj]
    simp only [W] at div mod
    simp only [div,mod,BP.table,GrowingBP.program,dite_eq_left i.isLt,
      state,byte,Nat.mod_mod] <;> rfl
  · apply List.map_congr_left
    intro j _
    simp only [BP.table,GrowingBP.program,lt_irrefl,dite_false,state,byte,Nat.mod_mod]
    split <;> simp_all

/-- Recognizer for a whole query word. Each membership test ranges over one fixed-size
row independent of the layer count. The last comparison checks the complete remaining suffix. -/
noncomputable def valid (hS : 0 < S) : ℕ → List Bool → Bool
  | 0,w => by classical exact decide (∃ f, outputWord hS f = w)
  | t+1,w => by
    classical
    let k := 2^address S*address S
    exact decide (∃ f, transitionWord hS f = w.take k) && valid hS t (w.drop k)

private theorem valid_rows (hS : 0 < S) (t : ℕ) (w : List Bool) :
    valid hS t w = true ↔ ∃ rows : List (Transition S), rows.length = t ∧
      ∃ o, w = rows.flatMap (transitionWord hS) ++ outputWord hS o := by
  classical
  induction t generalizing w with
  | zero =>
    simp only [valid,decide_eq_true_eq,List.length_eq_zero_iff]
    constructor
    · rintro ⟨o,rfl⟩; exact ⟨[],rfl,o,rfl⟩
    · rintro ⟨_,rfl,o,rfl⟩; exact ⟨o,rfl⟩
  | succ t ih =>
    let k := 2^address S*address S
    rw [valid,Bool.and_eq_true,decide_eq_true_eq,ih]
    constructor
    · rintro ⟨⟨f,hf⟩,rows,hl,o,hr⟩
      refine ⟨f::rows,by simp [hl],o,?_⟩
      rw [List.flatMap_cons,List.append_assoc,←hr,hf,List.take_append_drop]
    · rintro ⟨rows,hl,o,rfl⟩
      cases rows with
      | nil => simp at hl
      | cons f rows =>
        simp only [List.length_cons,Nat.succ.injEq] at hl
        simp only [List.flatMap_cons,List.append_assoc,←transition_length hS f,
          List.take_left,List.drop_left]
        exact ⟨⟨f,rfl⟩,rows,hl,o,rfl⟩

theorem valid_iff (hS : 0 < S) (t : ℕ) (w : List Bool) :
    valid hS t w = true ↔ ∃ F : Growing.Program S (t+1), matrixTableWord hS F = w := by
  rw [valid_rows]
  constructor
  · rintro ⟨rows,rfl,o,rfl⟩
    let F : Growing.Program S (rows.length+1) := ⟨rows.get,o⟩
    exact ⟨F,by rw [encode_rows]; simp [F,List.ofFn_get]⟩
  · rintro ⟨F,rfl⟩
    exact ⟨List.ofFn F.step,List.length_ofFn,F.out,encode_rows hS F⟩

end AdvancedEncryption.ExpLUT.LayerFamily.TableFormat
