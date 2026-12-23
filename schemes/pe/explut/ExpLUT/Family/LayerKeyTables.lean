import ExpLUT.Family.LayerParameters
import Lattices.Algo.RingWords

namespace AdvancedEncryption.ExpLUT.LayerFamily

open SigabaNeo.Lattices.Algo PE.BranchingProgram

variable {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1))

private abbrev lookup := (GrowingBP.program hS F).table

/-- Tape order for the public matrix evaluator. Each transition has a whole dyadic
lookup table of b-bit state values. The last table stores one bit per address. -/
def matrixTableWord : List Bool :=
  let b := address S
  let W := 2^b
  concatN (t*W) (fun k => toBits b (lookup hS F (k/W) (k%W))) ++
    (List.range W).map fun u => decide (lookup hS F t u = 1)

theorem matrixTableWord_length :
    (matrixTableWord hS F).length = t*2^address S*address S + 2^address S := by
  unfold matrixTableWord
  simp [length_concatN (K := address S) (f := fun k => toBits (address S)
    (lookup hS F (k/2^address S) (k%2^address S))) (by simp)]

private theorem block_prefix {k i n : ℕ} (f : ℕ → List Bool) (suffix : List Bool)
    (lengths : ∀ j < n, (f j).length = k) (hi : i < n) :
    block k i (concatN n f ++ suffix) = f i := by
  have hl := length_concatN lengths
  have within := Nat.mul_le_mul_right k (Nat.succ_le_of_lt hi)
  rw [Nat.succ_mul] at within
  rw [block, List.drop_append_of_le_length (by omega), List.take_append_of_le_length
    (by rw [List.length_drop]; omega)]
  exact (block_concatN lengths i).trans (ite_eq_left hi)

theorem matrixTable_transition {i u : ℕ} (hi : i < t) (hu : u < 2^address S) :
    val (((matrixTableWord hS F).drop (address S*(2^address S*i+u))).take (address S)) =
      lookup hS F i u := by
  let W := 2^address S
  have hW : 0 < W := Nat.two_pow_pos _
  have hu' : u < W := hu
  have hj : W*i+u < t*W := by
    have hp := Nat.mul_le_mul_left W (show i+1 ≤ t by omega)
    rw [Nat.mul_add,Nat.mul_one,Nat.mul_comm W t] at hp
    omega
  have bound : lookup hS F i u < S := by
    simp only [lookup,BP.table,GrowingBP.program,dite_eq_left hi]
    exact Fin.isLt _
  have maxState := Nat.le_pow_clog (by decide : 1 < 2) (S*256)
  change S*256 ≤ W at maxState
  change val (((matrixTableWord hS F).drop (_*(W*i+u))).take _) = _
  rw [Nat.mul_comm (address S)]
  change val (block (address S) (W*i+u) (_ ++ _)) = _
  rw [block_prefix _ _ (by simp) hj, val_toBits]
  rw [Nat.mul_add_div hW, Nat.div_eq_of_lt hu', Nat.add_zero, Nat.mul_add_mod_self_left,
    Nat.mod_eq_of_lt hu', Nat.mod_eq_of_lt (show lookup hS F i u < W by omega)]

theorem matrixTable_output (u : ℕ) (hu : u < 2^address S) :
    ((matrixTableWord hS F).drop (address S*2^address S*t)).getD u false =
      decide (lookup hS F t u = 1) := by
  unfold matrixTableWord
  rw [List.drop_left' (by
    rw [length_concatN (K := address S) (by simp)]
    ring)]
  rw [List.getD_eq_getElem _ _ (by simpa using hu)]
  simp

private def tableIndex (z : Fin S) (a : Symbol w8) := S*a.val+z.val

private theorem tableIndex_lt (z : Fin S) (a : Symbol w8) : tableIndex z a < 2^address S := by
  have h := Nat.mul_le_mul_left S (show a.val+1 ≤ 256 from a.isLt)
  rw [Nat.mul_add,Nat.mul_one] at h
  exact (show tableIndex z a < S*256 by unfold tableIndex; omega).trans_le
    (Nat.le_pow_clog (by decide) _)

private theorem lookup_entry (i : ℕ) (z : Fin S) (a : Symbol w8) :
    lookup hS F i (tableIndex z a) =
      if h : i < t then (F.step ⟨i,h⟩ z a).val else if F.out z a then 1 else 0 := by
  have hd : (tableIndex z a)/S = a.val := by
    rw [tableIndex,Nat.mul_add_div hS,Nat.div_eq_of_lt z.isLt,Nat.add_zero]
  have hm : (tableIndex z a)%S = z.val := by
    rw [tableIndex,Nat.mul_add_mod_self_left,Nat.mod_eq_of_lt z.isLt]
  simp only [lookup,BP.table,GrowingBP.program,hm,hd,Nat.mod_eq_of_lt z.isLt,Nat.mod_eq_of_lt a.isLt]

/-- Read the entry for a state and a fresh byte at the representative address.
The remainder makes the decoder total on malformed words. -/
def decodeTableWord (w : List Bool) : Growing.Program S (t+1) where
  step i z a := ⟨val ((w.drop (address S*(2^address S*i.val+tableIndex z a))).take (address S)) % S,
    Nat.mod_lt _ hS⟩
  out z a := (w.drop (address S*2^address S*t)).getD (tableIndex z a) false

theorem decodeTableWord_encode : decodeTableWord (t := t) hS (matrixTableWord hS F) = F := by
  have step : (decodeTableWord hS (matrixTableWord hS F) : Growing.Program S (t+1)).step = F.step := by
    funext i z a
    apply Fin.ext
    change _ % S = _
    rw [matrixTable_transition hS F i.isLt (tableIndex_lt z a), lookup_entry, dite_eq_left i.isLt,
      Nat.mod_eq_of_lt (Fin.isLt _)]
  have out : (decodeTableWord hS (matrixTableWord hS F) : Growing.Program S (t+1)).out = F.out := by
    funext z a
    change ((matrixTableWord hS F).drop _).getD _ false = _
    rw [matrixTable_output hS F _ (tableIndex_lt z a), lookup_entry]
    cases F.out z a <;> simp
  exact congrArg₂ LayeredProgram.mk step out

theorem matrixTableWord_injective : Function.Injective (matrixTableWord (t := t) hS) :=
  fun _ _ eq => (decodeTableWord_encode hS _).symm.trans
    ((congrArg (decodeTableWord (t := t) hS) eq).trans (decodeTableWord_encode hS _))

/-- Re-encoding the decoded program checks all entries, including padded addresses
and any trailing or missing bits. -/
theorem canonical_iff (w : List Bool) :
    matrixTableWord hS (decodeTableWord (t := t) hS w) = w ↔
      ∃ F : Growing.Program S (t+1), matrixTableWord hS F = w := by
  constructor
  · exact fun h => ⟨_,h⟩
  · rintro ⟨F,rfl⟩
    rw [decodeTableWord_encode]

/-- The table word is the problem's canonical word of the program. -/
theorem matrixTableWord_eq : matrixTableWord hS F = Growing.layerTableWord hS F := by
  have e : ∀ i u, lookup hS F i u = Growing.tableEntry hS F i u := by
    intro i u
    simp only [lookup, BP.table, GrowingBP.program, Growing.tableEntry, Nat.mod_mod]
  unfold matrixTableWord Growing.layerTableWord
  simp only [e]
  rfl

end AdvancedEncryption.ExpLUT.LayerFamily
