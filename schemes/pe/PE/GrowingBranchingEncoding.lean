import PE.BranchingProgram
import Lattices.Algo.RingWords

/-!
# The canonical encoding of growing branching programs

A program at a positive index `t + 1` is written as its transition tables, one per layer `i < t`,
and its output table. A state `z < S` and a byte `a` share the address `S a + z < 2^b` with
`b = ⌈log₂ 256 S⌉`; every address `u < 2^b` has an entry (the state `u mod S` and the byte
`⌊u / S⌋ mod 256` stand for padded addresses):

* for each layer `i < t` and address `u`, the next state in `b` bits (least significant first);
* then, for each address `u`, the output bit.

`decodeLayerTable` reads a program back (`decodeLayerTable_encode`); `Growing.tableWord`
(`PE.GrowingBranchingProgram`) adds the constant bit of the empty index.
-/

namespace AdvancedEncryption.PE.BranchingProgram.Growing

open SigabaNeo.Lattices.Algo

/-- The number of address bits for `S` states: `⌈log₂ 256 S⌉`. -/
def tableAddress (S : ℕ) : ℕ := Nat.clog 2 (S * 256)

section Table

variable {S t : ℕ} (hS : 0 < S) (F : LayeredProgram (Symbol w8) S t)

/-- The entry of layer `i` at the address `u`: the next state at a transition layer `i < t`, the
output bit (`1` for `true`) at `i = t`. -/
def tableEntry (i u : ℕ) : ℕ :=
  let z : Fin S := ⟨u % S, Nat.mod_lt _ hS⟩
  let a : Symbol w8 := ⟨(u / S) % 2 ^ w8.bits, Nat.mod_lt _ (by decide)⟩
  if h : i < t then (F.step ⟨i, h⟩ z a).val else if F.out z a then 1 else 0

/-- The table word of a program at index `t + 1`. -/
def layerTableWord : List Bool :=
  let b := tableAddress S
  let W := 2 ^ b
  concatN (t * W) (fun k => toBits b (tableEntry hS F (k / W) (k % W))) ++
    (List.range W).map fun u => decide (tableEntry hS F t u = 1)

/-- The address of a state and a byte. -/
def tableIndex (z : Fin S) (a : Symbol w8) : ℕ := S * a.val + z.val

theorem tableIndex_lt (z : Fin S) (a : Symbol w8) : tableIndex z a < 2 ^ tableAddress S := by
  have h := Nat.mul_le_mul_left S (show a.val + 1 ≤ 256 from a.isLt)
  rw [Nat.mul_add, Nat.mul_one] at h
  exact (show tableIndex z a < S * 256 by unfold tableIndex; omega).trans_le
    (Nat.le_pow_clog (by decide) _)

theorem tableEntry_index (i : ℕ) (z : Fin S) (a : Symbol w8) :
    tableEntry hS F i (tableIndex z a) =
      if h : i < t then (F.step ⟨i, h⟩ z a).val else if F.out z a then 1 else 0 := by
  have hd : (tableIndex z a) / S = a.val := by
    rw [tableIndex, Nat.mul_add_div hS, Nat.div_eq_of_lt z.isLt, Nat.add_zero]
  have hm : (tableIndex z a) % S = z.val := by
    rw [tableIndex, Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt z.isLt]
  have ha : a.val % 2 ^ w8.bits = a.val := Nat.mod_eq_of_lt a.isLt
  simp only [tableEntry, hm, hd, ha]

theorem layerTableWord_length :
    (layerTableWord hS F).length = t * 2 ^ tableAddress S * tableAddress S + 2 ^ tableAddress S := by
  unfold layerTableWord
  simp [length_concatN (K := tableAddress S) (f := fun k => toBits (tableAddress S)
    (tableEntry hS F (k / 2 ^ tableAddress S) (k % 2 ^ tableAddress S))) (by simp)]

private theorem block_prefix {k i n : ℕ} (f : ℕ → List Bool) (suffix : List Bool)
    (lengths : ∀ j < n, (f j).length = k) (hi : i < n) :
    block k i (concatN n f ++ suffix) = f i := by
  have hl := length_concatN lengths
  have within := Nat.mul_le_mul_right k (Nat.succ_le_of_lt hi)
  rw [Nat.succ_mul] at within
  rw [block, List.drop_append_of_le_length (by omega), List.take_append_of_le_length
    (by rw [List.length_drop]; omega)]
  exact (block_concatN lengths i).trans (ite_eq_left hi)

theorem layerTable_transition {i u : ℕ} (hi : i < t) (hu : u < 2 ^ tableAddress S) :
    val (((layerTableWord hS F).drop (tableAddress S * (2 ^ tableAddress S * i + u))).take
      (tableAddress S)) = tableEntry hS F i u := by
  let W := 2 ^ tableAddress S
  have hW : 0 < W := Nat.two_pow_pos _
  have hu' : u < W := hu
  have hj : W * i + u < t * W := by
    have hp := Nat.mul_le_mul_left W (show i + 1 ≤ t by omega)
    rw [Nat.mul_add, Nat.mul_one, Nat.mul_comm W t] at hp
    omega
  have bound : tableEntry hS F i u < S := by
    simp only [tableEntry, dite_eq_left hi]
    exact Fin.isLt _
  have maxState := Nat.le_pow_clog (by decide : 1 < 2) (S * 256)
  change S * 256 ≤ W at maxState
  change val (((layerTableWord hS F).drop (_ * (W * i + u))).take _) = _
  rw [Nat.mul_comm (tableAddress S)]
  change val (block (tableAddress S) (W * i + u) (_ ++ _)) = _
  rw [block_prefix _ _ (by simp) hj, val_toBits]
  rw [Nat.mul_add_div hW, Nat.div_eq_of_lt hu', Nat.add_zero, Nat.mul_add_mod_self_left,
    Nat.mod_eq_of_lt hu', Nat.mod_eq_of_lt (show tableEntry hS F i u < W by omega)]

theorem layerTable_output (u : ℕ) (hu : u < 2 ^ tableAddress S) :
    ((layerTableWord hS F).drop (tableAddress S * 2 ^ tableAddress S * t)).getD u false =
      decide (tableEntry hS F t u = 1) := by
  unfold layerTableWord
  rw [List.drop_left' (by
    rw [length_concatN (K := tableAddress S) (by simp)]
    ring)]
  rw [List.getD_eq_getElem _ _ (by simpa using hu)]
  simp

end Table

/-- Read a program at index `t + 1` back from a word: the entry for each state and byte at its
address (total on malformed words). -/
def decodeLayerTable {S : ℕ} (hS : 0 < S) (t : ℕ) (w : List Bool) :
    LayeredProgram (Symbol w8) S t where
  step i z a := ⟨val ((w.drop (tableAddress S * (2 ^ tableAddress S * i.val + tableIndex z a))).take
    (tableAddress S)) % S, Nat.mod_lt _ hS⟩
  out z a := (w.drop (tableAddress S * 2 ^ tableAddress S * t)).getD (tableIndex z a) false

theorem decodeLayerTable_encode {S t : ℕ} (hS : 0 < S) (F : LayeredProgram (Symbol w8) S t) :
    decodeLayerTable hS t (layerTableWord hS F) = F := by
  have step : (decodeLayerTable hS t (layerTableWord hS F)).step = F.step := by
    funext i z a
    apply Fin.ext
    change _ % S = _
    rw [layerTable_transition hS F i.isLt (tableIndex_lt z a), tableEntry_index,
      dite_eq_left i.isLt, Nat.mod_eq_of_lt (Fin.isLt _)]
  have out : (decodeLayerTable hS t (layerTableWord hS F)).out = F.out := by
    funext z a
    change ((layerTableWord hS F).drop _).getD _ false = _
    rw [layerTable_output hS F _ (tableIndex_lt z a), tableEntry_index]
    cases F.out z a <;> simp
  exact congrArg₂ LayeredProgram.mk step out

end AdvancedEncryption.PE.BranchingProgram.Growing
