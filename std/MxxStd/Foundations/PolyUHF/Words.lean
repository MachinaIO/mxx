import MxxStd.Foundations.PolyUHF.Hash

/-!
# Executable word operations for the two polynomial hashes

The feedback word has length n. It also serves as the loop counter template.
There are at most n message blocks, and no operation needs to inspect the field at run time.
-/

namespace SigabaNeo.Foundations.PolyUHF.Binary

open OTP PolyHash

def oneWord (n : ℕ) := (List.replicate n false ++ [true]).tail

@[simp] theorem length_oneWord (n : ℕ) : (oneWord n).length = n := by simp [oneWord]

/-- The block added by XOR is exactly the prefix matching the accumulator's width. -/
theorem xorWord_take (a m : List Bool) :
    xorWord a m = xorWord a (m.take a.length) := by
  induction a generalizing m with
  | nil => rfl
  | cons b a ih =>
    cases m with
    | nil => simp
    | cons x xs => simp only [xorWord_cons, List.headD_cons, List.tail_cons, List.length_cons,
        List.take_succ_cons, ih xs]

/-- A complete block, or the identity after the message has been consumed. -/
def blockStep (mask k : List Bool) (r : List Bool × List Bool) : List Bool × List Bool :=
  if r.2 = [] then r
  else (xorWord (mulWord mask r.1 (k.take mask.length)) r.2, r.2.drop mask.length)

def finish (puf : Bool) (mask k t : List Bool) : List Bool :=
  if puf then xorWord (mulWord mask t (k.take mask.length)) (k.drop mask.length) else t

def digest (puf : Bool) (mask k m : List Bool) : List Bool :=
  let t := ((blockStep mask k)^[mask.length] (oneWord mask.length, m)).1
  finish puf mask k t

variable {n : ℕ} [NeZero n]

theorem value_oneWord (n : ℕ) [NeZero n] : value n (oneWord n) = 1 := by
  cases n with
  | zero => exact False.elim (NeZero.ne 0 rfl)
  | succ n => simp [oneWord, List.replicate_succ, value_snoc]

theorem value_block {t m : List Bool} (k : List Bool) (ht : t.length = n) (hm : n ≤ m.length) :
    value n (xorWord (mulWord (feedback n) t (k.take n)) m) =
      value n t * value n (k.take n) + value n (m.take n) := by
  rw [xorWord_take, length_mulWord, length_feedback, value_xor n (by simp [hm]), value_mulWord ht]

/-- Consuming blocks by the mask-driven loop is Horner evaluation, including short messages. -/
theorem blocks_run (k : List Bool) (v : ℕ) (m t : List Bool) (hm : m.length = v * n)
    (ht : t.length = n) (rounds : ℕ) (hv : v ≤ rounds) :
    let out := ((blockStep (feedback n) k)^[rounds] (t, m)).1
    out.length = n ∧ value n out = ((blocks n v m).map (value n)).foldl
      (fun acc b ↦ acc * value n (k.take n) + b) (value n t) := by
  induction v generalizing m t rounds with
  | zero =>
    have : m = [] := List.length_eq_zero_iff.mp (by simpa using hm)
    subst m
    have h : blockStep (feedback n) k (t, []) = (t, []) := by simp [blockStep]
    simpa only [Function.iterate_fixed h, blocks, List.map_nil, List.foldl_nil, and_true] using ht
  | succ v ih =>
    cases rounds with
    | zero => omega
    | succ j =>
      rw [Nat.succ_mul] at hm
      have hn := NeZero.pos n
      have hm' : m ≠ [] := by intro h; subst m; simp at hm; omega
      let t' := xorWord (mulWord (feedback n) t (k.take n)) m
      have h := ih (m.drop n) t' (by rw [List.length_drop]; omega)
        (by simp [t']) j (by omega)
      have he : value n t' = value n t * value n (k.take n) + value n (m.take n) :=
        value_block k ht (by omega)
      rw [he] at h
      simpa only [Function.iterate_succ_apply, blockStep, ite_eq_right hm', length_feedback, blocks,
        List.map_cons, List.foldl_cons, t'] using h

/-- The bit-string computation returns the canonical encoding of the specified field hash. -/
theorem digest_eq (puf : Bool) (k m : List Bool)
    (hk : k.length = if puf then 2 * n else n)
    (v : ℕ) (hv : v ≤ n) (hm : m.length = v * n) :
    digest puf (feedback n) k m = hash puf n k m := by
  obtain ⟨ht, he⟩ := blocks_run k v m (oneWord n) hm (length_oneWord _) n hv
  rw [value_oneWord] at he
  let t := ((blockStep (feedback n) k)^[n] (oneWord n, m)).1
  have hval : value n t = horner (value n (k.take n)) (message n m) := by
    rw [message, hm, Nat.mul_div_cancel _ (NeZero.pos _)]
    exact he
  simp only [digest, length_feedback, finish, hash]
  cases puf
  · simp only [Bool.false_eq_true, ite_false, ← hval]
    exact (encode_value ht).symm
  · have hdrop : (k.drop n).length = n := by simp at hk; rw [List.length_drop]; omega
    simp only [ite_true, ← hval]
    apply value_inj (by simp) (length_encode _)
    rw [value_xor n (by simp [hdrop]), value_mulWord ht, value_encode, mul_comm]

end SigabaNeo.Foundations.PolyUHF.Binary
