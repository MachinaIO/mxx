import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fintype.Prod
import Mathlib.SetTheory.Cardinal.Finite
import Mathlib.Data.Fintype.CardEmbedding
import Mathlib.Algebra.Order.Ring.Pow
import Mathlib.Tactic.Ring

/-! A counting bound for recovering a hidden point under domain relabeling. -/

namespace SigabaNeo.MerklePuzzle

open Finset

/-- A run lists at most b distinct candidates, including the final guess. Swapping the
hidden point with a fresh point produces a run that still visits the old point up to the
first query whose answer can change. Counting the two classes of swaps bounds the number
of successful worlds. -/
theorem count_hits {W X : Type} [Fintype W] [Fintype X] [DecidableEq X]
    (key : W → X) (seen : W → Finset X) (swap : W → X → W) (b : ℕ)
    (size : ∀ w, (seen w).card ≤ b)
    (key_swap : ∀ w z, key (swap w z) = z)
    (undo : ∀ w z, swap (swap w z) (key w) = w)
    (visit : ∀ w z, key w ∈ seen w → z ∉ seen w → key w ∈ seen (swap w z)) :
    (univ.filter (fun w => key w ∈ seen w)).card * Fintype.card X ≤
      2 * b * Fintype.card W := by
  classical
  let good := univ.filter (fun w => key w ∈ seen w)
  let visits := (univ : Finset W).sigma seen
  let send (p : W × X) : Bool × (Σ _ : W, X) :=
    if p.2 ∈ seen p.1 then (false, ⟨p.1, p.2⟩)
    else (true, ⟨swap p.1 p.2, key p.1⟩)
  let recover (p : Bool × (Σ _ : W, X)) : W × X :=
    if p.1 then (swap p.2.1 p.2.2, key p.2.1) else (p.2.1, p.2.2)
  have recover_send (p : W × X) : recover (send p) = p := by
    rcases p with ⟨w,z⟩
    by_cases hz : z ∈ seen w <;> simp [recover, send, hz, undo, key_swap]
  have inj : Function.Injective send := fun _ _ h =>
    (recover_send _).symm.trans ((congrArg recover h).trans (recover_send _))
  have count := card_le_card_of_injOn (s := good ×ˢ univ) (t := univ ×ˢ visits) send
    (by
      rintro ⟨w,z⟩ hp
      have hw : key w ∈ seen w := by simpa [good] using hp
      by_cases hz : z ∈ seen w
      · simp [send, visits, hz]
      · simp [send, visits, hz, visit w z hw hz]) inj.injOn
  have total : visits.card ≤ Fintype.card W * b := by
    simpa [visits] using (sum_le_sum (s := (univ : Finset W))
      (g := fun _ => b) (fun w _ => size w))
  simp only [card_product, card_univ, Fintype.card_bool] at count
  exact count.trans (by nlinarith)



private theorem injective_deficit (m k : ℕ) (hk : k ≤ m) :
    2*m^k ≤ 2*m.descFactorial k + k*(k-1)*m^(k-1) := by
  induction k with
  | zero => simp
  | succ k ih =>
    rcases k with _ | k
    · simp [Nat.descFactorial_succ]
    · specialize ih (by omega)
      have h := Nat.mul_le_mul_right m ih
      have h1 := Nat.mul_le_mul_left (2*(k+1)) (Nat.descFactorial_le_pow m (k+1))
      have h2 : (m-(k+1))+(k+1) = m := Nat.sub_add_cancel (by omega)
      have h3 := congrArg (· * m.descFactorial (k+1)) h2
      simp only [Nat.add_sub_cancel] at ih h ⊢
      rw [Nat.descFactorial_succ m (k+1),pow_succ m (k+1)]
      simp only [pow_succ m k] at *
      nlinarith only [h,h1,h3]

theorem many_injective (m k : ℕ) (hk : k^2 ≤ m) : m^k ≤ 2*m.descFactorial k := by
  cases k with
  | zero => simp
  | succ k =>
    have h := injective_deficit m (k+1) (by nlinarith)
    have h1 := Nat.mul_le_mul_right (m^k) (show (k+1)*k ≤ m by nlinarith)
    simp only [Nat.add_sub_cancel, pow_succ m k] at h ⊢
    nlinarith only [h,h1]

theorem many_matches (n : ℕ) (hn : 0 < n) :
    let m := n^2+1
    m^n ≤ 2*(m^n-(m-n)^n) := by
  dsimp
  let m := n^2+1
  change m^n ≤ 2*(m^n-(m-n)^n)
  have hn' : n ≤ m := by dsimp [m]; nlinarith
  have hsum : m-n+n = m := Nat.sub_add_cancel hn'
  have h := pow_add_mul_le_add_pow (a := m-n) (b := n) (Nat.zero_le _) (Nat.zero_le _) n
  rw [hsum] at h
  have hN : m-n ≤ n*n := by dsimp [m]; rw [pow_two]; omega
  obtain ⟨k,rfl⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt hn)
  simp only [Nat.cast_id, Nat.succ_sub_one] at h
  have hle := Nat.mul_le_mul_right ((m-(k+1))^k) hN
  rw [pow_succ (m-(k+1)) k] at h ⊢
  have hw := Nat.pow_le_pow_left (Nat.sub_le m (k+1)) (k+1)
  rw [pow_succ (m-(k+1)) k] at hw
  let z := m - (k+1)
  change z^k*z + (k+1)*z^k*(k+1) ≤ m^(k+1) at h
  have hh : z^k*z ≤ (k+1)*z^k*(k+1) := by
    calc z^k*z = z*z^k := Nat.mul_comm _ _
         _ ≤ ((k+1)*(k+1))*z^k := hle
         _ = _ := by ring
  change m^(k+1) ≤ 2*(m^(k+1)-z^k*z)
  omega


open Fintype Function
theorem injective_card {α β : Type} [Fintype α] [Fintype β] :
    Nat.card {f : α → β // Injective f} = (Fintype.card β).descFactorial (Fintype.card α) := by
  classical
  let e : {f : α → β // Injective f} ≃ (α ↪ β) :=
    ⟨fun f => ⟨f.1,f.2⟩,fun f => ⟨f,f.injective⟩,fun _ => rfl,fun _ => rfl⟩
  rw [Nat.card_congr e,Nat.card_eq_fintype_card,Fintype.card_embedding_eq]

theorem matching_card {α β : Type} [Fintype α] [Fintype β] (f : α → β) (hf : Injective f) :
    Nat.card {g : α → β // ∃ i j, f i = g j} =
      Fintype.card β ^ Fintype.card α - (Fintype.card β - Fintype.card α)^Fintype.card α := by
  classical
  let hit (g : α → β) := ∃ i j, f i = g j
  let e : {g // ¬hit g} ≃ (α → {x : β // x ∉ Set.range f}) :=
    ⟨fun g j => ⟨g.1 j, fun ⟨i,hi⟩ => g.2 ⟨i,j,hi⟩⟩,
     fun h => ⟨fun j => (h j).1,fun ⟨i,j,he⟩ => (h j).2 ⟨i,he⟩⟩,fun _ => rfl,fun _ => rfl⟩
  have hc := Fintype.card_congr e
  have hr : Fintype.card (Set.range f) = Fintype.card α := Fintype.card_congr (Equiv.ofInjective f hf).symm
  have hcomp := Fintype.card_subtype_compl (α := β) (fun x => x ∈ Set.range f)
  rw [Fintype.card_fun, hcomp, hr] at hc
  change Nat.card {g // hit g} = _
  rw [Nat.card_eq_fintype_card]
  have hsum := Fintype.card_subtype_compl (α := α → β) hit
  have hle := Fintype.card_subtype_le hit
  rw [hc,Fintype.card_fun] at hsum
  rw [Fintype.card_fun] at hle
  omega

end SigabaNeo.MerklePuzzle
