import MxxStd.Examples.RegevPKE.Parameters
import MxxStd.Lattices.LeftoverHash
import MxxStd.Lattices.Decode
import MxxStd.Lattices.Stat

/-!
# One-bit Regev encryption

A fresh seed names the matrix in the random oracle. The transmitted public key
contains the seed and the noisy product. Here we work with the expanded key.
The same unshifted ciphertext can be used for either message.
-/

namespace SigabaNeo.Examples.RegevPKE
open SigabaNeo.Lattices Cslib Cslib.Probability Matrix

abbrev Zq (K : ℕ) := ZMod (2^K)
abbrev Vec (n K : ℕ) := Fin n → Zq K
abbrev Mat (m n K : ℕ) := Matrix (Fin m) (Fin n) (Zq K)
abbrev Coins (m : ℕ) := Fin m → Bool
abbrev Public (m n K : ℕ) := Mat m n K × Vec m K
abbrev Cipher (n K : ℕ) := Vec n K × Zq K

variable {m n K η : ℕ}

noncomputable abbrev unif (α : Type) [Fintype α] [Nonempty α] := PMF.uniformOfFintype α

noncomputable def errors (m K η : ℕ) : PMF (Vec m K) :=
  PMF.pi fun _ ↦ ModuleLWE.coeffLaw (2^K) (.cbd η)

noncomputable def samples (m n K η : ℕ) : PMF (Public m n K) :=
  (unif (Mat m n K)).bind fun A ↦
    (unif (Vec n K)).bind fun s ↦
      (errors m K η).map fun e ↦ (A, A *ᵥ s + e)

def mask (p : Public m n K) (r : Coins m) : Cipher n K :=
  let x : Vec m K := fun i ↦ bitVal (r i)
  (p.1ᵀ *ᵥ x, p.2 ⬝ᵥ x)

def shift (μ : Bool) (c : Cipher n K) : Cipher n K :=
  (c.1, c.2 + encodeBit (2^K) μ)

def encrypt (p : Public m n K) (μ : Bool) (r : Coins m) :=
  shift μ (mask p r)

/-- Round by adding a quarter of the modulus before reading the most significant bit. -/
def quarter (K : ℕ) : Zq K := ↑(2^K / 4 : ℕ)

def decrypt (s : Vec n K) (c : Cipher n K) : Bool :=
  (c.2 - s ⬝ᵥ c.1 + quarter K).val.testBit (K-1)

theorem uniform_shift (μ : Bool) :
    (unif (Cipher n K)).map (shift μ) = unif (Cipher n K) := by
  let e : Cipher n K ≃ Cipher n K :=
    { toFun := shift μ
      invFun := fun c ↦ (c.1, c.2 - encodeBit (2^K) μ)
      left_inv := by intro c; simp [shift]
      right_inv := by intro c; simp [shift] }
  exact PMF.uniformOfFintype_map_equiv e

private theorem small_sum {e : Vec m K} (he : e ∈ (errors m K η).support) (r : Coins m) :
    ∃ z : ℤ, |z| ≤ (η : ℤ) * m ∧ (z : Zq K) = e ⬝ᵥ fun i ↦ bitVal (r i) := by
  have coeff (i : Fin m) : ∃ z : ℤ, |z| ≤ η ∧ (z : Zq K) = e i := by
    have hi := (PMF.mem_support_pi_iff _ _).mp he i
    simp only [ModuleLWE.coeffLaw, PMF.mem_support_map_iff] at hi
    obtain ⟨⟨a,b⟩, -, h⟩ := hi
    let count (x : Coins η) := (Finset.univ.filter fun j ↦ x j).card
    have le (x : Coins η) : count x ≤ η :=
      (Finset.card_filter_le _ _).trans (by simp)
    refine ⟨(count a : ℤ) - count b, abs_le.mpr ?_, by rw [Int.cast_sub]; exact h⟩
    have := le a
    have := le b
    omega
  choose z hz heq using coeff
  refine ⟨∑ i, if r i then z i else 0, ?_, ?_⟩
  · calc
      _ ≤ ∑ i, |if r i then z i else 0| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _ : Fin m, (η : ℤ) := Finset.sum_le_sum fun i _ ↦ by cases r i <;> simp [hz i]
      _ = _ := by simp [mul_comm]
  · rw [Int.cast_sum]
    apply Finset.sum_congr rfl
    intro i _
    cases h : r i <;> simp [bitVal, heq, h]

theorem round_bit (hK : 2 ≤ K) (μ : Bool) (z : ℤ) (hz : 4 * |z| + 2 < (2 : ℤ)^K) :
    ((encodeBit (2^K) μ + (z : Zq K) + quarter K).val.testBit (K-1)) = μ := by
  have hpow : 2^K = 4 * 2^(K-2) := by rw [show 4 = 2^2 by decide, ← pow_add, Nat.add_sub_of_le hK]
  have hhalf : 2^(K-1) = 2 * 2^(K-2) := by
    rw [← pow_succ', show K-2+1 = K-1 by omega]
  have hz' : 4 * |z| + 2 < ((2^K : ℕ) : ℤ) := by push_cast; exact hz
  have := neg_abs_le z
  have := le_abs_self z
  let t : ℕ := if μ then (2^K)/2 else 0
  have ht : t = 0 ∨ t = (2^K)/2 := by unfold t; split <;> simp
  have hv : ((encodeBit (2^K) μ + (z : Zq K) + quarter K).val : ℤ) =
      (t : ℤ) + z + ↑((2^K : ℕ)/4) := by
    rw [show encodeBit (2^K) μ + (z : Zq K) + quarter K =
          (((t : ℤ) + z + ↑((2^K : ℕ)/4) : ℤ) : Zq K) by
      rw [Int.cast_add, Int.cast_add, Int.cast_natCast, Int.cast_natCast]
      cases μ <;> simp [t, encodeBit, quarter], ZMod.val_intCast, Int.emod_eq_of_lt] <;> omega
  cases μ
  · apply Nat.testBit_lt_two_pow
    simp only [t, Bool.false_eq_true, ↓reduceIte] at hv
    omega
  · apply Nat.testBit_of_two_pow_le_and_two_pow_add_one_gt
    · simp only [t, ↓reduceIte] at hv
      omega
    · rw [Nat.sub_add_cancel (by omega : 1 ≤ K)]
      exact ZMod.val_lt _

/-- Pointwise correctness. There is no exceptional set of oracle answers or coins. -/
theorem decrypt_encrypt (hK : 2 ≤ K) (h : 4 * (η*m) + 2 < 2^K)
    (A : Mat m n K) (s : Vec n K) {e : Vec m K} (he : e ∈ (errors m K η).support)
    (μ : Bool) (r : Coins m) :
    decrypt s (encrypt (A, A *ᵥ s + e) μ r) = μ := by
  obtain ⟨z,hz,hcast⟩ := small_sum he r
  have hi : 4 * ((η : ℤ)*m) + 2 < (2 : ℤ)^K := by exact_mod_cast h
  let x : Vec m K := fun i ↦ bitVal (r i)
  have cancel : (A *ᵥ s) ⬝ᵥ x = s ⬝ᵥ (Aᵀ *ᵥ x) := by
    rw [dotProduct_comm, dotProduct_mulVec, ← mulVec_transpose, dotProduct_comm]
  change ((A *ᵥ s + e) ⬝ᵥ x + encodeBit (2^K) μ - s ⬝ᵥ (Aᵀ *ᵥ x) + quarter K).val.testBit _ = _
  rw [add_dotProduct, cancel, show e ⬝ᵥ x = (z : Zq K) from hcast.symm,
    show s ⬝ᵥ (Aᵀ *ᵥ x) + (z : Zq K) + encodeBit (2^K) μ - s ⬝ᵥ (Aᵀ *ᵥ x) =
      encodeBit (2^K) μ + z by ring]
  exact round_bit hK μ z (by omega)

end SigabaNeo.Examples.RegevPKE
