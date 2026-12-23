import MxxStd.Examples.RegevPKE.Words

/-!
# Sampling binary matrices and centered binomial errors

Use one independent binary row of length `η+η` per error. Multiplying by
the column of signs computes all count differences in a single matrix product.
-/

namespace SigabaNeo.Examples.RegevPKE
open SigabaNeo.Lattices Cslib Cslib.Probability Matrix
open SigabaNeo.Encode
variable {m n K η : ℕ}

def binary (K : ℕ) (r : Coins n) : Vec n K := fun j ↦ bitVal (r j)
def binaryMat (K : ℕ) (D : Fin m → Coins n) : Mat m n K := Matrix.of (binary K ∘ D)
def signs (η K : ℕ) : Vec (η+η) K :=
  Fin.append (fun _ : Fin η ↦ 1) (fun _ : Fin η ↦ -1)

noncomputable def binaryWord (K : ℕ) : PMF (List Bool) :=
  (unif Bool).map fun b ↦ word (K := K) (bitVal b)

theorem binary_vector (n K : ℕ) :
    (unif (Coins n)).map (fun r ↦ vector (binary K r)) = catPow (binaryWord K) n := by
  have h := pi_fin_map_flatMap (unif Bool) (fun b ↦ word (K := K) (bitVal b)) n
  rw [PMF.pi_uniformOfFintype] at h
  rw [binaryWord, ← h]
  congr 1
  funext r
  rw [vector_flat, show binary K r = (fun b ↦ bitVal b) ∘ r from rfl,
    ← List.map_ofFn, List.flatMap_map]

theorem binary_matrix (m n K : ℕ) :
    (unif (Fin m → Coins n)).map (fun D ↦ matrix (binaryMat K D)) =
      catPow (catPow (binaryWord K) n) m := by
  rw [← binary_vector n K, ← pi_fin_map_flatMap, PMF.pi_uniformOfFintype]
  congr 1
  funext D
  rw [matrix_flat]
  change (List.ofFn (binary K ∘ D)).flatMap vector = _
  rw [← List.map_ofFn, List.flatMap_map]

private theorem count_bits (a : Coins η) :
    (∑ i, (bitVal (a i) : Zq K)) = ↑(↑(Finset.univ.filter fun i ↦ a i).card : ℤ) := by
  simp only [bitVal, ← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul, mul_one, Int.cast_natCast]

private theorem error_coord (η K : ℕ) :
    (unif (Coins (η+η))).map (fun r ↦ binary K r ⬝ᵥ signs η K) =
      ModuleLWE.coeffLaw (2^K) (.cbd η) := by
  unfold unif
  rw [← PMF.uniformOfFintype_map_equiv (Fin.appendEquiv η η), PMF.map_comp,
    ModuleLWE.coeffLaw]
  congr 1
  funext ab
  simp only [Function.comp_apply, dotProduct, Fin.sum_univ_add, binary, signs,
    Fin.appendEquiv_apply, Fin.append_left, Fin.append_right, mul_one, mul_neg,
    Finset.sum_neg_distrib, count_bits, sub_eq_add_neg]

theorem errors_eq (m K η : ℕ) :
    errors m K η = (unif (Fin m → Coins (η+η))).map
      (fun D ↦ binaryMat K D *ᵥ signs η K) := by
  unfold errors
  simp_rw [← error_coord]
  rw [PMF.pi_map, PMF.pi_uniformOfFintype]
  rfl

end SigabaNeo.Examples.RegevPKE
