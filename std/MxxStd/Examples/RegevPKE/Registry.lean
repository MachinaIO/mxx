import MxxStd.Examples.RegevPKE.Scheme

/-! # The registry's exact distributions and wire format -/

namespace SigabaNeo.Examples.RegevPKE
open SigabaNeo.Lattices Cslib Cslib.Probability Matrix

variable {m n K : ℕ}

def embedVector (n K : ℕ) : Vec n K ≃ (Fin n → Fin 1 → Zq K) where
  toFun x i _ := x i
  invFun s i := s i 0
  left_inv _ := rfl
  right_inv s := by funext i j; rw [Subsingleton.elim j 0]

def embedMatrix (m n K : ℕ) :
    Mat m n K ≃ Matrix (Fin m) (Fin n) (Fin 1 → Zq K) where
  toFun A := Matrix.of fun i j _ ↦ A i j
  invFun A := Matrix.of fun i j ↦ A i j 0
  left_inv _ := rfl
  right_inv A := by ext i j k; rw [Subsingleton.elim k 0]; rfl

def instanceWord (p : Public m n K) :=
  Crypto.ModuleLWE.encodeSample (embedMatrix m n K p.1, embedVector m K p.2)

private theorem one_column (d : ℕ) (χ : PMF (Zq K)) :
    sampleMat χ d 1 = (PMF.pi fun _ : Fin d ↦ χ).map (embedVector d K) := by
  have h := sampleList_pi χ id d
  simp only [id, PMF.map_id] at h
  rw [← h, PMF.map_comp, sampleMat]
  simp only [mul_one]
  congr 1
  funext l
  ext i j
  simp [embedVector, Subsingleton.elim j 0]

private theorem embedded_sample (A : Mat m n K) (s : Vec n K) (e : Vec m K) :
    Crypto.ModuleLWE.sample (embedMatrix m n K A) (embedVector n K s) (embedVector m K e) =
      embedVector m K (A *ᵥ s + e) := by
  funext i j
  obtain rfl : j = 0 := Subsingleton.elim _ _
  change (∑ k : Fin n, negacyclicMul (fun _ : Fin 1 ↦ A i k) (fun _ ↦ s k)) 0 + e i =
    (∑ k : Fin n, A i k * s k) + e i
  rw [Finset.sum_apply]
  simp [negacyclicMul, rotMatrix, mulVec, dotProduct]

private theorem real_encoded (m n K η : ℕ) :
    (Crypto.ModuleLWE.sampleLaw
      (m := m) (d := n) (n := 1) (q := 2^K)
      (sampleMat (unif (Zq K)) n 1)
      (sampleMat (ModuleLWE.coeffLaw (2^K) (.cbd η)) m 1)).map
        Crypto.ModuleLWE.encodeSample = (samples m n K η).map instanceWord := by
  unfold Crypto.ModuleLWE.sampleLaw samples errors unif
  rw [one_column n, one_column m, PMF.pi_uniformOfFintype,
    ← PMF.uniformOfFintype_map_equiv (embedMatrix m n K)]
  simp only [bind, pure, PMF.bind_map, PMF.map_bind, PMF.pure_map, PMF.map_comp,
    Function.comp_def, embedded_sample, instanceWord]
  rw [PMF.bind_comm]
  rfl

/-- Both branches are expressed in terms of the expanded public key. The
simulator receives the actual variable-width LWE encoding. -/
theorem registry_real (κ : ℕ) :
    ModuleLWE.realLaw (parameters κ).toModule =
      (samples (rows κ) (dim κ) (width κ) (noise κ)).map instanceWord := by
  rw [ModuleLWE.realLaw_eq]
  exact real_encoded _ _ _ _

theorem registry_ideal (κ : ℕ) :
    ModuleLWE.idealLaw (parameters κ).toModule =
      (unif (Public (rows κ) (dim κ) (width κ))).map instanceWord := by
  rw [ModuleLWE.idealLaw_eq]
  let e : Public (rows κ) (dim κ) (width κ) ≃ ModuleLWE.Pair (parameters κ).toModule :=
    Equiv.prodCongr (embedMatrix _ _ _) (embedVector _ _)
  rw [← PMF.uniformOfFintype_map_equiv e, PMF.map_comp]
  rfl

end SigabaNeo.Examples.RegevPKE
