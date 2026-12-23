import MxxStd.Examples.RegevPKE.Request
import MxxStd.Examples.RegevPKE.Encryption

/-! # Key generation after the matrix query -/

namespace SigabaNeo.Examples.RegevPKE.Code
open SigabaNeo.Tape SigabaNeo.Tape.Prog SigabaNeo.Lattices SigabaNeo.Lattices.Algo
open Cslib Cslib.Probability Matrix
open scoped SigabaNeo.Tape.Prog

variable {m n K η κ L : ℕ} {s : Mem} {ρ : List Bool}

def sampleError (m K η : ℕ) : Program :=
  iter 10 (drawMany 10 7 (bitWord K) (η+η)) m ⨾
  putW 11 (vector (signs η K)) ⨾ mulP 10 10 11 m (η+η) 1 K

def keyOutput (κ m n K : ℕ) : Program :=
  mulP 8 0 9 m n 1 K ⨾ zipP false 8 8 10 m K ⨾ appendP 3 8 (m*K) ⨾
  writeFixed 3 6 (κ+m*K) ⨾ writeFixed 9 6 (n*K)

def keyPost (κ m n K η : ℕ) : Program :=
  drawMany 9 7 (fun b ↦ [b]) (n*K) ⨾ sampleError m K η ⨾ keyOutput κ m n K

theorem checked_keyPost : (keyPost κ m n K η).Checked 7 :=
  .seq (.drawMany ..)
    (.seq (.seq (.iter _ (.drawMany ..) _) (.seq (.putW ..) checked_mulP))
      (.seq checked_mulP (.seq (checked_zipP _)
        (.seq (.appendP ..) (.seq (.writeFixed ..) (.writeFixed ..))))))

private theorem law_errorProduct (hs : Clean s) (D : Fin m → Coins (η+η)) (K : ℕ) :
    (putW 11 (vector (signs η K)) ⨾ mulP 10 10 11 m (η+η) 1 K).law
        (Function.update s 10 (matrix (binaryMat K D))) =
      PMF.pure (Function.update (Function.update s 11 (vector (signs η K))) 10
        (vector (binaryMat K D *ᵥ signs η K))) := by
  rw [law_seq_pure (law_putW ..)]
  rw [law_mulP ((hs.update (by decide) _).update (by decide) _) (by decide) (by decide)
    (by simp) (by simp)]
  simp [mat_vec, Function.update_comm (by decide : (10 : TapeId) ≠ 11)]

theorem law_sampleError (hs : Clean s) (h7 : s 7 = []) (h10 : s 10 = []) (m K η : ℕ) :
    (sampleError m K η).law s = (errors m K η).map fun e ↦
      Function.update (Function.update s 11 (vector (signs η K))) 10 (vector e) := by
  rw [sampleError, law_seq,
    law_repeat_append (by decide) (fun t ht ↦ law_drawMany (by decide) _ _ t ht) _ _ h7]
  change (((Encode.catPow (Encode.catPow (binaryWord K) (η+η)) m).map _).bind _) = _
  rw [← binary_matrix, PMF.map_comp, PMF.bind_map, errors_eq, PMF.map_comp]
  change _ = (unif (Fin m → Coins (η+η))).bind _
  congr 1
  funext D
  simp only [Function.comp_apply, h10, List.nil_append]
  exact law_errorProduct hs D K

def keys (ρ : List Bool) (b : Vec m K) (x : Vec n K) :=
  encodeTuple [publicKey ρ b, vector x]

theorem law_keyOutput (hs : Clean s) (hρ : ρ.length = κ)
    (A : Mat m n K) (x : Vec n K) (e : Vec m K)
    (h0 : s 0 = matrix A) (h3 : s 3 = ρ) (h6 : s 6 = [])
    (h9 : s 9 = vector x) (h10 : s 10 = vector e) :
    ((keyOutput κ m n K).law s).map (fun t ↦ t 6) =
      PMF.pure (keys ρ (A *ᵥ x + e) x) := by
  let t := Function.update s 8 (vector (A *ᵥ x))
  have hmul : (mulP 8 0 9 m n 1 K).law s = PMF.pure t := by
    rw [law_mulP hs (by decide) (by decide) (by simp [h0]) (by simp [h9])]
    rw [h0, h9, mat_vec]
  let b := A *ᵥ x + e
  have hadd : (zipP false 8 8 10 m K).law t = PMF.pure (Function.update s 8 (vector b)) := by
    rw [law_zipP false (hs.update (by decide) _) (by decide) (by decide)
      (by simp) (by simp [h10])]
    simp [h10,vec_add,b]
  rw [keyOutput, law_seq_pure hmul, law_seq_pure hadd, law_seq_pure (law_appendP (by decide) ..)]
  have tk : (vector b).take (m*K) = vector b := List.take_of_length_le (vector_length _).le
  have dr : (vector b).drop (m*K) = [] := List.drop_eq_nil_of_le (vector_length _).le
  simp only [Function.update_self, tk, dr]
  rw [law_seq_pure (law_writeFixed (by decide) _ (by simp [h3,hρ])),
    law_writeFixed (by decide) _ (by simp [h9]), PMF.pure_map]
  simp [keys, publicKey, encodeTuple_cons, encodeTuple_nil, h3, h6, h9, b]

noncomputable def keyLaw (ρ : List Bool) (A : Mat m n K) (η : ℕ) :=
  (unif (Vec n K)).bind fun x ↦
    (errors m K η).map fun e ↦ keys ρ (A *ᵥ x + e) x

theorem law_keyPost (x : List Bool) (hρ : ρ.length = κ) (A : Mat m n K) (η : ℕ) :
    ((keyPost κ m n K η).law (answered L x ρ (matrix A))).map (fun t ↦ t 6) =
      keyLaw ρ A η := by
  let s := answered L x ρ (matrix A)
  have hs : Clean s := clean_answered _ _ _ _
  rw [keyPost, law_seq, law_fairBits (by decide) _ _ (by rfl), ← uniform_vector,
    PMF.map_comp, PMF.bind_map, PMF.map_bind, keyLaw]
  congr 1
  funext u
  change ((sampleError m K η ⨾ keyOutput κ m n K).law
    (Function.update s 9 (vector u))).map _ = _
  rw [law_seq, law_sampleError (hs.update (by decide) _) rfl rfl, PMF.bind_map, PMF.map_bind]
  change _ = (errors m K η).bind _
  congr 1
  funext e
  exact law_keyOutput (((hs.update (i := 9) (by decide) _).update
    (i := 11) (by decide) _).update (i := 10) (by decide) _) hρ A u e rfl rfl rfl rfl rfl

end SigabaNeo.Examples.RegevPKE.Code
