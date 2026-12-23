import MxxStd.Examples.RegevPKE.Scheme
import MxxStd.Encode.Laws
import MxxStd.Lattices.ProgAlgo.MatAdd

/-!
# Fixed-width words at ring degree one

Identify residues with degree-one negacyclic elements. This lets the tape
programs for matrix multiplication and entrywise addition operate on the very
same little-endian words that the random oracle and the samplers produce.
-/

namespace SigabaNeo.Examples.RegevPKE
open SigabaNeo.Lattices Cslib Cslib.Probability Matrix
open SigabaNeo.Encode SigabaNeo.Lattices.Algo

variable {m n K : ℕ}

def scalar (K : ℕ) : Zq K ≃+* Rq 1 K where
  toFun x := Negacyclic.ofCoeffs (fun _ ↦ x)
  invFun y := y.coeffs 0
  left_inv _ := by simp
  right_inv y := by
    ext i
    obtain rfl : i = 0 := Subsingleton.elim _ _
    simp
  map_add' x y := by ext; simp [Negacyclic.coeffs_add]
  map_mul' x y := by
    ext i
    obtain rfl : i = 0 := Subsingleton.elim _ _
    rw [Negacyclic.coeffs_mul]
    simp [negacyclicMul, rotMatrix, mulVec, dotProduct]

def word (x : Zq K) := (zmodEnc K).enc x
def matrix (A : Mat m n K) := matW 1 K m n (A.map (scalar K))
def vector (v : Vec n K) := matrix (Matrix.of fun i (_ : Fin 1) ↦ v i)
def ciphertext (c : Cipher n K) := vector c.1 ++ word c.2
def publicKey (ρ : List Bool) (b : Vec m K) := ρ ++ vector b

@[simp] theorem word_length (x : Zq K) : (word x).length = K := (zmodEnc K).length _
@[simp] theorem matrix_length (A : Mat m n K) : (matrix A).length = m*n*K := by
  simp [matrix, length_matW]
@[simp] theorem vector_length (x : Vec n K) : (vector x).length = n*K := by simp [vector]
@[simp] theorem ciphertext_length (c : Cipher n K) : (ciphertext c).length = n*K+K := by
  simp [ciphertext]

theorem word_scalar (x : Zq K) : (ringEnc 1 K).enc (scalar K x) = word x := by
  rw [ringEnc_enc]
  simp [scalar, concatN, word]

theorem matrix_inj : Function.Injective (matrix (m := m) (n := n) (K := K)) := by
  intro A B h
  ext i j
  have e := congrArg (rget 1 K (i.val*n + j.val)) h
  rw [matrix, matrix, rget_matW' _ i j, rget_matW' _ i j] at e
  exact (scalar K).injective ((ringEnc 1 K).inj e)

theorem vector_inj : Function.Injective (vector (n := n) (K := K)) := by
  intro v w h
  exact funext fun i ↦ congrArg (fun A : Mat n 1 K ↦ A i 0) (matrix_inj h)

/-- A uniform oracle answer is exactly a uniform matrix, with no reduction bias. -/
theorem uniform_matrix (m n K : ℕ) :
    (unif (Mat m n K)).map matrix = BitString.uniformList (m*n*K) := by
  apply uniform_map_enc (⟨matrix, matrix_inj, matrix_length⟩ : FixedEnc (Mat m n K) (m*n*K))
  rw [Fintype.card_congr (Matrix.of (m := Fin m) (n := Fin n) (α := Zq K)).symm]
  simp only [Zq, Fintype.card_fun, ZMod.card, Fintype.card_fin, ← pow_mul]
  congr 1
  ring

theorem uniform_vector (n K : ℕ) :
    (unif (Vec n K)).map vector = BitString.uniformList (n*K) := by
  apply uniform_map_enc (⟨vector, vector_inj, vector_length⟩ : FixedEnc (Vec n K) (n*K))
  rw [Fintype.card_fun, Fintype.card_fin, ZMod.card, ← pow_mul, mul_comm K n]

private theorem flat_eq {α : Type} {v : Fin n → α} {f : α → List Bool} {g : ℕ → List Bool}
    (h : ∀ i : Fin n, f (v i) = g i.val) : (List.ofFn v).flatMap f = concatN n g := by
  induction n with
  | zero => simp [concatN]
  | succ n ih =>
    rw [List.ofFn_succ', List.concat_eq_append, List.flatMap_append,
      ih (fun i ↦ h i.castSucc), List.flatMap_singleton, h, Fin.val_last, concatN]

theorem vector_flat (x : Vec n K) : vector x = (List.ofFn x).flatMap word := by
  simp only [vector, matrix, matW, mul_one]
  symm
  apply flat_eq
  intro i
  simp [i.isLt, word_scalar]

theorem matrix_flat (A : Mat m n K) : matrix A = (List.ofFn A).flatMap vector := by
  rw [matrix, matW, Tape.concatN_mul]
  symm
  apply flat_eq
  intro i
  rw [vector_flat]
  apply flat_eq
  intro j
  have hn : 0 < n := lt_of_le_of_lt (Nat.zero_le _) j.isLt
  have hdiv : (i.val*n+j.val) / n = i.val := by
    rw [add_comm, Nat.add_mul_div_right _ _ hn, Nat.div_eq_of_lt j.isLt, zero_add]
  have hmod : (i.val*n+j.val) % n = j.val := by simp [Nat.add_mod, Nat.mod_eq_of_lt j.isLt]
  rw [dite_eq_left (index_lt i j), Matrix.map_apply, word_scalar]
  exact congrArg word (congrArg₂ (fun a b ↦ A a b) (Fin.ext hdiv.symm) (Fin.ext hmod.symm))

theorem vector_single (x : Zq K) : vector (fun _ : Fin 1 ↦ x) = word x := by
  simp [vector_flat, List.ofFn_succ]

theorem row_word (v : Vec n K) : matrix (Matrix.of fun (_ : Fin 1) i ↦ v i) = vector v := by
  rw [matrix_flat]
  change (List.ofFn (fun _ : Fin 1 ↦ v)).flatMap vector = _
  simp [List.ofFn_succ]

theorem mat_vec (A : Mat m n K) (s : Vec n K) :
    matMulW 1 K m n 1 (matrix A) (vector s) = vector (A *ᵥ s) := by
  unfold vector matrix
  rw [matMulW_enc]
  congr 1
  ext i j
  simp [Matrix.mul_apply, mulVec, dotProduct, map_sum]

theorem vec_mat (x : Vec m K) (A : Mat m n K) :
    matMulW 1 K 1 m n (vector x) (matrix A) = vector (Aᵀ *ᵥ x) := by
  rw [← row_word x, ← row_word (Aᵀ *ᵥ x)]
  unfold matrix
  rw [matMulW_enc]
  congr 1
  ext i j
  simp [Matrix.mul_apply, mulVec, dotProduct, map_sum, mul_comm]

theorem inner (x y : Vec m K) :
    matMulW 1 K 1 m 1 (vector x) (vector y) = word (y ⬝ᵥ x) := by
  rw [← row_word x, mat_vec, dotProduct_comm y]
  exact vector_single (x ⬝ᵥ y)

theorem vec_add (x y : Vec m K) :
    matAddW 1 K m (vector x) (vector y) = vector (x+y) := by
  unfold vector matrix
  conv_lhs => arg 3; rw [← Nat.mul_one m]
  rw [matAddW_enc]
  congr 1

theorem word_add (a b : Zq K) :
    matAddW 1 K 1 (word a) (word b) = word (a+b) := by
  rw [← vector_single a, ← vector_single b, vec_add]
  exact vector_single (a+b)

theorem word_sub (a b : Zq K) :
    matSubW 1 K 1 (word a) (word b) = word (a-b) := by
  rw [← vector_single a, ← vector_single b, ← vector_single (a-b)]
  unfold vector matrix
  rw [matSubW_enc (m := 1) (n := 1)]
  congr 1

theorem word_drop (hK : 1 ≤ K) (x : Zq K) :
    (word x).drop (K-1) = [x.val.testBit (K-1)] := by
  apply List.ext_getElem
  · simp; omega
  · intro i hi hj
    have : i = 0 := by simpa using hj
    subst i
    simp [word, zmodEnc]

end SigabaNeo.Examples.RegevPKE
