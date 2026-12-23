import MxxStd.Examples.RegevPKE.Arithmetic

/-!
# The encryption program shared with the reduction

Registers 0, 8 and 9 hold the matrix, the noisy product and the message.
Register 11 receives the ciphertext. The program restores its scratch space.
-/

namespace SigabaNeo.Examples.RegevPKE.Code
open SigabaNeo.Tape SigabaNeo.Tape.Prog SigabaNeo.Lattices SigabaNeo.Lattices.Algo
open Cslib Cslib.Probability Matrix
open scoped SigabaNeo.Tape.Prog

variable {m n K : ℕ} {s : Mem}

def bitWord (K : ℕ) (b : Bool) := word (K := K) (bitVal b)

def chooseShift (K : ℕ) : Program :=
  ifBit 9 (putW 10 (word (encodeBit (2^K) true))) (putW 10 (word (encodeBit (2^K) false)))

def combine (m n K : ℕ) : Program :=
  mulP 11 10 0 1 m n K ⨾ mulP 12 10 8 1 m 1 K ⨾ chooseShift K ⨾
  zipP false 12 12 10 1 K ⨾ prim (.clear 10) ⨾ appendP 11 12 K

def encryptP (m n K : ℕ) : Program :=
  drawMany 10 7 (bitWord K) m ⨾ combine m n K

theorem checked_encryptP : (encryptP m n K).Checked 7 :=
  .seq (.drawMany ..) (.seq checked_mulP (.seq checked_mulP
    (.seq (.ifBit _ (.putW ..) (.putW ..)) (.seq (checked_zipP _)
      (.seq (.prim _) (.appendP ..))))))

theorem size_encryptP : (encryptP m n K).size =
    m*(37+(60*K+36+(60*K+36)+1+36))+36 +
    (60*(K+1+K+1+m+n+1*n*K)+19366+2556 +
    (60*(K+1+K+1+m+1+1*1*K)+19366+2556 +
    ((60*K+36+(60*K+36)+1) + (60*(K+1)+2365+2556 + (36+(96*K+36)))))) := by
  simp only [encryptP, drawMany, drawWord, combine, chooseShift, bitWord, size_mulP, size_zipP,
    size_seq, size_iter, size_ifBit, size_prim, Prim.pad, size_coin, size_appendP, size_putW,
    size_writeTail, word_length]

theorem law_chooseShift (K : ℕ) (μ : Bool) (h : s 9 = [μ]) :
    (chooseShift K).law s = PMF.pure (Function.update s 10 (word (encodeBit (2^K) μ))) := by
  cases μ <;> simp [chooseShift, law_ifBit, h, law_putW]

private theorem combine_result (hs : Clean s) (A : Mat m n K) (b : Vec m K) (μ : Bool)
    (hA : s 0 = matrix A) (hb : s 8 = vector b) (hμ : s 9 = [μ])
    (h10 : s 10 = []) (h12 : s 12 = []) (r : Coins m) :
    (combine m n K).law (Function.update s 10 (vector (binary K r))) =
      PMF.pure (Function.update s 11 (ciphertext (encrypt (A,b) μ r))) := by
  let x := binary K r
  let u := Aᵀ *ᵥ x
  let v := b ⬝ᵥ x
  let a := encodeBit (2^K) μ
  let t := Function.update s 10 (vector x)
  let w := Function.update t 11 (vector u)
  let z := Function.update w 12 (word v)
  let d := Function.update z 10 (word a)
  have tc : Clean t := hs.update (by decide) _
  have wc : Clean w := tc.update (by decide) _
  have dc : Clean d := (wc.update (i := 12) (by decide) _).update (by decide) _
  have uLaw : (mulP 11 10 0 1 m n K).law t = PMF.pure w := by
    rw [law_mulP tc (by decide) (by decide) (by simp [t]) (by simp [t,hA])]
    simp [w,u,t,hA,vec_mat]
  have vLaw : (mulP 12 10 8 1 m 1 K).law w = PMF.pure z := by
    rw [law_mulP wc (by decide) (by decide) (by simp [w,t]) (by simp [w,t,hb])]
    simp [z,v,w,t,hb,inner]
  have aLaw : (chooseShift K).law z = PMF.pure d :=
    law_chooseShift K μ (by simp [z,w,t,hμ])
  have addLaw : (zipP false 12 12 10 1 K).law d =
      PMF.pure (Function.update d 12 (word (v+a))) := by
    rw [law_zipP false dc (by decide) (by decide) (by simp [d,z]) (by simp [d])]
    simp [d,z,word_add]
  rw [combine, law_seq_pure uLaw, law_seq_pure vLaw, law_seq_pure aLaw, law_seq_pure addLaw,
    law_seq_pure (law_prim ..), law_appendP (by decide)]
  have take : (word (v+a)).take K = word (v+a) := List.take_of_length_le (word_length _).le
  have drop : (word (v+a)).drop K = [] := List.drop_eq_nil_of_le (word_length _).le
  simp only [d, z, w, t, Prim.apply]
  simp [take, drop]
  congr 1
  funext i
  by_cases h₁ : i = 10 <;> by_cases h₂ : i = 11 <;> by_cases h₃ : i = 12 <;>
    simp_all only [Function.update_apply, ↓reduceIte]
  all_goals first | rfl | (subst i; simp_all)

theorem law_encryptP (hs : Clean s) (A : Mat m n K) (b : Vec m K) (μ : Bool)
    (hA : s 0 = matrix A) (hb : s 8 = vector b) (hμ : s 9 = [μ])
    (h7 : s 7 = []) (h10 : s 10 = []) (h12 : s 12 = []) :
    (encryptP m n K).law s = (unif (Coins m)).map fun r ↦
      Function.update s 11 (ciphertext (encrypt (A,b) μ r)) := by
  rw [encryptP, law_seq, law_drawMany (by decide) _ _ _ h7]
  change (((Encode.catPow (binaryWord K) m).map _).bind _) = _
  rw [← binary_vector, PMF.map_comp, PMF.bind_map]
  change _ = (unif (Coins m)).bind _
  congr 1
  funext r
  simp only [Function.comp_apply, h10, List.nil_append]
  exact combine_result hs A b μ hA hb hμ h10 h12 r

end SigabaNeo.Examples.RegevPKE.Code
