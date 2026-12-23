import MxxStd.Examples.RegevPKE.Encryption
import MxxStd.Examples.RegevPKE.Request

/-! # Framed encryption and deterministic decryption -/

namespace SigabaNeo.Examples.RegevPKE.Code
open SigabaNeo.Tape SigabaNeo.Tape.Prog SigabaNeo.Lattices SigabaNeo.Lattices.Algo
open Cslib Cslib.Probability Matrix
open scoped SigabaNeo.Tape.Prog
open Turing

variable {κ m n K L : ℕ} {ρ : List Bool} {s : Mem}

def encPost (m n K : ℕ) : Program :=
  (readFixed 4 8 (m*K) ⨾ prim (.tail 4) ⨾ readFixed 4 9 1) ⨾
    encryptP m n K ⨾ writeFixed 11 6 (n*K+K)

theorem checked_encPost : (encPost m n K).Checked 7 :=
  .seq (.seq (.readFixed ..) (.seq (.prim _) (.readFixed ..)))
    (.seq checked_encryptP (.writeFixed ..))

noncomputable def encLaw (p : Public m n K) (μ : Bool) :=
  (unif (Coins m)).map fun r ↦ encodeTuple [ciphertext (encrypt p μ r)]

theorem law_encPost (L : ℕ) (ρ : List Bool) (A : Mat m n K) (b : Vec m K) (μ : Bool) :
    ((encPost m n K).law (answered L (encRest b μ) ρ (matrix A))).map (fun t ↦ t 6) =
      encLaw (A,b) μ := by
  let s := answered L (encRest b μ) ρ (matrix A)
  let t := Function.update (Function.update s 4 [false]) 8 (vector b)
  let w := Function.update t 9 [μ]
  have hs : Clean s := clean_answered _ _ _ _
  have hw : Clean w := ((hs.update (i := 4) (by decide) _).update (i := 8) (by decide) _).update
    (by decide) _
  have read : (readFixed 4 8 (m*K) ⨾ prim (.tail 4) ⨾ readFixed 4 9 1).law s =
      PMF.pure w := by
    rw [law_seq_pure (law_read_frame (by decide) _ (vector b) (MultiTapeTM.frame [μ])
      (vector_length _) rfl), law_seq_pure (law_prim ..),
      law_read_frame (n := 1) (by decide) _ [μ] [] rfl (by simp [Prim.apply])]
    simp [w,t,Prim.apply,Function.update_comm (by decide : (8 : TapeId) ≠ 4)]
    rfl
  have he : (encryptP m n K).law w = (unif (Coins m)).map fun r ↦
      Function.update w 11 (ciphertext (encrypt (A,b) μ r)) :=
    law_encryptP hw A b μ rfl rfl rfl rfl rfl rfl
  rw [encPost, law_seq_pure read, law_seq, he, PMF.bind_map,
    PMF.map_bind, encLaw]
  change _ = (unif (Coins m)).bind _
  congr 1
  funext r
  rw [Function.comp_apply, law_writeFixed (by decide) _ (by simp), PMF.pure_map,
    Function.comp_apply, encodeTuple_single]
  simp
  rfl

def unpack (κ n K : ℕ) : Program :=
  dropN (2*κ+1) 4 ⨾ readFixed 4 9 (n*K) ⨾ prim (.tail 4) ⨾
    readFixed 4 11 (n*K) ⨾ readFixed 4 12 K

def recover (n K : ℕ) : Program :=
  mulP 10 11 9 1 n 1 K ⨾ zipP true 12 12 10 1 K ⨾ putW 10 (word (quarter K)) ⨾
  zipP false 12 12 10 1 K ⨾ dropN (K-1) 12 ⨾ writeFixed 12 6 1

def decP (κ n K : ℕ) : Program := unpack κ n K ⨾ recover n K

theorem checked_decP : (decP κ n K).Checked 7 :=
  .seq (.seq (.dropN ..) (.seq (.readFixed ..) (.seq (.prim _)
    (.seq (.readFixed ..) (.readFixed ..)))))
    (.seq checked_mulP (.seq (checked_zipP _) (.seq (.putW ..)
      (.seq (checked_zipP _) (.seq (.dropN ..) (.writeFixed ..))))))

theorem deterministic_decP : (decP κ n K).CoinFree :=
  .seq (.seq (coinFree_dropN ..) (.seq (coinFree_readFixed ..) (.seq rfl
    (.seq (coinFree_readFixed ..) (coinFree_readFixed ..)))))
    (.seq det_mulP (.seq (det_zipP _) (.seq (coinFree_putW ..)
      (.seq (det_zipP _) (.seq (coinFree_dropN ..) (coinFree_writeFixed ..))))))

def decInput (κ : ℕ) (x : Vec n K) (c : Cipher n K) :=
  encodeTuple [input κ, vector x, ciphertext c]

private def unpacked (x : Vec n K) (c : Cipher n K) : Mem :=
  Function.update (Function.update (Function.update (inputStore 4 [false]) 9 (vector x))
    11 (vector c.1)) 12 (word c.2)

theorem law_unpack (κ : ℕ) (x : Vec n K) (c : Cipher n K) :
    (unpack κ n K).law (inputStore 4 (decInput κ x c)) = PMF.pure (unpacked x c) := by
  have len : (MultiTapeTM.frame (input κ)).length = 2*κ+1 := by simp [input]
  have cut : (decInput κ x c).drop (2*κ+1) =
      MultiTapeTM.frame (vector x) ++ MultiTapeTM.frame (ciphertext c) := by
    rw [decInput, encodeTuple_cons, List.drop_left' len, encodeTuple_cons, encodeTuple_single]
  rw [unpack, law_seq_pure (law_dropN ..),
    law_seq_pure (law_read_frame (by decide) _ (vector x) (MultiTapeTM.frame (ciphertext c))
      (vector_length _) (by simp [inputStore, cut])), law_seq_pure (law_prim ..),
    law_seq_pure (law_read_payload (by decide) _ (vector c.1) (MultiTapeTM.frame (word c.2))
      (vector_length _) (by simp [Prim.apply, ciphertext, frame_append])),
    law_read_frame (by decide) _ (word c.2) [] (word_length _) (by simp)]
  simp [Prim.apply, inputStore, unpacked, Function.update_comm (by decide : (9 : TapeId) ≠ 4),
    Function.update_comm (by decide : (11 : TapeId) ≠ 4)]

theorem law_recover (hK : 1 ≤ K) (hs : Clean s) (x : Vec n K) (c : Cipher n K)
    (h9 : s 9 = vector x) (h11 : s 11 = vector c.1) (h12 : s 12 = word c.2) (h6 : s 6 = []) :
    ((recover n K).law s).map (fun t ↦ t 6) = PMF.pure (encodeTuple [[decrypt x c]]) := by
  let v := c.2 - x ⬝ᵥ c.1
  let t := Function.update s 10 (word (x ⬝ᵥ c.1))
  let w := Function.update t 12 (word v)
  let z := Function.update w 10 (word (quarter K))
  have tc : Clean t := hs.update (by decide) _
  have zc : Clean z := (tc.update (i := 12) (by decide) _).update (by decide) _
  have hmul : (mulP 10 11 9 1 n 1 K).law s = PMF.pure t := by
    rw [law_mulP hs (by decide) (by decide) (by simp [h11]) (by simp [h9]),h11,h9,inner]
  have hsub : (zipP true 12 12 10 1 K).law t = PMF.pure w := by
    rw [law_zipP true tc (by decide) (by decide) (by simp [t,h12]) (by simp [t])]
    simp [w,t,h12,v,word_sub]
  have hadd : (zipP false 12 12 10 1 K).law z =
      PMF.pure (Function.update z 12 (word (v + quarter K))) := by
    rw [law_zipP false zc (by decide) (by decide) (by simp [z,w]) (by simp [z])]
    simp [z,w,word_add]
  rw [recover, law_seq_pure hmul, law_seq_pure hsub, law_seq_pure (law_putW ..),
    law_seq_pure hadd, law_seq_pure (law_dropN ..), Function.update_self, word_drop hK,
    law_writeFixed (by decide) _ (by simp), PMF.pure_map, encodeTuple_single]
  simp [z,w,t,h6,decrypt,v]

theorem law_decP (hK : 1 ≤ K) (κ : ℕ) (x : Vec n K) (c : Cipher n K) :
    ((decP κ n K).law (inputStore 4 (decInput κ x c))).map (fun t ↦ t 6) =
      PMF.pure (encodeTuple [[decrypt x c]]) := by
  rw [decP, law_seq_pure (law_unpack ..)]
  have hu : Clean (unpacked x c) :=
    (((clean_input _).update (i := 9) (by decide) _).update (i := 11) (by decide) _).update
      (by decide) _
  exact law_recover hK hu x c rfl rfl rfl rfl

end SigabaNeo.Examples.RegevPKE.Code
