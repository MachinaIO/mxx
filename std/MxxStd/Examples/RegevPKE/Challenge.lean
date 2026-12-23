import MxxStd.Examples.RegevPKE.Hash

/-!
# The public-key and challenge routines

Decoding compares the complete input with the four possible encodings.
Only an accepted pair sets the spent flag. The valid branch uses the same
encryption program as the submission, with the expanded matrix from the
state tape.
-/

namespace SigabaNeo.Examples.RegevPKE.Handler
open SigabaNeo.Tape SigabaNeo.Tape.Prog SigabaNeo.Inline SigabaNeo.DSL
open Cslib Cslib.Probability Code ROM CPA
open scoped SigabaNeo.Tape.Prog

variable {κ : ℕ}

def readP (κ : ℕ) : Code.Program :=
  prim (.copy 6 2) ⨾ prim (.tail 6) ⨾ appendP 1 6 (keySize κ) ⨾ wipe

def pairs : List (Bool × Bool) :=
  [(false,false),(false,true),(true,false),(true,true)]

def choices (b : Bool) := pairs.map fun v ↦ (bits v,[CPA.choose b v])
def selectP (b : Bool) : Code.Program := lookupP 0 14 15 9 (choices b) []

def loadP (κ : ℕ) : Code.Program :=
  prim (.tail 2) ⨾ prim (.copy 6 2) ⨾ prim (.cons 2 true) ⨾
  dropN κ 6 ⨾ appendP 8 6 (rows κ*width κ) ⨾ prim (.copy 13 0) ⨾ prim (.clear 0) ⨾
  appendP 0 6 (matrixBits κ)

def replyP (κ : ℕ) : Code.Program :=
  loadP κ ⨾ encryptP (rows κ) (dim κ) (width κ) ⨾
  prim (.copy 1 11) ⨾ prim (.copy 0 13) ⨾ wipe

def challengeP (κ : ℕ) (b : Bool) : Code.Program :=
  ifBit 2 (prim (.copy 0 0)) (selectP b ⨾ ifBlank 9 wipe (replyP κ))

theorem checked_read {d : ℕ} : (readP κ).Checked d :=
  .seq (.prim _) (.seq (.prim _) (.seq (.appendP ..) checked_wipe))

theorem checked_challenge (b : Bool) : (challengeP κ b).Checked 7 := by
  have hs : (selectP b).Checked 7 := .straight (wf_lookupP ..) (loopFree_lookupP ..)
  have hl : (loadP κ).Checked 7 :=
    .seq (.prim _) (.seq (.prim _) (.seq (.prim _) (.seq (.dropN ..)
      (.seq (.appendP ..) (.seq (.prim _) (.seq (.prim _) (.appendP ..)))))))
  have hr : (replyP κ).Checked 7 :=
    .seq hl (.seq checked_encryptP (.seq (.prim _) (.seq (.prim _) checked_wipe)))
  exact .ifBit _ (.prim _) (.seq hs (.ifBlank _ checked_wipe hr))

theorem choices_eq (b : Bool) (x : Bits) :
    lookupV (choices b) [] x = match (fromBits x : Option (Bool × Bool)) with
      | none => []
      | some v => [CPA.choose b v] := by
  cases he : (fromBits x : Option (Bool × Bool)) with
  | none =>
    exact lookupV_none bits _ _ _ _ fun v _ h ↦ by
      have := HasBits.fromBits_eq_some.mpr h
      simp [he] at this
  | some v =>
    have h := HasBits.fromBits_eq_some.mp he
    apply lookupV_det bits (fun v ↦ [CPA.choose b v]) [] x _ pairs
    · intro a _ ha
      rw [HasBits.bits_injective (ha.trans h.symm)]
    · exact ⟨v,by rcases v with ⟨_|_,_|_⟩ <;> simp [pairs],h⟩

private def selected (t : Mem) (w : Bits) : Mem :=
  Function.update (Function.update (Function.update t 9 w) 14 []) 15 []

private theorem law_select (b : Bool) (t : Mem) :
    (selectP b).law t = PMF.pure (selected t (lookupV (choices b) [] (t 0))) := by
  rw [selectP,law_eq_run_of_coinFree _ (coinFree_lookupP ..),
    run_lookupP (by decide) (by decide) (by decide) (by decide) (by decide)]
  rfl

variable (ρ : Seed κ) (p : Pair κ) (x : Bits) (s : Session κ) (b : Bool)

theorem law_read (hs : CPA.Fits s) :
    (readP κ).law (frame x [] (encode ρ p s)) =
      (limited ρ p b (3,x) s).map (result ρ p x) := by
  have hh : (encode ρ p s).tail = pk ρ p ++ (matrix p.1 ++ slots s.cache) := by
    simp [encode,header]
  rw [readP,law_seq_pure (law_prim ..),law_seq_pure (law_prim ..),
    law_seq_pure (law_appendP (by decide) ..),law_wipe]
  simp [frame,layout,Prim.apply,hh,List.take_left' (length_pk ρ p),
    limited,respond,result,truncate_eq hs.1]

set_option maxHeartbeats 600000 in
private theorem law_reply (μ : Bool) :
    (replyP κ).law (selected (frame x [] (encode ρ p s)) [μ]) =
      (unif (Coins (rows κ))).map fun r ↦
        frame x (ciphertext (encrypt p μ r)) (encode ρ p {s with spent := true}) := by
  have ha : (matrix p.1).length = matrixBits κ := matrix_length _
  have hh : (encode ρ p s).tail =
      List.ofFn ρ ++ (vector p.2 ++ (matrix p.1 ++ slots s.cache)) := by
    rw [encode_fields]; rfl
  rw [replyP,law_seq,loadP,law_seq_pure (law_prim ..),law_seq_pure (law_prim ..),
    law_seq_pure (law_prim ..),law_seq_pure (law_dropN ..),
    law_seq_pure (law_appendP (by decide) ..),law_seq_pure (law_prim ..),
    law_seq_pure (law_prim ..),law_appendP (by decide),PMF.pure_bind,law_seq]
  simp [Prim.apply,selected,frame,layout,hh,List.drop_left' (List.length_ofFn (f := ρ)),
    List.take_left' (vector_length p.2),List.drop_left' (vector_length p.2),
    List.take_left' ha,List.drop_left' ha]
  rw [law_encryptP _ p.1 p.2 μ, PMF.bind_map]
  · rw [PMF.map]
    congr 1
    funext r
    simp [law_seq,law_prim,Prim.apply,law_wipe,encode_fields,frame]
  all_goals try simp [layout]
  intro j hj
  simp [layout,Function.update_apply]
  split_ifs <;> first | rfl | omega

theorem law_challenge (hs : CPA.Fits s) :
    (challengeP κ b).law (frame x [] (encode ρ p s)) =
      (limited ρ p b (4,x) s).map (result ρ p x) := by
  have he : ((frame x [] (encode ρ p s)) 2).head? = some s.spent := rfl
  have h0 : (frame x [] (encode ρ p s)) 0 = x := rfl
  rw [challengeP,law_ifBit,he]
  by_cases h : s.spent = true
  · rw [ite_eq_left (by rw [h]),law_prim]
    simp only [Prim.apply,Function.update_eq_self,limited,respond,h]
    cases (fromBits x : Option (Bool × Bool)) <;> simp [result,truncate_eq hs.1]
  · rw [ite_eq_right (by simpa using h),law_seq_pure (law_select ..),h0,choices_eq,law_ifBlank]
    simp only [limited,respond]
    cases (fromBits x : Option (Bool × Bool)) with
    | none =>
      rw [ite_eq_left (by simp [selected]),law_wipe]
      simp [result,selected,frame,layout,truncate_eq hs.1]
    | some v =>
      have ht : truncate {s with spent := true} = {s with spent := true} := truncate_eq hs.1
      rw [ite_eq_right (by simp [selected]),law_reply]
      simp [h,masks,PMF.map_comp,Function.comp_def,ht,result,encrypt]

/-- The dispatcher is specialized to the hidden bit and the index only. -/
def routineP (κ : ℕ) (b : Bool) (o : Fin 5) : Code.Program :=
  match o.val with
  | 1 => hashP κ
  | 3 => readP κ
  | 4 => challengeP κ b
  | _ => prim (.copy 0 0)

theorem checked (o : Fin 5) : (routineP κ b o).Checked 7 := by
  fin_cases o
  · exact .prim _
  · exact checked_hash
  · exact .prim _
  · exact checked_read
  · exact checked_challenge b

theorem law_routine (hs : CPA.Fits s) (hx : x.length ≤ budget κ) (o : Fin 5) :
    (routineP κ b o).law (frame x [] (encode ρ p s)) =
      (limited ρ p b (o,x) s).map (result ρ p x) := by
  fin_cases o
  · simp [routineP,law_prim,Prim.apply,limited,respond,result,truncate_eq hs.1]
  · exact law_hash ρ p x s b hs hx
  · simp [routineP,law_prim,Prim.apply,limited,respond,result,truncate_eq hs.1]
  · exact law_read ρ p x s b hs
  · exact law_challenge ρ p x s b hs

end SigabaNeo.Examples.RegevPKE.Handler
