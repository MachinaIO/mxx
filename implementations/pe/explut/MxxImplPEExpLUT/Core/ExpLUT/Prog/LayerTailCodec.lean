import MxxImplPEExpLUT.Core.ExpLUT.Prog.LayerInputCodec

/-! # All four encryption-tail phases composed on the actual tape store -/

namespace AdvancedEncryption.ExpLUT.Prog.EncW.Layer

open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices SigabaNeo.Lattices.Algo
  SigabaNeo.Lattices.Algo.NegaG SigabaNeo.Tape SigabaNeo.Tape.Prog Matrix
open PE.BranchingProgram

variable {layers : ℕ} (D : Dims) (states : ℕ)

/-- The final two row programs produce the exact `c0` and `cm` ciphertext fields in order. -/
theorem run_lastRows_ciphertext (S : Store 104) (h : TailOK D.K D.N S)
    (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (layers+1))) (x : Growing.Attribute (layers+1)) (μ : Bool)
    (r : EncCoins (setting D) (Wb D) (Jh D) (Fin (layers+1)))
    (hs : S 1 = wd D r.s) (h1 : S 16 = wd D 1) (hμ : S 15 = [μ])
    (hzero : S 37 = List.replicate (D.N * D.K) false)
    (hA : S 11 = (matE D (Fin 2) (Col D.K)).enc mpk.A0)
    (he : S 12 = (vecE D (Col D.K)).enc r.e0)
    (hd : S 13 = (vecE D (Fin 2)).enc mpk.d) (hem : S 14 = wd D r.em) :
    ((Prog.seq c0P cmP).run S) 0 =
      ((((S 0 ++ (vecE D (Col D.K)).enc
        (encrypt (helperMap D) states (half D) mpk (fun i => (x i).val) (msgR D μ) r).c0).drop
          ((D.K + D.K) * (D.N * D.K))) ++ wd D
        (encrypt (helperMap D) states (half D) mpk (fun i => (x i).val) (msgR D μ) r).cm).drop (D.N * D.K)) := by
  let T := c0Store D.N D.K S
  have ht : c0P.run S = T := run_c0P D.K_pos h
  have hT : TailOK D.K D.N T := by
    apply h.of_agree
    · intro i hi; fin_cases i <;> simp [T, c0Store, h.hs] at hi ⊢
    · intro i hi; fin_cases i <;> simp [T, c0Store] at hi ⊢
  have hfirst := run_c0P_scheme D S h mpk.A0 r.e0 r.s [] [] hs h1
    (by simpa using hA) (by simpa using he)
  rw [ht] at hfirst
  have hlast := run_cmP_scheme D T hT μ mpk.d r.s r.em [] []
    (by simpa [T, c0Store] using hs) (by simpa [T, c0Store] using hμ)
    (by simpa [T, c0Store] using h1) (by simpa [T, c0Store] using hzero)
    (by simpa [T, c0Store] using hd) (by simpa [T, c0Store] using hem)
  rw [Prog.run_seq, ht, hlast, hfirst]
  rfl

/-- Data and semantic templates at the entrance to the encryption tail. -/
structure TailInput (S : Store 104) (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (layers+1))) (x : Growing.Attribute (layers+1)) (μ : Bool)
    (r : EncCoins (setting D) (Wb D) (Jh D) (Fin (layers+1))) : Prop where
  secret : S 1 = wd D r.s
  one : S 16 = wd D 1
  message : S 15 = [μ]
  zero : S 37 = List.replicate (D.N * D.K) false
  rotation : ∀ i < 8, τT S i = 2 * D.N - states * 2 ^ (7 - i)
  entries : (S 34).length = D.K + D.K + (D.K + D.K)
  positions : (S 35).length = layers+1
  xBot : S 2 = Growing.encAttribute (layers+1) x
  xDig : S 3 = Growing.encAttribute (layers+1) x
  aBot : S 4 = (FixedEnc.fun (α := (Fin (layers+1))) (vecE D (Col D.K))).enc mpk.a
  aDig : S 5 = (FixedEnc.fun (α := (Fin (layers+1))) (vecE D (Col D.K))).enc mpk.a
  aCopy : S 6 = (FixedEnc.fun (α := (Fin (layers+1))) (vecE D (Col D.K))).enc mpk.a
  eBot : S 7 = (FixedEnc.fun (α := (Fin (layers+1))) (vecE D (Col D.K))).enc r.ein
  eDig : S 8 = (FixedEnc.fun (α := (Fin (layers+1))) (vecE D (Col D.K))).enc r.ein
  matrices : S 9 = (FixedEnc.fun (α := (Fin (layers+1)))
    (FixedEnc.fun (α := Dig D.K) (matE D (Fin 2) (Col D.K)))).enc mpk.Ain
  errors : S 10 = (FixedEnc.fun (α := (Fin (layers+1)))
    (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))).enc r.edin
  initialMatrix : S 11 = (matE D (Fin 2) (Col D.K)).enc mpk.A0
  initialError : S 12 = (vecE D (Col D.K)).enc r.e0
  messageVector : S 13 = (vecE D (Fin 2)).enc mpk.d
  messageError : S 14 = wd D r.em

/-- Four ciphertext fields shifted into the existing fixed-size output register. -/
noncomputable def tailOutput (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin (layers+1))) (out : List Bool) : List Bool :=
  let b := (out ++ (FixedEnc.fun (α := (Fin (layers+1))) (vecE D (Col D.K))).enc ct.cinBot).drop
    ((layers+1) * ((D.K + D.K) * (D.N * D.K)))
  let c := (b ++ (FixedEnc.fun (α := (Fin (layers+1)))
    (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))).enc ct.cin).drop
      ((layers+1) * ((D.K + D.K + (D.K + D.K)) * (D.K * ((D.K + D.K) * (D.N * D.K)))))
  let z := (c ++ (vecE D (Col D.K)).enc ct.c0).drop ((D.K + D.K) * (D.N * D.K))
  (z ++ wd D ct.cm).drop (D.N * D.K)

/-- Consuming bottom-row streams leaves all rotation templates unchanged. -/
theorem τT_cbG (S : Store 104) (v : List Bool × List Bool × List Bool × List Bool) :
    τT (cbG S v) = τT S := by
  have hf : ∀ j : Fin 74, 6 ≤ j.val → j.val < 14 → (cbG S v) (tCb1 j) = S (tCb1 j) := by
    intro j hj hj'
    obtain ⟨x, a, e, o⟩ := v
    fin_cases j <;> simp [cbG, tCb1] at hj hj' ⊢
  funext i
  simp only [τT, τOf, Function.comp]
  rw [hf _ (by simp) (by simp; omega)]

set_option maxRecDepth 100000 in
set_option maxHeartbeats 8000000 in
/-- The entire actual encryption tail writes the four scheme fields in ciphertext order. -/
theorem run_tailP_ciphertext (S : Store 104) (h : TailOK D.K D.N S)
    (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (layers+1))) (x : Growing.Attribute (layers+1)) (μ : Bool)
    (r : EncCoins (setting D) (Wb D) (Jh D) (Fin (layers+1))) (d : TailInput D states S mpk x μ r)
    (hN : 2 ≤ D.N) (hw : states * 128 ≤ 2 * D.N)
    (hbot : (layers+1) * ((D.K + D.K) * (D.N * D.K)) ≤ (S 0).length)
    (hdig : (layers+1) * ((D.K + D.K + (D.K + D.K)) *
      (D.K * ((D.K + D.K) * (D.N * D.K)))) ≤ (S 0).length) :
    (tailP.run S) 0 = tailOutput D
      (encrypt (helperMap D) states (half D) mpk (fun i => (x i).val) (msgR D μ) r) (S 0) := by
  let ct := encrypt (helperMap D) states (half D) mpk (fun i => (x i).val) (msgR D μ) r
  let ob := (S 0 ++ (FixedEnc.fun (α := (Fin (layers+1))) (vecE D (Col D.K))).enc ct.cinBot).drop
    ((layers+1) * ((D.K + D.K) * (D.N * D.K)))
  let B := cbG S ([], [], [], ob)
  have hbrun : cinbotP.run S = B := run_cinbotP_ciphertext D states S h hN hw mpk x μ r
    d.secret d.one d.rotation d.positions d.xBot d.aBot d.eBot hbot
  have hB : TailOK D.K D.N B := by
    apply h.of_agree
    · intro i hi; fin_cases i <;> simp [B, cbG, h.hs] at hi ⊢
    · intro i hi; fin_cases i <;> simp [B, cbG] at hi ⊢
  have hblen : (B 0).length = (S 0).length := by
    have hl : ((FixedEnc.fun (α := (Fin (layers+1))) (vecE D (Col D.K))).enc ct.cinBot).length =
        (layers+1) * ((D.K + D.K) * (D.N * D.K)) := by
      simpa only [len_fin, length_col] using
        (FixedEnc.fun (α := (Fin (layers+1))) (vecE D (Col D.K))).length ct.cinBot
    simp only [B, cbG, Function.update_self, ob, List.length_drop, List.length_append, hl]
    omega
  let oc := (B 0 ++ (FixedEnc.fun (α := (Fin (layers+1)))
    (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))).enc ct.cin).drop
      ((layers+1) * ((D.K + D.K + (D.K + D.K)) * (D.K * ((D.K + D.K) * (D.N * D.K)))))
  let C := ciG B ([], [], [], [], [], [], oc)
  have hcrun : cinP.run B = C := run_cinP_ciphertext D states B hB hN hw mpk x μ r
    (by simpa [B, cbG] using d.secret) (by simpa [B, cbG] using d.one)
    (by simpa only [B, τT_cbG] using d.rotation)
    (by simpa [B, cbG] using d.entries) (by simpa [B, cbG] using d.positions)
    (by simpa [B, cbG] using d.xDig) (by simpa [B, cbG] using d.aDig)
    (by simpa [B, cbG] using d.eDig) (by simpa [B, cbG] using d.aCopy)
    (by simpa [B, cbG] using d.matrices) (by simpa [B, cbG] using d.errors)
    (by rw [hblen]; exact hdig)
  have hC : TailOK D.K D.N C := tailOK_ciG hB _
  have hlast := run_lastRows_ciphertext D states C hC mpk x μ r
    (by simpa [C, ciG, B, cbG] using d.secret)
    (by simpa [C, ciG, B, cbG] using d.one)
    (by simpa [C, ciG, B, cbG] using d.message)
    (by simpa [C, ciG, B, cbG] using d.zero)
    (by simpa [C, ciG, B, cbG] using d.initialMatrix)
    (by simpa [C, ciG, B, cbG] using d.initialError)
    (by simpa [C, ciG, B, cbG] using d.messageVector)
    (by simpa [C, ciG, B, cbG] using d.messageError)
  simp only [tailP, Prog.run_seq]
  rw [hbrun, hcrun]
  change ((Prog.seq c0P cmP).run C) 0 = _
  rw [hlast]
  rfl

/-- The last four fields in their final ciphertext serialization order. -/
noncomputable def tailWord (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin (layers+1))) : List Bool :=
  (FixedEnc.fun (α := (Fin (layers+1))) (vecE D (Col D.K))).enc ct.cinBot ++
    (FixedEnc.fun (α := (Fin (layers+1))) (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))).enc ct.cin ++
      (vecE D (Col D.K)).enc ct.c0 ++ wd D ct.cm

/-- Append a block while retaining the original register length when capacity suffices. -/
def shiftAppend (out word : List Bool) : List Bool := (out ++ word).drop word.length

theorem shiftAppend_comp (out a b : List Bool) (ha : a.length ≤ out.length) :
    shiftAppend (shiftAppend out a) b = shiftAppend out (a ++ b) := by
  unfold shiftAppend
  rw [List.drop_append_of_le_length ha, List.append_assoc]
  conv_rhs => rw [List.length_append, ← List.drop_drop, List.drop_append_of_le_length ha]

/-- Four shifts are one append/drop operation, with no truncation of the new fields. -/
theorem tailOutput_eq (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin (layers+1))) (out : List Bool) (h : (tailWord D ct).length ≤ out.length) :
    tailOutput D ct out = (out ++ tailWord D ct).drop (tailWord D ct).length := by
  let a := (FixedEnc.fun (α := (Fin (layers+1))) (vecE D (Col D.K))).enc ct.cinBot
  let b := (FixedEnc.fun (α := (Fin (layers+1))) (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))).enc ct.cin
  let c := (vecE D (Col D.K)).enc ct.c0
  let d := wd D ct.cm
  have ha : a.length = (layers+1) * ((D.K + D.K) * (D.N * D.K)) := by
    simpa only [len_fin, length_col] using
      (FixedEnc.fun (α := (Fin (layers+1))) (vecE D (Col D.K))).length ct.cinBot
  have hb : b.length = (layers+1) * ((D.K + D.K + (D.K + D.K)) *
      (D.K * ((D.K + D.K) * (D.N * D.K)))) := by
    have hl := (FixedEnc.fun (α := (Fin (layers+1)))
      (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))).length ct.cin
    change b.length = _ at hl
    rw [hl]
    simp only [Dig, Col, Enum.length_prod, len_fin]
    ring
  have hc : c.length = (D.K + D.K) * (D.N * D.K) := by
    simpa only [length_col] using (vecE D (Col D.K)).length ct.c0
  have hd : d.length = D.N * D.K := length_wd D ct.cm
  have hr : tailOutput D ct out = shiftAppend (shiftAppend (shiftAppend (shiftAppend out a) b) c) d := by
    simp only [shiftAppend, ha, hb, hc, hd]
    rfl
  have ht : tailWord D ct = ((a ++ b) ++ c) ++ d := rfl
  rw [ht, List.length_append, List.length_append, List.length_append] at h
  rw [hr, shiftAppend_comp out a b (by omega),
    shiftAppend_comp out (a ++ b) c (by simp only [List.length_append]; omega),
    shiftAppend_comp out ((a ++ b) ++ c) d (by simp only [List.length_append]; omega)]
  rfl

/-- The composed executable tail produces the concatenation of the scheme's four final fields. -/
theorem run_tailP_word (S : Store 104) (h : TailOK D.K D.N S)
    (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (layers+1))) (x : Growing.Attribute (layers+1)) (μ : Bool)
    (r : EncCoins (setting D) (Wb D) (Jh D) (Fin (layers+1))) (d : TailInput D states S mpk x μ r)
    (hN : 2 ≤ D.N) (hw : states * 128 ≤ 2 * D.N)
    (hbot : (layers+1) * ((D.K + D.K) * (D.N * D.K)) ≤ (S 0).length)
    (hdig : (layers+1) * ((D.K + D.K + (D.K + D.K)) *
      (D.K * ((D.K + D.K) * (D.N * D.K)))) ≤ (S 0).length)
    (hout : (tailWord D (encrypt (helperMap D) states (half D) mpk (fun i => (x i).val) (msgR D μ) r)).length ≤
      (S 0).length) :
    (tailP.run S) 0 = (S 0 ++ tailWord D
      (encrypt (helperMap D) states (half D) mpk (fun i => (x i).val) (msgR D μ) r)).drop
        (tailWord D (encrypt (helperMap D) states (half D) mpk (fun i => (x i).val) (msgR D μ) r)).length := by
  rw [run_tailP_ciphertext D states S h mpk x μ r d hN hw hbot hdig, tailOutput_eq D _ _ hout]

/-- Ciphertext fields already written before entering the tail. -/
noncomputable def prefixWord (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin (layers+1))) : List Bool :=
  (vecE D (BCol (Wb D) D.K)).enc ct.b ++
    (FixedEnc.fun (α := Jh D) (vecE D (Col D.K))).enc ct.h ++
      (FixedEnc.fun (α := Fin D.b) (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))).enc ct.caut

/-- The full ciphertext codec splits at the entrance to the tail. -/
theorem ctEnc_prefix_tail (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin (layers+1))) :
    (ctEncAt D (layers+1)).enc ct = prefixWord D ct ++ tailWord D ct := by
  simp [ctEncAt, prefixWord, tailWord, FixedEnc.comap, FixedEnc.prod, List.append_assoc]

/-- When preceding phases have filled the prefix, the actual tail completes the ciphertext codec. -/
theorem run_tailP_serialized (S : Store 104) (h : TailOK D.K D.N S)
    (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (layers+1))) (x : Growing.Attribute (layers+1)) (μ : Bool)
    (r : EncCoins (setting D) (Wb D) (Jh D) (Fin (layers+1))) (d : TailInput D states S mpk x μ r)
    (hN : 2 ≤ D.N) (hw : states * 128 ≤ 2 * D.N)
    (hbot : (layers+1) * ((D.K + D.K) * (D.N * D.K)) ≤ (S 0).length)
    (hdig : (layers+1) * ((D.K + D.K + (D.K + D.K)) *
      (D.K * ((D.K + D.K) * (D.N * D.K)))) ≤ (S 0).length)
    (hprefix : S 0 = List.replicate
      (tailWord D (encrypt (helperMap D) states (half D) mpk (fun i => (x i).val) (msgR D μ) r)).length false ++
      prefixWord D (encrypt (helperMap D) states (half D) mpk (fun i => (x i).val) (msgR D μ) r)) :
    (tailP.run S) 0 = (ctEncAt D (layers+1)).enc
      (encrypt (helperMap D) states (half D) mpk (fun i => (x i).val) (msgR D μ) r) := by
  rw [run_tailP_word D states S h mpk x μ r d hN hw hbot hdig
    (by rw [hprefix]; simp), hprefix, List.append_assoc]
  simp only [List.drop_append, List.length_replicate, List.drop_replicate,
    Nat.sub_self, Nat.zero_sub, List.replicate_zero, List.nil_append, List.drop_zero]
  exact (ctEnc_prefix_tail D _).symm

end AdvancedEncryption.ExpLUT.Prog.EncW.Layer
