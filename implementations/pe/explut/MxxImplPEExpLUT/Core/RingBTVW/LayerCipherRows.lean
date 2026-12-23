import MxxImplPEExpLUT.Core.RingBTVW.LayerCipherInput
import MxxImplPEExpLUT.Core.RingBTVW.LayerCipherBits

namespace AdvancedEncryption.RingBTVW.LayerProgram

open SigabaNeo SigabaNeo.Encode SigabaNeo.Tape SigabaNeo.Tape.Prog SigabaNeo.Tape.ValVM
open SigabaNeo.Lattices SigabaNeo.Lattices.Algo Fresh PE.BranchingProgram

/-- Zip public rows, ciphertext rows and one coefficient bit per row into the
joint-word representation consumed by the homomorphic BGG circuit. -/
def zipJointRows (N K k r : ℕ) : ℕ → Tape.Prog 256
  | 0 => nop (tWd GST)
  | m+1 =>
    let width := lenA N K k 1
    .seq (appendP (tWd GST) tX0 (lenA N K k r)) <|
    .seq (appendP (tWd GST) tX1 width) <|
    .seq (.ifBit tX2 (emitBits (tWd GST) ((ringEnc N K).enc 1))
      (emitBits (tWd GST) ((ringEnc N K).enc 0))) <|
    .seq (tl tX2) (zipJointRows N K k r m)

/-- Count both arms of each coefficient-bit branch in the generated code. -/
theorem zipJointRows_count (N K k r count : ℕ) :
    (zipJointRows N K k r count).LoopFree ∧
      (zipJointRows N K k r count).pcount = count*(2*lenA N K k r + 2*lenA N K k 1 + 2*(N*K) + 6)+1 := by
  induction count with
  | zero => exact ⟨trivial,by simp [zipJointRows,nop,pcount]⟩
  | succ m ih =>
    have h0 := emitBits_count (tWd GST) ((ringEnc N K).enc 0)
    have h1 := emitBits_count (tWd GST) ((ringEnc N K).enc 1)
    refine ⟨⟨loopFree_appendP ..,loopFree_appendP ..,⟨h1.1,h0.1⟩,trivial,ih.1⟩,?_⟩
    simp only [zipJointRows,pcount,pcount_appendP,h0.2,h1.2,FixedEnc.length,ih.2,Nat.succ_mul,tl]
    ring

theorem zipJointRows_run {N K k r : ℕ} {ι : Type} (is : List ι)
    (B : ι → Matrix (Fin r) (Fresh.Col k) (Rq N K)) (C : ι → Matrix (Fin 1) (Fresh.Col k) (Rq N K)) (x : ι → Bool)
    (tailB tailC tailX : List Bool) (s : Store 256)
    (hb : s tX0 = is.flatMap (fun i => colsW N K k r (B i)) ++ tailB)
    (hc : s tX1 = is.flatMap (fun i => colsW N K k 1 (C i)) ++ tailC)
    (hx : s tX2 = is.map x ++ tailX) :
    let out := (zipJointRows N K k r is.length).run s
    out (tWd GST) = s (tWd GST) ++ is.flatMap (fun i => cipherWire (B i,C i,bitR (R := Rq N K) (x i))) ∧
    out (tWd GS) = s (tWd GS) := by
  have g0 : tWd GST ≠ tX0 := by decide
  have g1 : tWd GST ≠ tX1 := by decide
  have g2 : tWd GST ≠ tX2 := by decide
  have gs : tWd GS ≠ tWd GST := by decide
  have gs0 : tWd GS ≠ tX0 := by decide
  have gs1 : tWd GS ≠ tX1 := by decide
  have gs2 : tWd GS ≠ tX2 := by decide
  have x01 : tX0 ≠ tX1 := by decide
  have x02 : tX0 ≠ tX2 := by decide
  have x12 : tX1 ≠ tX2 := by decide
  induction is generalizing s with
  | nil => simp [zipJointRows]
  | cons i is ih =>
    let rowB := colsW N K k r (B i)
    let rowC := colsW N K k 1 (C i)
    have lb : rowB.length = lenA N K k r := by simp [rowB,colsW,length_matW,lenA]
    have lc : rowC.length = lenA N K k 1 := by simp [rowC,colsW,length_matW,lenA]
    have hB : s tX0 = rowB ++ (is.flatMap (fun i => colsW N K k r (B i)) ++ tailB) := by simpa [List.append_assoc] using hb
    have hC : s tX1 = rowC ++ (is.flatMap (fun i => colsW N K k 1 (C i)) ++ tailC) := by simpa [List.append_assoc] using hc
    have hX : s tX2 = x i :: (is.map x ++ tailX) := by simpa using hx
    dsimp only
    rw [List.length_cons,zipJointRows,run_seq,run_appendP g0,run_seq,run_appendP g1,run_seq,run_ifBit]
    simp only [Function.update_of_ne x12.symm,Function.update_of_ne g2.symm,Function.update_of_ne x02.symm,
      hX,hd,List.headD_cons]
    cases bit : x i <;> simp only [bit,ite_true,ite_false,Bool.false_eq_true,emitBits_run,run_seq,run_tail]
    all_goals
      apply And.intro
      · rw [(ih _ ?_ ?_ ?_).1]
        all_goals simp [Function.update_apply,g0,g1,g2,x01,x02,x12,Ne.symm,
          hB,hC,hX,← lb,List.take_left' lb,List.take_left' lc,← lc,
          cipherWire,jointW,simWords,bitR,bit,rowB,rowC,List.append_assoc] <;> try aesop
      · rw [(ih _ ?_ ?_ ?_).2]
        all_goals simp [Function.update_apply,gs,gs0,gs1,gs2,g0,g1,g2,x01,x02,x12,Ne.symm,
          hB,hC,hX,← lb,← lc] <;> try aesop

abbrev zipCipherRows (N K k : ℕ) := zipJointRows N K k 1

theorem zipCipherRows_count (N K k count : ℕ) :
    (zipCipherRows N K k count).LoopFree ∧
      (zipCipherRows N K k count).pcount = count*(4*lenA N K k 1 + 2*(N*K) + 6)+1 := by
  convert zipJointRows_count N K k 1 count using 2 <;> ring

abbrev bitPorts : Fin 13 ↪ Fin 256 := Fin.castLEEmb (by decide)

def psiWidth (N K k n : ℕ) :=
  RingBTVW.Prog.fixLen (FixedEnc.fun (α := Input n) (matEnc (N := N) (K := K) (Fin 2) (Fresh.Col k)))

/-- Set the three cursors at the first public row, first ciphertext row, and first
coefficient bit, while preserving the encoded register instructions. -/
def openCipherRows (N K k n d : ℕ) : Tape.Prog 256 :=
  .seq (cp 1 tX1) <| .seq (.map bitPorts (cipherBitsProgram N K k n)) <|
  .seq (cp tX2 0) <| .seq (tailsP tX0 (arrayOffset N K k d))
    (tailsP tX1 (psiWidth N K k n + arrayOffset N K k d))

private abbrev labels (N k n : ℕ) := Enum.list (α := Input n × BI N k)

private theorem openCipherRows_run {N K k n : ℕ} (hk : 2^K < 2^k) (hK : K ≤ k) (c : Conf N K k)
    (pk : MPK (paramsAt (N := N) n hk) (Fin c.d) (TrapCol k))
    (ct : Ciphertext (paramsAt (N := N) n hk) (Fin c.d) (TrapCol k))
    (s : Store 256) (pub : s tX0 = (publicCodec n hk c).enc pk)
    (cipher : s tX1 = (Encryption.ciphertextCodec hk c n).enc ct) :
    let r := (openCipherRows N K k n c.d).run s
    r tX0 = (labels N k n).flatMap (fun j => colsW N K k 1 (pk.Bj j)) ++ (ringEnc N K).enc pk.p ∧
    r tX1 = (labels N k n).flatMap (fun j => colsW N K k 1 (ct.cj j)) ++ (ringEnc N K).enc ct.κ ∧
    r tX2 = (labels N k n).map (fun j => coeffBool (ct.Ψ j.1) j.2) ∧ r (tWd GS) = s (tWd GS) := by
  let input := Function.update s 1 (s tX1)
  let bits := (cipherBitsProgram N K k n).run (input ∘ bitPorts)
  let mid := Function.extend (bitPorts : Fin 13 → Fin 256) bits input
  have bitEq := cipherBitsProgram_run hk hK c ct (input ∘ bitPorts) (by simpa [input,bitPorts] using cipher)
  have first : mid 0 = bits 0 := bitPorts.injective.extend_apply bits input 0
  have other (i : Fin 256) (hi : 13 ≤ i.val) : mid i = s i := by
    have far : ∀ j, bitPorts j ≠ i := fun j e => by
      have small : (bitPorts j).val < 13 := j.isLt
      rw [e] at small
      omega
    rw [show mid i = input i from extend_apply_of_not_mem bits input far,
      show input i = s i from Function.update_of_ne (by intro e; subst i; contradiction) ..]
  let B := (matEnc (N := N) (K := K) (Fin 1) (Fin c.d)).enc
  let T := (matEnc (N := N) (K := K) (Fin 1) (TrapCol k)).enc
  have sizeB (X Y) : arrayOffset N K k c.d = (B X).length + (T Y).length := by
    simp [B,T,arrayOffset,FixedEnc.length]
  have array (A : Input n × BI N k → Matrix (Fin 1) (Fresh.Col k) (Rq N K)) :
      (FixedEnc.fun (α := Input n × BI N k) (matEnc (N := N) (K := K) (Fin 1) (Fresh.Col k))).enc A =
        (labels N k n).flatMap (fun j => colsW N K k 1 (A j)) := by
    change ((labels N k n).map A).flatMap _ = _
    rw [List.flatMap_map]
    simp [Function.comp_def,RingBTVW.Prog.matEnc_cols]
  have pfield : (s tX0).drop (arrayOffset N K k c.d) = (labels N k n).flatMap (fun j => colsW N K k 1 (pk.Bj j)) ++ (ringEnc N K).enc pk.p := by
    rw [pub,sizeB pk.B₀ pk.B₁,← List.drop_drop]
    change List.drop _ (List.drop _ (B pk.B₀ ++ (T pk.B₁ ++ _))) = _
    rw [List.drop_left,List.drop_left]
    exact congrArg (· ++ (ringEnc N K).enc pk.p) (array pk.Bj)
  let psi := (FixedEnc.fun (α := Input n) (matEnc (N := N) (K := K) (Fin 2) (Fresh.Col k))).enc ct.Ψ
  have psz : psiWidth N K k n = psi.length := (FixedEnc.length _ _).symm
  have cfield : (s tX1).drop (psiWidth N K k n + arrayOffset N K k c.d) = (labels N k n).flatMap (fun j => colsW N K k 1 (ct.cj j)) ++ (ringEnc N K).enc ct.κ := by
    rw [cipher,psz,sizeB ct.c₀ ct.c₁,← List.drop_drop]
    change List.drop _ (List.drop _ (psi ++ (B ct.c₀ ++ (T ct.c₁ ++ _)))) = _
    rw [List.drop_left,← List.drop_drop,List.drop_left,List.drop_left]
    exact congrArg (· ++ (ringEnc N K).enc ct.κ) (array ct.cj)
  dsimp only
  simp only [openCipherRows,run_seq,run_copy,run_map bitPorts.injective,run_tailsP]
  change (cipherBitsProgram N K k n).run (input ∘ bitPorts) 0 = _ at bitEq
  change bits 0 = _ at bitEq
  simp only [show Function.update s 1 (s tX1) = input from rfl,
    show (cipherBitsProgram N K k n).run (input ∘ bitPorts) = bits from rfl,
    show Function.extend (bitPorts : Fin 13 → Fin 256) bits input = mid from rfl]
  simp [Function.update_apply,show tX0 ≠ tX1 by decide,show tX0 ≠ tX2 by decide,
    show tX1 ≠ tX0 by decide,show tX1 ≠ tX2 by decide,show tX2 ≠ tX1 by decide,show tX2 ≠ tX0 by decide,
    show tWd GS ≠ tX0 by decide,show tWd GS ≠ tX1 by decide,show tWd GS ≠ tX2 by decide,
    other _ (by decide : 13 ≤ tX0.val),other _ (by decide : 13 ≤ tX1.val),
    other _ (by decide : 13 ≤ (tWd GS).val),first,pfield,cfield,bitEq]

private abbrev width (N K k : ℕ) := lenA N K k 1 + lenA N K k 1 + N*K
private abbrev topOne (N K k : ℕ) := simOneW N K k 1 (gadW N K k)
private abbrev topStep (N K k : ℕ) := simStepJW N K k 1 1 (gadW N K k) (ginvW N K k)
abbrev bggConstant (N K k : ℕ) := cstW (width N K k) (topStep N K k) N K (topOne N K k)

theorem bggConstant_length (N K : ℕ) :
    (bggConstant N K (K+1)).length =
      (Enum.list (α := BI N (K+1))).length * width N K (K+1) := by
  let k := K+1
  have one : (topOne N K k).length = width N K k := by
    simp [topOne,width,simOneW,length_jointW,length_gadW,lenA,length_oneW]
  have zero : (fV (width N K k) (topStep N K k) (topOne N K k) (topOne N K k)).length =
      width N K k := (stepSpec_simTop N K k 1).len _ _ (by simp [width]) (by simp [width])
  exact length_bw (constRepVV_len _ _ one zero _)

def bggTemplate (S n N K : ℕ) : Store 256 :=
  let k := K+1
  let V := width N K k
  let one := topOne N K k
  let slot := (Enum.list (α := BI N k)).length*V
  ValVM.enc (cipherGateStore N K k 1 (gadW N K k)) V
    (wireTemplates S n N K (3+n*(S*1020)) V slot one (fV V (topStep N K k) one one))

/-- Initialize the BGG circuit directly from the public key, ciphertext and register stream. -/
def bggLoader (S n N K d : ℕ) : Tape.Prog 256 :=
  let k := K+1
  let const := bggConstant N K k
  .seq (openCipherRows N K k n d) <| .seq (putW (tWd GST) const) <|
  .seq (zipCipherRows N K k (labels N k n).length) <|
  .seq (emitBits (tWd GST) (List.replicate (operandWidth S n-n*8) const).flatten) <|
  .seq (tl (tWd GS)) (setTapes (bggTemplate S n N K)
    ((List.finRange 256).filter fun i => i != tWd GS && i != tWd GST))

set_option backward.isDefEq.respectTransparency false in
theorem bggLoader_run {S t N K : ℕ} (exec : RegisterExecution S (t+1))
    (hk : 2^K < 2^(K+1)) (c : Conf N K (K+1))
    (pk : MPK (paramsAt (N := N) (t+1) hk) (Fin c.d) (TrapCol (K+1)))
    (ct : Ciphertext (paramsAt (N := N) (t+1) hk) (Fin c.d) (TrapCol (K+1)))
    (s : Store 256) (pub : s tX0 = (publicCodec (t+1) hk c).enc pk)
    (cipher : s tX1 = (Encryption.ciphertextCodec hk c (t+1)).enc ct)
    (stream : s (tWd GS) = exec.word) :
    (bggLoader S (t+1) N K c.d).run s =
      bggStore exec pk.Bj ct.cj (bitsOf (paramsAt (N := N) (t+1) hk) ct.Ψ) := by
  let n := t+1
  let k := K+1
  let Z := bggConstant N K k
  let r := (openCipherRows N K k n c.d).run s
  obtain ⟨bfield,cfield,bits,reg⟩ := openCipherRows_run hk (Nat.le_succ K) c pk ct s pub cipher
  let z := Function.update r (tWd GST) Z
  let boolean := fun (j : Input n × BI N k) => coeffBool (ct.Ψ j.1) j.2
  let vals := fun (j : Input n × BI N k) => cipherWire (pk.Bj j,ct.cj j,bitR (R := Rq N K) (boolean j))
  have h0 : tX0 ≠ tWd GST := by decide
  have h1 : tX1 ≠ tWd GST := by decide
  have h2 : tX2 ≠ tWd GST := by decide
  have hs : tWd GS ≠ tWd GST := by decide
  have zipped := zipJointRows_run (labels N k n) pk.Bj ct.cj boolean
    ((ringEnc N K).enc pk.p) ((ringEnc N K).enc ct.κ) [] z
    (by rw [show z tX0 = r tX0 from Function.update_of_ne h0 ..]; exact bfield)
    (by rw [show z tX1 = r tX1 from Function.update_of_ne h1 ..]; exact cfield) (by simpa [z,h2] using bits)
  let p := (zipCipherRows N K k (labels N k n).length).run z
  have g : p (tWd GS) = exec.word := zipped.2.trans ((Function.update_of_ne hs ..).trans (reg.trans stream))
  have d : p (tWd GST) = Z ++ (labels N k n).flatMap vals := by simpa [z,vals] using zipped.1
  let x := Fresh.bitsOf (paramsAt (N := N) n hk) ct.Ψ
  have bank : Z ++ (labels N k n).flatMap vals ++
      (List.replicate (operandWidth S n-n*8) Z).flatten =
      (cipherBank S Z (fun i => bw fun b => cipherWire (pk.Bj (i,b),ct.cj (i,b),x (i,b)))).flatten := by
    change Z ++ ((List.finRange (n*8)).product (Enum.list (α := BI N k))).flatMap vals ++ _ = _
    rw [RingBTVW.Algo.flatMap_product]
    simp [cipherBank,bw,vals,boolean,x,Encryption.bitsOf_eq,List.flatMap_def,List.append_assoc]
    rfl
  have ready : Function.update (Function.update (bggTemplate S n N K) (tWd GST)
      (Z ++ (labels N k n).flatMap vals ++ (List.replicate (operandWidth S n-n*8) Z).flatten))
      (tWd GS) exec.word.tail = bggStore exec pk.Bj ct.cj x := by
    rw [bank,bggTemplate,update_tWd,update_tWd,← exec.length_pos (by omega)]
    rfl
  rw [← ready]
  simp only [bggLoader,run_seq,run_putW,emitBits_run,run_tail,setTapes_run]
  change (fun i => if i ∈ _ then bggTemplate S n N K i else
    Function.update (Function.update p (tWd GST) (p (tWd GST) ++ (List.replicate (operandWidth S n-n*8) Z).flatten))
      (tWd GS) ((Function.update p (tWd GST) _ (tWd GS)).tail) i) = _
  funext i
  by_cases ix : i = tWd GS <;> by_cases iy : i = tWd GST <;>
    simp [ix,iy,hs,hs.symm,Function.update_apply,g,d]

theorem zipJointRows_cert (N K k r : ℕ) : ∀ m, (zipJointRows N K k r m).WF ∧ (zipJointRows N K k r m).CoinFree
  | 0 => ⟨trivial,rfl⟩
  | m+1 => wf_coinFree_seq ⟨wf_appendP ..,coinFree_appendP ..⟩
      (wf_coinFree_seq ⟨wf_appendP ..,coinFree_appendP ..⟩
        (wf_coinFree_seq ⟨⟨(emitBits_cert ..).1,(emitBits_cert ..).1⟩,
          Bool.and_eq_true_iff.mpr ⟨(emitBits_cert ..).2,(emitBits_cert ..).2⟩⟩
          (wf_coinFree_seq ⟨trivial,rfl⟩ (zipJointRows_cert N K k r m))))

private theorem openRows_cert (N K k n d : ℕ) :
    (openCipherRows N K k n d).WF ∧ (openCipherRows N K k n d).CoinFree :=
  wf_coinFree_seq ⟨trivial,rfl⟩ (wf_coinFree_seq (wf_coinFree_map bitPorts bitPorts.injective (cipherBitsProgram_cert ..))
    (wf_coinFree_seq ⟨trivial,rfl⟩ (wf_coinFree_seq ⟨wf_tailsP ..,coinFree_tailsP ..⟩ ⟨wf_tailsP ..,coinFree_tailsP ..⟩)))

theorem bggLoader_cert (S n N K d : ℕ) : (bggLoader S n N K d).WF ∧ (bggLoader S n N K d).CoinFree :=
  wf_coinFree_seq (openRows_cert ..) (wf_coinFree_seq ⟨wf_putW ..,coinFree_putW ..⟩ (wf_coinFree_seq (zipJointRows_cert ..)
    (wf_coinFree_seq (emitBits_cert ..) (wf_coinFree_seq ⟨trivial,rfl⟩ ⟨setTapes_wf ..,setTapes_det ..⟩))))

end AdvancedEncryption.RingBTVW.LayerProgram
