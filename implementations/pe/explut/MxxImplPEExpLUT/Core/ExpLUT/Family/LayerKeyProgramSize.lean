import MxxImplPEExpLUT.Core.ExpLUT.Prog.KeyTrySize
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyCoinCost
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyTemplateSpace

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.MVM SigabaNeo.Encode Prog

private abbrev cols (D : Dims) := (Enum.list (α := KColt D)).length
private theorem columns (D : Dims) :
    cols D = nPI D + 2^D.b*D.K ∧ (Enum.list (α := AssemblySource D)).length = cols D := by
  simp only [cols,nPI,KColt,KCol,BCol,AssemblySource,PIdxD,PIdx,ZIdx,Prog.len_sum,Enum.length_prod,len_fin]
  simp only [show (setting D).τ = D.K from rfl, show (setting D).E.W = 2^D.b from rfl]
  constructor <;> ring

private noncomputable def table (D : Dims) :=
  (Enum.list (α := BHSource D)).length + (Enum.list (α := BHRow D)).length +
    (Enum.list (α := PublicPos (Wb D) (Jh D) (setting D).τ)).length +
    (Enum.list (α := Jh D × Col (setting D).τ)).length +
    (Enum.list (α := Jh D)).length + (Enum.list (α := Wb D × Fin D.K)).length +
    (Enum.list (α := ZIdx (setting D).τ (setting D).E.W)).length +
    nPI D + cols D + (Enum.list (α := AssemblySource D)).length

private theorem admitted (D : Dims) : TrySizeInputs D (table D) := by
  constructor
  · constructor <;> unfold table nPI <;> omega
  all_goals unfold table cols; omega

local macro "size_degree" : tactic =>
  `(tactic| (apply PolyCost.weaken; (repeat' first
    | with_reducible assumption
    | with_reducible exact PolyCost.const _
    | with_reducible apply PolyCost.add
    | with_reducible apply PolyCost.mul
    | with_reducible apply PolyCost.sub
    | with_reducible apply PolyCost.pow); decide))

private abbrev D (b n : ℕ) := dimensions b n

theorem dimBounds (b : ℕ) :
    PolyCost (fun n => (D b n).N) 2 ∧ PolyCost (fun n => (D b n).K) 2 ∧
    PolyCost (fun n => (D b n).mb) 4 ∧ PolyCost (boxBits b) 2 := by
  have hn : PolyCost (fun n => (D b n).N) 2 := ⟨_,ring_size_upper b⟩
  have hu : PolyCost (unitSize b) 1 := ⟨b+16,fun n => by simp [unitSize]⟩
  have hk : PolyCost (fun n => (D b n).K) 2 := (PolyCost.const 1024).mul (hu.pow 2)
  exact ⟨hn,hk,((PolyCost.const 3).mul (hn.mul hk)).add ((PolyCost.const 408).mul hu),
    (PolyCost.const 256).mul (hu.pow 2)⟩

private theorem colDegree (b : ℕ) : PolyCost (fun n => cols (D b n)) 4 := by
  simp only [fun d => (columns d).1,show ∀ n, (D b n).b = b from fun _ => rfl]
  exact (key_coordinate_upper b).add ((PolyCost.const (2^b)).mul (dimBounds b).2.1)

private theorem tableDegree (b : ℕ) : PolyCost (fun n => table (D b n)) 6 := by
  obtain ⟨_,hk,hm,_⟩ := dimBounds b
  have hp : PolyCost (fun n => nPI (D b n)) 4 := key_coordinate_upper b
  have hc := colDegree b
  simp only [table,fun d => (public_input_lengths d).1,fun d => (public_input_lengths d).2.1,
    fun d => (public_input_lengths d).2.2.1,fun d => (public_input_lengths d).2.2.2.1,
    fun d => (public_input_lengths d).2.2.2.2,fun d => (correction_source_lengths d).1,
    fun d => (correction_source_lengths d).2.1,fun d => (columns d).2,show ∀ n, (D b n).b = b from fun _ => rfl]
  size_degree

attribute [local irreducible] PolyCost
set_option maxHeartbeats 1000000
set_option maxRecDepth 12000

/-- Syntax size of the entire single-try key sampler, including both acceptance outcomes. -/
theorem candidate_try_size (b : ℕ) :
    PolyCost (fun n => (compile (candidateTryC (D b n) n (boxBits b n) (acceptRadius b n))).size) 18 := by
  obtain ⟨hn,hk,_,hb⟩ := dimBounds b
  have hj := tableDegree b
  have hp : PolyCost (fun n => nPI (D b n)) 4 := key_coordinate_upper b
  have hc := colDegree b
  have len : PolyCost (fun n => codecSize (keyEnc (D b n))) 8 := hc.mul (hn.mul hk)
  have off : PolyCost (fun n => mpkDOffset (D b n) n) 11 :=
    (public_degree b).mono fun n => (Nat.sub_le ..).trans_eq (public_size ..)
  apply PolyCost.mono _ (fun n => size_candidateTryC _ _ _ _ _ (admitted (D b n)))
  simp only [candidateTryBudget,tryBudget,proposalBudget,keyDigitsBudget,publicRowBudget,
    publicPositiveBudget,publicNegativeBudget,publicGatherBudget,correctionCoordBudget,correctionLoadBudget,
    show ∀ n, (D b n).b = b from fun _ => rfl,
    show ∀ n, (setting (D b n)).E.W = 2^b from fun _ => rfl]
  size_degree

private theorem readBlock_weight (ns : List ℕ) (dst : Fin 64) (j : ℕ) :
    codeWeight (readBlockC 17 dst ns j) ≤ 6*ns.sum+6 := by
  have h := weight_readFieldC 17 dst (ns.take j).sum (ns.getD j 0)
  have cut := congrArg List.sum (List.take_append_drop j ns)
  rw [List.sum_append] at cut
  have small : ns.getD j 0 ≤ ns.sum := by
    by_cases hj : j < ns.length
    · rw [List.getD_eq_getElem _ _ hj]; exact List.le_sum_of_mem (List.getElem_mem hj)
    · simp [List.getD_eq_getElem?_getD,List.getElem?_eq_none (by omega : ns.length ≤ j)]
  change codeWeight (readFieldC 17 dst (ns.take j).sum (ns.getD j 0)) ≤ _
  omega

private theorem fields_weight (d : Dims) (n : ℕ) :
    codeWeight (evalFieldsC d n) ≤ 4*(6*publicBits d n+6) := by
  let ns := publicFieldLengths d n
  have eq : ns.sum = publicBits d n := by
    obtain ⟨v,hv⟩ := (setupLawAt d n (χbin d)).support_nonempty
    rw [show ns = publicFieldLengths d n from rfl,← publicFields_lengths d n v.1,
      ← List.length_flatten,publicFields_flatten,public_length]
  have small (dst j) := readBlock_weight ns dst j
  change codeWeight (readBlockC 17 2 ns 1) + (codeWeight (readBlockC 17 4 ns 3) +
    (codeWeight (readBlockC 17 0 ns 4) + codeWeight (readBlockC 17 1 ns 5))) ≤ _
  have := small 2 1
  have := small 4 3
  have := small 0 4
  have := small 1 5
  omega

private theorem initializer_weight (b : ℕ) :
    PolyCost (fun t => codeWeight (evalInitC (D b (t+1)) b t)) 10 := by
  obtain ⟨m,hm,bound⟩ := matrix_template_lengths b
  have weights (ops : List (Fin 64 × TemplateWord)) (M : ℕ)
      (h : ∀ op ∈ ops, op.2.value.length ≤ M) :
      (ops.map (fun op => op.2.weightBound)).sum ≤ ops.length*(3*M+2) := by
    induction ops with
    | nil => simp
    | cons a ops ih =>
      have ha := h a (by simp)
      have one : a.2.weightBound ≤ 3*M+2 := by
        cases eq : a.2 with
        | zeros n => simp only [eq,TemplateWord.value,List.length_replicate] at ha; simp [TemplateWord.weightBound]; omega
        | bits bs => simp only [eq,TemplateWord.value] at ha; simp [TemplateWord.weightBound]; omega
      have rest := ih (fun op mem => h op (List.mem_cons_of_mem _ mem))
      simp only [List.map_cons,List.sum_cons,List.length_cons]
      rw [Nat.succ_mul]
      exact (Nat.add_le_add one rest).trans_eq (Nat.add_comm ..)
  let init := codeWeight (.seq (.clr 6) (bitsC 5 rB1 6))
  let k := PolyCost.const
  apply ((k init).add ((k 1).add ((k 19).mul (((k 3).mul hm).add (k 2))))).mono
  intro t
  let ops := matrixTemplates (D b (t+1)) b (b*2^b) t
  have w := weight_templateOpsC ops
  have h := weights ops (m t) (bound t)
  have count : ops.length = 19 := rfl
  rw [count] at h
  change codeWeight (.clr 6) + (codeWeight (bitsC 5 rB1 6)+codeWeight (templateOpsC ops)) ≤
    (codeWeight (.clr 6)+codeWeight (bitsC 5 rB1 6)) + (1+19*(3*m t+2))
  omega

theorem prepare_size (S : ℕ) :
    let b := address S
    PolyCost (fun t => (compile (KeyMachine.prepare (D b (t+1)) S t)).size) 11 := by
  intro b
  let d t := D b (t+1)
  let pk t := codecSize (mpkEncAt (d t) (t+1))
  let trap t := codecSize (matE (d t) (Wb (d t)) (Fin (d t).K))
  have hp : PolyCost pk 11 := (public_degree b).succIndex.mono fun t => (public_size (d t) (t+1)).le
  obtain ⟨hn,hk,hm,_⟩ := dimBounds b
  have htrap : PolyCost trap 10 := by
    change PolyCost (fun t => (Enum.list (α := Fin (d t).mb)).length*
      ((Enum.list (α := Fin (d t).K)).length*((d t).N*(d t).K))) 10
    simp only [len_fin]
    exact (hm.mul (hk.mul (hn.mul hk))).succIndex
  let init := codeWeight (Code.clr 6) + codeWeight (bitsC 5 rB1 6)
  let tail := codeWeight evalScratchC + codeWeight evalC + 2
  let k := PolyCost.const
  have input := (k init).add ((((k 3).mul hp).add (k 6)).add
    ((((k 3).mul hp).add ((k 3).mul htrap)).add (k 6)))
  let pub := (public_degree b).succIndex
  let fields := (k 4).mul (((k 6).mul pub).add (k 6))
  apply ((k 100000).mul ((input.add (initializer_weight b)).add (fields.add (k tail)))).mono
  intro t
  apply (size_compile_weight _).trans
  apply Nat.mul_le_mul_left
  have p := weight_readFieldC 0 17 0 (pk t)
  have q := weight_readFieldC 0 16 (pk t) (trap t)
  have f := fields_weight (d t) (t+1)
  simp only [KeyMachine.prepare,keyPublicCode,keyMatrixCode,keyInputAt,evalPublicC,codeWeight]
  dsimp only [pk,trap,init,tail,d,D,b,codeWeight] at *
  omega

private theorem front_size (b : ℕ) :
    PolyCost (fun n => (KeyMachine.enterP (D b n)).size) 4 := by
  obtain ⟨hn,hk,_,_⟩ := dimBounds b
  let r n := (D b n).N + (D b n).K + (D b n).N*(D b n).K
  have hr : PolyCost r 4 := (hn.add hk).add (hn.mul hk)
  let c := (MVM.compile (.cp rCs 1)).size
  let k := PolyCost.const
  apply (((k c).add (k 8000)).add ((k 6300).mul hr)).mono
  intro n
  let d := D b n
  have h := size_frontIO_le d.N d.K (fun _ => 0) (.cp rCs 1) (r n) (by
    intro i
    simp only [MVM.enc,MVM.encX,r]
    split_ifs <;> simp [d] <;> omega)
  change (MVM.IO.pre d.N d.K (fun _ => 0)).size + c ≤ _
  change (MVM.IO.pre d.N d.K (fun _ => 0)).size + (c+MVM.IO.post.size) ≤ _ at h
  omega

theorem sample_program_size (b : ℕ) :
    PolyCost (fun t => (KeyMachine.sampleP (keyCoinCount b (t+1))).size) 8 := by
  let count t := keyCoinCount b (t+1)
  let k := PolyCost.const
  have sampler := (((k 195).mul (keyCoinCount_upper b).succIndex).add (k 36)).add (k 1036)
  apply ((k (Tape.Prog.clr (tR rCoin) : Tape.Prog 105).size).add sampler).mono
  intro t
  exact Nat.add_le_add_left (size_coinsF_le (n := count t) (m := count t) Nat.lt_two_pow_self) _

/-- State count of the full validated KeyGen, including the bounded input loader. -/
theorem key_states_upper (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => (keyMachine S hS t).states) 18 := by
  let b := address S
  let d t := D b (t+1)
  let count t := keyCoinCount b (t+1)
  let k := PolyCost.const
  have coins := sample_program_size b
  let body := (prepare_size S).add (coins.add (candidate_try_size b).succIndex)
  let output := body.add ((k (compile KeyMachine.packKeyC).size).add (k MVM.IO.post.size))
  let framed := (k KeyMachine.parse.size).add ((front_size b).succIndex.add
    (output.add (k KeyMachine.frameKeyP.size)))
  obtain ⟨a,c,states⟩ := TableFormat.checked_states hS
  apply (((framed.add ((k 36).mul (key_input_degree S hS))).add ((k a).mul PolyCost.index)).add (k c)).mono
  intro t
  let p := KeyMachine.framed (d t) S t (boxBits b (t+1)) (acceptRadius b (t+1))
  have eq : (keyMachine S hS t).states = p.size + 36*keyInputSize S hS t + a*t + c :=
    states t (keyInputSize S hS t) p
  rw [eq]
  simp only [p,KeyMachine.framed,KeyMachine.outputProgram,KeyMachine.program,XProg.size_seq,XProg.size_prog]
  exact le_rfl

end AdvancedEncryption.ExpLUT.LayerFamily
