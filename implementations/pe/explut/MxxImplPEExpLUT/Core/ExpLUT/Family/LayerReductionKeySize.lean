import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionReadyKey
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyProgramSize

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
open SigabaNeo SigabaNeo.Encode SigabaNeo.Tape SigabaNeo.Tape.MVM Prog

attribute [local irreducible] PolyCost
set_option maxRecDepth 12000
set_option maxHeartbeats 1200000

private theorem row_weight (K e : ℕ) :
    codeWeight (uRowC K e) ≤ 9*K+3*e+codeWeight (uRowC 0 0) := by
  have a := weight_natC rQc rB1 K
  have b := weight_natC rQk rB1 e
  simp only [uRowC,uGadC,uPubC,codeWeight,natC]
  omega

private theorem rows_weight (D : Dims) (js : List ℕ) :
    codeWeight (uRowsC D.K (rowExponent D) js) ≤
      js.length*(9*D.K+3*(2*D.N)+codeWeight (uRowC 0 0))+1 := by
  induction js with
  | nil => simp [uRowsC,codeWeight]
  | cons i js ih =>
    have e := (Nat.mod_lt (Prog.gD D ^ i) (Nat.mul_pos (by decide : 0 < 2) D.N_pos)).le
    change rowExponent D i ≤ 2*D.N at e
    have row := row_weight D.K (rowExponent D i)
    simp only [uRowsC,codeWeight,List.length_cons,Nat.succ_mul js.length]
    omega

private noncomputable abbrev sourceCount (D : Dims) := (Enum.list (α := BHSource D)).length

private theorem bRow_weight (D : Dims) : codeWeight (bRowC D) ≤
    3*(sourceCount D*(D.N*D.K))+D.K*(3*sourceCount D*(D.N*D.K)+6)+8 := by
  let entries := List.ofFn fun c : Fin D.K => (Sum.inl ((0 : Fin 2),Sum.inr c) : BHSource D)
  have g := weight_gatherC_family D.N D.K entries
  have p := weight_prefixC (bhPrefixLength D)
  simp only [entries,List.length_ofFn] at g
  simp only [bRowC,bRowIdx,saveQueueC,codeWeight]
  unfold bhPrefixLength at p ⊢
  unfold sourceCount
  omega

private noncomputable def correctionWeight (D : Dims) :=
  let N := D.N
  let K := D.K
  let W := 2^D.b
  let J := sourceCount D
  3*(N*K)+8 + (3*(J*(N*K))+K*(3*J*(N*K)+6)+8) +
    (W*(9*K+3*(2*N)+codeWeight (uRowC 0 0))+1) +
    (3*W+1)+(3*K+1)+codeWeight decRowsC+6 +
    (3*(Enum.list (α := ZIdxS D)).length+1)+(3*(nPI D)+1)+codeWeight mvSubC

private theorem correction_weight (D : Dims) :
    codeWeight (simCorrectionC D (uC D)) ≤ correctionWeight D := by
  have a := weight_ringOneC D.N D.K
  have b := bRow_weight D
  have c := rows_weight D (List.ofFn fun i : Fin (setting D).E.W => i.val)
  have d := weight_natC rQc rB1 (setting D).E.W
  have e := weight_natC rQk rB1 D.K
  have f := weight_natC rVm rB1 (Enum.list (α := ZIdxS D)).length
  have g := weight_natC rVn rB1 (nPI D)
  simp only [List.length_ofFn] at c
  change codeWeight (natC rQc rB1 (2^D.b)) ≤ _ at d
  simp only [simCorrectionC,uC,codeWeight,correctionWeight]
  change _ ≤ 3*(D.N*D.K)+8+(3*(sourceCount D*(D.N*D.K))+D.K*(3*sourceCount D*(D.N*D.K)+6)+8)+
    _ + _ + _ + _ + _ + _ + _ + _
  change codeWeight (uRowsC D.K (rowExponent D) _) ≤ (2^D.b)*_+1 at c
  change codeWeight (natC rVn rB1 (Enum.list (α := PIdxS D)).length) ≤ _ at g
  simp only [show (setting D).E.W = 2^D.b from rfl,nPI] at *
  omega

private theorem correction_degree (b : ℕ) :
    PolyCost (fun n => correctionWeight (dimensions b n)) 10 := by
  obtain ⟨hn,hk,hm,_⟩ := dimBounds b
  have hp := key_coordinate_upper b
  simp only [correctionWeight,sourceCount,fun d => (public_input_lengths d).1,
    ZIdxS,fun d => (correction_source_lengths d).2.1,show ∀ n, (dimensions b n).b = b from fun _ => rfl]
  apply PolyCost.weaken
  · repeat' first | with_reducible assumption | with_reducible exact PolyCost.const _
                  | with_reducible apply PolyCost.add | with_reducible apply PolyCost.mul
  · decide

/-- The adaptive key evaluator reuses the public matrix evaluation, coin sampler and
acceptance code of honest KeyGen. Only the simulated correction adds a new table. -/
theorem evaluatedKey_size (S : ℕ) :
    let b := address S
    PolyCost (fun t => (evaluatedKey (dimensions b (t+1)) S t (boxBits b (t+1)) (acceptRadius b (t+1))).size) 18 := by
  intro b
  let ext := (PolyCost.const 100000).mul (correction_degree b).succIndex
  let estimate := (prepare_size S).add ((sample_program_size b).add ((candidate_try_size b).succIndex.add ext))
  apply estimate.mono
  intro t
  let D := dimensions b (t+1)
  let B := boxBits b (t+1)
  let r := acceptRadius b (t+1)
  have delta := (size_compile_weight (simCorrectionC D (uC D))).trans
    (Nat.mul_le_mul_left _ (correction_weight D))
  change (evaluatedKey D S t B r).size ≤ (compile (KeyMachine.prepare D S t)).size +
    ((KeyMachine.sampleP (nPI D*D.N*B)).size + ((compile (candidateTryC D (t+1) B r)).size +
      100000*correctionWeight D))
  simp only [evaluatedKey,keySampler,evalKeyInput,KeyMachine.prepare,keyPublicCode,
    candidateTryC,simTryKeyC,simProposalKeyC,tryKeyC,proposalKeyC,simProposalC,proposalC,
    MVM.compile,XProg.size_seq]
  omega

private theorem slab_size (S : ℕ) :
    PolyCost (fun t => (compile (simKeyC (dimensions (address S) (t+1)) t)).size) 4 := by
  let k := PolyCost.const
  let fixed := codeWeight seLoadC + codeWeight (seStepK cfA) + codeWeight (seStepK cfV) + codeWeight sePostC + 6
  have mb := (dimBounds (address S)).2.2.1.succIndex
  apply ((k 100000).mul ((((k 3).mul PolyCost.index).add ((k 3).mul mb)).add (k fixed))).mono
  intro t
  apply (size_compile_weight _).trans
  apply Nat.mul_le_mul_left
  let D := dimensions (address S) (t+1)
  have x := weight_natC rCst rBit1 t
  have y := weight_natC seMb rBit1 D.mb
  change codeWeight (simKeyC D t) ≤ 3*t+3*D.mb+fixed
  simp only [fixed,simKeyC,seLoopKC,seSlabC,seEvalC,sePostMC,codeWeight]
  omega

private theorem row_matrix_size (b : ℕ) :
    PolyCost (fun n => (compile (.seq (setXC (dimensions b n)) simXC)).size) 8 := by
  let k := PolyCost.const
  obtain ⟨hn,hk,hm,_⟩ := dimBounds b
  let word := hn.mul hk
  have bField : PolyCost (fun n => LayerFamily.nB (dimensions b n)) 8 := by
    simp only [LayerFamily.nB,codecSize,BCol,Wb,len_fin,len_sum]
    exact (k 2).mul ((hm.add hk).mul word)
  have hField : PolyCost (fun n => LayerFamily.nH (dimensions b n)) 6 := by
    simp only [LayerFamily.nH,codecSize,Jh,Col,Enum.length_prod,len_fin]
    exact (k (b*2)).mul ((k 2).mul (((k 2).mul hk).mul word))
  let estimate := ((((k 3).mul bField).add ((k 3).mul hField)).add ((k (3*2^b)).mul hm)).add (k (13+codeWeight simXC))
  apply ((k 100000).mul estimate).mono
  intro n
  let D := dimensions b n
  apply (size_compile_weight _).trans
  apply Nat.mul_le_mul_left
  have field := weight_readFieldC 14 rxH (LayerFamily.nB D) (LayerFamily.nH D)
  have rows := weight_natC rxTs rB1 (2^D.b*D.mb)
  change codeWeight (.seq (setXC D) simXC) ≤
    3*LayerFamily.nB D+3*LayerFamily.nH D+(3*2^b)*D.mb+(13+codeWeight simXC)
  simp only [setXC,codeWeight,show D.b = b from rfl,Nat.mul_assoc] at *
  omega

/-- Size of the complete VM operating on staged slab packets, including reconstruction
of the trapdoor rows and the key sampler. -/
theorem readyKey_size (S : ℕ) :
    let b := address S
    PolyCost (fun t => (readyKey (dimensions b (t+1)) S t).size) 18 := by
  intro b
  let k := PolyCost.const
  obtain ⟨_,hk,hm,_⟩ := dimBounds b
  let slabs := (hm.add ((k b).mul ((k 2).mul ((k 2).mul hk)))).succIndex
  let stage := (k 100000).mul (((k 3).mul slabs).add (k (3*(b*2^b-2^b)+9)))
  let core := (slab_size S).add ((k 36).add ((row_matrix_size b).succIndex.add
    ((k 36).add ((k 36).add (evaluatedKey_size S)))))
  apply (stage.add core).mono
  intro t
  let D := dimensions b (t+1)
  have prep : (compile (stageRows D b)).size ≤ 100000*(3*(seRestL D).length+(3*(b*2^b-2^b)+9)) := by
    apply (size_compile_weight _).trans
    apply Nat.mul_le_mul_left
    have x := weight_natC 1 rBit1 (b*2^b-2^b)
    have y := weight_natC 1 rBit1 (seRestL D).length
    simp only [stageRows,queryCopies,repAppC,codeWeight]
    omega
  simp only [length_seRestL] at prep
  simp only [readyKey,XProg.size_seq,XProg.size_frame,packetKey_size_eq]
  exact Nat.add_le_add_right prep _

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
