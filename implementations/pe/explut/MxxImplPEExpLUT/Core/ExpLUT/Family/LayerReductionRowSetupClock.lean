import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyDecoderClock
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyFieldClock
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionKeySize

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
open SigabaNeo SigabaNeo.Encode SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog
attribute [local irreducible] PolyCost

private abbrev rowLiterals := Code.seq (.cp rxW rTW) <| .seq (.cp rxTb rTb) <|
  .seq (.cp rxOne rOne) <| .seq (.eqb rxTru rxW rTW) (.eqb rxFal rxTb rxW)
private abbrev rowPrefix := Code.seq rowLiterals (.eqb rB1 rxTb rxW)

private theorem row_unit (l : Fin 105 → ℕ) :
    (compile rowPrefix).lenBoundT l (tR rB1) = 1 := by
  let v := (compile rowLiterals).lenBoundT l
  let e := mkE (fEq rB1 rxTb rxW) (fEq_inj (by decide))
  change (compile (.eqb rB1 rxTb rxW)).lenBoundT v (tR rB1) = 1
  rw [compile,dite_eq_right (by decide : ¬ (rB1 = rxTb ∨ rB1 = rxW ∨ rxTb = rxW))]
  change embedF e v _ (e 2) = 1
  rw [embedF_apply_self]
  rfl

/-- The initialized count tapes take their widths from the original slab templates. -/
theorem row_setup_widths (D : Dims) (l : Fin 105 → ℕ) :
    let v := (compile (setXC D)).lenBoundT l
    v (tR rxTb) = l (tR rTb) ∧ v (tR rxW) = l (tR rTW) := by
  let fields := Code.seq (readFieldC 14 rxH (nB D) (nH D)) (natC rxTs rB1 (2^D.b*D.mb))
  have keep (i : Fin 64) (hi : i = rxTb ∨ i = rxW) :
      fields.writes i = false := by
    change ((readFieldC 14 rxH (nB D) (nH D)).writes i || (natC rxTs rB1 (2^D.b*D.mb)).writes i) = false
    rw [readFieldC_frame _ _ _ _ i (by rcases hi with rfl | rfl <;> decide)
      (by rcases hi with rfl | rfl <;> decide) (by rcases hi with rfl | rfl <;> decide),
      natC_writes _ _ _ i (by rcases hi with rfl | rfl <;> decide)]
    rfl
  constructor
  · exact (XProg.lenBoundT_of_preserves _ _ (preserves_compile fields rxTb (keep _ (Or.inl rfl))) _).trans
      (register_width rowPrefix (tR rxTb) (tR rTb) (by decide +kernel) l)
  · exact (XProg.lenBoundT_of_preserves _ _ (preserves_compile fields rxW (keep _ (Or.inr rfl))) _).trans
      (register_width rowPrefix (tR rxW) (tR rTW) (by decide +kernel) l)

/-- Clock and output widths for installing the public helper field, literals and
unary row count before the simulated X matrix is reconstructed. -/
theorem row_setup_resources (b : ℕ) (l : ℕ → Fin 105 → ℕ) {a : ℕ}
    (input : PolyCost (fun t => supB (l t)) a) :
    let p t := compile (setXC (dimensions b (t+1)))
    ∃ d w, PolyCost (fun t => (p t).timeBoundT (l t)) d ∧
      PolyCost (fun t => supB ((p t).lenBoundT (l t))) w := by
  let D t := dimensions b (t+1)
  let z := (compile rowPrefix).flat.pcount
  let cap t := supB (l t)+z+nB (D t)+nH (D t)+2^b*(D t).mb
  obtain ⟨hn,hk,hm,_⟩ := dimBounds b
  have bf : PolyCost (fun n => nB (dimensions b n)) 8 := by
    simp only [nB,codecSize,BCol,Wb,len_fin,len_sum]
    exact (PolyCost.const 2).mul ((hm.add hk).mul (hn.mul hk))
  have hf : PolyCost (fun n => nH (dimensions b n)) 6 := by
    simp only [nH,codecSize,Jh,Col,Enum.length_prod,len_fin]
    exact (PolyCost.const (b*2)).mul ((PolyCost.const 2).mul (((PolyCost.const 2).mul hk).mul (hn.mul hk)))
  let rows := (PolyCost.const (2^b)).mul hm.succIndex
  have capacity : PolyCost cap _ := ((((input.add (PolyCost.const z)).add bf.succIndex).add hf.succIndex).add rows)
  have free : (compile rowPrefix).flat.LoopFree := by repeat constructor
  obtain ⟨c,read⟩ := row_helper_read_clock
  let work := ((PolyCost.const z).mul (((PolyCost.const 2).mul capacity).add (PolyCost.const 5))).add
    (((PolyCost.const c).mul ((capacity.add (PolyCost.const 1)).pow 2)).add
      ((((PolyCost.const 24).mul rows).add (PolyCost.const 1)).mul (((PolyCost.const 2).mul capacity).add (PolyCost.const 5))))
  have result t :
      (compile (setXC (D t))).timeBoundT (l t) ≤ z*(2*cap t+5) +
        (c*(cap t+1)^2 + (24*(2^b*(D t).mb)+1)*(2*cap t+5)) ∧
      (∀ i, (compile (setXC (D t))).lenBoundT (l t) i ≤ cap t) := by
    let u := (compile rowPrefix).lenBoundT (l t)
    have room : supB (l t)+z ≤ cap t := by dsimp only [cap]; omega
    have fit i : u i ≤ cap t := by
      dsimp only [u]; rw [← XProg.lenBoundT_flat]
      exact (Tape.Prog.lenBoundT_le_pcount _ free _ (le_supB _) i).trans room
    have firstTime := (XProg.timeBoundT_le_flat (compile rowPrefix) (l t)).trans
      (Tape.Prog.timeBoundT_le_pcount _ free _ (le_supB _))
    obtain ⟨rt,rf,one⟩ := read (nB (D t)) (nH (D t)) (cap t)
      (by dsimp only [cap]; omega) (by dsimp only [cap]; omega) u fit (row_unit _).le
    obtain ⟨nt,nf,_⟩ := unary_offset_clock rxTs rB1 (by decide) (cap t) (2^b*(D t).mb)
      (by dsimp only [cap]; omega) _ rf one
    refine ⟨?_,nf⟩
    have seqTime (p q : Code) (v) : (compile (.seq p q)).timeBoundT v =
        (compile p).timeBoundT v + (compile q).timeBoundT ((compile p).lenBoundT v) := rfl
    have seqOut (p q : Code) (v) : (compile (.seq p q)).lenBoundT v =
        (compile q).lenBoundT ((compile p).lenBoundT v) := rfl
    have total := Nat.add_le_add (firstTime.trans (Nat.mul_le_mul_left _ (show
      2*(supB (l t)+(compile rowPrefix).flat.pcount)+5 ≤ 2*cap t+5 by change 2*(supB (l t)+z)+5 ≤ _; omega)))
      (Nat.add_le_add rt nt)
    simpa only [setXC,rowPrefix,rowLiterals,seqTime,seqOut,u,z,rxH,show (D t).b = b from rfl,Nat.add_assoc] using total
  exact ⟨_,_,work.mono fun t => (result t).1,capacity.mono fun t => Finset.sup_le fun i _ => (result t).2 i⟩

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
