import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionTransposeClock

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog

/-- Polynomial VM clock and output widths on every polynomial-width input
whose unary literal register has at most one bit. -/
private def Stage (p : ℕ → Code) : Prop :=
  ∀ (l : ℕ → Fin 105 → ℕ) {a : ℕ}, PolyCost (fun t => supB (l t)) a →
    (∀ t, l t (tR rBit1) ≤ 1) → ∃ d b,
      PolyCost (fun t => (compile (p t)).timeBoundT (l t)) d ∧
        PolyCost (fun t => supB ((compile (p t)).lenBoundT (l t))) b

private theorem Stage.seq {p q : ℕ → Code} (hp : Stage p) (hq : Stage q)
    (keep : ∀ t, (p t).writes rBit1 = false) : Stage (fun t => .seq (p t) (q t)) := by
  intro l a bound unit
  obtain ⟨_,_,first,ls⟩ := hp l bound unit
  obtain ⟨_,_,second,out⟩ := hq _ ls (fun t => (XProg.lenBoundT_of_preserves _ _
    (preserves_compile _ _ (keep t)) _).le.trans (unit t))
  exact ⟨_,_,first.add second,out⟩

private theorem stableStage (p : Code) (ng : (compile p).flat.NoGrow) : Stage (fun _ => p) := by
  intro l a bound _
  let flat := (compile p).flat
  let t := (PolyCost.const flat.tbC).mul ((bound.add (PolyCost.const 1)).pow flat.tbD)
  have h n := nongrowing_clock p flat.tbD ng le_rfl (l n) (le_supB _)
  exact ⟨_,_,t.mono fun n => (h n).1,bound.mono fun n => Finset.sup_le fun i _ => (h n).2 i⟩

private theorem appStage (r s : Fin 64) : Stage (fun _ => .app r s) := by
  intro l a bound _
  let cap := bound.add bound
  let time := (((PolyCost.const 4).mul bound).add (PolyCost.const 6)).mul (((PolyCost.const 2).mul cap).add (PolyCost.const 5))
  have h t := append_register_clock r s (l t) (M := supB (l t)+supB (l t))
    (fun i => (le_supB _ i).trans (Nat.le_add_right ..)) (Nat.add_le_add (le_supB ..) (le_supB ..))
  exact ⟨_,_,time.mono fun t => (h t).1.trans (by gcongr; exact le_supB ..),
    cap.mono fun t => Finset.sup_le fun i _ => (h t).2.1 i⟩

private theorem natStage (r : Fin 64) (hr : r ≠ rBit1) (n : ℕ → ℕ) {e : ℕ}
    (cost : PolyCost n e) : Stage (fun t => natC r rBit1 (n t)) := by
  intro l a bound unit
  let cap := bound.add cost
  let time := (((PolyCost.const 24).mul cost).add (PolyCost.const 1)).mul (((PolyCost.const 2).mul cap).add (PolyCost.const 5))
  have h t := unary_offset_clock r rBit1 hr (supB (l t)+n t) (n t) (Nat.le_add_left ..)
    (l t) (fun i => (le_supB _ i).trans (Nat.le_add_right ..)) (unit t)
  exact ⟨_,_,time.mono fun t => (h t).1,cap.mono fun t => Finset.sup_le fun i _ => (h t).2.1 i⟩

private theorem replicateStage (counter dst src : Fin 64) (keep : (.app dst src : Code).writes src = false) :
    Stage (fun _ => repAppC counter dst src) := by
  intro l a bound _
  let k := PolyCost.const
  let cap := bound.add (bound.mul bound)
  let body := (((k 4).mul bound).add (k 6)).mul (((k 2).mul cap).add (k 5))
  let clock := (bound.mul (((((k 2).mul cap).add (k 3)).add body).add (k 1))).add (k 2)
  have cert t :=
    let L := supB (l t)
    let M := L+L*L
    let T := (4*L+6)*(2*M+5)
    append_loop_clock counter dst (.app dst src) M L T (fun v => v (tR src) ≤ L)
      (fun hv h => (hv _).trans h)
      (fun v fit lim room => by
        obtain ⟨tm,space,out⟩ := append_register_clock dst src v fit ((Nat.add_le_add_left lim _).trans room)
        exact ⟨tm.trans (Nat.mul_le_mul_right _ (Nat.add_le_add_right (Nat.mul_le_mul_left 4 lim) _)),
          space,(XProg.lenBoundT_of_preserves _ _ (preserves_compile _ _ keep) v).le.trans lim,
          out.trans (Nat.add_le_add_left lim _)⟩)
      (l t) (fun i => (le_supB _ i).trans (Nat.le_add_right ..)) (le_supB ..)
      (Nat.add_le_add (le_supB ..) (Nat.mul_le_mul_right L (le_supB ..)))
  exact ⟨_,_,clock.mono fun t => (cert t).1.trans (Nat.add_le_add_right (Nat.mul_le_mul_right _ (le_supB ..)) _),
    cap.mono fun t => Finset.sup_le fun i _ => (cert t).2.1 i⟩

/-- A counted copy of fixed-width chunks. The prefix sets the scratch width
from the template and leaves the accumulator width unchanged on every round. -/
private theorem chunkStage (cnt dst tmp tmpl : Fin 64) (p q : Code)
    (ng : (compile (.seq p q)).flat.NoGrow)
    (scratch : (compile (.seq p q)).flat.widthSource (tR tmp) = some (tR tmpl))
    (acc : (compile (.seq p q)).flat.widthSource (tR dst) = some (tR dst))
    (keep : (Code.seq p (.seq q (.app dst tmp))).writes tmpl = false) :
    Stage (fun _ => .rep cnt (.seq p (.seq q (.app dst tmp)))) := by
  intro l a bound _
  let k := PolyCost.const
  let cap := bound.add (bound.mul bound)
  let flat := (compile (.seq p q)).flat
  let scan := (k flat.tbC).mul ((cap.add (k 1)).pow flat.tbD)
  let step := scan.add ((((k 4).mul bound).add (k 6)).mul (((k 2).mul cap).add (k 5)))
  let clock := (bound.mul (((((k 2).mul cap).add (k 3)).add step).add (k 1))).add (k 2)
  have cert t :=
    let L := supB (l t)
    let M := L+L*L
    let C := flat.tbC*(M+1)^flat.tbD + (4*L+6)*(2*M+5)
    append_loop_clock cnt dst (.seq p (.seq q (.app dst tmp))) M L C (fun v => v (tR tmpl) ≤ L)
      (fun hv h => (hv _).trans h)
      (fun v fit h room => by
        let u := (compile (.seq p q)).lenBoundT v
        have hd : u (tR dst) = v (tR dst) := register_width (.seq p q) _ _ acc v
        have hx : u (tR tmp) ≤ L := (register_width (.seq p q) _ _ scratch v).le.trans h
        obtain ⟨time,space⟩ := nongrowing_clock (.seq p q) flat.tbD ng le_rfl v fit
        obtain ⟨append,out,width⟩ := append_register_clock dst tmp u space
          ((Nat.add_le_add hd.le hx).trans room)
        refine ⟨?_,out,
          (XProg.lenBoundT_of_preserves _ _ (preserves_compile _ _ keep) _).le.trans h,
          width.trans (Nat.add_le_add hd.le hx)⟩
        change _ + (_ + _) ≤ _
        rw [← Nat.add_assoc]
        exact Nat.add_le_add time (append.trans (by gcongr)))
      (l t) (fun i => (le_supB _ i).trans (Nat.le_add_right ..)) (le_supB ..)
      (Nat.add_le_add (le_supB ..) (Nat.mul_le_mul_right L (le_supB ..)))
  exact ⟨_,_,clock.mono fun t => (cert t).1.trans (Nat.add_le_add_right (Nat.mul_le_mul_right _ (le_supB ..)) _),
    cap.mono fun t => Finset.sup_le fun i _ => (cert t).2.1 i⟩

/-- Loading one simulated slab has polynomial clock and output widths,
including both counted stream reads into growing destinations. -/
theorem slabLoad_resources (l : ℕ → Fin 105 → ℕ) {a : ℕ}
    (input : PolyCost (fun t => supB (l t)) a) (unit : ∀ t, l t (tR rBit1) ≤ 1) :
    ∃ d b, PolyCost (fun t => (compile seLoadC).timeBoundT (l t)) d ∧
      PolyCost (fun t => supB ((compile seLoadC).lenBoundT (l t))) b := by
  have proof : Stage (fun _ => seLoadC) := by
    unfold seLoadC sePopsC sePopC
    repeat' first
      | apply Stage.seq _ _ (by intro; decide +kernel)
      | exact stableStage _ (by decide +kernel)
      | exact appStage _ _
      | exact chunkStage _ _ _ seTRec _ _ (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel)
      | exact chunkStage _ _ _ rT2KNK _ _ (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel)
  exact proof l input unit

private abbrev twice := Code.seq (.app rtN rT2K) (.app rtN rT2K)

private theorem doubleRows : Stage (fun _ => .rep sePC twice) := by
  intro l a bound _
  let c := PolyCost.const
  let row := (c 2).mul bound
  let cap := bound.add (bound.mul row)
  let copy := (((c 4).mul bound).add (c 6)).mul (((c 2).mul cap).add (c 5))
  let clk := (bound.mul (((((c 2).mul cap).add (c 3)).add (copy.add copy)).add (c 1))).add (c 2)
  have cert t :=
    let L := supB (l t)
    let M := L+L*(2*L)
    let T := (4*L+6)*(2*M+5)
    append_loop_clock sePC rtN twice M (2*L) (T+T) (fun v => v (tR rT2K) ≤ L)
      (fun h hv => (h _).trans hv)
      (fun v fit src room => by
        let p := Code.app rtN rT2K
        let x := (compile p).lenBoundT v
        have small : x (tR rT2K) ≤ L := (register_width p _ _ (by decide +kernel) v).le.trans src
        have firstRoom : v (tR rtN)+v (tR rT2K) ≤ M := by omega
        obtain ⟨ta,xf,w⟩ := append_register_clock rtN rT2K v fit firstRoom
        have wx : x (tR rtN) ≤ v (tR rtN)+L := w.trans (Nat.add_le_add_left src _)
        have finalRoom : x (tR rtN)+x (tR rT2K) ≤ v (tR rtN)+2*L :=
          (Nat.add_le_add wx small).trans (by omega)
        obtain ⟨tb,out,wy⟩ := append_register_clock rtN rT2K x xf (finalRoom.trans room)
        exact ⟨Nat.add_le_add (ta.trans (by dsimp only [T]; gcongr)) (tb.trans (by dsimp only [T]; gcongr)),out,
          (register_width twice _ _ (by decide +kernel) v).le.trans src,wy.trans finalRoom⟩)
      (l t) (fun i => (le_supB _ i).trans (Nat.le_add_right ..)) (le_supB ..)
      (Nat.add_le_add (le_supB ..) (Nat.mul_le_mul_right _ (le_supB ..)))
  exact ⟨_,_,clk.mono fun t => (cert t).1.trans (Nat.add_le_add_right (Nat.mul_le_mul_right _ (le_supB ..)) _),
    cap.mono fun t => Finset.sup_le fun i _ => (cert t).2.1 i⟩

private theorem splitRows : Stage (fun _ => seSplitC) := by
  unfold seSplitC sePopsC sePopC
  repeat' first
    | apply Stage.seq _ _ (by intro; decide +kernel)
    | exact stableStage _ (by decide +kernel)
    | exact replicateStage _ _ _ (by decide +kernel)
    | exact chunkStage _ _ _ rT2KNK _ _ (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel)

private theorem remainderRows : Stage (fun _ => seRtC) := by
  unfold seRtC
  repeat' first
    | apply Stage.seq _ _ (by intro; decide +kernel)
    | exact stableStage _ (by decide +kernel)
    | exact replicateStage _ _ _ (by decide +kernel)

set_option maxHeartbeats 2400000 in
set_option maxRecDepth 8000 in
/-- Resource contract for post-processing both slab families. The input
template has at most W rows, and the initial pass copies it to the counter. -/
theorem postRows_resources (W : ℕ) (l : ℕ → Fin 105 → ℕ) {a : ℕ}
    (input : PolyCost (fun t => supB (l t)) a) (unit : ∀ t, l t (tR rBit1) ≤ 1)
    (rows : ∀ t, l t (tR rTW) ≤ W) :
    ∃ d b, PolyCost (fun t => (compile sePostC).timeBoundT (l t)) d ∧
      PolyCost (fun t => supB ((compile sePostC).lenBoundT (l t))) b := by
  let init := seSplitC.seq ((Code.clr rxRh).seq ((Code.cp rtN seMb).seq ((Code.cp rtW rTW).seq seRtC)))
  let mid := (Code.cp rtQ sePB).seq (seNBC.seq seRtC)
  have initCert : Stage (fun _ => init) := by
    dsimp only [init]
    apply Stage.seq splitRows _ (by intro; decide)
    apply Stage.seq (stableStage _ (by decide +kernel)) _ (by intro; decide)
    apply Stage.seq (stableStage _ (by decide +kernel)) _ (by intro; decide)
    exact Stage.seq (stableStage _ (by decide +kernel)) remainderRows (by intro; decide)
  have midCert : Stage (fun _ => mid) := by
    dsimp only [mid,seNBC]
    repeat' first
      | exact remainderRows
      | exact doubleRows
      | apply Stage.seq _ _ (by intro; decide +kernel)
      | exact stableStage _ (by decide +kernel)
  let x t := (compile init).lenBoundT (l t)
  let y t := (compile transC).lenBoundT (x t)
  let z t := (compile mid).lenBoundT (y t)
  obtain ⟨_,_,first,fx⟩ := initCert l input unit
  have rx t : x t (tR rtW) ≤ W := (register_width init _ _ (by decide +kernel) (l t)).le.trans (rows t)
  obtain ⟨_,_,ta,fy⟩ := transpose_resources W x fx rx
  have literal t : y t (tR rBit1) ≤ 1 :=
    (register_width (init.seq transC) _ _ (by decide +kernel) (l t)).le.trans (unit t)
  obtain ⟨_,_,tm,fz⟩ := midCert y fy literal
  have rz t : z t (tR rtW) ≤ W :=
    (register_width (transC.seq mid) _ _ (by decide +kernel) (x t)).le.trans (rx t)
  obtain ⟨_,_,tb,out⟩ := transpose_resources W z fz rz
  refine ⟨_,_,(((first.add ta).add tm).add tb).mono fun t => ?_,out⟩
  let time (p : Code) (v : Fin 105 → ℕ) := (compile p).timeBoundT v
  have seq (p q : Code) (v) : time (.seq p q) v = time p v+time q ((compile p).lenBoundT v) := rfl
  change time sePostC _ ≤ time init _ + time transC _ + time mid _ + time transC _
  have outSeq (p q : Code) (v) : (compile (.seq p q)).lenBoundT v = (compile q).lenBoundT ((compile p).lenBoundT v) := rfl
  simp only [sePostC,init,mid,x,y,z,seq,outSeq,Nat.add_assoc,le_refl]

/-- The slab evaluator includes the dimension-dependent unary matrix count.
After the slab loop, both transpositions and their input preparation have
polynomial overhead on the actual output of that loop. -/
theorem simulatedMatrix_resources (S : ℕ) (l : ℕ → Fin 105 → ℕ) {c w : ℕ}
    (clock : PolyCost (fun t => (compile (seLoopKC t)).timeBoundT (l t)) c)
    (space : PolyCost (fun t => supB ((compile (seLoopKC t)).lenBoundT (l t))) w)
    (unit : ∀ t, l t (tR rBit1) ≤ 1) (rows : ∀ t, l t (tR rTW) ≤ 2^address S) :
    let p t := compile (simKeyC (dimensions (address S) (t+1)) t)
    ∃ d b, PolyCost (fun t => (p t).timeBoundT (l t)) d ∧
      PolyCost (fun t => supB ((p t).lenBoundT (l t))) b := by
  let count t := (dimensions (address S) (t+1)).mb
  let loop t := compile (seLoopKC t)
  let prep t := compile (natC seMb rBit1 (count t))
  let x t := (loop t).lenBoundT (l t)
  let y t := (prep t).lenBoundT (x t)
  have keep (r : Fin 64) (cn : seConstR r = true) (ne : r ≠ seLoopC) (t : ℕ) :
      x t (tR r) = l t (tR r) := by
    apply XProg.lenBoundT_of_preserves _ _ (preserves_compile _ _ _)
    simp [seLoopKC,Code.writes,seSlabC_const t r cn,Ne.symm ne]
  obtain ⟨_,_,time,cap⟩ := natStage seMb (by decide) count (dimBounds (address S)).2.2.1.succIndex x space
    (fun t => (keep _ (by decide) (by decide) t).le.trans (unit t))
  have saved (r : Fin 64) (ne : r ≠ seMb) (t : ℕ) : y t (tR r) = x t (tR r) :=
    XProg.lenBoundT_of_preserves _ _ (preserves_compile _ _ (natC_writes _ _ _ _ ne)) _
  obtain ⟨_,_,post,out⟩ := postRows_resources (2^address S) y cap
    (fun t => ((saved _ (by decide) t).trans (keep _ (by decide) (by decide) t)).le.trans (unit t))
    (fun t => ((saved _ (by decide) t).trans (keep _ (by decide) (by decide) t)).le.trans (rows t))
  exact ⟨_,_,clock.add (time.add post),out⟩

theorem stageRows_resources (S : ℕ) (l : ℕ → Fin 105 → ℕ) {a : ℕ} (bound : PolyCost (fun t => supB (l t)) a)
    (unit : ∀ t, l t (tR rBit1) ≤ 1) :
    let p t := compile (stageRows (dimensions (address S) (t+1)) (address S))
    ∃ d b, PolyCost (fun t => (p t).timeBoundT (l t)) d ∧
      PolyCost (fun t => supB ((p t).lenBoundT (l t))) b := by
  let b := address S
  let D t := dimensions b (t+1)
  let k := PolyCost.const
  obtain ⟨_,K,M,_⟩ := dimBounds b
  have count : PolyCost (fun t => (seRestL (D t)).length) 4 := by
    simp only [length_seRestL]
    exact (M.add ((k b).mul ((k 2).mul ((k 2).mul K)))).succIndex
  have copies : Stage (fun t => queryCopies b (seRestL (D t)).length) := by
    apply Stage.seq (stableStage (.cp 0 rCs) (by decide +kernel)) _ (by intro; decide)
    apply Stage.seq (natStage 1 (by decide) _ (k (b*2^b-2^b))) _ (fun _ => natC_writes 1 rBit1 _ rBit1 (by decide))
    apply Stage.seq (appStage 0 1) _ (by intro; decide)
    apply Stage.seq (stableStage (.clr rCs) (by decide +kernel)) _ (by intro; decide)
    exact Stage.seq (natStage 1 (by decide) _ count) (replicateStage 1 rCs 0 (by decide)) (fun _ => natC_writes 1 rBit1 _ rBit1 (by decide))
  exact Stage.seq copies (stableStage (.cp rAinS 2) (by decide +kernel)) (fun t => by
    simp only [queryCopies,repAppC,Code.writes,natC_writes_eq]; decide) l bound unit

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
