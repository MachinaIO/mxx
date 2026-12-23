import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyCandidateEntry
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerBoxBudget

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog

set_option maxHeartbeats 2000000
set_option maxRecDepth 8000

private abbrev Out (p : Code) := (compile p).lenBoundT
private abbrev T (p : Code) := (compile p).timeBoundT
private abbrev Fits (l : Fin 105 → ℕ) (M : ℕ) := ∀ i, l i ≤ M
private abbrev takeBits := Code.seq (.cp rDx rTBk) (.mv rDx rCoin rTBk)

theorem register_width (p : Code) (i j : Fin 105) (cert : (compile p).flat.widthSource i = some j)
    (l : Fin 105 → ℕ) : Out p l i = l j := by
  rw [show Out p l = (compile p).flat.lenBoundT l from (XProg.lenBoundT_flat ..).symm]
  exact Tape.Prog.widthSource_sound _ _ _ _ cert

private theorem seq_clock (p q : Code) (l) : T (.seq p q) l = T p l + T q (Out p l) := rfl
private theorem seq_out (p q : Code) (l) : Out (.seq p q) l = Out q (Out p l) := rfl

/-- Each coefficient extends the ring-word accumulator by at most the sum of the
two initialized template widths. All intermediate tape capacities respect the same ceiling. -/
private noncomputable def coefficientBudget (D : Dims) (M : ℕ) :=
  BoxBudget.counterBudget D M rTBk takeBits + (4*D.K+6)*(2*M+5) + (4*D.K+6)*(2*M+5)

theorem key_decoder_coefficient (D : Dims) (M : ℕ) (l : Fin 105 → ℕ) (hl : Fits l M)
    (shape : BoxBudget.Templates D l) (bits : l (tR rTBk) ≤ D.K) (padding : l (tR rTKmB) ≤ D.K)
    (room : l (tR rDw) + l (tR rTBk) + l (tR rTKmB) ≤ M) :
    T decBody l ≤ coefficientBudget D M ∧
      Fits (Out decBody l) M ∧
      Out decBody l (tR rDw) ≤ l (tR rDw)+l (tR rTBk)+l (tR rTKmB) := by
  let q := (compile takeBits).flat
  let v := Out takeBits l
  let y := Out (.app rDw rDx) v
  have ng : q.NoGrow := by decide +kernel
  have fit : Fits v M := by
    change Fits ((compile takeBits).lenBoundT l) M
    rw [← XProg.lenBoundT_flat]
    exact Tape.Sym.lenBoundT_le_const _ ng hl
  have start := BoxBudget.counter_le D M rTBk takeBits l shape hl bits
  have acc : v (tR rDw) = l (tR rDw) := register_width takeBits _ _ (by decide +kernel) _
  have size : v (tR rDx) = l (tR rTBk) := register_width takeBits _ _ (by decide +kernel) _
  have pad : y (tR rTKmB) = l (tR rTKmB) :=
    (register_width (.app rDw rDx) _ (tR rTKmB) (by decide +kernel) v).trans (register_width takeBits _ _ (by decide +kernel) l)
  obtain ⟨t1,h1,s1⟩ := append_register_clock rDw rDx v fit (by rw [acc,size]; omega)
  have len : y (tR rDw) ≤ l (tR rDw)+l (tR rTBk) := s1.trans_eq (congrArg₂ Nat.add acc size)
  obtain ⟨t2,h2,s2⟩ := append_register_clock rDw rTKmB y h1 (by rw [pad]; omega)
  have clock : T decBody l = T takeBits l+T (.app rDw rDx) v+T (.app rDw rTKmB) y := by
    simp only [decBody,takeBits,v,y,seq_clock,seq_out,Nat.add_assoc]
  refine ⟨?_,h2,s2.trans ((Nat.add_le_add len pad.le))⟩
  rw [clock]
  exact Nat.add_le_add (Nat.add_le_add start (t1.trans (Nat.mul_le_mul_right _
    (Nat.add_le_add_right (Nat.mul_le_mul_left 4 (size.le.trans bits)) 6))))
    (t2.trans (Nat.mul_le_mul_right _ (Nat.add_le_add_right (Nat.mul_le_mul_left 4 (pad.le.trans padding)) 6)))

/-- Charge a counted VM loop while its accumulator grows by at most one bounded
chunk per iteration. The other loop invariants are downward closed tape bounds. -/
theorem append_loop_clock_bounded (counter acc : Fin 64) (p : Code) (M R C limit : ℕ)
    (I : (Fin 105 → ℕ) → Prop)
    (down : ∀ {v z}, (∀ i, z i ≤ v i) → I v → I z)
    (body : ∀ v, Fits v M → I v → v (tR acc)+R ≤ limit →
      T p v ≤ C ∧ Fits (Out p v) M ∧ I (Out p v) ∧ Out p v (tR acc) ≤ v (tR acc)+R)
    (l : Fin 105 → ℕ) (hl : Fits l M) (hi : I l)
    (room : l (tR acc)+l (tR counter)*R ≤ limit) :
    T (.rep counter p) l ≤ l (tR counter)*(2*M+3+C+1)+2 ∧
      Fits (Out (.rep counter p) l) M ∧
      Out (.rep counter p) l (tR acc) ≤ l (tR acc)+l (tR counter)*R := by
  let n := l (tR counter)
  let step := XProg.loopStepT (tR counter) (compile p)
  let ok (v : Fin 105 → ℕ) j := Fits v M ∧ I v ∧ v (tR acc) ≤ l (tR acc)+j*R
  have before (v) (j : ℕ) (hj : j < n) (hv : ok v j) :=
    let hz := tailB_le (tR counter) v
    body (tailB (tR counter) v) (fun i => (hz i).trans (hv.1 i)) (down hz hv.2.1)
      (calc _ ≤ l (tR acc)+j*R+R := Nat.add_le_add_right ((hz _).trans hv.2.2) _
            _ = l (tR acc)+(j+1)*R := by rw [Nat.succ_mul,Nat.add_assoc]
            _ ≤ limit := (Nat.add_le_add_left (Nat.mul_le_mul_right R hj) _).trans room)
  have inv (j : ℕ) (hj : j ≤ n) : ok (step^[j] l) j := by
    induction j with
    | zero => exact ⟨hl,hi,by simp⟩
    | succ j ih =>
      let v := step^[j] l
      have hv := ih (by omega)
      obtain ⟨_,fit,keep,len⟩ := before v j hj hv
      rw [Function.iterate_succ_apply']
      exact ⟨fit,keep,len.trans ((Nat.add_le_add_right ((tailB_le _ v _).trans hv.2.2) _).trans_eq
        (by rw [Nat.succ_mul,Nat.add_assoc]))⟩
  refine ⟨XProg.timeBoundT_loop_le (tR counter) (compile p) l (R := 2*M+3+C) (fun j hj => ?_),
    Tape.iterSupT_le (g := step) (fun j hj => (inv j hj).1),?_⟩
  · let v := step^[j] l
    have hv := inv j hj.le
    exact Nat.add_le_add (Nat.add_le_add_right (Nat.mul_le_mul_left 2 (Tape.Prog.supB_le_of hv.1)) 3) (before v j hj hv).1
  · change (Finset.range (n+1)).sup (fun j => (step^[j] l) (tR acc)) ≤ _
    apply Finset.sup_le
    intro j hj
    have h : j ≤ n := by have := Finset.mem_range.mp hj; omega
    exact (inv j h).2.2.trans (Nat.add_le_add_left (Nat.mul_le_mul_right R h) _)

theorem append_loop_clock (counter acc : Fin 64) (p : Code) (M R C : ℕ)
    (I : (Fin 105 → ℕ) → Prop)
    (down : ∀ {v z}, (∀ i, z i ≤ v i) → I v → I z)
    (body : ∀ v, Fits v M → I v → v (tR acc)+R ≤ M →
      T p v ≤ C ∧ Fits (Out p v) M ∧ I (Out p v) ∧ Out p v (tR acc) ≤ v (tR acc)+R)
    (l : Fin 105 → ℕ) (hl : Fits l M) (hi : I l)
    (room : l (tR acc)+l (tR counter)*R ≤ M) :
    T (.rep counter p) l ≤ l (tR counter)*(2*M+3+C+1)+2 ∧
      Fits (Out (.rep counter p) l) M ∧
      Out (.rep counter p) l (tR acc) ≤ l (tR acc)+l (tR counter)*R :=
  append_loop_clock_bounded counter acc p M R C M I down body l hl hi room

/-- All coefficients of one proposal word, including repeated tape scans. -/
theorem key_decoder_word_loop (D : Dims) (M B P : ℕ) (l : Fin 105 → ℕ) (fit : Fits l M)
    (shape : BoxBudget.Templates D l) (hB : B ≤ D.K) (hP : P ≤ D.K)
    (bits : l (tR rTBk) ≤ B) (pad : l (tR rTKmB) ≤ P)
    (room : l (tR rDw)+l (tR AdvancedEncryption.ExpLUT.Prog.rDn)*(B+P) ≤ M) :
    let C := coefficientBudget D M
    T (.rep AdvancedEncryption.ExpLUT.Prog.rDn decBody) l ≤ l (tR AdvancedEncryption.ExpLUT.Prog.rDn)*(2*M+3+C+1)+2 ∧
    Fits (Out (.rep AdvancedEncryption.ExpLUT.Prog.rDn decBody) l) M ∧
    Out (.rep AdvancedEncryption.ExpLUT.Prog.rDn decBody) l (tR rDw) ≤ l (tR rDw)+l (tR AdvancedEncryption.ExpLUT.Prog.rDn)*(B+P) := by
  let I (v : Fin 105 → ℕ) := v (tR rTBk) ≤ B ∧ v (tR rTKmB) ≤ P ∧ BoxBudget.Templates D v
  apply append_loop_clock AdvancedEncryption.ExpLUT.Prog.rDn rDw decBody M (B+P) _ I _ _ l fit ⟨bits,pad,shape⟩ room
  · exact fun h hv => ⟨(h _).trans hv.1,(h _).trans hv.2.1,hv.2.2.down h⟩
  · intro v hv hi room'
    have ⟨b,p,sh⟩ := hi
    have lim : v (tR rDw)+v (tR rTBk)+v (tR rTKmB) ≤ v (tR rDw)+(B+P) := by omega
    obtain ⟨time,cap,len⟩ := key_decoder_coefficient D M v hv sh (b.trans hB) (p.trans hP) (lim.trans room')
    exact ⟨time,cap,⟨(register_width decBody _ _ (by decide +kernel) v).le.trans b,
      (register_width decBody _ _ (by decide +kernel) v).le.trans p,sh.after decBody⟩,len.trans lim⟩

private abbrev headC := Code.seq (.clr rDw) (.cp AdvancedEncryption.ExpLUT.Prog.rDn rTN)
private abbrev wordLoop := Code.rep AdvancedEncryption.ExpLUT.Prog.rDn decBody
private abbrev subtractC := Code.op .sub rDo rDw rC2

theorem nongrowing_clock (p : Code) (d : ℕ) (ng : (compile p).flat.NoGrow) (dep : (compile p).flat.tbD ≤ d)
    (l : Fin 105 → ℕ) (hl : Fits l M) : T p l ≤ (compile p).flat.tbC*(M+1)^d ∧ Fits (Out p l) M := by
  let q := (compile p).flat
  refine ⟨(XProg.timeBoundT_le_flat _ _).trans ((Tape.Prog.timeBoundT_le_timeBound q l).trans
    ((Tape.Prog.timeBound_le q ng _).trans (Nat.mul_le_mul_left _
      ((Nat.pow_le_pow_left (Nat.succ_le_succ (Tape.Prog.supB_le_of hl)) _).trans
        (Nat.pow_le_pow_right (by omega) dep))))),?_⟩
  rw [show Out p l = q.lenBoundT l from (XProg.lenBoundT_flat ..).symm]
  exact Tape.Sym.lenBoundT_le_const q ng hl

private noncomputable def wordClock (D : Dims) (M N : ℕ) :=
  (compile headC).flat.tbC*(M+1) +
    (N*(2*M+3+coefficientBudget D M+1)+2) +
    BoxBudget.fixedBudget D M subtractC

private theorem decode_word (D : Dims) (M N B P : ℕ) (l : Fin 105 → ℕ) (hl : Fits l M)
    (shape : BoxBudget.Templates D l) (hB : B ≤ D.K) (hP : P ≤ D.K)
    (n : l (tR rTN) ≤ N) (b : l (tR rTBk) ≤ B) (pad : l (tR rTKmB) ≤ P)
    (room : N*(B+P) ≤ M) :
    T decC l ≤ wordClock D M N ∧ Fits (Out decC l) M ∧ Out decC l (tR rDo) = l 37 := by
  let v := Out headC l
  let y := Out wordLoop v
  obtain ⟨start,cap⟩ := nongrowing_clock headC 1 (by decide +kernel) (by decide +kernel) l hl
  rw [pow_one] at start
  have zero : v (tR rDw) = 0 := by
    change Out (.cp AdvancedEncryption.ExpLUT.Prog.rDn rTN) (Out (.clr rDw) l) (tR rDw) = 0
    rw [register_width _ _ (tR rDw) (by decide +kernel)]
    change Function.update l (tR rDw) 0 (tR rDw) = 0
    exact Function.update_self ..
  have count : v (tR AdvancedEncryption.ExpLUT.Prog.rDn) ≤ N := (register_width headC _ (tR rTN) (by decide +kernel) l).le.trans n
  obtain ⟨loop,fit,_⟩ := key_decoder_word_loop D M B P v cap (shape.after headC) hB hP
    ((register_width headC _ (tR rTBk) (by decide +kernel) l).le.trans b)
    ((register_width headC _ (tR rTKmB) (by decide +kernel) l).le.trans pad)
    (by rw [zero,Nat.zero_add]; exact (Nat.mul_le_mul_right _ count).trans room)
  obtain ⟨sub,out⟩ := nongrowing_clock subtractC 3 (by decide +kernel) (by decide +kernel) y fit
  have clock : T decC l = T headC l + T wordLoop v + T subtractC y := by
    simp only [decC,headC,wordLoop,subtractC,v,y,seq_clock,seq_out,Nat.add_assoc]
  have keeps (p : Code) (z : Fin 105 → ℕ) : Out p z 37 = z 37 :=
    XProg.lenBoundT_of_preserves _ _ (compile_preserves_word p) z
  rw [clock]
  exact ⟨Nat.add_le_add (Nat.add_le_add start (loop.trans (Nat.add_le_add_right (Nat.mul_le_mul_right _ count) 2)))
    (BoxBudget.fixed_le D M subtractC y ((shape.after headC).after wordLoop) fit),
    out,(register_width subtractC (tR rDo) 37 (by decide +kernel) y).trans ((keeps wordLoop v).trans (keeps headC l))⟩
/-- The outer counted loop appends one normalized ring word for each proposal
coordinate. Its capacity includes the whole queue even at the last iteration. -/
theorem key_decoder_queue (D : Dims) (M N B P R : ℕ) (l : Fin 105 → ℕ) (hl : Fits l M)
    (shape : BoxBudget.Templates D l) (hB : B ≤ D.K) (hP : P ≤ D.K)
    (n : l (tR rTN) ≤ N) (b : l (tR rTBk) ≤ B) (pad : l (tR rTKmB) ≤ P)
    (word : l 37 ≤ R) (inner : N*(B+P) ≤ M) (queue : l (tR rDqn)*R ≤ M) :
    let C := wordClock D M N + (4*R+6)*(2*M+5)
    T decQC l ≤ (compile (.clr rDq)).flat.tbC*(M+1) + (l (tR rDqn)*(2*M+3+C+1)+2) ∧
      Fits (Out decQC l) M ∧ Out decQC l (tR rDq) ≤ l (tR rDqn)*R := by
  intro C
  let clr := Code.clr rDq
  let u := Out clr l
  have zero : u (tR rDq) = 0 := by
    change Function.update l (tR rDq) 0 (tR rDq) = 0
    exact Function.update_self ..
  have same (r : Fin 64) (h : clr.writes r = false) : u (tR r) = l (tR r) :=
    XProg.lenBoundT_of_preserves _ _ (preserves_compile clr r h) l
  have count := same rDqn (by decide +kernel)
  obtain ⟨start,cap⟩ := nongrowing_clock clr 1 (by decide +kernel) (by decide +kernel) l hl
  rw [pow_one] at start
  let I (v : Fin 105 → ℕ) := v (tR rTN) ≤ N ∧ v (tR rTBk) ≤ B ∧ v (tR rTKmB) ≤ P ∧ v 37 ≤ R ∧ BoxBudget.Templates D v
  have init : I u := ⟨(same rTN (by decide +kernel)).le.trans n,(same rTBk (by decide +kernel)).le.trans b,
    (same rTKmB (by decide +kernel)).le.trans pad,(XProg.lenBoundT_of_preserves _ _ (compile_preserves_word clr) l).le.trans word,shape.after clr⟩
  obtain ⟨time,space,len⟩ := append_loop_clock rDqn rDq decQBody M R C I
    (fun h hv => ⟨(h _).trans hv.1,(h _).trans hv.2.1,(h _).trans hv.2.2.1,(h _).trans hv.2.2.2.1,hv.2.2.2.2.down h⟩)
    (fun v fit state room => by
      let y := Out decC v
      obtain ⟨head,hfit,size⟩ := decode_word D M N B P v fit state.2.2.2.2 hB hP state.1 state.2.1 state.2.2.1 inner
      have kept : y (tR rDq) = v (tR rDq) := XProg.lenBoundT_of_preserves _ _ (preserves_compile decC rDq (by decide +kernel)) v
      have sz : y (tR rDo) ≤ R := size.le.trans state.2.2.2.1
      have add := Nat.add_le_add kept.le sz
      obtain ⟨app,cap,len⟩ := append_register_clock rDq rDo y hfit (add.trans room)
      have saves (r : Fin 64) (h : decQBody.writes r = false) : Out decQBody v (tR r) = v (tR r) :=
        XProg.lenBoundT_of_preserves _ _ (preserves_compile decQBody r h) v
      refine ⟨Nat.add_le_add head (app.trans (Nat.mul_le_mul_right _ (Nat.add_le_add_right (Nat.mul_le_mul_left 4 sz) 6))),
        cap,⟨(saves rTN (by decide +kernel)).le.trans state.1,(saves rTBk (by decide +kernel)).le.trans state.2.1,
        (saves rTKmB (by decide +kernel)).le.trans state.2.2.1,
        (XProg.lenBoundT_of_preserves _ _ (compile_preserves_word decQBody) v).le.trans state.2.2.2.1,state.2.2.2.2.after _⟩,len.trans add⟩)
    u cap init (by rw [zero,count,Nat.zero_add]; exact queue)
  rw [count] at time
  rw [zero,count,Nat.zero_add] at len
  exact ⟨Nat.add_le_add start time,space,len⟩

private theorem composed_out (a b c : Code) (l) : Out (.seq a (.seq b c)) l = Out c (Out b (Out a l)) := rfl
private theorem composed_time (a b c : Code) (l) : T (.seq a (.seq b c)) l = T a l + T b (Out a l) + T c (Out b (Out a l)) := (Nat.add_assoc ..).symm

attribute [local irreducible] candidateInitC decQC PolyCost MVM.compile XProg.timeBoundT XProg.lenBoundT keyCandidateInput

/-- Full candidate decoding on the submitted KeyGen tape bounds, including
template installation, both counted loops, subtraction and the final register copy. -/
theorem key_candidate_decoder_bounds (S : ℕ) (hS : 0 < S) :
    let d t := dimensions (address S) (t+1)
    let bits t := boxBits (address S) (t+1)
    let p t := candidateC (d t) (bits t)
    let l := keyCandidateInput S hS
    PolyCost (fun t => T (p t) (l t)) 21 ∧ PolyCost (fun t => supB (Out (p t) (l t))) 11 := by
  intro d bits p l
  let b := address S
  let u t := Out (candidateInitC (d t) (bits t)) (l t)
  let R t := (d t).N*(d t).K
  let J t := nPI (d t)
  let M t := supB (u t)+R t+J t*R t
  obtain ⟨init,space,counters⟩ := key_decoder_init_bounds S hS
  have hu : PolyCost (unitSize b) 1 := by unfold PolyCost; exact ⟨b+16,fun n => by simp [unitSize]⟩
  have hK : PolyCost (fun t => (d t).K) 2 := ((PolyCost.const 1024).mul (hu.pow 2)).succIndex
  have hN0 : PolyCost (fun n => (dimensions b n).N) 2 := by unfold PolyCost; exact ⟨_,ring_size_upper b⟩
  have hN : PolyCost (fun t => (d t).N) 2 := hN0.succIndex
  have hR : PolyCost R 4 := hN.mul hK
  have hJ : PolyCost J 4 := (key_coordinate_upper b).succIndex
  have hM : PolyCost M 11 := (space.add hR).add (hJ.mul hR)
  let twoM t := 2*M t+3
  have h2 : PolyCost twoM 11 := ((PolyCost.const 2).mul hM).add (PolyCost.const 3)
  have mx := hM.add (PolyCost.const 1)
  have ap := (((PolyCost.const 4).mul hK).add (PolyCost.const 6)).mul
    (((PolyCost.const 2).mul hM).add (PolyCost.const 5))
  have coefficient := ((BoxBudget.counter_degree b M hM rTBk takeBits 15 (by decide +kernel)).add ap).add ap
  have word : PolyCost (fun t => wordClock (d t) (M t) (d t).N) 17 :=
    (((PolyCost.const (compile headC).flat.tbC).mul mx).add
      ((hN.mul ((h2.add coefficient).add (PolyCost.const 1))).add (PolyCost.const 2))).add
      (BoxBudget.fixed_degree b M hM subtractC 17 (by decide +kernel))
  have append := (((PolyCost.const 4).mul hR).add (PolyCost.const 6)).mul
    (((PolyCost.const 2).mul hM).add (PolyCost.const 5))
  have budget := ((PolyCost.const (compile (.clr rDq)).flat.tbC).mul mx).add
    ((hJ.mul ((h2.add (word.add append)).add (PolyCost.const 1))).add (PolyCost.const 2))
  let copy := Code.cp 9 rDq
  have endTime := (PolyCost.const (compile copy).flat.tbC).mul mx
  have result t :=
    let D := d t
    let co := counters t
    let hbits : bits t ≤ D.K := by change 256 * (unitSize b (t+1))^2 ≤ 1024 * (unitSize b (t+1))^2; omega
    let shape : BoxBudget.Templates D (l t) := fun j lo hi => (key_candidate_dimension S hS t j lo hi).le
    key_decoder_queue D (M t) D.N (bits t) (D.K-bits t) (R t) (u t)
      (fun i => (le_supB (u t) i).trans ((Nat.le_add_right ..).trans (Nat.le_add_right ..))) (shape.after _) hbits (Nat.sub_le ..) co.2.1 co.2.2.1 co.2.2.2.1 co.2.2.2.2.le
      (by rw [Nat.add_sub_of_le hbits]; exact (Nat.le_add_left ..).trans (Nat.le_add_right ..))
      ((Nat.mul_le_mul_right _ co.1).trans (Nat.le_add_left ..))
  have tail t := nongrowing_clock copy 1 (by decide +kernel) (by decide +kernel) _ (result t).2.1
  refine ⟨((init.add budget).add endTime).mono (fun t => ?_),
    hM.mono (fun t => by
      change supB (Out (.seq _ (.seq decQC copy)) _) ≤ _
      rw [composed_out]
      exact Tape.Prog.supB_le_of (tail t).2)⟩
  have loop := (result t).1
  have last := (tail t).1
  rw [pow_one] at last
  have total : T (p t) (l t) = T (candidateInitC (d t) (bits t)) (l t) +
      T decQC (u t) + T copy (Out decQC (u t)) := composed_time _ decQC copy _
  rw [total]
  apply Nat.add_le_add _ last
  apply Nat.add_le_add_left
  exact loop.trans (Nat.add_le_add_left (Nat.add_le_add_right (Nat.mul_le_mul_right _ (counters t).1) 2) _)

/-- Cumulative KeyGen clock through the completed candidate, immediately before
the correction and acceptance programs. -/
theorem key_decoded_prefix_upper (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => keyCandidatePrefixClock S hS t +
      T (candidateC (dimensions (address S) (t+1)) (boxBits (address S) (t+1)))
        (keyCandidateInput S hS t)) 26 :=
  (key_candidate_entry S hS).1.add (key_candidate_decoder_bounds S hS).1
end AdvancedEncryption.ExpLUT.LayerFamily
