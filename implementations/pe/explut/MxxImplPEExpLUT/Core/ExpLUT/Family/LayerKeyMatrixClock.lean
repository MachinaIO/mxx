import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyFetchClock
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerCoefficientSpace
import SigabaNeoStd.Machines.Prog.WidthSource

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog

private abbrev Out (p : Code) := (compile p).lenBoundT
private abbrev T (p : Code) := (compile p).timeBoundT
private abbrev FitsCap (l : Fin 105 → ℕ) (M : ℕ) := ∀ i, l i ≤ M

private theorem width (p : Code) (i j : Fin 105) (test : (compile p).flat.widthSource i = some j)
    (l : Fin 105 → ℕ) : Out p l i = l j := by
  rw [show Out p l = (compile p).flat.lenBoundT l from (XProg.lenBoundT_flat ..).symm]
  exact Tape.Prog.widthSource_sound _ _ _ _ test

/-- Both coefficient routines return a single ring element of exactly the initialized
ring-word width in the compiler's tape bounds, even if the input tapes are longer. -/
theorem key_coefficient_word_width (update : Bool) (l : Fin 105 → ℕ) :
    Out (if update then cfA else cfV) l (tR rAl) = l 37 := by
  cases update <;> exact width _ _ _ (by decide +kernel) l

private theorem fixed (p : Code) (ng : (compile p).flat.NoGrow) (depth : (compile p).flat.tbD ≤ 4)
    (l : Fin 105 → ℕ) (hl : FitsCap l M) :
    T p l ≤ (compile p).flat.tbC*(M+1)^4 ∧ FitsCap (Out p l) M := by
  let q := (compile p).flat
  refine ⟨(XProg.timeBoundT_le_flat _ _).trans ((Tape.Prog.timeBoundT_le_timeBound q _).trans
    ((Tape.Prog.timeBound_le q ng _).trans (Nat.mul_le_mul_left _
      ((Nat.pow_le_pow_left (Nat.succ_le_succ (Tape.Prog.supB_le_of hl)) _).trans
        (Nat.pow_le_pow_right (by omega) depth))))),?_⟩
  rw [show Out p l = q.lenBoundT l from (XProg.lenBoundT_flat ..).symm]
  exact Tape.Sym.lenBoundT_le_const q ng hl

private theorem app (r s : Fin 64) (l : Fin 105 → ℕ) (hl : FitsCap l M)
    (room : l (tR r) + l (tR s) ≤ M) :
    T (.app r s) l ≤ 30*(M+1)^4 ∧ FitsCap (Out (.app r s) l) M ∧
      Out (.app r s) l (tR r) ≤ l (tR r) + l (tR s) := by
  obtain ⟨time,space,size⟩ := append_register_clock r s l hl room
  refine ⟨time.trans ?_,space,size⟩
  calc _ ≤ (6*(M+1))*(5*(M+1)) := Nat.mul_le_mul (by have := hl (tR s); omega) (by omega)
       _ = 30*(M+1)^2 := by ring
       _ ≤ _ := Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by omega) (by decide : 2 ≤ 4))

private abbrev addHead := Code.seq (.cp rX0 rZ) (.seq (.mvR rX0 rRo0) (.seq (.cp rX1 rZ)
  (.seq (.mvR rX1 rRo1) (.op .add rX0 rX0 rX1))))

private theorem seqClock (p q : Code) (l) : T (.seq p q) l = T p l + T q (Out p l) := rfl
private theorem seqOut (p q : Code) (l) : Out (.seq p q) l = Out q (Out p l) := rfl

/-- One matrix-entry iteration appends precisely one bounded ring word. The width
of the addition result is read from tape 37, independently of the accumulator. -/
private theorem entry (gadget : Bool) :
    ∃ w, ∀ M R (l : Fin 105 → ℕ), FitsCap l M → l 37 ≤ R → (if gadget then l (tR rX0) else 0) ≤ R →
      let p := if gadget then agBody else maBody
      let acc := if gadget then rRo0 else rAccL
      l (tR acc)+R ≤ M →
      T p l ≤ w*(M+1)^4 ∧ FitsCap (Out p l) M ∧
        Out p l (tR acc) ≤ l (tR acc)+R ∧ Out p l (tR rX0) ≤ R := by
  cases gadget with
  | false =>
    refine ⟨(compile addHead).flat.tbC+30,?_⟩
    intro M R l hl word _ p acc room
    let v := Out addHead l
    obtain ⟨head,fit⟩ := fixed addHead (by decide +kernel) (by decide +kernel) l hl
    have hx : v (tR rX0) ≤ R := (width addHead _ 37 (by decide +kernel) l).le.trans word
    have ha : v (tR rAccL) = l (tR rAccL) := width addHead _ _ (by decide +kernel) l
    obtain ⟨time,space,len⟩ := app rAccL rX0 v fit ((Nat.add_le_add ha.le hx).trans room)
    have eq : T p l = T addHead l + T (.app rAccL rX0) v := by
      simp only [p,maBody,addHead,v,seqClock,seqOut,Nat.add_assoc]; rfl
    rw [eq,Nat.add_mul]
    exact ⟨Nat.add_le_add head time,space,len.trans (Nat.add_le_add ha.le hx),
      (width (.app rAccL rX0) (tR rX0) (tR rX0) (by decide +kernel) v).le.trans hx⟩
  | true =>
    let q := Code.op .add rX0 rX0 rX0
    refine ⟨30+(compile q).flat.tbC,?_⟩
    intro M R l hl word hx p acc room
    let v := Out (.app rRo0 rX0) l
    obtain ⟨time,space,len⟩ := app rRo0 rX0 l hl ((Nat.add_le_add_left hx _).trans room)
    obtain ⟨tail,fit⟩ := fixed q (by decide +kernel) (by decide +kernel) v space
    have hw : v 37 ≤ R := (width (.app rRo0 rX0) 37 37 (by decide +kernel) l).le.trans word
    rw [Nat.add_mul]
    exact ⟨Nat.add_le_add time tail,fit,
      (width q _ _ (by decide +kernel) v).le.trans (len.trans (Nat.add_le_add_left hx _)),
      (width q _ 37 (by decide +kernel) v).le.trans hw⟩

/-- The matrix loops stream at most one ring word per iteration. The same
space bound applies at each intermediate iteration of the compiler clock. -/
theorem key_matrix_stream (gadget : Bool) :
    ∃ w, ∀ M R (l : Fin 105 → ℕ), FitsCap l M → l 37 ≤ R →
      (if gadget then l (tR rX0) else 0) ≤ R →
      let p := if gadget then agBody else maBody
      let acc := if gadget then rRo0 else rAccL
      let n := l (tR rCi)
      l (tR acc)+n*R ≤ M →
      T (.rep rCi p) l ≤ (n*(w+6)+2)*(M+1)^4 ∧
      FitsCap (Out (.rep rCi p) l) M ∧
      Out (.rep rCi p) l (tR acc) ≤ l (tR acc)+n*R := by
  obtain ⟨w,body⟩ := entry gadget
  refine ⟨w,?_⟩
  intro M R l hl hw hx p acc n room
  let step := XProg.loopStepT (tR rCi) (compile p)
  have keeps : (compile p).flat.widthSource 37 = some 37 := by
    cases gadget <;> decide +kernel
  let ok (v : Fin 105 → ℕ) j := FitsCap v M ∧ v 37 ≤ R ∧
    (if gadget then v (tR rX0) else 0) ≤ R ∧ v (tR acc) ≤ l (tR acc)+j*R
  have before (v) (j : ℕ) (hj : j < n) (hv : ok v j) :=
    let z := tailB (tR rCi) v
    let hz := tailB_le (tR rCi) v
    body M R z (fun i => (hz i).trans (hv.1 i)) ((hz 37).trans hv.2.1)
      (by cases gadget <;> first | exact Nat.zero_le _ | exact (hz _).trans hv.2.2.1)
      (calc z (tR acc)+R ≤ l (tR acc)+j*R+R := Nat.add_le_add_right ((hz _).trans hv.2.2.2) _
            _ = l (tR acc)+(j+1)*R := by rw [Nat.succ_mul,Nat.add_assoc]
            _ ≤ M := (Nat.add_le_add_left (Nat.mul_le_mul_right R hj) _).trans room)
  have inv (j : ℕ) (hj : j ≤ n) : ok (step^[j] l) j := by
    induction j with
    | zero => exact ⟨hl,hw,hx,by simp⟩
    | succ j ih =>
      let v := step^[j] l
      let z := tailB (tR rCi) v
      have hv := ih (by omega)
      rcases before v j hj hv with ⟨_,fit,len,size⟩
      rw [Function.iterate_succ_apply']
      refine ⟨fit,(width p 37 37 keeps z).le.trans ((tailB_le _ v 37).trans hv.2.1),?_,?_⟩
      · cases gadget <;> first | exact Nat.zero_le _ | exact size
      · exact len.trans ((Nat.add_le_add_right ((tailB_le _ v _).trans hv.2.2.2) _).trans_eq
          (by rw [Nat.succ_mul,Nat.add_assoc]))
  have scalar : M+1 ≤ (M+1)^4 := by
    simpa using Nat.pow_le_pow_right (n := M+1) (by omega) (by decide : 1 ≤ 4)
  have time := XProg.timeBoundT_loop_le (tR rCi) (compile p) l (R := (w+5)*(M+1)^4)
    (fun j hj => by
      let v := step^[j] l
      have hv := inv j hj.le
      have a := (before v j hj hv).1
      have b : supB v ≤ M := Tape.Prog.supB_le_of hv.1
      change T p (tailB (tR rCi) v) ≤ w*(M+1)^4 at a
      change 2*supB v+3+T p (tailB (tR rCi) v) ≤ _
      rw [Nat.add_mul]; omega)
  refine ⟨time.trans ?_,Tape.iterSupT_le (g := step) (fun j hj => (inv j hj).1),?_⟩
  · change n * (_+1)+2 ≤ _
    have h : (w+5)*(M+1)^4+1 ≤ (w+6)*(M+1)^4 := by rw [Nat.add_mul,Nat.add_mul]; omega
    have := Nat.mul_le_mul_left n h
    rw [Nat.add_mul (n*(w+6)) 2,Nat.mul_assoc n]; omega
  · change (Finset.range (n+1)).sup (fun j => ((step^[j]) l) (tR acc)) ≤ _
    apply Finset.sup_le
    intro j hj
    have h : j ≤ n := by have := Finset.mem_range.mp hj; omega
    exact (inv j h).2.2.2.trans (Nat.add_le_add_left (Nat.mul_le_mul_right R h) _)

private theorem gadget_finish (l : Fin 105 → ℕ) (hl : FitsCap l M) (K R : ℕ)
    (seg : l (tR rRo0) ≤ K*R) (blank : l (tR rTKNK) ≤ K*R) (room : 4*(K*R) ≤ M) :
    T agPost l ≤ ((compile (.cp rMA rRo0)).flat.tbC+90)*(M+1)^4 ∧ FitsCap (Out agPost l) M := by
  let copy := Code.cp rMA rRo0
  let a := Code.app rMA rTKNK
  let b := Code.app rMA rRo0
  let v := Out copy l
  let y := Out a v
  let z := Out a y
  have copyBound := fixed copy (by decide +kernel) (by decide +kernel) l hl
  have v1 : v (tR rMA) ≤ K*R := (width copy _ _ (by decide +kernel) l).le.trans seg
  have vs : v (tR rTKNK) ≤ K*R := (width copy _ _ (by decide +kernel) l).le.trans blank
  have first := app rMA rTKNK v copyBound.2 (by omega)
  have y1 : y (tR rMA) ≤ 2*(K*R) := first.2.2.trans (by omega)
  have ys : y (tR rTKNK) ≤ K*R := (width a _ _ (by decide +kernel) v).le.trans vs
  have second := app rMA rTKNK y first.2.1 (by omega)
  have z1 : z (tR rMA) ≤ 3*(K*R) := second.2.2.trans (by omega)
  have zs : z (tR rRo0) ≤ K*R := (width a (tR rRo0) (tR rRo0) (by decide +kernel) y).le.trans
    ((width a (tR rRo0) (tR rRo0) (by decide +kernel) v).le.trans ((width copy (tR rRo0) (tR rRo0) (by decide +kernel) l).le.trans seg))
  have third := app rMA rRo0 z second.2.1 (by omega)
  refine ⟨?_,third.2.1⟩
  change T copy l + (T a v + (T a y + T b z)) ≤ _
  rw [Nat.add_mul]
  have t1 : T a v ≤ 30*(M+1)^4 := first.1
  have t2 : T a y ≤ 30*(M+1)^4 := second.1
  have t3 : T b z ≤ 30*(M+1)^4 := third.1
  exact Nat.add_le_add copyBound.1 (by omega)

/-- Build the gadget matrix and add matrices using the actual stream programs. The
budget reserves four rows of K ring words. The rest of the store may already fill M. -/
theorem key_gadget_and_add_bounds (gadget : Bool) :
    ∃ w, ∀ M K R (l : Fin 105 → ℕ), FitsCap l M → l 37 ≤ R → l (tR rAl) ≤ R →
      l (tR rTK) ≤ K → l (tR rT4K) ≤ 4*K → l (tR rTKNK) ≤ K*R → 4*(K*R) ≤ M →
      let p := if gadget then agC else matAddC
      T p l ≤ w*(K+1)*(M+1)^4 ∧ FitsCap (Out p l) M := by
  obtain ⟨w,stream⟩ := key_matrix_stream gadget
  cases gadget with
  | false =>
    let pre := (compile maPre).flat.tbC
    refine ⟨pre + (4*(w+6)+2),?_⟩
    intro M K R l hl word _ _ nt _ room p
    let v := Out maPre l
    have start := fixed maPre (by decide +kernel) (by decide +kernel) l hl
    have hu : v 37 ≤ R := (width maPre 37 37 (by decide +kernel) l).le.trans word
    have count : v (tR rCi) ≤ 4*K := (width maPre _ _ (by decide +kernel) l).le.trans nt
    have clear : v (tR rAccL) = 0 := by
      simp only [v,maPre,seqOut]
      rw [width (.cp rCi rT4K) (tR rAccL) (tR rAccL) (by decide +kernel)]
      rfl
    have avail : v (tR rAccL)+v (tR rCi)*R ≤ M := by
      rw [clear,zero_add]
      exact (Nat.mul_le_mul_right R count).trans ((Nat.mul_assoc ..).le.trans room)
    obtain ⟨time,fit,_⟩ := stream M R v start.2 hu (Nat.zero_le _) avail
    refine ⟨(Nat.add_le_add start.1 time).trans ?_,fit⟩
    change pre*(M+1)^4 + _ ≤ _
    rw [← Nat.add_mul]
    apply Nat.mul_le_mul_right
    calc pre+(v (tR rCi)*(w+6)+2) ≤ pre+(4*K*(w+6)+2) := by gcongr
         _ ≤ _ := by nlinarith only [Nat.zero_le (pre*K)]
  | true =>
    let pre := (compile agPre).flat.tbC
    let post := (compile (.cp rMA rRo0)).flat.tbC+90
    refine ⟨pre+(w+6)+2+post,?_⟩
    intro M K R l hl word al nk _ blank room p
    let v := Out agPre l
    let loop := Code.rep rCi agBody
    let y := Out loop v
    have start := fixed agPre (by decide +kernel) (by decide +kernel) l hl
    have hu := (width agPre 37 37 (by decide +kernel) l).le.trans word
    have hx := (width agPre (tR rX0) _ (by decide +kernel) l).le.trans al
    have count : v (tR rCi) ≤ K := (width agPre _ _ (by decide +kernel) l).le.trans nk
    have clear : v (tR rRo0) = 0 := by
      change Out (.seq (.cp rX0 rAl) (.cp rCi rTK)) (Out (.clr rRo0) l) _ = _
      rw [width _ (tR rRo0) (tR rRo0) (by decide +kernel)]
      rfl
    have avail : v (tR rRo0)+v (tR rCi)*R ≤ K*R := by
      rw [clear,zero_add]; exact Nat.mul_le_mul_right R count
    obtain ⟨time,fit,len⟩ := stream M R v start.2 hu hx (avail.trans (by omega))
    have blank' : y (tR rTKNK) ≤ K*R := (width loop (tR rTKNK) (tR rTKNK) (by decide +kernel) v).le.trans
      ((width agPre (tR rTKNK) (tR rTKNK) (by decide +kernel) l).le.trans blank)
    obtain ⟨endTime,endFit⟩ := gadget_finish y fit K R (len.trans avail) blank' room
    refine ⟨(Nat.add_le_add start.1 (Nat.add_le_add time endTime)).trans ?_,endFit⟩
    change pre*(M+1)^4 + ((v (tR rCi)*(w+6)+2)*(M+1)^4 + post*(M+1)^4) ≤ _
    rw [← Nat.add_mul,← Nat.add_mul]
    apply Nat.mul_le_mul_right
    calc pre+(v (tR rCi)*(w+6)+2+post) ≤ pre+(K*(w+6)+2+post) := by gcongr
         _ ≤ _ := by nlinarith only [Nat.zero_le (K*pre),Nat.zero_le (K*post)]

end AdvancedEncryption.ExpLUT.LayerFamily
