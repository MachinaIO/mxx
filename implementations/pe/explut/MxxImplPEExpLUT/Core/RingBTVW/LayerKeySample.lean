import MxxImplPEExpLUT.Core.RingBTVW.LayerKeyTry

namespace AdvancedEncryption.RingBTVW.LayerProgram

open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices SigabaNeo.Lattices.Algo SigabaNeo.Tape
open XProg Matrix Fresh Family RingBTVW.Algo Cslib

private def initTapes := (List.finRange 101).filter (fun i => i != 2 && i != 91)

/-- Tape two holds the matrix, tape 91 the serialized master. The two move loops
consume the public key and trapdoor row, leaving the final ring element on 91.
They reuse the coin counter on tape 41, which the proposal overwrites before its first loop. -/
def sampleProgram (N K k d P : ℕ) (cf : RingBTVW.Prog.KeyCfg) : XProg 101 :=
  .seq (.prog (setTapes (tryStore N K k d P cf [] [] [] []) initTapes)) <|
  .seq (.seq (moveP 1 91 41 23) (moveP 90 91 41 20)) (.prog ProgKeyR.keyTryRCoinsP)

/-- Physical length bounds at the entry to the random proposal. -/
def proposalEntry (N K k d P : ℕ) (cf : RingBTVW.Prog.KeyCfg) (l : Fin 101 → ℕ) : Fin 101 → ℕ :=
  let init := (setTapes (tryStore N K k d P cf [] [] [] []) initTapes).lenBoundT l
  (moveP 90 91 41 20).lenBoundT ((moveP 1 91 41 23).lenBoundT init)

theorem sampleProgram_clock (N K k d P : ℕ) (cf : RingBTVW.Prog.KeyCfg) (l : Fin 101 → ℕ) :
    let install := setTapes (tryStore N K k d P cf [] [] [] []) initTapes
    (sampleProgram N K k d P cf).timeBoundT l = install.timeBoundT l +
      ((XProg.seq (moveP 1 91 41 23) (moveP 90 91 41 20)).timeBoundT (install.lenBoundT l) +
        ProgKeyR.keyTryRCoinsP.timeBoundT (proposalEntry N K k d P cf l)) := rfl

private theorem move_space {u : ℕ} (r src c t : Fin u) (l : Fin u → ℕ) :
    ∀ j, (XProg.moveP r src c t).lenBoundT l j ≤ 2*supB l := by
  let M := supB l
  let a := Function.update l c (l t)
  let body : XProg u := .seq (.prog (.prim (.snocHead r src))) (.prog (.prim (.tail src)))
  have init (j : Fin u) : a j ≤ M := by
    simp only [a,Function.update_apply]; split <;> apply le_supB
  have run : ∀ v j, ((XProg.loopStepT c body)^[v] a) j ≤ M+v := by
    intro v
    induction v with
    | zero => exact init
    | succ v ih =>
      intro j
      let w := (XProg.loopStepT c body)^[v] a
      have upper (i) : w i ≤ M+v := ih i
      rw [Function.iterate_succ_apply']
      change (Function.update (Function.update (tailB c w) r ((tailB c w) r + 1)) src
        ((Function.update (tailB c w) r ((tailB c w) r + 1)) src - 1)) j ≤ _
      simp only [tailB,Function.update_apply]
      split_ifs <;> first | omega | (have := upper j; have := upper r; have := upper c; have := upper src; omega)
  change iterSupT (XProg.loopStepT c body) (a c) a ≤ fun _ => 2*M
  apply iterSupT_le
  intro v hv j
  exact (run v j).trans (by change M+v ≤ 2*M; have := init c; omega)

private theorem move_clock {u : ℕ} (r src c t : Fin u) (l : Fin u → ℕ) :
    (moveP r src c t).timeBoundT l ≤ 20*(supB l+1)^2 := by
  let M := supB l
  let a := Function.update l c (l t)
  let b : XProg u := .seq (.prog (.prim (.snocHead r src))) (.prog (.prim (.tail src)))
  have count : a c ≤ M := by simpa [a,M] using le_supB l t
  have loop := XProg.timeBoundT_loop_le c b a (R := 12*M+13) (by
    intro j hj
    let v := ((XProg.loopStepT c b)^[j] a)
    have each (i) : v i ≤ 2*M :=
      (le_iterSupT (XProg.loopStepT c b) hj.le a i).trans (move_space r src c t l i)
    have h0 : supB v ≤ 2*M := Finset.sup_le fun i _ => each i
    have tail (i) : tailB c v i ≤ 2*M := (tailB_le c v i).trans (each i)
    have h1 : supB (tailB c v) ≤ 2*M := Finset.sup_le fun i _ => tail i
    have h2 : supB (Function.update (tailB c v) r ((tailB c v) r + 1)) ≤ 2*M+1 := by
      apply Finset.sup_le
      intro i _
      simp only [Function.update_apply]; split <;> first | exact Nat.succ_le_succ (tail _) | exact (tail _).trans (Nat.le_succ _)
    change (2*supB v+3)+(2*(supB (tailB c v)+1)+3+
      (2*(supB (Function.update (tailB c v) r ((tailB c v) r+1))+0)+3)) ≤ _
    omega)
  change (2*(M+0)+3)+(XProg.loop c b).timeBoundT a ≤ _
  calc _ ≤ (2*(M+0)+3) + (M*((12*M+13)+1)+2) := by
             exact Nat.add_le_add_left (loop.trans (Nat.add_le_add_right (Nat.mul_le_mul_right _ count) _)) _
       _ ≤ 20*(M+1)^2 := by nlinarith

/-- Clock for initializing the physical tapes and consuming the two inputs, before
starting the proposal. Every template and incoming tape is bounded by M. -/
theorem sampleProgram_prefix_bound (N K k d P : ℕ) (cf : RingBTVW.Prog.KeyCfg) (l : Fin 101 → ℕ)
    (M : ℕ) (input : ∀ i, l i ≤ M) (fixed : ∀ j, (tryStore N K k d P cf [] [] [] [] j).length ≤ M) :
    (sampleProgram N K k d P cf).timeBoundT l ≤ 100000*(M+1)^2 +
      ProgKeyR.keyTryRCoinsP.timeBoundT (proposalEntry N K k d P cf l) := by
  let install := setTapes (tryStore N K k d P cf [] [] [] []) initTapes
  let a := install.lenBoundT l
  let b := (moveP 1 91 41 23).lenBoundT a
  have la : supB a ≤ M := by
    apply Finset.sup_le
    intro j _
    dsimp only [a,install]; rw [setTapes_lengths]; dsimp only; split <;> first | apply fixed | apply input
  have lb : supB b ≤ 2*M := Finset.sup_le fun j _ =>
    (move_space 1 91 41 23 a j).trans (Nat.mul_le_mul_left 2 la)
  have size : install.pcount ≤ 101*(M+1)+1 :=
    (setTapes_count _ M fixed _).trans (by
      have h : initTapes.length ≤ 101 := by decide
      exact Nat.add_le_add_right (Nat.mul_le_mul_right _ h) _)
  have ht := (Tape.Prog.ubp_global install M l input).1
  have upper := ht.trans (Tape.Prog.timeBound_le_pcount install (setTapes_loopFree ..) M)
  have ic : install.timeBoundT l ≤ (101*(M+1)+1)*(2*(M+(101*(M+1)+1))+5) :=
    upper.trans (by gcongr)
  have left := (move_clock 1 91 41 23 a).trans (show _ ≤ 20*(M+1)^2 by gcongr)
  have right := (move_clock 90 91 41 20 b).trans (show _ ≤ 20*(2*M+1)^2 by gcongr)
  rw [sampleProgram_clock]
  change install.timeBoundT l + (((moveP 1 91 41 23).timeBoundT a + (moveP 90 91 41 20).timeBoundT b) + _) ≤ _
  nlinarith

theorem proposalEntry_space (N K k d P : ℕ) (cf : RingBTVW.Prog.KeyCfg) (l : Fin 101 → ℕ)
    (M : ℕ) (matrix : l 2 ≤ M) (master : l 91 ≤ M)
    (fixed : ∀ j, (tryStore N K k d P cf [] [] [] [] j).length ≤ M) :
    supB (proposalEntry N K k d P cf l) ≤ 4*M := by
  let a := (setTapes (tryStore N K k d P cf [] [] [] []) initTapes).lenBoundT l
  have ha : supB a ≤ M := by
    apply Finset.sup_le
    intro i _
    dsimp only [a]
    rw [setTapes_lengths]
    by_cases e : i = 2
    · subst i; simpa [initTapes] using matrix
    by_cases e' : i = 91
    · subst i; simpa [initTapes] using master
    simpa [initTapes,e,e'] using fixed i
  let b := (moveP 1 91 41 23).lenBoundT a
  have hb : supB b ≤ 2*supB a := Finset.sup_le fun i _ => move_space _ _ _ _ a i
  exact Finset.sup_le fun i _ => (move_space 90 91 41 20 b i).trans (by omega)

/-- The master split only changes its source, destinations and reusable counter.
Every other initialized template reaches the rejection sampler at its literal length. -/
theorem proposalEntry_static (N K k d P : ℕ) (cf : RingBTVW.Prog.KeyCfg) (l : Fin 101 → ℕ)
    (i : Fin 101) (h1 : i ≠ 1) (h2 : i ≠ 2) (hc : i ≠ 41) (he : i ≠ 90) (ht : i ≠ 91) :
    proposalEntry N K k d P cf l i = (tryStore N K k d P cf [] [] [] [] i).length := by
  have keeps (r t : Fin 101) (hr : i ≠ r) : (moveP r 91 41 t).Preserves i := by
    simp [moveP,forN,XProg.Preserves,Tape.Prog.Preserves,Prim.writes,Ne.symm hc,hr,hc,ht]
  unfold proposalEntry
  rw [XProg.lenBoundT_of_preserves _ _ (keeps 90 20 he),
    XProg.lenBoundT_of_preserves _ _ (keeps 1 23 h1),setTapes_lengths]
  simp [initTapes,h2,ht]

theorem sampleProgram_wf (N K k d P : ℕ) (cf : RingBTVW.Prog.KeyCfg) :
    (sampleProgram N K k d P cf).WF :=
  ⟨setTapes_wf ..,⟨wf_moveP (by decide) (by decide),wf_moveP (by decide) (by decide)⟩,ProgKeyR.wf_keyTryRCoinsP⟩

private theorem install_try (N K k d P : ℕ) (cf : RingBTVW.Prog.KeyCfg) (s : Store 101) :
    (setTapes (tryStore N K k d P cf [] [] [] []) initTapes).run s =
      tryStore N K k d P cf [] (s 2) [] (s 91) := by
  rw [setTapes_run]
  funext i
  by_cases a : i = 2
  · subst i; simp [initTapes,tryStore]
  by_cases b : i = 91
  · subst i; simp [initTapes,tryStore]
  have mem : i ∈ initTapes := by simp [initTapes,a,b]
  simp only [mem,ite_true]
  have ha : i.val ≠ 2 := fun h => a (Fin.ext h)
  have hb : i.val ≠ 91 := fun h => b (Fin.ext h)
  simp only [tryStore]
  split
  · rfl
  · split <;> simp_all

private theorem split_master (N K k d : ℕ) (cf : RingBTVW.Prog.KeyCfg) (pub e t bf : List Bool)
    (len : e.length = 2*k*(N*K)) :
    let P := pub.length
    let s := tryStore N K k d P cf [] bf [] (pub ++ (e ++ t))
    ((XProg.seq (moveP 1 91 41 23) (moveP 90 91 41 20) : XProg 101).law s) =
      PMF.pure (tryStore N K k d P cf pub bf e t) := by
  intro P s
  rw [law_seq,law_moveP (by decide) (by decide) (by decide) (by decide) s rfl,PMF.pure_bind,
    law_moveP (by decide) (by decide) (by decide) (by decide) _ (by rfl)]
  have l23 : (s 23).length = pub.length := List.length_replicate ..
  have l20 : (s 20).length = 2*k*(N*K) := List.length_replicate ..
  simp only [Function.update_of_ne (by decide : (20 : Fin 101) ≠ 91),
    Function.update_of_ne (by decide : (20 : Fin 101) ≠ 1),
    Function.update_of_ne (by decide : (90 : Fin 101) ≠ 91),
    Function.update_of_ne (by decide : (90 : Fin 101) ≠ 1),
    Function.update_self,l23,l20,show s 1 = [] from rfl,show s 90 = [] from rfl,
    show s 91 = pub ++ (e ++ t) from rfl,List.nil_append,List.take_left,List.drop_left,
    ← len,List.take_left,List.drop_left]
  congr 1
  funext i
  by_cases h1 : i = 1
  · subst i; rfl
  by_cases h90 : i = 90
  · subst i; rfl
  by_cases h91 : i = 91
  · subst i; rfl
  simp only [Function.update_of_ne h1,Function.update_of_ne h90,Function.update_of_ne h91,s,tryStore]
  have a : i.val ≠ 1 := fun h => h1 (Fin.ext h)
  have b : i.val ≠ 90 := fun h => h90 (Fin.ext h)
  have c : i.val ≠ 91 := fun h => h91 (Fin.ext h)
  split
  · rfl
  · split <;> simp_all

private abbrev bits {α : Type} {l : ℕ} (_ : FixedEnc α l) := l

theorem sampleProgram_law {n N K k : ℕ} (hk : 2^K < 2^k) (c : Conf N K k)
    (cf : RingBTVW.Prog.KeyCfg) (hc : cf.Valid hk c)
    (pk : MPK (paramsAt (N := N) n hk) (Fin c.d) (TrapCol k))
    (e bf : Matrix (Fin 1) (Fresh.Col k) (Rq N K)) (t : Rq N K) (s : Store 101)
    (master : s 91 = (masterCodec n hk c).enc (pk,e,t)) (matrix : s 2 = rowW N K k bf) :
    ((sampleProgram N K k c.d (bits (publicCodec n hk c)) cf).law s).map (fun u => u 0) =
      (keyLaw c.Big c.Small c.hBig c.dec pk (realTrap (S := paramsAt (N := N) n hk)
        (trapMat e t) bf)).map (fun o => (publicCodec n hk c).enc pk ++ (keyEnc c).enc (keyOfOutput o)) := by
  let pub := (publicCodec n hk c).enc pk
  have lp : bits (publicCodec n hk c) = pub.length := ((publicCodec n hk c).length pk).symm
  have lm : s 91 = pub ++ (rowW N K k e ++ (ringEnc N K).enc t) := by
    rw [master]
    change pub ++ ((matEnc (Fin 1) (Fresh.Col k)).enc e ++ _) = _
    rw [matEnc_row]
  rw [sampleProgram,lp,law_seq,law_prog,Tape.Prog.law_eq_run_of_coinFree _ (setTapes_det ..),
    install_try,PMF.pure_bind,matrix,lm]
  rw [law_seq,split_master _ _ _ _ _ _ _ _ _ (length_rowW _),PMF.pure_bind,law_prog,
    tryStore_law hk c pk cf hc e t bf,PMF.map_comp]
  rfl

end AdvancedEncryption.RingBTVW.LayerProgram
