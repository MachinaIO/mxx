import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerMultiplyClock
import SigabaNeoStd.Machines.Prog.WidthSource

namespace AdvancedEncryption.ExpLUT.LayerFamily.Address
open AdvancedEncryption.ExpLUT.Prog
set_option maxHeartbeats 2200000
set_option maxRecDepth 12000

open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.RingVM AdvancedEncryption.PE.TapeBanks

private abbrev phys (p : Code) := first 105 (compile p).flat
private abbrev reg (r : Fin 200) := Fin.castAdd 105 (tWd r)
private abbrev Fit (M : ℕ) (l : Fin 352 → ℕ) := ∀ i, l i ≤ M
private abbrev weight (p : Code) := (compile p).flat.tbC

private theorem fixed (p : Code) (h : (compile p).flat.tbD ≤ 7) (M : ℕ) :
    Tape.Prog.UBP (phys p) M (weight p*(M+1)^7) M := by
  apply (Tape.Prog.ubp_global _ M).mono
  · rw [phys,first,Tape.Prog.timeBound_map]
    exact (Tape.Prog.timeBound_le _ (noGrow_flat_compile p) _).trans
      (Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by omega) h))
  · rw [phys,first,Tape.Prog.lenBound_map,Tape.Prog.lenBound_eq _ (noGrow_flat_compile p)]

private theorem width (p : Code) (i j : Fin 200)
    (eq : (compile p).flat.widthSource (tWd i) = some (tWd j)) (l : Fin 352 → ℕ) :
    (phys p).lenBoundT l (reg i) = l (reg j) := by
  let e : Fin 247 ↪ Fin 352 := ⟨Fin.castAdd 105,Fin.castAdd_injective ..⟩
  exact (Tape.Prog.lenBoundT_map_apply e _ l _).trans
    (Tape.Prog.widthSource_sound _ _ _ _ eq)

private def Phase (p : Code) : Prop :=
  ∃ w : ℕ, ∀ M K l, Fit M l → l (reg 8) ≤ K →
    (phys p).timeBoundT l ≤ w*((K+1)*(M+1)^7) ∧
    Fit M ((phys p).lenBoundT l) ∧ (phys p).lenBoundT l (reg 8) ≤ K

private theorem seq {p q : Code} (a : Phase p) (b : Phase q) : Phase (.seq p q) := by
  obtain ⟨u,hu⟩ := a
  obtain ⟨v,hv⟩ := b
  refine ⟨u+v,fun M K l fit hk => ?_⟩
  obtain ⟨t1,s1,c1⟩ := hu M K l fit hk
  obtain ⟨t2,s2,c2⟩ := hv M K _ s1 c1
  exact ⟨(Nat.add_le_add t1 t2).trans_eq (Nat.add_mul ..).symm,s2,c2⟩

private theorem leaf (p : Code) (depth : (compile p).flat.tbD ≤ 7)
    (keep : (compile p).flat.widthSource (tWd 8) = some (tWd 8)) : Phase p := by
  refine ⟨weight p,fun M K l fit hk => ?_⟩
  obtain ⟨time,space⟩ := fixed p depth M l fit
  exact ⟨time.trans (Nat.mul_le_mul_left _ (Nat.le_mul_of_pos_left _ (by omega))),
    space,(width p 8 8 keep l).le.trans hk⟩

private theorem counted (p : Code) (depth : (compile p).flat.tbD ≤ 7)
    (keep : (compile (.rep 118 p)).flat.widthSource (tWd 8) = some (tWd 8))
    {q : Code} (tail : Phase q) : Phase (.seq (.cp 118 8) (.seq (.rep 118 p) q)) := by
  obtain ⟨u,rest⟩ := tail
  refine ⟨weight (.cp 118 8)+(weight p+8)+u,fun M K l fit hk => ?_⟩
  let a := Code.cp 118 8
  let b := Code.rep 118 p
  let v := (phys a).lenBoundT l
  let cap : Fin 352 → ℕ := fun _ => M
  have scan : M+1 ≤ (M+1)^7 := by
    simpa using Nat.pow_le_pow_right (n := M+1) (by omega) (by decide : 1 ≤ 7)
  have ⟨ac,vfit⟩ := fixed a (by decide +kernel) M l fit
  have count : v (reg 118) ≤ K := (width a 118 8 (by decide +kernel) l).le.trans hk
  have v8 : v (reg 8) ≤ K := (width a 8 8 (by decide +kernel) l).le.trans hk
  have step := fixed p depth M cap (fun _ => le_rfl)
  have inv : Tape.Prog.loopStepT (reg 118) (phys p) cap ≤ cap :=
    (Tape.Prog.lenBoundT_mono _ (tailB_le _ cap)).trans step.2
  have loop := Tape.Prog.timeBoundT_loop_le_of_inv (reg 118) (phys p) vfit inv
  have round := Tape.Prog.roundTimeT_le (phys p) (reg 118) cap
  have peak : supB cap ≤ M := Tape.Prog.supB_le_of (fun _ => le_rfl)
  have head : (phys b).timeBoundT v ≤ (weight p+8)*((K+1)*(M+1)^7) := by
    have each : Tape.Prog.roundTimeT (phys p).timeBoundT (reg 118) cap + 1 ≤
        (weight p+6)*(M+1)^7 := by rw [Nat.add_mul]; have := step.1; omega
    have h := loop.trans (Nat.add_le_add_right (Nat.mul_le_mul count each) 2)
    exact h.trans (by nlinarith only [scan, Nat.zero_le ((weight p)*(M+1)^7)])
  have fitb := Tape.Prog.lenBoundT_loop_le_of_inv (reg 118) (phys p) vfit inv
  obtain ⟨last,space,result⟩ := rest M K ((phys b).lenBoundT v) fitb ((width b 8 8 keep v).le.trans v8)
  have bound := ac.trans (Nat.mul_le_mul_left (weight a)
    (Nat.le_mul_of_pos_left ((M+1)^7) (by omega : 0 < K+1)))
  exact ⟨(Nat.add_le_add bound (Nat.add_le_add head last)).trans_eq (by ring),space,result⟩

private theorem accumulator : Phase mulAccC := by
  unfold mulAccC
  simp only [ofList]
  repeat' first | apply counted _ (by decide +kernel) (by decide +kernel)
                | apply seq (leaf _ (by decide +kernel) (by decide +kernel))
                | exact leaf _ (by decide +kernel) (by decide +kernel)

private theorem accCallPhase (a f d : Fin 200)
    (x : Phase (.cp 103 a)) (y : Phase (.cp 104 f)) (z : Phase (.cp d 105)) :
    Phase (accCall a f d) :=
  seq x (seq y (seq accumulator (seq z (leaf .nop (by decide +kernel) (by decide +kernel)))))

local macro "column_leaf" : tactic =>
  `(tactic| exact leaf _ (by decide +kernel) (by decide +kernel))

local macro "column_acc" : tactic =>
  `(tactic| apply accCallPhase <;> column_leaf)

private def Indexed (p : ℕ → Code) : Prop :=
  ∃ w : ℕ, ∀ i M K l, i ≤ M → Fit M l → l (reg 8) ≤ K →
    (phys (p i)).timeBoundT l ≤ w*((K+1)*(M+1)^7) ∧
    Fit M ((phys (p i)).lenBoundT l) ∧ (phys (p i)).lenBoundT l (reg 8) ≤ K

private theorem constant {p : Code} (h : Phase p) : Indexed (fun _ => p) :=
  let ⟨w,hw⟩ := h
  ⟨w,fun _ M K l _ => hw M K l⟩

private theorem cons {p : ℕ → Code} {ps : ℕ → List Code} (hp : Indexed p)
    (hs : Indexed (fun i => ofList (ps i))) : Indexed (fun i => ofList (p i :: ps i)) := by
  obtain ⟨u,b⟩ := hp
  obtain ⟨v,c⟩ := hs
  refine ⟨u+v,fun i M K l hi fit h8 => ?_⟩
  obtain ⟨t,f,r⟩ := b i M K l hi fit h8
  obtain ⟨s,g,h⟩ := c i M K _ hi f r
  exact ⟨(Nat.add_le_add t s).trans_eq (Nat.add_mul ..).symm,g,h⟩

private theorem seek (src tmpl dst sc : Fin 200) (hd : dst ≠ 8) (hc : sc ≠ 8) :
    Indexed (segC src tmpl dst sc) := by
  refine ⟨segmentWeight src tmpl dst sc,fun i M K l hi fit h8 => ?_⟩
  have h := segment_bound src tmpl dst sc i M l fit
  have keep : ∀ j, 8 ∉ wr (dropsC sc tmpl j) := by
    intro j
    induction j with
    | zero => simp [dropsC,wr]
    | succ j ih => simp [dropsC,wr,ih,Ne.symm hc]
  have save := preserves_compile (segC src tmpl dst sc i) 8
    (by simp [segC,wr_ofList,wr,keep,Ne.symm hc,Ne.symm hd])
  let e : Fin 247 ↪ Fin 352 := ⟨Fin.castAdd 105,Fin.castAdd_injective ..⟩
  have eq := (Tape.Prog.lenBoundT_map_apply e (compile (segC src tmpl dst sc i)).flat l (tWd 8)).trans
    (Tape.Prog.lenBoundT_of_preserves _ _ (XProg.preserves_flat _ _ save) _)
  refine ⟨h.1.trans ?_,h.2,eq.le.trans h8⟩
  rw [Nat.mul_assoc]
  apply Nat.mul_le_mul_left
  calc (i+1)*(M+1)^2 ≤ (M+1)*(M+1)^2 := by gcongr
       _ = (M+1)^3 := by ring
       _ ≤ (M+1)^7 := Nat.pow_le_pow_right (by omega) (by decide)
       _ ≤ _ := Nat.le_mul_of_pos_left _ (by omega)

private theorem mul_phase : Indexed mulC := by
  unfold mulC
  apply cons (seek _ _ _ _ (by decide) (by decide))
  apply cons (constant (leaf _ (by decide +kernel) (by decide +kernel)))
  apply cons (constant (by column_acc))
  apply cons (constant (by column_acc))
  apply cons (constant (leaf _ (by decide +kernel) (by decide +kernel)))
  apply cons (seek _ _ _ _ (by decide) (by decide))
  apply cons (constant (by column_acc))
  apply cons (seek _ _ _ _ (by decide) (by decide))
  apply cons (seek _ _ _ _ (by decide) (by decide))
  apply cons (constant (leaf _ (by decide +kernel) (by decide +kernel)))
  apply cons (constant (leaf _ (by decide +kernel) (by decide +kernel)))
  apply cons (constant (leaf _ (by decide +kernel) (by decide +kernel)))
  exact constant (leaf .nop (by decide +kernel) (by decide +kernel))

/-- Each physical multiplication at a layer with register 8 bounded by K costs
O((K+1)(M+1)^7), including the variable segment seeks and all three accumulators. -/
theorem multiply_column_bound : ∃ w : ℕ, ∀ i M K (l : Fin 352 → ℕ),
    i ≤ M → (∀ j, l j ≤ M) → l (Fin.castAdd 105 (tWd 8)) ≤ K →
    (first 105 (compile (mulC i)).flat).timeBoundT l ≤ w*((K+1)*(M+1)^7) ∧
    (∀ j, (first 105 (compile (mulC i)).flat).lenBoundT l j ≤ M) ∧
    (first 105 (compile (mulC i)).flat).lenBoundT l (Fin.castAdd 105 (tWd 8)) ≤ K := mul_phase

/-- Uniform per-instruction budget with the physical column template carried through. -/
def ColumnPhase (p : Tape.Prog 352) (M K w : ℕ) : Prop :=
  ∀ l, Fit M l → l (reg 8) ≤ K →
    p.timeBoundT l ≤ w*((K+1)*(M+1)^7) ∧ Fit M (p.lenBoundT l) ∧ p.lenBoundT l (reg 8) ≤ K

theorem ColumnPhase.seq {p q : Tape.Prog 352} {M K u v}
    (a : ColumnPhase p M K u) (b : ColumnPhase q M K v) :
    ColumnPhase (p.seq q) M K (u+v) := by
  intro l fit h8
  obtain ⟨t,f,r⟩ := a l fit h8
  obtain ⟨s,g,h⟩ := b _ f r
  exact ⟨(Nat.add_le_add t s).trans_eq (Nat.add_mul ..).symm,g,h⟩

theorem ColumnPhase.mono {p : Tape.Prog 352} {M K u v}
    (a : ColumnPhase p M K u) (h : u ≤ v) : ColumnPhase p M K v := by
  intro l fit h8
  have z := a l fit h8
  exact ⟨z.1.trans (Nat.mul_le_mul_right _ h),z.2⟩

/-- Every set-bit round, including its three accumulator calls, uses the column
template for the outer count. The gadget accumulation obeys the same budget. -/
theorem round_column_phases :
    ∃ u v : ℕ, ∀ M K, ColumnPhase (phys roundC) M K u ∧ ColumnPhase (phys accumulate) M K v := by
  have round : Phase roundC := by
    unfold roundC
    simp only [ofList]
    repeat' first | apply seq (by column_acc) | apply seq (by column_leaf) | column_leaf
  have acc : Phase accumulate := by column_leaf
  obtain ⟨u,hu⟩ := round
  obtain ⟨v,hv⟩ := acc
  exact ⟨u,v,fun M K => ⟨hu M K,hv M K⟩⟩

end AdvancedEncryption.ExpLUT.LayerFamily.Address
