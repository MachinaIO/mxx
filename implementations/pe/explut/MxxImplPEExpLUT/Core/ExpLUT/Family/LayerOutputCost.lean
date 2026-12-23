import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerTailClock
import MxxImplPEExpLUT.Core.ExpLUT.Prog.EncOutputTime

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Tape Tape.Prog Prog EncW

noncomputable def arithmeticEntry (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  lenBoundT (EncW.Layer.encInitP (dimensions (address S) (t+1)) (t+1) S) (loaderEntry S hS t)

noncomputable def arithmeticClock (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  timeBoundT (map coreTape (encCoreP (dimensions (address S) (t+1)))) (arithmeticEntry S hS t)

private theorem arithmetic_space (S : ℕ) (hS : 0 < S) (t : ℕ) :
    ∀ i, lenBoundT (map coreTape (encCoreP (dimensions (address S) (t+1)))) (arithmeticEntry S hS t) i ≤
      max (loaderCapacity S t) (2^address S) := by
  simp only [encCoreP,map_seq_enc,map_map_enc,lenBoundT_seq_enc]
  exact Sym.lenBoundT_le_const _ (noGrow_tailP.map _) (tail_entry_space S hS t)

private theorem cleanup_bounds (m : ℕ) (l : Fin 326 → ℕ) (h : ∀ i, l i ≤ m) :
    timeBoundT eraseNonoutput l ≤ 326*(2*(m+326)+5) ∧ ∀ i, lenBoundT eraseNonoutput l i ≤ m := by
  constructor
  · exact timeBoundT_le_pcount _ (loopFree_eraseP _) l h |>.trans (by
      simp only [pcount_eraseP,List.length_map,List.length_finRange]; rfl)
  · intro i
    rw [eraseNonoutput,lenBoundT_eraseP]
    split <;> first | exact h i | omega

/-- The part of the compiled machine clock outside the four arithmetic phases. -/
noncomputable def encryptionOverhead (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  (encMachine S hS t).time - arithmeticClock S hS t

set_option maxRecDepth 20000 in
private theorem machine_clock_parts (S : ℕ) (hS : 0 < S) (t : ℕ) :
    let D := dimensions (address S) (t+1)
    let x := lenBoundT (map coreTape (encCoreP D)) (arithmeticEntry S hS t)
    let y := lenBoundT eraseNonoutput x
    (encMachine S hS t).time = 2*encryptionInputBits S hS t + 2 + beforeCoreClock S hS t +
      arithmeticClock S hS t + timeBoundT eraseNonoutput x + XProg.timeBoundT frameCiphertextP y +
      (2 * XProg.lenBoundT frameCiphertextP y 0 + 2) := by
  let D := dimensions (address S) (t+1)
  let p := EncW.Layer.encProgram D t S 16 6 (floodBits (address S) (t+1))
  change (2*encryptionInputBits S hS t+2) + p.timeBoundT (loaded S hS t) +
    (2*p.lenBoundT (loaded S hS t) 0+2) = _
  rw [show p.timeBoundT (loaded S hS t) = _ from encryption_clock_split S hS t]
  simp only [beforeCoreClock,arithmeticClock,arithmeticEntry,EncW.Layer.cleanCoreP,
    EncW.Layer.initializedCoreP,timeBoundT_seq,lenBoundT_seq_enc,loaderEntry,Nat.add_assoc]
  rfl

theorem encryption_clock_eq (S : ℕ) (hS : 0 < S) (t : ℕ) :
    (encMachine S hS t).time = arithmeticClock S hS t + encryptionOverhead S hS t := by
  have h := machine_clock_parts S hS t
  dsimp only at h
  unfold encryptionOverhead
  omega

theorem encryption_overhead_degree (S : ℕ) (hS : 0 < S) :
    PolyCost (encryptionOverhead S hS) 22 := by
  let m t := max (loaderCapacity S t) (2^address S)
  have hm : PolyCost m 11 := (loader_capacity_degree S).max (.const _)
  have frame := (PolyCost.const 100).mul ((hm.add (.const 1)).pow 2)
  have load := ((PolyCost.const 2).mul (encryptionInput_degree S hS)).add (.const 2)
  have pre := (front_degree S hS).add (loader_clock_degree S hS)
  have clean := (PolyCost.const 326).mul (((PolyCost.const 2).mul (hm.add (.const 326))).add (.const 5))
  have emit := ((PolyCost.const 2).mul (((PolyCost.const 3).mul hm).add (.const 1))).add (.const 2)
  apply ((((load.add pre).add clean).add frame).add emit).mono
  intro t
  have h := machine_clock_parts S hS t
  dsimp only at h
  have c := cleanup_bounds _ _ (arithmetic_space S hS t)
  have f := outFrame_bounds _ _ c.2
  rw [←time_frameCiphertextP, ←len_frameCiphertextP] at f
  have e := f.2 0
  change _ ≤ 2*encryptionInputBits S hS t+2+beforeCoreClock S hS t+
    326*(2*(m t+326)+5)+100*(m t+1)^2+(2*(3*m t+1)+2)
  unfold encryptionOverhead
  dsimp only [m]
  omega

theorem encryption_overhead_lower (S : ℕ) (hS : 0 < S) (t : ℕ) :
    (t+1)^22 ≤ encryptionOverhead S hS t := by
  have h := machine_clock_parts S hS t
  dsimp only [beforeCoreClock] at h
  have p := front_clock_lower S hS t
  unfold encryptionOverhead
  omega

theorem encryption_overhead_tight (S : ℕ) (hS : 0 < S) :
    TightCost (encryptionOverhead S hS) (.polynomial 22 (by decide)) := by
  apply TightCost.of_polynomial _ ((encryption_overhead_degree S hS).costLe (by decide)) 1
  exact Filter.Eventually.of_forall fun t => by
    have h := (Nat.pow_le_pow_left (Nat.le_succ t) 22).trans (encryption_overhead_lower S hS t)
    rw [one_mul]
    convert (show (t : ℝ)^22 ≤ (encryptionOverhead S hS t : ℝ) from by exact_mod_cast h) using 1
    norm_num

theorem encryption_clock_of_arithmetic {S d : ℕ} (hS : 0 < S)
    (h : PolyCost (arithmeticClock S hS) d) :
    PolyCost (fun t => (encMachine S hS t).time) (max d 22) :=
  (h.add (encryption_overhead_degree S hS)).mono fun t => (encryption_clock_eq S hS t).le

end AdvancedEncryption.ExpLUT.LayerFamily
