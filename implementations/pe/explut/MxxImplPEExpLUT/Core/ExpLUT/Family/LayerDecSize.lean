import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerDecTemplateCost
import SigabaNeoStd.Machines.Prog.TableCost

namespace AdvancedEncryption.ExpLUT.LayerFamily.Address

open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.RingVM AdvancedEncryption.ExpLUT.Prog
open AdvancedEncryption.PE.TapeBanks

set_option maxRecDepth 10000
set_option maxHeartbeats 1600000

private noncomputable abbrev codeSize (c : Code) := (compile c).flat.size
private theorem size_seqC (p q : Code) : codeSize (.seq p q) = codeSize p + codeSize q := rfl
private theorem size_cons (p : Code) (ps : List Code) :
    codeSize (ofList (p::ps)) = codeSize p + codeSize (ofList ps) := rfl

private theorem drops_size (sc tmpl : Fin 200) (i : ℕ) :
    codeSize (dropsC sc tmpl i) = codeSize .nop + i * codeSize (.drop sc tmpl) := by
  induction i with
  | zero => simp [dropsC]
  | succ i ih => rw [dropsC,size_seqC,ih,Nat.succ_mul,Nat.add_assoc]

private theorem segment_size (src tmpl dst sc : Fin 200) (i : ℕ) :
    codeSize (segC src tmpl dst sc i) = codeSize (segC src tmpl dst sc 0) + i * codeSize (.drop sc tmpl) := by
  simp only [segC,size_cons,drops_size,Nat.zero_mul,Nat.add_zero]
  ac_rfl

private abbrev D (b t : ℕ) := dimensions b (t+1)

theorem order_upper (b : ℕ) : PolyCost (fun t => (D b t).N) 2 :=
  (show PolyCost (fun n => (dimensions b n).N) 2 from ⟨_,ring_size_upper b⟩).succIndex
private theorem width_upper (b : ℕ) : PolyCost (fun t => (D b t).K) 2 := by
  have h : PolyCost (fun n => (dimensions b n).K) 2 :=
    ⟨1024*(b+16)^2, fun n => by change 1024*((b+16)*(n+1))^2 ≤ _; rw [mul_pow,←mul_assoc]⟩
  exact h.succIndex

private theorem mul_size (i : ℕ) : codeSize (mulC i) = codeSize (mulC 0) +
    i*(codeSize (.drop 121 77)+codeSize (.drop 121 10)+codeSize (.drop 121 6)+codeSize (.drop 121 6)) := by
  simp only [mulC,size_cons]
  simp only [segment_size (i := i),Nat.mul_add]
  ac_rfl

private noncomputable def roundLimit (D : Dims) :=
  60*(2*D.N+1) + codeSize roundC + (Tape.Prog.prim (.copy (0 : Fin 247) 0)).size

private theorem round_size (D : Dims) (j b : ℕ) : (addressRound D j b).size ≤ roundLimit D := by
  unfold addressRound; split
  · have h := Tape.Prog.size_le_pcount _ (Tape.Prog.loopFree_putW (tWd 20) (List.replicate (κD D b) false))
    rw [Tape.Prog.pcount_putW,List.length_replicate] at h
    have u : κD D b ≤ 2*D.N := Nat.le_of_lt (Nat.mod_lt _ (by have := D.N_pos; omega))
    change _ + codeSize roundC ≤ _
    exact (Nat.add_le_add_right (h.trans (Nat.mul_le_mul_left _ (Nat.succ_le_succ u))) _).trans
      (Nat.le_add_right ..)
  · exact Nat.le_add_left ..

private theorem rounds_size (D : Dims) (j : ℕ) : ∀ b, (rounds D j b).size ≤
    (Tape.Prog.prim (.copy (0 : Fin 247) 0)).size + b*(codeSize loadOperands + roundLimit D)
  | 0 => by simp [rounds]
  | b+1 => by
    rw [rounds,Tape.Prog.size_seq,Tape.Prog.size_seq,Nat.succ_mul]
    exact (Nat.add_le_add (rounds_size D j b) (Nat.add_le_add_left (round_size D j b) _)).trans_eq (Nat.add_assoc ..)

private noncomputable def productLimit (D : Dims) := codeSize seedAddress +
  (codeSize rewind + ((Tape.Prog.prim (.copy (0 : Fin 247) 0)).size + D.b*(codeSize loadOperands + roundLimit D)))

private theorem product_size (D : Dims) (j : ℕ) : (productAddress D j).size ≤ productLimit D :=
  Nat.add_le_add_left (Nat.add_le_add_left (rounds_size D j D.b) _) _

attribute [local irreducible] PolyCost

private theorem product_degree (b : ℕ) : PolyCost (fun t => productLimit (D b t)) 2 := by
  have hr := ((PolyCost.const 60).mul (((PolyCost.const 2).mul (order_upper b)).add (PolyCost.const 1))).add
    (PolyCost.const (codeSize roundC)) |>.add (PolyCost.const (Tape.Prog.prim (.copy (0 : Fin 247) 0)).size)
  exact (PolyCost.const _).add ((PolyCost.const _).add ((PolyCost.const _).add
    ((PolyCost.const b).mul ((PolyCost.const _).add hr))))

theorem coefficient_capacity_degree (b : ℕ) : PolyCost (fun t => coefficientCapacity (D b t) b t) 4 := by
  have hn := order_upper b
  have hk := width_upper b
  exact
    ((((((((hn.mul hk).add hn).add hk).add (PolyCost.const b)).add (PolyCost.const (2^b))).add
      (PolyCost.const b)).add ((PolyCost.const (b*2^b)).mul PolyCost.index)).add (PolyCost.const 1))

private theorem coefficient_degree (b : ℕ) : PolyCost (fun t => coefficientLimit (D b t) b t) 4 := by
  have lim := coefficient_capacity_degree b
  exact ((PolyCost.const 60).mul (((PolyCost.const 105).mul (lim.add (PolyCost.const 1))).add
    (PolyCost.const 1))).add (PolyCost.const _)

private noncomputable def addLimit (b t : ℕ) :=
  productLimit (D b t) + ((Tape.Prog.cp (Fin.natAdd 247 (MVM.tR rCs)) (Fin.castAdd 105 (tWd 73))).size +
  (coefficientLimit (D b t) b t + ((Tape.Prog.cp (Fin.castAdd 105 (tWd 142)) (Fin.natAdd 247 (MVM.tR rAl))).size
    + codeSize accumulate)))

private theorem add_size (b t i j : ℕ) (hi : i ≤ t) :
    (addAddress (D b t) b t i j).size ≤ addLimit b t := by
  have c := coefficientProgram_size (D b t) b t i j
  have mono : coefficientLimit (D b t) b i ≤ coefficientLimit (D b t) b t := by
    unfold coefficientLimit coefficientCapacity; gcongr
  simp only [addAddress,contribution,first,second,Tape.Prog.size_map,Tape.Prog.size_seq,addLimit]
  exact Nat.add_le_add (product_size ..) (Nat.add_le_add_left
    (Nat.add_le_add_right (c.trans mono) _) _)

private def baseSize := (Tape.Prog.prim (.copy (0 : Fin 352) 0)).size

private theorem addresses_size (b t i : ℕ) (hi : i ≤ t) : ∀ j,
    (addressSum (D b t) b t i j).size ≤ baseSize + j*addLimit b t
  | 0 => by simp [addressSum,baseSize]
  | j+1 => by
    rw [addressSum,Tape.Prog.size_seq,Nat.succ_mul]
    exact (Nat.add_le_add (addresses_size b t i hi j) (add_size b t i j hi)).trans_eq (Nat.add_assoc ..)

private noncomputable def dropSlope := codeSize (.drop 121 77)+codeSize (.drop 121 10)+
  codeSize (.drop 121 6)+codeSize (.drop 121 6)

private noncomputable def layerLimit (b t : ℕ) := (codeSize (mulC 0) + t*dropSlope + codeSize zeroSum) +
  ((baseSize + 2^b * addLimit b t) + codeSize finishLayer)

private theorem layer_size (b t i : ℕ) (hi : i ≤ t) :
    (layer (D b t) b t i).size ≤ layerLimit b t := by
  have m : codeSize (mulC i) ≤ codeSize (mulC 0) + t*dropSlope := by
    rw [mul_size i]; exact Nat.add_le_add_left (Nat.mul_le_mul_right _ hi) _
  change (first 105 (compile (.seq (mulC i) zeroSum)).flat).size + _ ≤ _
  simp only [first,Tape.Prog.size_map,Tape.Prog.size_seq,layerLimit]
  exact Nat.add_le_add (Nat.add_le_add_right m _) (Nat.add_le_add_right (addresses_size b t i hi (2^b)) _)

private theorem traverse_size (b t : ℕ) : ∀ k ≤ t+1,
    (traverse (D b t) b t k).size ≤ baseSize + k*layerLimit b t
  | 0,_ => by simp [traverse,baseSize]
  | k+1,h => by
    rw [traverse,Tape.Prog.size_seq,Nat.succ_mul]
    exact (Nat.add_le_add (traverse_size b t k (by omega)) (layer_size b t k (by omega))).trans_eq (Nat.add_assoc ..)

private theorem traverse_degree (b : ℕ) :
    PolyCost (fun t => (traverse (D b t) b t (t+1)).size) 5 := by
  have addr : PolyCost (addLimit b) 4 := (product_degree b).add ((PolyCost.const _).add
    ((coefficient_degree b).add (PolyCost.const _)))
  have layerCap : PolyCost (layerLimit b) 4 :=
    (((PolyCost.const _).add (PolyCost.index.mul (PolyCost.const dropSlope))).add (PolyCost.const _)).add
      (((PolyCost.const baseSize).add ((PolyCost.const (2^b)).mul addr)).add (PolyCost.const _))
  exact ((PolyCost.const baseSize).add ((PolyCost.index.add (PolyCost.const 1)).mul layerCap)).mono
    (fun t => traverse_size b t _ le_rfl)

theorem machine_states_upper (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => (machine S hS t).states) 11 := by
  let b := address S
  have template := (decTemplates_bounds S (fun _ _ => 0)
    ((PolyCost.const 0).weaken (by decide) |>.mono fun _ => Finset.sup_le fun _ _ => le_rfl)).2.2
  have gen : PolyCost (fun t => EncW.gD (D b t)) 2 :=
    ((PolyCost.const 1).add ((PolyCost.const 2).mul (order_upper b))).mono
      (fun _ => Nat.add_le_add_left (Nat.div_le_self ..) _)
  have put : PolyCost (fun t => (Tape.Prog.putW (tWd 20) (List.replicate (EncW.gD (D b t)) false)).size) 2 := by
    apply Tape.Prog.polySize_of_pcount _ (fun _ => Tape.Prog.loopFree_putW ..)
    simp only [Tape.Prog.pcount_putW,List.length_replicate]
    exact gen.add (PolyCost.const 1)
  have templ : PolyCost (fun t => (setTapes (enc (D b t).N (D b t).K (templates (D b t) (t+1))) initialized).size) 11 := by
    simp only [decTemplates,first,Tape.Prog.size_map] at template
    exact template
  simp only [machine,Tape.Prog.states_toMachineT,framedDec,decryptWords,decryptFields,
    finish,first,Tape.Prog.size_seq,Tape.Prog.size_map]
  exact ((PolyCost.const parseD.size).add (((templ.add (PolyCost.const _)).add
    ((traverse_degree b).add (put.add (PolyCost.const _)))).add (PolyCost.const outputBit.size))).add (PolyCost.const 4)

private theorem literal_size {k} (i : Fin k) (w : List Bool) : w.length ≤ (Tape.Prog.putW i w).size := by
  induction w with
  | nil => exact Nat.zero_le _
  | cons b w ih =>
    change w.length + 1 ≤ (Tape.Prog.putW i w).size + 60
    omega

private theorem installed_size {k} [NeZero k] (fixed : Store k) (i : Fin k) :
    ∀ is, i ∈ is → (fixed i).length ≤ (setTapes fixed is).size
  | j::js,h => by
    rcases List.mem_cons.mp h with rfl | mem
    · exact (literal_size _ _).trans (Nat.le_add_right ..)
    · exact (installed_size fixed i js mem).trans (Nat.le_add_left ..)

/-- The template for all input gadgets includes n polynomial-sized blocks in the actual machine. -/
theorem machine_states_lower (S : ℕ) (hS : 0 < S) (t : ℕ) :
    (t+1)^11 ≤ (machine S hS t).states := by
  let d := D (address S) t
  let tbl := RingVM.enc d.N d.K (templates d (t+1))
  have raw := installed_size tbl (tWd 183) initialized (by decide +kernel)
  have len : (tbl (tWd 183)).length = (t+1)*(4*d.K^2*(2*(2*d.K*(d.N*d.K)))) := by
    change ((RingVM.encO d.N d.K (fun _ => []) (templates d (t+1))) (tWd 183)).length = _
    rw [RingVM.encO_tWd]
    change (List.replicate _ false).length = _
    simp only [List.length_replicate,dmPos,dmDig,dm2,dmCol,Dig,Col,SigabaNeo.Encode.Enum.length_prod,Prog.len_fin]
    ring
  rw [len] at raw
  have lower : (t+1)^11 ≤ (setTapes tbl initialized).size := by
    apply (layer_matrix_floor (address S) (t+1)).trans
    apply le_trans _ raw
    change (t+1)*(4*d.N*d.K^4) ≤ _
    ring_nf; omega
  simp only [machine,Tape.Prog.states_toMachineT,framedDec,decryptWords,first,Tape.Prog.size_seq,Tape.Prog.size_map]
  apply lower.trans
  exact (Nat.le_add_right ..).trans ((Nat.le_add_right ..).trans
    ((Nat.le_add_right ..).trans ((Nat.le_add_left ..).trans (Nat.le_add_right ..))))

/-- Tight degree of the transition table charged once for the entire decryption workload. -/
theorem description_tight (S : ℕ) (hS : 0 < S) :
    TightCost (fun t => (machine S hS t).descLen) (.polynomial 11 (by decide)) := by
  let M t : Machine := { machine S hS t with time := 0 }
  have hu := Machine.costLe_of_time_states (M := M) (d := 11) (by decide) (k := 352) (fun _ => rfl)
    ((PolyCost.const 0).weaken (by decide)) (machine_states_upper S hS)
  have ub : CostLe (fun t => (machine S hS t).descLen) (.polynomial 11 (by decide)) := by
    simpa only [M,Machine.cost,Machine.descLen,Nat.zero_add,Nat.cast_ofNat] using hu
  apply TightCost.of_polynomial _ ub 1
  exact Filter.Eventually.of_forall fun t => by
    have hs := (Nat.pow_le_pow_left (Nat.le_succ t) 11).trans (machine_states_lower S hS t)
    have bound : t^11 ≤ (machine S hS t).descLen := by
      apply hs.trans
      unfold Machine.descLen Machine.entryBits
      exact le_trans (Nat.le_mul_of_pos_left _ (by decide : 0 < 6))
        ((Nat.le_mul_of_pos_right _ (pow_pos (by decide) _)).trans
          ((Nat.le_mul_of_pos_right _ (pow_pos (by decide) _)).trans
            (Nat.le_mul_of_pos_right _ (by omega))))
    simpa using (show (t : ℝ)^11 ≤ ((machine S hS t).descLen : ℝ) by exact_mod_cast bound)

end AdvancedEncryption.ExpLUT.LayerFamily.Address
