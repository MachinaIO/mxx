import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerAccumulatorLower
import SigabaNeoStd.Machines.Prog.XAbs
import SigabaNeoStd.Lattices.ProgAlgo.ValPhysicalCost
import SigabaNeoStd.Lattices.ProgAlgo.Mersenne.VMCost

namespace AdvancedEncryption.ExpLUT.LayerFamily.Address
open SigabaNeo SigabaNeo.Tape Tape.Prog Tape.RingVM Tape.Sym Tape.Prog.SpecT Tape.Prog.MersenneT
open AdvancedEncryption.PE.TapeBanks

private abbrev bank : Fin 247 ↪ Fin 352 := ⟨Fin.castAdd 105, Fin.castAdd_injective ..⟩
private abbrev op := (eOp 37 (by decide) 2 (Or.inl rfl) true true).trans bank
private abbrev loader (i : ℕ) (hi : i < 40) (a : Fin 200) := (mkE (fIn i hi a) (fIn_inj i hi a)).trans bank
private abbrev X := Fin 352 → ℕ
private abbrev env (M N K : ℕ) := vars M N K 0 0 0 0

/-- The arithmetic certificate counts sweeps on the 37 operation tapes.
Each sweep is charged at the capacity of the full 352-tape decryptor. -/
private theorem operation_bound (l : X) (M N K : ℕ) (peak : supB l ≤ M)
    (a : l (op 1) ≤ N*K) (b : l (op 2) ≤ N*K) (k : l (op 3) ≤ K) (n : l (op 4) ≤ N) :
    (map op mulRMP).timeBoundT l ≤ (2*M+3)*pEval (env M N K) wMulRM := by
  have head : ∀ j : Fin 37, j.val < 5 → l (op j) ≤ ℓRing M N K j := by
    intro ⟨j,hj⟩ small
    interval_cases j <;> first | exact a | exact b | exact k | exact n | exact (le_supB _ _).trans peak
  let σ := σRing ++ List.replicate 32 pTop
  have fits : ∀ j, l (op j) ≤ bnd (env M N K) σ j := by
    intro j
    change _ ≤ pEval _ (aGet (σRing ++ List.replicate 32 pTop) j.val)
    by_cases h : j.val < 5
    · rw [aGet_append_lt _ _ _ h]
      exact (head j h).trans (ℓRing_le M N K 0 0 0 0 j)
    · rw [aGet_append_ge _ _ _ (show 5 ≤ j.val by omega) j.isLt,pEval_pTop]
      exact (le_supB _ _).trans peak
  exact (sound_of_check checkT_mulRMP (env M N K) 352 op op.injective l fits
    (fun j => (le_supB l j).trans peak)).2

private theorem after {p : Tape.Prog 352} (h : p.NoGrow) (l : X) {M : ℕ} (peak : supB l ≤ M) :
    supB (p.lenBoundT l) ≤ M :=
  supB_le_of (Tape.Sym.lenBoundT_le_const _ h fun i => (le_supB _ i).trans peak)

private abbrev ldA := map (loader 1 (by decide) 85) ValVM.inP
private abbrev ldB := map (loader 2 (by decide) 87) ValVM.inP
private abbrev st := (mkE (fOut 88) (fOut_inj 88)).trans bank

/-- The compiled product instruction of the digit dot product. Only the
N, K and ring-word templates constrain the bound on its entry tapes. -/
theorem digit_product_upper (l : X) (M N K : ℕ) (peak : supB l ≤ M)
    (hn : l (bank tN) ≤ N) (hk : l (bank tK) ≤ K) (hr : l (bank tNK) ≤ N*K) :
    (first 105 (compile (.mul 88 85 87)).flat).timeBoundT l ≤
      (2*M+3)*(18+12*(N*K)+pEval (env M N K) wMulRM) := by
  let x := ldA.lenBoundT l
  let y := ldB.lenBoundT x
  let z := (map op mulRMP).lenBoundT y
  have px : supB x ≤ M := after (by rfl : ldA.NoGrow) l peak
  have py : supB y ≤ M := after (by rfl : ldB.NoGrow) x px
  have pz : supB z ≤ M := after (noGrow_mulRMP.map op) y py
  have head (i j : Fin 352) (h : (ldA.seq ldB).widthSource i = some j) :
      y i = l j := widthSource_sound _ _ _ _ h
  have mul := operation_bound y M N K py
    ((head _ (bank tNK) (by decide +kernel)).le.trans hr)
    ((head _ (bank tNK) (by decide +kernel)).le.trans hr)
    ((head _ (bank tK) (by decide +kernel)).le.trans hk)
    ((head _ (bank tN) (by decide +kernel)).le.trans hn)
  have a := ValVM.operand_physical_clock (loader 1 (by decide) 85) l M peak
  have b := ValVM.operand_physical_clock (loader 2 (by decide) 87) x M px
  have xw : x ((loader 2 (by decide) 87) 1) = l (bank tNK) :=
    widthSource_sound ldA l _ _ (by decide +kernel)
  rw [xw] at b
  change ldA.timeBoundT l ≤ (2*M+3)*(7+6*l (bank tNK)) at a
  have store := ValVM.result_physical_clock st z M pz
  change (map (Fin.castAdd 105) (map _ ValVM.inP)).timeBoundT l +
    ((map (Fin.castAdd 105) (map _ ValVM.inP)).timeBoundT _ +
    ((map (Fin.castAdd 105) (map _ mulRMP)).timeBoundT _ +
      (map (Fin.castAdd 105) (map _ ValVM.outP)).timeBoundT _)) ≤ _
  simp only [Prog.map_map]
  change ldA.timeBoundT l + (ldB.timeBoundT x + ((map op mulRMP).timeBoundT y +
    (map st ValVM.outP).timeBoundT z)) ≤ _
  apply (Nat.add_le_add a (Nat.add_le_add b (Nat.add_le_add mul store))).trans
  rw [← Nat.mul_add,← Nat.mul_add,← Nat.mul_add]
  exact Nat.mul_le_mul_left _ (by omega)

private abbrev productCode := first 105 (compile (.mul 88 85 87)).flat

private def inputGrade (i : Fin 352) : ℕ :=
  if i = bank (tWd 183) then 12 else if i = bank tN ∨ i = bank tK then 3 else 0

set_option maxRecDepth 80000 in
private theorem product_grade : 20 ≤
    (FirstRound.analyzeAt (bank (tWd 183)) productCode inputGrade).1 := by decide +kernel

/-- The lower bound uses only the ring-dimension templates and the ambient matrix. -/
theorem digit_product_lower (n : ℕ) (hn : 1 ≤ n) (l : X) (hN : n^2 ≤ l (bank tN))
    (hK : n^2 ≤ l (bank tK)) (matrix : n^11 ≤ l (bank (tWd 183))) :
    n^19 ≤ productCode.timeBoundT l := by
  have fits (j : Fin 352) : FirstRound.value n (inputGrade j) ≤ l j := by
    unfold inputGrade
    split
    · rename_i h; subst j; exact matrix
    · split
      · rename_i h; rcases h with rfl | rfl <;> assumption
      · exact Nat.zero_le _
  obtain ⟨d,eq⟩ := Nat.exists_eq_add_of_le product_grade
  have h := (FirstRound.soundAt (bank (tWd 183)) hn productCode inputGrade l fits).1
  rw [eq,show 20+d = (19+d)+1 by omega] at h
  exact (Nat.pow_le_pow_right hn (by omega : 19 ≤ 19+d)).trans h

/-- Tight degree of the compiled multiplication under the growing family's
template widths. Operand words and scratch can have any contents up to the ambient cap. -/
theorem digit_product_bounds (S : ℕ) (hS : 0 < S) (l : ℕ → X)
    (capacity : PolyCost (fun t => supB (l t)) 11)
    (dim : ∀ t, let D := dimensions (address S) (t+1)
      l t (bank tN) = D.N ∧ l t (bank tK) = D.K ∧ l t (bank tNK) ≤ D.N*D.K)
    (matrix : ∀ t, (t+1)^11 ≤ l t (bank (tWd 183))) :
    ∃ C : ℕ, ∀ t : ℕ, (t+1)^19 ≤ productCode.timeBoundT (l t) ∧
      productCode.timeBoundT (l t) ≤ C*(t+1)^19 := by
  let b := address S
  let N t := (dimensions b (t+1)).N
  let K t := (dimensions b (t+1)).K
  let M t := supB (l t)
  have nDeg : PolyCost N 2 := (show PolyCost (fun n => (dimensions b n).N) 2 from
    ⟨_,ring_size_upper b⟩).succIndex
  have unit : PolyCost (unitSize b) 1 := ⟨b+16,fun n => by simp [unitSize]⟩
  have kDeg : PolyCost K 2 := ((PolyCost.const 1024).mul (unit.pow 2)).succIndex
  have degrees : Degrees (fun t => env (M t) (N t) (K t)) [11,2,2,0,0,0,0] :=
    .cons capacity (.cons nDeg (.cons kDeg (.cons (.const 0) (.cons (.const 0)
      (.cons (.const 0) (.cons (.const 0) .nil))))))
  have sweeps : PolyCost (fun t => pEval (env (M t) (N t) (K t)) wMulRM) 8 :=
    degrees.polyCost wMulRM
  have work := ((PolyCost.const 18).add ((PolyCost.const 12).mul (nDeg.mul kDeg))).add sweeps
  obtain ⟨C,upper⟩ := (((PolyCost.const 2).mul capacity).add (PolyCost.const 3)).mul work
  refine ⟨C,fun t => ?_⟩
  obtain ⟨hn,hk,hw⟩ := dim t
  obtain ⟨n,k⟩ := dimension_floors S hS (t+1)
  exact ⟨digit_product_lower _ (Nat.succ_pos _) _ (n.trans_eq hn.symm)
    (((Nat.le_succ _).trans k).trans_eq hk.symm) (matrix t),
    (digit_product_upper _ _ _ _ le_rfl hn.le hk.le hw).trans (upper t)⟩

/-- A path through sequential code and the first iteration of counted loops. -/
private inductive Path where
  | here | left (p : Path) | right (p : Path) | round (p : Path)

private def findProduct : Code → Option Path
  | .mul 88 85 87 => some .here
  | .seq a b => match findProduct a with
    | some p => some (.left p)
    | none => (findProduct b).map .right
  | .rep _ b => (findProduct b).map .round
  | _ => none

private abbrev initCall := Code.seq (AdvancedEncryption.ExpLUT.Prog.deintCall 120 122 123)
  (AdvancedEncryption.ExpLUT.Prog.accCall 177 122 124)
private def path := (findProduct initCall).getD .here

/-- The prefix ends just after the indicated loop counters have been decremented. -/
private def toProduct : Code → Path → Tape.Prog 352
  | .seq p _,.left a => toProduct p a
  | .seq p q,.right a => .seq (first 105 (compile p).flat) (toProduct q a)
  | .rep c p,.round a => .seq (tl (bank (tWd c))) (toProduct p a)
  | _,_ => cp 0 0

private def admissible (s : Fin 352 → ℕ) : Code → Path → Bool
  | .seq p _,.left a => admissible s p a
  | .seq p q,.right a => admissible
      (FirstRound.analyzeAt (bank (tWd 183)) (first 105 (compile p).flat) s).2 q a
  | .rep c p,.round a => s (bank (tWd c)) != 0 && admissible (Function.update s (bank (tWd c)) 0) p a
  | .mul d a b,.here => decide (d = 88 ∧ a = 85 ∧ b = 87)
  | _,_ => false

private theorem reachable (c : Code) (p : Path) (s : Fin 352 → ℕ) (ok : admissible s c p = true)
    (n : ℕ) (hn : 1 ≤ n) (l : X) (fit : ∀ j, FirstRound.value n (s j) ≤ l j) :
    productCode.timeBoundT ((toProduct c p).lenBoundT l) ≤ (first 105 (compile c).flat).timeBoundT l := by
  induction c generalizing p s l with
  | seq a b ia ib =>
    cases p with
    | left p => exact (ia _ _ ok _ fit).trans (Nat.le_add_right ..)
    | right p =>
      have h := FirstRound.soundAt (bank (tWd 183)) hn (first 105 (compile a).flat) s l fit
      exact (ib p _ ok _ h.2).trans (Nat.le_add_left ..)
    | _ => contradiction
  | rep c a ih =>
    cases p with
    | round p =>
      obtain ⟨pos,ok'⟩ := Bool.and_eq_true_iff.mp ok
      let i := bank (tWd c)
      have positive : 1 ≤ l i := by
        rcases h : s i with _ | d
        · change (s i != 0) = true at pos; simp [h] at pos
        · have h' := fit i; rw [h] at h'; exact Nat.le_trans (Nat.pow_pos hn : 1 ≤ n^d) h'
      have lower (j) : FirstRound.value n ((Function.update s i 0) j) ≤ tailB i l j := by
        by_cases eq : j = i
        · subst j; simp [FirstRound.value]
        · simpa [tailB,Function.update_of_ne eq] using fit j
      have t := ih p _ ok' (tailB i l) lower
      have h := loop_entry_lower i (first 105 (compile a).flat) l
      exact t.trans ((Nat.le_add_left ..).trans ((Nat.le_mul_of_pos_left _ positive).trans h))
    | _ => contradiction
  | mul d a b =>
    cases p <;> try contradiction
    obtain ⟨rfl,rfl,rfl⟩ := of_decide_eq_true ok
    change productCode.timeBoundT (Function.update l 0 (l 0)) ≤ productCode.timeBoundT l
    rw [Function.update_eq_self]
  | _ => cases p <;> contradiction

private def entryGrade (j : Fin 352) :=
  if j = bank (tWd 8) ∨ j = bank (tWd 4) then 3 else 0

set_option maxRecDepth 80000 in
private theorem path_active : admissible entryGrade initCall path = true := by decide +kernel

private abbrev toWord := toProduct initCall path

/-- First dot-product multiplication in the first matrix accumulator of layer i. -/
noncomputable def productInput (S : ℕ) (hS : 0 < S) (t i : ℕ) : X :=
  toWord.lenBoundT (accumulatorInput S hS t i)

private theorem input_width (r : Fin 247) (h : toWord.widthSource (bank r) = some (bank r))
    (l : X) : toWord.lenBoundT l (bank r) = l (bank r) := widthSource_sound _ _ _ _ h

theorem first_product_in_accumulator (S : ℕ) (hS : 0 < S) (t i : ℕ) :
    productCode.timeBoundT (productInput S hS t i) ≤
      (first 105 (compile initCall).flat).timeBoundT (accumulatorInput S hS t i) := by
  obtain ⟨_,_,_,_,h4,h8⟩ := accumulator_input_layout S hS t i
  apply reachable initCall path entryGrade path_active (t+1) (Nat.succ_pos _)
  intro j
  unfold entryGrade
  split
  · rename_i eq; rcases eq with rfl | rfl <;> assumption
  · exact Nat.zero_le _

set_option maxRecDepth 80000 in
theorem layer_product_bounds (S : ℕ) (hS : 0 < S) (idx : ℕ → ℕ) (hi : ∀ t, idx t ≤ t) :
    ∃ C : ℕ, ∀ t, let c := productCode.timeBoundT (productInput S hS t (idx t))
      (t+1)^19 ≤ c ∧ c ≤ C*(t+1)^19 := by
  have cap := accumulator_input_capacity S hS idx fun t => (hi t).trans (Nat.le_succ t)
  apply digit_product_bounds S hS
  · exact cap.mono fun t => after (by decide +kernel : toWord.noGrowB = true) _ le_rfl
  · intro t
    obtain ⟨hn,hk,hr,_⟩ := accumulator_input_layout S hS t (idx t)
    exact ⟨(input_width _ (by decide +kernel) _).trans hn,
      (input_width _ (by decide +kernel) _).trans hk, ((input_width _ (by decide +kernel) _).trans hr).le⟩
  · intro t
    exact (accumulator_input_layout S hS t (idx t)).2.2.2.1.trans_eq
      (input_width _ (by decide +kernel) _).symm

end AdvancedEncryption.ExpLUT.LayerFamily.Address
