import MxxStd.Lattices.ProgAlgo.ValCost
import MxxStd.Machines.Prog.FlatCertificates

namespace SigabaNeo.Tape.ValVM
open Prog SigabaNeo.Tape.Sym

/-- Clock on a physical tape bank, counting external tape lengths on every scan.
The parameter G covers an entire gate instruction including operand transfers. -/
def physicalTime (M V G : ℕ) (B : Fin 120 → ℕ) : Code → ℕ
  | .gate .. => G
  | .mvV .. => (2*M+3)*(4+6*V)
  | .mv _ _ c => (2*M+3)*(4+6*B c)
  | .drop _ c => (2*M+3)*(3+3*B c)
  | .rep c b => B c*(2*M+3+physicalTime M V G B b+1)+2
  | .seq p q => physicalTime M V G B p + physicalTime M V G B q
  | .ifb _ p q => max (physicalTime M V G B p) (physicalTime M V G B q) + 1
  | _ => 2*M+3

private theorem mapped_check {q k} (e : Fin q ↪ Fin k) {p : Prog q} {σ σ' : Asg} {w : Poly}
    (h : check 8 p σ σ' w = true) (ρ : List ℕ) (l : Fin k → ℕ)
    (fit : ∀ j, l (e j) ≤ bnd ρ σ j) (peak : ∀ j, l j ≤ top ρ) :
    (map e p).timeBoundT l ≤ (2 * top ρ + 3) * pEval ρ w := by
  unfold check at h
  rcases hr : absRun 8 p σ with _ | ⟨_,w'⟩
  · simp [hr] at h
  simp only [hr,Bool.and_eq_true] at h
  exact ((absRun_sound 8 p hr ρ k e e.injective l fit peak).2).trans
    (Nat.mul_le_mul_left _ (pEval_le_of_pLe ρ h.2))

private theorem mapped_leaf {q k} (e : Fin q ↪ Fin k) {p : Prog q} {σ' : Asg} {w : Poly}
    (h : check 8 p (xs q) σ' w = true) (M : ℕ) (l : Fin k → ℕ) (peak : supB l ≤ M) :
    (map e p).timeBoundT l ≤ (2*M+3)*pEval (M :: List.ofFn (fun i => l (e i))) w := by
  apply mapped_check e h (M :: List.ofFn (fun i => l (e i))) l
  · intro i
    exact le_of_eq (by simp [bnd,aGet,xs,List.getD_eq_getElem?_getD,pX,pEval,mEval_X])
  · exact fun i => (le_supB l i).trans peak

theorem move_physical_clock {k} (e : Fin 5 ↪ Fin k) (l : Fin k → ℕ) (M : ℕ) (h : supB l ≤ M) :
    (map e mvPc).timeBoundT l ≤ (2*M+3)*(4+6*l (e 4)) := by
  have t := mapped_leaf e check_mvPc M l h
  exact t.trans_eq (by simp [pEval,mEval,List.ofFn_succ])

theorem drop_physical_clock {k} (e : Fin 3 ↪ Fin k) (l : Fin k → ℕ) (M : ℕ) (h : supB l ≤ M) :
    (map e dropPc).timeBoundT l ≤ (2*M+3)*(3+3*l (e 2)) := by
  have t := mapped_leaf e check_dropPc M l h
  exact t.trans_eq (by simp [pEval,mEval,List.ofFn_succ])

theorem operand_physical_clock {k} (e : Fin 6 ↪ Fin k) (l : Fin k → ℕ) (M : ℕ) (h : supB l ≤ M) :
    (map e inP).timeBoundT l ≤ (2*M+3)*(7+6*l (e 1)) := by
  have t := mapped_leaf e check_inP M l h
  exact t.trans_eq (by simp [pEval,mEval,List.ofFn_succ])

theorem result_physical_clock {k} (e : Fin 4 ↪ Fin k) (l : Fin k → ℕ) (M : ℕ) (h : supB l ≤ M) :
    (map e outP).timeBoundT l ≤ (2*M+3)*4 := mapped_leaf e check_outP M l h

variable {H : List ℕ → Prop} {P : Prog 132} (cert : StepCert H P) {k} (e : Fin 256 ↪ Fin k)

private abbrev placed (c : Code) := map e (compileA cert c).toX.flat

private theorem prim_clock (op : Prim k) (pad : op.pad = 0) (M : ℕ) (β : Fin k → ℕ)
    (h : supB β ≤ M) : (Prog.prim op).timeBoundT β ≤ 2*M+3 := by
  simp only [timeBoundT,pad,Nat.add_zero]; omega

/-- A coordinatewise invariant cap lets the same source-level loop analysis
apply to the actual flattened machine, including any live tapes outside its bank. -/
theorem physicalTime_sound (M V G bs0 : ℕ) (B : Fin 120 → ℕ) (β : Fin k → ℕ)
    (peak : supB β ≤ M) (tv : β (e tTV) ≤ V) (word : ∀ i, β (e (tWd i)) ≤ B i)
    (stable : ∀ c, validB bs0 B c = true → (placed cert e c).lenBoundT β ≤ β)
    (gate : ∀ d a b, (placed cert e (.gate d a b)).timeBoundT β ≤ G) :
    ∀ c, validB bs0 B c = true → (placed cert e c).timeBoundT β ≤ physicalTime M V G B c
  | .gate d a b, _ => gate d a b
  | .seq p q, ok => by
    rcases Bool.and_eq_true_iff.mp ok with ⟨hp,hq⟩
    apply Nat.add_le_add (physicalTime_sound M V G bs0 B β peak tv word stable gate p hp)
    exact (timeBoundT_mono _ (stable p hp)).trans (physicalTime_sound M V G bs0 B β peak tv word stable gate q hq)
  | .ifb c p q, ok => by
    rcases Bool.and_eq_true_iff.mp ok with ⟨hp,hq⟩
    exact Nat.add_le_add_right (max_le_max
      (physicalTime_sound M V G bs0 B β peak tv word stable gate p hp)
      (physicalTime_sound M V G bs0 B β peak tv word stable gate q hq)) 1
  | .rep c p, ok => by
    let i := e (tWd c)
    let b := placed cert e p
    have inv : loopStepT i b β ≤ β := (lenBoundT_mono b (tailB_le i β)).trans (stable p ok)
    have t := physicalTime_sound M V G bs0 B β peak tv word stable gate p ok
    apply (timeBoundT_loop_le_of_inv i b le_rfl inv).trans
    apply Nat.add_le_add_right
    apply Nat.mul_le_mul (word c)
    have r := roundTimeT_le b i β
    dsimp only [b] at r ⊢
    change _ ≤ 2*M+3+physicalTime M V G B p+1
    omega
  | .mvV d s, _ => by
    simp only [placed,compileA,physicalTime]
    split
    · exact (prim_clock _ rfl M β peak).trans (Nat.le_mul_of_pos_right _ (by omega))
    · rename_i hds
      let u := (mkE (fMv d s tTV) (fMv_inj hds (Or.inl (by decide)))).trans e
      have t := move_physical_clock u β M peak
      have ref : u 4 = e tTV := congrArg e (fMv_vals d s tTV).2.2.2.2
      rw [ref] at t
      exact t.trans (Nat.mul_le_mul_left _ (by omega))
  | .mv d s c, _ => by
    simp only [placed,compileA,physicalTime]
    split
    · exact (prim_clock _ rfl M β peak).trans (Nat.le_mul_of_pos_right _ (by omega))
    · rename_i distinct
      let u := (mkE (fMv d s (tWd c)) (fMv_inj_wd distinct)).trans e
      have t := move_physical_clock u β M peak
      rw [show u 4 = e (tWd c) from congrArg e (fMv_vals d s _).2.2.2.2] at t
      exact t.trans (Nat.mul_le_mul_left _ (by have := word c; omega))
  | .drop d c, _ => by
    simp only [placed,compileA,physicalTime]
    split
    · exact (prim_clock _ rfl M β peak).trans (Nat.le_mul_of_pos_right _ (by omega))
    · rename_i distinct
      let u := (mkE (fDr d c) (fDr_inj distinct)).trans e
      have t := drop_physical_clock u β M peak
      rw [show u 2 = e (tWd c) from congrArg e (fDr_vals d c).2.2] at t
      exact t.trans (Nat.mul_le_mul_left _ (by have := word c; omega))
  | .cp d s, _ => by simp only [placed,compileA]; split <;> exact prim_clock _ rfl M β peak
  | .clr _, _ | .tl _, _ | .nop, _ => prim_clock _ rfl M β peak

private theorem lift_lengths (x : XProg 256) (cap : Fin 256 → ℕ) (M : ℕ)
    (h : x.lenBoundT cap ≤ cap) :
    let β := embedF e (fun _ => M) cap
    (map e x.flat).lenBoundT β ≤ β := by
  intro β
  have eq : (fun i => β (e i)) = cap := funext (embedF_apply_self e (fun _ => M) cap)
  rw [lenBoundT_map,XProg.lenBoundT_flat,eq]
  intro i
  rcases embedF_cases e β (x.lenBoundT cap) i with ⟨_,hi⟩ | ⟨j,rfl,hj⟩
  · exact hi.le
  · exact hj.le.trans ((h j).trans_eq (congrFun eq j).symm)

/-- Lift the word-length invariant to the full physical store, with the
chosen bounds on the register bank and a common allowance outside it. -/
theorem placed_cap (bs : Fin 132 → ℕ) (V T M : ℕ) (B : Fin 120 → ℕ)
    (h1 : V ≤ bs 1) (h2 : V ≤ bs 2) (ht : ∀ l ≤ bs, P.timeBoundT l ≤ T)
    (hs : ∀ l ≤ bs, P.lenBoundT l ≤ bs) (c : Code) (h : validB (bs 0) B c = true) :
    let cap := encB bs V B
    let β := embedF e (fun _ => M) cap
    (placed cert e c).lenBoundT β ≤ β := by
  intro cap β
  have localInv := inv_compileA cert bs V T (supB cap) B h1 h2 ht hs le_rfl c h
  exact lift_lengths e _ cap M (localInv _ le_rfl).2

/-- At the invariant store the two operand moves leave the arithmetic tapes
within their certified bounds. The arithmetic clock is charged on that same bank. -/
theorem placed_gate (bs : Fin 132 → ℕ) (V M : ℕ) (B : Fin 120 → ℕ)
    (h1 : V ≤ bs 1) (h2 : V ≤ bs 2)
    (peak : let β := embedF e (fun _ => M) (encB bs V B); supB β ≤ M)
    (nogrow : P.NoGrow) (d a b : Fin 120) :
    let β := embedF e (fun _ => M) (encB bs V B)
    (placed cert e (.gate d a b)).timeBoundT β ≤
      (2*M+3)*(2*(7+6*V)+4) + (map (eS.trans e) P).timeBoundT β := by
  intro β
  let A := (mkE (fIn 1 a) (fIn_inj 1 a)).trans e
  let B' := (mkE (fIn 2 b) (fIn_inj 2 b)).trans e
  let O := (mkE (fOut d) (fOut_inj d)).trans e
  let q := map (eS.trans e) P
  let u := (map A inP).lenBoundT β
  let v := (map B' inP).lenBoundT u
  have ap : u ≤ β := by
    have h := lift_lengths e _ _ M ((inv_inP bs V B 1 a h1) _ le_rfl).2
    simpa only [u,A,B',β,Function.Embedding.coe_trans,XProg.flat,map_map] using h
  have bp : v ≤ β := by
    apply (lenBoundT_mono _ ap).trans
    have h := lift_lengths e _ _ M ((inv_inP bs V B 2 b h2) _ le_rfl).2
    simpa only [u,A,B',β,Function.Embedding.coe_trans,XProg.flat,map_map] using h
  have tv : β (e tTV) = V := (embedF_apply_self ..).trans (encB_tTV ..)
  have t1 := operand_physical_clock A β M peak
  have t2 := operand_physical_clock B' β M peak
  rw [show A 1 = e tTV from congrArg e (fIn_vals 1 a).2.1,tv] at t1
  rw [show B' 1 = e tTV from congrArg e (fIn_vals 2 b).2.1,tv] at t2
  have outSpace : supB (q.lenBoundT v) ≤ M := Finset.sup_le fun i _ =>
    lenBoundT_le_const _ (nogrow.map _) (fun j => (bp j).trans ((le_supB β j).trans peak)) i
  have t3 := result_physical_clock O (q.lenBoundT v) M outSpace
  simp only [placed,compileA,XAst.toX,XProg.flat,map,map_map,timeBoundT_seq]
  change (map A inP).timeBoundT β + ((map B' inP).timeBoundT u +
    (q.timeBoundT v + (map O outP).timeBoundT (q.lenBoundT v))) ≤ _
  have hi := (timeBoundT_mono _ ap).trans t2
  have hq := timeBoundT_mono q bp
  change _ ≤ (2*M+3)*(2*(7+6*V)+4) + q.timeBoundT β
  nlinarith only [t1,hi,hq,t3]

end SigabaNeo.Tape.ValVM
