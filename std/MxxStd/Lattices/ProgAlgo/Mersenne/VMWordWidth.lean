import MxxStd.Lattices.ProgAlgo.Mersenne.VM

namespace SigabaNeo.Tape.MVM

private theorem nop_template {t : Fin 105} (lo : 35 ≤ t.val) : nopX.Preserves t := by
  intro j h
  have hv : 32 = t.val := congrArg Fin.val h
  omega

/-- All four unary dimension and ring-word templates survive every compiled VM instruction. -/
theorem compile_preserves_template {t : Fin 105} (lo : 35 ≤ t.val) (hi : t.val ≤ 38) :
    ∀ p : Code, (compile p).Preserves t
  | .nop => nop_template lo
  | .seq p q | .ifb _ p q => ⟨compile_preserves_template lo hi p,compile_preserves_template lo hi q⟩
  | .rep i p => ⟨by intro e; have h : 41+i.val = t.val := congrArg Fin.val e; omega,compile_preserves_template lo hi p⟩
  | .op o d a b => by
    refine ⟨?_,?_,?_,?_,?_⟩
    · intro j hj; have hv := congrArg Fin.val hj
      fin_cases j <;> first | exact Prog.preserves_of_preservesB (by decide) |
        (simp [mkE,fLd,ofV] at hv <;> omega)
    · intro j hj; have hv := congrArg Fin.val hj
      fin_cases j <;> first | exact Prog.preserves_of_preservesB (by decide) |
        (simp [mkE,fLd,ofV] at hv <;> omega)
    · intro j hj
      by_cases h2 : j = 2
      · subst j; exact preserves_op o
      by_cases h3 : j = 3
      · subst j; cases o <;> exact Prog.preserves_of_preservesB (by decide +kernel)
      by_cases h4 : j = 4
      · subst j; cases o <;> exact Prog.preserves_of_preservesB (by decide +kernel)
      have hv : (fOp (t2Of o b) j).val = t.val := congrArg Fin.val hj
      simp only [Fin.ext_iff] at h2 h3 h4
      simp only [fOp,ofV] at hv
      split_ifs at hv <;> omega
    · intro j hj
      by_cases h2 : j = 2
      · subst j; exact Prog.preserves_of_preservesB (by decide +kernel)
      by_cases h3 : j = 3
      · subst j; exact Prog.preserves_of_preservesB (by decide +kernel)
      by_cases h4 : j = 4
      · subst j; exact Prog.preserves_of_preservesB (by decide +kernel)
      have hv : (fCan j).val = t.val := congrArg Fin.val hj
      simp only [Fin.ext_iff] at h2 h3 h4
      simp only [fCan,ofV] at hv
      split_ifs at hv <;> omega
    · intro j hj; have hv := congrArg Fin.val hj
      fin_cases j <;> (simp [mkE,fOut,ofV] at hv <;> omega)
  | .clr r | .tl r => by
    intro j hj; have hv : 41+r.val = t.val := congrArg Fin.val hj; omega
  | .mv d s c => by
    unfold compile; split
    · exact nop_template lo
    · intro j hj; have hv := congrArg Fin.val hj
      fin_cases j <;> first | exact Prog.preserves_of_preservesB (by decide) |
        (simp [mkE,fMv,ofV] at hv <;> omega)
  | .mvR d s => by
    unfold compile; split
    · exact nop_template lo
    · intro j hj; have hv := congrArg Fin.val hj
      fin_cases j <;> first | exact Prog.preserves_of_preservesB (by decide) |
        (simp [mkE,fMv,ofV] at hv <;> omega)
  | .cp d s => by
    unfold compile; split
    · exact nop_template lo
    · intro j hj; have hv := congrArg Fin.val hj
      fin_cases j <;> (simp [mkE,fCp,ofV] at hv <;> omega)
  | .drop d s => by
    unfold compile; split
    · exact nop_template lo
    · intro j hj; have hv := congrArg Fin.val hj
      fin_cases j <;> (simp [mkE,fDr,ofV] at hv <;> omega)
  | .app d s => by
    unfold compile; split <;> intro j hj <;> have hv := congrArg Fin.val hj
    · fin_cases j <;> (simp [mkE,fAp1,ofV] at hv <;> omega)
    · fin_cases j <;> (simp [mkE,fAp,ofV] at hv <;> omega)
  | .eqb f a b => by
    unfold compile; split
    · exact nop_template lo
    · intro j hj; have hv := congrArg Fin.val hj
      fin_cases j <;> (simp [mkE,fEq,ofV] at hv <;> omega)

theorem compile_preserves_word (p : Code) : (compile p).Preserves (37 : Fin 105) :=
  compile_preserves_template (by decide) (by decide) p

/-- The compiler clears its first arithmetic work tape after every ring operation. -/
theorem op_workspace_empty (o : Op) (d a b : Fin 64) (v : Fin 105 → ℕ) :
    (compile (.op o d a b)).lenBoundT v tX0 = 0 := by
  let e := mkE (fOut d) (fOut_inj d)
  have clear (z : Fin 105 → ℕ) : (XProg.frame e (.prog outQ)).lenBoundT z (e 1) = 0 := by
    change embedF e z _ (e 1) = _
    rw [embedF_apply_self]
    rfl
  exact clear _

/-- Any sequence of VM instructions leaves a blank arithmetic work tape blank. -/
theorem compile_workspace_le (p : Code) (v : Fin 105 → ℕ) :
    (compile p).lenBoundT v tX0 ≤ v tX0 := by
  have nop (w : Fin 105 → ℕ) : nopX.lenBoundT w tX0 ≤ w tX0 := by
    let e := mkE (f1 tX0) (f1_inj tX0)
    change embedF e w _ (e 0) ≤ _
    rw [embedF_apply_self]
    exact le_rfl
  induction p generalizing v with
  | op o d a b => rw [op_workspace_empty]; omega
  | nop => exact nop v
  | seq p q ip iq => exact (iq _).trans (ip _)
  | ifb r p q ip iq => exact max_le (ip _) (iq _)
  | rep i p ih =>
    let step := XProg.loopStepT (tR i) (compile p)
    have h (j : ℕ) : (step^[j] v) tX0 ≤ v tX0 := by
      induction j with
      | zero => rfl
      | succ j hj => exact (Function.iterate_succ_apply' step j v) ▸
          ((ih _).trans ((tailB_le _ _ _).trans hj))
    change (Finset.range _).sup (fun j => (step^[j] v) tX0) ≤ v tX0
    exact Finset.sup_le fun j _ => h j
  | clr r =>
    unfold compile
    apply Eq.le (XProg.lenBoundT_of_preserves _ _ ?_ _)
    intro j eq; have h := congrArg Fin.val eq
    fin_cases j <;> simp [mkE,f1,ofV,tX0,tR] at h <;> omega
  | tl r =>
    unfold compile
    apply Eq.le (XProg.lenBoundT_of_preserves _ _ ?_ _)
    intro j eq; have h := congrArg Fin.val eq
    fin_cases j <;> simp [mkE,f1,ofV,tX0,tR] at h <;> omega
  | mv d s c =>
    unfold compile
    split
    · exact nop v
    · apply Eq.le (XProg.lenBoundT_of_preserves _ _ ?_ _)
      intro j eq; have h := congrArg Fin.val eq
      fin_cases j <;> simp [mkE,fMv,ofV,tX0,tR] at h <;> omega
  | mvR d s =>
    unfold compile
    split
    · exact nop v
    · apply Eq.le (XProg.lenBoundT_of_preserves _ _ ?_ _)
      intro j eq; have h := congrArg Fin.val eq
      fin_cases j <;> simp [mkE,fMv,ofV,tX0,tR] at h <;> omega
  | cp d s =>
    unfold compile
    split
    · exact nop v
    · apply Eq.le (XProg.lenBoundT_of_preserves _ _ ?_ _)
      intro j eq; have h := congrArg Fin.val eq
      fin_cases j <;> simp [mkE,fCp,ofV,tX0,tR] at h <;> omega
  | drop d s =>
    unfold compile
    split
    · exact nop v
    · apply Eq.le (XProg.lenBoundT_of_preserves _ _ ?_ _)
      intro j eq; have h := congrArg Fin.val eq
      fin_cases j <;> simp [mkE,fDr,ofV,tX0,tR] at h <;> omega
  | app d s =>
    unfold compile
    split
    · apply Eq.le (XProg.lenBoundT_of_preserves _ _ ?_ _)
      intro j eq; have h := congrArg Fin.val eq
      fin_cases j <;> simp [mkE,fAp1,ofV,tX0,tR] at h <;> omega
    · apply Eq.le (XProg.lenBoundT_of_preserves _ _ ?_ _)
      intro j eq; have h := congrArg Fin.val eq
      fin_cases j <;> simp [mkE,fAp,ofV,tX0,tR] at h <;> omega
  | eqb f a b =>
    unfold compile
    split
    · exact nop v
    · apply Eq.le (XProg.lenBoundT_of_preserves _ _ ?_ _)
      intro j eq; have h := congrArg Fin.val eq
      fin_cases j <;> simp [mkE,fEq,ofV,tX0,tR] at h <;> omega

end SigabaNeo.Tape.MVM
