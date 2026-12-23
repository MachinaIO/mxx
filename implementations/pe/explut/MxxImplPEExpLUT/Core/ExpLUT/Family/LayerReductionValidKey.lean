import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionKeyMaterial
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionProgramClock
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionKeySize
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionStagingClock
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionRowMatrixClock
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionSlabLoop

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup.ValidKey
open SigabaNeo SigabaNeo.Encode SigabaNeo.Tape SigabaNeo.Tape.MVM PE.TapeBanks
  PE.BranchingProgram AdvancedEncryption.ExpLUT.Prog
set_option maxRecDepth 8192
set_option backward.isDefEq.respectTransparency false

private def load (src : Fin 363) (dst : Fin 107) : Tape.Prog 470 :=
  Tape.Prog.cp (Fin.natAdd 363 dst) (Fin.castAdd 107 src)

private abbrev installed (D : Dims) (_b : ℕ) (w : St) (pk query : List Bool) : Store 107 :=
  banks (MVM.enc D.N D.K w) (![pk,query] : Store 2)

private theorem writeReg (D : Dims) (b : ℕ) (w : St) (pk query v : List Bool) (r : Fin 64) :
    Function.update (installed D b w pk query) (rowBank (tR r)) v =
      installed D b (Function.update w r v) pk query := by
  unfold installed MVM.enc
  rw [← MVM.update_tR]
  funext j
  induction j using Fin.addCases (m := 105) (n := 2) with
  | left i =>
    change Function.update (banks _ (![pk,query] : Store 2)) (Fin.castAdd 2 (tR r)) v (Fin.castAdd 2 i) = _
    by_cases h : i = tR r
    · subst i; simp [banks]
    · simp [banks,Function.update_of_ne h,Function.update_of_ne ((Fin.castAdd_injective 105 2).ne h)]
  | right i =>
    have ne : Fin.natAdd 105 i ≠ rowBank (tR r) := by
      intro h; have e := congrArg Fin.val h; change 105+i.val = 41+r.val at e; omega
    simp [Function.update_of_ne ne,banks,Fin.addCases_right]

private noncomputable def install (D : Dims) (b : ℕ) : Tape.Prog 470 :=
  (second 363 (setTapes (installed D b (rowTemplates D b) [] []) (List.finRange 107))).seq <|
  (load 0 105).seq <| (load 359 106).seq <| (load 359 (rowBank (tR rCs))).seq (load 360 (rowBank (tR 2)))

private theorem install_run (D : Dims) (b : ℕ) (pk attr query stream : List Bool) (old : Store 107) :
    let l := KeyMaterial.output pk attr query stream
    (install D b).run (banks l old) = banks l (installed D b (staged D b query stream) pk query) := by
  intro l
  let w := rowTemplates D b
  have saved : Function.update (Function.update (installed D b w [] []) 105 pk) 106 query =
      installed D b w pk query := by
    funext j
    induction j using Fin.addCases (m := 105) (n := 2) with
    | left i =>
      have ne₁ : Fin.castAdd 2 i ≠ 105 := by intro h; have e := congrArg Fin.val h; change i.val = 105 at e; omega
      have ne₂ : Fin.castAdd 2 i ≠ 106 := by intro h; have e := congrArg Fin.val h; change i.val = 106 at e; omega
      simp [Function.update_of_ne ne₁,Function.update_of_ne ne₂,banks]
    | right i => fin_cases i <;> rfl
  have templ : (setTapes (installed D b w [] []) (List.finRange 107)).run old = installed D b w [] [] := by
    rw [setTapes_run]; funext; simp
  simp only [install,load,Tape.Prog.run_seq,second_run,copy_to_second]
  rw [templ]
  change banks l (Function.update (Function.update (Function.update (Function.update
    (installed D b w [] []) 105 pk) 106 query) (rowBank (tR rCs)) query) (rowBank (tR 2)) stream) = _
  rw [saved,writeReg,writeReg]; rfl

private def right : Fin 107 ↪ Fin 470 := ⟨Fin.natAdd 363, by
  intro x y h; apply Fin.ext; simpa using congrArg Fin.val h⟩

abbrev resultPort := right (rowBank (tR 19))
private abbrev width {α : Type} {n : ℕ} (_ : FixedEnc α n) := n

/-- Valid adaptive query, from sampled words and a runtime transition table to one key tape. -/
noncomputable def program (D : Dims) (S t : ℕ) : XProg 470 :=
  .seq (.prog (first 107 (KeyMaterial.program D S t))) <| .seq (.prog (install D (address S))) <|
  .seq (.frame right (readyKey D S t)) (.prog (Tape.Prog.prependN (width (mpkEncAt D (t+1))) 0 resultPort 1 2))

theorem wf (D : Dims) (S t : ℕ) : (program D S t).WF :=
  ⟨((KeyMaterial.program_ok D S t).left 107).1,
    ⟨(Deterministic.right 363 ⟨setTapes_wf ..,setTapes_det ..⟩).1, trivial,trivial,trivial,trivial⟩,
    readyKey_wf ..,Tape.Prog.wf_prependN ..⟩

theorem law (S t : ℕ) (hS : 0 < S) (F : Growing.Program S (t+1))
    (s : Raw (dimensions (address S) (t+1)) (t+1)) (i : CInst (dimensions (address S) (t+1))) :
    let D := dimensions (address S) (t+1)
    let input := KeyMaterial.input ((wordEnc D (t+1)).enc s) (matrixTableWord hS F)
    ((program D S t).law (banks input (fun _ : Fin 107 => []))).map (fun out => out resultPort) =
      (rawSpec S t hS i).key s (predicateWord hS (t+1) F) := by
  intro D input
  let v := PublicEntry.sampledView S t s
  let pk := (mpkEncAt D (t+1)).enc v.1
  let attr := Growing.encAttribute (t+1) s.1
  let query := matrixTableWord hS F
  let stream := MVM.encL D.N D.K ((seRestL D).flatMap (sePkOf D hS F v.1 v.2 (fun j => (s.1 j).val)
    (AdvancedEncryption.ExpLUT.progOf s.2.2.2.2.2.2)))
  let l := KeyMaterial.output pk attr query stream
  let r := installed D (address S) (staged D (address S) query stream) pk query
  have ins : Deterministic (install D (address S)) :=
    (Deterministic.right 363 ⟨setTapes_wf ..,setTapes_det ..⟩).seq
      ((Deterministic.prim _).seq ((Deterministic.prim _).seq ((Deterministic.prim _).seq (Deterministic.prim _))))
  rw [program,XProg.law_seq,XProg.law_prog,Tape.Prog.law_eq_run_of_coinFree _ ((KeyMaterial.program_ok D S t).left 107).2,
    PMF.pure_bind,first_run,KeyMaterial.run S t hS F s i,XProg.law_seq,XProg.law_prog,
    Tape.Prog.law_eq_run_of_coinFree _ ins.2,PMF.pure_bind,install_run,XProg.law_seq,XProg.law_frame]
  change (((readyKey D S t).law (fun j => banks l r (right j))).map (embedF right (banks l r)) |>.bind _).map _ = _
  have proj : (fun j => banks l r (right j)) = r := by funext; simp [right,banks,Fin.addCases_right]
  rw [proj,PMF.bind_map,PMF.map_bind]
  have leftPort (state : Store 107) (j : Fin 363) :
      embedF right (banks l r) state (Fin.castAdd 107 j) = l j := by
    rcases embedF_cases right (banks l r) state (Fin.castAdd 107 j) with h | ⟨k,he,_⟩
    · simpa [banks] using h.2
    · have e := congrArg Fin.val he; change 363+k.val = j.val at e; omega
  have finalStep (state : Store 107) :
      let st := embedF right (banks l r) state
      ((XProg.prog (Tape.Prog.prependN (width (mpkEncAt D (t+1))) 0 resultPort 1 2)).law st).map
        (fun out => out resultPort) = PMF.pure (pk ++ state (rowBank (tR 19))) := by
    intro st
    have zero : st 0 = pk := leftPort state 0
    have one : st 1 = [] := leftPort state 1
    have two : st 2 = [] := leftPort state 2
    rw [XProg.law_prog,Tape.Prog.law_prependN _ (by decide) (by decide) (by decide) (by decide) (by decide)
      (by decide) _ (zero ▸ (mpkEncAt D (t+1)).length v.1) one two,PMF.pure_map,Function.update_self,zero]
    simp [st,resultPort]
  simp only [Function.comp_apply,finalStep]
  exact readyKey_law S t hS s i F r (by funext j; change banks _ _ (Fin.castAdd 2 j) = _; simp only [banks,Fin.addCases_left]; rfl) rfl rfl

private def templateLimit (D : Dims) :=
  let w := D.N*D.K
  1 + D.K + D.N + w + 4*D.K + (4*D.K)*w + D.b +
    (32*D.K^3+12*D.K)*w + 2^D.b + (1+2*D.N) + D.b*2^D.b + D.mb + D.b*(2*(2*D.K))

set_option maxHeartbeats 1800000 in
private theorem template_fits (D : Dims) (r : Fin 64) : (rowTemplates D D.b r).length ≤ templateLimit D := by
  have g : Prog.gD D ≤ 1+2*D.N := Nat.add_le_add_left (Nat.div_le_self ..) _
  have twice := Nat.mul_le_mul_right (D.N*D.K) (by omega : 2*D.K ≤ 4*D.K)
  have once := Nat.mul_le_mul_right (D.N*D.K) (by omega : D.K ≤ 4*D.K)
  have four : 2*(2*D.K) = 4*D.K := by omega
  have nonneg : (0:ℤ) ≤ ((2^D.b : ℕ) : ℤ) := Int.natCast_nonneg _
  simp only [rowTemplates,apply_ite List.length]
  have branch (q : Prop) [Decidable q] {x y z : ℕ} (hx : x ≤ z) (hy : y ≤ z) :
      (if q then x else y) ≤ z := by split <;> assumption
  repeat' apply branch
  all_goals simp only [List.length_replicate,List.length_nil,List.length_cons,MVM.length_encL,
    SigabaNeo.Lattices.Algo.length_encRM,length_seRestL,four,templateLimit]; omega

private theorem installed_fits (D : Dims) (i : Fin 107) :
    ((installed D D.b (rowTemplates D D.b) [] []) i).length ≤ templateLimit D := by
  induction i using Fin.addCases (m := 105) (n := 2) with
  | left i =>
    simp only [installed,banks,Fin.addCases_left,MVM.enc,MVM.encX]
    have nonneg : (0:ℤ) ≤ ((2^D.b : ℕ) : ℤ) := Int.natCast_nonneg _
    repeat' split
    all_goals first | apply template_fits | (simp only [List.length_nil,List.length_replicate,templateLimit]; omega)
  | right i =>
    simp only [installed,banks,Fin.addCases_right]
    fin_cases i <;> exact Nat.zero_le _

private theorem limit_degree (b : ℕ) : PolyCost (fun n => templateLimit (dimensions b n)) 10 := by
  obtain ⟨hn,hk,hm,_⟩ := dimBounds b
  simp only [templateLimit,show ∀ n, (dimensions b n).b = b from fun _ => rfl]
  apply PolyCost.weaken
  · repeat' first | with_reducible assumption | with_reducible exact PolyCost.const _
                  | with_reducible apply PolyCost.add | with_reducible apply PolyCost.mul
                  | with_reducible apply PolyCost.pow
  · decide

private theorem install_count (D : Dims) :
    (install D D.b).LoopFree ∧ (install D D.b).pcount ≤ 107*(templateLimit D+1)+5 := by
  have count := setTapes_count _ _ (installed_fits D) (List.finRange 107)
  simp only [List.length_finRange] at count
  constructor
  · exact ⟨mapStraight _ _ (setTapes_loopFree ..),trivial,trivial,trivial,trivial⟩
  · simp only [install,second,load,Tape.Prog.cp,Tape.Prog.pcount,mapCount]
    omega

/-- Machine resources to install the simulated row evaluator's physical registers. -/
theorem install_resources (b : ℕ) (input : ℕ → Fin 470 → ℕ) {a : ℕ}
    (entry : PolyCost (fun n => supB (input n)) a) :
    PolyCost (fun n => (install (dimensions b n) b).size) 10 ∧
    PolyCost (fun n => (install (dimensions b n) b).timeBoundT (input n)) (10+max a 10) ∧
    PolyCost (fun n => supB ((install (dimensions b n) b).lenBoundT (input n))) (max a 10) := by
  let c := PolyCost.const
  have count := ((c 107).mul ((limit_degree b).add (c 1))).add (c 5)
  let pc := count.mono (f := fun n => (install (dimensions b n) b).pcount) (fun n => (install_count _).2)
  refine ⟨Tape.Prog.polySize_of_pcount _ (fun n => (install_count _).1) pc,?_,?_⟩
  · apply PolyCost.weaken _ (by simp : 10 + max (0+max a 10) 0 ≤ 10 + max a 10)
    exact (pc.mul (((c 2).mul (entry.add pc)).add (c 5))).mono fun n =>
      Tape.Prog.timeBoundT_le_pcount _ (install_count _).1 _ (le_supB _)
  · exact (entry.add pc).mono fun n => Finset.sup_le fun j _ =>
      Tape.Prog.lenBoundT_le_pcount _ (install_count _).1 _ (le_supB _) j

theorem program_size (S : ℕ) {a : ℕ}
    (material : PolyCost (fun t => (KeyMaterial.program (dimensions (address S) (t+1)) S t).size) a) :
    ∃ d, PolyCost (fun t => (program (dimensions (address S) (t+1)) S t).size) d := by
  let b := address S
  let k := PolyCost.const
  have empty : PolyCost (fun _ : ℕ => supB (fun _ : Fin 470 => 0)) 0 := k _
  let bank := (install_resources b _ empty).1.succIndex
  have pk : PolyCost (fun t => width (mpkEncAt (dimensions b (t+1)) (t+1))) 11 :=
    (public_degree b).succIndex.mono fun t => (public_size ..).le
  let total := material.add (bank.add ((readyKey_size S).add (((k 264).mul pk).add (k 72))))
  refine ⟨_,total.mono fun t => ?_⟩
  simp only [program,XProg.size_seq,XProg.size_prog,XProg.size_frame,first,Tape.Prog.size_map,Tape.Prog.size_prependN]
  exact le_rfl

private theorem install_template (D : Dims) (b : ℕ) (l : Fin 470 → ℕ) (r : Fin 64)
    (template : r = rBit1 ∨ r = rTW ∨ r = rTb ∨ r = rTe) :
    (install D b).lenBoundT l (right (rowBank (tR r))) = (rowTemplates D b r).length := by
  let port := right (rowBank (tR r))
  let p := setTapes (installed D b (rowTemplates D b) [] []) (List.finRange 107)
  have keep (src dst) (ne : port ≠ Fin.natAdd 363 dst) (v : Fin 470 → ℕ) :
      (load src dst).lenBoundT v port = v port := by
    simp only [load,Tape.Prog.cp,Tape.Prog.lenBoundT,Prim.lenT,Function.update_of_ne ne]
  have clear (i : Fin 107) (target : i = rowBank (tR 2) ∨ i = rowBank (tR rCs) ∨ i = 106 ∨ i = 105) :
      port ≠ Fin.natAdd 363 i := by
    rcases template with h | h | h | h <;> rcases target with h' | h' | h' | h' <;> subst_vars <;> decide
  change (install D b).lenBoundT l port = _
  simp only [install,Tape.Prog.lenBoundT,keep _ _ (clear _ (Or.inl rfl)),
    keep _ _ (clear _ (Or.inr (Or.inl rfl))),keep _ _ (clear _ (Or.inr (Or.inr (Or.inl rfl)))),
    keep _ _ (clear _ (Or.inr (Or.inr (Or.inr rfl))))]
  change (p.map right).lenBoundT l (right (rowBank (tR r))) = _
  rw [Tape.Prog.lenBoundT_map_apply]
  dsimp only [p]
  rw [setTapes_lengths]
  simp only [List.mem_finRange,ite_true]
  rcases template with h | h | h | h <;> subst r <;> rfl

noncomputable abbrev stageInput (S t : ℕ) (l : Fin 470 → ℕ) :=
  let D := dimensions (address S) (t+1)
  let m := first 107 (KeyMaterial.program D S t)
  fun j : Fin 105 => (install D (address S)).lenBoundT (m.lenBoundT l) (right (rowBank j))

/-- The concrete packet preparation and register installation supply the
one-bit literal used when the staging VM generates its counted loops. -/
theorem staging_clock (S : ℕ) (l : ℕ → Fin 470 → ℕ) {e : ℕ} (input : PolyCost (fun t => supB (l t)) e) :
    let p t := compile (stageRows (dimensions (address S) (t+1)) (address S))
    let v t := stageInput S t (l t)
    ∃ d a, PolyCost (fun t => (p t).timeBoundT (v t)) d ∧
      PolyCost (fun t => supB ((p t).lenBoundT (v t))) a := by
  let D t := dimensions (address S) (t+1)
  let material t := first 107 (KeyMaterial.program (D t) S t)
  let init t := install (D t) (address S)
  obtain ⟨degree,sz⟩ := KeyMaterial.size_degree S
  have mapped : PolyCost (fun t => (material t).size) degree := by simp only [material,first,Tape.Prog.size_map]; exact sz
  have mat := Tape.Prog.BoundedLoops.family material
    (fun t => .map _ _ (KeyMaterial.program_loops ..)) mapped l input
  let blank : ℕ → Fin 470 → ℕ := fun _ _ => 0
  have ins : PolyCost (fun t => (init t).size) 10 :=
    ((install_resources (address S) blank (PolyCost.const _)).1).succIndex
  have m := Tape.Prog.BoundedLoops.family init (d := 0) (fun t => .straight (install_count (D t)).1) ins _
    mat.2
  exact stageRows_resources S _ (m.2.mono fun t => Finset.sup_le fun j _ => le_supB ((init t).lenBoundT ((material t).lenBoundT (l t))) (right (rowBank j)))
    (fun t => (install_template (D t) (address S) ((material t).lenBoundT (l t)) rBit1 (Or.inl rfl)).le)

noncomputable abbrev matrixInput (S t : ℕ) (l : Fin 470 → ℕ) :=
  (compile (stageRows (dimensions (address S) (t+1)) (address S))).lenBoundT (stageInput S t l)

private theorem matrix_template (S t : ℕ) (l : Fin 470 → ℕ) (r : Fin 64)
    (h : r = rBit1 ∨ r = rTW ∨ r = rTb ∨ r = rTe) :
    matrixInput S t l (tR r) = (rowTemplates (dimensions (address S) (t+1)) (address S) r).length := by
  let D := dimensions (address S) (t+1)
  let v := (first 107 (KeyMaterial.program D S t)).lenBoundT l
  have keep : (stageRows D (address S)).writes r = false := by
    rcases h with h | h | h | h <;> subst r <;>
      simp only [stageRows,queryCopies,repAppC,Code.writes,natC_writes_eq] <;> decide
  exact (XProg.lenBoundT_of_preserves _ _ (preserves_compile _ _ keep) _).trans (install_template D _ v r h)

/-- The complete compiled simulated matrix evaluator, on the actual tapes
supplied by the adaptive key handler, has polynomial clock and output widths. -/
theorem matrix_resources (S : ℕ) (l : ℕ → Fin 470 → ℕ) {a : ℕ}
    (input : PolyCost (fun t => supB (l t)) a) :
    let p t := compile (simKeyC (dimensions (address S) (t+1)) t)
    ∃ d b, PolyCost (fun t => (p t).timeBoundT (matrixInput S t (l t))) d ∧
      PolyCost (fun t => supB ((p t).lenBoundT (matrixInput S t (l t)))) b := by
  let v t := matrixInput S t (l t)
  obtain ⟨_,_,_,initial⟩ := staging_clock S l input
  have unit t : v t (tR rBit1) ≤ 1 := (matrix_template S t _ rBit1 (Or.inl rfl)).le
  have rows t : v t (tR rTW) ≤ 2^address S :=
    (matrix_template S t _ rTW (Or.inr (Or.inl rfl))).le.trans_eq (List.length_replicate ..)
  obtain ⟨_,_,time,space⟩ := QueueClock.simulateSlabs (address S) v initial (fun t =>
    ⟨fun i _ => (le_supB (v t) i).trans (Nat.le_add_right ..),unit t,
      (matrix_template S t _ rTb (Or.inr (Or.inr (Or.inl rfl)))).le.trans_eq (List.length_replicate ..),
      (matrix_template S t _ rTe (Or.inr (Or.inr (Or.inr rfl)))).le.trans_eq (List.length_replicate ..),rows t⟩)
  exact simulatedMatrix_resources S v time space unit rows

/-- Restore the saved public key after the simulated trapdoor evaluation. -/
noncomputable abbrev rowInput (S t pk : ℕ) (l : Fin 470 → ℕ) :=
  Function.update ((compile (simKeyC (dimensions (address S) (t+1)) t)).lenBoundT (matrixInput S t l)) (tR 14) pk

/-- The second matrix stage of the adaptive key handler reconstructs all
rows of X on the actual trapdoor output with the public-key tape restored. -/
theorem row_resources (S : ℕ) (l : ℕ → Fin 470 → ℕ) (pk : ℕ → ℕ) {a e : ℕ}
    (input : PolyCost (fun t => supB (l t)) a) (saved : PolyCost pk e) :
    let p t := compile (.seq (setXC (dimensions (address S) (t+1))) simXC)
    let v t := rowInput S t (pk t) (l t)
    ∃ d w, PolyCost (fun t => (p t).timeBoundT (v t)) d ∧
      PolyCost (fun t => supB ((p t).lenBoundT (v t))) w := by
  let D t := dimensions (address S) (t+1)
  let v t := rowInput S t (pk t) (l t)
  obtain ⟨_,_,_,out⟩ := matrix_resources S l input
  have fit : PolyCost (fun t => supB (v t)) _ := (out.max saved).mono fun t => Finset.sup_le fun i _ => by
    by_cases eq : i = tR 14
    · subst i; exact (Function.update_self ..).le.trans (Nat.le_max_right ..)
    · exact (Function.update_of_ne eq ..).le.trans ((le_supB _ _).trans (Nat.le_max_left ..))
  obtain ⟨_,_,setup,space⟩ := row_setup_resources (address S) v fit
  have inheritWidth (t) (r : Fin 64) (which : r = rTb ∨ r = rTW) :
      v t (tR r) = (rowTemplates (D t) (address S) r).length := by
    rcases which with rfl | rfl
    all_goals
      rw [show v t _ = (compile (simKeyC (D t) t)).lenBoundT (matrixInput S t (l t)) _ from
        Function.update_of_ne (by decide) ..]
      rw [XProg.lenBoundT_of_preserves _ _ (preserves_compile _ _ (simKey_preserves _ _ _ (by simp))) _]
    · exact matrix_template _ _ _ _ (Or.inr (Or.inr (Or.inl rfl)))
    · exact matrix_template _ _ _ _ (Or.inr (Or.inl rfl))
  obtain ⟨_,_,tm,sw⟩ := QueueClock.rowMatrix_resources (address S) _ space (fun t =>
    ⟨((row_setup_widths (D t) (v t)).1.trans (inheritWidth t _ (Or.inl rfl))).le.trans_eq (List.length_replicate ..),
      ((row_setup_widths (D t) (v t)).2.trans (inheritWidth t _ (Or.inr rfl))).le.trans_eq (List.length_replicate ..)⟩)
  exact ⟨_,_,setup.add tm,sw⟩

private abbrev restore (r : Fin 64) (src : Fin 107) := Tape.Prog.cp (rowBank (tR r)) src

private theorem restore_project (r : Fin 64) (src : Fin 107) (v : Fin 107 → ℕ) :
    (fun i => (restore r src).lenBoundT v (rowBank i)) =
      Function.update (fun i => v (rowBank i)) (tR r) (v src) := by
  funext i
  by_cases h : i = tR r
  · subst i; simp [restore,Tape.Prog.cp,Tape.Prog.lenBoundT,Prim.lenT]
  · simp [restore,Tape.Prog.cp,Tape.Prog.lenBoundT,Prim.lenT,Function.update_of_ne h,
      Function.update_of_ne (rowBank.injective.ne h)]

open ProgramResources (output project)

private theorem ready_resources (S : ℕ) (v : ℕ → Fin 107 → ℕ) {a}
    (fit : PolyCost (fun t => supB (v t)) a) :
    let b := address S
    let D t := dimensions b (t+1)
    let s t := compile (stageRows (D t) b)
    let m t := compile (simKeyC (D t) t)
    let x t := compile (.seq (setXC (D t)) simXC)
    let small := project rowBank v
    let t1 := output s small
    let t2 := output m t1
    ProgramResources s small → ProgramResources m t1 →
    (∀ pk : ℕ → ℕ, ∀ {e}, PolyCost pk e → ProgramResources x
      (fun t => Function.update (t2 t) (tR 14) (pk t))) →
    ProgramResources (fun t => readyKey (D t) S t) v := by
  intro b D s m x small t1 t2 hs hm hx
  let fs t := XProg.frame rowBank (s t)
  let v1 := output fs v
  have sFrame := ProgramResources.frame rowBank fit hs
  have eq1 : project rowBank v1 = t1 := ProgramResources.frame_output ..
  have mFrame := ProgramResources.frame rowBank sFrame.space.choose_spec (eq1 ▸ hm : ProgramResources m (project rowBank v1))
  let fm t := XProg.frame rowBank (m t)
  let v2 := output fm v1
  have eq2 : project rowBank v2 = t2 := (ProgramResources.frame_output ..).trans (congrArg (output m) eq1)
  let pk t := v2 t 105
  have saved := mFrame.space.choose_spec.mono (fun t => le_supB (v2 t) 105)
  let load1 := ProgramResources.fixed (restore 14 105) trivial mFrame.space.choose_spec
  let v3 t := (restore 14 105).lenBoundT (v2 t)
  have eq3 : project rowBank v3 = (fun t => Function.update (t2 t) (tR 14) (pk t)) := by
    funext t
    exact (restore_project 14 105 (v2 t)).trans (congrArg (fun w => Function.update w (tR 14) (pk t)) (congrFun eq2 t))
  have xFrame := ProgramResources.frame rowBank load1.space.choose_spec
    (eq3 ▸ hx pk saved : ProgramResources x (project rowBank v3))
  have load2 := ProgramResources.fixed (restore 17 105) trivial xFrame.space.choose_spec
  have load3 := ProgramResources.fixed (restore rCs 106) trivial load2.space.choose_spec
  have last := ProgramResources.frame rowBank load3.space.choose_spec
    (evaluatedKey_resources S _ (ProgramResources.projected load3.space.choose_spec))
  exact sFrame.seq (mFrame.seq (load1.seq (xFrame.seq (load2.seq (load3.seq last)))))

/-- Complete valid-query branch on arbitrary polynomial input widths. -/
theorem program_resources (S : ℕ) (l : ℕ → Fin 470 → ℕ) {a}
    (input : PolyCost (fun t => supB (l t)) a) :
    ProgramResources (fun t => program (dimensions (address S) (t+1)) S t) l := by
  let b := address S
  let D t := dimensions b (t+1)
  let mat t := first 107 (KeyMaterial.program (D t) S t)
  obtain ⟨d,sz⟩ := KeyMaterial.size_degree S
  have size : PolyCost (fun t => (mat t).size) d := by simp only [mat,first,Tape.Prog.size_map]; exact sz
  have h := ProgramResources.loops (fun t => Tape.Prog.BoundedLoops.map _ _ (KeyMaterial.program_loops ..)) size input
  let blank : ℕ → Fin 470 → ℕ := fun _ _ => 0
  have ins := ((install_resources b blank (PolyCost.const _)).1).succIndex
  have init := ProgramResources.loops (fun t => Tape.Prog.BoundedLoops.straight (d := 0) (install_count (D t)).1) ins h.space.choose_spec
  have ready := ready_resources S _ (ProgramResources.projected (e := right) init.space.choose_spec)
    (staging_clock S l input) (matrix_resources S l input) (fun pk _ hp => row_resources S l pk input hp)
  have bank := ProgramResources.frame right init.space.choose_spec ready
  let pk t := width (mpkEncAt (D t) (t+1))
  have pkSize : PolyCost pk 11 := (public_degree b).succIndex.mono fun t => (public_size ..).le
  let ret t := Tape.Prog.prependN (pk t) 0 resultPort 1 2
  have retCount : PolyCost (fun t => (ret t).pcount) 11 := by
    simp only [ret,Tape.Prog.pcount_prependN]
    exact ((PolyCost.const 6).mul pkSize).add (PolyCost.const 2)
  have free t := Tape.Prog.loopFree_prependN (pk t) 0 resultPort 1 2
  have last := ProgramResources.loops (fun t => Tape.Prog.BoundedLoops.straight (d := 0) (free t))
    (Tape.Prog.polySize_of_pcount ret free retCount) bank.space.choose_spec
  exact h.seq (init.seq (bank.seq last))

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup.ValidKey
