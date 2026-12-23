import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyCoinCost
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyGatherLower
import SigabaNeoStd.Machines.Prog.AppendWCost
import SigabaNeoStd.Machines.Prog.FlatCertificates
import SigabaNeoStd.Lattices.ProgAlgo.ValCost

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog

private abbrev Lengths := Fin 105 → ℕ
private abbrev Bounded (l : Lengths) (M : ℕ) := ∀ k, l k ≤ M

/-- Lift the append certificate through the compiler's physical register frame. -/
private theorem append_frame (e : Fin k ↪ Fin 105) (o x a b : Fin k)
    (hoa : o ≠ a) (hob : o ≠ b) (hab : a ≠ b) (hxa : x ≠ a) (hxb : x ≠ b)
    (l : Lengths) (hl : Bounded l M) (room : l (e o) + l (e x) ≤ M) :
    let p := XProg.frame e (.prog (Tape.Prog.appT o x a b))
    p.timeBoundT l ≤ (4*l (e x)+6)*(2*M+5) ∧ Bounded (p.lenBoundT l) M ∧
      p.lenBoundT l (e o) ≤ l (e o)+l (e x) := by
  let v := fun j => l (e j)
  have h := Tape.Prog.appT_bounds hoa hob hab hxa hxb v (fun j => hl _) room
  refine ⟨h.1, ?_, ?_⟩
  · intro j
    rcases embedF_cases e l ((Tape.Prog.appT o x a b).lenBoundT v) j with ⟨_,eq⟩ | ⟨i,_,eq⟩
    · exact eq.trans_le (hl j)
    · apply eq.trans_le ((h.2 i).trans _)
      split_ifs <;> first | exact room | exact hl _ | omega
  · change embedF e l _ (e o) ≤ _
    rw [embedF_apply_self]
    change (Tape.Prog.appT o x a b).lenBoundT v o ≤ v o+v x
    simpa using h.2 o

theorem append_register_clock (r u : Fin 64) (l : Lengths) (hl : Bounded l M)
    (room : l (tR r) + l (tR u) ≤ M) :
    let p := compile (.app r u)
    p.timeBoundT l ≤ (4*l (tR u)+6)*(2*M+5) ∧ Bounded (p.lenBoundT l) M ∧
      p.lenBoundT l (tR r) ≤ l (tR r)+l (tR u) := by
  dsimp only
  by_cases h : r = u
  · subst u
    rw [compile,dite_eq_left rfl]
    exact append_frame (mkE (fAp1 r) (fAp1_inj r)) 0 0 1 2 (by decide) (by decide) (by decide)
      (by decide) (by decide) l hl room
  · rw [compile,dite_eq_right h]
    exact append_frame (mkE (fAp r u) (fAp_inj h)) 0 1 2 3 (by decide) (by decide) (by decide)
      (by decide) (by decide) l hl room

private theorem unit_step (r u : Fin 64) (n : ℕ) (l : Lengths) (hl : Bounded l M)
    (one : l (tR u) ≤ 1) (target : l (tR r) ≤ 2*(n/2)) (room : n ≤ M) :
    let p := compile (if n%2=0 then .nop else .app r u)
    p.timeBoundT l ≤ 10*(2*M+5) ∧ Bounded (p.lenBoundT l) M ∧ p.lenBoundT l (tR r) ≤ n := by
  split
  · have iden : (compile .nop).lenBoundT l = l := by
      change embedF _ l _ = l
      funext j
      rcases embedF_cases (mkE (f1 tX0) (f1_inj _)) l
        ((Tape.Prog.nop 0).lenBoundT (fun i => l (f1 tX0 i))) j with ⟨_,eq⟩ | ⟨i,hi,eq⟩
      · exact eq
      · subst j
        fin_cases i
        exact eq.trans (by rfl)
    dsimp only
    rw [iden]
    refine ⟨?_,hl,by omega⟩
    change 2*(supB (fun i : Fin 1 => l (f1 tX0 i))+0)+3 ≤ _
    have := Tape.Prog.supB_le_of (fun i : Fin 1 => hl (f1 tX0 i))
    omega
  · have lr : l (tR r)+l (tR u) ≤ n := by omega
    have h := append_register_clock r u l hl (lr.trans room)
    exact ⟨h.1.trans (Nat.mul_le_mul_right _ (by omega)),h.2.1,h.2.2.trans lr⟩

/-- Binary synthesis of a unary offset takes O((n+1)(M+1)) on a store of capacity M.
The destination's bound tracks n even when previous offsets were longer. -/
theorem unary_offset_clock (r u : Fin 64) (ne : r ≠ u) (M n : ℕ) (room : n ≤ M)
    (l : Lengths) (hl : Bounded l M) (one : l (tR u) ≤ 1) :
    let p := compile (natC r u n)
    p.timeBoundT l ≤ (24*n+1)*(2*M+5) ∧ Bounded (p.lenBoundT l) M ∧ p.lenBoundT l (tR r) ≤ n := by
  induction n using Nat.strong_induction_on with
  | ind n ih =>
    cases n with
    | zero =>
      rw [natC]
      have hc : Bounded ((compile (.clr r)).lenBoundT l) M :=
        ((XProg.lenBoundT_flat ..) ▸ Tape.Sym.lenBoundT_le_const _ (show (compile (.clr r)).flat.NoGrow from rfl) hl)
      refine ⟨?_,hc,?_⟩
      · change 2*(supB (fun i : Fin 1 => l (f1 (tR r) i))+0)+3 ≤ _
        have := Tape.Prog.supB_le_of (fun i : Fin 1 => hl (f1 (tR r) i))
        omega
      · change embedF (mkE (f1 (tR r)) (f1_inj _)) l _ (mkE (f1 (tR r)) (f1_inj _) 0) ≤ 0
        rw [embedF_apply_self]
        rfl
    | succ k =>
      let n := k+1
      let p := compile (natC r u (n/2))
      let q := compile (.app r r)
      let x := p.lenBoundT l
      let y := q.lenBoundT x
      have half : n/2 < k+1 := by dsimp [n]; omega
      obtain ⟨ht,hx,hr⟩ := ih _ half (by omega)
      have hd : x (tR r)+x (tR r) ≤ 2*(n/2) := by dsimp [x,p]; omega
      obtain ⟨ha,hy,hy'⟩ := append_register_clock r r x hx (hd.trans (by omega))
      have ox : x (tR u) = l (tR u) := XProg.lenBoundT_of_preserves _ _
        (preserves_compile _ _ (natC_writes r u _ u ne.symm)) _
      have oy : y (tR u) = x (tR u) := XProg.lenBoundT_of_preserves _ _
        (preserves_compile (.app r r) u (by simp [Code.writes,ne])) _
      obtain ⟨hb,hz,hz'⟩ := unit_step r u n y hy ((oy.trans ox).le.trans one) (hy'.trans hd) room
      rw [natC]
      refine ⟨(Nat.add_le_add (Nat.add_le_add ht ha) hb).trans ?_,hz,hz'⟩
      rw [←Nat.add_mul,←Nat.add_mul]
      apply Nat.mul_le_mul_right
      change 24*(n/2)+1+(4*x (tR r)+6)+10 ≤ 24*n+1
      change x (tR r) ≤ n/2 at hr
      omega

private def fetchTail : Code := .seq (.cp 1 0) (.seq (.drop 1 2) (.seq (.cp 3 rZ) (.mvR 3 1)))

private def readWeight := (compile fetchTail).flat.tbC

/-- One indexed read, including synthesizing its offset and copying the selected ring
element. The quadratic bound is uniform in the index as long as its offset fits. -/
theorem fetchRing_clock_upper (N K j M : ℕ) (room : j*(N*K) ≤ M) (l : Lengths)
    (hl : Bounded l M) (one : l (tR rB1) ≤ 1) :
    let p := compile (fetchRingC N K j)
    p.timeBoundT l ≤ (125+readWeight)*(M+1)^2 ∧ Bounded (p.lenBoundT l) M := by
  let n := j*(N*K)
  let pre := compile (natC 2 rB1 n)
  let v := pre.lenBoundT l
  have h := unary_offset_clock 2 rB1 (by decide) M n room l hl one
  have ng : (compile fetchTail).flat.NoGrow := by decide +kernel
  have depth : (compile fetchTail).flat.tbD ≤ 2 := by decide +kernel
  have ht := (XProg.timeBoundT_le_flat (compile fetchTail) v).trans
    ((Tape.Prog.timeBoundT_le_timeBound _ _).trans (Tape.Prog.timeBound_le _ ng _))
  have hv : supB v ≤ M := Finset.sup_le fun k _ => h.2.1 k
  have tail : (compile fetchTail).timeBoundT v ≤ readWeight*(M+1)^2 := ht.trans
    (Nat.mul_le_mul_left _ ((Nat.pow_le_pow_left (Nat.succ_le_succ hv) _).trans
      (Nat.pow_le_pow_right (by omega) depth)))
  have preTime : pre.timeBoundT l ≤ 125*(M+1)^2 := by
    apply h.1.trans
    calc (24*n+1)*(2*M+5) ≤ (25*(M+1))*(5*(M+1)) := Nat.mul_le_mul (by omega) (by omega)
         _ = _ := by ring
  refine ⟨(Nat.add_le_add preTime tail).trans_eq (Nat.add_mul ..).symm, ?_⟩
  change Bounded ((compile fetchTail).lenBoundT v) M
  rw [← XProg.lenBoundT_flat]
  exact Tape.Sym.lenBoundT_le_const _ ng h.2.1

private theorem moved_length (v : Fin 5 → ℕ) : ValVM.mvPc.lenBoundT v 1 ≤ v 1 := by
  let ρ := supB v :: List.ofFn v
  have h := Tape.Sym.bounds_of_check ValVM.check_mvPc ρ (ℓ := v)
    (fun i => by fin_cases i <;> simp [ρ,Tape.Sym.bnd,Tape.Sym.aGet,ValVM.xs,List.getD_eq_getElem?_getD])
    (le_supB v)
  simpa [ρ,Tape.Sym.aGet,List.ofFn_succ] using h.1 1 (by decide)

theorem fetch_width (N K j : ℕ) (l : Lengths) :
    (compile (fetchRingC N K j)).lenBoundT l (tR 3) ≤ l (tR rZ) := by
  let a := Code.seq (natC 2 rB1 (j*(N*K))) (.seq (.cp 1 0) (.drop 1 2))
  let x := (compile a).lenBoundT l
  let y := (compile (.cp 3 rZ)).lenBoundT x
  have eqx : x (tR rZ) = l (tR rZ) := XProg.lenBoundT_of_preserves _ _
    (preserves_compile a _ (by simp [a,Code.writes,natC_writes _ _ _ _ (by decide : rZ ≠ 2)])) _
  have eqy : y (tR 3) = x (tR rZ) := by
    let e := mkE (fCp 3 rZ) (fCp_inj (by decide : (3 : Fin 64) ≠ rZ))
    change embedF e x _ (e 0) = _
    rw [embedF_apply_self]
    rfl
  let e := mkE (fMv 3 1 37) (fMv_inj (by decide : (3 : Fin 64) ≠ 1) (Or.inl rfl))
  change (compile (.mvR 3 1)).lenBoundT y (e 1) ≤ _
  rw [compile,dite_eq_right (by decide : (3 : Fin 64) ≠ 1)]
  change embedF e y _ (e 1) ≤ _
  rw [embedF_apply_self,←eqx,←eqy]
  exact moved_length (fun k => y (e k))

def gatherWeight := 125+readWeight+50

/-- The indexed reads can share one capacity: each append consumes at most the
length of the zero-ring template in the destination, independently of the offset. -/
theorem gather_clock_upper (N K M : ℕ) (js : List ℕ) (l : Lengths) (hl : Bounded l M)
    (offsets : ∀ j ∈ js, j*(N*K) ≤ M) (one : l (tR rB1) ≤ 1)
    (space : l (tR 4)+js.length*l (tR rZ) ≤ M) :
    let p := compile (gatherAppendC N K js)
    p.timeBoundT l ≤ (js.length*gatherWeight+5)*(M+1)^2 ∧ Bounded (p.lenBoundT l) M := by
  induction js generalizing l with
  | nil =>
    have ng : (compile .nop).flat.NoGrow := noGrow_nopX
    constructor
    · change 2*(supB (fun i : Fin 1 => l (f1 tX0 i))+0)+3 ≤ (0*gatherWeight+5)*(M+1)^2
      have := Tape.Prog.supB_le_of (fun i : Fin 1 => hl (f1 tX0 i))
      nlinarith [Nat.zero_le (M*M)]
    · change Bounded ((compile .nop).lenBoundT l) M
      rw [←XProg.lenBoundT_flat]
      exact Tape.Sym.lenBoundT_le_const _ ng hl
  | cons j js ih =>
    let f := fetchRingC N K j
    let x := (compile f).lenBoundT l
    let y := (compile (.app 4 3)).lenBoundT x
    have keep (i : Fin 64) (h1 : i ≠ 1) (h2 : i ≠ 2) (h3 : i ≠ 3) :
        x (tR i) = l (tR i) := XProg.lenBoundT_of_preserves _ _
          (preserves_compile _ _ (fetchRingC_preserves N K j i h1 h2 h3)) _
    have kept (i : Fin 64) (h : i ≠ 4) : y (tR i) = x (tR i) := XProg.lenBoundT_of_preserves _ _
      (preserves_compile (.app 4 3) _ (by simp [Code.writes,Ne.symm h])) _
    have read := fetchRing_clock_upper N K j M (offsets j (by simp)) l hl one
    have small : x (tR 3) ≤ l (tR rZ) := fetch_width N K j l
    have acc := keep 4 (by decide) (by decide) (by decide)
    rw [List.length_cons,Nat.succ_mul] at space
    have room : x (tR 4)+x (tR 3) ≤ M := by omega
    have app := append_register_clock 4 3 x read.2 room
    have yz : y (tR rZ) = l (tR rZ) := (kept _ (by decide)).trans (keep _ (by decide) (by decide) (by decide))
    have yb : y (tR rB1) = l (tR rB1) := (kept _ (by decide)).trans (keep _ (by decide) (by decide) (by decide))
    have rest := ih y app.2.1 (fun k hk => offsets k (List.mem_cons_of_mem _ hk))
      (yb.le.trans one) (by rw [yz]; have := app.2.2; change y (tR 4) ≤ _ at this; omega)
    have atime : (compile (.app 4 3)).timeBoundT x ≤ 50*(M+1)^2 := by
      apply app.1.trans
      calc (4*x (tR 3)+6)*(2*M+5) ≤ (10*(M+1))*(5*(M+1)) :=
             Nat.mul_le_mul (by have := read.2 (tR 3); change x (tR 3) ≤ M at this; omega) (by omega)
           _ = _ := by ring
    refine ⟨(Nat.add_le_add read.1 (Nat.add_le_add atime rest.1)).trans_eq ?_,rest.2⟩
    simp only [List.length_cons,gatherWeight]
    ring

theorem copy_bound (d s : Fin 64) (l : Lengths) (hl : Bounded l M) :
    let p := compile (.cp d s)
    p.timeBoundT l ≤ 2*M+3 ∧ Bounded (p.lenBoundT l) M := by
  have cap (p : XProg 105) (ng : p.flat.NoGrow) : Bounded (p.lenBoundT l) M := by
    rw [←XProg.lenBoundT_flat]; exact Tape.Sym.lenBoundT_le_const _ ng hl
  dsimp only
  unfold compile
  split
  · refine ⟨?_,cap _ noGrow_nopX⟩
    have := Tape.Prog.supB_le_of (fun j : Fin 1 => hl (f1 tX0 j))
    change 2*(supB (fun j => l (f1 tX0 j))+0)+3 ≤ _
    omega
  · refine ⟨?_,cap _ (by rfl)⟩
    have := Tape.Prog.supB_le_of (fun j : Fin 2 => hl (fCp d s j))
    change 2*(supB (fun j => l (fCp d s j))+0)+3 ≤ _
    omega

/-- End-to-end bound for the correction routine that fetches and saves a row.
It includes clearing the old accumulator and both register copies. -/
theorem load_family_clock_upper (N K M : ℕ) (src dst : Fin 64) (js : List ℕ) (l : Lengths)
    (hl : Bounded l M) (offsets : ∀ j ∈ js, j*(N*K) ≤ M) (one : l (tR rB1) ≤ 1)
    (space : js.length*l (tR rZ) ≤ M) :
    let p := compile (loadFamilyC N K src dst js)
    p.timeBoundT l ≤ (js.length*gatherWeight+14)*(M+1)^2 ∧ Bounded (p.lenBoundT l) M := by
  let a := Code.cp 0 src
  let x := (compile a).lenBoundT l
  let pre := Code.seq a (.clr 4)
  let v := (compile pre).lenBoundT l
  have cp := copy_bound 0 src l hl
  have small : 2*M+3 ≤ 3*(M+1)^2 := by nlinarith [Nat.zero_le (M*M)]
  have clear : (compile (.clr 4)).timeBoundT x ≤ 2*M+3 := by
    have := Tape.Prog.supB_le_of (fun j : Fin 1 => cp.2 (f1 (tR 4) j))
    change 2*(supB (fun j => x (f1 (tR 4) j))+0)+3 ≤ _
    change supB (fun j => x (f1 (tR 4) j)) ≤ M at this
    omega
  have hv : Bounded v M := by
    change Bounded ((compile (.clr 4)).lenBoundT x) M
    rw [←XProg.lenBoundT_flat]
    exact Tape.Sym.lenBoundT_le_const _ (show (compile (.clr 4)).flat.NoGrow from rfl) cp.2
  have keep (r : Fin 64) (hn : r ≠ 0) (hf : r ≠ 4) : v (tR r) = l (tR r) :=
    XProg.lenBoundT_of_preserves _ _ (preserves_compile pre r (by simp [pre,a,Code.writes,hn.symm,hf.symm])) _
  have zero : v (tR 4) = 0 := by
    let e := mkE (f1 (tR 4)) (f1_inj _)
    change (compile (.clr 4)).lenBoundT x (e 0) = 0
    unfold compile
    change embedF e x _ (e 0) = 0
    rw [embedF_apply_self]; rfl
  have g := gather_clock_upper N K M js v hv offsets ((keep _ (by decide) (by decide)).le.trans one)
    (by rw [zero,zero_add,keep _ (by decide) (by decide)]; exact space)
  have out := copy_bound dst 4 _ g.2
  refine ⟨(Nat.add_le_add (cp.1.trans small) (Nat.add_le_add (Nat.add_le_add (clear.trans small) g.1)
    (out.1.trans small))).trans_eq ?_,out.2⟩
  ring

/-- A gather emits at most one zero-template width per selected entry, even when
the compiler tracks a larger upper bound for an unrelated register. -/
theorem gather_output_length (N K : ℕ) (js : List ℕ) (l : Lengths) :
    (compile (gatherAppendC N K js)).lenBoundT l (tR 4) ≤ l (tR 4)+js.length*l (tR rZ) := by
  induction js generalizing l with
  | nil =>
    simpa only [gatherAppendC,List.length_nil,Nat.zero_mul,Nat.add_zero] using
      (XProg.lenBoundT_of_preserves _ _ (preserves_compile .nop 4 rfl) l).le
  | cons j js ih =>
    let fetch := fetchRingC N K j
    let v := (compile fetch).lenBoundT l
    let u := (compile (.app 4 3)).lenBoundT v
    have save (r : Fin 64) (ha : r ≠ 1) (hb : r ≠ 2) (hc : r ≠ 3) : v (tR r) = l (tR r) :=
      XProg.lenBoundT_of_preserves _ _ (preserves_compile _ _ (fetchRingC_preserves N K j r ha hb hc)) _
    have keep := save 4 (by decide) (by decide) (by decide)
    have word := fetch_width N K j l
    let M := supB v + (v (tR 4)+v (tR 3))
    have fit i : v i ≤ M := (le_supB v i).trans (Nat.le_add_right ..)
    have append := (append_register_clock 4 3 v fit (Nat.le_add_left ..)).2.2
    have zero : u (tR rZ) = l (tR rZ) :=
      (XProg.lenBoundT_of_preserves _ _ (preserves_compile (.app 4 3) rZ (by rfl)) v).trans
        (save rZ (by decide) (by decide) (by decide))
    apply (ih u).trans
    change u (tR 4) ≤ v (tR 4)+v (tR 3) at append
    change v (tR 3) ≤ l (tR rZ) at word
    rw [zero,List.length_cons,Nat.succ_mul]
    omega

theorem load_output_length (N K : ℕ) (src dst : Fin 64) (ne : dst ≠ 4) (js : List ℕ) (l : Lengths) :
    (compile (loadFamilyC N K src dst js)).lenBoundT l (tR dst) ≤ js.length*l (tR rZ) := by
  let pre := Code.seq (.cp 0 src) (.clr 4)
  let v := (compile pre).lenBoundT l
  let endBounds := (compile (gatherAppendC N K js)).lenBoundT v
  have zero : v (tR 4) = 0 := by
    change Function.update ((compile (.cp 0 src)).lenBoundT l) (tR 4) 0 (tR 4) = 0
    exact Function.update_self ..
  have word : v (tR rZ) = l (tR rZ) :=
    XProg.lenBoundT_of_preserves _ _ (preserves_compile pre _ rfl) _
  have h := gather_output_length N K js v
  rw [zero,Nat.zero_add,word] at h
  let e := mkE (fCp dst 4) (fCp_inj ne)
  change (compile (.cp dst 4)).lenBoundT endBounds (e 0) ≤ _
  rw [compile,dite_eq_right ne]
  change embedF e endBounds _ (e 0) ≤ _
  rw [embedF_apply_self]
  exact h

open SigabaNeo.Encode in
/-- Each trapdoor row in correction reads exactly K ring elements out of mb·K. -/
theorem trapdoor_row_clock_upper (D : Dims) (row : Wb D) (M : ℕ) (l : Lengths) (hl : Bounded l M)
    (one : l (tR rB1) ≤ 1) (word : l (tR rZ) ≤ D.N*D.K) (room : D.mb*D.K*(D.N*D.K) ≤ M)
    (hmb : 0 < D.mb) :
    let js := (Enum.list (α := Fin D.K)).map fun c => Enum.index (row,c)
    let p := compile (loadFamilyC D.N D.K 16 rQa js)
    p.timeBoundT l ≤ (D.K*gatherWeight+14)*(M+1)^2 ∧ Bounded (p.lenBoundT l) M := by
  intro js p
  have len : js.length = D.K := by simp [js,Enum.list]
  rw [←len]
  apply load_family_clock_upper _ _ _ _ _ js l hl _ one
  · rw [len]
    exact (Nat.mul_le_mul (Nat.le_mul_of_pos_left _ hmb) word).trans room
  · intro j hj
    obtain ⟨c,_,rfl⟩ := List.mem_map.mp hj
    have h := Enum.index_lt (row,c)
    have card : (Enum.list (α := Wb D × Fin D.K)).length = D.mb*D.K := by
      rw [Enum.length_prod]
      simp [Wb,Enum.list]
    rw [card] at h
    exact (Nat.mul_le_mul_right _ h.le).trans room

section
private theorem three_loads (a b c : Code) (l : Lengths) :
    (compile (.seq a (.seq b c))).timeBoundT l = (compile a).timeBoundT l +
      ((compile b).timeBoundT ((compile a).lenBoundT l) +
       (compile c).timeBoundT ((compile b).lenBoundT ((compile a).lenBoundT l))) ∧
    (compile (.seq a (.seq b c))).lenBoundT l =
      (compile c).lenBoundT ((compile b).lenBoundT ((compile a).lenBoundT l)) := ⟨rfl,rfl⟩

attribute [local irreducible] MVM.compile XProg.timeBoundT XProg.lenBoundT loadFamilyC
set_option maxHeartbeats 550000
open SigabaNeo.Encode in
/-- The three successive gathers in a correction coordinate read the trapdoor row,
the gadget digits and the candidate. All three preserve the same tape capacity. -/
theorem correction_load_clock (D : Dims) (i : Fin (setting D).E.W) (row : Wb D)
    (M : ℕ) (l : Lengths) (hl : Bounded l M) (one : l (tR rB1) ≤ 1)
    (word : l (tR rZ) ≤ D.N*D.K)
    (trap : D.mb*D.K*(D.N*D.K) ≤ M)
    (digits : (setting D).E.W*(setting D).τ*(D.N*D.K) ≤ M)
    (candidate : (Enum.list (α := PIdx (Wb D) (Jh D) (setting D).τ (setting D).E.W)).length*(D.N*D.K) ≤ M) :
    let p := compile (correctionLoadC D i row)
    p.timeBoundT l ≤ ((D.K+(setting D).τ+1)*gatherWeight+42)*(M+1)^2 ∧
      Bounded (p.lenBoundT l) M := by
  classical
  let ts := (Enum.list (α := Fin D.K)).map fun c => Enum.index (row,c)
  let zs := (Enum.list (α := Fin (setting D).τ)).map fun c => Enum.index (i,c)
  let coord : PIdx (Wb D) (Jh D) (setting D).τ (setting D).E.W := .inl (i,row)
  let a := loadFamilyC D.N D.K 16 rQa ts
  let b := loadFamilyC D.N D.K 17 rQb zs
  let v := (compile a).lenBoundT l
  let u := (compile b).lenBoundT v
  have ha := trapdoor_row_clock_upper D row M l hl one word trap (Nat.zero_le row.val |>.trans_lt row.isLt)
  have keep (src dst r : Fin 64) (indices : List ℕ) (l₀ : Lengths)
      (h : r ≠ 0 ∧ r ≠ 1 ∧ r ≠ 2 ∧ r ≠ 3 ∧ r ≠ 4 ∧ r ≠ dst) :
      (compile (loadFamilyC D.N D.K src dst indices)).lenBoundT l₀ (tR r) = l₀ (tR r) :=
    XProg.lenBoundT_of_preserves _ _ (preserves_compile _ _ (loadFamilyC_frame D.N D.K src dst indices r h.1 h.2.1
      h.2.2.1 h.2.2.2.1 h.2.2.2.2.1 h.2.2.2.2.2)) _
  have vOne : v (tR rB1) ≤ 1 := (keep 16 rQa rB1 ts l (by decide)).le.trans one
  have vWord : v (tR rZ) ≤ D.N*D.K := (keep 16 rQa rZ ts l (by decide)).le.trans word
  have len : zs.length = (setting D).τ := by simp [zs,Enum.list]
  have hidx (j) (hj : j ∈ zs) : j*(D.N*D.K) ≤ M := by
    obtain ⟨c,_,rfl⟩ := List.mem_map.mp hj
    have h := Enum.index_lt (i,c)
    rw [Enum.length_prod] at h
    simp only [Enum.list,List.length_finRange] at h
    exact (Nat.mul_le_mul_right _ h.le).trans digits
  have room := Nat.mul_le_mul (Nat.le_mul_of_pos_left (setting D).τ (Nat.zero_le i.val |>.trans_lt i.isLt)) vWord
  have hb := load_family_clock_upper D.N D.K M 17 rQb zs v ha.2 hidx vOne (by rw [len]; exact room.trans digits)
  rw [len] at hb
  have uOne := (keep 17 rQb rB1 zs v (by decide)).le.trans vOne
  have bound : Enum.index coord < (Enum.list (α := PIdx (Wb D) (Jh D) (setting D).τ (setting D).E.W)).length := Enum.index_lt coord
  have hc := load_family_clock_upper D.N D.K M 9 rIa [Enum.index coord] u hb.2
    (by intro j hj; simp only [List.mem_singleton] at hj; subst j; exact (Nat.mul_le_mul_right _ bound.le).trans candidate)
    uOne (by simpa using hb.2 (tR rZ))
  let c := loadFamilyC D.N D.K 9 rIa [Enum.index coord]
  have code : correctionLoadC D i row = .seq a (.seq b c) := by
    unfold correctionLoadC a b c ts zs coord
    congr 8
  dsimp only
  rw [code]
  rw [(three_loads a b c l).1,(three_loads a b c l).2]
  refine ⟨(Nat.add_le_add ha.1 (Nat.add_le_add hb.1 hc.1)).trans_eq ?_,hc.2⟩
  simp only [List.length_singleton]
  ring

end

open SigabaNeo.Encode in
/-- Aggregate clock of the trapdoor row reads in one correction, allowing each read a
different entry store. The cap includes the trapdoor, every live tape and the ring template. -/
theorem trapdoor_reads_upper (b : ℕ) (cap : ℕ → ℕ) (hc : PolyCost cap 10)
    (l : (n : ℕ) → Fin (2^b) → Wb (dimensions b n) → Lengths)
    (hl : ∀ n i r, Bounded (l n i r) (cap n))
    (one : ∀ n i r, l n i r (tR rB1) ≤ 1)
    (word : ∀ n i r, l n i r (tR rZ) ≤ (dimensions b n).N*(dimensions b n).K) :
    PolyCost (fun n => ∑ i : Fin (2^b), ∑ r : Wb (dimensions b n),
      let D := dimensions b n
      let js := (Enum.list (α := Fin D.K)).map fun c => Enum.index (r,c)
      (compile (loadFamilyC D.N D.K 16 rQa js)).timeBoundT (l n i r)) 26 := by
  let D := dimensions b
  have hn : PolyCost (fun n => (D n).N) 2 := ⟨_,ring_size_upper b⟩
  have hu : PolyCost (unitSize b) 1 := ⟨b+16,fun n => by simp [unitSize]⟩
  have hk : PolyCost (fun n => (D n).K) 2 := (PolyCost.const 1024).mul (hu.pow 2)
  have hm : PolyCost (fun n => (D n).mb) 4 :=
    ((PolyCost.const 3).mul (hn.mul hk)).add ((PolyCost.const 408).mul hu)
  let M n := cap n + (D n).mb*(D n).K*((D n).N*(D n).K)
  have peak : PolyCost M 10 := hc.add ((hm.mul hk).mul (hn.mul hk))
  have row := ((hk.mul (PolyCost.const gatherWeight)).add (PolyCost.const 14)).mul
    ((peak.add (PolyCost.const 1)).pow 2)
  apply ((PolyCost.const (2^b)).mul (hm.mul row)).mono
  intro n
  have h (i : Fin (2^b)) (r : Wb (D n)) := (trapdoor_row_clock_upper (D n) r (M n) (l n i r)
    (fun k => (hl n i r k).trans (Nat.le_add_right ..)) (one n i r) (word n i r)
    (Nat.le_add_left ..) ((Nat.zero_le r.val).trans_lt r.isLt)).1
  exact (Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun r _ => h i r).trans_eq (by simp [Wb,D,M])

/-- Sum all three reads for every trapdoor coordinate at the submitted dimensions.
The polynomial capacity covers the actual array widths, independently of the entry stores. -/
theorem correction_loads_upper (b : ℕ) (cap : ℕ → ℕ) (hc : PolyCost cap 10)
    (l : (n : ℕ) → Fin (2^b) → Wb (dimensions b n) → Lengths)
    (hl : ∀ n i r, Bounded (l n i r) (cap n))
    (one : ∀ n i r, l n i r (tR rB1) ≤ 1)
    (word : ∀ n i r, l n i r (tR rZ) ≤ (dimensions b n).N*(dimensions b n).K) :
    PolyCost (fun n => ∑ i : Fin (2^b), ∑ r : Wb (dimensions b n),
      (compile (correctionLoadC (dimensions b n) i r)).timeBoundT (l n i r)) 26 := by
  let D := dimensions b
  let R n := (D n).N*(D n).K
  let trap n := (D n).mb*(D n).K*R n
  let digits n := 2^b*(D n).K*R n
  let coords n := nPI (D n)*R n
  let M n := cap n + trap n + digits n + coords n
  have hn : PolyCost (fun n => (D n).N) 2 := ⟨_,ring_size_upper b⟩
  have hu : PolyCost (unitSize b) 1 := ⟨b+16,fun n => by simp [unitSize]⟩
  have hk : PolyCost (fun n => (D n).K) 2 := (PolyCost.const 1024).mul (hu.pow 2)
  have hm : PolyCost (fun n => (D n).mb) 4 :=
    ((PolyCost.const 3).mul (hn.mul hk)).add ((PolyCost.const 408).mul hu)
  have hR : PolyCost R 4 := hn.mul hk
  have peak : PolyCost M 10 := ((hc.add ((hm.mul hk).mul hR)).add
    (((PolyCost.const (2^b)).mul hk).mul hR)).add ((key_coordinate_upper b).mul hR)
  have row := (((((hk.add hk).add (PolyCost.const 1)).mul (PolyCost.const gatherWeight)).add
    (PolyCost.const 42))).mul ((peak.add (PolyCost.const 1)).pow 2)
  apply ((PolyCost.const (2^b)).mul (hm.mul row)).mono
  intro n
  have h (i : Fin (2^b)) (r : Wb (D n)) := (correction_load_clock (D n) i r (M n) (l n i r)
    (fun j => (hl n i r j).trans (by dsimp only [M]; omega)) (one n i r) (word n i r)
    (show trap n ≤ M n by dsimp only [M]; omega)
    (show digits n ≤ M n by dsimp only [M]; omega)
    (show coords n ≤ M n by dsimp only [M]; omega)).1
  exact (Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun r _ => h i r).trans_eq (by simp [Wb,D,M])

end AdvancedEncryption.ExpLUT.LayerFamily
