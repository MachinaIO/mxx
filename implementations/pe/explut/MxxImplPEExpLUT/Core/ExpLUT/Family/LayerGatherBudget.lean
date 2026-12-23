import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyReadTapes
import SigabaNeoStd.Lattices.ProgAlgo.Mersenne.VMWordWidth
import SigabaNeoStd.Machines.Prog.PackedDegree

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Tape Tape.MVM AdvancedEncryption.ExpLUT.Prog
open Tape.Prog.PackedDegree

private abbrev V := Fin 105 → ℕ
private abbrev out (p : Code) := (compile p).lenBoundT
private abbrev time (p : Code) := (compile p).timeBoundT
private abbrev tailCode := Code.seq (.cp 1 0) (.seq (.drop 1 2) (.seq (.cp 3 rZ) (.mvR 3 1)))
private def initSlot (j : Fin 105) : Bool :=
  j = tX0 || j = 37 || j = tR 0 || j = tR 2 || j = tR 4 || j = tR rB1 || j = tR rZ
private def mask (f : Fin 105 → Bool) := (List.finRange 105).foldr (fun j s =>
  (if f j then 1 else 3)+(s <<< 16)) 0

set_option maxRecDepth 50000
set_option maxHeartbeats 600000

/-- After the first indexed fetch, all tapes used to fetch the remaining coordinates
have lengths bounded by the source and offset capacity, even with stale scratch on entry. -/
private theorem fetch_resets (v : V) (U : ℕ) (pos : 1 ≤ U) (small : ∀ j, initSlot j → v j ≤ U) :
    ∀ j, gatherTape j → out tailCode v j ≤ U := by
  let s := mask initSlot
  let o := mask (fun j => decide (gatherTape j))
  have test : between 1 5 s o 5 (compile tailCode).flat = true := by decide +kernel
  obtain ⟨_,_,bounds⟩ := between_bound test U pos
  let M := supB v
  have start : ∀ j : Fin 105, grade 1 s j.val = if initSlot j then 0 else 1 := by decide +kernel
  have stop : ∀ j : Fin 105, gatherTape j → grade 1 o j.val = 0 := by decide +kernel
  have fit (j : Fin 105) : v j ≤ Tape.Prog.StableDegree.eval U M (grade 1 s j.val) := by
    rw [start]; split
    next h => simpa [Tape.Prog.StableDegree.eval] using small j h
    next => simpa [Tape.Prog.StableDegree.eval] using
      (le_supB v j).trans ((Nat.le_succ M).trans (Nat.le_mul_of_pos_left _ pos))
  intro j hj
  have h := (bounds M v fit).2 j
  change (compile tailCode).flat.lenBoundT v j ≤ _ at h
  simpa only [XProg.lenBoundT_flat,stop j hj,Tape.Prog.StableDegree.eval,pow_zero,mul_one] using h


private theorem keep (p : Code) (r : Fin 64) (h : p.writes r = false) (v : V) :
    out p v (tR r) = v (tR r) := XProg.lenBoundT_of_preserves _ _ (preserves_compile p r h) v

private theorem template_word (p : Code) (v : V) : out p v 37 = v 37 :=
  XProg.lenBoundT_of_preserves _ _ (compile_preserves_word p) v

private def gatherBudget (M U k : ℕ) :=
  (gatherWeight+10)*(M+1)^2 + (k*gatherWeight+55)*(U+1)^2

private theorem gather_budget (N K M U : ℕ) (js : List ℕ) (v : V) (fit : ∀ i, v i ≤ M)
    (pos : 1 ≤ U) (le : U ≤ M) (source : v (tR 0) ≤ U) (empty : v (tR 4) = 0)
    (idle : v tX0 ≤ U) (template : v 37 ≤ U) (zero : v (tR rZ) ≤ U) (one : v (tR rB1) ≤ 1)
    (indices : ∀ j ∈ js, j*(N*K) ≤ U) (space : js.length*v (tR rZ) ≤ U) :
    time (gatherAppendC N K js) v ≤ gatherBudget M U js.length := by
  cases js with
  | nil =>
    have h := (gather_clock_upper N K M [] v fit (by simp) one (by simpa using fit (tR 4))).1
    simp only [List.length_nil,Nat.zero_mul,Nat.zero_add] at h
    exact h.trans ((Nat.mul_le_mul_right _ (by omega : 5 ≤ gatherWeight+10)).trans (Nat.le_add_right ..))
  | cons j js =>
    let f := fetchRingC N K j
    let n := j*(N*K)
    let lit := natC 2 rB1 n
    let x := out lit v
    let y := out f v
    let z i := if gatherTape i then y i else 0
    have off : n ≤ U := indices j (by simp)
    have litWidth := (unary_offset_clock 2 rB1 (by decide) M n (off.trans le) v fit one).2.2
    have kept (r : Fin 64) (ne : r ≠ 2) : x (tR r) = v (tR r) := keep lit _ (natC_writes _ _ _ _ ne) _
    have narrow : ∀ i, initSlot i → x i ≤ U := by
      intro i h
      simp only [initSlot,Bool.or_eq_true,decide_eq_true_eq] at h
      rcases h with ((((((h|h)|h)|h)|h)|h)|h) <;> subst i
      exacts [(compile_workspace_le lit v).trans idle,(template_word lit v).le.trans template,
        (kept _ (by decide)).le.trans source,litWidth.trans off,by rw [kept _ (by decide),empty]; omega,
        (kept _ (by decide)).le.trans (one.trans pos),(kept _ (by decide)).le.trans zero]
    have bounded : ∀ i, z i ≤ U := by
      intro i
      dsimp only [z]; split
      next h => exact fetch_resets x U pos narrow i h
      next => omega
    have project (r : Fin 64) (h : gatherTape (tR r)) : z (tR r) = y (tR r) := ite_eq_left h
    have save (r : Fin 64) (h1 : r ≠ 1) (h2 : r ≠ 2) (h3 : r ≠ 3) : y (tR r) = v (tR r) :=
      keep f r (fetchRingC_preserves _ _ _ _ h1 h2 h3) v
    have dst : z (tR 4) = 0 := (project _ (by decide)).trans ((save _ (by decide) (by decide) (by decide)).trans empty)
    have src : z (tR 3) ≤ v (tR rZ) := (project _ (by decide)).le.trans (fetch_width N K j v)
    have ap := append_register_clock 4 3 z bounded (by rw [dst,zero_add]; exact src.trans zero)
    let u := out (.app 4 3) z
    have unchanged (r : Fin 64) (ne : r ≠ 4) : u (tR r) = z (tR r) :=
      keep _ _ (by simp [Code.writes,ne.symm]) _
    have bit r (h : r = rZ ∨ r = rB1) : u (tR r) = v (tR r) := by
      rcases h with rfl|rfl <;> exact (unchanged _ (by decide)).trans
        ((project _ (by decide)).trans (save _ (by decide) (by decide) (by decide)))
    have rest := gather_clock_upper N K U js u ap.2.1 (fun k hk => indices k (List.mem_cons_of_mem _ hk))
      ((bit _ (Or.inr rfl)).le.trans one) (by
        rw [bit _ (Or.inl rfl)]
        have acc : u (tR 4) ≤ v (tR rZ) := ap.2.2.trans (by rw [dst,zero_add]; exact src)
        simpa only [List.length_cons,Nat.succ_mul,Nat.add_comm (v (tR rZ))] using
          (Nat.add_le_add_right acc (js.length*v (tR rZ))).trans (by simpa [Nat.succ_mul,Nat.add_comm] using space))
    have appTime : time (.app 4 3) z ≤ 50*(U+1)^2 := by
      apply ap.1.trans
      calc _ ≤ (10*(U+1))*(5*(U+1)) := Nat.mul_le_mul (by have := bounded (tR 3); omega) (by omega)
           _ = _ := by ring
    have front := (fetchRing_clock_upper N K j M (off.trans le) v fit one).1
    have front' : time f v ≤ (gatherWeight+10)*(M+1)^2 :=
      front.trans (Nat.mul_le_mul_right _ (by unfold gatherWeight; omega))
    change time f v + time (.seq (.app 4 3) (gatherAppendC N K js)) y ≤ _
    have proj : time (.seq (.app 4 3) (gatherAppendC N K js)) y =
        time (.seq (.app 4 3) (gatherAppendC N K js)) z := gather_suffix_project N K js y
    rw [proj]
    exact Nat.add_le_add front' ((Nat.add_le_add appTime rest.1).trans (by
      rw [←Nat.add_mul]
      exact Nat.mul_le_mul_right _ (by simp [Nat.succ_mul]; omega)))


def loadBudget (M U k : ℕ) := gatherBudget M U k + 3*(2*M+3)

/-- The first read pays for stale scratch; the remaining reads use the size of
the selected source and its offsets, independently of the retained public key. -/
theorem load_budget (N K M U : ℕ) (src dst : Fin 64) (ne : (0 : Fin 64) ≠ src) (js : List ℕ)
    (l : V) (fit : ∀ j, l j ≤ M) (pos : 1 ≤ U) (lim : U ≤ M)
    (source : l (tR src) ≤ U) (idle : l tX0 ≤ U) (template : l 37 ≤ U)
    (z : l (tR rZ) ≤ U) (one : l (tR rB1) ≤ 1)
    (indices : ∀ j ∈ js, j*(N*K) ≤ U) (space : js.length*l (tR rZ) ≤ U) :
    time (loadFamilyC N K src dst js) l ≤ loadBudget M U js.length ∧
      ∀ j, out (loadFamilyC N K src dst js) l j ≤ M := by
  let cp := Code.cp 0 src
  let clear := Code.clr 4
  let xs := out cp l
  let v := out clear xs
  have a := copy_bound 0 src l fit
  have c t := a.2 (f1 (tR 4) t)
  have cl : time clear xs ≤ 2*M+3 := by
    have h := Tape.Prog.supB_le_of c
    change 2*(supB (fun j : Fin 1 => xs (f1 (tR 4) j))+0)+3 ≤ _
    exact Nat.add_le_add_right (Nat.mul_le_mul_left 2 (by simpa using h)) _
  have fitv : ∀ j, v j ≤ M := by
    change ∀ j, (compile clear).lenBoundT xs j ≤ M
    rw [←XProg.lenBoundT_flat]
    exact Tape.Sym.lenBoundT_le_const _ (by rfl) a.2
  have fixed (r : Fin 64) (hr : r ≠ 0) (hf : r ≠ 4) : v (tR r) = l (tR r) :=
    (keep clear r (by simp [clear,Code.writes,hf.symm]) xs).trans (keep cp r (by simp [cp,Code.writes,hr.symm]) l)
  have cpSrc : xs (tR 0) = l (tR src) := by
    change (compile (.cp 0 src)).lenBoundT l _ = _
    rw [compile,dite_eq_right ne]
    let e := mkE (fCp 0 src) (fCp_inj ne)
    change embedF e l _ (e 0) = _
    rw [embedF_apply_self]; rfl
  have empty : v (tR 4) = 0 := by change Function.update xs (tR 4) 0 (tR 4) = 0; rw [Function.update_self]
  have bit := (fixed rB1 (by decide) (by decide)).le.trans one
  have g := gather_budget N K M U js v fitv pos lim ((keep clear 0 (by decide) xs).le.trans (cpSrc.le.trans source))
    empty ((compile_workspace_le clear xs).trans ((compile_workspace_le cp l).trans idle))
    (((template_word clear xs).trans (template_word cp l)).le.trans template)
    ((fixed rZ (by decide) (by decide)).le.trans z) bit indices
    (by rw [fixed rZ (by decide) (by decide)]; exact space)
  have old := gather_clock_upper N K M js v fitv (fun j h => (indices j h).trans lim) bit
    (by rw [empty,zero_add,fixed rZ (by decide) (by decide)]; exact space.trans lim)
  have last := copy_bound dst 4 _ old.2
  refine ⟨?_,last.2⟩
  change time cp l + ((time clear xs + time (gatherAppendC N K js) v) + time (.cp dst 4) (out (gatherAppendC N K js) v)) ≤ _
  have front : time cp l ≤ 2*M+3 := a.1
  have tail : time (.cp dst 4) (out (gatherAppendC N K js) v) ≤ 2*M+3 := last.1
  unfold loadBudget
  omega


open SigabaNeo.Encode in
theorem correction_load_budget (D : Dims) (i : Fin (setting D).E.W) (row : Wb D)
    (M U : ℕ) (l : V) (hl : ∀ j, l j ≤ M) (pos : 1 ≤ U) (lim : U ≤ M)
    (src : ∀ r : Fin 64, r = 16 ∨ r = 17 ∨ r = 9 → l (tR r) ≤ U)
    (idle : l tX0 ≤ U) (tpl : l 37 ≤ U) (one : l (tR rB1) ≤ 1) (word : l (tR rZ) ≤ D.N*D.K)
    (ringRoom : D.N*D.K ≤ U)
    (trap : D.mb*D.K*(D.N*D.K) ≤ U) (digits : (setting D).E.W*(setting D).τ*(D.N*D.K) ≤ U)
    (candidate : (Enum.list (α := PIdx (Wb D) (Jh D) (setting D).τ (setting D).E.W)).length*(D.N*D.K) ≤ U) :
    time (correctionLoadC D i row) l ≤ loadBudget M U D.K + (loadBudget M U (setting D).τ + loadBudget M U 1) ∧
    ∀ j, out (correctionLoadC D i row) l j ≤ M := by
  classical
  let ts := (Enum.list (α := Fin D.K)).map fun c => Enum.index (row,c)
  let zs := (Enum.list (α := Fin (setting D).τ)).map fun c => Enum.index (i,c)
  let coord : PIdx (Wb D) (Jh D) (setting D).τ (setting D).E.W := .inl (i,row)
  let a := loadFamilyC D.N D.K 16 rQa ts
  let b := loadFamilyC D.N D.K 17 rQb zs
  let v := (compile a).lenBoundT l
  let u := (compile b).lenBoundT v
  have lt : ts.length = D.K := by simp [ts,Enum.list]
  have ti (j : ℕ) (hj : j ∈ ts) : j*(D.N*D.K) ≤ U := by
    obtain ⟨c,_,rfl⟩ := List.mem_map.mp hj
    have h := Enum.index_lt (row,c)
    have card : (Enum.list (α := Wb D × Fin D.K)).length = D.mb*D.K := by rw [Enum.length_prod]; simp [Wb,Enum.list]
    rw [card] at h
    exact (Nat.mul_le_mul_right _ h.le).trans trap
  have hmb := Nat.zero_le row.val |>.trans_lt row.isLt
  have ha := load_budget D.N D.K M U 16 rQa (by decide) ts l hl pos lim
    (src 16 (by tauto)) idle tpl (word.trans ringRoom) one ti (by
      rw [lt]
      exact (Nat.mul_le_mul (Nat.le_mul_of_pos_left _ hmb) word).trans trap)
  have keep (src dst r : Fin 64) (indices : List ℕ) (l₀ : V)
      (h : r ≠ 0 ∧ r ≠ 1 ∧ r ≠ 2 ∧ r ≠ 3 ∧ r ≠ 4 ∧ r ≠ dst) :
      (compile (loadFamilyC D.N D.K src dst indices)).lenBoundT l₀ (tR r) = l₀ (tR r) :=
    XProg.lenBoundT_of_preserves _ _ (preserves_compile _ _ (loadFamilyC_frame D.N D.K src dst indices r h.1 h.2.1
      h.2.2.1 h.2.2.2.1 h.2.2.2.2.1 h.2.2.2.2.2)) _
  have vOne : v (tR rB1) ≤ 1 := (keep 16 rQa rB1 ts l (by decide)).le.trans one
  have vWord : v (tR rZ) ≤ D.N*D.K := (keep 16 rQa rZ ts l (by decide)).le.trans word
  have len : zs.length = (setting D).τ := by simp [zs,Enum.list]
  have hidx (j) (hj : j ∈ zs) : j*(D.N*D.K) ≤ U := by
    obtain ⟨c,_,rfl⟩ := List.mem_map.mp hj
    have h := Enum.index_lt (i,c)
    rw [Enum.length_prod] at h
    simp only [Enum.list,List.length_finRange] at h
    exact (Nat.mul_le_mul_right _ h.le).trans digits
  have room := Nat.mul_le_mul (Nat.le_mul_of_pos_left (setting D).τ (Nat.zero_le i.val |>.trans_lt i.isLt)) vWord
  have saved (r : Fin 64) (hr : r = 17 ∨ r = 9) : v (tR r) = l (tR r) :=
    keep 16 rQa r ts l (by rcases hr with rfl|rfl <;> decide)
  have hb := load_budget D.N D.K M U 17 rQb (by decide) zs v ha.2 pos lim
    ((saved 17 (Or.inl rfl)).le.trans (src _ (by tauto))) ((compile_workspace_le a l).trans idle)
    ((template_word a l).le.trans tpl) (vWord.trans ringRoom) vOne hidx (by rw [len]; exact room.trans digits)
  rw [len] at hb
  have uOne := (keep 17 rQb rB1 zs v (by decide)).le.trans vOne
  have bound : Enum.index coord < (Enum.list (α := PIdx (Wb D) (Jh D) (setting D).τ (setting D).E.W)).length := Enum.index_lt coord
  have hz : u (tR rZ) ≤ D.N*D.K := (keep 17 rQb rZ zs v (by decide)).le.trans vWord
  have hc := load_budget D.N D.K M U 9 rIa (by decide) [Enum.index coord] u hb.2 pos lim
    ((keep 17 rQb 9 zs v (by decide)).le.trans ((saved _ (Or.inr rfl)).le.trans (src _ (by tauto))))
    ((compile_workspace_le b v).trans ((compile_workspace_le a l).trans idle))
    (((template_word b v).trans (template_word a l)).le.trans tpl) (hz.trans ringRoom) uOne
    (by intro j hj; simp only [List.mem_singleton] at hj; subst j; exact (Nat.mul_le_mul_right _ bound.le).trans candidate)
    (by simpa using hz.trans ringRoom)
  let c := loadFamilyC D.N D.K 9 rIa [Enum.index coord]
  have code : correctionLoadC D i row = .seq a (.seq b c) := by
    unfold correctionLoadC a b c ts zs coord
    congr 8
  rw [code]
  rw [lt] at ha
  exact ⟨Nat.add_le_add ha.1 (Nat.add_le_add hb.1 hc.1),hc.2⟩

attribute [local irreducible] PolyCost

theorem load_budget_degree (M U count : ℕ → ℕ) (hm : PolyCost M 11)
    (hu : PolyCost U 10) (hc : PolyCost count 2) :
    PolyCost (fun t => loadBudget (M t) (U t) (count t)) 22 := by
  let k := PolyCost.const
  exact (((k (gatherWeight+10)).mul ((hm.add (k 1)).pow 2)).add
    (((hc.mul (k gatherWeight)).add (k 55)).mul ((hu.add (k 1)).pow 2))).add
    ((k 3).mul (((k 2).mul hm).add (k 3)))

end AdvancedEncryption.ExpLUT.LayerFamily
