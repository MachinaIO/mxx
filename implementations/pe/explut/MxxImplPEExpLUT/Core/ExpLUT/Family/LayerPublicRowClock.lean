import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyDigitClock
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyWordClock
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyTableArithmetic

namespace AdvancedEncryption.ExpLUT.LayerFamily.PublicRows
open SigabaNeo SigabaNeo.Encode SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog

private abbrev B := Fin 105 → ℕ
private abbrev family := ℕ → Code
private abbrev dim (b t : ℕ) := dimensions b (t+1)
private abbrev R (b t : ℕ) := (dim b t).N*(dim b t).K
private abbrev out (p : family) (v : ℕ → B) := fun t => (compile (p t)).lenBoundT (v t)
private abbrev time (p : family) (v : ℕ → B) := fun t => (compile (p t)).timeBoundT (v t)
private abbrev cat (p q : family) : family := fun t => .seq (p t) (q t)
private structure Entry (b : ℕ) (v : ℕ → B) : Prop where
  space : PolyCost (fun t => supB (v t)) 11
  unit t : v t (tR rB1) ≤ 1
  zero t : v t (tR rZ) ≤ R b t
  word t : v t 37 ≤ R b t
  widths : WordClock.Widths v

/-- A public-row phase has a polynomial clock and preserves the shared tape bounds. -/
private def Phase (b : ℕ) (p : family) : Prop :=
  ∀ v, Entry b v → PolyCost (time p v) 26 ∧ Entry b (out p v)

attribute [local irreducible] PolyCost
set_option maxRecDepth 10000
set_option maxHeartbeats 800000

private theorem seqPhase {p q : family} (hp : Phase b p) (hq : Phase b q) : Phase b (cat p q) := by
  intro v hv
  obtain ⟨cp,ep⟩ := hp v hv
  obtain ⟨cq,eq⟩ := hq _ ep
  have cost := cp.add cq
  exact ⟨cost,eq⟩

private theorem framed {p : family} (h1 : ∀ t, (p t).writes rB1 = false)
    (hz : ∀ t, (p t).writes rZ = false) (bounds : ∀ v, Entry b v →
      PolyCost (time p v) 26 ∧ PolyCost (fun t => supB (out p v t)) 11) : Phase b p := by
  intro v hv
  obtain ⟨clock,space⟩ := bounds v hv
  have keep (t r) (h : (p t).writes r = false) := XProg.lenBoundT_of_preserves _ _ (preserves_compile (p t) r h) (v t)
  exact ⟨clock,space,fun t => (keep t _ (h1 t)).le.trans (hv.unit t),
    fun t => (keep t _ (hz t)).le.trans (hv.zero t),
    fun t => (XProg.lenBoundT_of_preserves _ _ (compile_preserves_word (p t)) (v t)).le.trans (hv.word t),
    WordClock.after p hv.widths space hz⟩

private theorem fixed (b : ℕ) (p : Code) (ng : (compile p).flat.NoGrow) (d : (compile p).flat.tbD ≤ 2)
    (unit : p.writes rB1 = false) (zero : p.writes rZ = false) : Phase b (fun _ => p) := by
  apply framed (fun _ => unit) (fun _ => zero)
  intro v hv
  have h t := nongrowing_clock p 2 ng d (v t) (le_supB _)
  exact ⟨((PolyCost.const (compile p).flat.tbC).mul ((hv.space.add (PolyCost.const 1)).pow 2)).mono (fun t => (h t).1) |>.weaken (by decide),
    hv.space.mono fun t => Tape.Prog.supB_le_of (h t).2⟩

private theorem lit (r : Fin 64) (hr : rB1 ≠ r) (hz : rZ ≠ r)
    (f : ℕ → ℕ) (hf : PolyCost f 11) : Phase b (fun t => natC r rB1 (f t)) := by
  apply framed (fun _ => natC_writes _ _ _ _ hr) (fun _ => natC_writes _ _ _ _ hz)
  intro v hv
  let m t := supB (v t)+f t
  have hm : PolyCost m 11 := hv.space.add hf
  have h t := unary_offset_clock r rB1 hr.symm (m t) (f t) (Nat.le_add_left ..) (v t)
    (fun i => (le_supB _ i).trans (Nat.le_add_right ..)) (hv.unit t)
  let k := PolyCost.const
  exact ⟨(((((k 24).mul hf).add (k 1)).mul (((k 2).mul hm).add (k 5))).mono fun t => (h t).1).weaken (by decide),
    hm.mono fun t => Tape.Prog.supB_le_of (h t).2.1⟩

private theorem app (r s : Fin 64) (hr : r ≠ rB1) (hz : r ≠ rZ) : Phase b (fun _ => .app r s) := by
  apply framed (fun _ => by simp [Code.writes,hr]) (fun _ => by simp [Code.writes,hz])
  intro v hv
  let m t := supB (v t)
  have h t := append_register_clock r s (v t) (fun i => (le_supB _ i).trans (Nat.le_add_right (m t) (m t)))
    (Nat.add_le_add (le_supB _ _) (le_supB _ _))
  let k := PolyCost.const
  have hm := hv.space.add hv.space
  exact ⟨(((((k 4).mul hv.space).add (k 6)).mul (((k 2).mul hm).add (k 5))).mono fun t =>
    (h t).1.trans (Nat.mul_le_mul_right _ (Nat.add_le_add_right (Nat.mul_le_mul_left 4 (le_supB _ _)) 6))).weaken (by decide),
    hm.mono fun t => Tape.Prog.supB_le_of (h t).2.1⟩

private theorem prefixCode (f : ℕ → ℕ) (hf : PolyCost f 11) : Phase b (fun t => prefixC (f t)) :=
  seqPhase (lit 2 (by decide) (by decide) f hf)
    (fixed b (.seq (takeC 3 0 2) (.cp 0 3)) (by decide +kernel) (by decide +kernel) (by decide) (by decide))

private theorem dims_cost (b : ℕ) : PolyCost (fun t => (dim b t).N) 2 ∧
    PolyCost (fun t => (dim b t).K) 2 ∧ PolyCost (fun t => (dim b t).mb) 4 := by
  have hn : PolyCost (fun n => (dimensions b n).N) 2 := by unfold PolyCost; exact ⟨_,ring_size_upper b⟩
  have hu : PolyCost (unitSize b) 1 := by unfold PolyCost; exact ⟨b+16,fun n => by simp [unitSize]⟩
  have hk := ((PolyCost.const 1024).mul (hu.pow 2)).succIndex
  exact ⟨hn.succIndex,hk,((PolyCost.const 3).mul (hn.succIndex.mul hk)).add ((PolyCost.const 408).mul hu.succIndex)⟩

private theorem gather (b : ℕ) (js : ℕ → List ℕ) (src : ℕ → ℕ)
    (count : PolyCost (fun t => (js t).length) 4) (source : PolyCost src 11)
    (indices : ∀ t j, j ∈ js t → j*R b t ≤ src t) :
    Phase b (fun t => gatherC (dim b t).N (dim b t).K (js t)) := by
  apply framed (fun _ => gatherC_preserves _ _ _ _ (by decide) (by decide) (by decide) (by decide))
    (fun _ => gatherC_preserves _ _ _ _ (by decide) (by decide) (by decide) (by decide))
  intro v hv
  let m t := supB (v t)+src t+(js t).length*R b t
  obtain ⟨hn,hk,_⟩ := dims_cost b
  have hm : PolyCost m 11 := (hv.space.add source).add (count.mul (hn.mul hk))
  let u := out (fun _ => .clr 4) v
  have cl t := nongrowing_clock (M := m t) (.clr 4) 1 (by decide +kernel) (by decide +kernel) (v t)
    (fun i => (le_supB _ i).trans ((Nat.le_add_right (supB (v t)) (src t)).trans (Nat.le_add_right ..)))
  have kept (t) (r : Fin 64) (ne : r ≠ 4) : u t (tR r) = v t (tR r) := XProg.lenBoundT_of_preserves _ _
    (preserves_compile (.clr 4) r (by simp [Code.writes,ne.symm])) _
  have h t := gather_clock_upper (dim b t).N (dim b t).K (m t) (js t) (u t) (cl t).2
    (fun j mem => (indices t j mem).trans ((Nat.le_add_left ..).trans (Nat.le_add_right ..)))
    ((kept t _ (by decide)).le.trans (hv.unit t)) (by
      have empty : u t (tR 4) = 0 := by change Function.update (v t) (tR 4) 0 (tR 4) = 0; exact Function.update_self ..
      rw [empty,zero_add,kept t _ (by decide)]
      exact (Nat.mul_le_mul_left _ (hv.zero t)).trans (Nat.le_add_left ..))
  let k := PolyCost.const
  let head := (k (compile (.clr 4)).flat.tbC).mul ((hm.add (k 1)).pow 1)
  let load := ((count.mul (k gatherWeight)).add (k 5)).mul ((hm.add (k 1)).pow 2)
  exact ⟨((head.add load).mono fun t => Nat.add_le_add (cl t).1 (h t).1).weaken (by decide),
    hm.mono fun t => Tape.Prog.supB_le_of (h t).2⟩

private theorem choosePhase {p q : family} (flag : ℕ → Bool) (hp : Phase b p) (hq : Phase b q) :
    Phase b (fun t => if flag t then p t else q t) := by
  intro v hv
  obtain ⟨cp,ep⟩ := hp v hv
  obtain ⟨cq,eq⟩ := hq v hv
  refine ⟨(cp.max cq).mono (fun t => ?_), (ep.space.max eq.space).mono (fun t => ?_),
    fun t => ?_,fun t => ?_,fun t => ?_,?_⟩
  case refine_6 =>
    intro k
    apply (by simpa only [max_self] using (ep.widths k).max (eq.widths k) : PolyCost _ _).mono
    intro t
    simp only [out]; split <;> first | exact Nat.le_max_left .. | exact Nat.le_max_right ..
  all_goals simp only [time,out]; split
  exacts [Nat.le_max_left ..,Nat.le_max_right ..,Nat.le_max_left ..,Nat.le_max_right ..,
    ep.unit t,eq.unit t,ep.zero t,eq.zero t,ep.word t,eq.word t]

private theorem copyCode (b : ℕ) (r s : Fin 64) (hr : r ≠ rB1) (hz : r ≠ rZ) :
    Phase b (fun _ => .cp r s) := by
  apply fixed
  · unfold compile; split <;> rfl
  · unfold compile; split <;> change 1 ≤ 2 <;> decide
  · simp [Code.writes,hr]
  · simp [Code.writes,hz]

private theorem aut_ready (b : ℕ) (n k : ℕ → ℕ) (hn : PolyCost n 4) (hk : PolyCost k 2) :
    Phase b (fun t => autGatheredC (n t) (k t)) := by
  let a : family := fun _ => .cp rQa 4
  let c : family := fun t => natC rQc rB1 (n t)
  let d : family := fun t => natC rQk rB1 (k t)
  let hdr := cat a (cat c d)
  have ph : Phase b hdr := seqPhase (copyCode _ _ _ (by decide) (by decide)) (seqPhase
    (lit _ (by decide) (by decide) n (hn.weaken (by decide))) (lit _ (by decide) (by decide) k (hk.weaken (by decide))))
  intro v hv
  let u := out hdr v
  obtain ⟨ch,hu⟩ := ph v hv
  let M t := supB (u t)+n t*R b t
  obtain ⟨hN,hK,_⟩ := dims_cost b
  have hR := hN.mul hK
  have hm : PolyCost M 11 := hu.space.add (hn.mul hR)
  have count t : u t (tR rQc) ≤ n t := by
    let x := out a v t
    have one : x (tR rB1) ≤ 1 := (XProg.lenBoundT_of_preserves _ _ (preserves_compile (a t) rB1 (by decide)) _).le.trans (hv.unit t)
    let cap := supB x+n t
    have h := unary_offset_clock rQc rB1 (by decide) cap (n t) (Nat.le_add_left ..) x
      (fun j => (le_supB _ j).trans (Nat.le_add_right ..)) one
    exact (XProg.lenBoundT_of_preserves _ _ (preserves_compile (d t) rQc
      (natC_writes _ _ _ _ (by decide))) _).le.trans h.2.2
  have h t := correction_aut_queue (M t) (R b t) (u t)
    (fun j => (le_supB _ j).trans (Nat.le_add_right ..)) (hu.word t)
    (Nat.add_le_add (le_supB _ _) (Nat.mul_le_mul_right _ (count t)))
  have small : PolyCost (fun t => u t (tR rQk)) 2 := hk.mono fun t =>
    (unary_offset_clock rQk rB1 (by decide) (supB (out (cat a c) v t)+k t) (k t)
      (Nat.le_add_left ..) _ (fun i => (le_supB _ i).trans (Nat.le_add_right ..))
      ((XProg.lenBoundT_of_preserves _ _ (preserves_compile (c t) rB1 (natC_writes _ _ _ _ (by decide))) _).le.trans
        ((XProg.lenBoundT_of_preserves _ _ (preserves_compile (a t) rB1 (by decide)) _).le.trans (hv.unit t)))).2.2
  let z := out (fun _ => autQC) u
  have zs : PolyCost (fun t => supB (z t)) 11 := hm.mono fun t => Tape.Prog.supB_le_of (h t).2
  have ct := WordClock.autQueue hu.widths (hn.mono count) small zs
  have ez : Entry b z := ⟨zs,
    fun t => (XProg.lenBoundT_of_preserves _ _ (preserves_compile autQC rB1 (by decide)) _).le.trans (hu.unit t),
    fun t => (XProg.lenBoundT_of_preserves _ _ (preserves_compile autQC rZ (by decide)) _).le.trans (hu.zero t),
    fun t => (XProg.lenBoundT_of_preserves _ _ (compile_preserves_word autQC) _).le.trans (hu.word t),
    WordClock.after _ hu.widths zs (fun _ => by decide)⟩
  obtain ⟨cs,es⟩ := copyCode b 4 rQa (by decide) (by decide) z ez
  refine ⟨(ch.add (ct.add cs)).mono fun t => ?_,es⟩
  have assoc (p q : Code) (w : Fin 105 → ℕ) : (compile (.seq p q)).timeBoundT w =
      (compile p).timeBoundT w + (compile q).timeBoundT ((compile p).lenBoundT w) := rfl
  simp only [hdr,cat,a,c,d,z,u,autGatheredC,time,out,assoc,Nat.add_assoc]
  exact le_rfl

private theorem selection_offset {α β : Type} [Enum α] [Enum β] [DecidableEq β]
    (f : α → β) (r j : ℕ) (mem : j ∈ Enum.list.map (Enum.index ∘ f)) :
    j*r ≤ (Enum.list (α := β)).length*r := by
  obtain ⟨a,_,rfl⟩ := List.mem_map.mp mem
  exact Nat.mul_le_mul_right r (Enum.index_lt (f a)).le

open Classical in
private noncomputable def bhIndices (D : Dims) := Enum.list.map (Enum.index ∘ bhSelection D)

private theorem bhOffset (D : Dims) (j : ℕ) (h : j ∈ bhIndices D) :
    j*(D.N*D.K) ≤ bhPrefixLength D := by
  classical
  exact selection_offset (bhSelection D) _ j h

private noncomputable def firstRow (D : Dims) (i : Fin (setting D).E.W) : Bool := decide (i = (setting D).row0)

private theorem positive_phase (b : ℕ) (i : Fin (2^b)) :
    Phase b (fun t => positiveCoeffC (dim b t) i) := by
  let D := dim b
  let n t := (Enum.list (α := BHRow (D t))).length
  let src t := bhPrefixLength (D t)
  let k := PolyCost.const
  obtain ⟨hn,hk,hm⟩ := dims_cost b
  have hR := hn.mul hk
  have col := (k 2).mul hk
  have hj := k (b*2)
  have count : PolyCost n 4 := by
    simp only [n,BHRow,Wb,Jh,Col,Prog.len_sum,Enum.length_prod,len_fin]
    exact hm.add (hj.mul col)
  have source : PolyCost src 8 := by
    simp only [src,bhPrefixLength,BHSource,Wb,Jh,Col,Prog.len_sum,Enum.length_prod,len_fin]
    exact (((k 2).mul (hm.add hk)).add (hj.mul ((k 2).mul col))).mul hR
  have ex : PolyCost (fun t => rowExponent (D t) i.val) 2 :=
    ((k 2).mul hn).mono fun t => (rowExponent_lt ..).le
  let js t := bhIndices (D t)
  have g : Phase b (fun t => gatherC (D t).N (D t).K (js t)) := by
    refine gather b js src (by simpa only [js,bhIndices,List.length_map] using count) (source.weaken (by decide)) ?_
    intro t j mem
    exact bhOffset (D t) j mem
  have ac := aut_ready b (fun t => (js t).length) _ (by simpa only [js,bhIndices,List.length_map] using count) ex
  let L t := 2*(D t).K*R b t
  have pad : PolyCost L 11 := (((k 2).mul hk).mul hR).weaken (by decide)
  have branches := choosePhase (b := b) (fun t => firstRow (D t) i)
    (seqPhase (prefixCode L pad) (app 4 0 (by decide) (by decide)))
    (seqPhase (lit 6 (by decide) (by decide) L pad) (app 4 6 (by decide) (by decide)))
  exact seqPhase (seqPhase (prefixCode src (source.weaken (by decide))) (seqPhase g ac))
    (seqPhase (copyCode _ 0 8 (by decide) (by decide)) branches)

private theorem straight (b : ℕ) (p : Code) (free : (compile p).flat.LoopFree)
    (h1 : p.writes rB1 = false) (hz : p.writes rZ = false) : Phase b (fun _ => p) := by
  apply framed (fun _ => h1) (fun _ => hz)
  intro v hv
  let k := PolyCost.const
  let cnt := (compile p).flat.pcount
  have space := hv.space.add (k cnt)
  refine ⟨(((k cnt).mul (((k 2).mul space).add (k 5))).mono (fun t =>
    (XProg.timeBoundT_le_flat _ _).trans (Tape.Prog.timeBoundT_le_pcount _ free _ (le_supB _)))).weaken (by decide),?_⟩
  apply space.mono
  intro t
  change supB ((compile p).lenBoundT (v t)) ≤ _
  rw [← XProg.lenBoundT_flat]
  exact Tape.Prog.supB_le_of (Tape.Prog.lenBoundT_le_pcount _ free _ (le_supB _))

private theorem ringOne (b : ℕ) : Phase b (fun t => ringOneC (dim b t).N (dim b t).K) := by
  obtain ⟨hn,hk,_⟩ := dims_cost b
  have small : PolyCost (fun t => R b t - 1) 11 :=
    ((hn.mul hk).mono (fun _ => Nat.sub_le ..)).weaken (by decide)
  exact seqPhase (straight _ (.clr 5) (by repeat constructor) (by decide) (by decide))
    (seqPhase (straight _ (bitsC 6 7 5) (by repeat constructor) (by decide) (by decide))
      (seqPhase (lit 7 (by decide) (by decide) _ small)
        (seqPhase (app 6 7 (by decide) (by decide)) (copyCode _ 7 6 (by decide) (by decide)))))

private theorem unary_width (r : Fin 64) (ne : r ≠ rB1) (f : ℕ → ℕ)
    (v : ℕ → B) (hv : Entry b v) (t : ℕ) :
    out (fun t => natC r rB1 (f t)) v t (tR r) ≤ f t :=
  (unary_offset_clock r rB1 ne (supB (v t)+f t) (f t) (Nat.le_add_left ..) (v t)
    (fun i => (le_supB _ i).trans (Nat.le_add_right ..)) (hv.unit t)).2.2

private theorem boundedLoop (b : ℕ) (c : Fin 64) (p : Code) (v : ℕ → B) (hv : Entry b v)
    (unit : p.writes rB1 = false) (zero : p.writes rZ = false)
    (c1 : c ≠ rB1) (cz : c ≠ rZ) (M n weight : ℕ → ℕ)
    (hm : PolyCost M 11) (hn : PolyCost n 2) {d : ℕ} (hw : PolyCost weight d)
    (fit : ∀ t j, out (fun _ => .rep c p) v t j ≤ M t) (count : ∀ t, v t (tR c) ≤ n t)
    (body : ∀ t (x : B), (∀ i, x i ≤ M t) → (compile p).timeBoundT x ≤ weight t) :
    PolyCost (time (fun _ => .rep c p) v) (2+max 11 d) ∧ Entry b (out (fun _ => .rep c p) v) := by
  let k := PolyCost.const
  have h t := counted_clock_of_exit c p (v t) (M t) (n t) (weight t) (fun _ => True)
    (fit t) (count t) trivial (fun _ _ => trivial) (fun _ _ => trivial) (fun x hx _ => body t x hx)
  have keep (t r) (ne : c ≠ r) (hp : p.writes r = false) :=
    XProg.lenBoundT_of_preserves _ _ (preserves_compile (.rep c p) r (by simp [Code.writes,ne,hp])) (v t)
  have cost := (hn.mul (((((k 2).mul hm).add (k 3)).add hw).add (k 1))).add (k 2)
  exact ⟨by simpa only [Nat.max_zero] using cost.mono h,
    hm.mono fun t => Tape.Prog.supB_le_of (fit t),
    fun t => (keep t _ c1 unit).le.trans (hv.unit t),fun t => (keep t _ cz zero).le.trans (hv.zero t),
    fun t => (XProg.lenBoundT_of_preserves _ _ (compile_preserves_word (.rep c p)) _).le.trans (hv.word t),
    WordClock.after _ hv.widths (hm.mono fun t => Tape.Prog.supB_le_of (fit t))
      (fun _ => by simp [Code.writes,cz,zero])⟩

private theorem appendCost (x : B) (m : ℕ) (fit : ∀ i, x i ≤ m) :
    (compile (.app 4 7)).timeBoundT x ≤ (4*m+6)*(2*(m+m)+5) ∧
    ∀ i, (compile (.app 4 7)).lenBoundT x i ≤ m+m := by
  have h := append_register_clock 4 7 x (fun i => (fit i).trans (Nat.le_add_right m m))
    (Nat.add_le_add (fit _) (fit _))
  exact ⟨h.1.trans (Nat.mul_le_mul_right _ (Nat.add_le_add_right (Nat.mul_le_mul_left 4 (fit _)) _)),h.2.1⟩

private def appendWeight (m : ℕ) := (4*m+6)*(2*(m+m)+5)
private theorem appendPoly {m : ℕ → ℕ} (h : PolyCost m 11) :
    PolyCost (fun t => appendWeight (m t)) 22 :=
  ((((PolyCost.const 4).mul h).add (PolyCost.const 6)).mul
    (((PolyCost.const 2).mul (h.add h)).add (PolyCost.const 5)))

private theorem negative_phase (b : ℕ) :
    Phase b (fun t => negativeReadyC (dim b t).N (dim b t).K (b*2)) := by
  intro v hv
  let K t := (dim b t).K
  let one : family := fun t => ringOneC (dim b t).N (K t)
  let x := out one v
  obtain ⟨c1,hx⟩ := ringOne b v hv
  obtain ⟨hn,hk,_⟩ := dims_cost b
  let nK : family := fun t => natC 2 rB1 (K t)
  let y := out nK x
  obtain ⟨c2,hy⟩ := lit 2 (by decide) (by decide) K (hk.weaken (by decide)) x hx
  have nr t := unary_width 2 (by decide) K x hx t
  have seven t : y t (tR 7) ≤ R b t :=
    (XProg.lenBoundT_of_preserves _ _ (preserves_compile (nK t) 7 (natC_writes _ _ _ _ (by decide))) _).le.trans
      (ring_one_width _ _ (v t) (hv.unit t) (Nat.mul_pos (dim b t).N_pos (dim b t).K_pos))
  let clear : family := fun _ => .clr 4
  let z := out clear y
  obtain ⟨c3,hz⟩ := fixed b (.clr 4) (by decide +kernel) (by decide +kernel) (by decide) (by decide) y hy
  let M t := supB (y t)+K t*R b t
  let k := PolyCost.const
  have prod := hk.mul (hn.mul hk)
  have hm : PolyCost M 11 := hy.space.add prod
  let op := Code.op .add 7 7 7
  let w t := appendWeight (M t)+(compile op).flat.tbC*((M t+M t)+1)^4
  have hw : PolyCost w 44 := (appendPoly hm).add ((k _).mul (((hm.add hm).add (k 1)).pow 4))
  obtain ⟨_,ha⟩ := boundedLoop b 2 powersBody z hz (by decide) (by decide) (by decide) (by decide)
    M K w hm hk hw (fun t j => (powers_space (y t) _ _ (le_supB _) (seven t) (hy.word t) j).trans
      (Nat.add_le_add_left (Nat.mul_le_mul_right _ (nr t)) _)) (fun t =>
        (XProg.lenBoundT_of_preserves _ _ (preserves_compile (.clr 4) 2 (by decide)) _).le.trans (nr t))
    (fun t x fit => by
      have h := appendCost x (M t) fit
      exact Nat.add_le_add h.1 (nongrowing_clock op 4 (by decide +kernel) (by decide +kernel) _ h.2).1)
  have c4 := WordClock.powers hz.widths (hk.mono fun t =>
    (XProg.lenBoundT_of_preserves _ _ (preserves_compile (.clr 4) 2 (by decide)) _).le.trans (nr t)) ha.space
  let a := out (fun _ => .rep 2 powersBody) z
  let pad : family := fun t => natC 6 rB1 (K t*R b t)
  let save : family := fun _ => .seq (.app 4 6) (.seq (.cp 7 4) (.clr 4))
  obtain ⟨c5,hd⟩ := seqPhase (lit 6 (by decide) (by decide) _ (prod.weaken (by decide)))
    (seqPhase (app 4 6 (by decide) (by decide)) (seqPhase (copyCode b 7 4 (by decide) (by decide))
      (fixed b (.clr 4) (by decide +kernel) (by decide +kernel) (by decide) (by decide)))) a ha
  let d := out save (out pad a)
  let H := b*2
  let e := out (fun _ => natC 2 rB1 H) d
  obtain ⟨c6,he⟩ := lit 2 (by decide) (by decide) (fun _ => H) ((k H).weaken (by decide)) d hd
  let L t := supB (e t)+H*supB (e t)
  have hl : PolyCost L 11 := he.space.add ((k H).mul he.space)
  have ec t := unary_width 2 (by decide) (fun _ => H) d hd t
  obtain ⟨c7,hfinal⟩ := boundedLoop b 2 (.app 4 7) e he (by decide) (by decide) (by decide) (by decide)
    L (fun _ => H) (fun t => appendWeight (L t)) hl ((k H).weaken (by decide)) (appendPoly hl)
    (fun t j => (copies_space (e t) _ (le_supB _) j).trans (Nat.add_le_add_left (Nat.mul_le_mul_right _ (ec t)) _))
    ec (fun t x fit => (appendCost x (L t) fit).1)
  refine ⟨(c1.add (c2.add (c3.add (c4.add (c5.add (c6.add c7)))))).mono fun t => ?_,hfinal⟩
  have seq (p q : Code) (u : B) : (compile (.seq p q)).timeBoundT u =
      (compile p).timeBoundT u + (compile q).timeBoundT ((compile p).lenBoundT u) := rfl
  simp only [negativeReadyC,negativeCoeffC,powersC,repAppC,one,nK,clear,save,pad,a,d,e,x,y,z,
    time,out,cat,seq,Nat.add_assoc,K,H]
  exact le_rfl

private abbrev Pos (d : Dims) := PublicPos (Wb d) (Jh d) (setting d).τ
private abbrev Neg (d : Dims) := Jh d × Col (setting d).τ
private abbrev Idx (d : Dims) := PIdx (Wb d) (Jh d) (setting d).τ (setting d).E.W

private theorem selected (b : ℕ) (α : ℕ → Type) [∀ t, Enum (α t)]
    (f : ∀ t, α t → Idx (dim b t)) (number : PolyCost (fun t => (Enum.list (α := α t)).length) 4) :
    Phase b (fun t => gatherC (dim b t).N (dim b t).K
      (Enum.list.map ((@Enum.index _ _ (fun a b => Classical.propDecidable (a=b))) ∘ f t))) := by
  obtain ⟨hn,hk,_⟩ := dims_cost b
  let src t := nPI (dim b t)*R b t
  have hs : PolyCost src 11 := ((key_coordinate_upper b).succIndex.mul (hn.mul hk)).weaken (by decide)
  refine gather b _ src (by simpa only [List.length_map] using number) hs ?_
  exact fun t j h => @selection_offset _ _ _ _ (fun a b => Classical.propDecidable (a=b)) (f t) _ j h

private theorem dot_phase (b : ℕ) (pc nc : ℕ → ℕ) (pos : PolyCost pc 4) (neg : PolyCost nc 4) :
    Phase b (cat (cat (fun t => natC rQc rB1 (pc t)) (fun t => natC 12 rB1 (nc t))) (fun _ => signedDotC)) := by
  let posLit : family := fun t => natC rQc rB1 (pc t)
  let negLit : family := fun t => natC 12 rB1 (nc t)
  intro v hv
  obtain ⟨c1,h1⟩ := lit (b := b) rQc (by decide) (by decide) pc (pos.weaken (by decide)) v hv
  let u := out posLit v
  obtain ⟨c2,h2⟩ := lit (b := b) 12 (by decide) (by decide) nc (neg.weaken (by decide)) u h1
  let y := out negLit u
  have posWidth : PolyCost (fun t => y t (tR rQc)) 4 := pos.mono fun t =>
    (XProg.lenBoundT_of_preserves _ _ (preserves_compile (negLit t) rQc (natC_writes _ _ _ _ (by decide))) _).le.trans
      (unary_width rQc (by decide) pc v hv t)
  have negWidth : PolyCost (fun t => y t (tR 12)) 4 := neg.mono (unary_width 12 (by decide) nc u h1)
  have cost := WordClock.signedDot h2.widths posWidth negWidth
  have keep (r : Fin 64) (h : signedDotC.writes r = false) (t : ℕ) :=
    XProg.lenBoundT_of_preserves _ _ (preserves_compile _ r h) (y t)
  have space : PolyCost (fun t => supB (out (fun _ => signedDotC) y t)) 11 :=
    h2.space.mono fun t => by
      change supB ((compile signedDotC).lenBoundT (y t)) ≤ _
      rw [← XProg.lenBoundT_flat]
      exact Tape.Prog.supB_le_of (Tape.Sym.lenBoundT_le_const _ (by decide +kernel) (le_supB (y t)))
  have exitState : Entry b (out (fun _ => signedDotC) y) := ⟨space,
    fun t => (keep _ (by decide) t).le.trans (h2.unit t),
    fun t => (keep _ (by decide) t).le.trans (h2.zero t),
    fun t => (XProg.lenBoundT_of_preserves (compile signedDotC) 37
      (compile_preserves_word _) (y t)).le.trans (h2.word t),
    WordClock.after (fun _ => signedDotC) h2.widths space (fun _ => by decide)⟩
  exact ⟨(c1.add c2).add cost,exitState⟩

private theorem row (b : ℕ) (i : Fin (2^b)) : Phase b (fun t => publicRowC (dim b t) i) := by
  let D := dim b
  obtain ⟨_,hk,hm⟩ := dims_cost b
  have hcol := (PolyCost.const 2).mul hk
  have hneg := (PolyCost.const (b*2)).mul hcol
  have pos : PolyCost (fun t => (Enum.list (α := Pos (D t))).length) 4 := by
    have size (d : Dims) : (Enum.list (α := Pos d)).length = d.mb + ((d.b*2)*(2*d.K) + 2*d.K) := by
      simp only [Pos,PublicPos,Wb,Jh,Col,Prog.len_sum,Enum.length_prod,len_fin]
      simp [setting_τ]
    simp only [size]
    exact hm.add (hneg.add hcol)
  have neg : PolyCost (fun t => (Enum.list (α := Neg (D t))).length) 4 := by
    have size (d : Dims) : (Enum.list (α := Neg d)).length = (d.b*2)*(2*d.K) := by
      simp only [Neg,Jh,Col,Enum.length_prod,len_fin]
      simp [setting_τ]
    simp only [size]
    exact hneg.weaken (by decide)
  have negC : Phase b (fun t => negativeReadyC (D t).N (D t).K (Enum.list (α := Jh (D t))).length) := by
    have lengths (t : ℕ) : (Enum.list (α := Jh (D t))).length = b*2 :=
      Enum.length_prod.trans (congrArg₂ Nat.mul (len_fin b) (len_fin 2))
    simp only [lengths]
    exact negative_phase b
  have posG := selected b (fun t => Pos (D t)) (fun t => positiveSelection (D t) i) pos
  have negG := selected b (fun t => Neg (D t)) (fun t => negativeSelection (D t) i) neg
  let pc t := (Enum.list (α := Pos (D t))).length
  let nc t := (Enum.list (α := Neg (D t))).length
  have dot := dot_phase b pc nc pos neg
  have save {p : family} (hp : Phase b p) (dst : Fin 64) (h1 : dst ≠ rB1) (hz : dst ≠ rZ) :=
    seqPhase hp (copyCode b dst 4 h1 hz)
  exact seqPhase (copyCode b 0 14 (by decide) (by decide))
    (seqPhase (save (positive_phase b i) rQa (by decide) (by decide))
    (seqPhase (save negC 10 (by decide) (by decide))
    (seqPhase (copyCode b 0 9 (by decide) (by decide))
    (seqPhase (save posG rQb (by decide) (by decide))
    (seqPhase (save negG 11 (by decide) (by decide))
    dot)))))

private theorem allRows (b : ℕ) : Phase b (fun t => publicRowsC (dim b t)) := by
  have rows (xs : List (Fin (2^b))) : Phase b (fun t => publicRowsAppendC (dim b t) xs) := by
    induction xs with
    | nil => exact fixed b .nop (by decide) (by decide) (by decide) (by decide)
    | cons i is ih => exact seqPhase (row b i) (seqPhase (app 15 rIa (by decide) (by decide)) ih)
  exact seqPhase (fixed b (.clr 15) (by decide) (by decide) (by decide) (by decide)) (rows Enum.list)

theorem key_public_rows_clock_upper (S : ℕ) (hS : 0 < S) :
    PolyCost (keyPublicRowsClock S hS) 26 := by
  let b := address S
  let D := dim b
  let l t := (compile (candidateC (D t) (boxBits b (t+1)))).lenBoundT (keyCandidateInput S hS t)
  apply (allRows b l ?_).1
  have keep (p : Code) (r : Fin 64) (h : p.writes r = false) (v : B) :=
    XProg.lenBoundT_of_preserves _ _ (preserves_compile p r h) v
  have tmp t (r : Fin 64) (hr : r = rB1 ∨ r = rZ) :
      correctionPrefix (D t) [] (correctionEntry (D t) (t+1) (boxBits b (t+1)) (keyCandidateInput S hS t)) (tR r) =
      l t (tR r) := by
    change (compile (.clr 18)).lenBoundT ((compile (.cp 17 rDq)).lenBoundT
      ((compile (keyDigitsC (D t) (t+1))).lenBoundT (l t))) _ = _
    rw [keep (.clr 18) r (by rcases hr with rfl|rfl <;> decide),
      keep (.cp 17 rDq) r (by rcases hr with rfl|rfl <;> decide),
      keep _ r (keyDigitsC_frame _ _ _ (by tauto))]
  have h t := correction_entry_templates (D t) (t+1) (boxBits b (t+1)) (keyCandidateInput S hS t) []
  obtain ⟨hN,hK,_⟩ := dims_cost b
  have zero t := (tmp t _ (Or.inr rfl)).symm.le.trans (h t).2
  have dim t j lo hi := (XProg.lenBoundT_of_preserves _ _
    (compile_preserves_template lo hi (candidateC (D t) (boxBits b (t+1)))) (keyCandidateInput S hS t)).trans
    (key_candidate_dimension S hS t j lo hi)
  exact ⟨(key_candidate_decoder_bounds S hS).2,
    fun t => (tmp t _ (Or.inl rfl)).symm.le.trans (h t).1.le,
    fun t => (tmp t _ (Or.inr rfl)).symm.le.trans (h t).2,
    fun t => (XProg.lenBoundT_of_preserves _ _ (compile_preserves_word _) _).le.trans (key_candidate_word S hS t).le,
    WordClock.widths_of_dimensions b (key_candidate_decoder_bounds S hS).2 hN hK dim zero⟩

end AdvancedEncryption.ExpLUT.LayerFamily.PublicRows

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo

/-- Every KeyGen phase other than matrix evaluation, including all public-row operations. -/
theorem key_clock_outside_matrix (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => (keyMachine S hS t).time - keyMatrixClock S hS t) 26 := by
  apply (((key_clock_outside_matrix_digits S hS).add (key_digit_tail_clock_upper S hS)).add
    (PublicRows.key_public_rows_clock_upper S hS)).mono
  intro t
  omega

/-- Certified clock of a full validated key-generation call at a positive layer count. -/
theorem key_machine_clock_upper (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => (keyMachine S hS t).time) 26 := by
  have matrix : PolyCost (keyMatrixClock S hS) 26 := key_matrix_evaluation_degree S hS
  exact (matrix.add (key_clock_outside_matrix S hS)).mono fun t =>
    show _ ≤ keyMatrixClock S hS t + ((keyMachine S hS t).time - keyMatrixClock S hS t) by omega

end AdvancedEncryption.ExpLUT.LayerFamily
