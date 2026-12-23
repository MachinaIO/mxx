import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyDigitWork

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Encode SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog

private abbrev out (p : Code) := (compile p).lenBoundT
private abbrev time (p : Code) := (compile p).timeBoundT
private abbrev fits (v : Fin 105 → ℕ) (m : ℕ) := ∀ i, v i ≤ m
private abbrev cols (D : Dims) := (Enum.list (α := KColt D)).length

private theorem seq_out (p q : Code) (v : Fin 105 → ℕ) : out (.seq p q) v = out q (out p v) := rfl
private theorem seq_time (p q : Code) (v : Fin 105 → ℕ) : time (.seq p q) v = time p v + time q (out p v) := rfl

set_option maxHeartbeats 700000

private theorem columns (D : Dims) :
    cols D = nPI D + 2^D.b*D.K ∧ (Enum.list (α := AssemblySource D)).length = cols D := by
  simp only [cols,nPI,KColt,KCol,BCol,AssemblySource,PIdxD,PIdx,ZIdx,Prog.len_sum,Enum.length_prod,len_fin]
  simp only [show (setting D).τ = D.K from rfl, show (setting D).E.W = 2^D.b from rfl]
  constructor <;> ring

private theorem keep (p : Code) (r : Fin 64) (h : p.writes r = false) (v : Fin 105 → ℕ) :
    out p v (tR r) = v (tR r) := XProg.lenBoundT_of_preserves _ _ (preserves_compile p r h) v

private def overhead := (compile (.cp 0 18)).flat.tbC + (compile (.clr 4)).flat.tbC +
  (compile (.cp 19 4)).flat.tbC + 60

/-- Gather and interleave the corrected coordinates and saved digits into the submitted key. -/
private theorem assembly_clock (D : Dims) (js : List ℕ) (length : js.length = cols D)
    (offset : ∀ j ∈ js, j ≤ cols D) (v : Fin 105 → ℕ) (m : ℕ)
    (fit : fits v m) (unit : v (tR rB1) ≤ 1) (zero : v (tR rZ) ≤ D.N*D.K)
    (input : supB v + supB v ≤ m) (space : cols D*(D.N*D.K) ≤ m) :
    let p := Code.seq (.cp 0 18) (.seq (.app 0 17) (saveQueueC (gatherC D.N D.K js) 19))
    time p v ≤ (cols D*gatherWeight+5+overhead)*(m+1)^2 ∧ fits (out p v) m := by
  dsimp only
  let x := out (.cp 0 18) v
  let y := out (.app 0 17) x
  let z := out (.clr 4) y
  have cp := nongrowing_clock (.cp 0 18) 1 (by decide +kernel) (by decide +kernel) v fit
  have fx := (nongrowing_clock (.cp 0 18) 1 (by decide +kernel) (by decide +kernel) v (le_supB v)).2
  have app := append_register_clock 0 17 x cp.2 ((Nat.add_le_add (fx _) (fx _)).trans input)
  have clr := nongrowing_clock (.clr 4) 1 (by decide +kernel) (by decide +kernel) y app.2.1
  have eq (r : Fin 64) (h : r ≠ 0) (k : r ≠ 4) : z (tR r) = v (tR r) :=
    (keep (.clr 4) r (by simp [Code.writes,Ne.symm k]) y).trans
      ((keep (.app 0 17) r (by simp [Code.writes,Ne.symm h]) x).trans
        (keep (.cp 0 18) r (by simp [Code.writes,Ne.symm h]) v))
  have empty : z (tR 4) = 0 := by change Function.update y (tR 4) 0 (tR 4) = 0; exact Function.update_self ..
  have g := gather_clock_upper D.N D.K m js z clr.2
    (fun j mem => (Nat.mul_le_mul_right _ (offset j mem)).trans space)
    ((eq rB1 (by decide) (by decide)).le.trans unit)
    (by rw [empty,zero_add,length,eq rZ (by decide) (by decide)]; exact (Nat.mul_le_mul_left _ zero).trans space)
  have save := nongrowing_clock (.cp 19 4) 1 (by decide +kernel) (by decide +kernel)
    (out (gatherAppendC D.N D.K js) z) g.2
  have ha : (4*x (tR 17)+6)*(2*m+5) ≤ 60*(m+1)^2 := by
    apply (Nat.mul_le_mul_right _ (Nat.add_le_add_right (Nat.mul_le_mul_left 4 (cp.2 _)) 6)).trans
    nlinarith
  have hlin : m+1 ≤ (m+1)^2 := Nat.le_self_pow (by decide) _
  have lift (k : ℕ) : k*(m+1)^1 ≤ k*(m+1)^2 := Nat.mul_le_mul_left _ (by simpa using hlin)
  simp only [saveQueueC,gatherC,seq_time,seq_out]
  refine ⟨?_,save.2⟩
  have h := Nat.add_le_add (cp.1.trans (lift _)) (Nat.add_le_add (app.1.trans ha)
    (Nat.add_le_add (Nat.add_le_add (clr.1.trans (lift _)) g.1) (save.1.trans (lift _))))
  apply h.trans
  rw [length]
  unfold overhead
  ring_nf
  exact le_rfl

/-- On the actual compiler output of the correction pass, the key assembly costs O(n^26)
per call and preserves the O(n^11) bound on every tape. -/
theorem key_assembly_clock_upper (S : ℕ) (hS : 0 < S) :
    let b := address S
    let D t := dimensions b (t+1)
    let v t := out (correctionAppendC (D t) Enum.list)
      (correctionEntry (D t) (t+1) (boxBits b (t+1)) (keyCandidateInput S hS t))
    PolyCost (fun t => time (assembleC (D t)) (v t)) 26 ∧
      PolyCost (fun t => supB (out (assembleC (D t)) (v t))) 11 := by
  intro b D v
  have hu : PolyCost (unitSize b) 1 := ⟨b+16,fun n => by simp [unitSize]⟩
  have hn₀ : PolyCost (fun n => (dimensions b n).N) 2 := ⟨_,ring_size_upper b⟩
  have hk := ((PolyCost.const 1024).mul (hu.pow 2)).succIndex
  have hc : PolyCost (fun t => cols (D t)) 4 := by
    simp only [(columns _).1]
    exact (key_coordinate_upper b).succIndex.add ((PolyCost.const (2^b)).mul hk)
  let m t := supB (v t)+supB (v t)+cols (D t)*((D t).N*(D t).K)
  have hv := (key_correction_clock_upper S hS).2
  have hm : PolyCost m 11 := (hv.add hv).add (hc.mul (hn₀.succIndex.mul hk))
  have preserved (t : ℕ) (r : Fin 64) (hr : r = rB1 ∨ r = rZ) :
      (correctionAppendC (D t) Enum.list).writes r = false := by
    have h := correctionC_frame (D t) r (by rcases hr with rfl|rfl <;> tauto)
    exact (Bool.or_eq_false_iff.mp h).2
  have result t : time (assembleC (D t)) (v t) ≤ (cols (D t)*gatherWeight+5+overhead)*(m t+1)^2 ∧
      fits (out (assembleC (D t)) (v t)) (m t) := by
    apply assembly_clock (D t) _ (List.length_map _) (fun j mem => ?_) (v t) (m t)
      (fun i => (le_supB _ i).trans (by dsimp [m]; omega)) (by
        let entry := correctionEntry (D t) (t+1) (boxBits b (t+1)) (keyCandidateInput S hS t)
        exact (keep _ rB1 (preserved t _ (Or.inl rfl)) entry).le.trans
          (correction_entry_templates (D t) (t+1) (boxBits b (t+1)) (keyCandidateInput S hS t) []).1.le) (by
        exact (keep _ rZ (preserved t _ (Or.inr rfl)) _).le.trans
          (correction_entry_templates (D t) (t+1) (boxBits b (t+1)) (keyCandidateInput S hS t) []).2)
      (Nat.le_add_right ..) (Nat.le_add_left ..)
    obtain ⟨a,_,rfl⟩ := List.mem_map.mp mem
    rw [← (columns (D t)).2]
    apply Nat.le_of_lt
    exact @Enum.index_lt (AssemblySource (D t)) _
      (@instDecidableEqSum _ _ (fun x y => Classical.propDecidable (x = y)) inferInstance)
      (assemblySelection (D t) a)
  exact ⟨((((hc.mul (PolyCost.const gatherWeight)).add (PolyCost.const 5)).add (PolyCost.const overhead)).mul
    ((hm.add (PolyCost.const 1)).pow 2)).mono fun t => (result t).1,
    hm.mono fun t => Tape.Prog.supB_le_of (result t).2⟩

attribute [local irreducible] PolyCost MVM.compile XProg.timeBoundT XProg.lenBoundT correctionAppendC assembleC correctionEntry

/-- Charge the complete correction enumeration and key assembly at the harness
multiplicity of one KeyGen per layer. The input is the submitted correction entry. -/
theorem charged_correction_assembly_upper (S : ℕ) (hS : 0 < S) :
    let b := address S
    let D t := dimensions b (t+1)
    PolyCost (fun t => (t+1)*time (.seq (correctionAppendC (D t) Enum.list) (assembleC (D t)))
      (correctionEntry (D t) (t+1) (boxBits b (t+1)) (keyCandidateInput S hS t))) 62 := by
  intro b D
  simp only [seq_time]
  have a := (key_correction_clock_upper S hS).1
  have bnd := (key_assembly_clock_upper S hS).1
  have h := PolyCost.index.succIndex.mul (a.add bnd)
  exact h.weaken (by norm_num)

end AdvancedEncryption.ExpLUT.LayerFamily
