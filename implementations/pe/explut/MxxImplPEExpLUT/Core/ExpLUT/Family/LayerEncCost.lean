import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerSamplerCost
import SigabaNeoStd.Machines.Prog.AbsBound
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerEnc
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeySize

/-! Clock lower bound from constructing the public input normalization template. -/
namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Tape PE.BranchingProgram Prog

private theorem literal_clock {k : ℕ} (i : Fin k) (w : List Bool) (l : Fin k → ℕ) :
    w.length^2 ≤ Tape.Prog.timeBoundT (Tape.Prog.putW i w) l := by
  induction w with
  | nil => simp
  | cons a w ih =>
    change (w.length+1)^2 ≤ Tape.Prog.timeBoundT (Tape.Prog.putW i w) l +
      (2*(supB (Tape.Prog.lenBoundT (Tape.Prog.putW i w) l) + _) + 3)
    have h := le_supB (Tape.Prog.lenBoundT (Tape.Prog.putW i w) l) i
    rw [Tape.Prog.lenBoundT_putW, Function.update_self] at h
    rw [Tape.Prog.lenBoundT_putW]
    nlinarith

private theorem normalization_clock (D : Dims) (t : ℕ) (l : Fin 326 → ℕ) :
    (EncW.Layer.publicLength D t)^2 ≤ Tape.Prog.timeBoundT (EncW.Layer.normalizeInputsP D t) l := by
  unfold EncW.Layer.normalizeInputsP
  apply le_trans _ (Nat.le_add_left ..)
  apply le_trans _ (Nat.le_add_right ..)
  unfold EncW.trimP
  apply le_trans _ (Nat.le_add_right ..)
  simpa only [List.length_replicate] using literal_clock (323 : Fin 326)
    (List.replicate (EncW.Layer.publicLength D t) false) _

theorem coinLength_le_public (D : Dims) (t : ℕ) :
    EncW.Layer.coinLength D t ≤ publicBits D (t+1) := by
  have sum (α β : Type) [Encode.Enum α] [Encode.Enum β] :
      (Encode.Enum.list (α := α ⊕ β)).length =
        (Encode.Enum.list (α := α)).length + (Encode.Enum.list (α := β)).length := by
    change ((Encode.Enum.list (α := α)).map Sum.inl ++ (Encode.Enum.list (α := β)).map Sum.inr).length = _
    simp
  simp only [EncW.Layer.coinLength, EncW.fixedSize, publicBits, BCol, Wb, Jh, Col, Dig,
    sum, Encode.Enum.length_prod, len_fin]
  ring_nf
  omega

private theorem normalize_count (D : Dims) (t : ℕ) :
    let p := EncW.Layer.normalizeInputsP D t
    p.LoopFree ∧ p.pcount = EncW.Layer.coinLength D t + EncW.Layer.publicLength D t +
      EncW.inputScratch.length + 9 := by
  have erase (l : List (Fin 326)) : (EncW.eraseP l).LoopFree ∧
      (EncW.eraseP l).pcount = l.length + 1 := by
    induction l with
    | nil => exact ⟨trivial, rfl⟩
    | cons i l ih =>
      exact ⟨⟨trivial, ih.1⟩, by change 1 + (EncW.eraseP l).pcount = _; rw [ih.2]; simp; omega⟩
  dsimp only
  refine ⟨⟨⟨Tape.Prog.loopFree_putW _ _, trivial, trivial, trivial⟩,
    ⟨Tape.Prog.loopFree_putW _ _, trivial, trivial, trivial⟩, (erase _).1⟩, ?_⟩
  simp only [EncW.Layer.normalizeInputsP, EncW.trimP, Tape.Prog.pcount,
    Tape.Prog.pcount_putW, List.length_replicate, (erase _).2, Tape.Prog.cp, Tape.Prog.clr]
  omega

/-- A bound for the normalization stage on the tape lengths supplied by its caller. -/
theorem normalization_clock_upper (D : Dims) (t M : ℕ) (l : Fin 326 → ℕ)
    (fit : ∀ i, l i ≤ M) :
    let c := 2*publicBits D (t+1) + 8*(t+1) + EncW.inputScratch.length + 10
    Tape.Prog.timeBoundT (EncW.Layer.normalizeInputsP D t) l ≤ c*(2*(M+c)+5) := by
  dsimp only
  have h := Tape.Prog.timeBoundT_le_pcount _ (normalize_count D t).1 l fit
  have hc := (normalize_count D t).2
  have coin := coinLength_le_public D t
  rw [EncW.Layer.publicLength, public_size] at hc
  apply h.trans
  gcongr <;> omega

theorem enc_clock_normalization_lower (S : ℕ) (hS : 0 < S) (t : ℕ) :
    (t+1)^22 ≤ (encMachine S hS t).time := by
  let n := t+1
  let D := dimensions (address S) n
  have hlen : n^11 ≤ EncW.Layer.publicLength D t :=
    (public_lower (address S) n).trans ((public_size D n).ge.trans (Nat.le_add_right ..))
  apply le_trans (show n^22 ≤ (EncW.Layer.publicLength D t)^2 by
    simpa only [←pow_mul] using Nat.pow_le_pow_left hlen 2)
  apply le_trans _ (Nat.le_add_right ..)
  apply le_trans _ (Nat.le_add_left ..)
  unfold EncW.Layer.encProgram
  apply le_trans _ (Nat.le_add_right ..)
  unfold EncW.Layer.encryptionP
  apply le_trans _ (Nat.le_add_left ..)
  apply le_trans _ (Nat.le_add_left ..)
  exact (normalization_clock D t _).trans (Nat.le_add_right ..)

theorem enc_charged_normalization_lower (S : ℕ) (hS : 0 < S) (t : ℕ) :
    (t+1)^23 ≤ (t+1)*(encMachine S hS t).time + (encMachine S hS t).descLen := by
  rw [show 23 = 22+1 by decide, pow_succ, Nat.mul_comm]
  exact (Nat.mul_le_mul_left _ (enc_clock_normalization_lower S hS t)).trans (Nat.le_add_right ..)

/-- The actual states of the per-tape clock on entry to stream relocation and normalization. -/
noncomputable def relocationInput (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  (preparation S t).lenBoundT (loaded S hS t)

noncomputable def normalizationInput (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  Tape.Prog.lenBoundT EncW.relocateP (relocationInput S hS t)

/-- Parsing, all coin samplers, stream relocation, and normalization in execution order. -/
noncomputable def frontClock (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  (preparation S t).timeBoundT (loaded S hS t) +
    (Tape.Prog.timeBoundT EncW.relocateP (relocationInput S hS t) +
      Tape.Prog.timeBoundT (EncW.Layer.normalizeInputsP (dimensions (address S) (t+1)) t)
        (normalizationInput S hS t))

private theorem normTemplate_degree (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => 2*publicBits (dimensions (address S) (t+1)) (t+1) + 8*(t+1) +
      EncW.inputScratch.length + 10) 11 := by
  apply ((encryptionInput_degree S hS).add (PolyCost.const (EncW.inputScratch.length+10))).mono
  intro t
  rw [encryptionInputBits_eq]
  omega

theorem front_degree (S : ℕ) (hS : 0 < S) : PolyCost (frontClock S hS) 22 := by
  let W := work S hS
  let c t := 2*publicBits (dimensions (address S) (t+1)) (t+1) + 8*(t+1) +
    EncW.inputScratch.length + 10
  have hc : PolyCost c 11 := normTemplate_degree S hS
  have hw : PolyCost W 11 := work_degree S hS
  have reloc : PolyCost (fun t => Tape.Prog.timeBoundT EncW.relocateP (relocationInput S hS t)) 11 := by
    apply ((PolyCost.const 4).mul (((PolyCost.const 2).mul (hw.add (PolyCost.const 4))).add (PolyCost.const 5))).mono
    intro t
    exact Tape.Prog.timeBoundT_le_pcount _ (show EncW.relocateP.LoopFree from ⟨trivial,trivial,trivial,trivial⟩)
      _ (prepare_bounds S hS t).2
  have norm := hc.mul (((PolyCost.const 2).mul (hw.add hc)).add (PolyCost.const 5))
  apply (preparation_clock_degree S hS).add (reloc.add (norm.mono ?_))
  intro t
  apply normalization_clock_upper
  exact Sym.lenBoundT_le_const _ (show EncW.relocateP.NoGrow by rfl) (prepare_bounds S hS t).2

theorem front_clock_lower (S : ℕ) (hS : 0 < S) (t : ℕ) : (t+1)^22 ≤ frontClock S hS t := by
  let n := t+1
  let D := dimensions (address S) n
  have hlen : n^11 ≤ EncW.Layer.publicLength D t :=
    (public_lower (address S) n).trans ((public_size D n).ge.trans (Nat.le_add_right ..))
  have h : n^22 ≤ (EncW.Layer.publicLength D t)^2 := by
    simpa only [←pow_mul] using Nat.pow_le_pow_left hlen 2
  exact (h.trans (normalization_clock D t _)).trans ((Nat.le_add_left ..).trans (Nat.le_add_left ..))

theorem front_clock_tight (S : ℕ) (hS : 0 < S) :
    TightCost (frontClock S hS) (.polynomial 22 (by decide)) := by
  apply TightCost.of_polynomial _ ((front_degree S hS).costLe (by decide)) 1
  exact Filter.Eventually.of_forall fun t => by
    rw [one_mul]
    have h := (Nat.pow_le_pow_left (Nat.le_succ t) 22).trans (front_clock_lower S hS t)
    convert (show (t:ℝ)^22 ≤ (frontClock S hS t : ℝ) by exact_mod_cast h) using 1
    norm_num

/-- The deterministic core receives exactly the two declared input capacities. -/
theorem core_input (D : Dims) (t : ℕ) (l : Fin 326 → ℕ) (i : Fin 326) :
    Tape.Prog.lenBoundT (EncW.Layer.normalizeInputsP D t) l i =
      if i = 321 then EncW.Layer.coinLength D t else if i = 322 then EncW.Layer.publicLength D t else 0 := by
  simp only [EncW.Layer.normalizeInputsP, Tape.Prog.lenBoundT,
    EncW.lenBoundT_eraseP, EncW.lenBoundT_trimP, Function.update_apply]
  by_cases a : i = 321 <;> by_cases b : i = 322 <;> simp_all [EncW.inputScratch]

private theorem split_clock {k : ℕ} (p : XProg k) (r n c : Tape.Prog k) (q : XProg k) (l : Fin k → ℕ) :
    let a := p.lenBoundT l
    let b := r.lenBoundT a
    let e := n.lenBoundT b
    (XProg.seq (.seq p (.prog (.seq r (.seq n c)))) q).timeBoundT l =
      (p.timeBoundT l + (r.timeBoundT a + n.timeBoundT b)) + c.timeBoundT e +
        q.timeBoundT (c.lenBoundT e) := by
  simp only [XProg.timeBoundT_seq,XProg.timeBoundT_prog,XProg.lenBoundT,Tape.Prog.timeBoundT,
    Tape.Prog.lenBoundT,Nat.add_assoc]

set_option maxRecDepth 20000 in
/-- Split the compiled program's clock at the deterministic encryption core and at framing. -/
theorem encryption_clock_split (S : ℕ) (hS : 0 < S) (t : ℕ) :
    let D := dimensions (address S) (t+1)
    let program := EncW.Layer.encProgram D t S 16 6 (floodBits (address S) (t+1))
    let core := EncW.Layer.cleanCoreP D t S
    let entry := Tape.Prog.lenBoundT (EncW.Layer.normalizeInputsP D t) (normalizationInput S hS t)
    program.timeBoundT (loaded S hS t) = frontClock S hS t + core.timeBoundT entry +
      EncW.frameCiphertextP.timeBoundT (core.lenBoundT entry) :=
  split_clock (preparation S t) EncW.relocateP (EncW.Layer.normalizeInputsP (dimensions (address S) (t+1)) t)
    (EncW.Layer.cleanCoreP (dimensions (address S) (t+1)) t S) EncW.frameCiphertextP (loaded S hS t)

end AdvancedEncryption.ExpLUT.LayerFamily
