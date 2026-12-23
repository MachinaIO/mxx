import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyPrefixClock
import MxxImplPEExpLUT.Core.ExpLUT.Prog.KeyGadget
import SigabaNeoStd.Machines.Prog.BoundedDegreeLoop

namespace AdvancedEncryption.ExpLUT.LayerFamily.WordClock
open SigabaNeo SigabaNeo.Tape Tape.MVM Tape.Prog Tape.Prog.PackedDegree AdvancedEncryption.ExpLUT.Prog

private def rank : ℕ → ℕ
  | 35 | 36 => 2
  | 37 | 38 | 104 => 4
  | _ => 11
private def layout := (List.range 105).foldr (fun j s => (2^(rank j+1)-1)+(s <<< 16)) 0
private abbrev G (s : ℕ) (i : Fin 105) := grade 11 s i.val
abbrev Widths (v : ℕ → Fin 105 → ℕ) := FitsDegrees (G layout) v
private abbrev With (s : ℕ) (i : Fin 64) (mask : ℕ) := write s (tR i).val mask
private abbrev Phase (s : ℕ) (d : ℕ) (p : Code) := DegreePhase (G s) d (compile p).flat
private theorem fixed {s d p} (ok : closed 11 5 s d (compile p).flat = true) : Phase s d p :=
  DegreePhase.of_closed ok

theorem widths_of_dimensions {l : ℕ → Fin 105 → ℕ} (b : ℕ)
    (space : PolyCost (fun t => supB (l t)) 11)
    (N : PolyCost (fun t => (dimensions b (t+1)).N) 2)
    (K : PolyCost (fun t => (dimensions b (t+1)).K) 2)
    (shape : ∀ t j, 35 ≤ j.val → j.val ≤ 38 → l t j =
      let d := dimensions b (t+1); (MVM.enc d.N d.K (fun _ => []) j).length)
    (z : ∀ t, l t (tR rZ) ≤ (dimensions b (t+1)).N*(dimensions b (t+1)).K) : Widths l := by
  intro i
  have unpack : ∀ j : Fin 105, G layout j = rank j.val := by decide +kernel
  rw [unpack]
  unfold rank
  split
  all_goals first
    | exact space.mono fun t => le_supB _ _
    | have e : i = (35 : Fin 105) := Fin.ext (by assumption)
      subst i; exact K.mono fun t => by rw [shape t 35 (by decide) (by decide)]; simp [MVM.enc,MVM.encX]
    | have e : i = (36 : Fin 105) := Fin.ext (by assumption)
      subst i; exact N.mono fun t => by rw [shape t 36 (by decide) (by decide)]; simp [MVM.enc,MVM.encX]
    | have e : i = (37 : Fin 105) := Fin.ext (by assumption)
      subst i; exact (N.mul K).mono fun t => by rw [shape t 37 (by decide) (by decide)]; simp [MVM.enc,MVM.encX]
    | have e : i = (38 : Fin 105) := Fin.ext (by assumption)
      subst i; exact (N.mul K).mono fun t => by rw [shape t 38 (by decide) (by decide)]; simp [MVM.enc,MVM.encX]
    | have e : i = tR rZ := Fin.ext (by assumption)
      subst i; exact (N.mul K).mono z

theorem after {l : ℕ → Fin 105 → ℕ} (p : ℕ → Code) (init : Widths l)
    (space : PolyCost (fun t => supB ((compile (p t)).lenBoundT (l t))) 11)
    (zero : ∀ t, (p t).writes rZ = false) : Widths (fun t => (compile (p t)).lenBoundT (l t)) := by
  intro j
  have types : ∀ i : Fin 105, G layout i = 11 ∨ (35 ≤ i.val ∧ i.val ≤ 38) ∨ i = tR rZ := by decide +kernel
  rcases types j with h|⟨lo,hi⟩|e
  · rw [h]; exact space.mono fun t => le_supB _ _
  · exact (init j).mono fun t => (XProg.lenBoundT_of_preserves _ _
      (compile_preserves_template lo hi (p t)) _).le
  · subst j; exact (init _).mono fun t => (XProg.lenBoundT_of_preserves _ _
      (preserves_compile _ _ (zero t)) _).le

private theorem append {s d : ℕ} (x y : Fin 64) (ne : x ≠ y) (dest : G s (tR y) ≤ G s (tR x))
    (tmp : G s (tR y) ≤ G s 39) (charge : G s (tR y) + 11 ≤ d) : Phase s d (.app x y) := by
  have eq : (compile (.app x y)).flat = appT (tR x) (tR y) 39 40 := by
    rw [MVM.compile,dite_eq_right ne]
    change map _ (appT _ _ _ _) = _
    rw [map_appT]; rfl
  unfold Phase
  rw [eq]
  have diff (j : Fin 64) : tR j ≠ 39 ∧ tR j ≠ 40 := by
    constructor <;> intro e <;> have v := congrArg Fin.val e <;> simp [tR] at v <;> omega
  exact DegreePhase.append (diff x).1 (diff x).2 (by decide) (diff y).1 (diff y).2 dest tmp
    (fun _ => min_le_left ..) charge

private def autLayout := With layout rQk 7
private def dotLayout := With (With layout rQc 31) 12 31

set_option maxRecDepth 120000
set_option maxHeartbeats 600000
attribute [local irreducible] PolyCost

theorem signedDot {l} (hl : Widths l) (pos : PolyCost (fun t => l t (tR rQc)) 4)
    (neg : PolyCost (fun t => l t (tR 12)) 4) :
    PolyCost (fun t => (compile signedDotC).timeBoundT (l t)) 26 := by
  have fit := FitsDegrees.write (m := 11) (v := 31) (tR rQc) (by decide) hl pos
  have fit' := FitsDegrees.write (m := 11) (v := 31) (tR 12) (by decide) fit neg
  have p : Phase dotLayout 26 signedDotC := fixed (by decide +kernel)
  exact (p _ fit').1.mono fun t => XProg.timeBoundT_le_flat ..

private def autWord := With autLayout rQy 31
private abbrev autHead := Code.seq (.cp rQx rZ) (.seq (.mvR rQx rQa) (.op .aut rQy rQx rQk))

private theorem queueBody : Phase autLayout 19 autQBody := by
  intro l hl
  have h := degree_transition (m := 11) (fuel := 5) (s := autLayout) (v := autWord)
    (p := (compile autHead).flat) (d := 19) (by decide +kernel) hl
  have a : Phase autWord 19 (.app rQa rQy) :=
    append _ _ (by decide) (by decide +kernel) (by decide +kernel) (by decide +kernel)
  obtain ⟨cost,space⟩ := a _ h.2
  have widen : ∀ j : Fin 105, G autWord j ≤ G autLayout j := by decide +kernel
  have tSeq (p q : Code) (v : Fin 105 → ℕ) : (compile (.seq p q)).flat.timeBoundT v =
      (compile p).flat.timeBoundT v + (compile q).flat.timeBoundT ((compile p).flat.lenBoundT v) := rfl
  constructor
  · apply (h.1.add cost).mono
    intro t
    simp only [autQBody,autHead,tSeq,Nat.add_assoc]
    exact le_rfl
  · exact fun j => (space j).weaken (widen j)

private theorem loopClock (p : Code) (r : Fin 64) {s a d} {l : ℕ → Fin 105 → ℕ}
    (count : PolyCost (fun t => l t (tR r)) a)
    (out : FitsDegrees (G s) (fun t => (compile (.rep r p)).lenBoundT (l t)))
    (hd : 11 ≤ d) (phase : Phase s d p) :
    PolyCost (fun t => (compile (.rep r p)).timeBoundT (l t)) (a+d) := by
  have flat : FitsDegrees (G s) (fun t => (Tape.Prog.loop (tR r) (compile p).flat).lenBoundT (l t)) := by
    change FitsDegrees _ (fun t => (compile (.rep r p)).flat.lenBoundT (l t))
    simpa only [XProg.lenBoundT_flat] using out
  exact (loop_clock_of_output _ _ count flat (fun _ => (min_le_left ..).trans hd)
    (fun v hv => (phase v hv).1)).mono fun t => XProg.timeBoundT_le_flat ..

theorem autQueue {l : ℕ → Fin 105 → ℕ} {a : ℕ} (hl : Widths l)
    (count : PolyCost (fun t => l t (tR rQc)) a) (exponent : PolyCost (fun t => l t (tR rQk)) 2)
    (space : PolyCost (fun t => supB ((compile autQC).lenBoundT (l t))) 11) :
    PolyCost (fun t => (compile autQC).timeBoundT (l t)) (a+19) := by
  have out := after (fun _ => autQC) hl space (fun _ => by decide)
  have keep : PolyCost (fun t => (compile autQC).lenBoundT (l t) (tR rQk)) 2 := exponent.mono
    fun t => (XProg.lenBoundT_of_preserves _ _ (preserves_compile autQC rQk (by decide)) _).le
  exact loopClock autQBody rQc count (FitsDegrees.write (v := 7) (tR rQk) (by decide) out keep)
    (by decide) queueBody

/-- The counter's degree adds to the cost of one multiply-accumulate on two ring words. -/
theorem innerProduct {l : ℕ → Fin 105 → ℕ} {a : ℕ} (hl : Widths l)
    (count : PolyCost (fun t => l t (tR rQc)) a)
    (space : PolyCost (fun t => supB ((compile ipC).lenBoundT (l t))) 11) :
    PolyCost (fun t => (compile ipC).timeBoundT (l t)) (a+19) :=
  loopClock ipBody rQc count (after _ hl space (fun _ => by decide)) (by decide : 11 ≤ 19)
    (fixed (s := layout) (d := 19) (p := ipBody) (by decide +kernel))

theorem powers {l : ℕ → Fin 105 → ℕ} (hl : Widths l) (count : PolyCost (fun t => l t (tR 2)) 2)
    (space : PolyCost (fun t => supB ((compile (.rep 2 powersBody)).lenBoundT (l t))) 11) :
    PolyCost (fun t => (compile (.rep 2 powersBody)).timeBoundT (l t)) 24 := by
  have body : Phase layout 22 powersBody := (append 4 7 (by decide) (by decide +kernel) (by decide +kernel) (by decide +kernel)).seq
    (fixed (s := layout) (d := 22) (p := .op .add 7 7 7) (by decide +kernel))
  exact loopClock powersBody 2 count (after _ hl space (fun _ => by decide)) (by decide) body

end AdvancedEncryption.ExpLUT.LayerFamily.WordClock
