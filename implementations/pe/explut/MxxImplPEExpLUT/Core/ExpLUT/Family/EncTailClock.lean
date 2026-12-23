import MxxImplPEExpLUT.Core.ExpLUT.Prog.EncInitTime
import SigabaNeoStd.Machines.Prog.FamilyCost

/-! The final ciphertext phase executes once per indexed attribute byte. -/
namespace AdvancedEncryption.ExpLUT.Family
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.Prog
open Prog Prog.EncW

private def attributeLoop {k} (p : Tape.Prog k) (m layers : ℕ) : ℕ :=
  (2*m+3) + (layers*(2*m+3+p.tbC*(m+1)^p.tbD+1)+2)

def tailClock (m layers : ℕ) : ℕ :=
  attributeLoop (map tCb1 cbP) m layers + (attributeLoop cinBody m layers + (Tape.Prog.seq c0P cmP).tbC*(m+1)^(Tape.Prog.seq c0P cmP).tbD)

theorem tail_clock {k} (u : Fin 104 → Fin k) (hu : Function.Injective u)
    {ℓ : Fin k → ℕ} {m layers : ℕ} (h : ∀ i, ℓ i ≤ m) (hc : ℓ (u 35) ≤ layers) :
    timeBoundT (map u tailP) ℓ ≤ tailClock m layers := by
  have h1 := time_forN_noGrow (map u (map tCb1 cbP))
    ((show (map tCb1 cbP).NoGrow from rfl).map u) (u 39) (u 35) h hc
  rw [tbC_map, tbD_map] at h1
  have h1' := Sym.lenBoundT_le_const (map u cinbotP) ((show cinbotP.NoGrow from rfl).map u) h
  have hc' : lenBoundT (map u cinbotP) ℓ (u 35) ≤ layers := by
    rw [lenBoundT_of_preserves _ _ ((preserves_map hu 35 cinbotP).mpr cinbot_preserves_count)]
    exact hc
  have h2 := time_forN_noGrow (map u cinBody) ((show cinBody.NoGrow from rfl).map u)
    (u 39) (u 35) h1' hc'
  rw [tbC_map, tbD_map] at h2
  have h2' := Sym.lenBoundT_le_const (map u cinP) ((show cinP.NoGrow from rfl).map u) h1'
  have h3 := time_noGrow_le (map u (.seq c0P cmP)) ((show (Tape.Prog.seq c0P cmP).NoGrow from rfl).map u) h2'
  rw [tbC_map,tbD_map] at h3
  exact Nat.add_le_add h1 (Nat.add_le_add h2 h3)

set_option maxRecDepth 60000
attribute [local irreducible] PolyCost

/-- The compiled tail clock grows at most linearly in the number of layers at a fixed tape bound. -/
theorem tail_clock_degree {m layers : ℕ → ℕ} {a b : ℕ} (hm : PolyCost m a)
    (hl : PolyCost layers b) : PolyCost (fun n => tailClock (m n) (layers n)) (b + a*8) := by
  have cap : PolyCost (fun n => m n+1) a := by simpa using hm.add (PolyCost.const 1)
  have prim : PolyCost (fun n => 2*m n+3) a := by
    simpa using ((PolyCost.const 2).mul hm).add (PolyCost.const 3)
  have block {k} (p : Tape.Prog k) (hd : p.tbD ≤ 8) :
      PolyCost (fun n => p.tbC*(m n+1)^p.tbD) (a*8) :=
    ((PolyCost.const p.tbC).mul (cap.pow _)).weaken (by simpa using Nat.mul_le_mul_left a hd)
  have hp := prim.weaken (show a ≤ a*8 by omega)
  have lp {k} (p : Tape.Prog k) (hd : p.tbD ≤ 8) :
      PolyCost (fun n => attributeLoop p (m n) (layers n)) (b+a*8) := by
    have step : PolyCost (fun n => 2*m n+3 + p.tbC*(m n+1)^p.tbD + 1) (a*8) := by
      simpa using (hp.add (block p hd)).add (PolyCost.const 1)
    simpa only [attributeLoop,Nat.max_zero,max_eq_right (show a ≤ b+a*8 by omega)] using
      prim.add ((hl.mul step).add (PolyCost.const 2))
  simpa only [tailClock,max_self] using
    (lp (map tCb1 cbP) (by change 6 ≤ 8; decide)).add
      ((lp cinBody (by change 8 ≤ 8; decide)).add
        ((block (.seq c0P cmP) (by change 6 ≤ 8; decide)).weaken
          (show a*8 ≤ b+a*8 by omega)))

end AdvancedEncryption.ExpLUT.Family
