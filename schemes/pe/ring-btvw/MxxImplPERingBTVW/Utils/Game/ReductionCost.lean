import CslibFrontier.Foundations.Data.Nat.PolynomialBound.Closure
import Mathlib.Data.Nat.Size

/-! The state and clock bounds shared by the branching-program PE hybrid reductions. -/

namespace AdvancedEncryption.PE.Generic

open Cslib

/-- The states of the post-processing for `nA` attribute and `nM` message bits. -/
def postStatesG (nA nM : ℕ) : ℕ := 1546 + 288 * (nA + nM)

/-- The glue of the three handlers (besides their components), with the cut `Lc`. -/
def glue3 (nA nM Lc : ℕ) : ℕ := 4479 + 1656 * nA + 984 * nM + 264 * Lc

/-- **The states of the chain**, generic in the codes (`nA`, `nM`) and the parameter word (`pw`). -/
def compStatesG (nA nM pw sP Sz2 Lc t : ℕ) : ℕ :=
  (t + 1) + 2 * sP + 2 * postStatesG nA nM + 4 * 27 * (pw + 3) * (28 + glue3 nA nM Lc + Sz2) +
    3 * (t + 1) + 108

/-- **The explicit bound on the constant**, generic in the codes, with a slope bound `Sl`. -/
def compBoundG (nA nM pw sP tP p R Sz2 Lc Sl t : ℕ) : ℕ :=
  60 * compStatesG nA nM pw sP Sz2 Lc t * 3 ^ (p + R + 30) *
      (5 + 4 * (p + R + 30) + Nat.size (compStatesG nA nM pw sP Sz2 Lc t)) +
    11 * tP + 11 * Sl + 24

theorem compStatesG_mono {nA nM pw sP Sz2 Lc t sP' Sz2' Lc' : ℕ} (h1 : sP ≤ sP') (h2 : Sz2 ≤ Sz2')
    (h3 : Lc ≤ Lc') : compStatesG nA nM pw sP Sz2 Lc t ≤ compStatesG nA nM pw sP' Sz2' Lc' t := by
  unfold compStatesG glue3; gcongr

theorem compBoundG_mono {nA nM pw sP tP p R Sz2 Lc Sl t sP' tP' Sz2' Lc' Sl' : ℕ} (h1 : sP ≤ sP')
    (h2 : tP ≤ tP') (h3 : Sz2 ≤ Sz2') (h4 : Lc ≤ Lc') (h5 : Sl ≤ Sl') :
    compBoundG nA nM pw sP tP p R Sz2 Lc Sl t ≤ compBoundG nA nM pw sP' tP' p R Sz2' Lc' Sl' t := by
  have hS := compStatesG_mono (nA := nA) (nM := nM) (pw := pw) (t := t) h1 h3 h4
  have hz := Nat.size_le_size hS
  unfold compBoundG
  gcongr

@[fun_prop] theorem polynomial_natSize {f : ℕ → ℕ} (hf : PolynomiallyBounded f) :
    PolynomiallyBounded (fun n => Nat.size (f n)) :=
  hf.mono_of_le fun _ => Nat.size_le.mpr Nat.lt_two_pow_self

/-- A fixed tape count and polynomial state, clock, and word-length bounds imply a
polynomial majorant for the composed reduction, including its full transition table. -/
theorem polynomial_compBound {s t sz cut slope clock : ℕ → ℕ} (p R : ℕ)
    (hs : PolynomiallyBounded s) (ht : PolynomiallyBounded t) (hz : PolynomiallyBounded sz)
    (hc : PolynomiallyBounded cut) (hl : PolynomiallyBounded slope) (hcl : PolynomiallyBounded clock) :
    PolynomiallyBounded (fun n => compBoundG 128 1 515 (s n) (t n) p R (sz n) (cut n) (slope n) (clock n)) := by
  simp only [compBoundG, compStatesG, postStatesG, glue3]
  fun_prop

end AdvancedEncryption.PE.Generic
