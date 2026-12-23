import SigabaNeoDSL

/-!
# Single-program ideal obfuscation in an idealized model

Jain, Lin, Luo and Wichs, *The Pseudorandom Oracle Model and Ideal Obfuscation*,
Definitions 6–7.

The primitive is independent of any specific idealized model (such as the random oracle
or pseudorandom oracle model). A problem instantiates it with any mediated oracle
(`advDirect := fun _ ↦ false`), which preserves `isPublic` for honest algorithms and
the real-world `Query` handler while preventing direct adversary bypass.
-/

namespace SigabaNeo.Foundations

open SigabaNeo.DSL

/-- Obfuscate one program and evaluate its obfuscation in an arbitrary idealized model. -/
sigaba primitive IdealObfuscation where
  types
    Input Output ObfProg
    Programs ⊆ Input → Output
  given (unary κ, unary (bitWidth Input), unary (bitWidth Output))
  algorithms
    Obf (P : Programs) → (c : ObfProg) randomized
    Eval (c : ObfProg, x : Input) → (y : Output)

  def blackBox (P : Programs) :=
    ({ ops := 1, answer := fun _ q ↦ PMF.pure (match fromBits q.2 with
      | some x => bits (P x)
      | none => []) } : Ext)

  game EvaluationError :=
    ((P : Programs), (x : Input)) ← receive
    c ← Obf P
    y ← Eval c x
    return y ≠ P x

  game RealOrIdeal
      (S₁ : (st : Bits, op : ℕ, q : Bits) → (ans : Bits, next : Bits))
      (S₂ : (st : Bits, size : Unary) → (c : ObfProg, next : Bits))
      (S₃ : (st : Bits, op : ℕ, q : Bits) → (ans : Bits, next : Bits))
      (real : Bool) :=
    var st : Bits := []
    var submitted : Option Programs := none
    oracle Query (op : ℕ, q : Bits) :=
      if sgbO.isPublicOp op then
        if real then (Call.publicOracle op q : Call Bits)
        else match submitted with
          | none =>
            (ans, next) ← Call.withOracle {} (S₁ st op q);
            st := next;
            ans
          | some P =>
            (ans, next) ← Call.withOracle (blackBox P) (S₃ st op q);
            st := next;
            ans
      else ([] : Bits)
    oracle Challenge (P : Programs) once :=
      submitted := some P;
      if real then Obf P
      else (c, next) ← Call.withOracle (blackBox P) (S₂ st (unary (bits P).length));
        st := next; c

  -- Mediated oracle: at least one channel (for the simulator's black-box slot) and no
  -- direct adversary channels that would bypass `Query`.
  requirement Model := 1 ≤ sgbO.ops ∧ ∀ i, sgbO.advDirect i = false
  requirement Correct (δ : ℕ → ℝ) := Pr[EvaluationError] ≤ δ κ
  requirement IdealSecure (t s : Growth) :=
    ∃ S₁ within s, ∃ S₂ within s, ∃ S₃ within s, DecisionHard (RealOrIdeal S₁ S₂ S₃) at t

end SigabaNeo.Foundations
