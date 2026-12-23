import MxxStd.Examples.PKE
import MxxStd.Examples.RegevPKE.Parameters
import MxxStd.Foundations.RandomOracle

/-!
# A one-bit problem with exponential IND-CPA security

An implementation may use the listed random oracle. Both its public queries and
those of the adversary share the same history. The primitive itself makes no
choice of oracle, parameter schedule or assumption.
-/

namespace SigabaNeo.Examples
open SigabaNeo.DSL SigabaNeo.Foundations RegevPKE

/-- Exact decryption at every index and a squared-advantage target of `2^κ`. -/
sigaba problem BitPKE : PublicKeyEncryption where
  Msg := Bool
  PK SK CT := ?
  implementation := ?
  Correct.δ := 0
  INDCPA.t := growth(2 ^ κ)
  cost KeyGen Enc Dec := ?
  assumptions
    DLWE := Lattices.LWE.Game
      p := parameters κ
      strength growth(2 ^ (32 * κ))
  oracles
    RO := RandomOracle
      ℓ := matrixBits

namespace RegevPKE

noncomputable abbrev problem : Primitive :=
  BitPKE (fun _ ↦ Bits) (fun _ ↦ Bits) (fun _ ↦ Bits)
noncomputable abbrev oracle : Oracle := Oracle.join problem.oracles
abbrev Implementation := ℕ → Impl PublicKeyEncryption.sig 2

def input (κ : ℕ) := bits (unary κ)

noncomputable def premise : Premise BitPKE.registry :=
  BitPKE.premise.DLWE () Subst.identity (BitPKE.strength.DLWE ())

theorem premise_iff :
    premise.Holds ↔ Hard (fun κ ↦ (Lattices.LWE.Game (parameters κ)).problem)
      growth(2 ^ (32 * κ)) := by
  change Hard (fun i ↦ (Lattices.LWE.Game (parameters (Subst.identity.eval i))).problem) (growth(2 ^ (32 * κ))) ↔ _
  simp

end RegevPKE
end SigabaNeo.Examples
