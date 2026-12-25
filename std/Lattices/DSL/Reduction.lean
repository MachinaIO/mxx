import SigabaNeoDSL
import Cslib.Crypto.Negligible

/-!
# Relative assumptions in `sigaba assumption`

The core forms `decision`, `search` and `alias` state that one game is hard. Some assumptions
(evasive LWE, for example) instead state that hardness transfers between two games: every
adversary against `post` gives an adversary against `pre` with polynomial losses. This module
adds one general form for such assumptions:

```
sigaba assumption X where
  slots
    …
  reduction
    pre := G₁ …
    post := G₂ …
```

Here `G₁ …` and `G₂ …` are families `ℕ → Machine k → AssumptionGame`, indexed by the security
parameter and the adversary. Each game runs the adversary and sends its single output bit.
The block declares `X : AssumptionReduction k`, and `(X …).Holds` states the transfer.

Every other `sigaba assumption` block uses the core elaborator unchanged. A reduction is not
an `AssumptionGame`, so a problem's `assumptions` section rejects it at the type level and
never registers it as an absolute hardness claim at some strength.
-/

namespace SigabaNeo.DSL

open Cslib.Crypto
open scoped NNReal

/-- The distinguishing advantage of a decision game whose instance is one output bit `[b]`. -/
noncomputable def AssumptionGame.bitAdv (D : AssumptionGame) : ℝ :=
  |(D.law true [true]).toReal - (D.law false [true]).toReal|

/-- Two adversary-indexed game families. `post` is the conclusion, `pre` is the premise. -/
structure AssumptionReduction (k : ℕ) where
  pre : ℕ → Machine k → AssumptionGame
  post : ℕ → Machine k → AssumptionGame

/-- A polynomial-loss reduction from `post` to `pre`. Both polynomials are fixed before the
`post` adversary. The negligible error may depend on that adversary. -/
def AssumptionReduction.Holds {k : ℕ} (r : AssumptionReduction k) : Prop :=
  ∃ p₁ p₂ : Polynomial ℕ, (∀ κ, 0 < p₂.eval κ) ∧
    ∀ A_post : ℕ → Machine k, ∃ A_pre : ℕ → Machine k, ∃ ε : ℕ → ℝ≥0,
      Negligible ε ∧ ∀ κ,
        (A_pre κ).time ≤ p₁.eval κ * (A_post κ).time ∧
        (r.pre κ (A_pre κ)).bitAdv ≥ (r.post κ (A_post κ)).bitAdv / ↑(p₂.eval κ : ℕ) - ε κ

namespace Surface

open Lean Elab Command

/-- The relative form of `sigaba assumption`. -/
syntax (name := aReduction) &"reduction"
  ppIndent(ppLine withPosition(&"pre" " := " term) ppLine withPosition(&"post" " := " term))
  : sgb_aform

/-- Handle only the `reduction` form. Every other form falls through to the core elaborator.
`closedBlock` records the block for `#sigaba_show` as the core elaborator does. -/
@[command_elab sgbAssumption] def elabReductionAssumption : CommandElab := fun stx ↦ do
  let f := stx[6]
  unless f.getKind == ``aReduction do throwUnsupportedSyntax
  closedBlock stx do
    let doc? : Option (TSyntax ``Lean.Parser.Command.docComment) := stx[0].getOptional?.map (⟨·⟩)
    let X : Ident := ⟨stx[3]⟩
    let bs ← liftMacroM (settingBinders stx)
    let pre : Term := ⟨f[3]⟩
    let post : Term := ⟨f[6]⟩
    elabCommand (← `(command|
      $[$doc?:docComment]? noncomputable def $X:ident $bs:bracketedBinder* :=
        SigabaNeo.DSL.AssumptionReduction.mk $pre $post))

end Surface

end SigabaNeo.DSL
