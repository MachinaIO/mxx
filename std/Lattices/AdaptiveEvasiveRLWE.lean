import Lattices.AdaptiveEvasiveRLWE.Parameters
import Lattices.DSL.Reduction
import CslibFrontier.Probability.Product

/-!
# Adaptive private-coin evasive RLWE

Diamond iO², draft of November 10, 2026, §3.3, Assumption 3 and Figure 4 (pp. 15–16).
For a fixed stateful PPT sampler, `(AdaptiveEvasiveRLWE p trap samp).Holds` relates the
advantages in two ordinary Sigaba decision games, `AdaptiveEvasiveRLWE.Pre` and
`AdaptiveEvasiveRLWE.Post`, through the `reduction` form of `Lattices.DSL.Reduction`.
The postcondition adversary sees the entire integer preimage before choosing any index.
Only the precondition oracle returns an encoding of the target.

Use `#sigaba_show` on the assumption or either game to inspect it. As in Sigaba, adversaries are families of
machines indexed by `κ`.
Here `Time` measures their clocks, excluding description length and the challenger's work.
Only the sampler and trapdoor algorithms are required to be PPT.
-/

namespace SigabaNeo.Lattices

open Cslib Cslib.Crypto Cslib.Probability SigabaNeo.DSL
open scoped NNReal Matrix

namespace AdaptiveEvasiveRLWE

/-! ## Figure 4, the two oracles -/

/-- The sampler's private state and the challenger's separate record of queried indices. -/
structure QueryState where
  st : Bits
  seen : Finset Bits := ∅

/-- On a repeat, return `⊥` before invoking the sampler. Both worlds update the private state
on every fresh index, even when the secret will be discarded. -/
noncomputable def onFresh {p : Params} {α : Type} (step : Step p)
    (answer : Secret p → Bits → PMF α) (j : Bits) : StateT QueryState PMF (Option α) :=
  fun state ↦ do
    if j ∈ state.seen then return (none, state)
    let (s, aux, st') ← step state.st j
    let reply ← answer s aux
    return (some reply, ⟨st', insert j state.seen⟩)

/-- `b = 0` gives `s M + e` with independent error polynomials from `χ`, reduced modulo `q`.
`b = 1` gives a fresh uniform row. -/
noncomputable def challenge {p : Params} {m : ℕ} (b : Bool) (s : Secret p) (M : Mat p m) :
    PMF (Row p m) :=
  if b then PMF.uniformOfFintype _
  else do
    let e ← PMF.pi fun _ : Fin m ↦ p.χ.map (modQ p)
    return s ᵥ* M + e

/-- `Oᵖʳᵉ_b(j)`. The two encodings share one secret and have independent randomness. -/
noncomputable def preOracle {p : Params} (step : Step p) (B : Public p) (P : Target p)
    (b : Bool) (j : Bits) :
    StateT QueryState PMF (Option (Bits × Row p p.mB × Row p p.m')) :=
  onFresh step (fun s aux ↦ do
    let cB ← challenge b s B
    let cP ← challenge b s P
    return (aux, cB, cP)) j

/-- `Oᵖᵒˢᵗ_b(j)`. Neither the target nor its preimage is an input to this handler. -/
noncomputable def postOracle {p : Params} (step : Step p) (B : Public p) (b : Bool) (j : Bits) :
    StateT QueryState PMF (Option (Bits × Row p p.mB)) :=
  onFresh step (fun s aux ↦ do
    let cB ← challenge b s B
    return (aux, cB)) j

/-- One machine run with a single adaptive query tape. Its raw query word is `j ∈ {0,1}*`.
Only the encoded public input and replies reach the machine. As in `Machine.acceptProb`, the
output word `[true]` means one. -/
noncomputable def play {ι α : Type} [HasBits ι] [HasBits α] (A : Machine 1) (input : ι)
    (st : Bits) (oracle : Bits → StateT QueryState PMF (Option α)) : PMF Bool :=
  let handler := fun (q : Fin 1 × Bits) (state : QueryState) ↦
    (oracle q.2 state).map fun (reply, next) ↦ (bits reply, next)
  (A.runWith handler (bits input) { st }).map fun result ↦ decide (result.1 = [true])

/-! ## Figure 4, the two experiments

The world bit `b` follows the draft: `b = 0` is real and `b = 1` is uniform. -/

/-- `Expᵖʳᵉ_b`: the adversary gets `(B, P, aux₀)` and the oracle `Oᵖʳᵉ_b`. -/
noncomputable def preExp (p : ℕ → Params) (trap : Trapdoors p) (samp : Sampler p) (κ : ℕ)
    (A : Machine 1) (b : Bool) : PMF Bool := do
  let (B, _) ← trap.trapGen κ
  let (P, aux₀, st) ← samp.samp₀ κ
  play A (B, P, aux₀) st (preOracle (samp.samp₁ κ) B P b)

/-- `Expᵖᵒˢᵗ_b`: the adversary gets `(B, P, aux₀, K)` with `BK = P` and the oracle `Oᵖᵒˢᵗ_b`. -/
noncomputable def postExp (p : ℕ → Params) (trap : Trapdoors p) (samp : Sampler p) (κ : ℕ)
    (A : Machine 1) (b : Bool) : PMF Bool := do
  let (B, td) ← trap.trapGen κ
  let (P, aux₀, st) ← samp.samp₀ κ
  let K ← trap.inv κ td P
  play A (B, P, aux₀, K) st (postOracle (samp.samp₁ κ) B b)

end AdaptiveEvasiveRLWE

/-! ## Assumption 3 -/

open AdaptiveEvasiveRLWE in
/-- The precondition game of Assumption 3 at index `index` against the machine `A`. Sigaba's
`real = true` is the draft's `b = 0`. -/
sigaba assumption AdaptiveEvasiveRLWE.Pre where
  slots
    p : ℕ → Params
    trap : Trapdoors p
    samp : Sampler p
    index : ℕ
    A : Machine 1
  decision (real : Bool) :=
    out ← preExp p trap samp index A (!real)
    send out

open AdaptiveEvasiveRLWE in
/-- The postcondition game of Assumption 3 at index `index` against the machine `A`. -/
sigaba assumption AdaptiveEvasiveRLWE.Post where
  slots
    p : ℕ → Params
    trap : Trapdoors p
    samp : Sampler p
    index : ℕ
    A : Machine 1
  decision (real : Bool) :=
    out ← postExp p trap samp index A (!real)
    send out

open AdaptiveEvasiveRLWE in
/-- Adaptive private-coin evasive RLWE for `samp`: every postcondition adversary yields a
precondition adversary with polynomial time and advantage losses. -/
sigaba assumption AdaptiveEvasiveRLWE where
  slots
    p : ℕ → Params
    trap : Trapdoors p
    samp : Sampler p
  reduction
    pre := AdaptiveEvasiveRLWE.Pre p trap samp
    post := AdaptiveEvasiveRLWE.Post p trap samp

namespace AdaptiveEvasiveRLWE

/-! ## Advantages in the draft's form -/

private theorem bitAdv_game (exp : Bool → PMF Bool) (D : AssumptionGame)
    (h : ∀ real, D.law real = (exp (!real)).map fun out ↦ [out]) :
    D.bitAdv = |(exp false true).toReal - (exp true true).toReal| := by
  have hm (d : PMF Bool) : d.map (fun out ↦ [out]) [true] = d true := by
    simp [PMF.map_apply, tsum_fintype]
  simp [AssumptionGame.bitAdv, h, hm]

/-- The precondition advantage is `|Pr[Expᵖʳᵉ_0 = 1] − Pr[Expᵖʳᵉ_1 = 1]|`. -/
theorem bitAdv_pre (p : ℕ → Params) (trap : Trapdoors p) (samp : Sampler p) (κ : ℕ)
    (A : Machine 1) :
    (Pre p trap samp κ A).bitAdv =
      |(preExp p trap samp κ A false true).toReal - (preExp p trap samp κ A true true).toReal| :=
  bitAdv_game _ _ fun real ↦ by
    simp [Pre, AssumptionGame.law, Prog.instanceLaw, PMF.map_bind,
      PMF.pure_map, HasBits.bits]
    rfl

/-- The postcondition advantage is `|Pr[Expᵖᵒˢᵗ_0 = 1] − Pr[Expᵖᵒˢᵗ_1 = 1]|`. -/
theorem bitAdv_post (p : ℕ → Params) (trap : Trapdoors p) (samp : Sampler p) (κ : ℕ)
    (A : Machine 1) :
    (Post p trap samp κ A).bitAdv =
      |(postExp p trap samp κ A false true).toReal -
        (postExp p trap samp κ A true true).toReal| :=
  bitAdv_game _ _ fun real ↦ by
    simp [Post, AssumptionGame.law, Prog.instanceLaw, PMF.map_bind,
      PMF.pure_map, HasBits.bits]
    rfl

/-! ## Oracle laws -/

/-- A repeated index has exactly one possible outcome, with the private state unchanged. -/
@[simp] theorem onFresh_repeat {p : Params} {α : Type} (step : Step p)
    (answer : Secret p → Bits → PMF α) {j : Bits} {state : QueryState} (h : j ∈ state.seen) :
    onFresh step answer j state = PMF.pure (none, state) := by
  simp [onFresh, h]

/-- A fresh query keeps the updated sampler state and records the index in either world. -/
theorem onFresh_new {p : Params} {α : Type} (step : Step p)
    (answer : Secret p → Bits → PMF α) {j : Bits} {state : QueryState} (h : j ∉ state.seen) :
    onFresh step answer j state = (step state.st j).bind fun (s, aux, st') ↦
      (answer s aux).map fun reply ↦ (some reply, ⟨st', insert j state.seen⟩) := by
  simp [onFresh, h]
  rfl

/-- At the same index and state, dropping only `cP` from the precondition reply gives
the postcondition reply and next-state law. This includes repeat queries and both bits. -/
theorem preOracle_drop_target {p : Params} (step : Step p) (B : Public p) (P : Target p)
    (b : Bool) (j : Bits) (state : QueryState) :
    (preOracle step B P b j state).map
      (fun (out, next) ↦ (out.map (fun (aux, cB, _) ↦ (aux, cB)), next)) =
      postOracle step B b j state := by
  by_cases h : j ∈ state.seen
  · simp [preOracle, postOracle, onFresh_repeat, h, PMF.pure_map]
  · simp only [preOracle, postOracle, onFresh_new _ _ h, Bind.bind, Pure.pure, PMF.map_bind,
      PMF.pure_map, Option.map_some, PMF.bind_const]

end AdaptiveEvasiveRLWE
end SigabaNeo.Lattices
