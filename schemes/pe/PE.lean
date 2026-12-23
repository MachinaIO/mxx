import SigabaNeoDSL

/-!
# Predicate encryption (weakly attribute-hiding)

Predicate encryption as a Sigaba Neo primitive, written in the definition language
(docs/DSL.md) and independent of any implementation. It follows Section 3.2 of
Brakerski–Tsabary–Vaikuntanathan–Wee, *Private Constrained PRFs (and more) from LWE* (ePrint
2017/795), made concrete in the way of the Sigaba Neo model.

**Slots.** A problem fixes the attribute universe `Attr`, the message space `Msg` and the
predicate class `Pred ⊆ Attr → Bool`. The class supplies both the descriptions passed to
`keyGen` and `dec` and their meaning. A predicate authorizes `x` when `C x = true` (the
paper's `C(x) = 0`).

**Given.** Every algorithm receives `(1^λ, 1^κ, desc)` first, with the security and correctness
parameters both the security parameter `κ` and an empty description of the universe.

**Requirements.**

1. `correctness t`: for every `x`, every `C` authorized for `x` and every `μ` (chosen by the
   adversary), decryption fails with probability at most `1 / t` over the coins of `setup`,
   `keyGen`, `enc`.
2. `attributeHiding t` (Definition 3.3): there is a simulator family such that no adversary tells
   the real challenge `enc(mpk, x, μ)` from the simulated `Sim(mpk)` better than the growth `t`
   allows. The adversary chooses `x` first and gets `mpk`; it may then ask for keys of predicates
   not authorized for `x` (asking for an authorized one makes it inadmissible) and, once, for the
   challenge on a message `μ` of its choice. Its final output is its guess.

The targets `t` of `correctness` and `attributeHiding` are fixed by a problem.

**Cost.** Each submission claims the cost growth of each of the four algorithms (docs/DSL.md, §9).
-/

namespace AdvancedEncryption

open SigabaNeo SigabaNeo.DSL

/-- Predicate encryption. -/
sigaba primitive PredicateEncryption where
  types
    Attr Msg
    Pred ⊆ Attr → Bool

  given (unary κ, unary κ, ([] : Bits))

  algorithms
    setup  ()                               → (mpk : Bits, msk : Bits)  randomized
    enc    (mpk : Bits, x : Attr, μ : Msg)  → (ct : Bits)              randomized
    keyGen (msk : Bits, C : Pred)           → (sk : Bits)              randomized
    dec    (sk : Bits, C : Pred, ct : Bits) → (μ : Msg)

  game DecryptionError :=
    ((x : Attr), (C : Pred), (μ : Msg)) ← receive
    require C x
    (mpk, msk) ← setup
    sk ← keyGen msk C
    ct ← enc mpk x μ
    μ' ← dec sk C ct
    return μ' ≠ μ

  game AttributeHiding (Sim : (mpk : Bits) → (ct : Bits)) (isReal : Bool) :=
    (x : Attr) ← receive
    (mpk, msk) ← setup
    send mpk
    oracle KeyGenO (C : Pred) := require ¬ C x; keyGen msk C
    oracle Challenge (μ : Msg) once := if isReal then enc mpk x μ else Sim mpk

  requirement correctness (t : Growth) := Pr[DecryptionError] ≤ 1 / t
  requirement attributeHiding (t : Growth) := ∃ Sim, DecisionHard (AttributeHiding Sim) at t

end AdvancedEncryption
