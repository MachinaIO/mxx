import SigabaNeoDSL

/-!
# Predicate encryption (weakly attribute-hiding)

Predicate encryption as a Sigaba Neo primitive, written in the definition language
(docs/DSL.md) and independent of any implementation. It follows Section 3.2 of
Brakerski–Tsabary–Vaikuntanathan–Wee, *Private Constrained PRFs (and more) from LWE* (ePrint
2017/795), made concrete in the way of the Sigaba Neo model. Correctness uses the pointwise failure
bound `2^{-κ}`; attribute hiding is indistinguishability of a real and a simulated challenge at a
growth target.

**Universes.** A `Universe` is the paper's attribute universe `X` and message space `M`, with the
encodings of their elements as bit strings, the predicates the scheme must support (`Req`, each a
relation `req r x`: "`r` is authorized for `x`"), and the description given to the algorithms. The
universes are fixed outside the primitive: `PredicateEncryption U p target` is the primitive for
the universes `U n` and the parameters `p n`.

**Predicates.** How a predicate is represented (a circuit, a branching program, …) is not fixed:
the predicates form the class slot `Pred ⊆ Attr → Bool` (docs/DSL.md, §3.3), whose descriptions
are the inputs of `keyGen` and `dec`, and `C x = true` means "`C` is authorized for `x`" (the
paper's `C(x) = 0`). A problem may leave the slot as a hole, so that each submission chooses its
own descriptions. Correctness and attribute hiding hold for all the predicates of the class, which
must contain the required ones (`expressiveness`).

**Parameters.** `λ` (`secBits`), the correctness failure target `κ` (`corrBits`), and the numbers
of runs `q` (`runs`) and `q_k` (`keyRuns`) of the experiments' accounting (`PE.Experiment`). Every
algorithm receives `(1^λ, 1^κ, desc)` first.

**Requirements.**

1. `correctness`: for every `x`, every `C` authorized for `x` and every `μ` (chosen by the
   adversary), decryption fails with probability at most `2^{-κ}` over the coins of `setup`,
   `keyGen`, `enc`.
2. `attributeHiding` (Definition 3.3): there is a simulator family such that no adversary tells
   the real challenge `enc(mpk, x, μ)` from the simulated `Sim(mpk)` better than the growth target
   allows. The adversary chooses `x` first and gets `mpk`; it may then ask for keys of predicates
   not authorized for `x` (asking for an authorized one makes it inadmissible) and, once, for the
   challenge on a message `μ` of its choice. Its final output is its guess.
3. `expressiveness`: every required predicate `r` is some `C`: `C` is authorized for exactly the
   `x` with `req r x`.

**Cost.** Each submission claims the cost growth of each of the four algorithms (docs/DSL.md, §9).

**Implementations.** The proofs of the implementations work with five machines (`PE.Alg`): the
four algorithms and `eval`, a deterministic machine giving the implementation's predicate words
their meaning (`PE.Experiment`). `PE.Agreement` turns such an implementation into a submission:
the four machines, and the class of predicate words that `eval` authorizes.
-/

namespace AdvancedEncryption

open SigabaNeo SigabaNeo.DSL

namespace PE

/-- The attribute universe `X` and message space `M` with the encodings of their elements, the
predicates the scheme must support, and the description given to the algorithms. -/
structure Universe where
  /-- The attribute universe `X`. -/
  Attr : Type
  /-- The message space `M`. -/
  Msg : Type
  /-- The encoding of attributes. -/
  encAttr : Attr ↪ List Bool
  /-- The encoding of messages. -/
  encMsg : Msg ↪ List Bool
  /-- The required predicates. -/
  Req : Type
  /-- `req r x`: the required predicate `r` is authorized for `x`. -/
  req : Req → Attr → Prop
  /-- The description given to the algorithms. -/
  desc : List Bool

instance (U : Universe) : HasBits U.Attr := ⟨U.encAttr⟩
instance (U : Universe) : HasBits U.Msg := ⟨U.encMsg⟩

/-- The parameters of predicate encryption. -/
structure Params where
  /-- `λ`: the bits of security of attribute hiding. -/
  secBits : ℕ
  /-- `κ`: decryption fails with probability at most `2^{-κ}`. -/
  corrBits : ℕ
  /-- `q`: the number of runs of `enc` and of `dec` in the experiments' accounting. -/
  runs : ℕ
  /-- `q_k`: the number of runs of `keyGen` in the experiments' accounting. -/
  keyRuns : ℕ

/-- The machines of an implementation in the experiments: the four algorithms of the primitive,
and `eval`, which gives the implementation's predicate words their meaning. -/
inductive Alg where
  | setup
  | enc
  | keyGen
  | dec
  | eval
  deriving DecidableEq

instance : Fintype Alg :=
  ⟨⟨Multiset.ofList [.setup, .enc, .keyGen, .dec, .eval], by decide⟩, by intro a; cases a <;> decide⟩

/-- The signatures of the five machines. -/
def sig : Alg → AlgSig
  | .setup => { name := "setup", inputs := [], outputs := ["mpk", "msk"], randomized := true }
  | .enc => { name := "enc", inputs := ["mpk", "x", "μ"], outputs := ["ct"], randomized := true }
  | .keyGen => { name := "keyGen", inputs := ["msk", "C"], outputs := ["sk"], randomized := true }
  | .dec => { name := "dec", inputs := ["sk", "C", "ct"], outputs := ["μ"], randomized := false }
  | .eval => { name := "eval", inputs := ["C", "x"], outputs := ["b"], randomized := false }

end PE

open PE in
/-- Predicate encryption for the universes `U`, at the parameters `p`, with attribute hiding at
`target`. -/
sigaba primitive PredicateEncryption where
  slots
    U : ℕ → Universe
    p : ℕ → Params
    target : Growth
  types
    Pred ⊆ (U κ).Attr → Bool

  given (SigabaNeo.DSL.unary (p κ).secBits, SigabaNeo.DSL.unary (p κ).corrBits, (U κ).desc)

  algorithms
    setup  ()                                          → (mpk : Bits, msk : Bits)  randomized
    enc    (mpk : Bits, x : (U κ).Attr, μ : (U κ).Msg) → (ct : Bits)              randomized
    keyGen (msk : Bits, C : Pred)                      → (sk : Bits)              randomized
    dec    (sk : Bits, C : Pred, ct : Bits)            → (μ : (U κ).Msg)

  game DecryptionError :=
    ((x : (U κ).Attr), (C : Pred), (μ : (U κ).Msg)) ← receive
    require C x
    (mpk, msk) ← setup
    sk ← keyGen msk C
    ct ← enc mpk x μ
    μ' ← dec sk C ct
    return μ' ≠ μ

  game AttributeHiding (Sim : (mpk : Bits) → (ct : Bits)) (isReal : Bool) :=
    (x : (U κ).Attr) ← receive
    (mpk, msk) ← setup
    send mpk
    oracle KeyGenO (C : Pred) := require ¬ C x; keyGen msk C
    oracle Challenge (μ : (U κ).Msg) once := if isReal then enc mpk x μ else Sim mpk

  requirement correctness := Pr[DecryptionError] ≤ 2 ^ (-((p κ).corrBits : ℤ))
  requirement attributeHiding := ∃ Sim, DecisionHard (AttributeHiding Sim) at target
  requirement expressiveness := ∀ r, ∃ C : Pred, ∀ x, C x ↔ (U κ).req r x

end AdvancedEncryption
