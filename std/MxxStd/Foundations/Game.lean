import SigabaNeo.Trusted.Submission
import CslibFrontier.Probability.BitString

/-!
# Shared vocabulary for the primitives of Boneh–Shoup

The primitives formalized after Boneh–Shoup, *A Graduate Course in Applied Cryptography*
(version 0.6, January 2023), share this vocabulary. It makes their attack games concrete in the
way of the Sigaba Neo concept:

* `HardGame` compares the machine's cost with the target growth times its gain.
  Distinguishing uses squared advantage and search uses success probability.
* Adversaries are explicit machines `Machine ops` with one query channel per oracle of the attack
  game; the challenger is the stateful oracle handler, run with `Machine.runWith`. The adversary's
  output word `[true]` is the book's output `1`.
* Uniform choices `x ←R {0,1}^n` are `uniformWord n` (cslib-frontier's `BitString.uniformList`).

**Words.** Every variable is a bit string. `encBit b = [b]` encodes a bit and `unary n` a number
given to the algorithms as a length (`1^n`). `decodeArgs n w` reads a query word as a tuple of `n`
words (`encodeTuple`), or fails.
-/

namespace SigabaNeo.Foundations

open Cslib

/-- The uniform law on the words of exactly `n` bits. -/
noncomputable abbrev uniformWord (n : ℕ) : PMF (List Bool) := BitString.uniformList n

/-- The word `1^n`. -/
def unary (n : ℕ) : List Bool := List.replicate n true

/-- The encoding of a bit `b`: the one-bit word `[b]`. -/
def encBit (b : Bool) : List Bool := [b]

/-- The encoding of a finite set of numbers given to the algorithms: the tuple of the numbers in
increasing order, each in unary. -/
def encFinset (s : Finset ℕ) : List Bool :=
  encodeTuple ((s.sort (· ≤ ·)).map unary)

open Classical in
/-- The `n` words a query word encodes as a tuple (`encodeTuple`), if it encodes one. -/
noncomputable def decodeArgs (n : ℕ) (w : List Bool) : Option (List (List Bool)) :=
  if h : ∃ xs : List (List Bool), xs.length = n ∧ encodeTuple xs = w then some (Classical.choose h)
  else none

open Classical in
/-- The element a word encodes under an injective encoding, if any. -/
noncomputable def decodeBy {α : Type} (e : α ↪ List Bool) (w : List Bool) : Option α :=
  if h : ∃ a, e a = w then some (Classical.choose h) else none

/-- The probability of an event. -/
noncomputable def prob {α : Type} (μ : PMF α) (E : α → Prop) : ℝ :=
  (μ.toOuterMeasure {a | E a}).toReal

/-- The probability that the adversary outputs `1` (the word `[true]`) in an experiment, whose
result is the adversary's output with the final state of the challenger. -/
noncomputable def outputsOne {σ : Type} (r : PMF (List Bool × σ)) : ℝ :=
  prob r fun x => x.1 = [true]

/-- The first output variable of a run of algorithm `a`. -/
noncomputable def out1 {Alg : Type} {sig : Alg → AlgSig} (impl : Impl sig) (a : Alg)
    (pw : List Bool) (xs : List (List Bool)) : PMF (List Bool) :=
  (impl.run a pw xs).map fun out => out.getD 0 []

/-- The first two output variables of a run of algorithm `a`. -/
noncomputable def out2 {Alg : Type} {sig : Alg → AlgSig} (impl : Impl sig) (a : Alg)
    (pw : List Bool) (xs : List (List Bool)) : PMF (List Bool × List Bool) :=
  (impl.run a pw xs).map fun out => (out.getD 0 [], out.getD 1 [])

/-- The word `w` has one of the lengths in `lens`. -/
def HasLen (lens : Finset ℕ) (w : List Bool) : Prop := w.length ∈ lens

instance (lens : Finset ℕ) (w : List Bool) : Decidable (HasLen lens w) :=
  inferInstanceAs (Decidable (w.length ∈ lens))

end SigabaNeo.Foundations
