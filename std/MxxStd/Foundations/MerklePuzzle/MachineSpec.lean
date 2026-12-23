import MxxStd.Foundations.MerklePuzzle.Correctness
import MxxStd.Foundations.KeyAgreement
import CslibFrontier.Languages.Probabilistic.Vector

/-! # The target laws of the machines of the `MerklePuzzle` submission

The programs the three machines of the submission must realize, as `ProbOracleComp` programs over
the two channels of `Oracle.join [RandomOracle quadraticTagLen]` (`Hash` is channel `0`;
`Program`, channel `1`, is never queried). A machine `M` realizes a program `P` on an input `x`
when `M.runWith oracle x s = ProbOracleComp.runWith oracle P s` for every stateful oracle
(`Realizes`); this is the form `Ext.runMachine` and `Call.ofImpl` use.

**Protocol at index `κ`.** Below `N₀ = 500` the trivial protocol: Alice₁ outputs `m₁ = st = []`,
Bob `m₂ = k = []`, Alice₂ `[]`. From `N₀` on, with `n = κ`:

* points are drawn by `samplePoint n`: `n` attempts, each a uniform `b`-bit number with
  `b = Nat.size (n²)` (so `n² + 1 ≤ 2^b`); the first attempt below `n² + 1` is kept, the point
  `0` if none is. No clocked fair-coin machine draws a uniform point of `Fin (n² + 1)` exactly
  (its probabilities are dyadic), so this law, not the uniform one, is the honest law. Each
  attempt fails with probability `1 - (n² + 1)/2^b < 1/2`, so all fail with probability below
  `2⁻ⁿ`, and conditioned on success the point is uniform (the law of cslib's
  `ProbComp.sampleUniformInterval (n² + 1) n` followed by `getD 0`);
* a tag is the first `quadraticTagLen κ` bits of the answer of `Hash` on `encodePoint x`
  (an answer of the random oracle has exactly that length, so the truncation is the identity on
  the answers of `RandomOracle` implementations);
* `m₁ = encodeTuple (tags of Alice's points)`, `st = encodeTuple (encodings of Alice's points)`;
* Bob draws and hashes his points, takes `firstMatch` (smallest `j`, then smallest `i`), and outputs
  `m₂ = true :: encNat i` and `k = encodePoint (ys j)`, or on abort `m₂ = []` and `k = abortKey ys`;
* Alice₂ outputs `encodePoint (xs i)` on `m₂ = true :: encNat i`, and `[]` on `m₂ = []`.

Each machine writes `encodeTuple` of its output variables, and reads `encodeTuple (pw :: inputs)`
with `pw = bits (unary κ)` (`Impl.run`, `Call.ofImpl`).

These are the definitions the machine laws are stated against; the only results proved here are
that honest tags are at most `quadraticTagLen κ` long in every run (`run_tags_short`) and the bind
congruence on the support that uses it (`run_bind_congr_on`).
-/

namespace SigabaNeo.MerklePuzzle.MachineSpec

open Cslib SigabaNeo SigabaNeo.Foundations

/-- Below this index the trivial protocol runs. -/
def N₀ : ℕ := 500

/-- The programs of the machines: two channels, `Hash` is `0`. -/
abbrev Prog2 (α : Type) := ProbOracleComp (fun _ : Fin 2 × List Bool => List Bool) α

/-- The bit width of an attempt. -/
def width (n : ℕ) : ℕ := Nat.size (n ^ 2)

/-- The first attempt below `n² + 1`, or `0`. -/
def firstValid (n : ℕ) (vs : List ℕ) : Point n :=
  match vs.find? (fun v => decide (v < n ^ 2 + 1)) with
  | some v => if h : v < n ^ 2 + 1 then ⟨v, h⟩ else 0
  | none => 0

/-- One point: `n` attempts of rejection sampling on `Fin (n² + 1)` from `width n` fair bits each,
`0` on failure. -/
noncomputable def samplePoint (n : ℕ) : ProbComp (Point n) :=
  (fun vs : List (Fin (2 ^ width n)) => firstValid n (vs.map Fin.val)) <$>
    OracleComp.replicate n (ProbComp.uniform (Fin (2 ^ width n)))

/-- `n` independent points. -/
noncomputable def samplePoints (n : ℕ) : ProbComp (Points n) :=
  OracleComp.replicateFin n (samplePoint n)

/-- The tag of a point: the first `quadraticTagLen n` bits of `Hash` on its encoding. -/
noncomputable def tag (n : ℕ) (x : Point n) : Prog2 (List Bool) :=
  List.take (quadraticTagLen n) <$> ProbOracleComp.query ((0 : Fin 2), encodePoint x)

/-- The tags of `n` points, queried in order. -/
noncomputable def tags {n : ℕ} (xs : Points n) : Prog2 (Fin n → List Bool) :=
  OracleComp.pi fun i => tag n (xs i)

/-- Alice's first message: her tags. -/
def msg₁ {n : ℕ} (a : Fin n → List Bool) : List Bool := encodeTuple (List.ofFn a)

/-- Alice's state: her encoded points. -/
def state {n : ℕ} (xs : Points n) : List Bool := encodeTuple (List.ofFn fun i => encodePoint (xs i))

/-- Bob's message: the matched Alice index, or `[]` on abort. -/
def msg₂ {n : ℕ} (r : Option (Fin n × Fin n)) : List Bool :=
  match r with
  | none => []
  | some (i, _) => true :: Turing.MultiTapeTM.encNat i.val

/-- Bob's key: the encoding of his matched point, `abortKey ys` on abort. -/
def bobOut {n : ℕ} (ys : Points n) (r : Option (Fin n × Fin n)) : List Bool :=
  match r with
  | none => abortKey ys
  | some (_, j) => encodePoint (ys j)

/-- **Alice₁**: the output word `encodeTuple [m₁, st]`. -/
noncomputable def alice₁ (κ : ℕ) : Prog2 (List Bool) :=
  if κ < N₀ then pure (encodeTuple [[], []]) else do
    let xs ← ProbOracleComp.sample (samplePoints κ)
    let a ← tags xs
    pure (encodeTuple [msg₁ a, state xs])

/-- **Bob**, on Alice's tags `a`: the output word `encodeTuple [m₂, k]`. -/
noncomputable def bob (κ : ℕ) (a : Fin κ → List Bool) : Prog2 (List Bool) :=
  if κ < N₀ then pure (encodeTuple [[], []]) else do
    let ys ← ProbOracleComp.sample (samplePoints κ)
    let b ← tags ys
    let r := firstMatch a b
    pure (encodeTuple [msg₂ r, bobOut ys r])

/-- **Alice₂**, on her points `xs` and Bob's answer `r`: the output word `encodeTuple [k]`. -/
def alice₂ (κ : ℕ) (xs : Points κ) (r : Option (Fin κ × Fin κ)) : List Bool :=
  if κ < N₀ then encodeTuple [[]] else
    match r with
    | none => encodeTuple [[]]
    | some (i, _) => encodeTuple [encodePoint (xs i)]

/-- The parameters' word at index `κ`. -/
def pw (κ : ℕ) : List Bool := List.replicate κ true

/-- A machine realizes a program on an input: against every stateful oracle, its output and the
final oracle state are those of the program. -/
def Realizes (M : Machine 2) (x : List Bool) (P : Prog2 (List Bool)) : Prop :=
  ∀ (σ : Type) (oracle : Fin 2 × List Bool → StateT σ PMF (List Bool)) (s : σ),
    M.runWith oracle x s = ProbOracleComp.runWith oracle P s

/-- The laws the machines of an implementation must have (for κ ≥ N₀ the inputs are the honest
ones; below, every input gives the trivial output). Bob's law is required only on tags of length
at most `quadraticTagLen κ`: a machine with a fixed clock cannot read arbitrarily long tags, and
honest tags (`tags`, a truncation of the oracle's answers) always have that bound, against every
oracle (`run_tags_short`). -/
def HasLaws (impl : ℕ → Impl KeyAgreement.sig 2) : Prop :=
  (∀ κ, Realizes ((impl κ).machine .Alice₁) (encodeTuple [pw κ]) (alice₁ κ)) ∧
  (∀ κ (a : Fin κ → List Bool), (∀ i, (a i).length ≤ quadraticTagLen κ) →
    Realizes ((impl κ).machine .Bob)
      (encodeTuple [pw κ, if κ < N₀ then [] else msg₁ a]) (bob κ a)) ∧
  (∀ κ (xs : Points κ) (r : Option (Fin κ × Fin κ)),
      Realizes ((impl κ).machine .Alice₂)
        (encodeTuple [pw κ, if κ < N₀ then [] else state xs, if κ < N₀ then [] else msg₂ r])
        (pure (alice₂ κ xs r)))

/-! ### Honest tags are short -/

section Short

variable {σ : Type} (o : Fin 2 × List Bool → StateT σ PMF (List Bool))

/-- A bind whose continuations agree on every value the first program can return. -/
theorem run_bind_congr_on {α β : Type} (P : α → Prop) {p : Prog2 α} {k k' : α → Prog2 β}
    (hp : ∀ s, ∀ x ∈ (ProbOracleComp.runWith o p s).support, P x.1)
    (hk : ∀ a, P a → ProbOracleComp.runWith o (k a) = ProbOracleComp.runWith o (k' a)) :
    ProbOracleComp.runWith o (p >>= k) = ProbOracleComp.runWith o (p >>= k') := by
  funext s
  simp only [ProbOracleComp.runWith_bind]
  ext y
  simp only [PMF.bind_apply]
  refine tsum_congr fun x => ?_
  by_cases hx : x ∈ (ProbOracleComp.runWith o p s).support
  · rw [hk x.1 (hp s x hx)]
  · rw [PMF.apply_eq_zero_iff _ _ |>.mpr hx, zero_mul, zero_mul]

theorem run_pi_support {k : ℕ} {α : Type} (Q : α → Prop) (f : Fin k → Prog2 α)
    (hf : ∀ i s, ∀ x ∈ (ProbOracleComp.runWith o (f i) s).support, Q x.1) :
    ∀ s, ∀ x ∈ (ProbOracleComp.runWith o (OracleComp.pi f) s).support, ∀ i, Q (x.1 i) := by
  induction k with
  | zero => intro s x _ i; exact i.elim0
  | succ k ih =>
    intro s x hx
    rw [OracleComp.pi_succ, ProbOracleComp.runWith_bind, PMF.mem_support_bind_iff] at hx
    obtain ⟨y, hy, hx⟩ := hx
    rw [ProbOracleComp.runWith_map, PMF.support_map] at hx
    obtain ⟨z, hz, rfl⟩ := hx
    intro i
    refine Fin.cases ?_ (fun j => ?_) i
    · exact hf 0 s y hy
    · exact ih (fun j => f j.succ) (fun j => hf j.succ) y.2 z hz j

/-- Every run of `tags xs` returns tags of length at most `quadraticTagLen n`. -/
theorem run_tags_short {n : ℕ} (xs : Points n) :
    ∀ s, ∀ x ∈ (ProbOracleComp.runWith o (tags xs) s).support,
      ∀ i, (x.1 i).length ≤ quadraticTagLen n := by
  refine run_pi_support o (fun t : List Bool => t.length ≤ quadraticTagLen n) _ ?_
  intro i s x hx
  simp only [tag, ProbOracleComp.runWith_map, PMF.support_map] at hx
  obtain ⟨y, -, rfl⟩ := hx
  exact List.length_take_le _ _

end Short

end SigabaNeo.MerklePuzzle.MachineSpec
