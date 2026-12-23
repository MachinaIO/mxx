import PE

/-!
# The attribute-hiding experiment as an oracle game

The notions of `PE` (`PredicateEncryption`) in the form the security proofs of the
implementations use: the algorithms as laws (`setup`, `enc`, `keyGen`, `dec`, `eval`), correctness
as a lower bound on the success probability of decryption (`Correct`), and attribute hiding as the
experiment of Definition 3.3 run as one interactive machine `Machine 3` with a separate
distinguisher of its outputs `(x, μ, α)` (`AttributeHiding`, `IndexedAttributeHiding`).
`PE.Agreement` proves that they give the requirements of `PredicateEncryption`.

**The experiment.** The adversary talks to the experiment through three channels:

* `selectOp` (steps 1–2): it writes `x`; the experiment runs `Setup` and answers `mpk`.
* `keyGenOp` (steps 3, 5): it writes `C`; the experiment answers `KeyGen(msk, C)`.
* `challengeOp` (steps 3–4): it writes `μ`; the experiment answers `Enc(mpk, x, μ)` in the real
  experiment and `Sim(mpk)` in the ideal one.

Its output word is `α` (steps 5–6). A query out of this order (a second `x` or `μ`, a key or a
challenge before `x`), or a word that encodes no element, is answered with the empty word and
changes nothing. `Adv` is admissible if, with probability `1` in both experiments, every key query
`C` it makes is not authorized for `x` (`GameState.bad` records a violation).

**Cost.** `cost`: one `Setup`, `q_k` runs of `KeyGen` and `q` runs each of `Enc` and `Dec`, plus
the description length of each of these machines once.
-/

namespace AdvancedEncryption

open SigabaNeo

namespace PE

/-- The experiment's attributes, messages, encodings and public description. -/
structure Universe where
  /-- The attribute universe `X`. -/
  Attr : Type
  /-- The message space `M`. -/
  Msg : Type
  /-- The encoding of attributes. -/
  encAttr : Attr ↪ List Bool
  /-- The encoding of messages. -/
  encMsg : Msg ↪ List Bool
  /-- The description given to the algorithms. -/
  desc : List Bool

instance (U : Universe) : SigabaNeo.DSL.HasBits U.Attr := ⟨U.encAttr⟩
instance (U : Universe) : SigabaNeo.DSL.HasBits U.Msg := ⟨U.encMsg⟩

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

/-- The machines of an implementation in the experiments: the four algorithms of the primitive
(`PredicateEncryption.Alg`), and `eval`, which gives the implementation's predicate words their meaning. -/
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

variable (U : Universe)

/-- The encoded parameters given to every algorithm: `(1^λ, 1^κ, desc)`. -/
def paramsWord (p : Params) : List Bool :=
  encodeTuple [List.replicate p.secBits true, List.replicate p.corrBits true, U.desc]

/-! ### The algorithms of an implementation -/

section Algorithms

variable {U} (p : Params) (impl : Impl sig)

/-- `Setup`: the law of `(mpk, msk)`. -/
noncomputable def setup : PMF (List Bool × List Bool) :=
  (impl.run .setup (paramsWord U p) []).map fun out => (out.getD 0 [], out.getD 1 [])

/-- `Enc(mpk, x, μ)`: the law of `ct`. -/
noncomputable def enc (mpk : List Bool) (x : U.Attr) (μ : U.Msg) : PMF (List Bool) :=
  (impl.run .enc (paramsWord U p) [mpk, U.encAttr x, U.encMsg μ]).map fun out => out.getD 0 []

/-- `KeyGen(msk, C)`: the law of `sk_C`. -/
noncomputable def keyGen (msk : List Bool) (C : List Bool) : PMF (List Bool) :=
  (impl.run .keyGen (paramsWord U p) [msk, C]).map fun out => out.getD 0 []

/-- `Dec((sk_C, C), ct)`: the law of its output word (a point mass: `Dec` is deterministic). -/
noncomputable def dec (sk : List Bool) (C : List Bool) (ct : List Bool) : PMF (List Bool) :=
  (impl.run .dec (paramsWord U p) [sk, C, ct]).map fun out => out.getD 0 []

/-- `Eval(C, x)`: the law of its output word (a point mass: `Eval` is deterministic). -/
noncomputable def eval (C : List Bool) (x : U.Attr) : PMF (List Bool) :=
  (impl.run .eval (paramsWord U p) [C, U.encAttr x]).map fun out => out.getD 0 []

/-- The predicate `C` is authorized for `x`: `Eval(C, x)` outputs `[true]`. -/
def Authorized (C : List Bool) (x : U.Attr) : Prop := eval p impl C x [true] = 1

end Algorithms

/-! ### Correctness -/

/-- The law of the output of `Dec((sk_C, C), ct)` for `(mpk, msk) ← Setup`, `sk_C ← KeyGen(msk, C)`
and `ct ← Enc(mpk, x, μ)`. -/
noncomputable def decryptLaw (p : Params) (impl : Impl sig) (x : U.Attr) (C : List Bool)
    (μ : U.Msg) : PMF (List Bool) := do
  let (mpk, msk) ← setup (U := U) p impl
  let sk ← keyGen (U := U) p impl msk C
  let ct ← enc p impl mpk x μ
  dec (U := U) p impl sk C ct

/-- Correctness: for all `x`, all `C` authorized for `x` and all `μ`, decryption returns `μ` with
probability at least `1 − 2^{-κ}`. -/
def Correct (p : Params) (impl : Impl sig) : Prop :=
  ∀ (x : U.Attr) (C : List Bool), Authorized p impl C x → ∀ μ : U.Msg,
    1 - ((2 : ℝ) ^ p.corrBits)⁻¹ ≤ (decryptLaw U p impl x C μ (U.encMsg μ)).toReal

/-! ### Weak attribute hiding -/

/-- The channel on which the adversary chooses the attribute `x` (answered with `mpk`). -/
def selectOp : Fin 3 := 0
/-- The key generation oracle `KeyGen(msk, ·)`. -/
def keyGenOp : Fin 3 := 1
/-- The channel on which the adversary chooses the message `μ` (answered with the challenge). -/
def challengeOp : Fin 3 := 2

/-- The state of the experiment. -/
structure GameState where
  /-- The attribute `x` chosen by the adversary. -/
  attr : Option U.Attr := none
  /-- The master public key. -/
  mpk : List Bool := []
  /-- The master secret key. -/
  msk : List Bool := []
  /-- The message `μ` chosen by the adversary. -/
  msg : Option U.Msg := none
  /-- Some key query `C` was authorized for `x`: the adversary was not admissible. -/
  bad : Bool := false

open Classical in
/-- The element a word encodes, if any. -/
noncomputable def decode {α : Type} (e : α ↪ List Bool) (w : List Bool) : Option α :=
  if h : ∃ a, e a = w then some (Classical.choose h) else none

/-- The encoding of an optional element: empty for none, `true` before the element otherwise. -/
def encOpt {α : Type} (e : α ↪ List Bool) : Option α → List Bool
  | none => []
  | some a => true :: e a

variable {U}

open Classical in
/-- The experiment's oracle. `challenge mpk x μ` is the law of the challenge ciphertext. -/
noncomputable def oracle (p : Params) (impl : Impl sig)
    (challenge : List Bool → U.Attr → U.Msg → PMF (List Bool)) :
    Fin 3 × List Bool → StateT (GameState U) PMF (List Bool) := fun q s =>
  if q.1 = selectOp then
    match s.attr, decode U.encAttr q.2 with
    | none, some x =>
      (setup (U := U) p impl).map fun keys =>
        (keys.1, { s with attr := some x, mpk := keys.1, msk := keys.2 })
    | _, _ => PMF.pure ([], s)
  else if q.1 = keyGenOp then
    match s.attr with
    | some x =>
      (keyGen (U := U) p impl s.msk q.2).map fun sk =>
        (sk, { s with bad := s.bad || decide (Authorized p impl q.2 x) })
    | none => PMF.pure ([], s)
  else
    match s.attr, s.msg, decode U.encMsg q.2 with
    | some x, none, some μ => (challenge s.mpk x μ).map fun ct => (ct, { s with msg := some μ })
    | _, _, _ => PMF.pure ([], s)

/-- The run of the adversary in an experiment, on input `(1^λ, 1^κ, desc)`: the law of its
output `α` and the final state. -/
noncomputable def game (p : Params) (impl : Impl sig)
    (challenge : List Bool → U.Attr → U.Msg → PMF (List Bool)) (A : Machine 3) :
    PMF (List Bool × GameState U) :=
  A.runWith (oracle p impl challenge) (paramsWord U p) {}

/-- The output `(x, μ, α)` of an experiment, encoded for the distinguisher. -/
def view (r : List Bool × GameState U) : List Bool :=
  encodeTuple [encOpt U.encAttr r.2.attr, encOpt U.encMsg r.2.msg, r.1]

variable (U)

/-- `exp^real`: the challenge is `Enc(mpk, x, μ)`. -/
noncomputable def real (p : Params) (impl : Impl sig) (A : Machine 3) :
    PMF (List Bool × GameState U) :=
  game p impl (enc (U := U) p impl) A

/-- The simulator's challenge `Sim(mpk, X, M)`: it is run on `(1^λ, 1^κ, desc)` and `mpk`,
and its output word is read as the encoding of `ct`, as `Enc`'s is. -/
noncomputable def simulate (p : Params) (Sim : Machine) (mpk : List Bool) : PMF (List Bool) :=
  (Sim.run (encodeTuple [paramsWord U p, mpk])).map fun w => (decodeTuple 1 w).getD 0 []

/-- `exp^ideal`: the challenge is `Sim(mpk, X, M)`. -/
noncomputable def ideal (p : Params) (impl : Impl sig) (Sim : Machine) (A : Machine 3) :
    PMF (List Bool × GameState U) :=
  game p impl (fun mpk (_ : U.Attr) (_ : U.Msg) => simulate U p Sim mpk) A

/-- The adversary is admissible: in both experiments, with probability `1`, no key query `C` is
authorized for `x`. -/
def Admissible (p : Params) (impl : Impl sig) (Sim : Machine) (A : Machine 3) : Prop :=
  (∀ r ∈ (real U p impl A).support, r.2.bad = false) ∧
    (∀ r ∈ (ideal U p impl Sim A).support, r.2.bad = false)

/-- Weak attribute hiding with `λ` bits: there is a simulator such that for every admissible
adversary and every distinguisher of the outputs `(x, μ, α)` of the two experiments,
`(cost Adv + cost D) / advantage² ≥ 2^λ`. -/
def AttributeHiding (p : Params) (impl : Impl sig) : Prop :=
  ∃ Sim : Machine, ∀ A : Machine 3, Admissible U p impl Sim A → ∀ D : Machine,
    (2 : ℝ) ^ p.secBits *
        (Problem.decision ((real U p impl A).map view) ((ideal U p impl Sim A).map view)).gain D ≤
      ((A.cost + D.cost : ℕ) : ℝ)

/-- The cost of the assumed use: one `Setup`, `q_k` runs of `KeyGen` and `q` runs each of `Enc`
and `Dec`, at their worst-case steps, plus the description length of each machine once. -/
def cost (p : Params) (impl : Impl sig) : ℕ :=
  (impl.machine .setup).time + p.keyRuns * (impl.machine .keyGen).time +
    p.runs * ((impl.machine .enc).time + (impl.machine .dec).time) +
    ((impl.machine .setup).descLen + (impl.machine .keyGen).descLen +
      (impl.machine .enc).descLen + (impl.machine .dec).descLen)

/-- Finite inequality used inside the reductions at a single index. -/
def PointwiseHard (P : Problem) (bits : ℕ) : Prop :=
  ∀ A : Machine, (2 : ℝ)^bits * P.gain A ≤ A.cost

theorem PointwiseHard.mono {P : Problem} {b k : ℕ} (h : PointwiseHard P k) (hle : b ≤ k) :
    PointwiseHard P b := fun A => (mul_le_mul_of_nonneg_right
      (pow_le_pow_right₀ (by norm_num : (1:ℝ) ≤ 2) hle) (P.gain_nonneg A)).trans (h A)

/-- An asymptotic premise gives an exact finite reduction budget eventually.
The coefficient of the requested linear bit budget must leave room in the premise. -/
theorem eventually_pointwiseHard {P : ℕ → Problem} {u : Growth} (h : Hard P u)
    (b : ℕ) (hb : 0 < b)
    (hs : (⟨b, 1, 0, by exact_mod_cast hb, Or.inl (by decide)⟩ : Growth) < u) :
    ∀ᶠ n in Filter.atTop, PointwiseHard (P n) (b*n) := by
  have hh := HardGame.eventually_bound_of_lt h hs (fun n A => (P n).gain_nonneg A)
  filter_upwards [hh] with n hn
  intro A
  simpa only [Growth.bound, Growth.scale, Rat.cast_natCast, Rat.cast_one, Rat.cast_zero,
    Real.rpow_one, Real.rpow_zero, mul_one, add_zero, ← Nat.cast_mul, Real.rpow_natCast] using hn A

/-- The numerical budget in a quadratic reduction with subexponential overhead:
four bits of assumption strength per index cover the squared target and the factor 64. -/
theorem eventually_quad_budget {C : ℕ → ℕ} {t : Growth} (h : CostLe C t)
    (hlt : t < Growth.linearExponent) :
    ∀ᶠ n : ℕ in Filter.atTop, 64 * ((2 : ℝ)^n)^2 * C n ≤ 2^(4*n) := by
  filter_upwards [h.eventually_bound_of_lt hlt, Filter.eventually_ge_atTop 6] with n hc hn
  have hc' : (C n : ℝ) ≤ 2^n := by simpa [Growth.linearExponent, Growth.bound, Growth.scale] using hc
  have h64 : (64 : ℝ) ≤ 2^n :=
    (by norm_num : (64:ℝ) ≤ 2^6).trans (pow_le_pow_right₀ (by norm_num) hn)
  calc
    64 * ((2 : ℝ)^n)^2 * C n ≤ 2^n * ((2:ℝ)^n)^2 * 2^n := by gcongr
    _ = 2^(4*n) := by rw [Nat.mul_comm 4, pow_mul]; ring

/-- Weak attribute hiding along the public parameter schedule. The simulator family is
chosen before the slack and the admissible adversaries. -/
def IndexedAttributeHiding (universes : ℕ → Universe) (p : ℕ → Params) (target : Growth) (I : ℕ → Impl sig) : Prop :=
  ∃ sim : ℕ → Machine, ∀ ε : ℝ, 0 < ε → ∀ᶠ n in Filter.atTop,
    ∀ A : Machine 3, Admissible (universes n) (p n) (I n) (sim n) A → ∀ D : Machine,
      target.bound (-ε) n *
        (Problem.decision ((real (universes n) (p n) (I n) A).map view)
          ((ideal (universes n) (p n) (I n) (sim n) A).map view)).gain D ≤ (A.cost + D.cost : ℕ)

/-- A pointwise proof at every sufficiently large index supplies the family claim when
the concrete bit target at that index is at least the index itself. -/
theorem indexedHiding_of_concrete (universes : ℕ → Universe) (p : ℕ → Params) (I : ℕ → Impl sig)
    (hbits : ∀ᶠ n in Filter.atTop, n ≤ (p n).secBits)
    (h : ∀ᶠ n in Filter.atTop, AttributeHiding (universes n) (p n) (I n)) :
    IndexedAttributeHiding universes p Growth.linearExponent I := by
  classical
  let sim (n : ℕ) : Machine :=
    if h : AttributeHiding (universes n) (p n) (I n) then h.choose else (I n).machine .setup
  refine ⟨sim, ?_⟩
  intro ε hε
  filter_upwards [hbits, h] with n hbits hn
  intro A ha D
  have hs : sim n = hn.choose := dite_eq_left hn
  rw [hs] at ha ⊢
  apply le_trans _ (hn.choose_spec A ha D)
  apply mul_le_mul_of_nonneg_right _ (Problem.gain_nonneg _ _)
  simp only [Growth.bound, Growth.linearExponent, Growth.scale, Rat.cast_one, Rat.cast_zero,
    Real.rpow_one, Real.rpow_zero, mul_one]
  rw [← Real.rpow_natCast]
  apply Real.rpow_le_rpow_of_exponent_le (by norm_num)
  have hn' : (n : ℝ) ≤ (p n).secBits := by exact_mod_cast hbits
  nlinarith [mul_nonneg hε.le (Nat.cast_nonneg (α := ℝ) n)]

abbrev FamilyAttributeHiding (p : ℕ → Params) := IndexedAttributeHiding (fun _ => U) p

theorem familyHiding_of_concrete (p : ℕ → Params) (I : ℕ → Impl sig)
    (hbits : ∀ᶠ n in Filter.atTop, n ≤ (p n).secBits)
    (h : ∀ᶠ n in Filter.atTop, AttributeHiding U (p n) (I n)) :
    FamilyAttributeHiding U p Growth.linearExponent I :=
  indexedHiding_of_concrete (fun _ => U) p I hbits h

end PE

end AdvancedEncryption
