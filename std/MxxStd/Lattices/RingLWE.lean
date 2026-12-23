import MxxStd.Lattices.ModuleLWE

/-!
# Ring-LWE

Ring-LWE over `R_q = Z_q[X]/(X^N + 1)` with `m` samples: Module-LWE of rank `1`. The real sample
is `(a_i, a_i·s + e_i)_{i<m}` for uniform `a_i ∈ R_q`.

## Registered problem families

`RingLWE.decision` and `RingLWE.search` take a shape-indexed parameter schedule and
a claimed growth in the intrinsic size index. Each index selects a concrete instance
distribution. The numerical estimator for one parameter set is available independently
in the standard library.

## Asymptotic form (cslib-frontier)

* `RingLWE.Decision m n q secret error`: the decision assumption for the given laws.
* `RingLWE.DecisionGauss m n q σ`: a uniform secret and Gaussian errors.
* `RingLWE.DecisionGaussSecret m n q σ`: the normal form, secret and errors Gaussian.
-/

namespace SigabaNeo.Lattices

namespace RingLWE

/-- Concrete Ring-LWE parameters. -/
structure Params where
  /-- Ring degree: `R = Z[X]/(X^N + 1)`. -/
  N : ℕ
  /-- Number of samples. -/
  m : ℕ
  /-- Modulus. -/
  q : ℕ
  /-- Law of the error's coefficients. -/
  error : SecretDist
  /-- Law of the secret's coefficients. -/
  secret : SecretDist
  /-- The modulus is positive. -/
  q_pos : 0 < q := by decide

/-- Ring-LWE as Module-LWE of rank `1`. -/
def Params.toModule (p : Params) : ModuleLWE.Params :=
  { N := p.N, rank := 1, m := p.m, q := p.q, error := p.error, secret := p.secret, q_pos := p.q_pos }

/-- The security function: Module-LWE's at rank `1`. -/
def H (p : Params) : ℕ := ModuleLWE.H p.toModule

/-- Decision RingLWE: decision Module-LWE (`ModuleLWE.Game`) at rank `1`. -/
sigaba assumption Game where
  slots
    p : Params
  alias ModuleLWE.Game
    p := p.toModule

/-- Search RingLWE: search Module-LWE (`ModuleLWE.SearchGame`) at rank `1`. -/
sigaba assumption SearchGame where
  slots
    p : Params
  alias ModuleLWE.SearchGame
    p := p.toModule

/-- Register `Game` along a shape-indexed parameter schedule, with the strength chosen by the
registry. -/
noncomputable def decision {Shape : Type} (params : Shape → ℕ → Params)
    (strength : Shape → Growth) : Assumption :=
  DSL.register Shape (fun θ n => Game (params θ n)) strength

/-- Register `SearchGame` for the same parameterization. -/
noncomputable def search {Shape : Type} (params : Shape → ℕ → Params)
    (strength : Shape → Growth) : Assumption :=
  DSL.register Shape (fun θ n => SearchGame (params θ n)) strength

/-- The registered decision problem: the encoded real pairs against the encoded uniform ones. -/
theorem decision_problem {Shape : Type} (params : Shape → ℕ → Params) (strength : Shape → Growth)
    (θ : Shape) (n : ℕ) : (decision params strength).problem θ n =
      .decision (ModuleLWE.realLaw (params θ n).toModule) (ModuleLWE.idealLaw (params θ n).toModule) := rfl

/-- The registered search problem. -/
theorem search_problem {Shape : Type} (params : Shape → ℕ → Params) (strength : Shape → Growth)
    (θ : Shape) (n : ℕ) : (search params strength).problem θ n =
      .search (ModuleLWE.searchLaw (params θ n).toModule) := rfl

/-- Decision Ring-LWE for a secret law and an error law. -/
def Decision (m n q : ℕ → ℕ) [∀ κ, NeZero (q κ)]
    (secret : (κ : ℕ) → PMF (Fin 1 → Fin (n κ) → ZMod (q κ)))
    (error : (κ : ℕ) → PMF (Fin (m κ) → Fin (n κ) → ZMod (q κ))) : Prop :=
  ModuleLWE.Decision m (fun _ => 1) n q secret error

/-- Decision Ring-LWE with a uniform secret and errors from `D_{Z,σ}`. -/
def DecisionGauss (m n q : ℕ → ℕ) [∀ κ, NeZero (q κ)] (σ : ℕ → ℝ) (hσ : ∀ κ, 0 < σ κ) : Prop :=
  ModuleLWE.DecisionGauss m (fun _ => 1) n q σ hσ

/-- Decision Ring-LWE in normal form. -/
def DecisionGaussSecret (m n q : ℕ → ℕ) [∀ κ, NeZero (q κ)] (σ : ℕ → ℝ) (hσ : ∀ κ, 0 < σ κ) :
    Prop :=
  ModuleLWE.DecisionGaussSecret m (fun _ => 1) n q σ hσ

end RingLWE

end SigabaNeo.Lattices
