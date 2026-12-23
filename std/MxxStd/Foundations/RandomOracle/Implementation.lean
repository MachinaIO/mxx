import MxxStd.Foundations.RandomOracle

/-! # The canonical implementation of the programmable random oracle -/

namespace SigabaNeo.Foundations.RandomOracle

/-- The two channels share the table declared in the oracle body. -/
noncomputable def lazySampling (ℓ : ℕ → ℕ) (κ : ℕ) : OracleImpl 2 :=
  (RandomOracle.model ℓ κ).toImpl

theorem holds_lazySampling (ℓ : ℕ → ℕ) : (RandomOracle ℓ).Holds (lazySampling ℓ) := rfl

end SigabaNeo.Foundations.RandomOracle
