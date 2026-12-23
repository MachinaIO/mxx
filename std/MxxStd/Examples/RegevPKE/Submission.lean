import MxxStd.Examples.RegevPKE.Correct
import MxxStd.Examples.RegevPKE.Cost
import MxxStd.Examples.RegevPKE.Overhead
import MxxStd.Foundations.RandomOracle.Implementation

/-! # The complete Regev submission for the one-bit problem

The proof uses the shared table specified by the random oracle. Only IND-CPA
uses the decision premise. `Regev.data` is the submitted machine family and `Regev` proves
its full specification and initial validity.
-/

namespace SigabaNeo.Examples.RegevPKE
open SigabaNeo.DSL SigabaNeo.Foundations

/-- The canonical table shared by both random oracle operations. -/
noncomputable def ROM.shared (κ : ℕ) : ROM.Impl :=
  (Foundations.RandomOracle.lazySampling matrixBits κ).append (fun _ q => Fin.elim0 q.1)

theorem ROM.shared_holds : oracle.Holds ROM.shared :=
  ⟨Foundations.RandomOracle.lazySampling matrixBits, fun _ _ q => Fin.elim0 q.1,
    Foundations.RandomOracle.holds_lazySampling matrixBits, trivial, rfl⟩

/-- Only IND-CPA depends on the decision assumption. The cost entries describe
executed steps and oracle charges on a worst-case path, plus the table size. -/
sigaba submission Regev : BitPKE where
  PK SK CT := Bits
  implementation := impl
  cost
    KeyGen := growth(κ ^ 12)
    Enc    := growth(κ ^ 15)
    Dec    := growth(κ ^ 6)
  oracles := [RO]
  Correct assumes nothing
  INDCPA assumes DLWE
  proof
    Correct := by
      intro _ I hI
      exact (correct_iff I).mpr (correctness hI)
    INDCPA := by
      intro premises I hI
      have hp : premise.Holds := premises premise (List.mem_singleton_self _)
      exact (indcpa_iff I).mpr (CPA.secure Overhead.efficient hp hI)
    cost KeyGen := tight_key
    cost Enc := tight_enc
    cost Dec := tight_dec

end SigabaNeo.Examples.RegevPKE
