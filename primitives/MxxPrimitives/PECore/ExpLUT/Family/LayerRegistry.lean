import MxxPrimitives.PECore.ExpLUT.Family.LayerParameters
import MxxPrimitives.PECore.ExpLUT.Prog.Circular

namespace AdvancedEncryption.ExpLUT.LayerFamily

open SigabaNeo SigabaNeo.Lattices Prog

/-- The shape fixes the number of states. The circular Ring-LWE instance shares
the ring, modulus, plain samples and helper indices of the indexed setup. -/
noncomputable def latticeParameters (S n : ℕ) : CircularRingLWE.Params :=
  circParamsD (dimensions (address S) n)

def premiseStrength : Growth := ⟨7, 1, 0, by decide, Or.inl (by decide)⟩

noncomputable def assumptions (_ : Unit) : Assumption :=
  CircularRingLWE.decision latticeParameters (fun _ => premiseStrength)

noncomputable abbrev registry := Registry.of assumptions

def premise (S : ℕ) : Premise registry := ⟨(), S, Subst.identity, premiseStrength⟩

theorem premise_valid (S : ℕ) : (premise S).Valid (Registry.initial assumptions) := by
  change premiseStrength.covers Subst.identity premiseStrength
  decide +kernel

theorem pointwise_budget (S : ℕ) (h : (premise S).Holds) :
    ∀ᶠ n in Filter.atTop, PE.PointwiseHard ((assumptions ()).problem S n) (6*n) := by
  unfold Premise.Holds at h
  simp only [premise, registry, Registry.of, Subst.eval_identity] at h
  exact PE.eventually_pointwiseHard h 6 (by decide) (by decide)

end AdvancedEncryption.ExpLUT.LayerFamily
