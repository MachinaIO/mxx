import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerImplementation
import MxxImplPEExpLUT.Core.ExpLUT.AH.Unif
import SigabaNeoStd.Lattices.BitLaw
import SigabaNeoStd.Machines.FiniteAlg

namespace AdvancedEncryption.ExpLUT.LayerFamily

open SigabaNeo SigabaNeo.Lattices SigabaNeo.Lattices.Algo Prog Cslib Cslib.Probability
open PE.BranchingProgram
open scoped ENNReal

set_option maxRecDepth 8192

variable (D : Dims) (layers : ℕ)

noncomputable def setupSamplingLoss : ℝ≥0∞ :=
  Fintype.card (Wb D) * epsU D + (Fintype.card (BCol (Wb D) D.K) * epsU D +
  (Fintype.card (Jh D) * (Fintype.card (Fin 2) * (Fintype.card (Col D.K) * epsU D)) +
  (Fintype.card (Fin layers) * (Fintype.card (Col D.K) * epsU D) +
  (Fintype.card (Fin 2) * (Fintype.card (Col D.K) * epsU D) +
  (Fintype.card (Fin layers) * (Fintype.card (Dig D.K) * (Fintype.card (Fin 2) * (Fintype.card (Col D.K) *
    epsU D))) +
  (Fintype.card (Fin D.b) * (Fintype.card (Dig D.K) * (Fintype.card (Fin 2) *
    (Fintype.card (Col D.K) * epsU D))) +
  Fintype.card (Fin 2) * epsU D))))))

/-- **The coins of `Setup` are close to the machines' coins.** -/
theorem setup_coins_close (χT : PMF (Rg D)) :
    CloseTo (setupCoinsLaw (setting D) (Wb D) (Jh D) (Fin layers) χT) (setupCoinsLawAt D layers (unifW D) χT)
      (setupSamplingLoss D layers) := by
  unfold setupCoinsLaw setupCoinsLawAt setupSamplingLoss
  refine (closeTo_iid_unif D (Wb D)).bind fun Abar _ => ?_
  refine CloseTo.bind_right _ fun T _ => ?_
  refine (closeTo_iid_unif D (BCol (Wb D) D.K)).bind fun B2 _ => ?_
  refine (closeTo_iidFam3_unif D (Jh D) (Fin 2) (Col D.K)).bind fun H _ => ?_
  refine (closeTo_iidFam_unif D (Fin layers) (Col D.K)).bind fun a _ => ?_
  refine (closeTo_iidFam_unif D (Fin 2) (Col D.K)).bind fun A0 _ => ?_
  refine (closeTo_iidFam4_unif D (Fin layers) (Dig D.K) (Fin 2) (Col D.K)).bind fun Ain _ => ?_
  refine (closeTo_iidFam4_unif D (Fin D.b) (Dig D.K) (Fin 2) (Col D.K)).bind fun Aaut _ => ?_
  exact (closeTo_iid_unif D (Fin 2)).map _

/-- **The law of `Setup` is close to the machines'.** -/
theorem setup_law_close (χT : PMF (Rg D)) :
    CloseTo (setupLaw (setting D) (Wb D) (Jh D) (Fin layers) χT) (setupLawAt D layers χT) (setupSamplingLoss D layers) :=
  (setup_coins_close D layers χT).map _


/-- Fair-coin ciphertext sampler in the sampling order of the uniform final hybrid. -/
noncomputable def simulatorCiphertext : PMF (Ciphertext (setting D) (Wb D) (Jh D) (Fin layers)) :=
  (iidLaw (unifW D) (BCol (Wb D) D.K)).bind fun b =>
  (iidFam (unifW D) (Jh D) (Col D.K)).bind fun h =>
  (unifW D).bind fun cm =>
  (iidFam (unifW D) (Fin layers) (Col D.K)).bind fun cb =>
  (iidLaw (unifW D) (Col D.K)).bind fun c0 =>
  (PMF.pi fun _ : Fin layers => iidFam (unifW D) (Dig D.K) (Col D.K)).bind fun cin =>
  (PMF.pi fun _ : Fin D.b => iidFam (unifW D) (Dig D.K) (Col D.K)).map fun caut =>
    ⟨b,h,caut,cb,cin,c0,cm⟩

noncomputable def ciphertextSamplingLoss : ℝ≥0∞ :=
  Fintype.card (BCol (Wb D) D.K)*epsU D +
  (Fintype.card (Jh D)*(Fintype.card (Col D.K)*epsU D) + (epsU D +
  (Fintype.card (Fin layers)*(Fintype.card (Col D.K)*epsU D) + (Fintype.card (Col D.K)*epsU D +
  (Fintype.card (Fin layers)*(Fintype.card (Dig D.K)*(Fintype.card (Col D.K)*epsU D)) +
  Fintype.card (Fin D.b)*(Fintype.card (Dig D.K)*(Fintype.card (Col D.K)*epsU D)))))))

theorem simulator_close :
    CloseTo (ctU (setting D) (Wb D) (Jh D) (Fin layers))
      (simulatorCiphertext D layers) (ciphertextSamplingLoss D layers) := by
  unfold ctU simulatorCiphertext ciphertextSamplingLoss
  refine (closeTo_iid_unif D _).bind fun b _ => ?_
  refine (closeTo_iidFam_unif D _ _).bind fun h _ => ?_
  refine (closeTo_unif_unifW D).bind fun cm _ => ?_
  refine (closeTo_iidFam_unif D (Fin layers) (Col D.K)).bind fun cb _ => ?_
  refine (closeTo_iid_unif D (Col D.K)).bind fun c0 _ => ?_
  refine (closeTo_iidFam3_unif D (Fin layers) (Dig D.K) (Col D.K)).bind fun cin _ => ?_
  exact (closeTo_iidFam3_unif D (Fin D.b) (Dig D.K) (Col D.K)).map _

private theorem simulator_bits : ∃ m, BitLaw (simulatorCiphertext D layers) m := by
  have h : BitLaw (unifW D) (D.N*D.K) := ⟨decRM D.N D.K,rfl⟩
  unfold simulatorCiphertext iidFam iidLaw
  exact ⟨_,BitLaw.bind (BitLaw.pi h) fun _ => BitLaw.bind (BitLaw.pi (BitLaw.pi h)) fun _ =>
    BitLaw.bind h fun _ => BitLaw.bind (BitLaw.pi (BitLaw.pi h)) fun _ =>
    BitLaw.bind (BitLaw.pi h) fun _ => BitLaw.bind (BitLaw.pi (BitLaw.pi (BitLaw.pi h))) fun _ =>
    BitLaw.map (BitLaw.pi (BitLaw.pi (BitLaw.pi h))) _⟩

private theorem exists_simulator (header : List Bool) :
    ∃ M : Machine, ∀ pk : MPK (setting D) (Wb D) (Jh D) (Fin layers),
      M.run (encodeTuple [header,(mpkEncAt D layers).enc pk]) =
        (simulatorCiphertext D layers).map fun c => encodeTuple [(ctEncAt D layers).enc c] := by
  obtain ⟨m,g,hg⟩ := simulator_bits D layers
  obtain ⟨M,hM,_⟩ := Machine.exists_finiteAlg' (A := MPK (setting D) (Wb D) (Jh D) (Fin layers))
    (fun pk => [header,(mpkEncAt D layers).enc pk]) (fun a b h => by
      simp only [List.cons.injEq,and_true,true_and] at h
      exact (mpkEncAt D layers).inj h) m (fun _ w => [(ctEncAt D layers).enc (g w)])
  exact ⟨M,fun pk => by rw [hM pk,hg,PMF.map_comp]; rfl⟩

/-- A single simulator at each security index, fixed before the adversary is chosen. -/
noncomputable def simulator (S : ℕ) (hS : 0 < S) (n : ℕ) : Machine :=
  (exists_simulator (dimensions (address S) n) n (PE.paramsWord (Growing.univ S hS n) (linearUseParams n))).choose

private theorem unpack {α : Type} (law : PMF α) (f : α → List Bool) :
    ((law.map fun c => encodeTuple [f c]).map fun w => (decodeTuple 1 w).getD 0 []) = law.map f := by
  rw [PMF.map_comp]
  apply congrArg (fun g => law.map g)
  funext c
  exact congrArg (fun z : List (List Bool) => z.getD 0 []) (decodeTuple_encodeTuple [f c])

/-- The actual ideal-game oracle returns the sampled ciphertext in the scheme encoding. -/
theorem simulate_law (S : ℕ) (hS : 0 < S) (n : ℕ) :
    let d := dimensions (address S) n
    ∀ pk : MPK (setting d) (Wb d) (Jh d) (Fin n),
      PE.simulate (Growing.univ S hS n) (linearUseParams n) (simulator S hS n) ((mpkEncAt d n).enc pk) =
        (simulatorCiphertext d n).map (ctEncAt d n).enc := by
  intro d pk
  unfold PE.simulate simulator
  rw [(exists_simulator _ _ _).choose_spec pk]
  exact unpack _ _

end AdvancedEncryption.ExpLUT.LayerFamily
