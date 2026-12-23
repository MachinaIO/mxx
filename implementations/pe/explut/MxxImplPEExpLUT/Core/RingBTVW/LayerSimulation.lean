import MxxImplPEExpLUT.Core.RingBTVW.LayerImplementation
import MxxImplPEExpLUT.Core.RingBTVW.FinalView
import SigabaNeoStd.Machines.FiniteAlg

namespace AdvancedEncryption.RingBTVW.LayerProgram

open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices Matrix Fresh Family Cslib Cslib.Probability
open PE.BranchingProgram

set_option maxHeartbeats 1600000
set_option maxRecDepth 12000

variable {N K k : ℕ} (hk : 2^K < 2^k) (c : Conf N K k) (n : ℕ)

local instance : DecidableEq (paramsAt (N := N) n hk).ctBits.Index :=
  inferInstanceAs (DecidableEq (Fin 2 × Fresh.Col k × Fin k × Fin N))

/-- The final ciphertext hybrid has independent uniform fields at the submitted input arity. -/
noncomputable abbrev simulatorCiphertext :=
  ctU (paramsAt (N := N) n hk) (Fin c.d) (TrapCol k)

private theorem uniform_coins : ∃ m, BitLaw (simulatorCiphertext hk c n) m := by
  unfold simulatorCiphertext ctU
  simp only [Cslib.Probability.PMF.monad_bind_eq_bind, Cslib.Probability.PMF.monad_pure_eq_pure]
  exact ⟨_, BitLaw.bind (BitLaw.uniform_fun (BitLaw.uniform_fun (BitLaw.uniform_fun
      (BitLaw.uniform_ring N K)))) fun _ =>
    BitLaw.bind (BitLaw.uniform_fun (BitLaw.uniform_fun (BitLaw.uniform_ring N K))) fun _ =>
    BitLaw.bind (BitLaw.uniform_fun (BitLaw.uniform_fun (BitLaw.uniform_ring N K))) fun _ =>
    BitLaw.bind (BitLaw.uniform_fun (BitLaw.uniform_fun (BitLaw.uniform_fun
      (BitLaw.uniform_ring N K)))) fun _ =>
    BitLaw.bind (BitLaw.uniform_ring N K) fun _ => BitLaw.pure _⟩

private theorem simulator_exists (header : List Bool) :
    ∃ M : Machine, ∀ pk : MPK (paramsAt (N := N) n hk) (Fin c.d) (TrapCol k),
      M.run (encodeTuple [header,(publicCodec n hk c).enc pk]) =
        (simulatorCiphertext hk c n).map fun ct => encodeTuple [(Encryption.ciphertextCodec hk c n).enc ct] := by
  classical
  obtain ⟨m, g, hg⟩ := uniform_coins hk c n
  obtain ⟨M,hM⟩ := Machine.exists_finiteAlg
    (fun pk => [header,(publicCodec n hk c).enc pk])
    (fun a b h => (publicCodec n hk c).inj (by simpa using h))
    m (fun _ w => [(Encryption.ciphertextCodec hk c n).enc (g w)])
  exact ⟨M,fun pk => by rw [hM pk,hg,PMF.map_comp]; rfl⟩

noncomputable def simulator (S : ℕ) (hS : 0 < S) (n : ℕ) : Machine :=
  let m := parameterIndex S n
  (simulator_exists (N := degree m) (K := modulusBits m) (k := digits m) (digit_capacity m) (config m (predicateBound S n)) n
    (PE.paramsWord (Growing.univ S hS n) (linearUseParams n))).choose

/-- The machine used by the ideal experiment realizes exactly the final hybrid on every public key. -/
theorem simulate_law (S : ℕ) (hS : 0 < S) (n : ℕ) :
    let m := parameterIndex S n
    let hk := digit_capacity m
    let c := config m (predicateBound S n)
    ∀ pk, PE.simulate (Growing.univ S hS n) (linearUseParams n) (simulator S hS n)
        ((publicCodec n hk c).enc pk) =
      (simulatorCiphertext hk c n).map (Encryption.ciphertextCodec hk c n).enc := by
  intro m hk c pk
  unfold PE.simulate simulator
  rw [(simulator_exists hk c n _).choose_spec pk,PMF.map_comp]
  congr 1
  funext ct
  change (decodeTuple 1 (encodeTuple [(Encryption.ciphertextCodec hk c n).enc ct])).getD 0 [] = _
  exact congrArg (fun out : List (List Bool) => out.getD 0 [])
    (decodeTuple_encodeTuple [(Encryption.ciphertextCodec hk c n).enc ct])

end AdvancedEncryption.RingBTVW.LayerProgram
