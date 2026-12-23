import MxxPEPrimitive.PECore.Experiment

namespace AdvancedEncryption.PE

open SigabaNeo

/-- A run whose output word is the tuple of `outs v`, for `v` from a law `μ`. -/
theorem run_of_machine {Alg : Type} {sig : Alg → AlgSig} (impl : Impl sig) (a : Alg)
    (pw : List Bool) (xs : List (List Bool)) {β : Type} (μ : PMF β)
    (outs : β → List (List Bool)) (hlen : ∀ v, (outs v).length = (sig a).outputs.length)
    (h : (impl.machine a).run (encodeTuple (pw :: xs)) = μ.map fun v => encodeTuple (outs v)) :
    impl.run a pw xs = μ.map outs := by
  unfold Impl.run
  rw [h, PMF.map_comp]
  congr 1
  funext v
  simp only [Function.comp_apply, ← hlen v, decodeTuple_encodeTuple]

end AdvancedEncryption.PE
