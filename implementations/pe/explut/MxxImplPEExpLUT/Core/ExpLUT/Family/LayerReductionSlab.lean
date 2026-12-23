import MxxImplPEExpLUT.Core.ExpLUT.Prog.RedKeySimEB

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Lattices SigabaNeo.Tape SigabaNeo.Tape.MVM PE.BranchingProgram AdvancedEncryption.ExpLUT.Prog
open SigabaNeo.Lattices.Algo.NegaG

/-- Executing all layers on the paired public and simulated data produces a complete
slab of the programmed trapdoor matrix in the VM output register. -/
theorem simulated_slab_run (D : Dims) {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1))
    (hb : D.b = address S) (hn : 2^D.b ≤ D.q)
    (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1))) (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin (t+1)))
    (x : Fin (t+1) → ℕ) (P : AdvancedEncryption.ExpLUT.Prog (setting D) (Wb D) (Jh D) (Fin (t+1)))
    (r : Rest (Wb D) (Jh D) D.K) (w : St) :
    let f := GrowingBP.program hS F
    let h := evalData (helperMap D) mpk ct
    let μ := xInvG (ZMod D.q) D.N
    let bits := seBitsOf D (evalPub (helperMap D) mpk).aut h.aut (seHrOf D P r) (seCrOf D P r) (seRhoOf D P r)
    let start := seSlabL D (slabβ (setting D).row0 P.R0 r)
    let records := seStepsL (fun i d a c => mpk.Ain (f.read i) d a c) (fun i a c => h.Cin (f.read i) a c)
      (fun i => (setting D).E.X ^ f.state x i) (fun i c => seZvOf D P r (f.read i) c)
      (fun i d _ c => seRvOf D P r (f.read i) d c) (fun i => (setting D).E.X ^ (f.state x i + f.w*x (f.read i)))
      (List.range (t+1))
    SeStepIn w (gD D) D.b (2^D.b) (address S*2^address S) bits μ →
    CoefIn (K := D.K) w (address S) (2^D.b) D.b (monoX D.N ^ (2^address S-1)) →
    w rA = encL D.N D.K (matL mpk.A0) → w seSc = encL D.N D.K (seRows start) →
    w rAinS = encL D.N D.K records → w rCs = matrixTableWord hS F →
    exec D.N D.K (seEvalC t) w seSc =
      encL D.N D.K (seRows (seSlabL D (slab (simKey (helperMap D) mpk f ct x P) r))) := by
  intro f h μ bits start records hi hc ha hs hrec hw
  rw [seSlabL_simKey D P r hS F hb mpk ct x]
  exact (exec_seEvalC t (address S) D.N_pos D.K_pos w _ _ _ _ (odd_gD D).pos D.hb hn bits μ _
    hi hc _ _ _ _ _ _ _ start _ [] (length_seSlabL ..) le_rfl (Nat.two_pow_pos _)
    ha hs (by simpa using hrec) hw).2.1

end AdvancedEncryption.ExpLUT.LayerFamily
