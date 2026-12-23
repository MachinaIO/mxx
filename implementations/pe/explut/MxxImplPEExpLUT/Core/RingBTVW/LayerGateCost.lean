import SigabaNeoStd.Lattices.ProgAlgo.ValCost
import MxxImplPEExpLUT.Core.RingBTVW.LayerEvaluator
import MxxImplPEExpLUT.Core.RingBTVW.LayerSetupCost

namespace AdvancedEncryption.RingBTVW.LayerProgram

open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.Sym SigabaNeo.Tape.Prog.SpecT Family

/-- The public NAND inside each register step, including the ring arithmetic on the tape
machine. The sweep accounts for the largest template as well as its two operand words. -/
theorem publicGate_clock_degree (S : ℕ) (lengths : ℕ → Fin 132 → ℕ)
    (fits : ∀ n, let m := parameterIndex S n
      lengths n ≤ bnd (gateEnv (degree m) (modulusBits m) (digits m)) σNand) :
    PolyCost (fun n => publicGate.timeBoundT (lengths n)) 26 := by
  let m := parameterIndex S
  let env := fun n => gateEnv (degree (m n)) (modulusBits (m n)) (digits (m n))
  have sweep : PolyCost (fun n => gateSweep (degree (m n)) (modulusBits (m n)) (digits (m n))) 10 :=
    ((((PolyCost.const 1).add ((PolyCost.const 2).mul (digits_upper S))).pow 2).mul
      ((PolyCost.const 1).add (ring_upper S))).mul ((PolyCost.const 1).add (width_upper S))
  have varsDegree : Degrees env [10,4,2,0,0,0,2] :=
    .cons sweep (.cons (ring_upper S) (.cons (width_upper S) (.cons (PolyCost.const 0)
      (.cons (PolyCost.const 0) (.cons (PolyCost.const 0) (.cons (digits_upper S) .nil))))))
  have upper := varsDegree.polyCost publicGateCert.cS
  apply (upper.weaken (show pDegree [10,4,2,0,0,0,2] publicGateCert.cS ≤ 26 by decide +kernel)).mono
  intro n
  have sound := publicGateCert.hS (env n) (gateBudget (degree (m n)) (modulusBits (m n)) (digits (m n)))
  rw [show publicGateCert.θ.map (pEval (env n)) = env n from gateVariables_eval _ _ _] at sound
  exact (sound (lengths n) (fits n)).2

open SigabaNeo.Tape.ValVM SigabaNeo.Tape.Prog in
/-- Compose the public NAND clock and scratch invariant through the whole register loop.
The logical word bounds include the register stream, counter and bundle store. -/
theorem registerLoop_clock (N K k : ℕ) (B : Fin 120 → ℕ)
    (valid : validB (bnd (gateEnv N K k) σNand (0 : Fin 132)) B (rloopC nandC) = true) :
    let env := gateEnv N K k
    let bs := bnd env σNand (k := 132)
    let V := 2*k*(N*K)
    let bound := encB bs V B
    Inv (compileA publicGateCert (rloopC nandC)).toX bound
      (costC bs V (pEval env publicGateCert.cS) (supB bound) B (rloopC nandC)) := by
  intro env bs V bound
  have operands : V = bs 1 ∧ V = bs 2 := by
    simp [V,bs,env,gateEnv,bnd,σNand,aGet,p2kNK,mo,vars,pEval,mEval]
    ring
  apply inv_compileA publicGateCert bs V _ _ B operands.1.le operands.2.le _ _ le_rfl _ valid
  · intro l fit
    have h := publicGateCert.hS _ (gateBudget N K k)
    rw [gateVariables_eval] at h
    exact (h l fit).2
  · exact publicGate_preserves_budget N K k

end AdvancedEncryption.RingBTVW.LayerProgram
