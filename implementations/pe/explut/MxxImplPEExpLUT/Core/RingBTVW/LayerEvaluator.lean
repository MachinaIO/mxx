import SigabaNeoStd.Lattices.ProgAlgo.SpecT
import MxxImplPEExpLUT.Core.RingBTVW.LayerReadRegisters
import SigabaNeoStd.Lattices.ProgAlgo.ValRegRP
import SigabaNeoStd.Lattices.ProgAlgo.SLPPK
import SigabaNeoStd.Lattices.Algo.SLPWords

/-! Execution of a growing register stream by the RingBTVW homomorphic NAND evaluator. -/
namespace AdvancedEncryption.RingBTVW.LayerProgram

open SigabaNeo.Lattices SigabaNeo.Lattices.Algo SigabaNeo.Encode SigabaNeo.Tape.ValVM
open PE.BranchingProgram

/-- From the initialized input bundle store, the register VM returns the homomorphic
evaluation of the compiled predicate on the final output wire. -/
theorem eval_homomorphic {S n V N K : ℕ} (e : RegisterExecution S n)
    {f : List Bool → List Bool → List Bool}
    (hf : ∀ a b, a.length = V → b.length = V → (f a b).length = V)
    (hN : 0 < N) (one : List Bool) (h1 : one.length = V)
    (input : Input n → BI N (K+1) → List Bool) (hin : ∀ i b, (input i b).length = V) (w : St)
    (hD : RegData ((Enum.list (α := BI N (K+1))).length*V) (operandWidth S n) (cstW V f N K one)
      (cstW V f N K one :: (List.finRange (n*8)).map (fun i => bw (input i)) ++
        List.replicate (operandWidth S n - n*8) (cstW V f N K one)) (rpSP e.code) w)
    (hc : NCtx V K N one (fV V f one one) w)
    (hg : w GST = (cstW V f N K one :: (List.finRange (n*8)).map (fun i => bw (input i)) ++
        List.replicate (operandWidth S n - n*8) (cstW V f N K one)).flatten)
    (stream : w GS = (RP.rpW (operandWidth S n) e.code))
    (count : (w GCNT).length = e.code.length) :
    exec V f (rloopC nandC) w OUTW =
      bw (fhatV one (fV V f) input (enumT N (K+1)) (enumO N (K+1)) (gvExp (2^K)) (2^K)
        e.predicate.1 e.predicate.2) := by
  obtain ⟨ins, hl, hd⟩ := e.last
  have h := outw_rloopC_nand hf hN h1 hin e.code e.fits
    w hD hc hg stream count hl
  rw [hd] at h
  exact h


open SigabaNeo.Tape SigabaNeo.Tape.Prog

private def gateTape (i : Fin 65) : Fin 132 := ⟨i.val, by omega⟩

private theorem gateTape_injective : Function.Injective gateTape :=
  fun _ _ eq => Fin.ext (congrArg (fun x : Fin 132 => x.val) eq)

/-- Close each NAND call with blank scratch bounds for the next register step. -/
private def gateScratch := (List.finRange 65).filter fun i => 12 ≤ i.val

private def cleanGate := gateScratch.foldl (fun p i => p ⨾ clr i) nandP

private theorem run_clean {k : ℕ} (tapes : List (Fin k)) (p : Prog k) (s : Store k)
    (blank : ∀ i ∈ tapes, p.run s i = []) :
    (tapes.foldl (fun q i => q ⨾ clr i) p).run s = p.run s := by
  induction tapes generalizing p with
  | nil => rfl
  | cons i rest ih =>
    have eq : (p ⨾ clr i).run s = p.run s := by
      rw [run_seq,run_clear,← blank i List.mem_cons_self,Function.update_eq_self]
    rw [List.foldl_cons, ih, eq]
    intro j hj
    rw [eq]
    exact blank j (List.mem_cons_of_mem _ hj)

/-- The evaluator calls the public BGG+ NAND on the first 65 step tapes. -/
def publicGate : SigabaNeo.Tape.Prog 132 := Prog.map gateTape cleanGate

def publicGatePre (N K k : ℕ) (s : Store 132) := NandPre N K k (s ∘ gateTape)

theorem publicGate_step (N K k : ℕ) :
    VStep publicGate (2*k*(N*K)) (nandPKW N K k) (publicGatePre N K k) := by
  have step := stepSpec_nandP N K k
  refine ⟨(show cleanGate.NoGrow by decide +kernel).map _, ?_, ?_, step.len⟩
  · intro s i hi word h
    let j : Fin 65 := ⟨i.val, by omega⟩
    have eq : Function.update s i word ∘ gateTape = Function.update (s ∘ gateTape) j word := by
      funext u
      by_cases same : u = j
      · subst u
        simp [Function.comp_apply, gateTape, j]
      · have ne : gateTape u ≠ i := fun e => same (Fin.ext (congrArg (fun x : Fin 132 => x.val) e))
        simp [Function.comp_apply,Function.update_of_ne ne,Function.update_of_ne same]
    unfold publicGatePre
    rw [eq]
    exact step.pre_upd _ j hi _ h
  · intro s h ha hb
    apply run_map_eq_update gateTape_injective cleanGate s 0
    rw [cleanGate, run_clean, step.run_eq _ h ha hb]
    · rfl
    intro i hi
    have ge : 12 ≤ i.val := (List.mem_filter.mp hi).2 |> of_decide_eq_true
    have ne : i ≠ 0 := fun e => by subst i; contradiction
    rw [step.run_eq _ h ha hb, Function.update_of_ne ne]
    exact h.1 i ge

open SigabaNeo.Tape.Sym SigabaNeo.Tape.Sym.XAst SigabaNeo.Tape.Prog.SpecT

private def gateVariables : List Poly := [pTop, pN, pK, [], [], [], pk]

/-- The sweep length bounds every input or template tape of the public NAND. -/
def GateBudget (ρ : List ℕ) : Prop :=
  let vars := gateVariables.map (pEval ρ)
  ∀ i : Fin 132, bnd vars σNand i ≤ top vars

private def gateOutput := σNand' ++ List.replicate 120 []
private def gateSweeps := pAdd wNand (pC 53)

private theorem publicGate_checked : check 8 publicGate σNand gateOutput gateSweeps = true := by
  decide +kernel

/-- A certified clock for the actual 132-tape placement of the public NAND. -/
def publicGateCert : StepCert GateBudget publicGate where
  σS := σNand
  σS' := gateOutput
  cS := pMul (pSweep pTop) gateSweeps
  θ := gateVariables
  hS := by
    intro ρ budget lengths fits
    let vars := gateVariables.map (pEval ρ)
    obtain ⟨out, _, time⟩ := bounds_of_check publicGate_checked vars fits (fun i => (fits i).trans (budget i))
    refine ⟨fun i => out i (by exact i.isLt), ?_⟩
    change Prog.timeBoundT publicGate lengths ≤ pEval vars (pMul (pSweep pTop) gateSweeps)
    rw [pEval_pMul, pEval_pSweep, pEval_of_isTop (p := pTop) rfl]
    exact time

/-- A concrete sweep length covering all twelve operand and template tapes. -/
def gateSweep (N K k : ℕ) := (1+2*k)^2*(1+N)*(1+K)

def gateEnv (N K k : ℕ) := vars (gateSweep N K k) N K 0 0 0 k

theorem gateVariables_eval (N K k : ℕ) :
    publicGateCert.θ.map (pEval (gateEnv N K k)) = gateEnv N K k := by
  simp [publicGateCert, gateVariables, gateEnv, vars, pEval, pTop, pN, pK, pk, mo, mEval]

theorem gateBudget (N K k : ℕ) : GateBudget (gateEnv N K k) := by
  change ∀ i : Fin 132, bnd (publicGateCert.θ.map _) σNand i ≤ top (publicGateCert.θ.map _)
  rw [gateVariables_eval]
  rintro ⟨_ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | j,h⟩ <;>
    simp [gateEnv, vars, bnd, aGet, σNand, pTop, pN, pK, pNK, p2kNK, pk, p2k, p2kN,
      p4kkNK, pC, mo, pEval, mEval, top, gateSweep] <;> ring_nf <;> omega

private theorem scratch_and_templates : ∀ i : Fin 132, i ≠ 0 →
    aGet gateOutput i.val = aGet σNand i.val := by decide +kernel

/-- Every checked gate exits within the next gate's input bounds, on all 132 tapes. -/
theorem publicGate_preserves_budget (N K k : ℕ) (l : Fin 132 → ℕ)
    (fit : l ≤ bnd (gateEnv N K k) σNand) :
    publicGate.lenBoundT l ≤ bnd (gateEnv N K k) σNand := by
  have ok := gateBudget N K k
  have bound := publicGateCert.hS _ ok
  rw [gateVariables_eval] at bound
  have out := (bound l fit).1
  intro i
  apply (out i).trans
  by_cases zero : i = 0
  · subst i
    have width := ok (1 : Fin 132)
    change bnd (publicGateCert.θ.map _) σNand (1 : Fin 132) ≤ top (publicGateCert.θ.map _) at width
    rw [gateVariables_eval] at width
    change pEval _ p2kNK ≤ pEval _ pTop
    rw [pEval_of_isTop (p := pTop) rfl]
    exact width
  · change pEval _ (aGet gateOutput i.val) ≤ pEval _ (aGet σNand i.val)
    rw [scratch_and_templates i zero]

private abbrev rowBits (N K : ℕ) := 2*(K+1)*(N*K)
private abbrev publicNand (N K : ℕ) := nandPKW N K (K+1)

/-- On initialized tapes, the compiled register program writes the homomorphic result
using the executable public-key NAND for every gate. -/
theorem run_public_evaluator {S n N K : ℕ} (e : RegisterExecution S n)
    (s : Store 132)
    (pre : publicGatePre N K (K+1) s) (empty : ∀ i : Fin 132, i.val < 3 → s i = [])
    (hN : 0 < N) (one : List Bool) (h1 : one.length = (rowBits N K))
    (input : Input n → BI N (K+1) → List Bool) (hin : ∀ i b, (input i b).length = (rowBits N K)) (w : St)
    (hD : RegData ((Enum.list (α := BI N (K+1))).length*(rowBits N K)) (operandWidth S n) (cstW (rowBits N K) (publicNand N K) N K one)
      (cstW (rowBits N K) (publicNand N K) N K one :: (List.finRange (n*8)).map (fun i => bw (input i)) ++
        List.replicate (operandWidth S n - n*8) (cstW (rowBits N K) (publicNand N K) N K one)) (rpSP e.code) w)
    (hc : NCtx (rowBits N K) K N one (fV (rowBits N K) (publicNand N K) one one) w)
    (hg : w GST = (cstW (rowBits N K) (publicNand N K) N K one :: (List.finRange (n*8)).map (fun i => bw (input i)) ++
        List.replicate (operandWidth S n - n*8) (cstW (rowBits N K) (publicNand N K) N K one)).flatten)
    (stream : w GS = (RP.rpW (operandWidth S n) e.code))
    (count : (w GCNT).length = e.code.length) :
    Prog.run (XProg.flat (compileA publicGateCert (rloopC nandC)).toX)
      (ValVM.enc s (rowBits N K) w) (tWd OUTW) =
      bw (fhatV one (fV (rowBits N K) (publicNand N K)) input (enumT N (K+1)) (enumO N (K+1)) (gvExp (2^K)) (2^K)
        e.predicate.1 e.predicate.2) := by
  have step := publicGate_step N K (K+1)
  rw [run_flat_compileA publicGateCert step pre (empty 0 (by decide)) (empty 1 (by decide))
    (empty 2 (by decide)), enc_tWd]
  exact eval_homomorphic e step.len hN one h1 input hin w hD hc hg stream count

/-- With the encoded public input rows, each word in the evaluator's output bundle
is exactly the corresponding public row in the scheme's key-matrix sum. -/
theorem public_bundle_rows {S n N K : ℕ} (e : RegisterExecution S n)
    (hk : 2^K < 2^(K+1))
    (Bj : Input n × BI N (K+1) → Matrix (Fin 1) (Fin 2 × Fin (K+1)) (Rq N K)) :
    let pred := e.predicate
    let P := fhatSLP (N := N) hk pred.1 pred.2
    bw (fhatV (gadW N K (K+1)) (fV (rowBits N K) (publicNand N K))
        (fun i b => rowW N K (K+1) (Bj (i,b))) (enumT N (K+1)) (enumO N (K+1))
        (gvExp (2^K)) (2^K) pred.1 pred.2) =
      bw (fun b => rowW N K (K+1) (slpPK (topBin N K (K+1) hk.le) Bj P.1 (P.2 b))) := by
  dsimp only
  congr 1
  funext b
  let P := fhatSLPL (enumT N (K+1)) (enumO N (K+1)) (gvExp (2^K)) (2^K)
    e.predicate.1 e.predicate.2
  let inp := fun i => rowW N K (K+1) (Bj i)
  have width : ∀ i, (inp i).length = rowBits N K := fun i => by simp [inp, rowBits, rowW, length_matW]
  have gadget : (gadW N K (K+1)).length = rowBits N K := length_gadW _ _ _
  have shadow := valueOf_fhatSLPL (gadW N K (K+1)) (fV (rowBits N K) (publicNand N K))
    inp (enumT N (K+1)) (enumO N (K+1)) (gvExp (2^K)) (2^K)
    e.predicate.1 e.predicate.2 b
  rw [← shadow, valueOf_fV (publicGate_step N K (K+1)).len inp _ width gadget]
  rw [fhatSLP_eq_L]
  exact slpPKW_enc hk.le Bj P.1 (P.2 b)

end AdvancedEncryption.RingBTVW.LayerProgram
