import MxxImplPEExpLUT.Core.RingBTVW.LayerGateInput
import SigabaNeoStd.Lattices.ProgAlgo.ValWF
import SigabaNeoStd.Machines.Prog.Lookup

namespace AdvancedEncryption.RingBTVW.LayerProgram

open SigabaNeo SigabaNeo.Lattices SigabaNeo.Lattices.Algo SigabaNeo.Tape SigabaNeo.Tape.XProg
open SigabaNeo.Tape.ValVM Matrix Fresh PE.BranchingProgram

namespace KeyInit

def loaderFrame : Fin 7 ↪ Fin 256 :=
  ⟨![tWd GST,tX0,0,1,2,tX1,tX2], by decide⟩

/-- Emit each fixed tape into its own register; zero templates use a binary-built counter. -/
def emit (i : Fin 256) (w : List Bool) : XProg 256 :=
  if i ≠ tX2 ∧ w = List.replicate w.length false then natP i tX2 w.length
  else .prog (Tape.Prog.putW i w)

private theorem emit_wf (i : Fin 256) (w : List Bool) : (emit i w).WF := by
  unfold emit
  split
  · rename_i h; exact wf_natP h.1.symm _
  · exact Tape.Prog.wf_putW ..

private theorem emit_law (i : Fin 256) (w : List Bool) (s : Store 256) (blank : s tX2 = []) :
    (emit i w).law s = PMF.pure (Function.update s i w) := by
  unfold emit
  split
  · rename_i h; rw [law_natP h.1.symm _ _ blank,← h.2]
  · rw [law_prog,Tape.Prog.law_eq_run_of_coinFree _ (Tape.Prog.coinFree_putW ..),Tape.Prog.run_putW]

def install (fixed : Store 256) : List (Fin 256) → XProg 256
  | [] => .prog (.prim (.copy 0 0))
  | i::is => .seq (emit i (fixed i)) (install fixed is)

private theorem install_wf (fixed : Store 256) : ∀ is, (install fixed is).WF
  | [] => trivial
  | _::is => ⟨emit_wf ..,install_wf fixed is⟩

theorem install_law (fixed : Store 256) (hf : fixed tX2 = []) :
    ∀ is (s : Store 256), s tX2 = [] →
      (install fixed is).law s = PMF.pure (fun i => if i ∈ is then fixed i else s i)
  | [],s,_ => by rw [install,law_prim]; simp [Prim.apply]
  | i::is,s,blank => by
    rw [install,law_seq,emit_law _ _ _ blank,PMF.pure_bind,install_law fixed hf is]
    · congr 1
      funext j
      by_cases e : j = i <;> simp_all
    · by_cases e : tX2 = i <;> simp_all

def fixedTapes := (List.finRange 256).filter (fun i => i != tWd GST && i != tWd GS)

def template (S n N K : ℕ) := ValVM.enc (gateStore N K) (publicRowBits N K)
  (registerWords S n N K (3+n*(S*1020)) [] [])

end KeyInit

open KeyInit

/-- The master word is on tape 253 and the register block on the VM stream tape.
Load the actual public rows, skip the block header, install fixed templates and evaluate. -/
noncomputable def evaluateRows (S n N K : ℕ) (hk : 2^K < 2^(K+1)) (d : ℕ) : XProg 256 :=
  .seq (.frame loaderFrame (bundleLoader S n N K hk d)) <|
  .seq (.prog (.prim (.tail (tWd GS)))) <|
  .seq (install (template S n N K) fixedTapes) (compileA publicGateCert (rloopC nandC)).toX

theorem evaluateRows_wf (S n N K : ℕ) (hk : 2^K < 2^(K+1)) (d : ℕ) :
    (evaluateRows S n N K hk d).WF := by
  refine ⟨bundleLoader_wf .., trivial, install_wf .., wf_compileA publicGateCert ?_ _ ?_⟩
  · apply Tape.Prog.wf_of_wfB; decide +kernel
  · decide +kernel

def evaluatorInput (master block : List Bool) : Store 256 :=
  Function.update (Function.update (fun _ => []) tX0 master) (tWd GS) block

/-- Starting with just the serialized master and the register stream, the tape program
returns the rows of the key-matrix sum for every positive layer count. -/
theorem evaluateRows_law {S t N K : ℕ} (exec : RegisterExecution S (t+1))
    (hN : 0 < N) (hk : 2^K < 2^(K+1)) (c : Conf N K (K+1))
    (pk : MPK (paramsAt (N := N) (t+1) hk) (Fin c.d) (TrapCol (K+1)))
    (e : Matrix (Fin 1) (Fresh.Col (K+1)) (Rq N K)) (r : Rq N K) :
    let P := fhatSLP (N := N) hk exec.predicate.1 exec.predicate.2
    ((evaluateRows S (t+1) N K hk c.d).law (evaluatorInput
      ((masterCodec (t+1) hk c).enc (pk,e,r)) exec.word)).map
      (fun u => u (tWd OUTW)) =
      PMF.pure (bw (fun b => rowW N K (K+1) (slpPK (topBin N K (K+1) hk.le) pk.Bj P.1 (P.2 b)))) := by
  let master := (masterCodec (t+1) hk c).enc (pk,e,r)
  let block := exec.word
  let s := evaluatorInput master block
  let rows := (publicBundles S pk.Bj).flatten
  let fixed := template S (t+1) N K
  let ready := ValVM.enc (gateStore N K) (publicRowBits N K) (publicWordStore exec pk.Bj)
  have first : (.frame loaderFrame (bundleLoader S (t+1) N K hk c.d) : XProg 256).law s =
      PMF.pure (Function.update s (tWd GST) rows) := by
    rw [law_frame, bundleLoader_law hk c pk e r _ rfl rfl (by exact ⟨⟨rfl,rfl,rfl⟩,rfl,rfl⟩),
      PMF.pure_map, RingBTVW.Prog.embedF_upd, RingBTVW.Prog.embedF_comp]
    rfl
  have configured :
      Function.update (Function.update fixed (tWd GST) rows) (tWd GS) block.tail = ready := by
    dsimp only [fixed, template]
    rw [update_tWd,update_tWd, registerWords_update,← exec.length_pos (by omega)]
    rfl
  let loaded := Function.update (Function.update s (tWd GST) rows) (tWd GS) block.tail
  have load : (Tape.Prog.prim (.tail (tWd GS)) : Tape.Prog 256).run
      (Function.update s (tWd GST) rows) = loaded := rfl
  have installReady : (install fixed fixedTapes).law loaded = PMF.pure ready := by
    rw [install_law fixed (by rfl) fixedTapes loaded (by rfl),← configured]
    congr 1
    funext i
    by_cases g : i = tWd GS <;> by_cases d : i = tWd GST <;>
      simp_all [fixedTapes,loaded,Function.update_apply]
  change ((evaluateRows ..).law s).map _ = _
  rw [evaluateRows,law_seq,first,PMF.pure_bind,law_seq,law_prog,
    Tape.Prog.law_eq_run_of_coinFree _ (by rfl),load,PMF.pure_bind,law_seq,installReady,PMF.pure_bind,
    law_eq_run_flat _ (noGrow_flat_compileA publicGateCert (publicGate_step N K (K+1)) _),
    PMF.pure_map, initialized_public_rows exec hN hk pk.Bj]
  rfl

end AdvancedEncryption.RingBTVW.LayerProgram
