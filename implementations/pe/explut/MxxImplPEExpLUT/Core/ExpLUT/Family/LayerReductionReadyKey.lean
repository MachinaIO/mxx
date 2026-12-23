import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionPacketStream
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionQueryCopies

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
open SigabaNeo SigabaNeo.Lattices SigabaNeo.Lattices.Algo SigabaNeo.Lattices.Algo.NegaG SigabaNeo.Tape
  SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog PE.BranchingProgram
set_option backward.isDefEq.respectTransparency false

/-- Public, size-dependent registers for evaluating all slabs of a query. -/
noncomputable def rowTemplates (D : Dims) (b : ℕ) : St := fun j =>
  if j = rTK then List.replicate D.K false else
  if j = rTK1 then List.replicate (D.K-1) false else
  if j = rZ then encRM D.N D.K 0 else
  if j = rT2K then List.replicate (2*D.K) false else
  if j = rTKNK then encL D.N D.K (List.replicate D.K 0) else
  if j = rT2KNK then encL D.N D.K (List.replicate (2*D.K) 0) else
  if j = rT4KNK then encL D.N D.K (List.replicate (2*(2*D.K)) 0) else
  if j = rTb then List.replicate D.b false else
  if j = rBit1 then [false] else
  if j = seTRec then List.replicate ((32*D.K^3+12*D.K)*(D.N*D.K)) false else
  if j = rTW then List.replicate (2^D.b) false else
  if j = rKc then List.replicate (gD D) false else
  if j = rOne then encRM D.N D.K 1 else
  if j = rMu0 then encRM D.N D.K (xInvG (ZMod D.q) D.N) else
  if j = rT4K then List.replicate (4*D.K) false else
  if j = rTtab then List.replicate (b*2^b) false else
  if j = rXc then encRM D.N D.K (monoX D.N ^ (2^b-1)) else
  if j = rTe then List.replicate b false else
  if j = seLoopC then List.replicate (seRestL D).length false else []

private theorem row_const (D : Dims) (b : ℕ) :
    SeConst (rowTemplates D b) (gD D) D.b (2^D.b) (b*2^b) b (xInvG (ZMod D.q) D.N) (monoX D.N ^ (2^b-1)) := by
  constructor <;> first | (constructor <;> rfl) | rfl | simp [rowTemplates]

def stageRows (D : Dims) (b : ℕ) : Code :=
  .seq (queryCopies b (seRestL D).length) (.cp rAinS 2)

noncomputable def staged (D : Dims) (b : ℕ) (query stream : List Bool) : St :=
  Function.update (Function.update (rowTemplates D b) rCs query) 2 stream

private theorem query_frame (b m : ℕ) (r : Fin 64) (h : r ≠ 0 ∧ r ≠ 1 ∧ r ≠ rCs) :
    (queryCopies b m).writes r = false := by
  simp only [queryCopies,repAppC,Code.writes,natC_writes_eq]; revert r; decide

private theorem stage_ready (D : Dims) {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1))
    (s : Raw D (t+1)) (pk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1)))
    (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin (t+1))) :
    let query := matrixTableWord hS F
    let P := AdvancedEncryption.ExpLUT.progOf s.2.2.2.2.2.2
    let x := fun j => (s.1 j).val
    let stream := encL D.N D.K ((seRestL D).flatMap (sePkOf D hS F pk ct x P))
    let w := staged D (address S) query stream
    let u := exec D.N D.K (stageRows D (address S)) w
    SimKeyIn D hS F pk ct x P (u rCs) u := by
  intro query P x stream w u
  let b := address S
  let m := (seRestL D).length
  let q := exec D.N D.K (queryCopies b m) w
  have preserved (j : Fin 64) (hj : j ≠ 0 ∧ j ≠ 1 ∧ j ≠ rCs) : q j = w j :=
    exec_writes _ _ _ (query_frame b m j hj)
  have copy (j : Fin 64) (hj : j ≠ rAinS) : u j = q j := Function.update_of_ne hj _ _
  have stable (j : Fin 64) (hj : 3 < j.val) : u j = rowTemplates D b j := by
    have ne : j ≠ 0 ∧ j ≠ 1 ∧ j ≠ rCs ∧ j ≠ 2 := by
      refine ⟨?_,?_,?_,?_⟩ <;> intro e <;> subst j <;> simp at hj
    rw [copy j ne.1,preserved j ⟨ne.1,ne.2.1,ne.2.2.1⟩]
    exact (Function.update_of_ne ne.2.2.2 _ _).trans (Function.update_of_ne ne.2.2.1 _ _)
  refine ⟨(row_const D b).of_frame (fun j hj => stable j (by simp [seConstR] at hj; omega)),?_,rfl,?_,?_⟩
  · change Function.update q rAinS (q 2) rAinS = stream
    rw [Function.update_self,preserved 2 (by decide)]
    exact Function.update_self ..
  · intro k hk
    rw [copy rCs (by decide)]
    exact queryCopies_blocks D hS F m w (by rfl) (by simp [w,staged,query]) k hk
  · rw [stable seLoopC (by decide)]
    simp [rowTemplates]

noncomputable def readyKey (d : Dims) (S t : ℕ) : XProg 107 :=
  .seq (.frame rowBank (compile (stageRows d (address S))))
    (packetKey d S t (boxBits (address S) (t+1)) (acceptRadius (address S) (t+1)))

theorem readyKey_wf (d : Dims) (S t : ℕ) : (readyKey d S t).WF :=
  ⟨wf_compile _ ⟨queryCopies_wf ..,trivial⟩,packetKey_wf ..⟩

theorem readyKey_law (S t : ℕ) (hS : 0 < S) (s : Raw (dimensions (address S) (t+1)) (t+1))
    (i : CInst (dimensions (address S) (t+1))) (F : Growing.Program S (t+1)) :
    let D := dimensions (address S) (t+1)
    let v := PublicEntry.sampledView S t s
    let pk := (mpkEncAt D (t+1)).enc v.1
    let query := matrixTableWord hS F
    let stream := encL D.N D.K ((seRestL D).flatMap (sePkOf D hS F v.1 v.2 (fun j => (s.1 j).val)
      (AdvancedEncryption.ExpLUT.progOf s.2.2.2.2.2.2)))
    let w := staged D (address S) query stream
    ∀ outer : Store 107, (fun j => outer (rowBank j)) = MVM.enc D.N D.K w →
      outer 105 = pk → outer 106 = query →
      ((readyKey D S t).law outer).map (fun out => pk ++ out (rowBank (tR 19))) =
        (rawSpec S t hS i).key s (predicateWord hS (t+1) F) := by
  intro D v pk query stream w outer bank hpk hquery
  let u := exec D.N D.K (stageRows D (address S)) w
  let v' := embedF rowBank outer (MVM.enc D.N D.K u)
  have outside (j : Fin 107) (hj : 105 ≤ j.val) : v' j = outer j := by
    rcases embedF_cases rowBank outer (MVM.enc D.N D.K u) j with h | ⟨k,he,_⟩
    · exact h.2
    · have same : k.val = j.val := congrArg Fin.val he
      omega
  rw [readyKey,XProg.law_seq,XProg.law_frame,bank,law_compile D.N_pos D.K_pos,PMF.pure_map,PMF.pure_bind]
  exact packetKey_law S t hS s i F (u rCs) u v' (stage_ready D hS F s v.1 v.2)
    (by funext; simp [v',D]) ((outside 105 (by decide)).trans hpk) ((outside 106 (by decide)).trans hquery)

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
