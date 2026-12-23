import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionReadyKey

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup.KeyMaterial
open SigabaNeo SigabaNeo.Encode SigabaNeo.Tape PE.TapeBanks PE.BranchingProgram AdvancedEncryption.ExpLUT.Prog

private abbrev blank (k : ℕ) : Store k := fun _ => []
private abbrev pub (v : List Bool) := banks (![v,[],[]] : Store 3) (blank 355)
private abbrev save (attr query : List Bool) (tmp : Store 3) := banks (![attr,query] : Store 2) tmp

/-- Input and output ports for the deterministic preparation of a valid query. -/
abbrev input (raw query : List Bool) : Store 363 := banks (pub raw) (save [] query (blank 3))
abbrev output (pk attr query stream : List Bool) : Store 363 := banks (pub pk) (save attr query ![stream,[],[]])

private abbrev rawPort : Fin 358 := Fin.castAdd 355 (0 : Fin 3)
private abbrev accPort : Fin 358 := Fin.castAdd 355 (1 : Fin 3)
private abbrev scratchRaw : Fin 355 := Fin.castAdd 105 (Fin.castAdd 247 (0 : Fin 3))
private abbrev tmpPort : Fin 5 := Fin.natAdd 2 (0 : Fin 3)

private def prepare (n : ℕ) : Tape.Prog 363 :=
  (Tape.Prog.cp (Fin.natAdd 358 tmpPort) (Fin.castAdd 5 rawPort)).seq <|
    (second 358 ((Tape.Prog.appendP (Fin.castAdd 3 (0 : Fin 2)) tmpPort (8*n)).seq
      (.prim (.clear tmpPort)))).seq
    (first 5 (Tape.Prog.cp (Fin.natAdd 3 scratchRaw) rawPort))

private theorem prepare_run (D : Dims) (n : ℕ) (s : Raw D n) (query : List Bool) :
    let raw := (wordEnc D n).enc s
    (prepare n).run (input raw query) = PacketStream.state raw (Growing.encAttribute n s.1) query [] := by
  intro raw
  let attr := Growing.encAttribute n s.1
  have take : raw.take (8*n) = attr := by
    change (((attributeEnc n).enc s.1) ++ _).take _ = _
    exact List.take_left' ((attributeEnc n).length s.1)
  have tmp : Function.update (save [] query (blank 3)) tmpPort (pub raw rawPort) =
      save [] query ![raw,[],[]] := by funext j; fin_cases j <;> rfl
  have fill : (Tape.Prog.appendP (Fin.castAdd 3 (0 : Fin 2)) tmpPort (8*n)).run (save [] query ![raw,[],[]]) =
      save attr query ![raw.drop (8*n),[],[]] := by
    rw [Tape.Prog.run_appendP (by decide)]
    funext j; fin_cases j <;> first | rfl | exact (List.nil_append _).trans take
  have clear : (Tape.Prog.prim (.clear tmpPort)).run (save attr query ![raw.drop (8*n),[],[]]) =
      save attr query (blank 3) := by rw [Tape.Prog.run_clear]; funext j; fin_cases j <;> rfl
  rw [prepare,Tape.Prog.run_seq,copy_to_second,tmp,Tape.Prog.run_seq,second_run,Tape.Prog.run_seq,fill,clear,
    first_run,copy_to_second]
  apply congrArg (fun v => banks (banks _ v) _)
  exact storeRaw raw

private def resetPublic : Tape.Prog 358 :=
  (first 355 (.prim (.clear (1 : Fin 3)))).seq (second 3 (setTapes (blank 355) (List.finRange 355)))

private def finish : Tape.Prog 363 :=
  (Tape.Prog.cp (Fin.natAdd 358 tmpPort) (Fin.castAdd 5 accPort)).seq (first 5 resetPublic)

private theorem finish_run (raw attr query stream : List Bool) :
    finish.run (PacketStream.state raw attr query stream) = output raw attr query stream := by
  rw [finish,Tape.Prog.run_seq,copy_to_second,first_run,resetPublic,Tape.Prog.run_seq,first_run,
    Tape.Prog.run_clear,second_run,setTapes_run]
  have left : Function.update (![raw,stream,[]] : Store 3) 1 [] = ![raw,[],[]] := by funext j; fin_cases j <;> rfl
  rw [left]
  simp only [List.mem_finRange,ite_true]
  apply congrArg (banks (pub raw))
  funext j; fin_cases j <;> rfl

noncomputable def program (D : Dims) (S t : ℕ) : Tape.Prog 363 :=
  (prepare (t+1)).seq ((PacketStream.packets D S t).seq (finish.seq
    (first 5 (publicProgram D (t+1) (publicMiddle D (t+1) S)))))

theorem run (S t : ℕ) (hS : 0 < S) (F : Growing.Program S (t+1))
    (s : Raw (dimensions (address S) (t+1)) (t+1)) (i : CInst (dimensions (address S) (t+1))) :
    let D := dimensions (address S) (t+1)
    let v := PublicEntry.sampledView S t s
    let stream := MVM.encL D.N D.K ((seRestL D).flatMap (sePkOf D hS F v.1 v.2
      (fun j => (s.1 j).val) (AdvancedEncryption.ExpLUT.progOf s.2.2.2.2.2.2)))
    (program D S t).run (input ((wordEnc D (t+1)).enc s) (matrixTableWord hS F)) =
      output ((mpkEncAt D (t+1)).enc v.1) (Growing.encAttribute (t+1) s.1) (matrixTableWord hS F) stream := by
  intro D v stream
  rw [program,Tape.Prog.run_seq,prepare_run,Tape.Prog.run_seq,PacketStream.packets_run S t hS F s [],
    List.nil_append,Tape.Prog.run_seq,finish_run,first_run,publicKey_run S t hS s i]
  rfl

theorem program_ok (D : Dims) (S t : ℕ) : Deterministic (program D S t) := by
  have start : Deterministic (prepare (t+1)) :=
    (Deterministic.prim _).seq ((Deterministic.right _ (Deterministic.seq
      ⟨Tape.Prog.wf_appendP ..,Tape.Prog.coinFree_appendP ..⟩ (Deterministic.prim _))).seq ((Deterministic.prim _).left _))
  have reset : Deterministic resetPublic := ((Deterministic.prim _).left _).seq
    (Deterministic.right _ ⟨setTapes_wf ..,setTapes_det ..⟩)
  have stop : Deterministic finish := (Deterministic.prim _).seq (reset.left _)
  exact start.seq ((PacketStream.packets_ok D S t).seq (stop.seq ((publicKey_cert ..).left _)))

theorem program_size (S : ℕ) {a e : ℕ} {bound : ℕ → ℕ}
    (pub : PolyCost (fun t => (publicProgram (dimensions (address S) (t+1)) (t+1)
      (publicMiddle (dimensions (address S) (t+1)) (t+1) S)).size) a)
    (budget : PolyCost bound e)
    (part : ∀ t r p, (PacketStream.emit (dimensions (address S) (t+1)) S t r p).size ≤ bound t) :
    ∃ d, PolyCost (fun t => (program (dimensions (address S) (t+1)) S t).size) d := by
  let k := PolyCost.const
  have prep : PolyCost (fun t => (prepare (t+1)).size) 1 := by
    let attr := (k 8).mul PolyCost.index.succIndex
    apply ((k 108).add ((k 60).mul (((k 2).mul attr).add (k 1)))).mono
    intro t
    let p := Tape.Prog.appendP (Fin.castAdd 3 (0 : Fin 2)) tmpPort (8*(t+1))
    have size := Tape.Prog.size_le_pcount p (Tape.Prog.loopFree_appendP ..)
    simp only [p,Tape.Prog.pcount_appendP] at size
    simp only [prepare,Tape.Prog.size_seq,second,first,Tape.Prog.size_map]
    change 36+((p.size+36)+36) ≤ 108+60*(2*(8*(t+1))+1)
    dsimp only [p]; omega
  let stream := ((k 36).add ((PacketStream.count_degree S).mul budget)).mono
    (fun t => PacketStream.packets_size _ S t _ (part t))
  let total := prep.add (stream.add ((k finish.size).add pub))
  exact ⟨_,total.mono fun t => by simp only [program,first,Tape.Prog.size_map,Tape.Prog.size_seq]; exact le_rfl⟩

theorem size_degree (S : ℕ) : ∃ d, PolyCost (fun t => (program (dimensions (address S) (t+1)) S t).size) d := by
  obtain ⟨_,_,sz,part⟩ := PacketStream.emit_sizes S (matrixSize_degree S).succIndex
    (fun _ p row c => p.program_size S row c)
  exact program_size S (publicProgram_degree S).succIndex sz part

theorem program_loops (D : Dims) (S t : ℕ) : (program D S t).BoundedLoops matrixDepth := by
  have start : (prepare (t+1)).BoundedLoops matrixDepth :=
    ⟨trivial,.map _ _ (.straight ⟨Tape.Prog.loopFree_appendP ..,trivial⟩),trivial⟩
  have reset : resetPublic.BoundedLoops matrixDepth := ⟨trivial,.map _ _ (.straight (setTapes_loopFree ..))⟩
  exact ⟨start,PacketStream.packets_loops ..,⟨trivial,.map _ _ reset⟩,.map _ _ (publicProgram_loops ..)⟩

/-- Cost to turn the retained raw sample and the current byte tables into the
public key and the complete input stream for the 107-tape key evaluator. -/
theorem resources (S : ℕ) (l : ℕ → Fin 363 → ℕ) {e : ℕ} (input : PolyCost (fun t => supB (l t)) e) :
    let p t := program (dimensions (address S) (t+1)) S t
    ∃ d a, PolyCost (fun t => (p t).timeBoundT (l t)) d ∧
      PolyCost (fun t => supB ((p t).lenBoundT (l t))) a := by
  obtain ⟨_,sz⟩ := size_degree S
  exact ⟨_,_,Tape.Prog.BoundedLoops.family _ (fun _ => program_loops ..) sz l input⟩

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup.KeyMaterial
