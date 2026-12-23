import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionDigit
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyProgramSize

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
open SigabaNeo SigabaNeo.Encode SigabaNeo.Tape PE.TapeBanks AdvancedEncryption.ExpLUT.Prog

private abbrev scratch (raw v : List Bool) : Store 355 :=
  banks (banks (![raw,v,[]] : Store 3) (fun _ : Fin 247 => [])) (fun _ : Fin 105 => [])

private def outputPort : Fin 355 := Fin.castAdd 105 (Fin.castAdd 247 (1 : Fin 3))

private theorem wipeOutput (raw v : List Bool) :
    Function.update (scratch raw v) outputPort [] = scratch raw [] := by
  funext i
  by_cases eq : i = outputPort
  · subst i; rfl
  rw [Function.update_of_ne eq]
  revert eq
  refine Fin.addCases (m := 250) (n := 105) (fun j => ?_) (fun j => ?_) i
  · refine Fin.addCases (m := 3) (n := 247) (fun k => ?_) (fun k => ?_) j
    · fin_cases k <;> intro h <;> first | rfl | exact (h rfl).elim
    · intro _; simp [scratch,banks]
  · intro _; simp [scratch,banks,Fin.addCases_right]

theorem storeRaw (raw : List Bool) :
    Function.update (fun _ : Fin 355 => []) 0 raw = scratch raw [] := by
  funext i
  by_cases eq : i = 0
  · subst i; rfl
  rw [Function.update_of_ne eq]
  revert eq
  refine Fin.addCases (m := 250) (n := 105) (fun j => ?_) (fun j => ?_) i
  · refine Fin.addCases (m := 3) (n := 247) (fun k => ?_) (fun k => ?_) j
    · fin_cases k <;> intro h <;> first | rfl | exact (h rfl).elim
    · intro _; simp [scratch,banks]
  · intro _; simp [scratch,banks,Fin.addCases_right]

theorem appendAcross {a b : ℕ} (i : Fin a) (j : Fin b) (l : Store a) (r : Store b) :
    (Tape.Prog.appendP (Fin.castAdd b i) (Fin.natAdd a j) (r j).length).run (banks l r) =
      banks (Function.update l i (l i ++ r j)) (Function.update r j []) := by
  have sep (x : Fin a) (y : Fin b) : Fin.castAdd b x ≠ Fin.natAdd a y := by
    intro eq; have h := congrArg Fin.val eq; simp at h; omega
  rw [Tape.Prog.run_appendP (sep i j)]
  simp only [banks,Fin.addCases_left,Fin.addCases_right,List.take_length,List.drop_length]
  funext t
  refine Fin.addCases (fun x => ?_) (fun y => ?_) t
  · by_cases eq : x = i
    · subst x; simp [banks,Function.update_of_ne (sep i j)]
    · simp [banks,Function.update_of_ne (sep x j),eq]
  · by_cases eq : y = j
    · subst y; simp [banks,Fin.addCases_right]
    · simp [banks,Function.update_of_ne (sep i y).symm,eq,Fin.addCases_right]

def appendResults {ι : Type} (width : ℕ) (p : ι → Tape.Prog 355) :
    List ι → Tape.Prog (3+355)
  | [] => .prim (.copy 0 0)
  | j::js => (second 3 (p j)).seq ((Tape.Prog.appendP (Fin.castAdd 355 (1 : Fin 3))
    (Fin.natAdd 3 outputPort) width).seq (appendResults width p js))

theorem appendResults_run {ι : Type} (width : ℕ) (p : ι → Tape.Prog 355)
    (word : ι → List Bool) (raw : List Bool) (size : ∀ j, (word j).length = width)
    (eval : ∀ j, (p j).run (scratch raw []) = scratch raw (word j)) :
    ∀ js acc, (appendResults width p js).run (banks ![raw,acc,[]] (scratch raw [])) =
      banks ![raw,acc++js.flatMap word,[]] (scratch raw []) := by
  intro js
  induction js with
  | nil => intro acc; rw [appendResults,Tape.Prog.run_copy,Function.update_eq_self]; simp
  | cons j js ih =>
    intro acc
    rw [appendResults,Tape.Prog.run_seq,second_run,eval,Tape.Prog.run_seq]
    have drain := appendAcross (1 : Fin 3) outputPort (![raw,acc,[]] : Store 3) (scratch raw (word j))
    change (Tape.Prog.appendP _ _ (word j).length).run _ =
      banks (Function.update (![raw,acc,[]] : Store 3) 1 (acc++word j))
        (Function.update (scratch raw (word j)) outputPort []) at drain
    have store : Function.update (![raw,acc,[]] : Store 3) 1 (acc++word j) = ![raw,acc++word j,[]] := by
      funext i; fin_cases i <;> rfl
    rw [size,store,wipeOutput] at drain
    rw [drain,ih,List.flatMap_cons,List.append_assoc]

theorem runPair {k : ℕ} {p q : Tape.Prog k} {u v w : Store k}
    (hp : p.run u = v) (hq : q.run v = w) : (p.seq q).run u = w := by
  rw [Tape.Prog.run_seq,hp,hq]

/-- Initialize the shared input bank, collect fixed-width ring words on the
output tape, then return that tape and erase temporary data. -/
def serializeWords {ι : Type} (width : ℕ) (p : ι → Tape.Prog 355) (js : List ι) :=
  (Tape.Prog.cp (Fin.natAdd 3 (0 : Fin 355)) (Fin.castAdd 355 (0 : Fin 3))).seq
    ((appendResults width p js).seq ((second 3 (setTapes (fun _ : Fin 355 => []) (List.finRange 355))).seq
      (first 355 ((Tape.Prog.cp (0 : Fin 3) 1).seq (.prim (.clear 1))))))

theorem serializeWords_run {ι : Type} (width : ℕ) (p : ι → Tape.Prog 355) (js : List ι)
    (word : ι → List Bool) (raw : List Bool) (size : ∀ j, (word j).length = width)
    (eval : ∀ j, (p j).run (scratch raw []) = scratch raw (word j)) :
    (serializeWords width p js).run (banks ![raw,[],[]] (fun _ => [])) =
      banks ![js.flatMap word,[],[]] (fun _ : Fin 355 => []) := by
  have start := copy_to_second (0 : Fin 3) (0 : Fin 355) (![raw,[],[]] : Store 3) (fun _ => [])
  change _ = banks _ (Function.update (fun _ : Fin 355 => []) 0 raw) at start
  rw [storeRaw] at start
  have entries := appendResults_run width p word raw size eval js []
  rw [List.nil_append] at entries
  have clear := second_run (setTapes (fun _ : Fin 355 => []) (List.finRange 355))
    (![raw,js.flatMap word,[]] : Store 3) (scratch raw [])
  simp [setTapes_run] at clear
  apply runPair start (runPair entries (runPair clear ?_))
  rw [first_run,Tape.Prog.run_seq,Tape.Prog.run_copy,Tape.Prog.run_clear]
  apply congrArg (fun v => banks v (fun _ : Fin 355 => []))
  funext j; fin_cases j <;> rfl

private noncomputable def blocks (D : Dims) (n w : ℕ) : Tape.Prog (3+355) :=
  let collect {ι : Type} [Enum ι] (p : ι → Tape.Prog 355) := appendResults (D.N*D.K) p Enum.list
  let a := collect (fun j : Fin n × Col D.K => first 105 (attributeEntry D n w j.1 j.2))
  let A0 := collect (fun j : Fin 2 × Col D.K => first 105 (initialEntry D n j.1 j.2))
  let Ain := collect (fun j : Fin n × Dig D.K × Fin 2 × Col D.K => inputEntry D n w j.1 j.2.1 j.2.2.1 j.2.2.2)
  let Aaut := collect (fun j : Fin D.b × Dig D.K × Fin 2 × Col D.K => autoEntry D n j.1 j.2.1 j.2.2.1 j.2.2.2)
  a.seq (A0.seq (Ain.seq Aaut))

/-- Append every programmed field from the retained secret, then clear the
working copy of that secret together with all arithmetic scratch tapes. -/
noncomputable def publicMiddle (D : Dims) (n w : ℕ) : Tape.Prog (3+355) :=
  (Tape.Prog.cp (Fin.natAdd 3 (0 : Fin 355)) (Fin.castAdd 355 (0 : Fin 3))).seq
    ((blocks D n w).seq (second 3 (setTapes (fun _ : Fin 355 => []) (List.finRange 355))))

set_option maxHeartbeats 2000000 in
set_option maxRecDepth 8000 in
theorem publicMiddle_run (S t : ℕ) (s : Raw (dimensions (address S) (t+1)) (t+1)) (acc : List Bool) :
    let D := dimensions (address S) (t+1)
    let raw := (wordEnc D (t+1)).enc s
    (publicMiddle D (t+1) S).run (banks ![raw,acc,[]] (fun _ => [])) =
      banks ![raw,acc++middleWord D (programmedKey S t s),[]] (fun _ : Fin 355 => []) := by
  intro D raw
  let pk := programmedKey S t s
  let a (j : Fin (t+1) × Col D.K) := (rEnc D).enc (pk.a j.1 j.2)
  let z (j : Fin 2 × Col D.K) := (rEnc D).enc (pk.A0 j.1 j.2)
  let inp (j : Fin (t+1) × Dig D.K × Fin 2 × Col D.K) := (rEnc D).enc (pk.Ain j.1 j.2.1 j.2.2.1 j.2.2.2)
  let aut (j : Fin D.b × Dig D.K × Fin 2 × Col D.K) := (rEnc D).enc (pk.Aaut j.1 j.2.1 j.2.2.1 j.2.2.2)
  have A := appendResults_run (D.N*D.K) (fun j : Fin (t+1) × Col D.K => first 105 (attributeEntry D (t+1) S j.1 j.2)) a raw
    (fun _ => (rEnc D).length _) (fun j => (first_run ..).trans
      (congrArg (fun v => banks v (fun _ : Fin 105 => [])) (attributeEntry_run S t s j.1 j.2 _))) Enum.list
  have Z := appendResults_run (D.N*D.K) (fun j : Fin 2 × Col D.K => first 105 (initialEntry D (t+1) j.1 j.2)) z raw
    (fun _ => (rEnc D).length _) (fun j => (first_run ..).trans
      (congrArg (fun v => banks v (fun _ : Fin 105 => [])) (initialEntry_run S t s j.1 j.2 _))) Enum.list
  have I := appendResults_run (D.N*D.K) (fun j : Fin (t+1) × Dig D.K × Fin 2 × Col D.K => inputEntry D (t+1) S j.1 j.2.1 j.2.2.1 j.2.2.2) inp raw
    (fun _ => (rEnc D).length _) (fun j => inputEntry_run S t s j.1 j.2.1 j.2.2.1 j.2.2.2 _ _) Enum.list
  have H := appendResults_run (D.N*D.K) (fun j : Fin D.b × Dig D.K × Fin 2 × Col D.K => autoEntry D (t+1) j.1 j.2.1 j.2.2.1 j.2.2.2) aut raw
    (fun _ => (rEnc D).length _) (fun j => autoEntry_run S t s j.1 j.2.1 j.2.2.1 j.2.2.2 _) Enum.list
  have start := copy_to_second (0 : Fin 3) (0 : Fin 355) (![raw,acc,[]] : Store 3) (fun _ => [])
  change _ = banks _ (Function.update (fun _ : Fin 355 => []) 0 raw) at start
  rw [storeRaw] at start
  have entries := runPair (A acc) (runPair (Z _) (runPair (I _) (H _)))
  have clear (v : Store 3) := second_run (setTapes (fun _ : Fin 355 => []) (List.finRange 355)) v (scratch raw [])
  simp only [setTapes_run] at clear
  apply (runPair start (runPair entries (clear _))).trans
  simp [middleWord,matE,vecE,Enum.list,FixedEnc.fun,FixedEnc.encList,List.product,List.flatMap_assoc,
    List.flatMap_map,List.append_assoc,a,z,inp,aut,pk]

/-- The physical public-key routine returns the exact response of the adaptive
reduction for every circular instance and every sampled secret. -/
theorem publicKey_run (S t : ℕ) (hS : 0 < S) (s : Raw (dimensions (address S) (t+1)) (t+1))
    (i : CInst (dimensions (address S) (t+1))) :
    let D := dimensions (address S) (t+1)
    (publicProgram D (t+1) (publicMiddle D (t+1) S)).run
      (banks ![(wordEnc D (t+1)).enc s,[],[]] (fun _ => [])) =
      banks ![(rawSpec S t hS i).pub s,[],[]] (fun _ : Fin 355 => []) :=
  publicProgram_run S t hS s _ _ (publicMiddle_run S t s) i

theorem appendResults_cert {ι : Type} (width : ℕ) (p : ι → Tape.Prog 355)
    (h : ∀ i, Deterministic (p i)) (js : List ι) : Deterministic (appendResults width p js) := by
  induction js with
  | nil => exact Deterministic.prim _
  | cons j js ih =>
    exact (Deterministic.right _ (h j)).seq (Deterministic.seq
      ⟨Tape.Prog.wf_appendP ..,Tape.Prog.coinFree_appendP ..⟩ ih)

theorem serializeWords_cert {ι : Type} (width : ℕ) (p : ι → Tape.Prog 355) (js : List ι)
    (h : ∀ i, Deterministic (p i)) : Deterministic (serializeWords width p js) :=
  (Deterministic.prim _).seq ((appendResults_cert _ _ h js).seq
    ((Deterministic.right _ ⟨setTapes_wf ..,setTapes_det ..⟩).seq
      (Deterministic.left _ ((Deterministic.prim _).seq (Deterministic.prim _)))))

theorem publicKey_cert (D : Dims) (n w : ℕ) :
    Deterministic (publicProgram D n (publicMiddle D n w)) := by
  apply publicProgram_cert
  have field : Deterministic (blocks D n w) :=
    (appendResults_cert _ _ (fun _ => Deterministic.left _ (attributeEntry_cert ..)) _).seq
      ((appendResults_cert _ _ (fun _ => Deterministic.left _ (initialEntry_cert ..)) _).seq
        ((appendResults_cert _ _ (fun _ => inputEntry_cert ..) _).seq (appendResults_cert _ _ (fun _ => autoEntry_cert ..) _)))
  exact (Deterministic.prim _).seq (field.seq (Deterministic.right _ ⟨setTapes_wf ..,setTapes_det ..⟩))

theorem publicKey_law (S t : ℕ) (hS : 0 < S) (s : Raw (dimensions (address S) (t+1)) (t+1))
    (i : CInst (dimensions (address S) (t+1))) :
    let D := dimensions (address S) (t+1)
    (publicProgram D (t+1) (publicMiddle D (t+1) S)).law
      (banks ![(wordEnc D (t+1)).enc s,[],[]] (fun _ => [])) =
      PMF.pure (banks ![(rawSpec S t hS i).pub s,[],[]] (fun _ : Fin 355 => [])) := by
  intro D
  rw [Tape.Prog.law_eq_run_of_coinFree _ (publicKey_cert D (t+1) S).2,publicKey_run]

/-- Each serialized ring word contributes one copy of its producer and one
fixed-width append routine to the handler's transition table. -/
theorem appendResults_size {ι : Type} (width : ℕ) (p : ι → Tape.Prog 355)
    (B : ℕ) (sz : ∀ i, (p i).size ≤ B) (js : List ι) :
    (appendResults width p js).size ≤ 60 + js.length*(B + 60*(2*width+1)) := by
  induction js with
  | nil => simp only [List.length_nil,Nat.zero_mul,Nat.add_zero]; exact (by decide : 36 ≤ 60)
  | cons j js ih =>
    let a := Tape.Prog.appendP (Fin.castAdd 355 (1 : Fin 3)) (Fin.natAdd 3 outputPort) width
    have h := Tape.Prog.size_le_pcount a (Tape.Prog.loopFree_appendP ..)
    simp only [a,Tape.Prog.pcount_appendP] at h
    simp only [appendResults,Tape.Prog.size_seq,second,Tape.Prog.size_map,List.length_cons,Nat.succ_mul js.length]
    have := sz j
    omega

/-- The store may grow by at most G bits per emitted word. Reserving the space for
all words up front lets every producer use the same per-word time bound T. -/
theorem appendResults_clock {ι : Type} (width : ℕ) (p : ι → Tape.Prog 355)
    (limit G T : ℕ) (step : ∀ j M, M+G ≤ limit →
      Tape.Prog.UBP ((second 3 (p j)).seq (Tape.Prog.appendP (Fin.castAdd 355 (1 : Fin 3))
        (Fin.natAdd 3 outputPort) width)) M T (M+G)) (js : List ι) :
    ∀ M, M+js.length*G ≤ limit → Tape.Prog.UBP (appendResults width p js) M
      (js.length*T + (2*limit+5)) (M+js.length*G) := by
  induction js with
  | nil =>
    intro M room
    simp only [List.length_nil,Nat.zero_mul,Nat.zero_add,Nat.add_zero] at room ⊢
    exact (Tape.Prog.ubp_prim0 (.copy 0 0) rfl M).mono (by omega) le_rfl
  | cons j js ih =>
    intro M room
    simp only [List.length_cons,Nat.succ_mul] at room ⊢
    have next := step j M (by omega)
    have tail := ih (M+G) (by omega)
    intro l fit
    obtain ⟨time,len⟩ := next l fit
    obtain ⟨rest,out⟩ := tail _ len
    change _ + _ ≤ _ at time
    constructor
    · change _ + (_ + _) ≤ _
      rw [←Nat.add_assoc]
      exact (Nat.add_le_add time rest).trans_eq (by omega)
    · intro k
      exact (out k).trans (by omega)

/-- Initialization and scratch cleanup are shared by all serialized words. -/
def serializerOverhead : ℕ :=
  (serializeWords 0 (fun _ : Unit => Tape.Prog.clr 0) []).size + 60

theorem serializeWords_size {ι : Type} (width : ℕ) (p : ι → Tape.Prog 355)
    (B : ℕ) (sz : ∀ i, (p i).size ≤ B) (js : List ι) :
    (serializeWords width p js).size ≤ serializerOverhead + js.length*(B + 60*(2*width+1)) := by
  have bound := appendResults_size width p B sz js
  simp only [serializerOverhead,serializeWords,Tape.Prog.size_seq]
  omega

private noncomputable def middleOverhead :=
  (Tape.Prog.cp (Fin.natAdd 3 (0 : Fin 355)) (Fin.castAdd 355 (0 : Fin 3))).size +
  (setTapes (fun _ : Fin 355 => []) (List.finRange 355)).size + 240

private noncomputable def middleSize (D : Dims) (n : ℕ) :=
  let col := 2*D.K
  let dig := 2*(col*D.K)
  middleOverhead + (n*col + 2*col + n*(dig*(2*col)) + D.b*(dig*(2*col))) *
    (matrixSize D n + 60*(2*(D.N*D.K)+1))

private theorem publicMiddle_size (D : Dims) (n w : ℕ) :
    (publicMiddle D n w).size ≤ middleSize D n := by
  let B := matrixSize D n
  have attr (j : Fin n × Col D.K) : (first 105 (attributeEntry D n w j.1 j.2)).size ≤ B := by
    rw [first,Tape.Prog.size_map]
    apply (attributeEntry_size ..).trans; unfold B matrixSize; omega
  have init (j : Fin 2 × Col D.K) : (first 105 (initialEntry D n j.1 j.2)).size ≤ B := by
    simp only [first,Tape.Prog.size_map,initialEntry,Tape.Prog.size_seq,hashBlock]
    have h := hashSource_size D n (.publicRow j.1) (.inr (.inl j.2))
    have a := (addConstant_size D n ((setting D).G j.1 j.2)).trans (arithmetic_le_rowSize D n)
    unfold B matrixSize; omega
  have a := appendResults_size (D.N*D.K) _ B attr Enum.list
  have b := appendResults_size (D.N*D.K) _ B init Enum.list
  have c := appendResults_size (D.N*D.K) _ B (fun j : Fin n × Dig D.K × Fin 2 × Col D.K =>
    inputEntry_size D n w j.1 j.2.1 j.2.2.1 j.2.2.2) Enum.list
  have d := appendResults_size (D.N*D.K) _ B (fun j : Fin D.b × Dig D.K × Fin 2 × Col D.K =>
    autoEntry_size D n j.1 j.2.1 j.2.2.1 j.2.2.2) Enum.list
  simp only [Dig,Col,Enum.length_prod,len_fin] at a b c d
  simp only [middleSize,middleOverhead,publicMiddle,blocks,Tape.Prog.size_seq,second,Tape.Prog.size_map,Nat.add_mul]
  apply (Nat.add_le_add_left (Nat.add_le_add_right (Nat.add_le_add a (Nat.add_le_add b (Nat.add_le_add c d))) _) _).trans
  dsimp only [B]
  omega

attribute [local irreducible] PolyCost Tape.Prog.size

set_option backward.isDefEq.respectTransparency false in
theorem publicProgram_degree (S : ℕ) : PolyCost (fun n => (publicProgram (dimensions (address S) n) n
    (publicMiddle (dimensions (address S) n) n S)).size) 22 := by
  let b := address S
  let C := PolyCost.const
  obtain ⟨N,K,M,_⟩ := dimBounds b
  let col := (C 2).mul K
  let dig := (C 2).mul (col.mul K)
  let num := (((PolyCost.index.mul col).add ((C 2).mul col)).add
    (PolyCost.index.mul (dig.mul ((C 2).mul col)))).add ((C b).mul (dig.mul ((C 2).mul col)))
  let each := (matrixSize_degree S).add ((C 60).mul (((C 2).mul (N.mul K)).add (C 1)))
  let mid := (C middleOverhead).add (num.mul each)
  let scan := ((C 2).mul (secret_width_upper S)).add (C 4)
  let fields := fun {f a} (h : PolyCost f a) => (C 60).mul ((h.mul scan).add (C 1))
  let ends := (((fields ((C 2).mul (M.add K))).add (fields (((C b).mul (C 2)).mul ((C 2).mul col)))).add
    (fields (C 2))).add (C 120)
  exact (ends.add mid).mono fun n => (publicProgram_size _ n _ (zeroState ..)).trans
    (Nat.add_le_add_left (publicMiddle_size _ n S) _)

theorem appendResults_loops {ι : Type} (w : ℕ) {d : ℕ} (p : ι → Tape.Prog 355)
    (h : ∀ i, (p i).BoundedLoops d) (xs : List ι) : (appendResults w p xs).BoundedLoops d := by
  induction xs with
  | nil => trivial
  | cons i is ih => exact ⟨.map _ _ (h i),.straight (Tape.Prog.loopFree_appendP ..),ih⟩

theorem serializeWords_loops {ι : Type} (w : ℕ) {d : ℕ} (p : ι → Tape.Prog 355)
    (h : ∀ i, (p i).BoundedLoops d) (xs : List ι) : (serializeWords w p xs).BoundedLoops d :=
  ⟨trivial,appendResults_loops _ _ h _,.map _ _ (.straight (setTapes_loopFree ..)),.map _ _ (.straight ⟨trivial,trivial⟩)⟩

theorem initialEntry_loops (D : Dims) (n : ℕ) (r : Fin 2) (c : Col D.K) :
    (initialEntry D n r c).BoundedLoops rowDepth := ⟨hashSource_loops ..,addConstant_loops ..⟩

theorem publicProgram_loops (D : Dims) (n w : ℕ) :
    (publicProgram D n (publicMiddle D n w)).BoundedLoops matrixDepth := by
  apply publicEnvelope_loops _ _ _ (zeroState ..)
  refine ⟨trivial,⟨?_,?_,?_,?_⟩,.map _ _ (.straight (setTapes_loopFree ..))⟩
  · exact appendResults_loops _ _ (fun _ => .map _ _ (.weaken _ (attributeEntry_loops ..) row_le_matrixDepth)) _
  · exact appendResults_loops _ _ (fun _ => .map _ _ (.weaken _ (initialEntry_loops ..) row_le_matrixDepth)) _
  · exact appendResults_loops _ _ (fun _ => inputEntry_loops ..) _
  · exact appendResults_loops _ _ (fun _ => autoEntry_loops ..) _

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
