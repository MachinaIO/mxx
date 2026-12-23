import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionAttribute
import SigabaNeoStd.Lattices.ProgAlgo.Mersenne.VMRing

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
open SigabaNeo SigabaNeo.Encode SigabaNeo.Tape SigabaNeo.Lattices SigabaNeo.Lattices.Algo
open MVM PE.TapeBanks AdvancedEncryption.ExpLUT.Prog

private abbrev base (raw value : List Bool) (scratch : Store 247) :=
  banks (![raw,value,[]] : Store 3) scratch

private def wipe : Tape.Prog (3+247) := first 247 (.prim (.clear (1 : Fin 3)))

private theorem wipe_run (raw val : List Bool) (scratch : Store 247) :
    wipe.run (base raw val scratch) = base raw [] scratch := by
  rw [wipe,base,first_run,Tape.Prog.run_clear]
  apply congrArg (fun a => banks a scratch)
  funext i; fin_cases i <;> rfl

private def writeOperand (r : Fin 64) : Tape.Prog (250+105) :=
  Tape.Prog.cp (Fin.natAdd 250 (tR r)) (Fin.castAdd 105 (Fin.castAdd 247 (1 : Fin 3)))

private theorem writeOperand_run (D : Dims) (raw val : List Bool) (scratch : Store 247) (r : Fin 64) (w : St) :
    (writeOperand r).run (banks (base raw val scratch) (MVM.enc D.N D.K w)) =
      banks (base raw val scratch) (MVM.enc D.N D.K (Function.update w r val)) :=
  (copy_to_second _ _ _ _).trans (congrArg (banks (base raw val scratch)) (MVM.update_tR ..))

private def installWords (w : Store 105) := setTapes w (List.finRange 105)

private theorem installWords_run (w old : Store 105) : (installWords w).run old = w := by
  rw [installWords,setTapes_run]; funext i; simp

private def extract : Tape.Prog (250+105) :=
  (Tape.Prog.cp (Fin.castAdd 105 (Fin.castAdd 247 (1 : Fin 3))) (Fin.natAdd 250 (tR 4))).seq
    (second 250 (installWords (fun _ => [])))

private theorem extract_run (D : Dims) (raw val : List Bool) (scratch : Store 247) (w : St) :
    extract.run (banks (base raw val scratch) (MVM.enc D.N D.K w)) =
      banks (base raw (w 4) scratch) (fun _ : Fin 105 => []) := by
  rw [extract,Tape.Prog.run_seq,copy_to_first,second_run,installWords_run]
  apply congrArg (fun a => banks a (fun _ : Fin 105 => []))
  funext i
  refine Fin.addCases (fun j => ?_) (fun j => ?_) i
  · fin_cases j <;> rfl
  · have ne : Fin.natAdd 3 j ≠ Fin.castAdd 247 (1 : Fin 3) := by
      intro eq; have e := congrArg Fin.val eq; simp at e; omega
    rw [Function.update_of_ne ne]
    simp [base,banks,Fin.addCases_right]

/-- Compute the digit source and hash on the same 250-tape bank. The auxiliary
105-tape VM saves the first result across the second computation. -/
noncomputable def combine (D : Dims) (left right : Tape.Prog 250) (initial : St) (op : Code) :=
  (second 250 (installWords (MVM.enc D.N D.K initial))).seq ((first 105 left).seq
    ((writeOperand 0).seq ((first 105 wipe).seq ((first 105 right).seq
      ((writeOperand 1).seq ((second 250 (MVM.compile op).flat).seq extract))))))

theorem combine_run (D : Dims) (raw a b : List Bool) (left right : Tape.Prog 250)
    (initial : St) (op : Code) (scr : Store 247) (old : Store 105)
    (l : left.run (base raw [] scr) = base raw a (fun _ => []))
    (r : right.run (base raw [] (fun _ => [])) = base raw b (fun _ => [])) :
    (combine D left right initial op).run (banks (base raw [] scr) old) =
      banks (base raw (MVM.exec D.N D.K op (Function.update (Function.update initial 0 a) 1 b) 4)
        (fun _ => [])) (fun _ : Fin 105 => []) := by
  simp only [combine,Tape.Prog.run_seq]
  erw [second_run,installWords_run,first_run,l,writeOperand_run,first_run,wipe_run,first_run,r,
    writeOperand_run,second_run,MVM.run_flat_compile D.N_pos D.K_pos,extract_run]

private def digitCode : Code := .seq (.op .dig 4 0 2) (.seq (.op .mul 4 4 3) (.op .add 4 1 4))

private noncomputable def digitRegs (D : Dims) (i : Fin D.K) (g : Rg D) : St :=
  fun r => if r = 2 then List.replicate i.val false else if r = 3 then (rEnc D).enc g else []

private theorem digit_result (D : Dims) (i : Fin D.K) (g a b : Rg D) :
    MVM.exec D.N D.K digitCode
      (Function.update (Function.update (digitRegs D i g) 0 ((rEnc D).enc a)) 1 ((rEnc D).enc b)) 4 =
        (rEnc D).enc (b + (setting D).D.d a i * g) := by
  simp [digitCode,MVM.exec_seq,MVM.exec_dig,MVM.exec_mul,MVM.exec_add,
    digitRegs,rEnc_enc,MVM.canonW_dig D.K_pos,MVM.canonW_mul D.K_pos,MVM.canonW_add D.K_pos]
  rfl

private theorem cin_select {R : Type} [CommRing R] {S : Setting R} (a b : Col S.τ → R)
    (row : Fin 2) (c : Col S.τ) : cinMat (S := S) a b row c = if row = 0 then a c else b c := by
  fin_cases row <;> rfl

set_option maxRecDepth 6500 in
private theorem inputWord (S t : ℕ) (s : Raw (dimensions (address S) (t+1)) (t+1))
    (j : Fin (t+1)) (dgt : Dig (dimensions (address S) (t+1)).K) (old : Store 247) :
    let D := dimensions (address S) (t+1)
    let sec := toSecret S t s
    let view := view2 (helperMap D) S sec.publicData (fun i => (sec.attributeValue i).val)
      sec.programming sec.core sec.flood
    let raw := (wordEnc D (t+1)).enc s
    let p := if dgt.1 = 0 then attributeEntry D (t+1) S j dgt.2.1 else bottomEntry D (t+1) S j dgt.2.1
    p.run (base raw [] old) = base raw ((rEnc D).enc
      ((cinMat (view.1.a j) (view.2.cinBot j)) dgt.1 dgt.2.1)) (fun _ => []) := by
  intro D sec view raw p
  dsimp only [p]
  erw [cin_select (S := setting D) (view.1.a j) (view.2.cinBot j) dgt.1 dgt.2.1]
  by_cases eq : dgt.1 = 0
  · rw [ite_eq_left eq,ite_eq_left eq]
    exact attributeEntry_run S t s j dgt.2.1 old
  · rw [ite_eq_right eq,ite_eq_right eq]
    exact bottomEntry_run S t s j dgt.2.1 old

/-- A complete ring word of the layer-input public matrix. -/
noncomputable def inputEntry (D : Dims) (n w : ℕ) (j : Fin n) (dgt : Dig D.K) (row : Fin 2) (c : Col D.K) :=
  combine D (if dgt.1 = 0 then attributeEntry D n w j dgt.2.1 else bottomEntry D n w j dgt.2.1)
    (hashBlock D n row (.inr (.inr (.inl (j,dgt,c))))) (digitRegs D dgt.2.2 ((setting D).G row c)) digitCode

set_option maxRecDepth 8000 in
theorem inputEntry_run (S t : ℕ) (s : Raw (dimensions (address S) (t+1)) (t+1))
    (j : Fin (t+1)) (dgt : Dig (dimensions (address S) (t+1)).K) (row : Fin 2)
    (c : Col (dimensions (address S) (t+1)).K) (scr : Store 247) (old : Store 105) :
    let D := dimensions (address S) (t+1)
    let raw := (wordEnc D (t+1)).enc s
    (inputEntry D (t+1) S j dgt row c).run (banks (base raw [] scr) old) =
      banks (base raw ((rEnc D).enc ((programmedKey S t s).Ain j dgt row c)) (fun _ => []))
        (fun _ : Fin 105 => []) := by
  intro D raw
  let sec := toSecret S t s
  let view := view2 (helperMap D) S sec.publicData (fun i => (sec.attributeValue i).val)
    sec.programming sec.core sec.flood
  let a := cinMat (view.1.a j) (view.2.cinBot j) dgt.1 dgt.2.1
  let idx : PrI (setting D) (Fin (t+1)) := .inr (.inr (.inl (j,dgt,c)))
  let b : Rg D := hpOf sec.publicData.Bb sec.programming idx row
  let g := (setting D).G row c
  have val : (programmedKey S t s).Ain j dgt row c = b+(setting D).D.d a dgt.2.2*g := by
    dsimp only [programmedKey,keyOfRaw,view,view2,progMPK,ct2,digits,a,b,idx,g,sec]
    erw [Matrix.of_apply]
  rw [val]
  have h := combine_run D raw ((rEnc D).enc a) ((rEnc D).enc b) _ _ (digitRegs D dgt.2.2 g) digitCode scr old
    (inputWord S t s j dgt scr) (hashBlock_run D (t+1) row idx s (fun _ => []))
  rw [digit_result] at h
  exact h

private noncomputable def helperField (D : Dims) (n : ℕ) (k : Fin D.b) (digit : Dig D.K) :=
  instanceRing D n (decide (digit.1 = 1)) (.inr (.inr ((k,1),digit.2.1)))

private def autoCode (bottom : Bool) : Code :=
  .seq (if bottom then .op .sub 0 6 0 else .nop)
    (.seq (.op .aut 0 0 5) (.seq (.op .aut 1 1 5) digitCode))

private noncomputable def autoRegs (D : Dims) (k : Fin D.b) (digit : Dig D.K) (g : Rg D) : St :=
  fun r => if r = 5 then List.replicate (κD D k.val) false else
    if r = 6 then (rEnc D).enc ((setting D).G 1 digit.2.1) else digitRegs D digit.2.2 g r

private theorem auto_result (D : Dims) (k : Fin D.b) (digit : Dig D.K) (g a b : Rg D) (bottom : Bool) :
    let σ := (setting D).E.σ ((setting D).kf k)
    MVM.exec D.N D.K (autoCode bottom)
      (Function.update (Function.update (autoRegs D k digit g) 0 ((rEnc D).enc a)) 1 ((rEnc D).enc b)) 4 =
      (rEnc D).enc (σ b + (setting D).D.d (σ (if bottom then (setting D).G 1 digit.2.1-a else a)) digit.2.2*g) := by
  intro σ
  cases bottom <;> simp [σ,σ_kf,autoCode,autoRegs,digitRegs,digitCode,MVM.exec_seq,
    rEnc_enc,MVM.canonW_aut D.K_pos D.N_pos (κD_pos D _),MVM.canonW_sub D.K_pos,
    MVM.canonW_dig D.K_pos,MVM.canonW_mul D.K_pos,MVM.canonW_add D.K_pos] <;> rfl

/-- Select the public circular row or its value row for the inverse helper.
The second sampled public row cancels from the bottom of the gadget ciphertext. -/
private theorem helper_digit (D : Dims) (n : ℕ) (s : Raw D n) (k : Fin D.b) (digit : Dig D.K) :
    let P := publicData D n s
    let h := (redCore s.2.1 s.2.2.1 s.2.2.2.1 s.2.2.2.2.1).2.1
    let coord : Coord D := .inr (.inr ((k,1),digit.2.1))
    let bottom := decide (digit.1 = 1)
    let a := if bottom then coordV D s.2.1 coord else coordA D s.2.1 coord
    autGC (helperMap D) P.H h k digit.1 digit.2.1 =
      (setting D).E.σ ((setting D).kf k) (if bottom then (setting D).G 1 digit.2.1-a else a) := by
  intro P h coord bottom a
  rcases digit with ⟨row,c,i⟩
  let σ := (setting D).E.σ ((setting D).kf k)
  fin_cases row
  · change σ (s.2.1.aH (k,1) c) - 0 = σ (s.2.1.aH (k,1) c)
    rw [sub_zero]
  · change σ (s.2.2.2.1 (k,1) c) - σ (s.2.1.vH (k,1) c - (setting D).G 1 c + s.2.2.2.1 (k,1) c) =
      σ ((setting D).G 1 c - s.2.1.vH (k,1) c)
    rw [map_add,map_sub,map_sub]
    abel

/-- Reconstruct one entry of the inverse-helper ciphertext used in every slab packet. -/
private def helperCode (bottom : Bool) : Code :=
  .seq (if bottom then .op .sub 0 6 0 else .nop) (.op .aut 4 0 5)

noncomputable def helperEntry (D : Dims) (n : ℕ) (k : Fin D.b) (row : Fin 2) (c : Col D.K) :=
  let d : Dig D.K := (row,c,⟨0,D.K_pos⟩)
  combine D (first 247 (Field.append (helperField D n k d).offset (D.N*D.K)))
    (.prim (.copy 0 0)) (autoRegs D k d 0) (helperCode (decide (row = 1)))

theorem helperEntry_run (D : Dims) (n : ℕ) (s : Raw D n) (k : Fin D.b) (row : Fin 2) (c : Col D.K) :
    let raw := (wordEnc D n).enc s
    let P := publicData D n s
    let h := (redCore s.2.1 s.2.2.1 s.2.2.2.1 s.2.2.2.2.1).2.1
    (helperEntry D n k row c).run (banks (base raw [] (fun _ => [])) (fun _ => [])) =
      banks (base raw ((rEnc D).enc (autGC (helperMap D) P.H h k row c)) (fun _ => [])) (fun _ : Fin 105 => []) := by
  intro raw P h
  let dgt : Dig D.K := (row,c,⟨0,D.K_pos⟩)
  let f := helperField D n k dgt
  let v := if decide (row = 1) then coordV D s.2.1 (.inr (.inr ((k,1),c))) else coordA D s.2.1 (.inr (.inr ((k,1),c)))
  have read := Field.append_run f s []
  rw [List.nil_append] at read
  have left : (first 247 (Field.append f.offset (D.N*D.K))).run (base raw [] (fun _ => [])) =
      base raw ((rEnc D).enc v) (fun _ => []) := (first_run ..).trans
        (congrArg (fun u => banks u (fun _ : Fin 247 => [])) read)
  rw [helperEntry,combine_run _ _ _ [] _ _ _ _ _ _ left (by rw [Tape.Prog.run_copy,Function.update_eq_self])]
  rw [helper_digit D n s k dgt]
  fin_cases row <;> simp [helperCode,autoRegs,dgt,σ_kf,rEnc_enc,MVM.exec_seq,MVM.canonW_sub D.K_pos,
    MVM.canonW_aut D.K_pos D.N_pos (κD_pos D _),v]

noncomputable def autoEntry (D : Dims) (n : ℕ) (k : Fin D.b) (digit : Dig D.K) (row : Fin 2) (c : Col D.K) :=
  combine D (first 247 (Field.append (helperField D n k digit).offset (D.N*D.K)))
    (hashBlock D n row (.inr (.inr (.inr (k,digit,c))))) (autoRegs D k digit ((setting D).G row c))
    (autoCode (decide (digit.1 = 1)))

private theorem auto_eval (D : Dims) (n w : ℕ) (s : Raw D n) (k : Fin D.b)
    (digit : Dig D.K) (row : Fin 2) (c : Col D.K) (old : Store 105) :
    let pk := keyOfRaw D n w s
    let raw := (wordEnc D n).enc s
    (autoEntry D n k digit row c).run (banks (base raw [] (fun _ => [])) old) =
      banks (base raw ((rEnc D).enc (pk.Aaut k digit row c)) (fun _ => [])) (fun _ : Fin 105 => []) := by
  intro pk raw
  let bottom := decide (digit.1 = 1)
  let g := (setting D).G row c
  let coord : Coord D := .inr (.inr ((k,1),digit.2.1))
  let a := if bottom then coordV D s.2.1 coord else coordA D s.2.1 coord
  let idx : PrI (setting D) (Fin n) := .inr (.inr (.inr (k,digit,c)))
  let b : Rg D := hpOf (publicData D n s).Bb s.2.2.2.2.2.2 idx row
  let σ := (setting D).E.σ ((setting D).kf k)
  have val : pk.Aaut k digit row c =
      σ b + (setting D).D.d (σ (if bottom then (setting D).G 1 digit.2.1-a else a)) digit.2.2*g := by
    have src := helper_digit D n s k digit
    apply Eq.trans _ (congrArg (fun z => σ b + (setting D).D.d z digit.2.2*g) src)
    dsimp only [pk,keyOfRaw,view2,progMPK,digits,σ,b,g,idx]
    erw [Matrix.of_apply]
  rw [val]
  let f := helperField D n k digit
  have read := Field.append_run f s []
  rw [List.nil_append] at read
  have left : (first 247 (Field.append f.offset (D.N*D.K))).run (base raw [] (fun _ => [])) =
      base raw ((rEnc D).enc a) (fun _ => []) := (first_run ..).trans
        (congrArg (fun v => banks v (fun _ : Fin 247 => [])) read)
  have h := combine_run D raw ((rEnc D).enc a) ((rEnc D).enc b) _ _ (autoRegs D k digit g)
    (autoCode bottom) (fun _ => []) old left (hashBlock_run D n row idx s (fun _ => []))
  rw [auto_result D k digit g a b bottom] at h
  exact h

set_option maxRecDepth 8000 in
theorem autoEntry_run (S t : ℕ) (s : Raw (dimensions (address S) (t+1)) (t+1))
    (k : Fin (address S)) (digit : Dig (dimensions (address S) (t+1)).K)
    (row : Fin 2) (c : Col (dimensions (address S) (t+1)).K) (old : Store 105) :
    let D := dimensions (address S) (t+1)
    let raw := (wordEnc D (t+1)).enc s
    (autoEntry D (t+1) k digit row c).run (banks (base raw [] (fun _ => [])) old) =
      banks (base raw ((rEnc D).enc ((programmedKey S t s).Aaut k digit row c)) (fun _ => []))
        (fun _ : Fin 105 => []) :=
  by
    intro D raw
    have h := auto_eval (dimensions (address S) (t+1)) (t+1) S s k digit row c old
    dsimp only [] at h
    erw [← programmedKey_eq] at h
    exact h

theorem combine_cert (D : Dims) (p q : Tape.Prog 250) (w : St) (op : Code)
    (a : Deterministic p) (b : Deterministic q) (ok : op.WFc) : Deterministic (combine D p q w op) := by
  have code : Deterministic (MVM.compile op).flat :=
    ⟨XProg.wf_flat _ (MVM.wf_compile _ ok),MVM.coinFree_flat_compile _⟩
  have install (v : Store 105) : Deterministic (installWords v) := ⟨setTapes_wf ..,setTapes_det ..⟩
  have back : Deterministic extract := (Deterministic.prim _).seq (Deterministic.right _ (install _))
  exact (Deterministic.right _ (install _)).seq ((Deterministic.left _ a).seq
    ((Deterministic.prim _).seq ((Deterministic.left _ (Deterministic.left _ (Deterministic.prim _))).seq
      ((Deterministic.left _ b).seq ((Deterministic.prim _).seq ((Deterministic.right _ code).seq back))))))

theorem helperEntry_cert (D : Dims) (n : ℕ) (k : Fin D.b) (row : Fin 2) (c : Col D.K) :
    Deterministic (helperEntry D n k row c) :=
  combine_cert _ _ _ _ _ (Deterministic.left _ (field_cert ..)) (Deterministic.prim _)
    (by fin_cases row <;> trivial)

theorem inputEntry_cert (D : Dims) (n w : ℕ) (j : Fin n) (digit : Dig D.K) (row : Fin 2) (c : Col D.K) :
    Deterministic (inputEntry D n w j digit row c) := by
  apply combine_cert
  · split <;> first | exact attributeEntry_cert .. | exact bottomEntry_cert ..
  · exact hashSource_cert ..
  · trivial

theorem autoEntry_cert (D : Dims) (n : ℕ) (k : Fin D.b) (digit : Dig D.K) (row : Fin 2) (c : Col D.K) :
    Deterministic (autoEntry D n k digit row c) := by
  apply combine_cert
  · exact Deterministic.left _ (field_cert ..)
  · exact hashSource_cert ..
  · unfold autoCode
    split <;> trivial

private def operandWidth (D : Dims) := 2*D.N + D.K + D.N*D.K

private theorem autoRegs_width (D : Dims) (k : Fin D.b) (digit : Dig D.K) (g : Rg D) (r : Fin 64) :
    ((autoRegs D k digit g) r).length ≤ operandWidth D := by
  have ha : κD D k.val < 2*D.N := Nat.mod_lt _ (by have := D.N_pos; omega)
  unfold autoRegs digitRegs operandWidth
  split_ifs <;> try simp only [List.length_replicate,List.length_nil, (rEnc D).length]
  all_goals omega

private theorem digitRegs_width (D : Dims) (digit : Fin D.K) (g : Rg D) (r : Fin 64) :
    ((digitRegs D digit g) r).length ≤ operandWidth D := by
  unfold digitRegs operandWidth
  split_ifs <;> try simp only [List.length_replicate,List.length_nil,(rEnc D).length]
  all_goals omega

noncomputable def combineOverhead (D : Dims) :=
  60*(105*(operandWidth D+1)+1) + (writeOperand 0).size + wipe.size + (writeOperand 1).size + extract.size

theorem combine_size (D : Dims) (left right : Tape.Prog 250) (initial : St) (op : Code)
    (fit : ∀ r, (initial r).length ≤ operandWidth D) :
    (combine D left right initial op).size ≤
      combineOverhead D + left.size + right.size + (MVM.compile op).flat.size := by
  have fits j : ((MVM.enc D.N D.K initial) j).length ≤ operandWidth D := by
    unfold MVM.enc MVM.encX
    split_ifs <;> try simp only [List.length_nil,List.length_replicate]
    all_goals first | exact fit _ | unfold operandWidth; omega
  have count := setTapes_count _ _ fits (List.finRange 105)
  rw [List.length_finRange] at count
  have sz := (Tape.Prog.size_le_pcount _ (setTapes_loopFree ..)).trans (Nat.mul_le_mul_left 60 count)
  change (installWords _).size ≤ _ at sz
  simp only [combine,combineOverhead,first,second,Tape.Prog.size_seq,Tape.Prog.size_map]
  omega

private noncomputable def codeSize := (MVM.compile digitCode).flat.size +
  (MVM.compile (helperCode true)).flat.size + (MVM.compile (helperCode false)).flat.size +
  (MVM.compile (autoCode true)).flat.size + (MVM.compile (autoCode false)).flat.size

noncomputable def matrixSize (D : Dims) (n : ℕ) := combineOverhead D + attributeSize D n +
  2*rowSize D n + 60*(2*EncW.fixedSize (wordEnc D n)+4) + codeSize + 60

private theorem read_size (D : Dims) (n : ℕ) {f : Raw D n → Rg D}
    (p : Field (wordEnc D n) (rEnc D) f) :
    (first 247 (Field.append p.offset (D.N*D.K))).size ≤ 60*(2*EncW.fixedSize (wordEnc D n)+4) := by
  have h := field_resources p (zeroState D n)
  rw [first,Tape.Prog.size_map]
  exact (Tape.Prog.size_le_pcount _ h.1).trans (Nat.mul_le_mul_left _ h.2)

theorem inputEntry_size (D : Dims) (n w : ℕ) (j : Fin n) (digit : Dig D.K) (r : Fin 2) (c : Col D.K) :
    (inputEntry D n w j digit r c).size ≤ matrixSize D n := by
  unfold inputEntry
  apply (combine_size _ _ _ _ _ (fun _ => digitRegs_width ..)).trans
  have hz := hashSource_size D n (.publicRow r) (.inr (.inr (.inl (j,digit,c))))
  have hu := attributeEntry_size D n w j digit.2.1
  have hl := bottomEntry_size D n w j digit.2.1
  unfold matrixSize codeSize hashBlock
  split_ifs <;> omega

theorem autoEntry_size (D : Dims) (n : ℕ) (k : Fin D.b) (digit : Dig D.K) (r : Fin 2) (c : Col D.K) :
    (autoEntry D n k digit r c).size ≤ matrixSize D n := by
  unfold autoEntry
  apply (combine_size _ _ _ _ _ (fun _ => autoRegs_width ..)).trans
  have read := read_size D n (helperField D n k digit)
  have hz := hashSource_size D n (.publicRow r) (.inr (.inr (.inr (k,digit,c))))
  unfold matrixSize codeSize hashBlock
  have hu (b : Bool) : (MVM.compile (autoCode b)).flat.size ≤ codeSize := by cases b <;> unfold codeSize <;> omega
  have := hu (decide (digit.1 = 1))
  unfold codeSize at this
  omega

theorem helperEntry_size (D : Dims) (n : ℕ) (k : Fin D.b) (r : Fin 2) (c : Col D.K) :
    (helperEntry D n k r c).size ≤ matrixSize D n := by
  unfold helperEntry
  apply (combine_size _ _ _ _ _ (fun _ => autoRegs_width ..)).trans
  have read := read_size D n (helperField D n k (r,c,⟨0,D.K_pos⟩))
  have noop : (Tape.Prog.prim (.copy 0 0) : Tape.Prog 250).size ≤ 60 := by decide
  unfold matrixSize codeSize
  have hu (b : Bool) : (MVM.compile (helperCode b)).flat.size ≤ codeSize := by cases b <;> unfold codeSize <;> omega
  have := hu (decide (r = 1))
  unfold codeSize at this
  omega

attribute [local irreducible] PolyCost Tape.Prog.size

set_option backward.isDefEq.respectTransparency false in
theorem matrixSize_degree (S : ℕ) : PolyCost (fun n => matrixSize (dimensions (address S) n) n) 15 := by
  let b := address S
  let C := PolyCost.const
  have N : PolyCost (fun n => (dimensions b n).N) 2 := by unfold PolyCost; exact ⟨_,ring_size_upper b⟩
  have u : PolyCost (unitSize b) 1 := by unfold PolyCost; exact ⟨b+16,fun _ => by simp [unitSize]⟩
  have K : PolyCost (fun n => (dimensions b n).K) 2 := (C 1024).mul (u.pow 2)
  let width := (((C 2).mul N).add K).add (N.mul K)
  let bank := (C 60).mul (((C 105).mul (width.add (C 1))).add (C 1))
  let overhead := (((bank.add (C (writeOperand 0).size)).add (C wipe.size)).add (C (writeOperand 1).size)).add (C extract.size)
  let scan := (C 60).mul (((C 2).mul (secret_width_upper S)).add (C 4))
  unfold matrixSize combineOverhead operandWidth
  exact ((((overhead.add (attributeSize_degree S)).add ((C 2).mul (rowSize_degree S))).add scan).add (C codeSize)).add (C 60)

theorem combine_loops (D : Dims) (l r : Tape.Prog 250) (initial : St) (op : Code) (d : ℕ)
    (hl : l.BoundedLoops d) (hr : r.BoundedLoops d) (hop : (MVM.compile op).flat.BoundedLoops d) :
    (combine D l r initial op).BoundedLoops d :=
  ⟨.map _ _ (.straight (setTapes_loopFree ..)),.map _ _ hl,trivial,trivial,.map _ _ hr,trivial,
    .map _ _ hop,trivial,.map _ _ (.straight (setTapes_loopFree ..))⟩

/-- The opcodes for digits and automorphisms are independent of the ring dimensions. -/
def matrixDepth := rowDepth + (MVM.compile digitCode).flat.tbD +
  (MVM.compile (helperCode true)).flat.tbD + (MVM.compile (helperCode false)).flat.tbD +
  (MVM.compile (autoCode true)).flat.tbD + (MVM.compile (autoCode false)).flat.tbD

theorem row_le_matrixDepth : rowDepth ≤ matrixDepth := by unfold matrixDepth; omega

private theorem read_loops (D : Dims) (n : ℕ) {f : Raw D n → Rg D}
    (p : Field (wordEnc D n) (rEnc D) f) :
    (first 247 (Field.append p.offset (D.N*D.K))).BoundedLoops matrixDepth :=
  .map _ _ (.straight (field_resources p (zeroState D n)).1)

theorem inputEntry_loops (D : Dims) (n w : ℕ) (j : Fin n) (digit : Dig D.K) (r : Fin 2) (c : Col D.K) :
    (inputEntry D n w j digit r c).BoundedLoops matrixDepth := by
  apply combine_loops
  · split_ifs
    · exact .weaken _ (attributeEntry_loops ..) row_le_matrixDepth
    · exact .weaken _ (bottomEntry_loops ..) row_le_matrixDepth
  · exact .weaken _ (hashSource_loops ..) row_le_matrixDepth
  · exact .of_noGrow _ (by decide +kernel) (by unfold matrixDepth; omega)

theorem autoEntry_loops (D : Dims) (n : ℕ) (k : Fin D.b) (digit : Dig D.K) (r : Fin 2) (c : Col D.K) :
    (autoEntry D n k digit r c).BoundedLoops matrixDepth := by
  apply combine_loops
  · exact read_loops ..
  · exact .weaken _ (hashSource_loops ..) row_le_matrixDepth
  · suffices ∀ b, (MVM.compile (autoCode b)).flat.BoundedLoops matrixDepth from this _
    intro b; cases b <;> exact .of_noGrow _ (by decide +kernel) (by unfold matrixDepth; omega)

theorem helperEntry_loops (D : Dims) (n : ℕ) (k : Fin D.b) (r : Fin 2) (c : Col D.K) :
    (helperEntry D n k r c).BoundedLoops matrixDepth := by
  apply combine_loops
  · exact read_loops ..
  · trivial
  · suffices ∀ b, (MVM.compile (helperCode b)).flat.BoundedLoops matrixDepth from this _
    intro b; cases b <;> exact .of_noGrow _ (by decide +kernel) (by unfold matrixDepth; omega)

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
