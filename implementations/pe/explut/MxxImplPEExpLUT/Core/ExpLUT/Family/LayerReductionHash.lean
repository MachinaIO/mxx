import SigabaNeoStd.Machines.Prog.BoundedLoops
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionFields
import MxxImplPEExpLUT.Core.ExpLUT.Prog.KeyPublicRow
import SigabaNeoStd.Machines.Prog.Templates
import SigabaNeoStd.Lattices.ProgAlgo.Mersenne.VMHash
import SigabaNeoStd.Lattices.ProgAlgo.Mersenne.VMHandler

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
open SigabaNeo SigabaNeo.Encode SigabaNeo.Tape SigabaNeo.Lattices SigabaNeo.Lattices.Algo
open RingVM RingVM.Hash RingVM.Handler AdvancedEncryption.ExpLUT.Prog

variable (D : Dims) (n : ℕ)

/-- The public matrix rows and the circular-instance values are hashed with the
same programming columns. Only the offsets of the input words differ. -/
inductive HashSource
  | publicRow (row : Fin 2)
  | instanceValues

noncomputable def sourceRow (s : Raw D n) : HashSource → Wb D → Rg D
  | .publicRow row => (publicData D n s).Bb row
  | .instanceValues => fun v => s.2.1.vB (.inl v)

private noncomputable def sourceField (row : HashSource) (v : Wb D) :
    Field (wordEnc D n) (rEnc D) (fun s => sourceRow D n s row v) := by
  cases row with
  | instanceValues => exact instanceRing D n true (.inl (.inl v))
  | publicRow r =>
    have h : (fun s => (publicData D n s).B r (.inl v)) =
        (fun s => sourceRow D n s (.publicRow r) v) := by
      funext s; fin_cases r <;> rfl
    exact h ▸ publicBEntry D n r (.inl v)

noncomputable def hashRow (row : HashSource) : Tape.Prog 3 :=
  gather D (sourceField D n row) Enum.list

theorem hashRow_run (row : HashSource) (s : Raw D n) :
    (hashRow D n row).run ![(wordEnc D n).enc s,[],[]] =
      ![(wordEnc D n).enc s,(vecE D (Wb D)).enc (sourceRow D n s row),[]] := by
  erw [hashRow,gather_run D (sourceField D n row) Enum.list s []]
  simp [vecE,FixedEnc.fun,FixedEnc.encList,List.flatMap_map]

theorem columnField_run (i : PrI (setting D) (Fin n)) (s : Raw D n) :
    (Field.append (columnField D n i).offset (Enum.list (α := Wb D)).length).run
      ![(wordEnc D n).enc s,[],[]] = ![(wordEnc D n).enc s,Enum.list.map (s.2.2.2.2.2.2 i),[]] := by
  have h := Field.append_run (columnField D n i) s []
  simpa [FixedEnc.fun,FixedEnc.encList,Prog.bitEnc] using h

private def hashTemplates (D : Dims) (r : Fin 200) :=
  if r = xCm then D.mb else if r = xC1 ∨ r = xBit then 1 else
    if r = xCNK ∨ r = xZero ∨ r = xv then D.N*D.K else 0

private def canonicalHash : RingVM.Code := .seq hashC (.canon xAcc xAcc)

private theorem sum_words (A : Wb D → Rg D) (bits : Wb D → Bool) :
    hashV (N := D.N) (K := D.K) (Enum.list.map fun v => (rEnc D).enc (A v))
      (Enum.list.map bits) = ∑ v, A v * bitVal (bits v) := by
  rw [← zip_enum_sum A (fun v => bitVal (bits v))]
  unfold hashV
  apply congrArg List.sum
  apply List.ext_getElem
  · simp
  · intro j hj hj'
    simp only [List.getElem_zipWith,List.getElem_map,rEnc_enc,decRM_encRM D.K_pos,bitVal]
    split <;> simp_all

private theorem canonical_result (s : Raw D n) (row : HashSource) (i : PrI (setting D) (Fin n)) :
    let A := sourceRow D n s row
    let bits := s.2.2.2.2.2.2
    RingVM.exec D.N D.K canonicalHash
      (initW xV xZ (hashTemplates D) ((vecE D (Wb D)).enc A) (Enum.list.map (bits i))) xAcc =
        (rEnc D).enc (∑ v, A v * bitVal (bits i v)) := by
  let A := sourceRow D n s row
  let bits := s.2.2.2.2.2.2 i
  let vs := Enum.list.map fun v => (rEnc D).enc (A v)
  let zs := Enum.list.map bits
  let w := initW xV xZ (hashTemplates D) vs.flatten zs
  have len : vs.length = D.mb := by simp [vs,Wb,Prog.len_fin]
  have hash := exec_hashC (N := D.N) (K := D.K) w vs zs []
    (by intro v hv; obtain ⟨j,_,rfl⟩ := List.mem_map.mp hv; exact (rEnc D).length _)
    (by rfl) (by simp [w,initW]) (by simp [zs,vs])
    (by simp [w,initW,hashTemplates,len]) (by simp [w,initW,hashTemplates])
    (by simp [w,initW,hashTemplates]) (by simp [w,initW,hashTemplates])
    (by simp [w,initW,hashTemplates]) (by simp [w,initW,hashTemplates])
  have hcanon : RingVM.exec D.N D.K canonicalHash w xAcc = (rEnc D).enc (∑ v, A v * bitVal (bits v)) := by
    change Function.update (RingVM.exec D.N D.K hashC w) xAcc (canonW D.N D.K (opd D.N D.K (RingVM.exec D.N D.K hashC w xAcc))) xAcc = _
    rw [Function.update_self,opd_eq hash.2.1,canonW_eq D.K_pos hash.2.1,hash.1,sum_words]
    rfl
  have rowBits : (vecE D (Wb D)).enc A = vs.flatten := by simp [vecE,FixedEnc.fun,FixedEnc.encList,vs,List.flatMap_def,Function.comp_def]
  change RingVM.exec D.N D.K canonicalHash (initW _ _ _ ((vecE D (Wb D)).enc A) zs) _ = _
  rw [rowBits]
  exact hcanon

open PE.TapeBanks

private def blankRegs : St := fun r => List.replicate (hashTemplates D r) false

private def install (w : Store 247) := setTapes w (List.finRange 247)

private theorem install_run (w old : Store 247) : (install w).run old = w := by
  rw [install,setTapes_run]
  funext j; simp

private def clearAcc : Tape.Prog 3 := .prim (.clear 1)

private theorem clearAcc_run (raw acc : List Bool) :
    clearAcc.run ![raw,acc,[]] = ![raw,[],[]] := by
  rw [clearAcc,Tape.Prog.run_clear]
  funext j; fin_cases j <;> rfl

private def loadResult (reg : Fin 200) : Tape.Prog (3+247) :=
  Tape.Prog.cp (Fin.natAdd 3 (tWd reg)) (Fin.castAdd 247 (1 : Fin 3))

private theorem loadResult_run (reg : Fin 200) (raw value : List Bool) (w : St) :
    (loadResult reg).run (banks ![raw,value,[]] (RingVM.enc D.N D.K w)) =
      banks ![raw,value,[]] (RingVM.enc D.N D.K (Function.update w reg value)) :=
  (copy_to_second _ _ _ _).trans (congrArg (banks ![raw,value,[]]) (enc_update_tWd ..))

private noncomputable def hashLoad (row : HashSource) (i : PrI (setting D) (Fin n)) : Tape.Prog (3+247) :=
  let readBits := Field.append (columnField D n i).offset (Enum.list (α := Wb D)).length
  (second 3 (install (RingVM.enc D.N D.K (blankRegs D)))).seq
    ((first 247 (hashRow D n row)).seq ((loadResult xV).seq ((first 247 clearAcc).seq
      ((first 247 readBits).seq (loadResult xZ)))))

private def hashReturn : Tape.Prog (3+247) :=
  (Tape.Prog.cp (Fin.castAdd 247 (1 : Fin 3)) (Fin.natAdd 3 (tWd xAcc))).seq
    (second 3 (install (fun _ => [])))

/-- A binary hash read directly from the sampled secret. The result is returned in
tape one in canonical Mersenne encoding, with the raw state retained on tape zero. -/
noncomputable def hashSource (row : HashSource) (i : PrI (setting D) (Fin n)) : Tape.Prog (3+247) :=
  (hashLoad D n row i).seq ((second 3 (RingVM.compile canonicalHash).flat).seq hashReturn)

theorem hashSource_run (row : HashSource) (i : PrI (setting D) (Fin n)) (s : Raw D n) (old : Store 247) :
    (hashSource D n row i).run (banks ![(wordEnc D n).enc s,[],[]] old) =
      banks ![(wordEnc D n).enc s,(rEnc D).enc (∑ v, sourceRow D n s row v * bitVal (s.2.2.2.2.2.2 i v)),[]]
        (fun _ : Fin 247 => []) := by
  let raw := (wordEnc D n).enc s
  let vs := (vecE D (Wb D)).enc (sourceRow D n s row)
  let zs := Enum.list.map (s.2.2.2.2.2.2 i)
  let w := Function.update (Function.update (blankRegs D) xV vs) xZ zs
  have eq : w = initW xV xZ (hashTemplates D) vs zs := by
    funext j
    by_cases a : j = xV <;> by_cases b : j = xZ <;> simp_all [w,initW,blankRegs]
  have out := canonical_result D n s row i
  change RingVM.exec D.N D.K canonicalHash (initW xV xZ (hashTemplates D) vs zs) xAcc = _ at out
  rw [← eq] at out
  simp only [hashSource,hashLoad,hashReturn,Tape.Prog.run_seq]
  erw [second_run,install_run,first_run,hashRow_run,loadResult_run,first_run,clearAcc_run,
    first_run,columnField_run,loadResult_run,second_run,RingVM.run_flat_compile D.N_pos D.K_pos,
    copy_to_first,second_run,install_run]
  change banks (Function.update (![raw,zs,[]] : Store 3) 1 ((RingVM.enc D.N D.K
    (RingVM.exec D.N D.K canonicalHash w)) (tWd xAcc))) _ = _
  rw [enc_tWd,out]
  apply congrArg (fun a => banks a (fun _ : Fin 247 => []))
  funext j; fin_cases j <;> rfl

theorem mapCount {k j : ℕ} (f : Fin k → Fin j) (p : Tape.Prog k) :
    (p.map f).pcount = p.pcount := by
  induction p <;> simp_all [Tape.Prog.map,Tape.Prog.pcount]

theorem mapStraight {k j : ℕ} (f : Fin k → Fin j) (p : Tape.Prog k) (h : p.LoopFree) :
    (p.map f).LoopFree := by
  induction p <;> simp_all [Tape.Prog.map,Tape.Prog.LoopFree]

private def templateWidth (D : Dims) := 1+D.N+D.K+D.N*D.K+D.mb

private theorem templateFits (j : Fin 247) :
    ((RingVM.enc D.N D.K (blankRegs D)) j).length ≤ templateWidth D := by
  unfold RingVM.enc RingVM.encO blankRegs hashTemplates templateWidth
  split_ifs <;> simp <;> omega

private noncomputable def loadCount := 247*(templateWidth D+1)+1+
  D.mb*(2*EncW.fixedSize (wordEnc D n)+4)+1+(2*EncW.fixedSize (wordEnc D n)+4)+3

private theorem load_resources (row : HashSource) (i : PrI (setting D) (Fin n)) (s : Raw D n) :
    (hashLoad D n row i).LoopFree ∧ (hashLoad D n row i).pcount ≤ loadCount D n := by
  have bank := setTapes_count _ _ (templateFits D) (List.finRange 247)
  have rowCert := gather_resources D (sourceField D n row) Enum.list s
  have col := field_resources (columnField D n i) s
  have rowCount := rowCert.2.2.2
  let L := EncW.fixedSize (wordEnc D n)
  change (hashRow D n row).pcount ≤ (Enum.list (α := Wb D)).length*(2*L+4)+1 at rowCount
  have len : (Enum.list (α := Wb D)).length = D.mb := Prog.len_fin _
  rw [len] at rowCount
  change (Field.append _ ((Enum.list (α := Wb D)).length*1)).LoopFree ∧
    (Field.append _ ((Enum.list (α := Wb D)).length*1)).pcount ≤ 2*L+4 at col
  simp only [Nat.mul_one] at col
  refine ⟨⟨mapStraight _ _ (setTapes_loopFree ..),mapStraight _ _ rowCert.2.2.1,trivial,trivial,
    mapStraight _ _ col.1,trivial⟩,?_⟩
  simp only [hashLoad,install,first,second,Tape.Prog.pcount,mapCount,loadResult,Tape.Prog.cp,clearAcc]
  simp only [List.length_finRange] at bank
  unfold loadCount
  dsimp only [L] at col rowCount
  omega

private theorem return_resources : hashReturn.LoopFree ∧ hashReturn.pcount ≤ 249 := by
  have bank := setTapes_count (fun _ : Fin 247 => ([] : List Bool)) 0 (fun _ => le_rfl) (List.finRange 247)
  refine ⟨⟨trivial,mapStraight _ _ (setTapes_loopFree ..)⟩,?_⟩
  simp only [hashReturn,Tape.Prog.cp,second,Tape.Prog.pcount,mapCount,install]
  simp only [List.length_finRange] at bank
  omega

private theorem straightBudget {j : ℕ} (p : Tape.Prog j) (free : p.LoopFree) {c : ℕ}
    (count : p.pcount ≤ c) (M : ℕ) : Tape.Prog.UBP p M (c*(2*(M+c)+5)) (M+c) := by
  apply (Tape.Prog.ubp_global p M).mono
  · exact (Tape.Prog.timeBound_le_pcount p free M).trans (by gcongr)
  · exact (Tape.Prog.lenBound_le_pcount p free M).trans (by omega)

/-- Uniform bounds include scans of the supplied store, both data loads, the VM
clock and the cleanup that permits repeated use of the same register bank. -/
theorem hashBlock_resources (row : HashSource) (i : PrI (setting D) (Fin n)) (s : Raw D n) (M : ℕ) :
    let c := loadCount D n
    let p := (RingVM.compile canonicalHash).flat
    Tape.Prog.UBP (hashSource D n row i) M
      (c*(2*(M+c)+5)+(p.tbC*(M+c+1)^p.tbD+249*(2*(M+c+249)+5))) (M+c+249) ∧
      (hashSource D n row i).size ≤ 60*c+p.size+60*249 := by
  intro c p
  obtain ⟨hf,hc⟩ := load_resources D n row i s
  obtain ⟨rf,rc⟩ := return_resources
  have core : Tape.Prog.UBP (second 3 p) (M+c) (p.tbC*(M+c+1)^p.tbD) (M+c) := by
    apply (Tape.Prog.ubp_global _ _).mono
    · rw [second,Tape.Prog.timeBound_map]
      exact Tape.Prog.timeBound_le p (noGrow_flat_compile _) _
    · rw [second,Tape.Prog.lenBound_map,Tape.Prog.lenBound_eq p (noGrow_flat_compile _)]
  refine ⟨(straightBudget _ hf hc M).seq (core.seq (straightBudget _ rf rc _)),?_⟩
  have a := (Tape.Prog.size_le_pcount _ hf).trans (Nat.mul_le_mul_left 60 hc)
  have b := (Tape.Prog.size_le_pcount _ rf).trans (Nat.mul_le_mul_left 60 rc)
  simp only [hashSource,second,Tape.Prog.size_seq,Tape.Prog.size_map]
  change _ ≤ 60*loadCount D n + (RingVM.compile canonicalHash).flat.size + 60*249
  omega

set_option maxHeartbeats 1200000 in
private theorem load_degree (S : ℕ) :
    PolyCost (fun n => loadCount (dimensions (address S) n) n) 15 := by
  let b := address S
  let d := dimensions b
  have hu : PolyCost (unitSize b) 1 := ⟨b+16,fun n => by simp [unitSize]⟩
  have hn : PolyCost (fun n => (d n).N) 2 := ⟨_,ring_size_upper b⟩
  have hk : PolyCost (fun n => (d n).K) 2 := (PolyCost.const 1024).mul (hu.pow 2)
  have hm : PolyCost (fun n => (d n).mb) 4 :=
    ((PolyCost.const 3).mul (hn.mul hk)).add ((PolyCost.const 408).mul hu)
  have temp : PolyCost (fun n => templateWidth (d n)) 4 := ((((PolyCost.const 1).add hn).add hk).add (hn.mul hk)).add hm
  have scan := ((PolyCost.const 2).mul (secret_width_upper S)).add (PolyCost.const 4)
  change PolyCost (fun n => loadCount (d n) n) 15
  unfold loadCount
  exact (((((((PolyCost.const 247).mul (temp.add (PolyCost.const 1))).add (PolyCost.const 1)).add
    (hm.mul scan)).add (PolyCost.const 1)).add scan).add (PolyCost.const 3))

noncomputable def zeroState : Raw D n :=
  ⟨fun _ => 0,⟨0,0,0,0,0,0⟩,0,0,0,0,fun _ _ => false⟩

/-- A single polynomial bound works for every selected row and column at each
size. The register bank may start with polynomially many bits on every tape. -/
theorem hashBlock_degree (S : ℕ) (row : ℕ → HashSource)
    (col : ∀ n, PrI (setting (dimensions (address S) n)) (Fin n))
    (l : ℕ → Fin (3+247) → ℕ) {e : ℕ} (input : PolyCost (fun n => supB (l n)) e) :
    let block n  := hashSource (dimensions (address S) n) n (row n) (col n)
    (∃ d, PolyCost (fun n => (block n).timeBoundT (l n)) d) ∧
      PolyCost (fun n => supB ((block n).lenBoundT (l n))) (max e 15) ∧
      PolyCost (fun n => (block n).size) 15 := by
  intro block
  let p := (RingVM.compile canonicalHash).flat
  have count := load_degree S
  have mid := input.add count
  have last := mid.add (PolyCost.const 249)
  have scan := fun {f : ℕ → ℕ} {a : ℕ} (h : PolyCost f a) =>
    ((PolyCost.const 2).mul h).add (PolyCost.const 5)
  have clock := (count.mul (scan mid)).add (((PolyCost.const p.tbC).mul
    ((mid.add (PolyCost.const 1)).pow p.tbD)).add ((PolyCost.const 249).mul (scan last)))
  have cert n := hashBlock_resources _ n (row n) (col n) (zeroState ..) (supB (l n))
  have run n := (cert n).1 _ (le_supB _)
  exact ⟨⟨_,clock.mono fun n => (run n).1⟩,by simpa only [Nat.max_zero] using (last.mono (f := fun n => supB ((block n).lenBoundT (l n))) (fun n => Finset.sup_le fun j _ => (run n).2 j)),
    ((((PolyCost.const 60).mul count).add (PolyCost.const p.size)).add (PolyCost.const (60*249))).mono
      (fun n => (cert n).2)⟩

noncomputable abbrev hashBlock (row : Fin 2) := hashSource D n (.publicRow row)

theorem hashBlock_run (row : Fin 2) (i : PrI (setting D) (Fin n)) (s : Raw D n) (old : Store 247) :
    (hashBlock D n row i).run (banks ![(wordEnc D n).enc s,[],[]] old) =
      banks ![(wordEnc D n).enc s,(rEnc D).enc (hpOf (publicData D n s).Bb s.2.2.2.2.2.2 i row),[]]
        (fun _ : Fin 247 => []) := hashSource_run D n (.publicRow row) i s old

private def addCanonical : RingVM.Code := .seq (.add xAcc xV xZ) (.canon xAcc xAcc)

private noncomputable def addRegs (g : Rg D) : St :=
  Function.update (fun _ => []) xZ ((rEnc D).enc g)

/-- Add a public ring constant to the intermediate word on tape one. -/
noncomputable def addConstant (g : Rg D) : Tape.Prog (3+247) :=
  (second 3 (install (RingVM.enc D.N D.K (addRegs D g)))).seq ((loadResult xV).seq
    ((second 3 (RingVM.compile addCanonical).flat).seq hashReturn))

theorem addConstant_run (g v : Rg D) (raw : List Bool) (old : Store 247) :
    (addConstant D g).run (banks ![raw,(rEnc D).enc v,[]] old) =
      banks ![raw,(rEnc D).enc (v+g),[]] (fun _ => []) := by
  let w := Function.update (addRegs D g) xV ((rEnc D).enc v)
  let sum := addRMW D.N D.K ((rEnc D).enc v) ((rEnc D).enc g)
  have len : sum.length = D.N*D.K := length_addRMW _ _ ((rEnc D).length _) _
  have dec : decRM D.N D.K sum = v+g := by
    unfold sum
    rw [decRM_addRMW ((rEnc D).length _) ((rEnc D).length _)]
    simp only [rEnc_enc,decRM_encRM D.K_pos]
  have hz : w xZ = (rEnc D).enc g := by simp [w,addRegs]
  have hv : w xV = (rEnc D).enc v := Function.update_self ..
  have res : RingVM.exec D.N D.K addCanonical w xAcc = (rEnc D).enc (v+g) := by
    simp only [addCanonical,RingVM.exec,Function.update_self,hz,hv,opd_eq ((rEnc D).length _)]
    change canonW D.N D.K (opd D.N D.K sum) = _
    rw [opd_eq len,canonW_eq D.K_pos len,dec,rEnc_enc]
  simp only [addConstant,hashReturn,Tape.Prog.run_seq]
  erw [second_run,install_run,loadResult_run,second_run,RingVM.run_flat_compile D.N_pos D.K_pos,
    copy_to_first,second_run,install_run]
  change banks (Function.update _ 1 ((RingVM.enc D.N D.K (RingVM.exec D.N D.K addCanonical w)) (tWd xAcc))) _ = _
  rw [enc_tWd,res]
  apply congrArg (fun a => banks a (fun _ : Fin 247 => []))
  funext j; fin_cases j <;> rfl

private def subCanonical : RingVM.Code := .seq (.sub xAcc xZ xV) (.canon xAcc xAcc)

/-- Subtract the running word on tape one from a field of the stored secret. -/
noncomputable def fieldMinus {f : Raw D n → Rg D} (field : Field (wordEnc D n) (rEnc D) f) :
    Tape.Prog (3+247) :=
  (second 3 (install (RingVM.enc D.N D.K (fun _ => [])))).seq ((loadResult xV).seq
    ((first 247 clearAcc).seq ((first 247 (Field.append field.offset (D.N*D.K))).seq
      ((loadResult xZ).seq ((second 3 (RingVM.compile subCanonical).flat).seq hashReturn)))))

theorem fieldMinus_run {f : Raw D n → Rg D} (field : Field (wordEnc D n) (rEnc D) f)
    (s : Raw D n) (v : Rg D) (old : Store 247) :
    let raw := (wordEnc D n).enc s
    (fieldMinus D n field).run (banks ![raw,(rEnc D).enc v,[]] old) =
      banks ![raw,(rEnc D).enc (f s-v),[]] (fun _ => []) := by
  intro raw
  let w := Function.update (Function.update (fun _ : Fin 200 => ([] : List Bool)) xV ((rEnc D).enc v))
    xZ ((rEnc D).enc (f s))
  let sub := subRMW D.N D.K ((rEnc D).enc (f s)) ((rEnc D).enc v)
  have len : sub.length = D.N*D.K := length_subRMW _ _ ((rEnc D).length _) _
  have dec : decRM D.N D.K sub = f s-v := by
    unfold sub
    rw [decRM_subRMW ((rEnc D).length _) ((rEnc D).length _)]
    simp only [rEnc_enc,decRM_encRM D.K_pos]
  have res : RingVM.exec D.N D.K subCanonical w xAcc = (rEnc D).enc (f s-v) := by
    have hz : w xZ = (rEnc D).enc (f s) := Function.update_self ..
    have hv : w xV = (rEnc D).enc v := by simp [w]
    simp only [subCanonical,RingVM.exec,Function.update_self,hz,hv,opd_eq ((rEnc D).length _)]
    change canonW D.N D.K (opd D.N D.K sub) = _
    rw [opd_eq len,canonW_eq D.K_pos len,dec,rEnc_enc]
  have read := Field.append_run field s []
  rw [List.nil_append] at read
  simp only [fieldMinus,hashReturn,Tape.Prog.run_seq]
  erw [second_run,install_run,loadResult_run,first_run,clearAcc_run,first_run,read,
    loadResult_run,second_run,RingVM.run_flat_compile D.N_pos D.K_pos,copy_to_first,second_run,install_run]
  change banks (Function.update _ 1 ((RingVM.enc D.N D.K (RingVM.exec D.N D.K subCanonical w)) (tWd xAcc))) _ = _
  rw [enc_tWd,res]
  apply congrArg (fun a => banks a (fun _ : Fin 247 => []))
  funext j; fin_cases j <;> rfl

/-- Add a stored field to the running ring word. -/
noncomputable def fieldPlus {f : Raw D n → Rg D} (field : Field (wordEnc D n) (rEnc D) f) :
    Tape.Prog (3+247) :=
  (second 3 (install (RingVM.enc D.N D.K (fun _ => [])))).seq ((loadResult xV).seq
    ((first 247 clearAcc).seq ((first 247 (Field.append field.offset (D.N*D.K))).seq
      ((loadResult xZ).seq ((second 3 (RingVM.compile addCanonical).flat).seq hashReturn)))))

theorem fieldPlus_run {f : Raw D n → Rg D} (field : Field (wordEnc D n) (rEnc D) f)
    (s : Raw D n) (v : Rg D) (old : Store 247) :
    let raw := (wordEnc D n).enc s
    (fieldPlus D n field).run (banks ![raw,(rEnc D).enc v,[]] old) =
      banks ![raw,(rEnc D).enc (v+f s),[]] (fun _ => []) := by
  intro raw
  let w := Function.update (Function.update (fun _ : Fin 200 => ([] : List Bool)) xV ((rEnc D).enc v))
    xZ ((rEnc D).enc (f s))
  let sum := addRMW D.N D.K ((rEnc D).enc v) ((rEnc D).enc (f s))
  have len : sum.length = D.N*D.K := length_addRMW _ _ ((rEnc D).length _) _
  have dec : decRM D.N D.K sum = v+f s := by
    unfold sum
    rw [decRM_addRMW ((rEnc D).length _) ((rEnc D).length _)]
    simp only [rEnc_enc,decRM_encRM D.K_pos]
  have res : RingVM.exec D.N D.K addCanonical w xAcc = (rEnc D).enc (v+f s) := by
    have hz : w xZ = (rEnc D).enc (f s) := Function.update_self ..
    have hv : w xV = (rEnc D).enc v := by simp [w]
    simp only [addCanonical,RingVM.exec,Function.update_self,hz,hv,opd_eq ((rEnc D).length _)]
    change canonW D.N D.K (opd D.N D.K sum) = _
    rw [opd_eq len,canonW_eq D.K_pos len,dec,rEnc_enc]
  have read := Field.append_run field s []
  rw [List.nil_append] at read
  simp only [fieldPlus,hashReturn,Tape.Prog.run_seq]
  erw [second_run,install_run,loadResult_run,first_run,clearAcc_run,first_run,read,
    loadResult_run,second_run,RingVM.run_flat_compile D.N_pos D.K_pos,copy_to_first,second_run,install_run]
  change banks (Function.update _ 1 ((RingVM.enc D.N D.K (RingVM.exec D.N D.K addCanonical w)) (tWd xAcc))) _ = _
  rw [enc_tWd,res]
  apply congrArg (fun a => banks a (fun _ : Fin 247 => []))
  funext j; fin_cases j <;> rfl

/-- Compute the selected entry of the initial public matrix from the raw state. -/
noncomputable def initialEntry (row : Fin 2) (c : Col D.K) : Tape.Prog (3+247) :=
  (hashBlock D n row (.inr (.inl c))).seq (addConstant D ((setting D).G row c))

set_option maxRecDepth 6500 in
theorem initialEntry_run (S t : ℕ) (s : Raw (dimensions (address S) (t+1)) (t+1))
    (row : Fin 2) (c : Col (dimensions (address S) (t+1)).K) (old : Store 247) :
    let d := dimensions (address S) (t+1)
    let raw := (wordEnc d (t+1)).enc s
    (initialEntry d (t+1) row c).run (banks ![raw,[],[]] old) =
      banks ![raw,(rEnc d).enc ((programmedKey S t s).A0 row c),[]] (fun _ => []) := by
  intro d raw
  let idx : PrI (setting d) (Fin (t+1)) := .inr (.inl c)
  let v : Rg d := hpOf (publicData d (t+1) s).Bb s.2.2.2.2.2.2 idx row
  let g := (setting d).G row c
  have val : (programmedKey S t s).A0 row c = v+g := by
    dsimp only [programmedKey,keyOfRaw,toSecret,view2,progMPK,publicData,v,g,idx,d]
    erw [Matrix.of_apply]
  rw [val,initialEntry,Tape.Prog.run_seq]
  have h := hashBlock_run d (t+1) row idx s old
  change (hashBlock d (t+1) row idx).run (banks ![raw,[],[]] old) =
    banks ![raw,(rEnc d).enc v,[]] (fun _ => []) at h
  rw [h]
  exact addConstant_run d g v raw (fun _ => [])

private theorem install_cert (w : Store 247) : Deterministic (install w) := ⟨setTapes_wf ..,setTapes_det ..⟩

private theorem ring_cert (p : RingVM.Code) (ok : loopOkB p = true) : Deterministic (RingVM.compile p).flat :=
  ⟨XProg.wf_flat _ (RingVM.wf_compile _ ok),XProg.coinFree_flat _ (RingVM.coinFree_compile _)⟩

private theorem return_cert : Deterministic hashReturn :=
  (Deterministic.prim _).seq (Deterministic.right _ (install_cert _))

theorem hashSource_cert (row : HashSource) (i : PrI (setting D) (Fin n)) : Deterministic (hashSource D n row i) := by
  have load : Deterministic (hashLoad D n row i) :=
    (Deterministic.right _ (install_cert _)).seq ((Deterministic.left _ (gather_cert ..)).seq
      ((Deterministic.prim _).seq ((Deterministic.left _ (Deterministic.prim _)).seq
        ((Deterministic.left _ (field_cert ..)).seq (Deterministic.prim _)))))
  exact load.seq ((Deterministic.right _ (ring_cert canonicalHash (by decide +kernel))).seq return_cert)

theorem addConstant_cert (g : Rg D) : Deterministic (addConstant D g) :=
  (Deterministic.right _ (install_cert _)).seq ((Deterministic.prim _).seq
    ((Deterministic.right _ (ring_cert addCanonical (by decide +kernel))).seq return_cert))

theorem fieldMinus_cert {f : Raw D n → Rg D} (p : Field (wordEnc D n) (rEnc D) f) :
    Deterministic (fieldMinus D n p) :=
  (Deterministic.right _ (install_cert _)).seq ((Deterministic.prim _).seq
    ((Deterministic.left _ (Deterministic.prim _)).seq ((Deterministic.left _ (field_cert ..)).seq
      ((Deterministic.prim _).seq ((Deterministic.right _ (ring_cert subCanonical (by decide +kernel))).seq return_cert)))))

theorem fieldPlus_cert {f : Raw D n → Rg D} (p : Field (wordEnc D n) (rEnc D) f) :
    Deterministic (fieldPlus D n p) :=
  (Deterministic.right _ (install_cert _)).seq ((Deterministic.prim _).seq
    ((Deterministic.left _ (Deterministic.prim _)).seq ((Deterministic.left _ (field_cert ..)).seq
      ((Deterministic.prim _).seq ((Deterministic.right _ (ring_cert addCanonical (by decide +kernel))).seq return_cert)))))

theorem initialEntry_cert (row : Fin 2) (c : Col D.K) : Deterministic (initialEntry D n row c) :=
  (hashSource_cert ..).seq (addConstant_cert ..)

private theorem install_size (w : Store 247) (L : ℕ) (fit : ∀ j, (w j).length ≤ L) :
    (install w).size ≤ 60*(247*(L+1)+1) := by
  have count := setTapes_count w L fit (List.finRange 247)
  rw [List.length_finRange] at count
  exact (Tape.Prog.size_le_pcount _ (setTapes_loopFree ..)).trans (Nat.mul_le_mul_left _ count)

private theorem ring_template_size (w : St) (fit : ∀ j, (w j).length ≤ D.N*D.K) :
    (install (RingVM.enc D.N D.K w)).size ≤ 60*(247*(templateWidth D+1)+1) := by
  apply install_size
  intro j
  unfold RingVM.enc RingVM.encO templateWidth
  split_ifs <;> try simp only [List.length_nil,List.length_replicate]
  all_goals
    first | omega | exact (fit _).trans (by omega)

noncomputable def arithmeticSize :=
  60*(247*(templateWidth D+1)+1) + 60*(2*EncW.fixedSize (wordEnc D n)+4) +
    ((RingVM.compile addCanonical).flat.size + (RingVM.compile subCanonical).flat.size) +
    (loadResult xV).size + clearAcc.size + (loadResult xZ).size + hashReturn.size

private theorem field_size {α β : Type} {m k : ℕ} {src : FixedEnc α m} {dst : FixedEnc β k}
    {f : α → β} (field : Field src dst f) (x : α) : (Field.append field.offset k).size ≤ 60*(2*m+4) := by
  have h := field_resources field x
  exact (Tape.Prog.size_le_pcount _ h.1).trans (Nat.mul_le_mul_left _ h.2)

theorem fieldArithmetic_size {f : Raw D n → Rg D} (p : Field (wordEnc D n) (rEnc D) f) :
    (fieldPlus D n p).size ≤ arithmeticSize D n ∧ (fieldMinus D n p).size ≤ arithmeticSize D n := by
  have h := ring_template_size D (fun _ => []) (fun _ => Nat.zero_le _)
  have read := field_size p (zeroState D n)
  change (Field.append p.offset (D.N*D.K)).size ≤ 60*(2*EncW.fixedSize (wordEnc D n)+4) at read
  simp only [fieldPlus,fieldMinus,first,second,Tape.Prog.size_map,Tape.Prog.size_seq,arithmeticSize]
  constructor <;> omega

theorem addConstant_size (g : Rg D) : (addConstant D g).size ≤ arithmeticSize D n := by
  have h := ring_template_size D (addRegs D g) (fun j => by
    by_cases eq : j = xZ
    · subst j; exact ((rEnc D).length g).le
    · simp [addRegs,Function.update_of_ne eq])
  simp only [addConstant,second,Tape.Prog.size_map,Tape.Prog.size_seq,arithmeticSize]
  omega

/-- A uniform size bound for each hash source, field operation, and ring constant. -/
noncomputable def rowSize := 120*loadCount D n + 60*(2*EncW.fixedSize (wordEnc D n)+4) +
  ((RingVM.compile canonicalHash).flat.size + (RingVM.compile addCanonical).flat.size +
    (RingVM.compile subCanonical).flat.size + (loadResult xV).size + clearAcc.size +
    (loadResult xZ).size + hashReturn.size + 60*249)

theorem arithmetic_le_rowSize : arithmeticSize D n ≤ rowSize D n := by
  unfold arithmeticSize rowSize loadCount
  omega

theorem hashSource_size (r : HashSource) (i : PrI (setting D) (Fin n)) :
    (hashSource D n r i).size ≤ rowSize D n := by
  apply (hashBlock_resources D n r i (zeroState D n) 0).2.trans
  change 60*loadCount D n + (RingVM.compile canonicalHash).flat.size + 60*249 ≤ rowSize D n
  unfold rowSize
  omega

attribute [local irreducible] PolyCost Tape.Prog.size

set_option backward.isDefEq.respectTransparency false in
theorem rowSize_degree (S : ℕ) : PolyCost (fun n => rowSize (dimensions (address S) n) n) 15 := by
  unfold rowSize
  exact (((PolyCost.const 120).mul (load_degree S)).add ((PolyCost.const 60).mul
    (((PolyCost.const 2).mul (secret_width_upper S)).add (PolyCost.const 4)))).add (PolyCost.const _)

/-- Loop depth of the three fixed ring routines used by the public and challenge serializers. -/
def rowDepth := (RingVM.compile canonicalHash).flat.tbD + (RingVM.compile addCanonical).flat.tbD +
  (RingVM.compile subCanonical).flat.tbD

private theorem rowVM_loops (c : RingVM.Code) (hc : (RingVM.compile c).flat.tbD ≤ rowDepth+1) :
    (second 3 (RingVM.compile c).flat).BoundedLoops rowDepth :=
  Tape.Prog.BoundedLoops.map _ _ (.of_noGrow _ (noGrow_flat_compile c) hc)

theorem hashSource_loops (r : HashSource) (i : PrI (setting D) (Fin n)) :
    (hashSource D n r i).BoundedLoops rowDepth :=
  ⟨.straight (load_resources D n r i (zeroState D n)).1,
    rowVM_loops _ (by unfold rowDepth; omega),.straight return_resources.1⟩

private theorem install_loops (w : Store 247) :
    (second 3 (install w)).BoundedLoops rowDepth := .map _ _ (.straight (setTapes_loopFree ..))

theorem addConstant_loops (g : Rg D) : (addConstant D g).BoundedLoops rowDepth :=
  ⟨install_loops _,trivial,rowVM_loops _ (by unfold rowDepth; omega),.straight return_resources.1⟩

theorem fieldArithmetic_loops {f : Raw D n → Rg D} (p : Field (wordEnc D n) (rEnc D) f) :
    (fieldPlus D n p).BoundedLoops rowDepth ∧ (fieldMinus D n p).BoundedLoops rowDepth := by
  have read : (first 247 (Field.append p.offset (D.N*D.K))).BoundedLoops rowDepth :=
    .map _ _ (.straight (field_resources p (zeroState D n)).1)
  constructor <;> exact ⟨install_loops _,trivial,trivial,read,trivial,
    rowVM_loops _ (by unfold rowDepth; omega),.straight return_resources.1⟩

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
