import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionPublic

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
open SigabaNeo SigabaNeo.Encode SigabaNeo.Tape PE.TapeBanks AdvancedEncryption.ExpLUT.Prog
open SigabaNeo.Lattices SigabaNeo.Lattices.Algo MVM

private abbrev bank (raw v : List Bool) :=
  banks (![raw,v,[]] : Store 3) (fun _ : Fin 247 => [])

private noncomputable def readField (D : Dims) (n : ℕ) {f : Raw D n → Rg D}
    (a : Field (wordEnc D n) (rEnc D) f) :=
  first 247 (Field.append a.offset (D.N*D.K))

private theorem readField_run (D : Dims) (n : ℕ) {f : Raw D n → Rg D}
    (a : Field (wordEnc D n) (rEnc D) f) (s : Raw D n) :
    let raw := (wordEnc D n).enc s
    (readField D n a).run (bank raw []) = bank raw ((rEnc D).enc (f s)) := by
  intro raw
  have h := Field.append_run a s []
  rw [List.nil_append] at h
  exact (first_run ..).trans (congrArg (fun v => banks v (fun _ : Fin 247 => [])) h)

/-- Pair the value of a circular sample with its independently sampled public row. -/
noncomputable def coreEntry (D : Dims) (n : ℕ) {f : Raw D n → Rg D}
    (c : Coord D) (a : Field (wordEnc D n) (rEnc D) f) (g : Rg D) :=
  (readField D n (instanceRing D n true c)).seq ((fieldPlus D n a).seq (addConstant D g))

set_option maxRecDepth 10000 in
theorem coreEntry_run (D : Dims) (n : ℕ) {f : Raw D n → Rg D}
    (c : Coord D) (a : Field (wordEnc D n) (rEnc D) f) (g : Rg D) (s : Raw D n) :
    let raw := (wordEnc D n).enc s
    (coreEntry D n c a g).run (bank raw []) =
      bank raw ((rEnc D).enc (coordV D s.2.1 c + f s + g)) := by
  intro raw
  have a₁ := readField_run D n (instanceRing D n true c) s
  have a₂ := fieldPlus_run D n a s (coordV D s.2.1 c) (fun _ => [])
  have a₃ := addConstant_run D g (coordV D s.2.1 c + f s) raw (fun _ => [])
  dsimp only [coreEntry,Tape.Prog.run_seq]
  exact ((congrArg (fun v => (addConstant D g).run ((fieldPlus D n a).run v)) a₁).trans
    (congrArg (fun v => (addConstant D g).run v) a₂)).trans a₃

theorem coreEntry_cert (D : Dims) (n : ℕ) {f : Raw D n → Rg D}
    (c : Coord D) (a : Field (wordEnc D n) (rEnc D) f) (g : Rg D) :
    Deterministic (coreEntry D n c a g) :=
  (Deterministic.left _ (field_cert ..)).seq ((fieldPlus_cert ..).seq (addConstant_cert ..))

/-- The initial and input columns use the ordinary hash. Each automorphism
column applies its selected automorphism to the same sum before adding noise. -/
private def hashCode : Option ℕ → Code
  | none => .op .add 4 0 1
  | some _ => .seq (.op .add 4 0 1) (.op .aut 4 4 5)

private noncomputable def hashRegs (D : Dims) (k : Option ℕ) : St :=
  fun r => if r = 5 then List.replicate (k.elim 0 (κD D)) false else []

private noncomputable def twist (D : Dims) (k : Option ℕ) (a : Rg D) : Rg D :=
  k.elim a (fun j => (setting D).E.σ ((setting D).kf j) a)

private theorem hash_result (D : Dims) (k : Option ℕ) (a b : Rg D) :
    MVM.exec D.N D.K (hashCode k)
      (Function.update (Function.update (hashRegs D k) 0 ((rEnc D).enc a)) 1 ((rEnc D).enc b)) 4 =
        (rEnc D).enc (twist D k (a+b)) := by
  cases k with
  | none => simp [hashCode,twist,rEnc_enc,MVM.canonW_add D.K_pos]
  | some j => simp [hashCode,hashRegs,twist,σ_kf,rEnc_enc,MVM.canonW_add D.K_pos,
      MVM.canonW_aut D.K_pos D.N_pos (κD_pos D j),MVM.exec_seq]

noncomputable def cipherHashEntry (D : Dims) (n : ℕ) (k : Option ℕ)
    (i : PrI (setting D) (Fin n)) {f : Raw D n → Rg D} (err : Field (wordEnc D n) (rEnc D) f) :=
  (combine D (hashSource D n .instanceValues i) (hashBlock D n 1 i) (hashRegs D k) (hashCode k)).seq
    (first 105 (fieldPlus D n err))

theorem cipherHashEntry_run (D : Dims) (n : ℕ) (k : Option ℕ)
    (i : PrI (setting D) (Fin n)) {f : Raw D n → Rg D}
    (err : Field (wordEnc D n) (rEnc D) f) (s : Raw D n) :
    let raw := (wordEnc D n).enc s
    let core := redCore s.2.1 s.2.2.1 s.2.2.2.1 s.2.2.2.2.1
    let v := (fun j => core.1 (.inl j)) ⬝ᵥ bv (s.2.2.2.2.2.2 i)
    (cipherHashEntry D n k i err).run (banks (bank raw []) (fun _ => [])) =
      banks (bank raw ((rEnc D).enc (twist D k v + f s))) (fun _ : Fin 105 => []) := by
  intro raw core v
  let h (row : HashSource) := ∑ j, sourceRow D n s row j * bitVal (s.2.2.2.2.2.2 i j)
  have val : v = h .instanceValues + h (.publicRow 1) := by
    change (∑ j, (s.2.1.vB (.inl j) + s.2.2.1 (.inl j)) * bitVal (s.2.2.2.2.2.2 i j)) = _
    simp only [add_mul,Finset.sum_add_distrib]
    rfl
  have sum := combine_run D raw ((rEnc D).enc (h .instanceValues)) ((rEnc D).enc (h (.publicRow 1)))
    _ _ (hashRegs D k) (hashCode k) (fun _ => []) (fun _ => [])
    (hashSource_run D n .instanceValues i s _) (hashSource_run D n (.publicRow 1) i s _)
  rw [hash_result,← val] at sum
  rw [cipherHashEntry,Tape.Prog.run_seq,sum,first_run]
  exact congrArg (fun x => banks x (fun _ : Fin 105 => [])) (fieldPlus_run D n err s _ _)

theorem cipherHashEntry_cert (D : Dims) (n : ℕ) (k : Option ℕ)
    (i : PrI (setting D) (Fin n)) {f : Raw D n → Rg D} (err : Field (wordEnc D n) (rEnc D) f) :
    Deterministic (cipherHashEntry D n k i err) :=
  (combine_cert _ _ _ _ _ (hashSource_cert ..) (hashSource_cert ..) (by cases k <;> trivial)).seq
    (Deterministic.left _ (fieldPlus_cert ..))

noncomputable def cipherEntrySize (D : Dims) (n : ℕ) :=
  matrixSize D n + 3*rowSize D n + (MVM.compile (hashCode none)).flat.size +
    (MVM.compile (hashCode (some 0))).flat.size

theorem coreEntry_size (D : Dims) (n : ℕ) {f : Raw D n → Rg D} (c : Coord D)
    (a : Field (wordEnc D n) (rEnc D) f) (g : Rg D) : (coreEntry D n c a g).size ≤ cipherEntrySize D n := by
  have field := field_resources (instanceRing D n true c) (zeroState D n)
  have read := (Tape.Prog.size_le_pcount _ field.1).trans (Nat.mul_le_mul_left 60 field.2)
  change (Field.append _ (D.N*D.K)).size ≤ 60*(2*EncW.fixedSize (wordEnc D n)+4) at read
  have plus := (fieldArithmetic_size D n a).1.trans (arithmetic_le_rowSize D n)
  have add := (addConstant_size D n g).trans (arithmetic_le_rowSize D n)
  simp only [coreEntry,readField,first,Tape.Prog.size_map,Tape.Prog.size_seq,cipherEntrySize,matrixSize]
  omega

theorem cipherHashEntry_size (D : Dims) (n : ℕ) (k : Option ℕ) (i : PrI (setting D) (Fin n))
    {f : Raw D n → Rg D} (err : Field (wordEnc D n) (rEnc D) f) :
    (cipherHashEntry D n k i err).size ≤ cipherEntrySize D n := by
  have reg r : ((hashRegs D k) r).length ≤ 2*D.N+D.K+D.N*D.K := by
    unfold hashRegs
    split_ifs
    · simp only [List.length_replicate]
      cases k with
      | none => exact Nat.zero_le _
      | some j =>
        have h : κD D j < 2*D.N := Nat.mod_lt _ (by have := D.N_pos; omega)
        change κD D j ≤ _; omega
    · exact Nat.zero_le _
  have base := combine_size D (hashSource D n .instanceValues i) (hashBlock D n 1 i) (hashRegs D k) (hashCode k) reg
  have hl := hashSource_size D n .instanceValues i
  have hr := hashSource_size D n (.publicRow 1) i
  have read := (fieldArithmetic_size D n err).1.trans (arithmetic_le_rowSize D n)
  have op : (MVM.compile (hashCode k)).flat.size ≤ (MVM.compile (hashCode none)).flat.size +
      (MVM.compile (hashCode (some 0))).flat.size := by
    cases k with
    | none => exact Nat.le_add_right _ _
    | some j => exact Nat.le_add_left _ _
  simp only [cipherHashEntry,first,Tape.Prog.size_map,Tape.Prog.size_seq]
  apply (Nat.add_le_add base read).trans
  unfold hashBlock cipherEntrySize matrixSize
  omega

attribute [local irreducible] PolyCost Tape.Prog.size

set_option backward.isDefEq.respectTransparency false in
theorem cipherEntrySize_degree (S : ℕ) : PolyCost (fun n => cipherEntrySize (dimensions (address S) n) n) 15 := by
  unfold cipherEntrySize
  exact ((((matrixSize_degree S).add ((PolyCost.const 3).mul (rowSize_degree S))).add (PolyCost.const _))).add (PolyCost.const _)

def cipherDepth := matrixDepth + (MVM.compile (hashCode none)).flat.tbD +
  (MVM.compile (hashCode (some 0))).flat.tbD

theorem row_le_cipherDepth : rowDepth ≤ cipherDepth :=
  row_le_matrixDepth.trans (by unfold cipherDepth; omega)

theorem coreEntry_loops (D : Dims) (n : ℕ) {f : Raw D n → Rg D} (c : Coord D)
    (a : Field (wordEnc D n) (rEnc D) f) (g : Rg D) : (coreEntry D n c a g).BoundedLoops rowDepth :=
  ⟨.map _ _ (.straight (field_resources (instanceRing D n true c) (zeroState D n)).1),
    (fieldArithmetic_loops ..).1,addConstant_loops ..⟩

theorem cipherHashEntry_loops (D : Dims) (n : ℕ) (k : Option ℕ) (i : PrI (setting D) (Fin n))
    {f : Raw D n → Rg D} (err : Field (wordEnc D n) (rEnc D) f) :
    (cipherHashEntry D n k i err).BoundedLoops cipherDepth := by
  refine ⟨combine_loops _ _ _ _ _ _ (.weaken _ (hashSource_loops ..) row_le_cipherDepth)
    (.weaken _ (hashSource_loops ..) row_le_cipherDepth) ?_,
    .map _ _ (.weaken _ (fieldArithmetic_loops D n err).1 row_le_cipherDepth)⟩
  cases k with
  | none => exact .of_noGrow _ (by decide +kernel) (by unfold cipherDepth; omega)
  | some j =>
    change (MVM.compile (hashCode (some 0))).flat.BoundedLoops cipherDepth
    exact .of_noGrow _ (by decide +kernel) (by unfold cipherDepth; omega)

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
