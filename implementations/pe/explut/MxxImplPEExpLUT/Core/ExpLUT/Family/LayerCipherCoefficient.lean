import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyPublic
import MxxImplPEExpLUT.Core.Utils.TapeBanks
import SigabaNeoStd.Machines.Prog.UBP
import SigabaNeoStd.Machines.Prog.Templates
import SigabaNeoStd.Machines.Prog.StraightSize

namespace AdvancedEncryption.ExpLUT.LayerFamily.Address

open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.MVM SigabaNeo.Lattices
  SigabaNeo.Lattices.Algo SigabaNeo.Lattices.Algo.NegaG AdvancedEncryption.ExpLUT.Prog
  AdvancedEncryption.PE.BranchingProgram

noncomputable def basis (D : Dims) (j : ℕ) :=
  (aut D.N (gD D))^[j] (xInvG (ZMod D.q) D.N)

private noncomputable def coefficientStore (D : Dims) (bits i j : ℕ) : St := fun k =>
  if k = rOne then encRM D.N D.K 1
  else if k = rXc then encRM D.N D.K (monoX D.N ^ (2^bits-1))
  else if k = rBit1 then [false]
  else if k = rTe then List.replicate bits false
  else if k = rTW then List.replicate (2^D.b) false
  else if k = rTb then List.replicate D.b false
  else if k = rZ then encRM D.N D.K 0
  else if k = rTtab then List.replicate (bits*2^bits*i) false
  else if k = rMu then encRM D.N D.K (basis D j)
  else []

private def coefficientTapes := (List.finRange 105).filter (· != tR rCs)

/-- Read the predicate from the one designated tape. The constants embedded in
the machine depend only on its dimensions and public loop indices. -/
noncomputable def coefficientProgram (D : Dims) (bits t i j : ℕ) : Tape.Prog 105 :=
  .seq (setTapes (enc D.N D.K (coefficientStore D bits i j)) coefficientTapes)
    (XProg.flat (compile (.seq (.drop rCs rTtab) (if i < t then cfA else cfV))))

def coefficientCapacity (D : Dims) (bits i : ℕ) :=
  D.N*D.K + D.N + D.K + bits + 2^D.b + D.b + bits*2^bits*i + 1

private noncomputable def fixedSize : ℕ := (compile (.seq (.drop rCs rTtab) cfA)).flat.size +
  (compile (.seq (.drop rCs rTtab) cfV)).flat.size

noncomputable def coefficientLimit (D : Dims) (bits i : ℕ) :=
  60*(105*(coefficientCapacity D bits i+1)+1) + fixedSize

private theorem coefficient_words (D : Dims) (bits i j : ℕ) :
    ∀ k, ((enc D.N D.K (coefficientStore D bits i j)) k).length ≤ coefficientCapacity D bits i := by
  let M := coefficientCapacity D bits i
  have powNonneg : (0 : ℤ) ≤ ((2^D.b : ℕ) : ℤ) := Int.natCast_nonneg _
  have words k : (coefficientStore D bits i j k).length ≤ M := by
    unfold coefficientStore
    split_ifs <;> simp only [length_encRM,List.length_replicate,List.length_cons,List.length_nil] <;> dsimp only [M,coefficientCapacity] <;> omega
  intro k
  rw [enc,encX_val]
  split_ifs <;> first | exact words _ | (simp only [List.length_nil,List.length_replicate] <;> dsimp only [M,coefficientCapacity] <;> omega)

noncomputable def coefficientLoader (D : Dims) (bits i j : ℕ) : Tape.Prog 105 :=
  setTapes (enc D.N D.K (coefficientStore D bits i j)) coefficientTapes

theorem coefficient_loader_bounds (D : Dims) (bits i j M : ℕ) (room : coefficientCapacity D bits i ≤ M)
    (l : Fin 105 → ℕ) (hl : ∀ k, l k ≤ M) :
    let v := (coefficientLoader D bits i j).lenBoundT l
    (∀ k, v k ≤ M) ∧ v (tR rBit1) = 1 ∧ v (tR rTe) = bits := by
  dsimp only [coefficientLoader]
  rw [setTapes_lengths]
  refine ⟨fun k => ?_, ?_, ?_⟩ <;> dsimp only
  · split <;> first | exact (coefficient_words D bits i j k).trans room | exact hl k
  · rw [ite_eq_left (by decide +kernel : tR rBit1 ∈ coefficientTapes),enc,encX_tR]
    simp [coefficientStore,rBit1,rOne,rXc]
  · rw [ite_eq_left (by decide +kernel : tR rTe ∈ coefficientTapes),enc,encX_tR]
    simp [coefficientStore,rTe,rBit1,rOne,rXc]

theorem coefficient_loader_clock_by_width (D : Dims) (bits i j : ℕ) (l : Fin 352 → ℕ) :
    let c := 106*(coefficientCapacity D bits i+1)
    (AdvancedEncryption.PE.TapeBanks.second 247 (coefficientLoader D bits i j)).timeBoundT l ≤
      c*(2*(supB l+c)+5) := by
  intro c
  let p := coefficientLoader D bits i j
  have length : coefficientTapes.length ≤ 105 := (List.length_filter_le ..).trans_eq List.length_finRange
  have count : p.pcount ≤ c := by
    apply (setTapes_count _ _ (coefficient_words D bits i j) coefficientTapes).trans
    dsimp only [c]
    have := Nat.mul_le_mul_right (coefficientCapacity D bits i+1) length
    omega
  apply (Tape.Prog.timeBoundT_le_timeBound _ _).trans
  rw [AdvancedEncryption.PE.TapeBanks.second,Tape.Prog.timeBound_map]
  apply (Tape.Prog.timeBound_le_pcount p (setTapes_loopFree _ _) _).trans
  gcongr

/-- Clock of coefficient initialization on the shared tapes of the submitted decryptor. -/
theorem coefficient_loader_clock (D : Dims) (bits i j M : ℕ)
    (room : coefficientCapacity D bits i ≤ M) (l : Fin 352 → ℕ) (hl : ∀ k, l k ≤ M) :
    (AdvancedEncryption.PE.TapeBanks.second 247 (coefficientLoader D bits i j)).timeBoundT l ≤
      24000*(M+1)^2 := by
  let p := coefficientLoader D bits i j
  have count : p.pcount ≤ 106*(M+1) := by
    have ht := setTapes_count _ _ (coefficient_words D bits i j) coefficientTapes
    have len : coefficientTapes.length ≤ 105 := (List.length_filter_le ..).trans_eq List.length_finRange
    apply ht.trans
    have h : coefficientTapes.length*(coefficientCapacity D bits i+1) ≤ 105*(M+1) :=
      Nat.mul_le_mul len (Nat.succ_le_succ room)
    omega
  have peak := Tape.Prog.supB_le_of' hl
  apply (Tape.Prog.timeBoundT_le_timeBound _ _).trans
  rw [AdvancedEncryption.PE.TapeBanks.second,Tape.Prog.timeBound_map]
  apply (Tape.Prog.timeBound_le_pcount p (setTapes_loopFree _ _) _).trans
  have mag : 2*(supB l+p.pcount)+5 ≤ 220*(M+1) := by omega
  calc _ ≤ (106*(M+1))*(220*(M+1)) := Nat.mul_le_mul count mag
       _ = 23320*(M+1)^2 := by ring
       _ ≤ _ := Nat.mul_le_mul_right _ (by decide)

theorem coefficient_loader_width (D : Dims) (bits i j : ℕ) (l : Fin 105 → ℕ) :
    (coefficientLoader D bits i j).lenBoundT l (tR rTW) = 2^D.b := by
  rw [coefficientLoader,setTapes_lengths]
  dsimp only
  rw [ite_eq_left (by decide +kernel : tR rTW ∈ coefficientTapes),enc,encX_tR]
  simp [coefficientStore,rTW,rTe,rBit1,rOne,rXc]

/-- Lengths of the immutable arithmetic templates and the initial bit-loop counter.
The offset template is the only listed width depending on the layer index. -/
def coefficientWidths (D : Dims) (bits i : ℕ) : ℕ → Option ℕ
  | 35 => some D.K
  | 36 => some D.N
  | 37 | 38 => some (D.N*D.K)
  | 62 => some 1
  | 63 => some (2^D.b)
  | 64 => some D.b
  | 65 => some bits
  | 66 => some (bits*2^bits*i)
  | 77 | 79 | 80 => some 0
  | _ => none

theorem coefficient_loaded_width (D : Dims) (bits i j : ℕ) (l : Fin 105 → ℕ)
    (r : Fin 105) {w : ℕ} (h : coefficientWidths D bits i r.val = some w) :
    (coefficientLoader D bits i j).lenBoundT l r = w := by
  unfold coefficientWidths at h
  split at h <;> try contradiction
  all_goals
    rename_i e
    have eq := Fin.ext (b := (⟨_,by omega⟩ : Fin 105)) e
    rw [eq]
    cases h
    simp [coefficientLoader,setTapes_lengths,coefficientTapes,enc,encX,coefficientStore,Fin.ext_iff,tR]

/-- State count of the table-coefficient code, including the literal offset of layer i. -/
theorem coefficientProgram_size (D : Dims) (bits t i j : ℕ) :
    (coefficientProgram D bits t i j).size ≤ coefficientLimit D bits i := by
  have fits := coefficient_words D bits i j
  have table := (Tape.Prog.size_le_pcount _ (setTapes_loopFree _ coefficientTapes)).trans
    (Nat.mul_le_mul_left 60 (setTapes_count _ _ fits coefficientTapes))
  have length : coefficientTapes.length ≤ 105 := (List.length_filter_le ..).trans_eq List.length_finRange
  apply Nat.add_le_add (table.trans (Nat.mul_le_mul_left _ (Nat.add_le_add_right (Nat.mul_le_mul_right _ length) _)))
  unfold fixedSize
  split <;> omega

theorem coefficientProgram_run (D : Dims) {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1))
    (i j : ℕ) (hi : i ≤ t) (hb : D.b ≤ D.K) (s : Store 105)
    (predicate : s (tR rCs) = matrixTableWord hS F) :
    (coefficientProgram D (address S) t i j).run s (tR rAl) =
      encRM D.N D.K (coefficients D hS F i (basis D j)) := by
  let bits := address S
  let tmpl := coefficientStore D bits i j
  let w := Function.update tmpl rCs (matrixTableWord hS F)
  let v := Function.update tmpl rCs ((matrixTableWord hS F).drop (bits*2^bits*i))
  have init : (setTapes (enc D.N D.K tmpl) coefficientTapes).run s = enc D.N D.K w := by
    rw [setTapes_run,show enc D.N D.K w = Function.update (enc D.N D.K tmpl) (tR rCs)
      (matrixTableWord hS F) from (update_tR _ _).symm]
    funext k
    by_cases h : k = tR rCs <;> simp_all [coefficientTapes,Function.update_apply]
  have popped : exec D.N D.K (.drop rCs rTtab) w = v := by
    simp [exec,w,v,tmpl,coefficientStore,Function.update_idem]
  have layout : CoefIn (K := D.K) v bits (2^D.b) D.b (monoX D.N ^ (2^bits-1)) := by
    constructor <;> simp [v,tmpl,coefficientStore]
  have mu : v rMu = encRM D.N D.K (basis D j) := by simp [v,tmpl,coefficientStore]
  have tab : v rCs = (matrixTableWord hS F).drop (bits*2^bits*i) := by simp [v]
  change ((setTapes _ _).seq _).run s _ = _
  rw [Tape.Prog.run_seq,init,run_flat_compile D.N_pos D.K_pos]
  change exec D.N D.K (if i < t then cfA else cfV) (exec D.N D.K (.drop rCs rTtab) w) rAl = _
  rw [popped]
  by_cases lt : i < t
  · rw [ite_eq_left lt, hcf_cfA D.N_pos D.K_pos v _ _ _ hb _ layout v (fun _ _ => rfl) _ mu,
      coefficients,ite_eq_left lt,tab]
  · obtain rfl : i = t := by omega
    rw [ite_eq_right lt, hcf_cfV D.K_pos v _ _ _ hb _ layout v (fun _ _ => rfl) _ mu,
      coefficients,ite_eq_right lt,tab]

end AdvancedEncryption.ExpLUT.LayerFamily.Address
