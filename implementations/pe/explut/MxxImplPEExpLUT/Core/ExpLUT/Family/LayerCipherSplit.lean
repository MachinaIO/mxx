import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerCipherDecryption
import MxxImplPEExpLUT.Core.ExpLUT.Prog.DecSplit

namespace AdvancedEncryption.ExpLUT.LayerFamily.Address

open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.RingVM SigabaNeo.Lattices SigabaNeo.Lattices.Algo
  SigabaNeo.Encode AdvancedEncryption.ExpLUT.Prog AdvancedEncryption.PE.BranchingProgram Matrix Final

variable (D : Dims) {n : ℕ}

/-- Stage the shared register bank for the growing predicate evaluation. -/
def fixC : Code := .seq (.cp 76 188) (.cp 77 189)

def splitFields : Code := ofList [splitSkC,splitCtC,fixC,.cp 177 61,.cp 176 71]

/-- `|BCol|`. -/
abbrev dmBC : ℕ := (Enum.list (α := BCol (Wb D) D.K)).length
/-- `|Jh × Col|`. -/
abbrev dmJC : ℕ := (Enum.list (α := Jh D × Col D.K)).length
/-- `|Jh|`. -/
abbrev dmJ : ℕ := (Enum.list (α := Jh D)).length
/-- `|Col|`. -/
abbrev dmCol : ℕ := (Enum.list (α := Col D.K)).length
/-- `|Dig|`. -/
abbrev dmDig : ℕ := (Enum.list (α := Dig D.K)).length
/-- `|Pos|`. -/
abbrev dmPos (n : ℕ) : ℕ := (Enum.list (α := Fin n)).length
/-- `b`, as the size of `Fin b`. -/
abbrev dmB : ℕ := (Enum.list (α := Fin D.b)).length
/-- `2`, as the size of `Fin 2`. -/
abbrev dm2 : ℕ := (Enum.list (α := Fin 2)).length

/-- **The registers before the code.** -/
structure DInit (sk : MPK (setting D) (Wb D) (Jh D) (Fin n) × Keyt D) (C : List Bool) (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin n)) (w : St) : Prop where
  c : Consts D.N D.K w
  r3 : w 3 = true :: List.replicate (D.N * D.K - 1) false
  r5 : w 5 = List.replicate (D.K - 1) false
  r6 : w 6 = List.replicate (2 * D.K * (D.N * D.K)) false
  r7 : w 7 = List.replicate (4 * D.K * (D.N * D.K)) false
  r8 : w 8 = List.replicate (2 * D.K) false
  r9 : w 9 = List.replicate 2 false
  r10 : w 10 = List.replicate (2 * (2 * D.K) * D.K * (2 * D.K * (D.N * D.K))) false
  r12 : w 12 = List.replicate (2 ^ D.b) false
  r15 : (w 15).length = D.K - 2
  r16 : (w 16).length = dmBC D * (D.N * D.K)
  r17 : (w 17).length = dmBC D
  r18 : (w 18).length = dmJC D
  r19 : (w 19).length = dmJC D * (D.N * D.K)
  r20 : (w 20).length = EncW.gD D
  r56 : w 56 = List.replicate (D.K * (D.N * D.K)) false
  r73 : w 73 = C
  r74 : (w 74).length = dmJ D
  r75 : w 75 = [true]
  r76 : w 76 = (mpkEncAt D n).enc sk.1 ++ (keyEnc D).enc sk.2
  r77 : w 77 = (ctEncAt D n).enc ct
  r180 : (w 180).length = dm2 * (dmBC D * (D.N * D.K))
  r181 : (w 181).length = dmJ D * (dm2 * (dmCol D * (D.N * D.K)))
  r182 : (w 182).length = dmPos n * (dmCol D * (D.N * D.K))
  r183 : (w 183).length = dmPos n * (dmDig D * (dm2 * (dmCol D * (D.N * D.K))))
  r184 : (w 184).length = dmB D * (dmDig D * (dm2 * (dmCol D * (D.N * D.K))))
  r185 : (w 185).length = dm2 * (D.N * D.K)
  r186 : (w 186).length = dmB D * (dmDig D * (dmCol D * (D.N * D.K)))
  r187 : (w 187).length = dmPos n * (dmDig D * (dmCol D * (D.N * D.K)))
  r188 : w 188 = List.replicate (4 * D.K) false
  r189 : w 189 = List.replicate (famMLen D) false

variable {D}

theorem vecE_enc_eq {α : Type} [Enum α] (v : α → Rg D) :
    (vecE D α).enc v = ((Enum.list (α := α)).map fun c => encRM D.N D.K (v c)).flatten := by
  show ((Enum.list (α := α)).map v).flatMap _ = _
  simp [List.flatMap, List.map_map, Function.comp_def, rEnc_enc]

theorem fun_enc_eq {α β : Type} [Enum α] {n : ℕ} (e : FixedEnc β n) (f : α → β) :
    (FixedEnc.fun (α := α) e).enc f = ((Enum.list (α := α)).map fun a => e.enc (f a)).flatten := by
  show ((Enum.list (α := α)).map f).flatMap _ = _
  simp [List.flatMap, List.map_map, Function.comp_def]

theorem matE2_enc_eq {α : Type} [Enum α] (M : Matrix (Fin 2) α (Rg D)) :
    (matE D (Fin 2) α).enc M = (vecE D α).enc (M 0) ++ (vecE D α).enc (M 1) := by
  show ((Enum.list (α := Fin 2)).map M).flatMap (vecE D α).enc = _
  show List.flatMap (vecE D α).enc [M 0, M 1] = _
  simp [List.flatMap]

theorem len_fin2 : dm2 = 2 := by simp [dm2, enum_fin]

theorem dmlen_col : dmCol D = 2 * D.K := length_col D

theorem len_jc : dmJC D = dmJ D * (2 * D.K) := by
  rw [dmJC, length_enum_prod, length_col]

/-- The words of a function into `Jh → Col → Rg` are the words over `Jh × Col`. -/
theorem funJh_enc_eq (h : Jh D → Col D.K → Rg D) :
    (FixedEnc.fun (α := Jh D) (vecE D (Col D.K))).enc h =
      ((Enum.list (α := Jh D × Col D.K)).map fun p => encRM D.N D.K (h p.1 p.2)).flatten := by
  rw [fun_enc_eq]
  show _ = (((Enum.list (α := Jh D)).product (Enum.list (α := Col D.K))).map _).flatten
  rw [map_product, List.flatten_flatten, List.map_map]
  congr 1
  refine List.map_congr_left fun j _ => ?_
  rw [vecE_enc_eq]
  rfl

theorem funJhM_enc_eq (mpk : MPK (setting D) (Wb D) (Jh D) (Fin n)) :
    (FixedEnc.fun (α := Jh D) (matE D (Fin 2) (Col D.K))).enc mpk.H =
      ((HpsW D mpk).map fun p => p.1.flatten ++ p.2.flatten).flatten := by
  refine (fun_enc_eq (α := Jh D) (matE D (Fin 2) (Col D.K)) mpk.H).trans ?_
  rw [HpsW, List.map_map]
  congr 1
  refine List.map_congr_left fun j _ => ?_
  refine (matE2_enc_eq (D := D) (α := Col D.K) (mpk.H j)).trans ?_
  exact congrArg₂ (· ++ ·) (vecE_enc_eq _) (vecE_enc_eq _)

theorem vecE2_enc_eq (d : Fin 2 → Rg D) :
    (vecE D (Fin 2)).enc d = encRM D.N D.K (d 0) ++ encRM D.N D.K (d 1) := by
  rw [vecE_enc_eq]
  show (([0, 1] : List (Fin 2)).map _).flatten = _
  simp

/-- **The word of `sk`, field by field.** -/
theorem skEnc_split (sk : MPK (setting D) (Wb D) (Jh D) (Fin n) × Keyt D) : (mpkEncAt D n).enc sk.1 ++ (keyEnc D).enc sk.2 =
    ((vecE D (BCol (Wb D) D.K)).enc (sk.1.B 0) ++ (vecE D (BCol (Wb D) D.K)).enc (sk.1.B 1)) ++
      ((FixedEnc.fun (α := Jh D) (matE D (Fin 2) (Col D.K))).enc sk.1.H ++
      ((FixedEnc.fun (α := Fin n) (vecE D (Col D.K))).enc sk.1.a ++
      ((matE D (Fin 2) (Col D.K)).enc sk.1.A0 ++
      ((FixedEnc.fun (α := Fin n) (FixedEnc.fun (α := Dig D.K) (matE D (Fin 2) (Col D.K)))).enc
        sk.1.Ain ++
      ((FixedEnc.fun (α := Fin D.b) (FixedEnc.fun (α := Dig D.K) (matE D (Fin 2) (Col D.K)))).enc
        sk.1.Aaut ++
      ((vecE D (Fin 2)).enc sk.1.d ++ (keyEnc D).enc sk.2)))))) := by
  show ((matE D (Fin 2) (BCol (Wb D) D.K)).enc sk.1.B ++
      ((FixedEnc.fun (α := Jh D) (matE D (Fin 2) (Col D.K))).enc sk.1.H ++
      ((FixedEnc.fun (α := Fin n) (vecE D (Col D.K))).enc sk.1.a ++
      ((matE D (Fin 2) (Col D.K)).enc sk.1.A0 ++
      ((FixedEnc.fun (α := Fin n) (FixedEnc.fun (α := Dig D.K) (matE D (Fin 2) (Col D.K)))).enc
        sk.1.Ain ++
      ((FixedEnc.fun (α := Fin D.b) (FixedEnc.fun (α := Dig D.K) (matE D (Fin 2) (Col D.K)))).enc
        sk.1.Aaut ++ (vecE D (Fin 2)).enc sk.1.d)))))) ++ (keyEnc D).enc sk.2 = _
  rw [matE2_enc_eq (D := D) (α := BCol (Wb D) D.K) sk.1.B]
  simp only [List.append_assoc]

/-- The word of `ct`, field by field. -/
theorem ctEnc_split (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin n)) : (ctEncAt D n).enc ct =
    (vecE D (BCol (Wb D) D.K)).enc ct.b ++
      ((FixedEnc.fun (α := Jh D) (vecE D (Col D.K))).enc ct.h ++
      ((FixedEnc.fun (α := Fin D.b) (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))).enc ct.caut ++
      ((FixedEnc.fun (α := Fin n) (vecE D (Col D.K))).enc ct.cinBot ++
      ((FixedEnc.fun (α := Fin n) (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))).enc ct.cin ++
      ((vecE D (Col D.K)).enc ct.c0 ++ (rEnc D).enc ct.cm))))) := rfl

theorem length_ksW (k : Keyt D) :
    (ksW D k).length = 2 ^ D.b * dmBC D + (2 ^ D.b * dmJC D + 2 * D.K) := by
  rw [ksW_split]
  simp only [List.length_append, List.length_map, length_enum_prod, enum_fin,
    List.length_finRange]

structure Ready {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1))
    (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1))) (k : Keyt D)
    (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin (t+1))) (v : St) : Prop where
  fields : LayerInputs hS F mpk ct v
  start : PairAt D v 177 176 (mpk.A0,ct.c0)
  layout : FinalLayout D v mpk k ct (vecWords ct.c0) (vecWords (mpk.A0 0)) (vecWords (mpk.A0 1))

set_option maxHeartbeats 1600000 in
theorem splitFields_ready {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1))
    (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1))) (k : Keyt D)
    (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin (t+1))) (w : St)
    (h : DInit D (mpk,k) (matrixTableWord hS F) ct w) :
    Ready hS F mpk k ct (exec D.N D.K splitFields w) := by
  have hNK := D.N_pos
  -- the fields of `sk`
  obtain ⟨s58, s59, s60, s61, s62, s63, s64, s65, sf⟩ := exec_splitSkC (N := D.N) (K := D.K) w
    (fB0 := (vecE D (BCol (Wb D) D.K)).enc (mpk.B 0))
    (fB1 := (vecE D (BCol (Wb D) D.K)).enc (mpk.B 1))
    (fH := (FixedEnc.fun (α := Jh D) (matE D (Fin 2) (Col D.K))).enc mpk.H)
    (fa := (FixedEnc.fun (α := Fin (t+1)) (vecE D (Col D.K))).enc mpk.a)
    (fA0 := (matE D (Fin 2) (Col D.K)).enc mpk.A0)
    (fAin := (FixedEnc.fun (α := Fin (t+1)) (FixedEnc.fun (α := Dig D.K)
      (matE D (Fin 2) (Col D.K)))).enc mpk.Ain)
    (fAaut := (FixedEnc.fun (α := Fin D.b) (FixedEnc.fun (α := Dig D.K)
      (matE D (Fin 2) (Col D.K)))).enc mpk.Aaut)
    (fd := (vecE D (Fin 2)).enc mpk.d) (fk := (keyEnc D).enc k)
    (by rw [h.r76]; exact skEnc_split (mpk, k))
    (by erw [List.length_append, FixedEnc.length, FixedEnc.length, h.r180, len_fin2]; ring)
    (by erw [FixedEnc.length, h.r16])
    (by erw [FixedEnc.length, h.r181])
    (by erw [FixedEnc.length, h.r182])
    (by erw [FixedEnc.length, h.r7]
        simp only [List.length_replicate, enum_fin, List.length_finRange, length_col]; ring)
    (by erw [FixedEnc.length, h.r183])
    (by erw [FixedEnc.length, h.r184])
    (by erw [FixedEnc.length, h.r185])
  set w1 := exec D.N D.K splitSkC w with hw1
  have w1m : ∀ j : Fin 200, j = 73 ∨ j = 74 ∨ j = 75 → w1 j = w j := by
    intro j hj
    refine exec_not_mem _ _ _ ?_
    rcases hj with rfl | rfl | rfl <;> decide
  -- the fields of `ct`
  obtain ⟨t66, t67, t68, t69, t70, t71, t72, tf⟩ := exec_splitCtC (N := D.N) (K := D.K) w1
    (gb := (vecE D (BCol (Wb D) D.K)).enc ct.b)
    (gh := (FixedEnc.fun (α := Jh D) (vecE D (Col D.K))).enc ct.h)
    (gca := (FixedEnc.fun (α := Fin D.b) (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))).enc
      ct.caut)
    (gcb := (FixedEnc.fun (α := Fin (t+1)) (vecE D (Col D.K))).enc ct.cinBot)
    (gci := (FixedEnc.fun (α := Fin (t+1)) (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))).enc ct.cin)
    (gc0 := (vecE D (Col D.K)).enc ct.c0) (gcm := (rEnc D).enc ct.cm)
    (by rw [sf 77 (by decide), h.r77]; exact ctEnc_split ct)
    (by erw [FixedEnc.length, sf 16 (by decide), h.r16])
    (by erw [FixedEnc.length, sf 19 (by decide), h.r19, len_jc, length_col]; ring)
    (by erw [FixedEnc.length, sf 186 (by decide), h.r186])
    (by erw [FixedEnc.length, sf 182 (by decide), h.r182])
    (by erw [FixedEnc.length, sf 187 (by decide), h.r187])
    (by erw [FixedEnc.length, sf 6 (by decide), h.r6, length_col, List.length_replicate])
  set w2 := exec D.N D.K splitCtC w1 with hw2
  have w2m : ∀ j : Fin 200, j = 73 ∨ j = 74 ∨ j = 75 → w2 j = w1 j := by
    intro j hj
    refine exec_not_mem _ _ _ ?_
    rcases hj with rfl | rfl | rfl <;> decide
  -- the templates on `76`, `77`
  set w3 := exec D.N D.K fixC w2 with hw3
  have e3 : w3 = Function.update (Function.update w2 76 (w2 188)) 77
      (Function.update w2 76 (w2 188) 189) := rfl
  have w3lo : ∀ j : Fin 200, j.val < 58 ∨ 77 < j.val ∨ j = 73 ∨ j = 74 ∨ j = 75 → w3 j = w j := by
    intro j hj
    have h76 : j ≠ 76 := by rintro rfl; omega
    have h77 : j ≠ 77 := by rintro rfl; omega
    rw [e3, Function.update_of_ne h77, Function.update_of_ne h76]
    rcases hj with hj | hj | hj
    · rw [tf j (Or.inl (by omega)), sf j (Or.inl hj)]
    · rw [tf j (Or.inr hj), sf j (Or.inr (by omega))]
    · rw [w2m j hj, w1m j hj]
  have w3mid : ∀ j : Fin 200, 58 ≤ j.val → j.val ≤ 65 → w3 j = w1 j := by
    intro j h1 h2
    have h76 : j ≠ 76 := by rintro rfl; simp at h2
    have h77 : j ≠ 77 := by rintro rfl; simp at h2
    rw [e3, Function.update_of_ne h77, Function.update_of_ne h76, tf j (Or.inl (by omega))]
  have w3ct : ∀ j : Fin 200, 66 ≤ j.val → j.val ≤ 72 → w3 j = w2 j := by
    intro j h1 h2
    have h76 : j ≠ 76 := by rintro rfl; simp at h2
    have h77 : j ≠ 77 := by rintro rfl; simp at h2
    rw [e3, Function.update_of_ne h77, Function.update_of_ne h76]
  have w3_76 : w3 76 = List.replicate (4 * D.K) false := by
    rw [e3, Function.update_of_ne (by decide), Function.update_self, tf 188 (by decide),
      sf 188 (by decide), h.r188]
  have w3_77 : w3 77 = List.replicate (famMLen D) false := by
    rw [e3, Function.update_self, Function.update_of_ne (by decide), tf 189 (by decide),
      sf 189 (by decide), h.r189]
  -- the registers of the evaluation
  let v := exec D.N D.K splitFields w
  change Ready hS F mpk k ct v
  have state : v = Function.update (Function.update w3 177 (w3 61)) 176 (w3 71) := rfl
  have stable (j : Fin 200) (hj : j.val < 80) : v j = w3 j := by
    rw [state,Function.update_of_ne (by intro e; subst j; norm_num at hj),
      Function.update_of_ne (by intro e; subst j; norm_num at hj)]
  have lo (j : Fin 200) (hj : j.val < 58 ∨ j = 73 ∨ j = 74 ∨ j = 75) : v j = w j :=
    (stable j (by rcases hj with h|h|h|h <;> first | omega | subst j; decide)).trans (w3lo j (by tauto))
  have mid (j : Fin 200) (h1 : 58 ≤ j.val) (h2 : j.val ≤ 65) : v j = w1 j :=
    (stable j (by omega)).trans (w3mid j h1 h2)
  have high (j : Fin 200) (h1 : 66 ≤ j.val) (h2 : j.val ≤ 72) : v j = w2 j :=
    (stable j (by omega)).trans (w3ct j h1 h2)
  have c : Consts D.N D.K v := consts_of_agree h.c fun j hj => lo j (Or.inl (by omega))
  have ec : EC D v := ⟨c,
(lo 7 (by decide)).trans h.r7,
    (lo 56 (by decide)).trans h.r56,
    (lo 6 (by decide)).trans h.r6,
    (lo 8 (by decide)).trans h.r8,
    (lo 9 (by decide)).trans h.r9,
    (lo 10 (by decide)).trans h.r10,
    (stable 76 (by decide)).trans w3_76⟩
  have vm : v 177 = (matWords mpk.A0).flatten := by
    rw [state,Function.update_of_ne (by decide : (177 : Fin 200) ≠ 176),Function.update_self,
      w3mid 61 (by decide) (by decide),s61]
    exact (flatten_matWords _).symm
  have vc : v 176 = (vecWords ct.c0).flatten := by
    rw [state,Function.update_self,w3ct 71 (by decide) (by decide),t71]
    exact (flatten_vecWords _).symm
  refine ⟨?_,⟨⟨_,vm,repM_matWords _⟩,⟨_,vc,repV_vecWords _⟩⟩,?_⟩
  · exact ⟨⟨ec,(lo 5 (by decide)).trans h.r5,(stable 77 (by decide)).trans w3_77,
      (lo 73 (by decide)).trans h.r73,(mid 59 (by decide) (by decide)).trans s59,
      (high 67 (by decide) (by decide)).trans t67,(mid 63 (by decide) (by decide)).trans s63,
      (high 68 (by decide) (by decide)).trans t68⟩,(mid 62 (by decide) (by decide)).trans s62,
      (high 70 (by decide) (by decide)).trans t70,(mid 60 (by decide) (by decide)).trans s60,
      (high 69 (by decide) (by decide)).trans t69⟩
  · have l17 : (v 17).length = dmBC D := by rw [lo 17 (by decide),h.r17]
    have l18 : (v 18).length = dmJC D := by rw [lo 18 (by decide),h.r18]
    have l12 : (v 12).length = 2^D.b := by rw [lo 12 (by decide),h.r12,List.length_replicate]
    have l74 : (v 74).length = dmJ D := by rw [lo 74 (by decide),h.r74]
    have hks := length_ksW k
    exact
      { all :=
        { fin :=
          { c := c
            r16 := by rw [lo 16 (by decide), h.r16, l17]
            b := by rw [high 66 (by decide) (by decide), t66]; exact vecE_enc_eq _
            B2 := by rw [mid 58 (by decide) (by decide), s58]; exact vecE_enc_eq _
            key := by rw [mid 65 (by decide) (by decide), s65]; exact vecE_enc_eq _
            bsl := by rw [l17, bsW, List.length_map]
            B2l := by rw [l17, B2W, List.length_map]
            ksl := by rw [l12, l17, hks]; omega
            bsw := fun x hx => by
              obtain ⟨c, _, rfl⟩ := List.mem_map.mp hx; exact length_encRM _ _ _
            B2w := fun x hx => by
              obtain ⟨c, _, rfl⟩ := List.mem_map.mp hx; exact length_encRM _ _ _
            ksw := fun x hx => by
              obtain ⟨c, _, rfl⟩ := List.mem_map.mp hx; exact length_encRM _ _ _ }
          r3 := by
            rw [lo 3 (by decide), h.r3, List.length_cons, List.length_replicate]
            have := Nat.mul_pos hNK (show 0 < D.K by have := D.hK; omega); omega
          r5 := by rw [lo 5 (by decide), h.r5, List.length_replicate]
          r6 := by rw [lo 6 (by decide)]; exact h.r6
          r8 := by rw [lo 8 (by decide), h.r8, List.length_replicate]
          r15 := by rw [lo 15 (by decide)]; exact h.r15
          r18 := by rw [l18, l74, len_jc]
          r19 := by rw [lo 19 (by decide), h.r19, l18]
          r75 := by rw [lo 75 (by decide)]; exact h.r75
          H := by rw [mid 59 (by decide) (by decide), s59]; exact funJhM_enc_eq mpk
          Hl := by rw [l74, HpsW, List.length_map]
          Hw := fun p hp => by
            obtain ⟨j, _, rfl⟩ := List.mem_map.mp hp
            refine ⟨by simp [length_col], by simp [length_col], fun x hx => ?_, fun x hx => ?_⟩
            · obtain ⟨c, _, rfl⟩ := List.mem_map.mp hx; exact length_encRM _ _ _
            · obtain ⟨c, _, rfl⟩ := List.mem_map.mp hx; exact length_encRM _ _ _
          h := by rw [high 67 (by decide) (by decide), t67]; exact funJh_enc_eq ct.h
          hl := by rw [l18, hsW, List.length_map]
          hw := fun x hx => by
            obtain ⟨c, _, rfl⟩ := List.mem_map.mp hx; exact length_encRM _ _ _
          ksl := by rw [l12, l17, l18, hks]; omega
          cF := vc
          AF := vm.trans (List.flatten_append ..)
          cFl := (repV_vecWords _).len
          A0l := (repV_vecWords _).len
          A1l := (repV_vecWords _).len
          cFw := (repV_vecWords _).wid
          A0w := (repV_vecWords _).wid
          A1w := (repV_vecWords _).wid
          d := by rw [mid 64 (by decide) (by decide), s64]; exact vecE2_enc_eq _
          d0l := length_encRM _ _ _
          d1l := length_encRM _ _ _
          cm := by rw [high 72 (by decide) (by decide), t72]; exact (rEnc D).length _ }
        r3 := by rw [lo 3 (by decide)]; exact h.r3
        r12 := by exact l12
        r17 := l17
        r18 := l18
        r20 := by rw [lo 20 (by decide)]; exact h.r20
        r72 := by rw [high 72 (by decide) (by decide), t72]; rfl }

end AdvancedEncryption.ExpLUT.LayerFamily.Address
