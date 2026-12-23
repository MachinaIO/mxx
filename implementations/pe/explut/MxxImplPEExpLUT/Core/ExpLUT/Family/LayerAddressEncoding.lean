import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerAddressStreams

/-!
# The words of the encodings represent the scheme's vectors and matrices (Dec, package F4)

The fixed-length encodings of `Words.lean` (`vecE`, `matE`, families over `Dig`) are
concatenations of the words of their entries in the order of `Enum`; as lists of words
(`vecWords`, `matWords`, `famVWords`, `famMWords₀/₁`) they represent (`RepV`, `RepM`, `RepFV`)
the encoded objects: positions `cidx`, `2K a + cidx c`, `didx` are the positions in `Enum`.
-/

namespace AdvancedEncryption.ExpLUT.LayerFamily.Address

open SigabaNeo SigabaNeo.Encode SigabaNeo.Tape SigabaNeo.Tape.RingVM SigabaNeo.Lattices
  SigabaNeo.Lattices.Algo
open AdvancedEncryption.ExpLUT AdvancedEncryption.ExpLUT.Prog Matrix

variable {D : Dims} {layers : ℕ}

theorem getD_flatten_eqLen {α : Type*} {m : ℕ} (d : α) :
    ∀ (L : List (List α)), (∀ x ∈ L, x.length = m) → ∀ i j, i < L.length → j < m →
      L.flatten.getD (i * m + j) d = (L.getD i []).getD j d
  | [], _, i, j, hi, _ => by simp at hi
  | x :: L, hL, 0, j, _, hj => by
    rw [List.flatten_cons, zero_mul, zero_add, List.getD_append _ _ _ _ (by rw [hL x (by simp)]; exact hj)]
    simp
  | x :: L, hL, i + 1, j, hi, hj => by
    rw [List.flatten_cons, List.getD_append_right _ _ _ _ (by rw [hL x (by simp)]; nlinarith),
      hL x (by simp), show (i + 1) * m + j - m = i * m + j by rw [Nat.succ_mul]; omega,
      getD_flatten_eqLen d L (fun y hy => hL y (by simp [hy])) i j (by simp at hi; omega) hj]
    simp

theorem getD_map_product {β γ δ : Type*} (l₁ : List β) (l₂ : List γ) (g : β × γ → δ) (d : δ)
    {a b : ℕ} (ha : a < l₁.length) (hb : b < l₂.length) :
    ((l₁.product l₂).map g).getD (a * l₂.length + b) d = g (l₁[a], l₂[b]) := by
  have e : (l₁.product l₂).map g = (l₁.map fun x => l₂.map fun y => g (x, y)).flatten := by
    simp [List.product, List.map_flatten, List.flatMap, List.map_map, Function.comp_def]
  rw [e, getD_flatten_eqLen d _ (fun x hx => by
    obtain ⟨y, _, rfl⟩ := List.mem_map.mp hx; simp) a b (by simpa using ha) hb]
  simp only [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_eq_getElem ha,
    List.getElem?_eq_getElem hb, Option.map_some, Option.getD_some]

theorem len_prod {β γ : Type*} (l₁ : List β) (l₂ : List γ) :
    (l₁.product l₂).length = l₁.length * l₂.length := List.length_product l₁ l₂

theorem dlen_col (K : ℕ) : (Enum.list (α := Col K)).length = 2 * K := by
  show ((List.finRange 2).product (List.finRange K)).length = 2 * K
  have := List.length_product (l₁ := List.finRange 2) (l₂ := List.finRange K)
  simp only [List.length_finRange] at this
  exact this

/-- `cidx` is the position in the enumeration. -/
theorem getD_map_col {δ : Type*} (K : ℕ) (g : Col K → δ) (d : δ) (c : Col K) :
    ((Enum.list (α := Col K)).map g).getD (cidx K c) d = g c := by
  show (((List.finRange 2).product (List.finRange K)).map g).getD _ d = _
  have := getD_map_product (List.finRange 2) (List.finRange K) g d (a := c.1.val) (b := c.2.val)
    (by simpa using c.1.isLt) (by simpa using c.2.isLt)
  simp only [List.length_finRange, List.getElem_finRange] at this
  rw [cidx, this]; rfl

/-- The words of a vector. -/
noncomputable def vecWords (v : Col D.K → Rg D) : List (List Bool) :=
  (Enum.list (α := Col D.K)).map fun c => encRM D.N D.K (v c)

theorem flatten_vecWords (v : Col D.K → Rg D) : (vecWords v).flatten = (vecE D (Col D.K)).enc v := by
  show _ = ((Enum.list (α := Col D.K)).map v).flatMap _
  simp [vecWords, List.flatMap, List.map_map, Function.comp_def, rEnc_enc]

theorem repV_vecWords (v : Col D.K → Rg D) : RepV D (vecWords v) v where
  len := by rw [vecWords, List.length_map, dlen_col]
  wid x hx := by obtain ⟨c, _, rfl⟩ := List.mem_map.mp hx; exact length_encRM _ _ _
  val c := by rw [vecWords, getD_map_col, decRM_encRM D.K_pos]

/-! ### Matrices -/

/-- The words of a matrix (row-major). -/
noncomputable def matWords (M : Matrix (Fin 2) (Col D.K) (Rg D)) : List (List Bool) :=
  vecWords (M 0) ++ vecWords (M 1)

theorem flatten_matWords (M : Matrix (Fin 2) (Col D.K) (Rg D)) :
    (matWords M).flatten = (matE D (Fin 2) (Col D.K)).enc M := by
  show _ = ((Enum.list (α := Fin 2)).map M).flatMap _
  rw [matWords, List.flatten_append, flatten_vecWords, flatten_vecWords]
  show _ = List.flatMap (vecE D (Col D.K)).enc [M 0, M 1]
  simp [List.flatMap]

theorem repM_matWords (M : Matrix (Fin 2) (Col D.K) (Rg D)) : RepM D (matWords M) M :=
  RepM.of_rows (repV_vecWords _) (repV_vecWords _)

/-! ### Families over the digit positions -/

theorem dlen_dig (K : ℕ) : (Enum.list (α := Dig K)).length = 2 * (2 * K) * K := by
  show ((List.finRange 2).product ((Enum.list (α := Col K)).product (List.finRange K))).length = _
  rw [len_prod, len_prod, dlen_col]; simp; ring

theorem getElem_enum_col (K : ℕ) (c : Col K) (h : cidx K c < (Enum.list (α := Col K)).length) :
    (Enum.list (α := Col K))[cidx K c] = c := by
  have := getD_map_col K id c c
  rw [List.map_id, List.getD_eq_getElem _ _ h] at this
  exact this

theorem getD_map_dig {δ : Type*} (K : ℕ) (g : Dig K → δ) (x : δ) (d : Dig K) :
    ((Enum.list (α := Dig K)).map g).getD (didx K d) x = g d := by
  show (((List.finRange 2).product ((Enum.list (α := Col K)).product (List.finRange K))).map g).getD
    _ x = _
  have hc := cidx_lt d.2.1
  have hi := d.2.2.isLt
  have hl : ((Enum.list (α := Col K)).product (List.finRange K)).length = 2 * K * K := by
    rw [len_prod, dlen_col]; simp
  have hb : cidx K d.2.1 * K + d.2.2.val < ((Enum.list (α := Col K)).product (List.finRange K)).length := by
    rw [hl]; nlinarith
  have := getD_map_product (List.finRange 2) ((Enum.list (α := Col K)).product (List.finRange K)) g x
    (a := d.1.val) (b := cidx K d.2.1 * K + d.2.2.val) (by simpa using d.1.isLt) hb
  rw [hl] at this
  rw [didx, add_assoc, this]
  have inner := getD_map_product (Enum.list (α := Col K)) (List.finRange K) id d.2
    (a := cidx K d.2.1) (b := d.2.2.val) (by rw [dlen_col]; exact hc) (by simpa using hi)
  rw [List.map_id, List.getD_eq_getElem _ _ (by simpa [dlen_col] using hb)] at inner
  simp only [List.length_finRange] at inner
  rw [inner, getElem_enum_col]
  simp

/-- The words of a family of vectors. -/
noncomputable def famVWords (F : Dig D.K → Col D.K → Rg D) : List (List (List Bool)) :=
  (Enum.list (α := Dig D.K)).map fun d => vecWords (F d)

theorem repFV_famVWords (F : Dig D.K → Col D.K → Rg D) : RepFV D (famVWords F) F where
  len := by rw [famVWords, List.length_map, dlen_dig]
  ok v hv := by
    obtain ⟨d, _, rfl⟩ := List.mem_map.mp hv
    exact ⟨(repV_vecWords _).len, (repV_vecWords _).wid⟩
  mem d := by rw [famVWords, getD_map_dig]; exact repV_vecWords _

theorem famVW_famVWords (F : Dig D.K → Col D.K → Rg D) :
    famVW (famVWords F) = (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K))).enc F := by
  show _ = ((Enum.list (α := Dig D.K)).map F).flatMap _
  simp [famVW, famVWords, List.flatMap, List.map_map, Function.comp_def, flatten_vecWords]

/-- The row families of a family of matrices. -/
noncomputable def famMWords (Ad : Dig D.K → Matrix (Fin 2) (Col D.K) (Rg D)) (r : Fin 2) :
    List (List (List Bool)) :=
  famVWords fun d => Ad d r

theorem famMW_famMWords (Ad : Dig D.K → Matrix (Fin 2) (Col D.K) (Rg D)) :
    famMW (famMWords Ad 0) (famMWords Ad 1) =
      (FixedEnc.fun (α := Dig D.K) (matE D (Fin 2) (Col D.K))).enc Ad := by
  show _ = ((Enum.list (α := Dig D.K)).map Ad).flatMap _
  simp only [famMW, famMWords, famVWords, List.map_map, Function.comp_def, List.zipWith_map,
    List.zipWith_self, List.flatMap]
  congr 1
  erw [List.map_map]
  refine List.map_congr_left fun d _ => ?_
  show (vecWords (Ad d 0)).flatten ++ (vecWords (Ad d 1)).flatten = (matE D (Fin 2) (Col D.K)).enc (Ad d)
  rw [← flatten_matWords, matWords, List.flatten_append]

/-! ### The helper streams -/

theorem dmap_finRange_val {α : Type*} (n : ℕ) (g : ℕ → α) :
    (List.finRange n).map (fun t => g t.val) = (List.range' 0 n).map g := by
  rw [← List.range_eq_range']
  apply List.ext_getElem (by simp)
  intro k h1 h2
  simp

theorem enc_jh {β : Type} {n : ℕ} (e : FixedEnc β n) (f : Jh D → β) :
    (FixedEnc.fun (α := Jh D) e).enc f =
      ((List.finRange D.b).map fun t => e.enc (f (t, 0)) ++ e.enc (f (t, 1))).flatten := by
  show ((Enum.list (α := Jh D)).map f).flatMap e.enc = _
  show (((List.finRange D.b).product (List.finRange 2)).map f).flatMap e.enc = _
  have h2 : List.finRange 2 = [0, 1] := rfl
  rw [h2]
  simp [List.product, List.flatMap, List.map_flatten, List.flatten_flatten, Function.comp_def]

theorem enc_finb {β : Type} {n : ℕ} (e : FixedEnc β n) (f : Fin D.b → β) :
    (FixedEnc.fun (α := Fin D.b) e).enc f = ((List.finRange D.b).map fun t => e.enc (f t)).flatten := by
  show ((List.finRange D.b).map f).flatMap e.enc = _
  simp [List.flatMap, Function.comp_def]

/-- The word data of the rounds from `mpk` and `ct`. -/
noncomputable def rdOf (mpk : MPK (setting D) (Wb D) (Jh D) (Fin layers)) (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin layers)) : RData where
  width := D.b
  Hf t := if h : t < D.b then matWords (mpk.H (⟨t, h⟩, 0)) else []
  Hi t := if h : t < D.b then matWords (mpk.H (⟨t, h⟩, 1)) else []
  hf t := if h : t < D.b then vecWords (ct.h (⟨t, h⟩, 0)) else []
  hi t := if h : t < D.b then vecWords (ct.h (⟨t, h⟩, 1)) else []
  A0 t := if h : t < D.b then famMWords (mpk.Aaut ⟨t, h⟩) 0 else []
  A1 t := if h : t < D.b then famMWords (mpk.Aaut ⟨t, h⟩) 1 else []
  cw t := if h : t < D.b then famVWords (ct.caut ⟨t, h⟩) else []

theorem sH_rdOf (mpk : MPK (setting D) (Wb D) (Jh D) (Fin layers)) (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin layers)) :
    sH (rdOf mpk ct) 0 = (FixedEnc.fun (α := Jh D) (matE D (Fin 2) (Col D.K))).enc mpk.H := by
  refine Eq.trans ?_ (enc_jh (D := D) (matE D (Fin 2) (Col D.K)) mpk.H).symm
  rw [sH, show (rdOf mpk ct).width - 0 = D.b from rfl, ← dmap_finRange_val]
  congr 1
  refine List.map_congr_left fun t _ => ?_
  simp only [rdOf, dif_pos t.isLt, Fin.eta]
  exact congrArg₂ (· ++ ·) (flatten_matWords _) (flatten_matWords _)

theorem sh_rdOf (mpk : MPK (setting D) (Wb D) (Jh D) (Fin layers)) (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin layers)) :
    sh (rdOf mpk ct) 0 = (FixedEnc.fun (α := Jh D) (vecE D (Col D.K))).enc ct.h := by
  refine Eq.trans ?_ (enc_jh (D := D) (vecE D (Col D.K)) ct.h).symm
  rw [sh, show (rdOf mpk ct).width - 0 = D.b from rfl, ← dmap_finRange_val]
  congr 1
  refine List.map_congr_left fun t _ => ?_
  simp only [rdOf, dif_pos t.isLt, Fin.eta]
  exact congrArg₂ (· ++ ·) (flatten_vecWords _) (flatten_vecWords _)

theorem sA_rdOf (mpk : MPK (setting D) (Wb D) (Jh D) (Fin layers)) (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin layers)) :
    sA (rdOf mpk ct) 0 = (FixedEnc.fun (α := Fin D.b)
      (FixedEnc.fun (α := Dig D.K) (matE D (Fin 2) (Col D.K)))).enc mpk.Aaut := by
  refine Eq.trans ?_ (enc_finb (D := D) (FixedEnc.fun (α := Dig D.K) (matE D (Fin 2) (Col D.K)))
    mpk.Aaut).symm
  rw [sA, show (rdOf mpk ct).width - 0 = D.b from rfl, ← dmap_finRange_val]
  congr 1
  refine List.map_congr_left fun t _ => ?_
  simp only [rdOf, dif_pos t.isLt, Fin.eta]
  exact famMW_famMWords _

theorem sc_rdOf (mpk : MPK (setting D) (Wb D) (Jh D) (Fin layers)) (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin layers)) :
    sc (rdOf mpk ct) 0 = (FixedEnc.fun (α := Fin D.b)
      (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))).enc ct.caut := by
  refine Eq.trans ?_ (enc_finb (D := D) (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))
    ct.caut).symm
  rw [sc, show (rdOf mpk ct).width - 0 = D.b from rfl, ← dmap_finRange_val]
  congr 1
  refine List.map_congr_left fun t _ => ?_
  simp only [rdOf, dif_pos t.isLt, Fin.eta]
  exact famVW_famVWords _

/-- The word data of `mpk`, `ct` represent the helper data of the evaluation. -/
theorem rdOk_rdOf (mpk : MPK (setting D) (Wb D) (Jh D) (Fin layers)) (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin layers)) :
    RDOk D (rdOf mpk ct) (evalPub (helperMap D) mpk).aut (evalData (helperMap D) mpk ct).aut := by
  intro t ht
  have ht' : t < D.b := ht
  simp only [rdOf, dif_pos ht', evalPub, evalData, finExt]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · have : (if h : t < (setting D).b then mpk.H ((helperMap D).fwd ⟨t, h⟩) else 0) =
        mpk.H (⟨t, ht'⟩, 0) := dif_pos ht'
    rw [this]; exact repM_matWords _
  · have : (if h : t < (setting D).b then mpk.H ((helperMap D).inv ⟨t, h⟩) else 0) =
        mpk.H (⟨t, ht'⟩, 1) := dif_pos ht'
    rw [this]; exact repM_matWords _
  · have : (if h : t < (setting D).b then ct.h ((helperMap D).fwd ⟨t, h⟩) else 0) =
        ct.h (⟨t, ht'⟩, 0) := dif_pos ht'
    rw [this]; exact repV_vecWords _
  · have : (if h : t < (setting D).b then ct.h ((helperMap D).inv ⟨t, h⟩) else 0) =
        ct.h (⟨t, ht'⟩, 1) := dif_pos ht'
    rw [this]; exact repV_vecWords _
  · have : (if h : t < (setting D).b then mpk.Aaut ⟨t, h⟩ else 0) = mpk.Aaut ⟨t, ht'⟩ := dif_pos ht'
    rw [this]; exact repFV_famVWords _
  · have : (if h : t < (setting D).b then mpk.Aaut ⟨t, h⟩ else 0) = mpk.Aaut ⟨t, ht'⟩ := dif_pos ht'
    rw [this]; exact repFV_famVWords _
  · have : (if h : t < (setting D).b then ct.caut ⟨t, h⟩ else 0) = ct.caut ⟨t, ht'⟩ := dif_pos ht'
    rw [this]; exact repFV_famVWords _

/-- Rewind the four serialized helper streams and size the six round operand buffers. -/
def rewind : Code := ofList [
  .cp 164 59, .cp 165 67, .cp 166 63, .cp 167 68,
  .cp 122 7, .cp 123 7, .cp 124 6, .cp 125 6, .cp 126 77, .cp 127 10]

noncomputable def evalAddress (D : Dims) (j : ℕ) : Tape.Prog 247 :=
  .seq (XProg.flat (compile rewind)) (rounds D j D.b)

/-- Evaluate one entire address from the public key and ciphertext field encodings.
The two accumulators enter on registers 120 and 121 and leave there in the
representation of the scheme's `bitRounds` result. -/
theorem evalAddress_run (mpk : MPK (setting D) (Wb D) (Jh D) (Fin layers))
    (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin layers)) (j : ℕ)
    (A : Matrix (Fin 2) (Col D.K) (Rg D)) (c : Col D.K → Rg D) (w : St)
    (constants : EC D w) (familyTemplate : w 77 = List.replicate (famMLen D) false)
    (pub : w 59 = (FixedEnc.fun (α := Jh D) (matE D (Fin 2) (Col D.K))).enc mpk.H)
    (hct : w 67 = (FixedEnc.fun (α := Jh D) (vecE D (Col D.K))).enc ct.h)
    (pa : w 63 = (FixedEnc.fun (α := Fin D.b)
      (FixedEnc.fun (α := Dig D.K) (matE D (Fin 2) (Col D.K)))).enc mpk.Aaut)
    (ca : w 68 = (FixedEnc.fun (α := Fin D.b)
      (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))).enc ct.caut)
    (ma : ∃ ms, w 120 = ms.flatten ∧ RepM D ms A)
    (vc : ∃ vs, w 121 = vs.flatten ∧ RepV D vs c) :
    let res := bitRounds (evalPub (helperMap D) mpk).aut (evalData (helperMap D) mpk ct).aut (A,c) j D.b
    ∃ w', (evalAddress D j).run (enc D.N D.K w) = enc D.N D.K w' ∧
      (∃ ms, w' 120 = ms.flatten ∧ RepM D ms res.1) ∧
      (∃ vs, w' 121 = vs.flatten ∧ RepV D vs res.2) ∧
      (∀ k : Fin 200, k ≠ 20 → (k.val < 80 ∨ (140 ≤ k.val ∧ (k.val < 164 ∨ 168 ≤ k.val))) →
        w' k = w k) := by
  intro res
  let u := exec D.N D.K rewind w
  have frame (k : Fin 200) (hk : k.val < 122 ∨ (127 < k.val ∧ k.val < 164) ∨ 168 ≤ k.val) :
      u k = w k := by
    apply exec_not_mem
    change k ∉ ([164,165,166,167,122,123,124,125,126,127] : List (Fin 200))
    simp only [List.mem_cons,List.not_mem_nil,or_false,not_or]
    repeat' apply And.intro
    all_goals intro e; subst k; norm_num at hk
  have init : RsInv D (rdOf mpk ct) (evalPub (helperMap D) mpk).aut
      (evalData (helperMap D) mpk ct).aut (A,c) j w 0 u := by
    refine ⟨constants.of_agree (fun k hk => frame k (by omega)), ?_, ?_, ?_, ?_, ?_,
      ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, fun k _ hk => frame k (by omega)⟩
    · exact (frame 77 (by decide)).trans familyTemplate
    all_goals simp only [u,rewind,exec_ofList_cons,exec_ofList_nil,exec]
    all_goals first
      | simpa using pub.trans (sH_rdOf mpk ct).symm
      | simpa using hct.trans (sh_rdOf mpk ct).symm
      | simpa using pa.trans (sA_rdOf mpk ct).symm
      | simpa using ca.trans (sc_rdOf mpk ct).symm
      | simpa [constants.mat,constants.r6,constants.r10,familyTemplate]
      | simpa [bitRounds] using ma
      | simpa [bitRounds] using vc
  obtain ⟨v,run,hv⟩ := rounds_run (rdOk_rdOf mpk ct) init D.b le_rfl
  exact ⟨v, by rw [evalAddress,Tape.Prog.run_seq,run_flat_compile D.N_pos D.K_pos]; exact run,
    hv.A,hv.c,hv.fr⟩

end AdvancedEncryption.ExpLUT.LayerFamily.Address
