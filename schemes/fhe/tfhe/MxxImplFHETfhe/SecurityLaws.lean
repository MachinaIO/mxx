import MxxImplFHETfhe.Machines

/-!
# Exact Distribution Equivalences for TFHE IND-CPA (`MxxImplFHETfhe.SecurityLaws`)

Establishes the exact PMF identities driving the zero-loss 1-hybrid IND-CPA reduction
for bootstrapped CGGI TFHE from `GeneralCircularRLWE.Game (tfheCircParams κ)`:

1. `tfheImpl_run_keyGen_eq`: `tfheImpl.KeyGen` has the exact law `(keyGenLaw κ).map fun p => [bits p.1, bits p.2]`.
2. `tfheImpl_run_enc_eq_mask`: `tfheImpl.Enc sk μ` equals drawing `base ← encBaseLaw κ sk` and
   applying `maskCT κ base μ`.
3. `keyGen_encBases_eq_circTfhe`: jointly drawing `(sk, evk) ← keyGenLaw κ` together with
   `κ + 1` independent encryption masks `base_0, ..., base_κ ← encBaseLaw κ sk` has the exact
   distribution `(GeneralCircularRLWE.pairSampleLaw (tfheBkComp κ) (tfheLweComp κ) (tfheBkShift κ) (tfheLweShift κ)).map (extractTfhe κ)`.
4. `extractTfhe_uniform` & `idealLaw_eq`: the ideal `GeneralCircularRLWE` sample pushes forward
   bijectively to the exact uniform distribution on `TfheEvk κ × (Fin (κ + 1) → TfheCT κ)`.
5. `uniform_maskCT`: shifting a uniform `TfheCT κ` by `maskCT κ · μ` preserves uniformity
   identically, giving exact zero advantage in Hybrid 1.
-/

namespace MxxImplFHETfhe

open MxxFHEPrimitive SigabaNeo SigabaNeo.DSL SigabaNeo.Lattices LatticeIR Cslib Cslib.Probability

private theorem neZero_pow2 (k : ℕ) : NeZero (2 ^ k) := ⟨by positivity⟩
local instance (κ : ℕ) : NeZero (tfheQ κ) := neZero_pow2 (tfheW κ)

private theorem tfheQ_pos (κ : ℕ) : 0 < tfheQ κ := by unfold tfheQ; positivity
private theorem tfheRingN_pos (κ : ℕ) : 0 < tfheRingN κ := by unfold tfheRingN; positivity
private theorem tfheW_pos (κ : ℕ) : 0 < tfheW κ := by unfold tfheW; omega
private theorem tfheN_pos (κ : ℕ) : 0 < tfheN κ := by unfold tfheN; omega

private theorem mem_decodeFixedNatList_lt (n w : ℕ) (bs : List Bool) {x : ℕ}
    (hx : x ∈ decodeFixedNatList n w bs) : x < 2 ^ w := by
  unfold decodeFixedNatList at hx
  simp only [List.mem_map, BitString.listRows, List.mem_range] at hx
  obtain ⟨row, ⟨i, _, rfl⟩, rfl⟩ := hx
  exact (BitString.binaryValue_lt_two_pow _).trans_le
    (Nat.pow_le_pow_right (by decide) (by unfold BitString.listRow; exact List.length_take_le _ _))

private theorem div_lt_of_lt_mul_right {a b c : ℕ} (h : a < b * c) : a / c < b :=
  Nat.div_lt_of_lt_mul (mul_comm b c ▸ h)

/-! ## 1. Finite-type equivalences and generic uniform/sampleList bridges -/

def negacyclicEquiv (R : Type*) (N : ℕ) : Negacyclic R N ≃ (Fin N → R) where
  toFun p := p.coeffs
  invFun f := Negacyclic.ofCoeffs f
  left_inv p := by cases p; rfl
  right_inv _ := rfl

def tfheSKEquiv (κ : ℕ) : TfheSK κ ≃ (Fin (tfheN κ) → Bool) where
  toFun sk := sk.s
  invFun s := ⟨s⟩
  left_inv sk := by cases sk; rfl
  right_inv _ := rfl

def tfheCTEquiv (κ : ℕ) : TfheCT κ ≃ (Fin (tfheN κ) → ZMod (tfheQ κ)) × ZMod (tfheQ κ) where
  toFun ct := (ct.a, ct.b)
  invFun p := ⟨p.1, p.2⟩
  left_inv ct := by cases ct; rfl
  right_inv _ := rfl

def tfheEvkEquiv (κ : ℕ) :
    TfheEvk κ ≃
      ((Fin (tfheN κ * (2 * tfheW κ)) → Fin (tfheRingN κ) → ZMod (tfheQ κ)) ×
       (Fin (tfheN κ * (2 * tfheW κ)) → Fin (tfheRingN κ) → ZMod (tfheQ κ))) ×
      ((Fin (tfheRingN κ * tfheW κ) → Fin (tfheN κ) → ZMod (tfheQ κ)) ×
       (Fin (tfheRingN κ * tfheW κ) → ZMod (tfheQ κ))) where
  toFun evk :=
    ((fun r => (evk.bkA r).coeffs, fun r => (evk.bkB r).coeffs),
     (evk.kskA, evk.kskB))
  invFun p :=
    ⟨fun r => Negacyclic.ofCoeffs (p.1.1 r),
     fun r => Negacyclic.ofCoeffs (p.1.2 r),
     p.2.1, p.2.2⟩
  left_inv evk := by cases evk; rfl
  right_inv _ := rfl

noncomputable instance (κ : ℕ) : Fintype (TfheSK κ) := Fintype.ofEquiv _ (tfheSKEquiv κ).symm
instance (κ : ℕ) : Nonempty (TfheSK κ) := ⟨⟨fun _ => false⟩⟩

noncomputable instance (κ : ℕ) : Fintype (TfheCT κ) := Fintype.ofEquiv _ (tfheCTEquiv κ).symm
instance (κ : ℕ) : Nonempty (TfheCT κ) := ⟨⟨0, 0⟩⟩

noncomputable instance (κ : ℕ) : Fintype (TfheEvk κ) := Fintype.ofEquiv _ (tfheEvkEquiv κ).symm
instance (κ : ℕ) : Nonempty (TfheEvk κ) := ⟨⟨fun _ => 0, fun _ => 0, fun _ _ => 0, fun _ => 0⟩⟩

open Classical in
theorem map_uniform_equiv {α β : Type} [Fintype α] [Nonempty α] [Fintype β] [Nonempty β]
    (e : α ≃ β) :
    (PMF.uniformOfFintype α).map e = PMF.uniformOfFintype β := by
  ext y
  rw [PMF.map_apply]
  have hsum : ∑' a : α, (if y = e a then (PMF.uniformOfFintype α) a else 0) =
      (PMF.uniformOfFintype α) (e.symm y) := by
    rw [tsum_eq_single (e.symm y)]
    · simp
    · intro a ha
      have hne : y ≠ e a := fun h => ha (by rw [h, e.symm_apply_apply])
      simp [hne]
  rw [hsum, PMF.uniformOfFintype_apply, PMF.uniformOfFintype_apply, Fintype.card_congr e]

private theorem sampleList_uniform_map_fin {α : Type} [Fintype α] [Nonempty α] [Inhabited α] (n : ℕ) :
    (sampleList (PMF.uniformOfFintype α) n).map (fun l (i : Fin n) => l.getD i.val default) =
      PMF.uniformOfFintype (Fin n → α) := by
  induction n with
  | zero =>
    ext f
    have h1 : (fun i : Fin 0 => ([] : List α).getD i.val default) = f := funext fun i => i.elim0
    rw [sampleList, PMF.pure_map, PMF.pure_apply, if_pos h1.symm, PMF.uniformOfFintype_apply,
      Fintype.card_unique]
    simp
  | succ n ih =>
    have hcons := map_uniform_equiv (Fin.consEquiv (fun _ : Fin (n + 1) => α))
    rw [← hcons, ← PMF.uniformOfFintype_prod, ← ih]
    simp only [sampleList, PMF.map_bind, PMF.bind_map]
    congr 1; funext x
    simp only [PMF.map_comp]
    congr 1; funext l; funext i
    cases i using Fin.cases with
    | zero => simp
    | succ j => simp

private theorem uniformList_decodeFixedNatList_zmod_eq {n w q : ℕ} [NeZero q] (hq : q = 2 ^ w) :
    (BitString.uniformList (n * w)).map
      (fun bs => (decodeFixedNatList n w bs).map fun x : ℕ => (x : ZMod q)) =
    sampleList (PMF.uniformOfFintype (ZMod q)) n := by
  subst hq
  exact uniformList_decodeFixedNatList_zmod n w

private theorem uniformList_map_fin_bool (n : ℕ) :
    (BitString.uniformList n).map (fun bs (i : Fin n) => bs.getD i.val false) =
      PMF.uniformOfFintype (Fin n → Bool) := by
  change ((PMF.uniformOfFintype (Fin n → Bool)).map List.ofFn).map
      (fun bs (i : Fin n) => bs.getD i.val false) = _
  rw [PMF.map_comp]
  have hid : ((fun bs (i : Fin n) => bs.getD i.val false) ∘ List.ofFn) = id := by
    funext f; funext i
    have hi : i.val < (List.ofFn f).length := by simp [i.isLt]
    rw [Function.comp_apply, List.getD_eq_getElem _ _ hi, List.getElem_ofFn]; rfl
  rw [hid, PMF.map_id]

private theorem sampleList_add {α : Type} (d : PMF α) (a b : ℕ) :
    sampleList d (a + b) =
      (sampleList d a).bind fun xs => (sampleList d b).map fun ys => xs ++ ys := by
  induction a with
  | zero =>
    rw [Nat.zero_add]
    simp only [sampleList, PMF.pure_bind, List.nil_append]
    change sampleList d b = (sampleList d b).map id
    exact (PMF.map_id _).symm
  | succ a ih =>
    rw [Nat.succ_add]
    simp only [sampleList, ih, PMF.bind_bind, PMF.map_bind, PMF.bind_map]
    congr 1; funext x
    congr 1; funext xs
    rw [PMF.map_comp]
    rfl

private theorem sampleList_length_mem {α : Type} {d : PMF α} {n : ℕ} {l : List α}
    (hl : l ∈ (sampleList d n).support) : l.length = n := by
  induction n generalizing l with
  | zero =>
    simp only [sampleList, PMF.mem_support_pure_iff] at hl; subst hl; rfl
  | succ n ih =>
    simp only [sampleList, PMF.mem_support_bind_iff, PMF.mem_support_map_iff] at hl
    obtain ⟨x, _, l', hl', rfl⟩ := hl
    simp [ih hl']

/-! ## 2. `GeneralCircularRLWE` parameter shapes and bijective extraction -/

theorem tfheCircParams_bkRows (κ : ℕ) :
    tfheBkRows κ = tfheN κ * (2 * tfheW κ) := by
  simp [tfheBkRows, tfheGadget]

theorem tfheCircParams_lweTotalRows (κ : ℕ) :
    tfheLweTotalRows κ = tfheRingN κ * tfheW κ + (tfheEncQueries κ + 1) := by
  simp [tfheLweTotalRows, tfheGadget]

/-- Extract `(evk, baseSamples[0..κ])` from a `GeneralCircularRLWE` 2-component sample `(bk, lwe)`. -/
def extractTfhe (κ : ℕ)
    (pair : ModuleLWE.Pair (tfheBkMod κ) × ModuleLWE.Pair (tfheLweMod κ)) :
    TfheEvk κ × (Fin (tfheEncQueries κ + 1) → TfheCT κ) :=
  let hbk := tfheCircParams_bkRows κ
  let hlwe := tfheCircParams_lweTotalRows κ
  let bkRow : Fin (tfheN κ * (2 * tfheW κ)) → Fin (tfheBkMod κ).m :=
    fun r => ⟨r.val, by change r.val < tfheBkRows κ; rw [hbk]; exact r.isLt⟩
  let kskRow : Fin (tfheRingN κ * tfheW κ) → Fin (tfheLweMod κ).m :=
    fun r => ⟨r.val, by change r.val < tfheLweTotalRows κ; rw [hlwe]; have := r.isLt; omega⟩
  let encRow : Fin (tfheEncQueries κ + 1) → Fin (tfheLweMod κ).m :=
    fun t => ⟨tfheRingN κ * tfheW κ + t.val, by
      change tfheRingN κ * tfheW κ + t.val < tfheLweTotalRows κ
      rw [hlwe]; have := t.isLt; omega⟩
  let evk : TfheEvk κ :=
    { bkA  := fun r => Negacyclic.ofCoeffs (pair.1.1 (bkRow r) ⟨0, Nat.zero_lt_one⟩)
      bkB  := fun r => Negacyclic.ofCoeffs (pair.1.2 (bkRow r))
      kskA := fun r c => pair.2.1 (kskRow r) c ⟨0, Nat.zero_lt_one⟩
      kskB := fun r => pair.2.2 (kskRow r) ⟨0, Nat.zero_lt_one⟩ }
  let bases : Fin (tfheEncQueries κ + 1) → TfheCT κ := fun t =>
    { a := fun c => pair.2.1 (encRow t) c ⟨0, Nat.zero_lt_one⟩
      b := pair.2.2 (encRow t) ⟨0, Nat.zero_lt_one⟩ }
  (evk, bases)

/-- `extractTfhe` is an exact bijection (`Equiv`) between `GeneralCircularRLWE` pairs and `(evk, bases)`. -/
def extractTfheEquiv (κ : ℕ) :
    (ModuleLWE.Pair (tfheBkMod κ) × ModuleLWE.Pair (tfheLweMod κ)) ≃
    (TfheEvk κ × (Fin (tfheEncQueries κ + 1) → TfheCT κ)) where
  toFun := extractTfhe κ
  invFun := fun ⟨evk, bases⟩ =>
    let hbk := tfheCircParams_bkRows κ
    let hlwe := tfheCircParams_lweTotalRows κ
    let Abk : Matrix (Fin (tfheBkMod κ).m) (Fin (tfheBkMod κ).rank)
        (Fin (tfheBkMod κ).N → ZMod (tfheBkMod κ).q) :=
      fun r _ => (evk.bkA ⟨r.val, by rw [← hbk]; exact r.isLt⟩).coeffs
    let Bbk : Fin (tfheBkMod κ).m →
        (Fin (tfheBkMod κ).N → ZMod (tfheBkMod κ).q) :=
      fun r => (evk.bkB ⟨r.val, by rw [← hbk]; exact r.isLt⟩).coeffs
    let Alwe : Matrix (Fin (tfheLweMod κ).m) (Fin (tfheLweMod κ).rank)
        (Fin (tfheLweMod κ).N → ZMod (tfheLweMod κ).q) :=
      fun r c _ =>
        if h : r.val < tfheRingN κ * tfheW κ then
          evk.kskA ⟨r.val, h⟩ c
        else
          (bases ⟨r.val - tfheRingN κ * tfheW κ, by
            have hr : r.val < tfheRingN κ * tfheW κ + (tfheEncQueries κ + 1) := by
              rw [← hlwe]; exact r.isLt
            omega⟩).a c
    let Blwe : Fin (tfheLweMod κ).m →
        (Fin (tfheLweMod κ).N → ZMod (tfheLweMod κ).q) :=
      fun r _ =>
        if h : r.val < tfheRingN κ * tfheW κ then
          evk.kskB ⟨r.val, h⟩
        else
          (bases ⟨r.val - tfheRingN κ * tfheW κ, by
            have hr : r.val < tfheRingN κ * tfheW κ + (tfheEncQueries κ + 1) := by
              rw [← hlwe]; exact r.isLt
            omega⟩).b
    ((Abk, Bbk), (Alwe, Blwe))
  left_inv := fun ⟨⟨Abk, Bbk⟩, ⟨Alwe, Blwe⟩⟩ => by
    apply Prod.ext
    · apply Prod.ext
      · funext r c j
        have hc : c = ⟨0, Nat.zero_lt_one⟩ := Fin.ext (Nat.lt_one_iff.mp c.isLt)
        subst hc; rfl
      · funext r j; rfl
    · apply Prod.ext
      · funext r c j
        have hj : j = ⟨0, Nat.zero_lt_one⟩ := Fin.ext (Nat.lt_one_iff.mp j.isLt)
        subst hj
        dsimp only [extractTfhe]
        by_cases h : r.val < tfheRingN κ * tfheW κ
        · simp only [h, ↓reduceDIte]
        · simp only [h, ↓reduceDIte]
          have hr : (⟨tfheRingN κ * tfheW κ + (r.val - tfheRingN κ * tfheW κ), by
              change tfheRingN κ * tfheW κ + (r.val - tfheRingN κ * tfheW κ) < tfheLweTotalRows κ
              rw [tfheCircParams_lweTotalRows]; have := r.isLt; change r.val < tfheLweTotalRows κ at this
              rw [tfheCircParams_lweTotalRows] at this; omega⟩ : Fin (tfheLweMod κ).m) = r :=
            Fin.ext (by dsimp; omega)
          rw [hr]
      · funext r j
        have hj : j = ⟨0, Nat.zero_lt_one⟩ := Fin.ext (Nat.lt_one_iff.mp j.isLt)
        subst hj
        dsimp only [extractTfhe]
        by_cases h : r.val < tfheRingN κ * tfheW κ
        · simp only [h, ↓reduceDIte]
        · simp only [h, ↓reduceDIte]
          have hr : (⟨tfheRingN κ * tfheW κ + (r.val - tfheRingN κ * tfheW κ), by
              change tfheRingN κ * tfheW κ + (r.val - tfheRingN κ * tfheW κ) < tfheLweTotalRows κ
              rw [tfheCircParams_lweTotalRows]; have := r.isLt; change r.val < tfheLweTotalRows κ at this
              rw [tfheCircParams_lweTotalRows] at this; omega⟩ : Fin (tfheLweMod κ).m) = r :=
            Fin.ext (by dsimp; omega)
          rw [hr]
  right_inv := fun ⟨evk, bases⟩ => by
    apply Prod.ext
    · cases evk with | mk bkA bkB kskA kskB =>
      dsimp only [extractTfhe]
      simp only [Negacyclic.ofCoeffs_coeffs, Fin.is_lt, ↓reduceDIte, Fin.eta]
    · funext t
      dsimp only [extractTfhe]
      have hnot : ¬ (tfheRingN κ * tfheW κ + t.val < tfheRingN κ * tfheW κ) := by omega
      cases h : bases t with | mk a b =>
      simp only [hnot, ↓reduceDIte, Nat.add_sub_cancel_left, Fin.eta, h]

/-- Ideal `GeneralCircularRLWE` pushes forward through `extractTfhe` to exact uniform `(evk, bases)`. -/
theorem extractTfhe_uniform (κ : ℕ) :
    (PMF.uniformOfFintype
      (ModuleLWE.Pair (tfheBkMod κ) × ModuleLWE.Pair (tfheLweMod κ))).map
        (extractTfhe κ) =
      PMF.uniformOfFintype (TfheEvk κ × (Fin (tfheEncQueries κ + 1) → TfheCT κ)) :=
  map_uniform_equiv (extractTfheEquiv κ)

/-- `GeneralCircularRLWE.idealLaw` equals uniform `(bk, lwe)` encoded by `encodePair`. -/
theorem idealLaw_eq (κ : ℕ) :
    GeneralCircularRLWE.idealLaw (tfheCircParams κ) =
      (PMF.uniformOfFintype
        (ModuleLWE.Pair (tfheBkMod κ) × ModuleLWE.Pair (tfheLweMod κ))).map
          (GeneralCircularRLWE.encodePair (tfheBkComp κ) (tfheLweComp κ)) :=
  GeneralCircularRLWE.idealLaw_pair (tfheBkComp κ) (tfheLweComp κ) (tfheBkShift κ) (tfheLweShift κ)

/-! ## 3. Exact `Enc` mask law and uniform-shift invariance -/

/-- Add the plaintext encoding of `μ : Bool` to a plaintext-independent LWE mask `base`. -/
def maskCT (κ : ℕ) (base : TfheCT κ) (μ : Bool) : TfheCT κ :=
  ⟨base.a, base.b + ((if μ then tfheDelta κ else tfheQ κ - tfheDelta κ : ℕ) : ZMod (tfheQ κ))⟩

/-- Plaintext-independent LWE encryption mask law under secret `sk`. -/
noncomputable def encBaseLaw (κ : ℕ) (sk : TfheSK κ) : PMF (TfheCT κ) :=
  (PMF.uniformOfFintype (Fin (tfheN κ) → ZMod (tfheQ κ))).bind fun a =>
  (ModuleLWE.coeffLaw (tfheQ κ) (.cbd (tfheEta κ))).map fun e =>
    ⟨a, Finset.univ.sum (fun i : Fin (tfheN κ) => a i * (if sk.s i then 1 else 0)) + e⟩

/-- Shifting a uniform `TfheCT κ` by `maskCT κ · μ` preserves uniformity identically. -/
theorem uniform_maskCT (κ : ℕ) (μ : Bool) :
    (PMF.uniformOfFintype (TfheCT κ)).map (fun ct => maskCT κ ct μ) =
      PMF.uniformOfFintype (TfheCT κ) := by
  let δ : ZMod (tfheQ κ) := ((if μ then tfheDelta κ else tfheQ κ - tfheDelta κ : ℕ) : ZMod (tfheQ κ))
  let e : TfheCT κ ≃ TfheCT κ :=
    { toFun := fun ct => ⟨ct.a, ct.b + δ⟩
      invFun := fun ct => ⟨ct.a, ct.b - δ⟩
      left_inv := fun ⟨a, b⟩ => by simp
      right_inv := fun ⟨a, b⟩ => by simp }
  exact map_uniform_equiv e

/-- `tfheImpl.Enc sk μ` equals drawing `base ← encBaseLaw κ sk` and applying `maskCT κ base μ`. -/
theorem tfheImpl_run_enc_eq_mask (κ : ℕ) (sk : TfheSK κ) (μ : Bool) :
    (tfheImpl κ).run .Enc (bits (unary κ)) [bits sk, bits μ] =
      (encBaseLaw κ sk).map fun base => [bits (maskCT κ base μ)] := by
  rw [tfheImpl_run_enc]
  unfold encCoins encBaseLaw
  rw [BitString.uniformList_add]
  have ha_law : (BitString.uniformList (tfheN κ * tfheW κ)).map
      (fun rA (i : Fin (tfheN κ)) => ((decodeFixedNatList (tfheN κ) (tfheW κ) rA).getD i.val 0 : ZMod (tfheQ κ))) =
      PMF.uniformOfFintype (Fin (tfheN κ) → ZMod (tfheQ κ)) := by
    have hu := uniformList_decodeFixedNatList_zmod_eq (n := tfheN κ) (w := tfheW κ) (q := tfheQ κ) rfl
    rw [← sampleList_uniform_map_fin (α := ZMod (tfheQ κ)) (tfheN κ), ← hu, PMF.map_comp]
    congr 1; funext rA; funext i
    have hlen : (decodeFixedNatList (tfheN κ) (tfheW κ) rA).length = tfheN κ := length_decodeFixedNatList _ _ _
    have hlen' : ((decodeFixedNatList (tfheN κ) (tfheW κ) rA).map (fun x : ℕ => (x : ZMod (tfheQ κ)))).length = tfheN κ := by
      simp [hlen]
    simp only [Function.comp_apply, List.getD_eq_getElem _ _ (by rw [hlen]; exact i.isLt),
      List.getD_eq_getElem _ _ (by rw [hlen']; exact i.isLt), List.getElem_map]
  have he_law : (BitString.uniformList (2 * tfheEta κ)).map
      (fun rE => (cbdCoeff (tfheEta κ) (tfheQ κ) rE : ZMod (tfheQ κ))) =
      ModuleLWE.coeffLaw (tfheQ κ) (.cbd (tfheEta κ)) := by
    have h1 := uniformList_cbdList_zmod 1 (tfheEta κ) (tfheQ κ)
    have h1' := congrArg (PMF.map fun l : List (ZMod (tfheQ κ)) => l.getD 0 0) h1
    rw [PMF.map_comp, one_mul] at h1'
    have hrhs : (sampleList (ModuleLWE.coeffLaw (tfheQ κ) (.cbd (tfheEta κ))) 1).map (fun l => l.getD 0 0) =
        ModuleLWE.coeffLaw (tfheQ κ) (.cbd (tfheEta κ)) := by
      rw [show (1 : ℕ) = 0 + 1 from rfl]
      simp only [sampleList, PMF.pure_map, PMF.map_bind, List.getD_cons_zero]
      exact PMF.bind_pure _
    rw [hrhs] at h1'
    rw [← h1']
    apply PMF.map_congr_on_support; intro rE hrE
    have hlen := BitString.length_of_mem_support_uniformList hrE
    simp only [Function.comp_apply, BitString.listRows, List.range_one, List.map_cons, List.map_nil,
      List.getD_cons_zero, BitString.listRow, Nat.zero_mul, List.drop_zero, List.take_left' hlen]
  rw [← ha_law, ← he_law]
  simp only [PMF.map_bind, PMF.bind_map, PMF.map_comp]
  apply PMF.bind_congr_on_support; intro rA hrA
  have hrA_len := BitString.length_of_mem_support_uniformList hrA
  dsimp only [Function.comp_apply]
  rw [PMF.map_comp]
  apply PMF.map_congr_on_support; intro rE hrE
  have hrE_len := BitString.length_of_mem_support_uniformList hrE
  have hκ : ([bits (unary κ), bits sk, bits μ].getD 0 []).length = κ := by simp [bits_unary]
  have hμ : (bits μ).getD 0 false = μ := rfl
  dsimp only [Function.comp_apply, encFn, maskCT]
  rw [hκ]
  simp only [List.getD_cons_zero, List.getD_cons_succ, hμ,
    List.take_left' hrA_len, List.drop_left' hrA_len, List.take_of_length_le (le_of_eq hrE_len)]
  set aL := decodeFixedNatList (tfheN κ) (tfheW κ) rA
  set eN := cbdCoeff (tfheEta κ) (tfheQ κ) rE
  set msgShift := if μ then tfheDelta κ else tfheQ κ - tfheDelta κ
  set bN := (lweDotList (tfheN κ) (tfheQ κ) aL (bits sk) + eN + msgShift) % tfheQ κ
  let ct : TfheCT κ :=
    ⟨fun i => (aL.getD i.val 0 : ZMod (tfheQ κ)),
     Finset.univ.sum (fun i : Fin (tfheN κ) => (aL.getD i.val 0 : ZMod (tfheQ κ)) * (if sk.s i then 1 else 0)) +
       (eN : ZMod (tfheQ κ)) + (msgShift : ZMod (tfheQ κ))⟩
  have hct_bits : bits ct = fixedNatList (tfheW κ) ((List.ofFn fun i => (ct.a i).val) ++ [ct.b.val]) := by
    unfold HasBits.bits; rfl
  change [fixedNatList (tfheW κ) (aL ++ [bN])] = [bits ct]
  rw [hct_bits]
  congr 1; congr 1
  have ha_eq : aL = List.ofFn fun i : Fin (tfheN κ) => (ct.a i).val := by
    apply List.ext_getElem (by simp [aL])
    intro i hi _
    have hi' : i < aL.length := hi
    simp only [ct, List.getElem_ofFn, List.getD_eq_getElem _ _ hi', ZMod.val_natCast]
    exact (Nat.mod_eq_of_lt (mem_decodeFixedNatList_lt _ _ _ (List.getElem_mem hi'))).symm
  have hb_eq : bN = ct.b.val := by
    have hdot := lweDotList_eq_sum (n := tfheN κ) (q := tfheQ κ) aL sk.s
    have hcast : (bN : ZMod (tfheQ κ)) = ct.b := by
      simp only [bN, ct, ZMod.natCast_mod, Nat.cast_add]
      rw [show bits sk = List.ofFn sk.s from rfl, hdot]
    rw [← hcast, ZMod.val_natCast, Nat.mod_eq_of_lt (Nat.mod_lt _ (tfheQ_pos κ))]
  rw [ha_eq, hb_eq]

/-! ## 4. Exact `KeyGen` + `(κ + 1)` encryption masks law vs `GeneralCircularRLWE.pairSampleLaw` -/

/-- Typed `(sk, evk)` parsed deterministically from `KeyGen` coins. -/
def keyGenSkEvk (κ : ℕ) (r : List Bool) : TfheSK κ × TfheEvk κ :=
  let sBits := kgSBits κ r
  let SBits := kgRLWEBits κ r
  let bkARows := kgBkARows κ r
  let bkERows := kgBkERows κ r
  let kskARows := kgKskARows κ r
  let kskEs := kgKskEs κ r
  let bkBRows := kgBkBRows κ sBits SBits bkARows bkERows
  let kskBs := kgKskBs κ sBits SBits kskARows kskEs
  let sk : TfheSK κ := ⟨fun i => sBits.getD i.val false⟩
  let evk : TfheEvk κ :=
    { bkA  := fun row => polyOfList (tfheRingN κ) (tfheQ κ) (bkARows.getD row.val [])
      bkB  := fun row => polyOfList (tfheRingN κ) (tfheQ κ) (bkBRows.getD row.val [])
      kskA := fun idx i => (((kskARows.getD idx.val []).getD i.val 0 : ℕ) : ZMod (tfheQ κ))
      kskB := fun idx => ((kskBs.getD idx.val 0 : ℕ) : ZMod (tfheQ κ)) }
  (sk, evk)

/-- Exact PMF on `(TfheSK κ × TfheEvk κ)` induced by `tfheImpl.KeyGen`. -/
noncomputable def keyGenLaw (κ : ℕ) : PMF (TfheSK κ × TfheEvk κ) :=
  (BitString.uniformList (keyGenCoins κ)).map (keyGenSkEvk κ)

private theorem flatMap_polyOfList_eq {rows N q : ℕ} [NeZero q] (rs : List (List ℕ))
    (hlen : rs.length = rows) (hrow : ∀ r ∈ rs, r.length = N) (hlt : ∀ r ∈ rs, ∀ x ∈ r, x < q) :
    (List.finRange rows).flatMap (fun r => listOfPoly (polyOfList N q (rs.getD r.val []))) = rs.flatten := by
  have hlist : (List.finRange rows).map (fun r => listOfPoly (polyOfList N q (rs.getD r.val []))) = rs := by
    apply List.ext_getElem (by simp [hlen])
    intro i hi _
    have hir : i < rs.length := by simpa [hlen] using hi
    simp only [List.getElem_map, List.getElem_finRange, Fin.val_cast, List.getD_eq_getElem _ _ hir]
    exact listOfPoly_polyOfList _ (hrow _ (List.getElem_mem _)) (hlt _ (List.getElem_mem _))
  have hflat : rs.flatten = ((List.finRange rows).map fun r => listOfPoly (polyOfList N q (rs.getD r.val []))).flatten :=
    congrArg List.flatten hlist.symm
  rw [hflat, List.flatten_eq_flatMap, List.flatMap_map]; rfl

theorem keyGenFn_eq_bits_skEvk (κ : ℕ) (r : List Bool) (hr : r.length = keyGenCoins κ) :
    keyGenFn [bits (unary κ)] r = [bits (keyGenSkEvk κ r).1, bits (keyGenSkEvk κ r).2] := by
  have hQpos := tfheQ_pos κ
  let sBits := kgSBits κ r
  let SBits := kgRLWEBits κ r
  let bkARows := kgBkARows κ r
  let bkERows := kgBkERows κ r
  let kskARows := kgKskARows κ r
  let kskEs := kgKskEs κ r
  let bkBRows := kgBkBRows κ sBits SBits bkARows bkERows
  let kskBs := kgKskBs κ sBits SBits kskARows kskEs
  have hsLen : sBits.length = tfheN κ := by
    dsimp only [sBits, kgSBits]; rw [List.length_take, hr]
    exact Nat.min_eq_left (by unfold keyGenCoins; dsimp only; omega)
  have hsk_bits : sBits = bits (keyGenSkEvk κ r).1 := by
    change sBits = List.ofFn (fun i : Fin (tfheN κ) => sBits.getD i.val false)
    exact List.ext_getElem (by simp [hsLen]) fun i hi _ => by
      simp only [List.getElem_ofFn, List.getD_eq_getElem _ _ hi]
  have hbkA_len : bkARows.length = tfheN κ * (2 * tfheW κ) := by simp [bkARows, kgBkARows, chunkRows]
  have hbkA_row : ∀ row ∈ bkARows, row.length = tfheRingN κ := by
    intro row hrow
    simp only [bkARows, kgBkARows, chunkRows, List.mem_map, List.mem_range] at hrow
    obtain ⟨idx, hidx, rfl⟩ := hrow
    simp only [List.length_take, List.length_drop, length_decodeFixedNatList]
    have : (idx + 1) * tfheRingN κ ≤ tfheN κ * (2 * tfheW κ) * tfheRingN κ :=
      Nat.mul_le_mul_right _ hidx
    rw [Nat.succ_mul] at this; omega
  have hbkA_lt : ∀ row ∈ bkARows, ∀ x ∈ row, x < tfheQ κ := by
    intro row hrow x hx
    simp only [bkARows, kgBkARows, chunkRows, List.mem_map, List.mem_range] at hrow
    obtain ⟨idx, _, rfl⟩ := hrow
    exact mem_decodeFixedNatList_lt _ _ _ (List.mem_of_mem_drop (List.mem_of_mem_take hx))
  have hbkB_len : bkBRows.length = tfheN κ * (2 * tfheW κ) := by simp [bkBRows, kgBkBRows]
  have hbkB_row : ∀ row ∈ bkBRows, row.length = tfheRingN κ := by
    intro row hrow
    simp only [bkBRows, kgBkBRows, List.mem_map, List.mem_range] at hrow
    obtain ⟨_, _, rfl⟩ := hrow; exact length_polyAddList _ _ _ _
  have hbkB_lt : ∀ row ∈ bkBRows, ∀ x ∈ row, x < tfheQ κ := by
    intro row hrow x hx
    simp only [bkBRows, kgBkBRows, List.mem_map, List.mem_range] at hrow
    obtain ⟨_, _, rfl⟩ := hrow; exact mem_polyAddList_lt hQpos _ _ hx
  have hkskA_len : kskARows.length = tfheRingN κ * tfheW κ := by simp [kskARows, kgKskARows, chunkRows]
  have hkskA_row : ∀ row ∈ kskARows, row.length = tfheN κ := by
    intro row hrow
    simp only [kskARows, kgKskARows, chunkRows, List.mem_map, List.mem_range] at hrow
    obtain ⟨idx, hidx, rfl⟩ := hrow
    simp only [List.length_take, List.length_drop, length_decodeFixedNatList]
    have : (idx + 1) * tfheN κ ≤ tfheRingN κ * tfheW κ * tfheN κ :=
      Nat.mul_le_mul_right _ hidx
    rw [Nat.succ_mul] at this; omega
  have hkskA_lt : ∀ row ∈ kskARows, ∀ x ∈ row, x < tfheQ κ := by
    intro row hrow x hx
    simp only [kskARows, kgKskARows, chunkRows, List.mem_map, List.mem_range] at hrow
    obtain ⟨idx, _, rfl⟩ := hrow
    exact mem_decodeFixedNatList_lt _ _ _ (List.mem_of_mem_drop (List.mem_of_mem_take hx))
  have hkskB_len : kskBs.length = tfheRingN κ * tfheW κ := by simp [kskBs, kgKskBs]
  have hkskB_lt : ∀ x ∈ kskBs, x < tfheQ κ := by
    intro x hx
    simp only [kskBs, kgKskBs, List.mem_map, List.mem_range] at hx
    obtain ⟨_, _, rfl⟩ := hx; exact Nat.mod_lt _ hQpos
  have h1 := flatMap_polyOfList_eq bkARows hbkA_len hbkA_row hbkA_lt
  have h2 := flatMap_polyOfList_eq bkBRows hbkB_len hbkB_row hbkB_lt
  have h3 : (List.finRange (tfheRingN κ * tfheW κ)).flatMap
      (fun idx => List.ofFn fun i : Fin (tfheN κ) => ((keyGenSkEvk κ r).2.kskA idx i).val) = kskARows.flatten := by
    have hm : (List.finRange (tfheRingN κ * tfheW κ)).map
        (fun idx => List.ofFn fun i : Fin (tfheN κ) => ((keyGenSkEvk κ r).2.kskA idx i).val) = kskARows := by
      apply List.ext_getElem (by simp [hkskA_len])
      intro idx hidx _
      have hidx' : idx < kskARows.length := by simpa [hkskA_len] using hidx
      simp only [List.getElem_map, List.getElem_finRange, Fin.val_cast]
      apply List.ext_getElem (by simp [hkskA_row _ (List.getElem_mem hidx')])
      intro i hi _
      have hi' : i < kskARows[idx].length := by simpa [hkskA_row _ (List.getElem_mem hidx')] using hi
      simp only [keyGenSkEvk, List.getElem_ofFn, Fin.val_cast, ZMod.val_natCast]
      change (kskARows.getD idx []).getD i 0 % tfheQ κ = kskARows[idx][i]
      rw [List.getD_eq_getElem _ _ hidx', List.getD_eq_getElem _ _ hi']
      exact Nat.mod_eq_of_lt (hkskA_lt _ (List.getElem_mem hidx') _ (List.getElem_mem hi'))
    rw [List.flatten_eq_flatMap, ← hm, List.flatMap_map]; rfl
  have h4 : (List.ofFn fun idx : Fin (tfheRingN κ * tfheW κ) => ((keyGenSkEvk κ r).2.kskB idx).val) = kskBs := by
    apply List.ext_getElem (by simp [hkskB_len])
    intro idx hidx _
    have hidx' : idx < kskBs.length := by simpa [hkskB_len] using hidx
    simp only [keyGenSkEvk, List.getElem_ofFn, ZMod.val_natCast]
    change kskBs.getD idx 0 % tfheQ κ = kskBs[idx]
    rw [List.getD_eq_getElem _ _ hidx']
    exact Nat.mod_eq_of_lt (hkskB_lt _ (List.getElem_mem hidx'))
  have hκ : ([bits (unary κ)].getD 0 []).length = κ := by simp [bits_unary]
  unfold keyGenFn kgEvkBits
  rw [hκ]
  have hsubQ : ∀ (p : Negacyclic (ZMod (tfheQ κ)) (tfheRingN κ)) {i1 i2 : NeZero (tfheQ κ)},
      @listOfPoly (tfheRingN κ) (tfheQ κ) i1 p = @listOfPoly (tfheRingN κ) (tfheQ κ) i2 p := fun _ {i1 i2} => by
    cases Subsingleton.elim i1 i2; rfl
  have hevk_bits : fixedNatList (tfheW κ)
      (bkARows.flatten ++ bkBRows.flatten ++ kskARows.flatten ++ kskBs) = bits (keyGenSkEvk κ r).2 := by
    have hb : bits (keyGenSkEvk κ r).2 = fixedNatList (tfheW κ) (evkCoeffs (keyGenSkEvk κ r).2) := by
      unfold HasBits.bits; rfl
    rw [hb]
    apply congrArg (fixedNatList (tfheW κ))
    unfold evkCoeffs
    have h1' : (List.finRange (tfheN κ * (2 * tfheW κ))).flatMap (fun row => listOfPoly ((keyGenSkEvk κ r).2.bkA row)) =
        bkARows.flatten := h1
    have h2' : (List.finRange (tfheN κ * (2 * tfheW κ))).flatMap (fun row => listOfPoly ((keyGenSkEvk κ r).2.bkB row)) =
        bkBRows.flatten := h2
    rw [h1', h2', h3, h4]
  change [sBits, fixedNatList (tfheW κ) (bkARows.flatten ++ bkBRows.flatten ++ kskARows.flatten ++ kskBs)] = _
  rw [hsk_bits, hevk_bits]

theorem tfheImpl_run_keyGen_eq (κ : ℕ) :
    (tfheImpl κ).run .KeyGen (bits (unary κ)) [] =
      (keyGenLaw κ).map fun p => [bits p.1, bits p.2] := by
  rw [tfheImpl_run_keyGen, keyGenLaw, PMF.map_comp]
  apply PMF.map_congr_on_support; intro r hr
  exact keyGenFn_eq_bits_skEvk κ r (BitString.length_of_mem_support_uniformList hr)

private theorem chunkRows_getD_getD (rows cols : ℕ) (xs : List ℕ) (r c : ℕ)
    (hr : r < rows) (hc : c < cols) (hlen : rows * cols ≤ xs.length) :
    ((chunkRows rows cols xs).getD r []).getD c 0 = xs.getD (r * cols + c) 0 := by
  have h1 : r < (chunkRows rows cols xs).length := by simp [chunkRows, hr]
  rw [List.getD_eq_getElem _ _ h1]
  simp only [chunkRows, List.getElem_map, List.getElem_range]
  have hlen_in : r * cols + c < xs.length := by
    have : (r + 1) * cols ≤ rows * cols := Nat.mul_le_mul_right cols hr
    rw [Nat.succ_mul] at this; omega
  have hlen_sub : c < ((xs.drop (r * cols)).take cols).length := by
    simp only [List.length_take, List.length_drop]; omega
  rw [List.getD_eq_getElem _ _ hlen_sub, List.getElem_take, List.getElem_drop,
    List.getD_eq_getElem _ _ hlen_in]

set_option maxHeartbeats 800000 in
/-- Explicit matrix/vector formula for `keyGenLaw κ` in terms of uniform secrets, uniform matrices,
and CBD error samples, matching `GeneralCircularRLWE.pairSampleLaw` row-for-row. -/
theorem keyGen_encBases_eq_circTfhe (κ : ℕ) :
    (keyGenLaw κ).bind (fun p =>
      (sampleList (encBaseLaw κ p.1) (tfheEncQueries κ + 1)).map fun ls =>
        (p.2, fun t : Fin (tfheEncQueries κ + 1) => ls.getD t.val ⟨0, 0⟩)) =
    (GeneralCircularRLWE.pairSampleLaw (tfheBkComp κ) (tfheLweComp κ) (tfheBkShift κ) (tfheLweShift κ)).map
      (extractTfhe κ) := by
  let n := tfheN κ
  let N := tfheRingN κ
  let W := tfheW κ
  let Q := tfheQ κ
  let η := tfheEta κ
  let bkRows := n * (2 * W)
  let kskRows := N * W
  let mEnc := tfheEncQueries κ + 1
  have hbkRows : tfheBkRows κ = bkRows := tfheCircParams_bkRows κ
  have hlweRows : tfheLweTotalRows κ = kskRows + mEnc := tfheCircParams_lweTotalRows κ
  -- Step 1: factor `keyGenLaw κ` into its 6 independent coin blocks
  have hkg_factor :
      keyGenLaw κ =
        (PMF.uniformOfFintype (Fin n → Bool)).bind fun s =>
        (PMF.uniformOfFintype (Fin N → Bool)).bind fun S =>
        (PMF.uniformOfFintype (Fin bkRows → Fin N → ZMod Q)).bind fun Abk =>
        (sampleList (ModuleLWE.coeffLaw Q (.cbd η)) (bkRows * N)).bind fun eBkL =>
        (PMF.uniformOfFintype (Fin kskRows → Fin n → ZMod Q)).bind fun Aksk =>
        (sampleList (ModuleLWE.coeffLaw Q (.cbd η)) kskRows).map fun eKskL =>
          let SPoly : Negacyclic (ZMod Q) N := Negacyclic.ofCoeffs fun j => if S j then 1 else 0
          let bkB : Fin bkRows → Negacyclic (ZMod Q) N := fun r =>
            let i : Fin n := ⟨r.val / (2 * W), div_lt_of_lt_mul_right r.isLt⟩
            let rem := r.val % (2 * W)
            let side := rem / W
            let k := rem % W
            let ePoly : Negacyclic (ZMod Q) N := Negacyclic.ofCoeffs fun j => eBkL.getD (r.val * N + j.val) 0
            let shift : Negacyclic (ZMod Q) N :=
              if s i then
                if side = 0 then
                  Negacyclic.ofCoeffs fun j => if j.val = 0 then ((2 ^ k : ℕ) : ZMod Q) else 0
                else -(((2 ^ k : ℕ) : ZMod Q) • SPoly)
              else 0
            SPoly * Negacyclic.ofCoeffs (Abk r) + ePoly + shift
          let kskB : Fin kskRows → ZMod Q := fun r =>
            let j : Fin N := ⟨r.val / W, div_lt_of_lt_mul_right r.isLt⟩
            let k := r.val % W
            Finset.univ.sum (fun i : Fin n => Aksk r i * (if s i then 1 else 0)) +
              eKskL.getD r.val 0 + if S j then ((2 ^ k : ℕ) : ZMod Q) else 0
          (⟨s⟩, ⟨fun r => Negacyclic.ofCoeffs (Abk r), bkB, Aksk, kskB⟩) := by
    unfold keyGenLaw keyGenCoins
    rw [BitString.uniformList_add, BitString.uniformList_add, BitString.uniformList_add,
      BitString.uniformList_add, BitString.uniformList_add]
    have hAbk_law : (BitString.uniformList (bkRows * N * W)).map
        (fun bs (r : Fin bkRows) (j : Fin N) =>
          ((decodeFixedNatList (bkRows * N) W bs).getD (r.val * N + j.val) 0 : ZMod Q)) =
        PMF.uniformOfFintype (Fin bkRows → Fin N → ZMod Q) := by
      let eMat : (Fin (bkRows * N) → ZMod Q) ≃ (Fin bkRows → Fin N → ZMod Q) :=
        { toFun := fun f r j => f ⟨r.val * N + j.val, by
            have hr := r.isLt; have hj := j.isLt
            calc r.val * N + j.val < (r.val + 1) * N := by rw [Nat.succ_mul]; omega
              _ ≤ bkRows * N := Nat.mul_le_mul_right N hr⟩
          invFun := fun M idx => M ⟨idx.val / N, div_lt_of_lt_mul_right idx.isLt⟩ ⟨idx.val % N, Nat.mod_lt _ (tfheRingN_pos κ)⟩
          left_inv := fun f => by
            funext idx; apply congrArg f; apply Fin.ext; dsimp
            rw [mul_comm]; exact Nat.div_add_mod idx.val N
          right_inv := fun M => by
            funext r j
            have hdiv : (r.val * N + j.val) / N = r.val := by
              rw [mul_comm r.val, Nat.mul_add_div (tfheRingN_pos κ), Nat.div_eq_of_lt j.isLt, add_zero]
            have hmod : (r.val * N + j.val) % N = j.val := by
              rw [mul_comm r.val, Nat.mul_add_mod, Nat.mod_eq_of_lt j.isLt]
            simp [hdiv, hmod] }
      have hu := uniformList_decodeFixedNatList_zmod_eq (n := bkRows * N) (w := W) (q := Q) rfl
      rw [← map_uniform_equiv eMat, ← sampleList_uniform_map_fin (α := ZMod Q) (bkRows * N),
        ← hu, PMF.map_comp, PMF.map_comp]
      congr 1; funext bs; funext r j
      have hlt : r.val * N + j.val < bkRows * N := by
        have hr := r.isLt; have hj := j.isLt
        calc r.val * N + j.val < (r.val + 1) * N := by rw [Nat.succ_mul]; omega
          _ ≤ bkRows * N := Nat.mul_le_mul_right N hr
      have h1 : (decodeFixedNatList (bkRows * N) W bs).length = bkRows * N := length_decodeFixedNatList _ _ _
      have h2 : ((decodeFixedNatList (bkRows * N) W bs).map (fun x : ℕ => (x : ZMod Q))).length = bkRows * N := by
        simp [h1]
      simp only [Function.comp_apply, eMat, Equiv.coe_fn_mk,
        List.getD_eq_getElem _ _ (by rw [h1]; exact hlt),
        List.getD_eq_getElem _ _ (by rw [h2]; exact hlt), List.getElem_map]
    have hAksk_law : (BitString.uniformList (kskRows * n * W)).map
        (fun bs (r : Fin kskRows) (i : Fin n) =>
          ((decodeFixedNatList (kskRows * n) W bs).getD (r.val * n + i.val) 0 : ZMod Q)) =
        PMF.uniformOfFintype (Fin kskRows → Fin n → ZMod Q) := by
      let eMat : (Fin (kskRows * n) → ZMod Q) ≃ (Fin kskRows → Fin n → ZMod Q) :=
        { toFun := fun f r i => f ⟨r.val * n + i.val, by
            have hr := r.isLt; have hi := i.isLt
            calc r.val * n + i.val < (r.val + 1) * n := by rw [Nat.succ_mul]; omega
              _ ≤ kskRows * n := Nat.mul_le_mul_right n hr⟩
          invFun := fun M idx => M ⟨idx.val / n, div_lt_of_lt_mul_right idx.isLt⟩ ⟨idx.val % n, Nat.mod_lt _ (tfheN_pos κ)⟩
          left_inv := fun f => by
            funext idx; apply congrArg f; apply Fin.ext; dsimp
            rw [mul_comm]; exact Nat.div_add_mod idx.val n
          right_inv := fun M => by
            funext r i
            have hdiv : (r.val * n + i.val) / n = r.val := by
              rw [mul_comm r.val, Nat.mul_add_div (tfheN_pos κ), Nat.div_eq_of_lt i.isLt, add_zero]
            have hmod : (r.val * n + i.val) % n = i.val := by
              rw [mul_comm r.val, Nat.mul_add_mod, Nat.mod_eq_of_lt i.isLt]
            simp [hdiv, hmod] }
      have hu := uniformList_decodeFixedNatList_zmod_eq (n := kskRows * n) (w := W) (q := Q) rfl
      rw [← map_uniform_equiv eMat, ← sampleList_uniform_map_fin (α := ZMod Q) (kskRows * n),
        ← hu, PMF.map_comp, PMF.map_comp]
      congr 1; funext bs; funext r i
      have hlt : r.val * n + i.val < kskRows * n := by
        have hr := r.isLt; have hi := i.isLt
        calc r.val * n + i.val < (r.val + 1) * n := by rw [Nat.succ_mul]; omega
          _ ≤ kskRows * n := Nat.mul_le_mul_right n hr
      have h1 : (decodeFixedNatList (kskRows * n) W bs).length = kskRows * n := length_decodeFixedNatList _ _ _
      have h2 : ((decodeFixedNatList (kskRows * n) W bs).map (fun x : ℕ => (x : ZMod Q))).length = kskRows * n := by
        simp [h1]
      simp only [Function.comp_apply, eMat, Equiv.coe_fn_mk,
        List.getD_eq_getElem _ _ (by rw [h1]; exact hlt),
        List.getD_eq_getElem _ _ (by rw [h2]; exact hlt), List.getElem_map]
    rw [← uniformList_map_fin_bool n, ← uniformList_map_fin_bool N, ← hAbk_law,
      ← uniformList_cbdList_zmod (bkRows * N) η Q, ← hAksk_law,
      ← uniformList_cbdList_zmod kskRows η Q]
    simp only [PMF.map_bind, PMF.bind_map, PMF.bind_bind, PMF.map_comp, Function.comp_def]
    apply PMF.bind_congr_on_support; intro rS hrS
    have hrS_len := BitString.length_of_mem_support_uniformList hrS
    apply PMF.bind_congr_on_support; intro rRLWE hrRLWE
    have hrRLWE_len := BitString.length_of_mem_support_uniformList hrRLWE
    apply PMF.bind_congr_on_support; intro rAbk hrAbk
    have hrAbk_len := BitString.length_of_mem_support_uniformList hrAbk
    apply PMF.bind_congr_on_support; intro rEbk hrEbk
    have hrEbk_len := BitString.length_of_mem_support_uniformList hrEbk
    apply PMF.bind_congr_on_support; intro rAksk hrAksk
    have hrAksk_len := BitString.length_of_mem_support_uniformList hrAksk
    apply PMF.map_congr_on_support; intro rEksk hrEksk
    have hrEksk_len := BitString.length_of_mem_support_uniformList hrEksk
    set r := ((((rS ++ rRLWE) ++ rAbk) ++ rEbk) ++ rAksk) ++ rEksk
    have htake_s : kgSBits κ r = rS := by
      simp only [kgSBits, r, List.append_assoc, List.take_left' hrS_len]
    have htake_S : kgRLWEBits κ r = rRLWE := by
      simp only [kgRLWEBits, r, List.append_assoc, List.drop_left' hrS_len, List.take_left' hrRLWE_len]
    have htake_Abk : kgBkARows κ r = chunkRows bkRows N (decodeFixedNatList (bkRows * N) W rAbk) := by
      have hdrop : r.drop (n + N) = rAbk ++ (rEbk ++ (rAksk ++ rEksk)) := by
        dsimp only [r]; simp only [List.append_assoc]
        rw [← List.drop_drop, List.drop_left' hrS_len, List.drop_left' hrRLWE_len]
      unfold kgBkARows; dsimp only
      rw [hdrop, List.take_left' hrAbk_len]
    have htake_Ebk : kgBkERows κ r = chunkRows bkRows N (sampleCbdList (bkRows * N) η Q rEbk) := by
      have hdrop : r.drop (n + N + bkRows * N * W) = rEbk ++ (rAksk ++ rEksk) := by
        dsimp only [r]; simp only [List.append_assoc]
        rw [← List.drop_drop, ← List.drop_drop,
          List.drop_left' hrS_len, List.drop_left' hrRLWE_len, List.drop_left' hrAbk_len]
      unfold kgBkERows; dsimp only
      rw [hdrop, List.take_left' hrEbk_len]
    have htake_Aksk : kgKskARows κ r = chunkRows kskRows n (decodeFixedNatList (kskRows * n) W rAksk) := by
      have hdrop : r.drop (n + N + bkRows * N * W + bkRows * N * (2 * η)) = rAksk ++ rEksk := by
        dsimp only [r]; simp only [List.append_assoc]
        rw [← List.drop_drop, ← List.drop_drop, ← List.drop_drop,
          List.drop_left' hrS_len, List.drop_left' hrRLWE_len, List.drop_left' hrAbk_len,
          List.drop_left' hrEbk_len]
      unfold kgKskARows; dsimp only
      rw [hdrop, List.take_left' hrAksk_len]
    have htake_Eksk : kgKskEs κ r = sampleCbdList kskRows η Q rEksk := by
      have hdrop : r.drop (n + N + bkRows * N * W + bkRows * N * (2 * η) + kskRows * n * W) = rEksk := by
        dsimp only [r]; simp only [List.append_assoc]
        rw [← List.drop_drop, ← List.drop_drop, ← List.drop_drop, ← List.drop_drop,
          List.drop_left' hrS_len, List.drop_left' hrRLWE_len, List.drop_left' hrAbk_len,
          List.drop_left' hrEbk_len, List.drop_left' hrAksk_len]
      unfold kgKskEs; dsimp only
      rw [hdrop, List.take_of_length_le (le_of_eq hrEksk_len)]
    dsimp only [Function.comp_apply, keyGenSkEvk]
    rw [htake_s, htake_S, htake_Abk, htake_Ebk, htake_Aksk, htake_Eksk]
    apply Prod.ext
    · rfl
    · dsimp only; congr 1
      · funext row; ext j
        simp only [polyOfList, Negacyclic.coeffs_ofCoeffs]
        rw [chunkRows_getD_getD bkRows N _ row.val j.val row.isLt j.isLt (by rw [length_decodeFixedNatList])]
      · funext row
        have hrow_lt : row.val < (kgBkBRows κ rS rRLWE
            (chunkRows bkRows N (decodeFixedNatList (bkRows * N) W rAbk))
            (chunkRows bkRows N (sampleCbdList (bkRows * N) η Q rEbk))).length := by
          simp [kgBkBRows, row.isLt]
        rw [List.getD_eq_getElem _ _ hrow_lt]
        simp only [kgBkBRows, List.getElem_map, List.getElem_range]
        rw [polyOfList_polyAddList, polyOfList_polyAddList, polyOfList_polyMulList]
        have hSP : polyOfList N Q ((List.range N).map fun j => if rRLWE.getD j false then 1 else 0) =
            Negacyclic.ofCoeffs (fun j : Fin N => if rRLWE.getD j.val false then (1 : ZMod Q) else 0) := by
          ext j; simp only [polyOfList, Negacyclic.coeffs_ofCoeffs]
          rw [List.getD_eq_getElem _ _ (by simp [j.isLt]), List.getElem_map, List.getElem_range]
          cases rRLWE.getD j.val false <;> simp
        have hA : polyOfList N Q ((chunkRows bkRows N (decodeFixedNatList (bkRows * N) W rAbk)).getD row.val []) =
            Negacyclic.ofCoeffs (fun j : Fin N => ((decodeFixedNatList (bkRows * N) W rAbk).getD (row.val * N + j.val) 0 : ZMod Q)) := by
          ext j; simp only [polyOfList, Negacyclic.coeffs_ofCoeffs]
          rw [chunkRows_getD_getD bkRows N _ row.val j.val row.isLt j.isLt (by rw [length_decodeFixedNatList])]
        have hE : polyOfList N Q ((chunkRows bkRows N (sampleCbdList (bkRows * N) η Q rEbk)).getD row.val []) =
            Negacyclic.ofCoeffs (fun j : Fin N =>
              ((BitString.listRows (bkRows * N) (2 * η) rEbk).map
                (fun b => (cbdCoeff η Q b : ZMod Q))).getD (row.val * N + j.val) 0) := by
          ext j; simp only [polyOfList, Negacyclic.coeffs_ofCoeffs]
          have hlen_cbd : (sampleCbdList (bkRows * N) η Q rEbk).length = bkRows * N := by
            simp [sampleCbdList]
          rw [chunkRows_getD_getD bkRows N _ row.val j.val row.isLt j.isLt (le_of_eq hlen_cbd.symm)]
          have hlt : row.val * N + j.val < bkRows * N := by
            have hr := row.isLt; have hj := j.isLt
            calc row.val * N + j.val < (row.val + 1) * N := by rw [Nat.add_mul, one_mul]; omega
              _ ≤ bkRows * N := Nat.mul_le_mul_right N hr
          rw [List.getD_eq_getElem _ _ (by rw [hlen_cbd]; exact hlt),
              List.getD_eq_getElem _ _ (by simp [hlt])]
          simp only [sampleCbdList, List.getElem_map]
        have hSh : polyOfList N Q
            (if rS.getD (row.val / (2 * W)) false = true then
              if row.val % (2 * W) / W = 0 then
                (List.range N).map fun j => if j = 0 then 2 ^ (row.val % (2 * W) % W) % Q else 0
              else
                (List.range N).map fun j => if rRLWE.getD j false = true then (Q - 2 ^ (row.val % (2 * W) % W) % Q) % Q else 0
            else List.replicate N 0) =
            (if rS.getD (row.val / (2 * W)) false = true then
              if row.val % (2 * W) / W = 0 then
                Negacyclic.ofCoeffs fun j : Fin N => if j.val = 0 then ((2 ^ (row.val % (2 * W) % W) : ℕ) : ZMod Q) else 0
              else -(((2 ^ (row.val % (2 * W) % W) : ℕ) : ZMod Q) •
                Negacyclic.ofCoeffs (fun j : Fin N => if rRLWE.getD j.val false then (1 : ZMod Q) else 0))
            else 0) := by
          split_ifs with h1 h2
          · ext j; simp only [polyOfList, Negacyclic.coeffs_ofCoeffs]
            rw [List.getD_eq_getElem _ _ (by simp [j.isLt]), List.getElem_map, List.getElem_range]
            split_ifs <;> simp [ZMod.natCast_mod]
          · ext j; simp only [polyOfList, Negacyclic.coeffs_ofCoeffs, Negacyclic.coeffs_neg,
              Negacyclic.coeffs_smul, Pi.neg_apply, Pi.smul_apply, smul_eq_mul]
            rw [List.getD_eq_getElem _ _ (by simp [j.isLt]), List.getElem_map, List.getElem_range]
            have hle : 2 ^ (row.val % (2 * W) % W) % Q ≤ Q := le_of_lt (Nat.mod_lt _ (tfheQ_pos κ))
            cases rRLWE.getD j.val false
            · simp
            · simp only [↓reduceIte, mul_one, ZMod.natCast_mod]
              rw [Nat.cast_sub hle, ZMod.natCast_self, zero_sub, ZMod.natCast_mod]
          · ext j; simp only [polyOfList, Negacyclic.coeffs_ofCoeffs, Negacyclic.coeffs_zero]
            rw [List.getD_eq_getElem _ _ (by simp [j.isLt]), List.getElem_replicate]; simp
        rw [hSP, hA, hE, hSh]
      · funext idx i
        rw [chunkRows_getD_getD kskRows n _ idx.val i.val idx.isLt i.isLt (by rw [length_decodeFixedNatList])]
      · funext idx
        have hidx_lt : idx.val < (kgKskBs κ rS rRLWE
            (chunkRows kskRows n (decodeFixedNatList (kskRows * n) W rAksk))
            (sampleCbdList kskRows η Q rEksk)).length := by
          simp [kgKskBs, idx.isLt]
        rw [List.getD_eq_getElem _ _ hidx_lt]
        simp only [kgKskBs, List.getElem_map, List.getElem_range, ZMod.natCast_mod, Nat.cast_add]
        have hrS_ofFn : rS = List.ofFn (fun i : Fin n => rS.getD i.val false) :=
          List.ext_getElem (by simp [hrS_len, n]) fun i hi _ => by
            rw [List.getElem_ofFn, List.getD_eq_getElem _ _ hi]
        have hdot : ((lweDotList n Q ((chunkRows kskRows n (decodeFixedNatList (kskRows * n) W rAksk)).getD idx.val []) rS : ℕ) : ZMod Q) =
            Finset.univ.sum (fun i : Fin n => ((decodeFixedNatList (kskRows * n) W rAksk).getD (idx.val * n + i.val) 0 : ZMod Q) *
              (if rS.getD i.val false then 1 else 0)) := by
          conv_lhs => rw [hrS_ofFn]
          rw [lweDotList_eq_sum]
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [chunkRows_getD_getD kskRows n _ idx.val i.val idx.isLt i.isLt (by rw [length_decodeFixedNatList])]
        have he : (((sampleCbdList kskRows η Q rEksk).getD idx.val 0 : ℕ) : ZMod Q) =
            ((BitString.listRows kskRows (2 * η) rEksk).map
              (fun b => (cbdCoeff η Q b : ZMod Q))).getD idx.val 0 := by
          have hlen_k : (sampleCbdList kskRows η Q rEksk).length = kskRows := by simp [sampleCbdList]
          have hidx_k : idx.val < kskRows := idx.isLt
          rw [List.getD_eq_getElem _ _ (by rw [hlen_k]; exact hidx_k),
              List.getD_eq_getElem _ _ (by simp [hidx_k])]
          simp only [sampleCbdList, List.getElem_map]
        have hsh : (((if rRLWE.getD (idx.val / W) false = true then 2 ^ (idx.val % W) % Q else 0 : ℕ)) : ZMod Q) =
            if rRLWE.getD (idx.val / W) false = true then ((2 ^ (idx.val % W) : ℕ) : ZMod Q) else 0 := by
          split_ifs <;> simp [ZMod.natCast_mod]
        rw [hdot, he, hsh]
  -- Step 2: factor `sampleList (encBaseLaw κ ⟨s⟩) mEnc` into `(Aenc, eEncL)`
  have henc_factor : ∀ (s : Fin n → Bool),
      (sampleList (encBaseLaw κ ⟨s⟩) mEnc).map
        (fun ls (t : Fin mEnc) => ls.getD t.val ⟨0, 0⟩) =
      (PMF.uniformOfFintype (Fin mEnc → Fin n → ZMod Q)).bind fun Aenc =>
      (sampleList (ModuleLWE.coeffLaw Q (.cbd η)) mEnc).map fun eEncL =>
        fun t : Fin mEnc =>
          ⟨Aenc t, Finset.univ.sum (fun i : Fin n => Aenc t i * (if s i then 1 else 0)) + eEncL.getD t.val 0⟩ := by
    intro s
    have haux : ∀ k : ℕ,
        sampleList (encBaseLaw κ ⟨s⟩) k =
          (sampleList (PMF.uniformOfFintype (Fin n → ZMod Q)) k).bind fun As =>
          (sampleList (ModuleLWE.coeffLaw Q (.cbd η)) k).map fun es =>
            (List.range k).map fun t =>
              ⟨As.getD t 0, Finset.univ.sum (fun i : Fin n => (As.getD t 0) i * (if s i then 1 else 0)) + es.getD t 0⟩ := by
      intro k; induction k with
      | zero => simp [sampleList, PMF.pure_bind, PMF.pure_map]
      | succ k ih =>
        rw [sampleList, sampleList, sampleList, ih]
        simp only [encBaseLaw, PMF.bind_bind, PMF.map_bind, PMF.bind_map]
        apply PMF.bind_congr_on_support; intro a _
        trans ((ModuleLWE.coeffLaw Q (.cbd η)).bind fun e =>
          (sampleList (PMF.uniformOfFintype (Fin n → ZMod Q)) k).bind fun As =>
          (sampleList (ModuleLWE.coeffLaw Q (.cbd η)) k).map fun es =>
            ⟨a, (∑ i : Fin n, a i * if s i = true then 1 else 0) + e⟩ ::
              (List.range k).map fun t =>
                ⟨As.getD t 0, (∑ i : Fin n, (As.getD t 0) i * if s i = true then 1 else 0) + es.getD t 0⟩)
        · apply PMF.bind_congr_on_support; intro e _
          dsimp only [Function.comp_apply]
          apply PMF.bind_congr_on_support; intro As _
          rw [PMF.map_comp]; rfl
        · rw [PMF.bind_comm]
          apply PMF.bind_congr_on_support; intro As _
          apply PMF.bind_congr_on_support; intro e _
          rw [PMF.map_comp]
          apply PMF.map_congr_on_support; intro es _
          simp only [List.range_succ_eq_map, List.map_cons, List.map_map,
            List.getD_cons_zero, Function.comp_apply]
          rfl
    rw [haux mEnc, ← sampleList_uniform_map_fin (α := Fin n → ZMod Q) mEnc]
    simp only [PMF.map_bind, PMF.bind_map, PMF.map_comp]
    apply PMF.bind_congr_on_support; intro As _
    apply PMF.map_congr_on_support; intro es _
    funext t
    have ht : t.val < ((List.range mEnc).map fun t =>
        TfheCT.mk (As.getD t 0) (Finset.univ.sum (fun i : Fin n => (As.getD t 0) i * (if s i then 1 else 0)) + es.getD t 0)).length := by
      simp [t.isLt]
    simp only [Function.comp_apply, List.getD_eq_getElem _ _ ht, List.getElem_map, List.getElem_range]
    rfl
  -- Step 3: combine `(Aksk, Aenc) ≃ Alwe` and `(eKskL, eEncL) ≃ eLweL`, then match `GeneralCircularRLWE.pairSampleLaw`
  rw [hkg_factor]
  simp only [PMF.map_bind, PMF.bind_map, PMF.bind_bind]
  -- Pull `encBaseLaw` factoring into LHS
  have hlhs_expand :
      ((PMF.uniformOfFintype (Fin n → Bool)).bind fun s =>
       (PMF.uniformOfFintype (Fin N → Bool)).bind fun S =>
       (PMF.uniformOfFintype (Fin bkRows → Fin N → ZMod Q)).bind fun Abk =>
       (sampleList (ModuleLWE.coeffLaw Q (.cbd η)) (bkRows * N)).bind fun eBkL =>
       (PMF.uniformOfFintype (Fin kskRows → Fin n → ZMod Q)).bind fun Aksk =>
       (sampleList (ModuleLWE.coeffLaw Q (.cbd η)) kskRows).bind fun eKskL =>
       (PMF.uniformOfFintype (Fin mEnc → Fin n → ZMod Q)).bind fun Aenc =>
       (sampleList (ModuleLWE.coeffLaw Q (.cbd η)) mEnc).map fun eEncL =>
          let SPoly : Negacyclic (ZMod Q) N := Negacyclic.ofCoeffs fun j => if S j then 1 else 0
          let bkB : Fin bkRows → Negacyclic (ZMod Q) N := fun r =>
            let i : Fin n := ⟨r.val / (2 * W), div_lt_of_lt_mul_right r.isLt⟩
            let rem := r.val % (2 * W)
            let side := rem / W
            let k := rem % W
            let ePoly : Negacyclic (ZMod Q) N := Negacyclic.ofCoeffs fun j => eBkL.getD (r.val * N + j.val) 0
            let shift : Negacyclic (ZMod Q) N :=
              if s i then
                if side = 0 then
                  Negacyclic.ofCoeffs fun j => if j.val = 0 then ((2 ^ k : ℕ) : ZMod Q) else 0
                else -(((2 ^ k : ℕ) : ZMod Q) • SPoly)
              else 0
            SPoly * Negacyclic.ofCoeffs (Abk r) + ePoly + shift
          let kskB : Fin kskRows → ZMod Q := fun r =>
            let j : Fin N := ⟨r.val / W, div_lt_of_lt_mul_right r.isLt⟩
            let k := r.val % W
            Finset.univ.sum (fun i : Fin n => Aksk r i * (if s i then 1 else 0)) +
              eKskL.getD r.val 0 + if S j then ((2 ^ k : ℕ) : ZMod Q) else 0
          (⟨fun r => Negacyclic.ofCoeffs (Abk r), bkB, Aksk, kskB⟩,
           fun t : Fin mEnc =>
             ⟨Aenc t, Finset.univ.sum (fun i : Fin n => Aenc t i * (if s i then 1 else 0)) + eEncL.getD t.val 0⟩)) =
      (GeneralCircularRLWE.pairSampleLaw (tfheBkComp κ) (tfheLweComp κ) (tfheBkShift κ) (tfheLweShift κ)).map
        (extractTfhe κ) := by
    have hpair_eq :
        (GeneralCircularRLWE.pairSampleLaw (tfheBkComp κ) (tfheLweComp κ) (tfheBkShift κ) (tfheLweShift κ)).map (extractTfhe κ) =
        (PMF.uniformOfFintype (Fin N → Bool)).bind fun S =>
        (PMF.uniformOfFintype (Fin n → Bool)).bind fun s =>
        (PMF.uniformOfFintype (Matrix (Fin (tfheBkRows κ)) (Fin 1) (Fin N → ZMod Q))).bind fun Abk =>
        (ModuleLWE.errorLaw (tfheBkMod κ)).bind fun ebk =>
        (PMF.uniformOfFintype (Matrix (Fin (tfheLweTotalRows κ)) (Fin n) (Fin 1 → ZMod Q))).bind fun Alwe =>
        (ModuleLWE.errorLaw (tfheLweMod κ)).bind fun elwe =>
          let S' : Fin 1 → Fin N → ZMod Q := fun _ j => if S j then 1 else 0
          let s' : Fin n → Fin 1 → ZMod Q := fun i _ => if s i then 1 else 0
          PMF.pure (extractTfhe κ ((Abk, Cslib.Crypto.ModuleLWE.sample Abk S' ebk + tfheBkShift κ S' s'),
                                   (Alwe, Cslib.Crypto.ModuleLWE.sample Alwe s' elwe + tfheLweShift κ S' s'))) := by
      unfold GeneralCircularRLWE.pairSampleLaw
      have hscaleBk : ∀ e : GeneralCircularRLWE.VecB (tfheBkComp κ),
          GeneralCircularRLWE.scaleErrors (tfheBkComp κ) e = e := by
        intro e; funext r; simp [GeneralCircularRLWE.scaleErrors]
      have hscaleLwe : ∀ e : GeneralCircularRLWE.VecB (tfheLweComp κ),
          GeneralCircularRLWE.scaleErrors (tfheLweComp κ) e = e := by
        intro e; funext r; simp [GeneralCircularRLWE.scaleErrors]
      simp only [hscaleBk, hscaleLwe, Bind.bind, Pure.pure, PMF.map_bind, PMF.pure_map]
      have hsecBk : GeneralCircularRLWE.binarySecretLaw (tfheBkMod κ) =
          (PMF.uniformOfFintype (Fin N → Bool)).map
            (fun S (_ : Fin 1) (j : Fin N) => if S j then (1 : ZMod Q) else 0) := by
        let e : (Fin N → Bool) ≃ (Fin 1 → Fin N → Bool) :=
          { toFun := fun S _ j => S j
            invFun := fun S j => S 0 j
            left_inv := fun _ => rfl
            right_inv := fun S => by funext r j; have hr : r = 0 := Subsingleton.elim r 0; subst hr; rfl }
        unfold GeneralCircularRLWE.binarySecretLaw
        change (PMF.uniformOfFintype (Fin 1 → Fin N → Bool)).map
            (fun bs r j => if bs r j then (1 : ZMod Q) else 0) = _
        rw [← map_uniform_equiv e, PMF.map_comp]; rfl
      have hsecLwe : GeneralCircularRLWE.binarySecretLaw (tfheLweMod κ) =
          (PMF.uniformOfFintype (Fin n → Bool)).map
            (fun s (i : Fin n) (_ : Fin 1) => if s i then (1 : ZMod Q) else 0) := by
        let e : (Fin n → Bool) ≃ (Fin n → Fin 1 → Bool) :=
          { toFun := fun s i _ => s i
            invFun := fun s i => s i 0
            left_inv := fun _ => rfl
            right_inv := fun s => by funext i j; have hj : j = 0 := Subsingleton.elim j 0; subst hj; rfl }
        unfold GeneralCircularRLWE.binarySecretLaw
        change (PMF.uniformOfFintype (Fin n → Fin 1 → Bool)).map
            (fun bs i j => if bs i j then (1 : ZMod Q) else 0) = _
        rw [← map_uniform_equiv e, PMF.map_comp]; rfl
      change PMF.bind (α := Fin 1 → Fin N → ZMod Q)
        (GeneralCircularRLWE.binarySecretLaw (tfheBkMod κ)) (fun S =>
        PMF.bind (α := Fin n → Fin 1 → ZMod Q)
          (GeneralCircularRLWE.binarySecretLaw (tfheLweMod κ)) (fun s => _)) = _
      rw [hsecBk, PMF.bind_map]
      apply PMF.bind_congr_on_support; intro S _
      dsimp only [Function.comp_apply]
      rw [hsecLwe, PMF.bind_map]
      apply PMF.bind_congr_on_support; intro s _
      rfl
    let eAbk : (Fin bkRows → Fin N → ZMod Q) ≃
        Matrix (Fin (tfheBkRows κ)) (Fin 1) (Fin N → ZMod Q) :=
      { toFun := fun M r _ => M ⟨r.val, by rw [← hbkRows]; exact r.isLt⟩
        invFun := fun M r => M ⟨r.val, by rw [hbkRows]; exact r.isLt⟩ 0
        left_inv := fun M => by funext r j; exact congrFun (congrArg M (Fin.ext rfl)) j
        right_inv := fun M => by
          funext r c j; have hc : c = 0 := Subsingleton.elim c 0; subst hc
          exact congrFun (congrFun (congrArg M (Fin.ext rfl)) 0) j }
    let eAlwe : ((Fin kskRows → Fin n → ZMod Q) × (Fin mEnc → Fin n → ZMod Q)) ≃
        Matrix (Fin (tfheLweTotalRows κ)) (Fin n) (Fin 1 → ZMod Q) :=
      { toFun := fun ⟨Ak, Ae⟩ r c _ =>
          if h : r.val < kskRows then Ak ⟨r.val, h⟩ c
          else Ae ⟨r.val - kskRows, by have hr : r.val < kskRows + mEnc := hlweRows ▸ r.isLt; omega⟩ c
        invFun := fun M =>
          (fun r c => M ⟨r.val, by rw [hlweRows]; have := r.isLt; omega⟩ c 0,
           fun t c => M ⟨kskRows + t.val, by rw [hlweRows]; have := t.isLt; omega⟩ c 0)
        left_inv := fun ⟨Ak, Ae⟩ => by
          apply Prod.ext
          · funext r c; simp only [r.isLt, ↓reduceDIte]
          · funext t c
            have hnot : ¬ kskRows + t.val < kskRows := by omega
            simp only [hnot, ↓reduceDIte]
            exact congrFun (congrArg Ae (Fin.ext (by dsimp; omega))) c
        right_inv := fun M => by
          funext r c j; have hj : j = 0 := Subsingleton.elim j 0; subst hj
          dsimp only
          by_cases h : r.val < kskRows
          · simp only [h, ↓reduceDIte]
          · simp only [h, ↓reduceDIte]
            have hlt : r.val < kskRows + mEnc := hlweRows ▸ r.isLt
            have hlt' : kskRows + (r.val - kskRows) < tfheLweTotalRows κ :=
              lt_of_lt_of_eq (by omega) hlweRows.symm
            exact congrFun (congrFun (congrArg M (Fin.ext (by dsimp; omega))) c) 0 }
    rw [hpair_eq]
    rw [← map_uniform_equiv eAbk, ← map_uniform_equiv eAlwe, ← PMF.uniformOfFintype_prod]
    simp only [PMF.map_bind, PMF.bind_map, PMF.bind_bind, PMF.map_comp, Function.comp_def]
    rw [PMF.bind_comm (PMF.uniformOfFintype (Fin n → Bool))]
    apply PMF.bind_congr_on_support; intro S _
    apply PMF.bind_congr_on_support; intro s _
    apply PMF.bind_congr_on_support; intro Abk _
    -- Reorder `(eBkL, Aksk, eKskL, Aenc, eEncL)` on LHS to match `(eBkL, Aksk, Aenc, eKskL ++ eEncL)` on RHS
    have hbkRows_mul : (tfheBkMod κ).m * (tfheBkMod κ).N = bkRows * N := by
      change tfheBkRows κ * N = bkRows * N; rw [hbkRows]
    have hlweRows_mul : (tfheLweMod κ).m * (tfheLweMod κ).N = kskRows + mEnc := by
      change tfheLweTotalRows κ * 1 = kskRows + mEnc; rw [hlweRows, mul_one]
    have heBk_law : ModuleLWE.errorLaw (tfheBkMod κ) =
        (sampleList (ModuleLWE.coeffLaw (tfheBkMod κ).q (.cbd η)) (bkRows * N)).map
          (fun l (row : Fin (tfheBkMod κ).m) (j : Fin (tfheBkMod κ).N) =>
            l.getD (row.val * N + j.val) 0) := by
      unfold ModuleLWE.errorLaw sampleMat
      have hc : sampleList (ModuleLWE.coeffLaw (tfheBkMod κ).q (tfheBkMod κ).error)
          ((tfheBkMod κ).m * (tfheBkMod κ).N) =
          sampleList (ModuleLWE.coeffLaw (tfheBkMod κ).q (.cbd η)) (bkRows * N) := by
        rw [hbkRows_mul]; rfl
      rw [hc]; rfl
    have heLwe_law : ModuleLWE.errorLaw (tfheLweMod κ) =
        ((sampleList (ModuleLWE.coeffLaw (tfheLweMod κ).q (.cbd η)) kskRows).bind fun eK =>
         (sampleList (ModuleLWE.coeffLaw (tfheLweMod κ).q (.cbd η)) mEnc).map fun eE => eK ++ eE).map
          (fun l (row : Fin (tfheLweMod κ).m) (_ : Fin (tfheLweMod κ).N) =>
            l.getD row.val 0) := by
      unfold ModuleLWE.errorLaw sampleMat
      have hc : sampleList (ModuleLWE.coeffLaw (tfheLweMod κ).q (tfheLweMod κ).error)
          ((tfheLweMod κ).m * (tfheLweMod κ).N) =
          (sampleList (ModuleLWE.coeffLaw (tfheLweMod κ).q (.cbd η)) kskRows).bind fun eK =>
          (sampleList (ModuleLWE.coeffLaw (tfheLweMod κ).q (.cbd η)) mEnc).map fun eE => eK ++ eE := by
        rw [hlweRows_mul, sampleList_add]; rfl
      rw [hc]
      apply PMF.map_congr_on_support; intro l _
      funext row j
      have hj : j.val = 0 := by have := j.isLt; change j.val < 1 at this; omega
      change l.getD (row.val * 1 + j.val) 0 = l.getD row.val 0
      rw [mul_one, hj, add_zero]
    rw [heBk_law, heLwe_law]
    rw [PMF.bind_map]
    apply PMF.bind_congr_on_support; intro eBkL heBkL
    apply PMF.bind_congr_on_support; intro Aksk _
    rw [PMF.bind_comm]
    apply PMF.bind_congr_on_support; intro Aenc _
    rw [PMF.bind_map, PMF.bind_bind]
    apply PMF.bind_congr_on_support; intro eKskL heKskL
    have heKsk_len : eKskL.length = kskRows := sampleList_length_mem heKskL
    rw [PMF.bind_map, ← PMF.bind_pure_comp]
    apply PMF.bind_congr_on_support; intro eEncL heEncL
    simp only [Function.comp_def]
    apply congrArg PMF.pure
    -- Pointwise algebraic equality between LHS and `extractTfhe κ (bk, lwe)`
    dsimp only [Function.comp_apply, extractTfhe]
    apply Prod.ext
    · have hEvk : ∀ {a1 a2 : Fin bkRows → Negacyclic (ZMod Q) N}
          {b1 b2 : Fin bkRows → Negacyclic (ZMod Q) N}
          {c1 c2 : Fin kskRows → Fin n → ZMod Q}
          {d1 d2 : Fin kskRows → ZMod Q},
          a1 = a2 → b1 = b2 → c1 = c2 → d1 = d2 →
          TfheEvk.mk a1 b1 c1 d1 = TfheEvk.mk a2 b2 c2 d2 := by
        rintro _ _ _ _ _ _ _ _ rfl rfl rfl rfl; rfl
      apply hEvk
      · funext r; rfl
      · -- `bkB` row matches `ModuleLWE.sample (eAbk Abk) S eBk + tfheBkShift`
        funext r
        set SPoly : Negacyclic (ZMod Q) N := Negacyclic.ofCoeffs fun j => if S j then 1 else 0
        have hsample : Negacyclic.ofCoeffs
            (Cslib.Crypto.ModuleLWE.sample (eAbk Abk) (fun (_ : Fin 1) (j : Fin N) => if S j then (1 : ZMod Q) else 0)
              (fun row j => eBkL.getD (row.val * N + j.val) 0) ⟨r.val, by rw [hbkRows]; exact r.isLt⟩) =
            SPoly * Negacyclic.ofCoeffs (Abk r) +
              Negacyclic.ofCoeffs (fun j => eBkL.getD (r.val * N + j.val) 0) := by
          have h1 := congrFun (Cslib.Crypto.ModuleLWE.ofCoeffs_comp_sample (eAbk Abk)
            (fun (_ : Fin 1) (j : Fin N) => if S j then (1 : ZMod Q) else 0)
            (fun row j => eBkL.getD (row.val * N + j.val) 0)) ⟨r.val, by rw [hbkRows]; exact r.isLt⟩
          simp only [Function.comp_apply, Pi.add_apply, Matrix.mulVec, dotProduct, Matrix.map_apply,
            Fin.sum_univ_one] at h1
          rw [h1, mul_comm]; rfl
        have hshift_eq : Negacyclic.ofCoeffs
            (tfheBkShift κ
              (fun _ j => if S j then (1 : ZMod Q) else 0)
              (fun i _ => if s i then (1 : ZMod Q) else 0)
              ⟨r.val, by rw [hbkRows]; exact r.isLt⟩) =
            (if s ⟨r.val / (2 * W), div_lt_of_lt_mul_right r.isLt⟩ = true then
              if r.val % (2 * W) / W = 0 then
                Negacyclic.ofCoeffs fun j => if j.val = 0 then ((2 ^ (r.val % (2 * W) % W) : ℕ) : ZMod Q) else 0
              else -(((2 ^ (r.val % (2 * W) % W) : ℕ) : ZMod Q) • SPoly)
            else 0) := by
          unfold tfheBkShift
          dsimp only
          set row' : Fin (tfheBkRows κ) := ⟨r.val, by rw [hbkRows]; exact r.isLt⟩
          have hglen : (tfheGadget κ).length = W := by
            simp [tfheGadget, W]
          have hpair1 : (finProdFinEquiv.symm row').1.val = r.val / (2 * W) := by
            change r.val / (2 * (tfheGadget κ).length) = r.val / (2 * W)
            rw [hglen]
          have hpair2 : (finProdFinEquiv.symm row').2.val = r.val % (2 * W) := by
            change r.val % (2 * (tfheGadget κ).length) = r.val % (2 * W)
            rw [hglen]
          have hside1 : (finProdFinEquiv.symm (finProdFinEquiv.symm row').2).1.val = r.val % (2 * W) / W := by
            change (finProdFinEquiv.symm row').2.val / (tfheGadget κ).length = r.val % (2 * W) / W
            rw [hpair2, hglen]
          have hside2 : (finProdFinEquiv.symm (finProdFinEquiv.symm row').2).2.val = r.val % (2 * W) % W := by
            change (finProdFinEquiv.symm row').2.val % (tfheGadget κ).length = r.val % (2 * W) % W
            rw [hpair2, hglen]
          have hg : (tfheGadget κ).get (finProdFinEquiv.symm (finProdFinEquiv.symm row').2).2 =
              2 ^ (r.val % (2 * W) % W) := by
            rw [List.get_eq_getElem]
            simp only [tfheGadget, List.getElem_map, List.getElem_range]
            exact congrArg (2 ^ ·) hside2
          set i0 : Fin n := ⟨r.val / (2 * W), div_lt_of_lt_mul_right r.isLt⟩
          have hi_eq : (finProdFinEquiv.symm row').1 = i0 := Fin.ext hpair1
          have h1lt : 1 < Q := by
            unfold Q tfheQ tfheW
            have : 2 ^ 1 ≤ 2 ^ (16 + 6 * Nat.size (κ + 1)) := Nat.pow_le_pow_right (by decide) (by omega)
            omega
          have hv1 : ∀ {m : ℕ}, 1 < m → (1 : ZMod m).val = 1 := fun {m} hm => by
            rw [← Nat.cast_one, ZMod.val_natCast, Nat.mod_eq_of_lt hm]
          have hmod : r.val % (2 * W) % W = r.val % W := Nat.mod_mul_left_mod r.val 2 W
          rw [hi_eq, hg, hside1, hmod]
          cases hsr : s i0
          · simp only [Bool.false_eq_true, ↓reduceIte, ZMod.val_zero, mul_zero, Nat.cast_zero,
              zero_smul, neg_zero]
            split_ifs <;> (ext j; simp [tfheConstPoly])
          · simp only [↓reduceIte]
            have h1_mix : @ZMod.val (tfheQ κ) (1 : ZMod Q) = 1 := hv1 h1lt
            rw [h1_mix, mul_one]
            split_ifs with hs0
            · ext j; simp [tfheConstPoly]
            · ext j
              simp only [SPoly, Negacyclic.coeffs_neg, Negacyclic.coeffs_smul]
              change -(((2 ^ (r.val % W) : ℕ) : ZMod Q) • (if S j = true then (1 : ZMod Q) else 0)) =
                -(((2 ^ (r.val % W) : ℕ) : ZMod Q) • (if S j = true then (1 : ZMod Q) else 0))
              rfl
        change _ = Negacyclic.ofCoeffs (Cslib.Crypto.ModuleLWE.sample (eAbk Abk)
            (fun (_ : Fin 1) (j : Fin N) => if S j then (1 : ZMod Q) else 0)
            (fun row j => eBkL.getD (row.val * N + j.val) 0) ⟨r.val, by rw [hbkRows]; exact r.isLt⟩) +
          Negacyclic.ofCoeffs (tfheBkShift κ
            (fun _ j => if S j then (1 : ZMod Q) else 0)
            (fun i _ => if s i then (1 : ZMod Q) else 0) ⟨r.val, by rw [hbkRows]; exact r.isLt⟩)
        rw [hsample, hshift_eq]
      · funext r c
        change Aksk r c = (if h : r.val < kskRows then Aksk ⟨r.val, h⟩ c else _)
        rw [dite_eq_left r.isLt]
      · -- `kskB` row matches `ModuleLWE.sample (eAlwe (Aksk, Aenc)) s eLwe + tfheLweShift`
        funext r
        have hsample : Cslib.Crypto.ModuleLWE.sample (eAlwe (Aksk, Aenc))
            (fun i _ => if s i then (1 : ZMod Q) else 0)
            (fun row _ => (eKskL ++ eEncL).getD row.val 0)
            ⟨r.val, by rw [hlweRows]; have := r.isLt; omega⟩ ⟨0, by decide⟩ =
            Finset.univ.sum (fun i : Fin n => Aksk r i * (if s i then 1 else 0)) + eKskL.getD r.val 0 := by
          have h1 := congrFun (Cslib.Crypto.ModuleLWE.ofCoeffs_comp_sample (eAlwe (Aksk, Aenc))
            (fun i _ => if s i then (1 : ZMod Q) else 0)
            (fun row _ => (eKskL ++ eEncL).getD row.val 0))
            ⟨r.val, by rw [hlweRows]; have := r.isLt; omega⟩
          have h2 := congrFun (congrArg Negacyclic.coeffs h1) ⟨0, by decide⟩
          simp only [Function.comp_apply, Negacyclic.coeffs_ofCoeffs, Negacyclic.coeffs_add,
            Pi.add_apply, Matrix.mulVec, dotProduct, Matrix.map_apply, Negacyclic.coeffs_sum,
            Finset.sum_apply, Negacyclic.coeffs_mul, Cslib.negacyclicMul, Cslib.rotMatrix,
            Matrix.of_apply] at h2
          rw [h2]
          congr 1
          · refine Finset.sum_congr rfl fun i _ => ?_
            change ((Matrix.of fun (i₁ j : Fin 1) =>
                if h : j.val ≤ i₁.val then eAlwe (Aksk, Aenc) ⟨r.val, _⟩ i ⟨i₁.val - j.val, _⟩
                else -eAlwe (Aksk, Aenc) ⟨r.val, _⟩ i ⟨1 + i₁.val - j.val, _⟩).mulVec
              (fun _ => if s i = true then (1 : ZMod Q) else 0)) ⟨0, Nat.zero_lt_one⟩ = _
            rw [Matrix.mulVec, dotProduct, Fin.sum_univ_one]
            simp only [Matrix.of_apply, Fin.le_refl, ↓reduceDIte, Nat.sub_self]
            congr 1
            change (if h : r.val < kskRows then Aksk ⟨r.val, h⟩ i else _) = Aksk r i
            rw [dite_eq_left r.isLt]
          · change (eKskL ++ eEncL).getD r.val 0 = eKskL.getD r.val 0
            rw [List.getD_eq_getElem _ _ (by rw [List.length_append, heKsk_len]; have := r.isLt; omega),
              List.getElem_append_left (by rw [heKsk_len]; exact r.isLt),
              List.getD_eq_getElem _ _ (by rw [heKsk_len]; exact r.isLt)]
        have hshift_eq : tfheLweShift κ
            (fun _ j => if S j then (1 : ZMod Q) else 0)
            (fun i _ => if s i then (1 : ZMod Q) else 0)
            ⟨r.val, by rw [hlweRows]; have := r.isLt; omega⟩ ⟨0, by decide⟩ =
            if S ⟨r.val / W, div_lt_of_lt_mul_right r.isLt⟩ = true
            then ((2 ^ (r.val % W) : ℕ) : ZMod Q) else 0 := by
          have hkglen : (tfheGadget κ).length = W := by
            simp [tfheGadget, W]
          let rk : Fin (tfheRingN κ * (tfheGadget κ).length) :=
            ⟨r.val, by rw [hkglen]; exact r.isLt⟩
          have hrow : (⟨r.val, by rw [hlweRows]; have := r.isLt; omega⟩ : Fin (tfheLweTotalRows κ)) =
              Fin.castAdd (tfheEncQueries κ + 1) rk :=
            Fin.ext rfl
          unfold tfheLweShift
          rw [hrow, Fin.addCases_left]
          have hj1 : (finProdFinEquiv.symm rk).1.val = r.val / W := by
            change r.val / (tfheGadget κ).length = r.val / W; rw [hkglen]
          have hk1 : (finProdFinEquiv.symm rk).2.val = r.val % W := by
            change r.val % (tfheGadget κ).length = r.val % W; rw [hkglen]
          have hg : (tfheGadget κ).get (finProdFinEquiv.symm rk).2 = 2 ^ (r.val % W) := by
            rw [List.get_eq_getElem]
            simp only [tfheGadget, List.getElem_map, List.getElem_range]
            exact congrArg (2 ^ ·) hk1
          set j0 : Fin N := ⟨r.val / W, div_lt_of_lt_mul_right r.isLt⟩
          have hj_eq : (finProdFinEquiv.symm rk).1 = j0 := Fin.ext hj1
          have h1lt : 1 < Q := by
            unfold Q tfheQ tfheW
            have : 2 ^ 1 ≤ 2 ^ (16 + 6 * Nat.size (κ + 1)) := Nat.pow_le_pow_right (by decide) (by omega)
            omega
          have hv1 : ∀ {m : ℕ}, 1 < m → (1 : ZMod m).val = 1 := fun {m} hm => by
            rw [← Nat.cast_one, ZMod.val_natCast, Nat.mod_eq_of_lt hm]
          dsimp only
          rw [hj_eq, hg]
          cases hSr : S j0
          · simp only [Bool.false_eq_true, ↓reduceIte, ZMod.val_zero, mul_zero, Nat.cast_zero]
          · simp only [↓reduceIte]
            have h1_mix : @ZMod.val (tfheQ κ) (1 : ZMod Q) = 1 := hv1 h1lt
            rw [h1_mix, mul_one]
        change _ = Cslib.Crypto.ModuleLWE.sample (eAlwe (Aksk, Aenc))
            (fun i _ => if s i then (1 : ZMod Q) else 0)
            (fun row _ => (eKskL ++ eEncL).getD row.val 0)
            ⟨r.val, by rw [hlweRows]; have := r.isLt; omega⟩ ⟨0, by decide⟩ +
          tfheLweShift κ
            (fun _ j => if S j then (1 : ZMod Q) else 0)
            (fun i _ => if s i then (1 : ZMod Q) else 0)
            ⟨r.val, by rw [hlweRows]; have := r.isLt; omega⟩ ⟨0, by decide⟩
        rw [hsample, hshift_eq]
    · -- Fresh LWE base samples `0..κ` match the last `mEnc` rows of `lwe` (zero shift)
      funext t
      have hnot : ¬ kskRows + t.val < kskRows := by omega
      have hsample : Cslib.Crypto.ModuleLWE.sample (eAlwe (Aksk, Aenc))
          (fun i _ => if s i then (1 : ZMod Q) else 0)
          (fun row _ => (eKskL ++ eEncL).getD row.val 0)
          ⟨kskRows + t.val, by rw [hlweRows]; have := t.isLt; omega⟩ ⟨0, by decide⟩ =
          Finset.univ.sum (fun i : Fin n => Aenc t i * (if s i then 1 else 0)) + eEncL.getD t.val 0 := by
        have h1 := congrFun (Cslib.Crypto.ModuleLWE.ofCoeffs_comp_sample (eAlwe (Aksk, Aenc))
          (fun i _ => if s i then (1 : ZMod Q) else 0)
          (fun row _ => (eKskL ++ eEncL).getD row.val 0))
          ⟨kskRows + t.val, by rw [hlweRows]; have := t.isLt; omega⟩
        have h2 := congrFun (congrArg Negacyclic.coeffs h1) ⟨0, by decide⟩
        simp only [Function.comp_apply, Negacyclic.coeffs_ofCoeffs, Negacyclic.coeffs_add,
          Pi.add_apply, Matrix.mulVec, dotProduct, Matrix.map_apply, Negacyclic.coeffs_sum,
          Finset.sum_apply, Negacyclic.coeffs_mul, Cslib.negacyclicMul, Cslib.rotMatrix,
          Matrix.of_apply] at h2
        rw [h2]
        congr 1
        · refine Finset.sum_congr rfl fun i _ => ?_
          change ((Matrix.of fun (i₁ j : Fin 1) =>
              if h : j.val ≤ i₁.val then eAlwe (Aksk, Aenc) ⟨kskRows + t.val, _⟩ i ⟨i₁.val - j.val, _⟩
              else -eAlwe (Aksk, Aenc) ⟨kskRows + t.val, _⟩ i ⟨1 + i₁.val - j.val, _⟩).mulVec
            (fun _ => if s i = true then (1 : ZMod Q) else 0)) ⟨0, Nat.zero_lt_one⟩ = _
          rw [Matrix.mulVec, dotProduct, Fin.sum_univ_one]
          simp only [Matrix.of_apply, Fin.le_refl, ↓reduceDIte, Nat.sub_self]
          congr 1
          change (if h : kskRows + t.val < kskRows then Aksk ⟨_, h⟩ i else Aenc ⟨kskRows + t.val - kskRows, _⟩ i) = Aenc t i
          rw [dite_eq_right hnot]
          exact congrFun (congrArg Aenc (Fin.ext (by simp))) i
        · have heEnc_len : eEncL.length = mEnc := sampleList_length_mem heEncL
          have hidx : kskRows + t.val - eKskL.length = t.val := by rw [heKsk_len]; omega
          change (eKskL ++ eEncL).getD (kskRows + t.val) 0 = eEncL.getD t.val 0
          rw [List.getD_eq_getElem _ _ (by rw [List.length_append, heKsk_len, heEnc_len]; exact Nat.add_lt_add_left t.isLt _),
            List.getElem_append_right (by rw [heKsk_len]; omega),
            List.getD_eq_getElem _ _ (by rw [heEnc_len]; exact t.isLt)]
          congr 1
      have hshift_zero : tfheLweShift κ
          (fun _ j => if S j then (1 : ZMod Q) else 0)
          (fun i _ => if s i then (1 : ZMod Q) else 0)
          ⟨kskRows + t.val, by rw [hlweRows]; have := t.isLt; omega⟩ ⟨0, by decide⟩ = 0 := by
        let t' : Fin (tfheEncQueries κ + 1) := t
        have hrow : (⟨kskRows + t.val, by rw [hlweRows]; have := t.isLt; omega⟩ :
              Fin (tfheLweTotalRows κ)) =
            Fin.natAdd (tfheRingN κ * (tfheGadget κ).length) t' := by
          ext; simp [tfheGadget, kskRows, N, W, t']
        unfold tfheLweShift
        rw [hrow, Fin.addCases_right]
        rfl
      refine congrArg₂ TfheCT.mk ?_ ?_
      · funext c
        change Aenc t c = (if h : kskRows + t.val < kskRows then Aksk ⟨_, h⟩ c else Aenc ⟨kskRows + t.val - kskRows, _⟩ c)
        rw [dite_eq_right hnot]
        exact congrFun (congrArg Aenc (Fin.ext (by simp)).symm) c
      · change _ = Cslib.Crypto.ModuleLWE.sample (eAlwe (Aksk, Aenc))
            (fun i _ => if s i then (1 : ZMod Q) else 0)
            (fun row _ => (eKskL ++ eEncL).getD row.val 0)
            ⟨kskRows + t.val, by rw [hlweRows]; have := t.isLt; omega⟩ ⟨0, by decide⟩ +
          tfheLweShift κ
            (fun _ j => if S j then (1 : ZMod Q) else 0)
            (fun i _ => if s i then (1 : ZMod Q) else 0)
            ⟨kskRows + t.val, by rw [hlweRows]; have := t.isLt; omega⟩ ⟨0, by decide⟩
        rw [hsample, hshift_zero]
        exact (add_zero _).symm
  rw [← hlhs_expand]
  apply PMF.bind_congr_on_support; intro s _
  apply PMF.bind_congr_on_support; intro S _
  apply PMF.bind_congr_on_support; intro Abk _
  apply PMF.bind_congr_on_support; intro eBkL _
  apply PMF.bind_congr_on_support; intro Aksk _
  apply PMF.bind_congr_on_support; intro eKskL _
  dsimp only [Function.comp_apply]
  let evkVal : TfheEvk κ :=
    ⟨fun r => Negacyclic.ofCoeffs (Abk r),
     fun r =>
       let i : Fin n := ⟨r.val / (2 * W), div_lt_of_lt_mul_right r.isLt⟩
       let rem := r.val % (2 * W)
       let side := rem / W
       let k := rem % W
       let SPoly : Negacyclic (ZMod Q) N := Negacyclic.ofCoeffs fun j => if S j then 1 else 0
       let ePoly : Negacyclic (ZMod Q) N := Negacyclic.ofCoeffs fun j => eBkL.getD (r.val * N + j.val) 0
       let shift : Negacyclic (ZMod Q) N :=
         if s i then
           if side = 0 then
             Negacyclic.ofCoeffs fun j => if j.val = 0 then ((2 ^ k : ℕ) : ZMod Q) else 0
           else -(((2 ^ k : ℕ) : ZMod Q) • SPoly)
         else 0
       SPoly * Negacyclic.ofCoeffs (Abk r) + ePoly + shift,
     Aksk,
     fun r =>
       let j : Fin N := ⟨r.val / W, div_lt_of_lt_mul_right r.isLt⟩
       let k := r.val % W
       Finset.univ.sum (fun i : Fin n => Aksk r i * (if s i then 1 else 0)) +
         eKskL.getD r.val 0 + if S j then ((2 ^ k : ℕ) : ZMod Q) else 0⟩
  have hcomp : ∀ (g : TfheEvk κ),
      PMF.map (fun ls => (g, fun t : Fin mEnc => ls.getD t.val ⟨0, 0⟩))
        (sampleList (encBaseLaw κ ⟨s⟩) mEnc) =
      (PMF.uniformOfFintype (Fin mEnc → Fin n → ZMod Q)).bind fun Aenc =>
      (sampleList (ModuleLWE.coeffLaw Q (.cbd η)) mEnc).map fun eEncL =>
        (g, fun t : Fin mEnc =>
          ⟨Aenc t, Finset.univ.sum (fun i : Fin n => Aenc t i * (if s i then 1 else 0)) + eEncL.getD t.val 0⟩) := fun g => by
    have h1 : PMF.map (fun ls => (g, fun t : Fin mEnc => ls.getD t.val ⟨0, 0⟩))
        (sampleList (encBaseLaw κ ⟨s⟩) mEnc) =
        PMF.map (fun f => (g, f))
          (PMF.map (fun ls (t : Fin mEnc) => ls.getD t.val ⟨0, 0⟩)
            (sampleList (encBaseLaw κ ⟨s⟩) mEnc)) := by
      rw [PMF.map_comp]; rfl
    rw [h1, henc_factor s]
    simp only [PMF.map_bind, PMF.map_comp]
    rfl
  exact hcomp evkVal

end MxxImplFHETfhe
