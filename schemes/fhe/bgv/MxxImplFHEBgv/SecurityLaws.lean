import MxxImplFHEBgv.Machines

/-!
# Exact Distribution Equivalences for BGV IND-CPA (`MxxImplFHEBgv.SecurityLaws`)

Establishes the four exact PMF identities driving the zero-loss 2-hybrid IND-CPA reduction
for leveled RNS-BGV:

1. `keyGen_pkEvk_eq_circRLWE`: the public output `(pk, evk)` of `bgvImpl.KeyGen` has the exact
   distribution `extractPkEvk <$> CircularQuadRLWE.sampleLaw (bgvCircParams κ)`.
2. `extractPkEvk_uniform`: pushing the uniform ideal law of `CircularQuadRLWE` through
   `extractPkEvk` yields the exact uniform law on `BgvPK κ × BgvEvk κ`.
3. `scale3Pair_real` & `scale3Pair_ideal`: scaling a 2-sample `RingLWE.Game (bgvEncParams κ)`
   instance by the unit `3 ∈ (ℤ_Q)^×` yields `(pk, (c0_base, c1_base))` with exact Hybrid-1
   distribution in the real world and independent uniform distribution in the ideal world.
4. `uniform_shift_plain`: adding `liftPlain μ` to a uniform `c1_base` leaves the distribution
   invariant, giving exact zero advantage in Hybrid 2.
-/

namespace MxxImplFHEBgv

open MxxFHEPrimitive SigabaNeo SigabaNeo.DSL SigabaNeo.Lattices LatticeIR Cslib Cslib.Probability

private theorem neZero_pow2 (k : ℕ) : NeZero (2 ^ k) := ⟨by positivity⟩
local instance (κ : ℕ) : NeZero (bgvQ κ) := neZero_pow2 (bgvWQ κ)
local instance (κ : ℕ) : NeZero (bgvP κ) := neZero_pow2 (bgvWP κ)
local instance (κ : ℕ) : NeZero (bgvQP κ) := neZero_pow2 (bgvWQP κ)

private theorem bgvN_pos (κ : ℕ) : 0 < bgvN κ := by unfold bgvN; positivity

/-! ## 1. Finite-type equivalences and generic uniform/sampleList bridges -/

/-- Equivalence `Negacyclic R N ≃ (Fin N → R)`. -/
def negacyclicEquiv (R : Type*) (N : ℕ) : Negacyclic R N ≃ (Fin N → R) where
  toFun p := p.coeffs
  invFun f := Negacyclic.ofCoeffs f
  left_inv p := by cases p; rfl
  right_inv _ := rfl

/-- Equivalence `BgvPK κ ≃ (Fin (bgvN κ) → ZMod (bgvQ κ)) × (Fin (bgvN κ) → ZMod (bgvQ κ))`. -/
def bgvPKEquiv (κ : ℕ) :
    BgvPK κ ≃ (Fin (bgvN κ) → ZMod (bgvQ κ)) × (Fin (bgvN κ) → ZMod (bgvQ κ)) where
  toFun pk := (pk.a.coeffs, pk.b.coeffs)
  invFun p := ⟨Negacyclic.ofCoeffs p.1, Negacyclic.ofCoeffs p.2⟩
  left_inv pk := by cases pk; rfl
  right_inv _ := rfl

/-- Equivalence `BgvEvk κ ≃ (Fin (bgvWQ κ) → Fin (bgvN κ) → ZMod (bgvQP κ)) × ...`. -/
def bgvEvkEquiv (κ : ℕ) :
    BgvEvk κ ≃
      (Fin (bgvWQ κ) → Fin (bgvN κ) → ZMod (bgvQP κ)) ×
      (Fin (bgvWQ κ) → Fin (bgvN κ) → ZMod (bgvQP κ)) where
  toFun evk := (fun j => (evk.rk0 j).coeffs, fun j => (evk.rk1 j).coeffs)
  invFun p := ⟨fun j => Negacyclic.ofCoeffs (p.1 j), fun j => Negacyclic.ofCoeffs (p.2 j)⟩
  left_inv evk := by cases evk; rfl
  right_inv _ := rfl

noncomputable instance (κ : ℕ) : Fintype (Negacyclic (ZMod (bgvQ κ)) (bgvN κ)) :=
  Fintype.ofEquiv _ (negacyclicEquiv _ _).symm

instance (κ : ℕ) : Nonempty (Negacyclic (ZMod (bgvQ κ)) (bgvN κ)) := ⟨0⟩

noncomputable instance (κ : ℕ) : Fintype (BgvPK κ) :=
  Fintype.ofEquiv _ (bgvPKEquiv κ).symm

instance (κ : ℕ) : Nonempty (BgvPK κ) := ⟨⟨0, 0⟩⟩

noncomputable instance (κ : ℕ) : Fintype (BgvEvk κ) :=
  Fintype.ofEquiv _ (bgvEvkEquiv κ).symm

instance (κ : ℕ) : Nonempty (BgvEvk κ) := ⟨⟨fun _ => 0, fun _ => 0⟩⟩

open Classical in
private theorem map_uniform_equiv {α β : Type} [Fintype α] [Nonempty α] [Fintype β] [Nonempty β]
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

private theorem sampleList_map {α β : Type} (d : PMF α) (f : α → β) (n : ℕ) :
    (sampleList d n).map (List.map f) = sampleList (d.map f) n := by
  induction n with
  | zero => simp [sampleList, PMF.pure_map]
  | succ n ih =>
    simp only [sampleList, PMF.map_bind, PMF.bind_map, ← ih]
    congr 1; funext x
    dsimp only [Function.comp_apply]
    rw [PMF.map_comp, PMF.map_comp]
    rfl

private theorem sampleList_length_mem {α : Type} {d : PMF α} {n : ℕ} {l : List α}
    (hl : l ∈ (sampleList d n).support) : l.length = n := by
  induction n generalizing l with
  | zero =>
    simp only [sampleList, PMF.mem_support_pure_iff] at hl
    subst hl; rfl
  | succ n ih =>
    simp only [sampleList, PMF.mem_support_bind_iff, PMF.mem_support_map_iff] at hl
    obtain ⟨x, _, l', hl', rfl⟩ := hl
    simp [ih hl']

theorem sampleList_uniform_map_fin {α : Type} [Fintype α] [Nonempty α] [Inhabited α] (n : ℕ) :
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
    congr 1
    funext l; funext i
    cases i using Fin.cases with
    | zero => simp
    | succ j => simp

/-- Exact uniform pushforward along `projQP κ : ZMod (QP) → ZMod Q`. -/
theorem uniform_projQP (κ : ℕ) :
    (PMF.uniformOfFintype (ZMod (bgvQP κ))).map (projQP κ) =
      PMF.uniformOfFintype (ZMod (bgvQ κ)) := by
  let Q := bgvQ κ
  let P := bgvP κ
  have hQpos : 0 < Q := by unfold Q bgvQ; positivity
  have hPpos : 0 < P := by unfold P bgvP; positivity
  have hQP : bgvQP κ = Q * P := bgvQP_eq_mul κ
  let e : ZMod Q × ZMod P ≃ ZMod (bgvQP κ) :=
    { toFun := fun xy => ((xy.1.val + Q * xy.2.val : ℕ) : ZMod (bgvQP κ))
      invFun := fun z => ((z.val % Q : ℕ), (z.val / Q : ℕ))
      left_inv := fun ⟨x, y⟩ => by
        have hx : x.val < Q := x.val_lt
        have hy : y.val < P := y.val_lt
        have hlt : x.val + Q * y.val < bgvQP κ := by
          rw [hQP]
          calc x.val + Q * y.val < Q + Q * y.val := by omega
            _ = Q * (y.val + 1) := by ring
            _ ≤ Q * P := Nat.mul_le_mul_left Q hy
        have hval : (((x.val + Q * y.val : ℕ) : ZMod (bgvQP κ))).val = x.val + Q * y.val := by
          rw [ZMod.val_natCast, Nat.mod_eq_of_lt hlt]
        apply Prod.ext
        · apply ZMod.val_injective
          simp only [hval, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hx, ZMod.val_natCast]
        · apply ZMod.val_injective
          simp only [hval, Nat.add_mul_div_left _ _ hQpos, Nat.div_eq_of_lt hx, zero_add,
            ZMod.val_natCast, Nat.mod_eq_of_lt hy]
      right_inv := fun z => by
        have hz : z.val < bgvQP κ := z.val_lt
        have hdiv : z.val / Q < P := (Nat.div_lt_iff_lt_mul hQpos).mpr (by rw [mul_comm, ← hQP]; exact hz)
        have h1 : (((z.val % Q : ℕ) : ZMod Q)).val = z.val % Q := by
          rw [ZMod.val_natCast, Nat.mod_eq_of_lt (Nat.mod_lt _ hQpos)]
        have h2 : (((z.val / Q : ℕ) : ZMod P)).val = z.val / Q := by
          rw [ZMod.val_natCast, Nat.mod_eq_of_lt hdiv]
        simp only [h1, h2]
        have hre : z.val % Q + Q * (z.val / Q) = z.val := by
          rw [add_comm]; exact Nat.div_add_mod z.val Q
        rw [hre, ZMod.natCast_zmod_val] }
  rw [← map_uniform_equiv e, ← PMF.uniformOfFintype_prod]
  simp only [PMF.map_bind, PMF.map_comp]
  have hcomp : ∀ x : ZMod (bgvQ κ),
      ((PMF.uniformOfFintype (ZMod P)).map (projQP κ ∘ fun y => e (x, y))) = PMF.pure x := by
    intro x
    have hconst : (projQP κ ∘ fun y : ZMod P => e (x, y)) = Function.const (ZMod P) x := by
      funext y
      dsimp only [Function.comp_apply, Function.const_apply, e, Equiv.coe_fn_mk, Q]
      rw [map_natCast, Nat.cast_add, Nat.cast_mul, ZMod.natCast_self, zero_mul, add_zero,
        ZMod.natCast_zmod_val]
    rw [hconst, PMF.map_const]
  change (PMF.uniformOfFintype (ZMod (bgvQ κ))).bind
      (fun x => (PMF.uniformOfFintype (ZMod P)).map (projQP κ ∘ fun y => e (x, y))) =
      PMF.uniformOfFintype (ZMod (bgvQ κ))
  trans ((PMF.uniformOfFintype (ZMod (bgvQ κ))).bind PMF.pure)
  · congr 1; funext x; exact hcomp x
  · exact PMF.bind_pure _

theorem uniform_projRingQP (κ : ℕ) :
    (PMF.uniformOfFintype (Fin (bgvN κ) → ZMod (bgvQP κ))).map
        (fun f => (projRingQP κ (Negacyclic.ofCoeffs f)).coeffs) =
      PMF.uniformOfFintype (Fin (bgvN κ) → ZMod (bgvQ κ)) := by
  rw [← sampleList_uniform_map_fin (α := ZMod (bgvQP κ)) (bgvN κ),
    ← sampleList_uniform_map_fin (α := ZMod (bgvQ κ)) (bgvN κ),
    ← uniform_projQP κ, ← sampleList_map, PMF.map_comp, PMF.map_comp]
  apply PMF.map_congr_on_support
  intro l hl
  have hlen : l.length = bgvN κ := sampleList_length_mem hl
  funext i
  have hi : i.val < l.length := by rw [hlen]; exact i.isLt
  have hi' : i.val < (l.map (projQP κ)).length := by simp [hi]
  simp only [Function.comp_apply, projRingQP, mapNegacyclic, RingHom.coe_mk, MonoidHom.coe_mk,
    OneHom.coe_mk, Negacyclic.coeffs_ofCoeffs, List.getD_eq_getElem _ _ hi,
    List.getD_eq_getElem _ _ hi', List.getElem_map]

/-! ## 2. Exact `KeyGen` `(pk, evk)` law vs `CircularQuadRLWE.sampleLaw` -/

theorem bgvCircParams_rows (κ : ℕ) : (bgvCircParams κ).rows = 1 + bgvWQ κ := by
  simp [CircularQuadRLWE.Params.rows, bgvCircParams, bgvRelinGadget, CircularQuadRLWE.Params.rotEntries]

private theorem circ_toModule_rank (κ : ℕ) : (bgvCircParams κ).toModule.rank = 1 := rfl
private theorem circ_toModule_m (κ : ℕ) : (bgvCircParams κ).toModule.m = (bgvCircParams κ).rows := rfl
private theorem enc_toModule_rank (κ : ℕ) : (bgvEncParams κ).toModule.rank = 1 := rfl
private theorem enc_toModule_m (κ : ℕ) : (bgvEncParams κ).toModule.m = 2 := rfl

/-- Abstract row-0 evaluation of `CircularQuadRLWE.keyShift` (avoids unfolding `bgvQP κ`). -/
private theorem keyShift_row0_abs (p : CircularQuadRLWE.Params) (s : Fin p.base.N → ZMod p.base.q)
    (hm : 0 < p.base.m) (h0 : 0 < p.rows) :
    CircularQuadRLWE.keyShift p s ⟨0, h0⟩ = 0 := by
  have h : (⟨0, h0⟩ : Fin p.rows) =
      Fin.castAdd (p.relinGadget.length + p.rotEntries.length) (⟨0, hm⟩ : Fin p.base.m) := by
    ext; rfl
  rw [h]; unfold CircularQuadRLWE.keyShift; rw [Fin.addCases_left]

/-- Abstract relin-row evaluation of `CircularQuadRLWE.keyShift` (avoids unfolding `bgvQP κ`). -/
private theorem keyShift_relin_abs (p : CircularQuadRLWE.Params) (s : Fin p.base.N → ZMod p.base.q)
    (j : Fin p.relinGadget.length) (hj : p.base.m + j.val < p.rows) :
    CircularQuadRLWE.keyShift p s ⟨p.base.m + j.val, hj⟩ =
      ((p.relinGadget.get j : ℕ) : ZMod p.base.q) • CircularQuadRLWE.negacyclicMul s s := by
  have h : (⟨p.base.m + j.val, hj⟩ : Fin p.rows) =
      Fin.natAdd p.base.m (Fin.castAdd p.rotEntries.length j) := by
    ext; simp
  rw [h]; unfold CircularQuadRLWE.keyShift; rw [Fin.addCases_right, Fin.addCases_left]

private theorem listOfPoly_polyOfList_any {N q : ℕ} {i1 i2 : NeZero q} (xs : List ℕ)
    (hlen : xs.length = N) (hlt : ∀ x ∈ xs, x < q) :
    @listOfPoly N q i1 (@polyOfList N q i2 xs) = xs := by
  have h : i1 = i2 := Subsingleton.elim i1 i2
  subst h
  exact listOfPoly_polyOfList xs hlen hlt

private theorem flatMap_congr_fun {α β : Type*} (l : List α) {f g : α → List β}
    (h : ∀ a, f a = g a) : l.flatMap f = l.flatMap g := by
  rw [funext h]

/-- Avoiding `whnf` on `bgvQP κ = 2 ^ bgvWQP κ` when rewriting uniform lists. -/
private theorem uniformList_decodeFixedNatList_zmod_eq {n w q : ℕ} [NeZero q] (hq : q = 2 ^ w) :
    (BitString.uniformList (n * w)).map
      (fun bs => (decodeFixedNatList n w bs).map fun x : ℕ => (x : ZMod q)) =
    sampleList (PMF.uniformOfFintype (ZMod q)) n := by
  subst hq
  exact uniformList_decodeFixedNatList_zmod n w

/-- Extract `(pk, evk)` from a `CircularQuadRLWE` sample `(A, B)` over `R_{QP}`. -/
def extractPkEvk (κ : ℕ) (pair : ModuleLWE.Pair (bgvCircParams κ).toModule) :
    BgvPK κ × BgvEvk κ :=
  let hrows := bgvCircParams_rows κ
  let row0 : Fin (bgvCircParams κ).toModule.m := ⟨0, by rw [circ_toModule_m, hrows]; omega⟩
  let rowJ : Fin (bgvWQ κ) → Fin (bgvCircParams κ).toModule.m :=
    fun j => ⟨j.val + 1, by rw [circ_toModule_m, hrows]; omega⟩
  let col0 : Fin (bgvCircParams κ).toModule.rank := ⟨0, by rw [circ_toModule_rank]; omega⟩
  (⟨projRingQP κ (Negacyclic.ofCoeffs (pair.1 row0 col0)),
    projRingQP κ (Negacyclic.ofCoeffs (pair.2 row0))⟩,
   ⟨fun j => Negacyclic.ofCoeffs (pair.1 (rowJ j) col0),
    fun j => Negacyclic.ofCoeffs (pair.2 (rowJ j))⟩)

private theorem keyGen_extract_pk_bits (κ : ℕ)
    (a0 b0 : List ℕ) (pk : BgvPK κ)
    (ha0_len : a0.length = bgvN κ)
    (hb0_len : b0.length = bgvN κ)
    (ha_poly : polyOfList (bgvN κ) (bgvQ κ) (modList (bgvQ κ) a0) = pk.a)
    (hb_poly : polyOfList (bgvN κ) (bgvQ κ) (modList (bgvQ κ) b0) = pk.b) :
    fixedNatList (bgvWQ κ) (modList (bgvQ κ) a0 ++ modList (bgvQ κ) b0) = bits pk := by
  have hQ_pos : 0 < bgvQ κ := by unfold bgvQ; positivity
  change fixedNatList (bgvWQ κ) (modList (bgvQ κ) a0 ++ modList (bgvQ κ) b0) =
    fixedNatList (bgvWQ κ) (listOfPoly pk.a ++ listOfPoly pk.b)
  congr 1; congr 1
  · rw [← ha_poly]
    exact (listOfPoly_polyOfList_any _ (by simp [modList, ha0_len])
      (fun x hx => by obtain ⟨y, _, rfl⟩ := List.mem_map.mp hx; exact Nat.mod_lt y hQ_pos)).symm
  · rw [← hb_poly]
    exact (listOfPoly_polyOfList_any _ (by simp [modList, hb0_len])
      (fun x hx => by obtain ⟨y, _, rfl⟩ := List.mem_map.mp hx; exact Nat.mod_lt y hQ_pos)).symm

private theorem keyGen_extract_evk_bits (κ : ℕ)
    (aRows rk1Rows : List (List ℕ)) (evk : BgvEvk κ)
    (ha_len : ∀ j : Fin (bgvWQ κ), (aRows.getD (j.val + 1) []).length = bgvN κ)
    (ha_lt : ∀ j : Fin (bgvWQ κ), ∀ x ∈ aRows.getD (j.val + 1) [], x < bgvQP κ)
    (ha_poly : ∀ j : Fin (bgvWQ κ), polyOfList (bgvN κ) (bgvQP κ) (aRows.getD (j.val + 1) []) = evk.rk0 j)
    (hrk1_len : rk1Rows.length = bgvWQ κ)
    (hrk1_elem_len : ∀ j : Fin (bgvWQ κ), (rk1Rows.getD j.val []).length = bgvN κ)
    (hrk1_elem_lt : ∀ j : Fin (bgvWQ κ), ∀ x ∈ rk1Rows.getD j.val [], x < bgvQP κ)
    (hrk1_poly : ∀ j : Fin (bgvWQ κ), polyOfList (bgvN κ) (bgvQP κ) (rk1Rows.getD j.val []) = evk.rk1 j) :
    fixedNatList (bgvWQP κ)
        (((List.range (bgvWQ κ)).map fun j => aRows.getD (j + 1) []).flatten ++
         rk1Rows.flatten) = bits evk := by
  change fixedNatList (bgvWQP κ)
      (((List.range (bgvWQ κ)).map fun j => aRows.getD (j + 1) []).flatten ++
       rk1Rows.flatten) =
    fixedNatList (bgvWQP κ) (evkCoeffs evk)
  congr 1; unfold evkCoeffs; congr 1
  · rw [List.flatten_eq_flatMap, List.flatMap_map]
    have hrg : List.range (bgvWQ κ) = (List.finRange (bgvWQ κ)).map Fin.val :=
      List.ext_getElem (by simp) (by intro i _ _; simp)
    rw [hrg, List.flatMap_map]
    apply flatMap_congr_fun
    intro j
    dsimp only [Function.comp_apply, id_eq]
    rw [← ha_poly j]
    exact (listOfPoly_polyOfList_any _ (ha_len j) (ha_lt j)).symm
  · rw [List.flatten_eq_flatMap]
    have heq : rk1Rows = (List.finRange (bgvWQ κ)).map fun j => rk1Rows.getD j.val [] := by
      apply List.ext_getElem (by simp [hrk1_len])
      intro i hi1 _
      simp only [List.getElem_map, List.getElem_finRange]
      exact (List.getD_eq_getElem _ _ hi1).symm
    conv_lhs => rw [heq]
    rw [List.flatMap_map]
    apply flatMap_congr_fun
    intro j
    dsimp only [Function.comp_apply, id_eq]
    rw [← hrk1_poly j]
    exact (listOfPoly_polyOfList_any _ (hrk1_elem_len j) (hrk1_elem_lt j)).symm

private theorem keyGen_extract_setup (κ : ℕ) (rS rA rE : List Bool)
    (hrS : rS.length = bgvN κ * 2)
    (hrA : rA.length = (1 + bgvWQ κ) * bgvN κ * bgvWQP κ)
    (hrE : rE.length = (1 + bgvWQ κ) * bgvN κ * (2 * bgvEta κ)) :
    let coins := rS ++ rA ++ rE
    let s : Fin 1 → Fin (bgvN κ) → ZMod (bgvQP κ) :=
      fun _ i => ((sampleCbdList (bgvN κ) 1 (bgvQP κ) rS).getD i.val 0 : ZMod (bgvQP κ))
    let A : Matrix (Fin (bgvCircParams κ).rows) (Fin 1) (Fin (bgvN κ) → ZMod (bgvQP κ)) :=
      Matrix.of fun r _ i =>
        ((decodeFixedNatList ((1 + bgvWQ κ) * bgvN κ) (bgvWQP κ) rA).getD (r.val * bgvN κ + i.val) 0 : ZMod (bgvQP κ))
    let e : Fin (bgvCircParams κ).rows → Fin (bgvN κ) → ZMod (bgvQP κ) :=
      fun r i =>
        ((sampleCbdList ((1 + bgvWQ κ) * bgvN κ) (bgvEta κ) (bgvQP κ) rE).getD (r.val * bgvN κ + i.val) 0 : ZMod (bgvQP κ))
    polyOfList (bgvN κ) (bgvQP κ) (kgSecretQP κ coins) = Negacyclic.ofCoeffs (s 0) ∧
    (∀ r : Fin (bgvCircParams κ).rows,
      polyOfList (bgvN κ) (bgvQP κ) ((kgARows κ coins).getD r.val []) = Negacyclic.ofCoeffs (A r 0)) ∧
    (∀ r : Fin (bgvCircParams κ).rows,
      polyOfList (bgvN κ) (bgvQP κ) ((kgERows κ coins).getD r.val []) = Negacyclic.ofCoeffs (e r)) ∧
    (∀ r : Fin (bgvCircParams κ).rows, ((kgARows κ coins).getD r.val []).length = bgvN κ) ∧
    (∀ r : Fin (bgvCircParams κ).rows, ∀ x ∈ (kgARows κ coins).getD r.val [], x < bgvQP κ) := by
  intro coins s A e
  have hrows : (bgvCircParams κ).rows = 1 + bgvWQ κ := bgvCircParams_rows κ
  have htS : coins.take (bgvN κ * 2) = rS := by
    simp only [coins, List.append_assoc]; exact List.take_left' hrS
  have hdS : coins.drop (bgvN κ * 2) = rA ++ rE := by
    simp only [coins, List.append_assoc]; exact List.drop_left' hrS
  have htA : (coins.drop (bgvN κ * 2)).take ((1 + bgvWQ κ) * bgvN κ * bgvWQP κ) = rA := by
    rw [hdS]; exact List.take_left' hrA
  have htE : ((coins.drop (bgvN κ * 2)).drop ((1 + bgvWQ κ) * bgvN κ * bgvWQP κ)).take
      ((1 + bgvWQ κ) * bgvN κ * (2 * bgvEta κ)) = rE := by
    rw [hdS, List.drop_left' hrA, List.take_of_length_le (le_of_eq hrE)]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · ext i; simp [kgSecretQP, htS, polyOfList, s]
  · intro r
    have hr : r.val < 1 + bgvWQ κ := lt_of_lt_of_eq r.isLt hrows
    have hr' : r.val < (kgARows κ coins).length := by simp [kgARows, chunkPolys, hr]
    ext i
    simp only [polyOfList, Negacyclic.coeffs_ofCoeffs, A, Matrix.of_apply]
    rw [List.getD_eq_getElem _ _ hr']
    simp only [kgARows, htA, chunkPolys, List.getElem_map, List.getElem_range]
    have hlt_flat : r.val * bgvN κ + i.val < (1 + bgvWQ κ) * bgvN κ := by
      have hi := i.isLt
      calc r.val * bgvN κ + i.val < r.val * bgvN κ + bgvN κ := by omega
        _ = (r.val + 1) * bgvN κ := by ring
        _ ≤ (1 + bgvWQ κ) * bgvN κ := Nat.mul_le_mul_right _ (by omega)
    have hlen_flat : (decodeFixedNatList ((1 + bgvWQ κ) * bgvN κ) (bgvWQP κ) rA).length =
        (1 + bgvWQ κ) * bgvN κ := length_decodeFixedNatList _ _ _
    have hi_take : i.val < (((decodeFixedNatList ((1 + bgvWQ κ) * bgvN κ) (bgvWQP κ) rA).drop
        (r.val * bgvN κ)).take (bgvN κ)).length := by
      rw [List.length_take, List.length_drop, hlen_flat]; omega
    rw [List.getD_eq_getElem _ _ hi_take, List.getElem_take, List.getElem_drop,
      List.getD_eq_getElem _ _ (by rw [hlen_flat]; exact hlt_flat)]
  · intro r
    have hr : r.val < 1 + bgvWQ κ := lt_of_lt_of_eq r.isLt hrows
    have hr' : r.val < (kgERows κ coins).length := by simp [kgERows, chunkPolys, hr]
    ext i
    simp only [polyOfList, Negacyclic.coeffs_ofCoeffs, e]
    rw [List.getD_eq_getElem _ _ hr']
    simp only [kgERows, htE, chunkPolys, List.getElem_map, List.getElem_range]
    have hlt_flat : r.val * bgvN κ + i.val < (1 + bgvWQ κ) * bgvN κ := by
      have hi := i.isLt
      calc r.val * bgvN κ + i.val < r.val * bgvN κ + bgvN κ := by omega
        _ = (r.val + 1) * bgvN κ := by ring
        _ ≤ (1 + bgvWQ κ) * bgvN κ := Nat.mul_le_mul_right _ (by omega)
    have hlen_flat : (sampleCbdList ((1 + bgvWQ κ) * bgvN κ) (bgvEta κ) (bgvQP κ) rE).length =
        (1 + bgvWQ κ) * bgvN κ := by simp [sampleCbdList]
    have hi_take : i.val < (((sampleCbdList ((1 + bgvWQ κ) * bgvN κ) (bgvEta κ) (bgvQP κ) rE).drop
        (r.val * bgvN κ)).take (bgvN κ)).length := by
      rw [List.length_take, List.length_drop, hlen_flat]; omega
    rw [List.getD_eq_getElem _ _ hi_take, List.getElem_take, List.getElem_drop,
      List.getD_eq_getElem _ _ (by rw [hlen_flat]; exact hlt_flat)]
  · intro r
    have hr : r.val < 1 + bgvWQ κ := lt_of_lt_of_eq r.isLt hrows
    have hr' : r.val < (kgARows κ coins).length := by simp [kgARows, chunkPolys, hr]
    rw [List.getD_eq_getElem _ _ hr']
    simp only [kgARows, htA, chunkPolys, List.getElem_map, List.getElem_range,
      List.length_take, List.length_drop, length_decodeFixedNatList]
    have : (r.val + 1) * bgvN κ ≤ (1 + bgvWQ κ) * bgvN κ := Nat.mul_le_mul_right _ (by omega)
    have : r.val * bgvN κ + bgvN κ = (r.val + 1) * bgvN κ := by ring
    omega
  · intro r x hx
    have hr : r.val < 1 + bgvWQ κ := lt_of_lt_of_eq r.isLt hrows
    have hr' : r.val < (kgARows κ coins).length := by simp [kgARows, chunkPolys, hr]
    rw [List.getD_eq_getElem _ _ hr'] at hx
    simp only [kgARows, htA, chunkPolys, List.getElem_map, List.getElem_range] at hx
    have hmem := List.mem_of_mem_drop (List.mem_of_mem_take hx)
    obtain ⟨row, hrow, rfl⟩ := List.mem_map.mp hmem
    have hrlen := BitString.length_of_mem_listRows hrow
    simpa [bgvQP, hrlen] using BitString.binaryValue_lt_two_pow row

private theorem keyGen_extract_deterministic (κ : ℕ) (rS rA rE : List Bool)
    (hrS : rS.length = bgvN κ * 2)
    (hrA : rA.length = (1 + bgvWQ κ) * bgvN κ * bgvWQP κ)
    (hrE : rE.length = (1 + bgvWQ κ) * bgvN κ * (2 * bgvEta κ)) :
    let coins := rS ++ rA ++ rE
    let s : Fin 1 → Fin (bgvN κ) → ZMod (bgvQP κ) :=
      fun _ i => ((sampleCbdList (bgvN κ) 1 (bgvQP κ) rS).getD i.val 0 : ZMod (bgvQP κ))
    let A : Matrix (Fin (bgvCircParams κ).rows) (Fin 1) (Fin (bgvN κ) → ZMod (bgvQP κ)) :=
      Matrix.of fun r _ i =>
        ((decodeFixedNatList ((1 + bgvWQ κ) * bgvN κ) (bgvWQP κ) rA).getD (r.val * bgvN κ + i.val) 0 : ZMod (bgvQP κ))
    let e : Fin (bgvCircParams κ).rows → Fin (bgvN κ) → ZMod (bgvQP κ) :=
      fun r i =>
        ((sampleCbdList ((1 + bgvWQ κ) * bgvN κ) (bgvEta κ) (bgvQP κ) rE).getD (r.val * bgvN κ + i.val) 0 : ZMod (bgvQP κ))
    let shift : Fin (bgvCircParams κ).rows → Fin (bgvN κ) → ZMod (bgvQP κ) :=
      CircularQuadRLWE.keyShift (bgvCircParams κ) (s 0)
    let B : Fin (bgvCircParams κ).rows → Fin (bgvN κ) → ZMod (bgvQP κ) :=
      Cslib.Crypto.ModuleLWE.sample A s (CircularQuadRLWE.scaleErrors (bgvCircParams κ) e) + shift
    let pe := extractPkEvk κ (A, B)
    (kgPkBits κ coins, kgEvkBits κ coins) = (bits pe.1, bits pe.2) := by
  intro coins s A e shift B pe
  have hQP_pos : 0 < bgvQP κ := by unfold bgvQP; positivity
  have hrows : (bgvCircParams κ).rows = 1 + bgvWQ κ := bgvCircParams_rows κ
  obtain ⟨hs_poly, hA_poly, hE_poly, hA_len, hA_lt⟩ := keyGen_extract_setup κ rS rA rE hrS hrA hrE
  have hsample_row : ∀ r : Fin (bgvCircParams κ).rows,
      Negacyclic.ofCoeffs (Cslib.Crypto.ModuleLWE.sample A s (CircularQuadRLWE.scaleErrors (bgvCircParams κ) e) r) =
      Negacyclic.ofCoeffs (s 0) * Negacyclic.ofCoeffs (A r 0) +
        ((3 : ZMod (bgvQP κ)) • Negacyclic.ofCoeffs (e r)) := by
    intro r
    have h1 := congrFun (Cslib.Crypto.ModuleLWE.ofCoeffs_comp_sample A s
      (CircularQuadRLWE.scaleErrors (bgvCircParams κ) e)) r
    simp only [Function.comp_apply, Pi.add_apply, Matrix.mulVec, dotProduct,
      Fin.sum_univ_one, Matrix.map_apply] at h1
    rw [h1, mul_comm]
    congr 1
  have hshift_row0 : shift ⟨0, by omega⟩ = 0 :=
    keyShift_row0_abs (bgvCircParams κ) (s 0) Nat.zero_lt_one (by omega)
  have hshift_rowJ : ∀ j : Fin (bgvWQ κ),
      Negacyclic.ofCoeffs (shift ⟨j.val + 1, by have := j.isLt; rw [hrows]; omega⟩) =
        (((bgvP κ * 2 ^ j.val : ℕ) : ZMod (bgvQP κ)) •
          (Negacyclic.ofCoeffs (s 0) * Negacyclic.ofCoeffs (s 0))) := by
    intro j
    have hjlt : j.val < bgvWQ κ := j.isLt
    have hrel_len : (bgvCircParams κ).relinGadget.length = bgvWQ κ := by
      simp [bgvCircParams, bgvRelinGadget]
    have hlt_row : (bgvCircParams κ).base.m + (j.cast hrel_len.symm).val < (bgvCircParams κ).rows := by
      change 1 + j.val < (bgvCircParams κ).rows; rw [hrows]; omega
    have hidx : (⟨j.val + 1, by rw [hrows]; omega⟩ : Fin (bgvCircParams κ).rows) =
        ⟨(bgvCircParams κ).base.m + (j.cast hrel_len.symm).val, hlt_row⟩ := by
      apply Fin.ext; change j.val + 1 = 1 + j.val; omega
    have hk := keyShift_relin_abs (bgvCircParams κ) (s 0) (j.cast hrel_len.symm) hlt_row
    have hget : (bgvCircParams κ).relinGadget.get (j.cast hrel_len.symm) = bgvP κ * 2 ^ j.val := by
      change (bgvRelinGadget κ).get (j.cast hrel_len.symm) = bgvP κ * 2 ^ j.val
      rw [List.get_eq_getElem]
      simp only [bgvRelinGadget, List.getElem_map, List.getElem_range]
      rfl
    dsimp only [shift]
    rw [hidx, hk, hget]
    ext i
    change ((bgvP κ * 2 ^ j.val : ℕ) : ZMod (bgvQP κ)) * CircularQuadRLWE.negacyclicMul (s 0) (s 0) i =
      ((bgvP κ * 2 ^ j.val : ℕ) : ZMod (bgvQP κ)) * (Negacyclic.ofCoeffs (s 0) * Negacyclic.ofCoeffs (s 0)).coeffs i
    rw [negacyclicMul_eq_coeffs]
  have hmodList_poly : ∀ (xs : List ℕ), xs.length = bgvN κ →
      polyOfList (bgvN κ) (bgvQ κ) (modList (bgvQ κ) xs) =
        projRingQP κ (polyOfList (bgvN κ) (bgvQP κ) xs) := fun xs hlen => by
    ext i
    simp only [polyOfList, modList, projRingQP, mapNegacyclic, projQP, RingHom.coe_mk,
      MonoidHom.coe_mk, OneHom.coe_mk, Negacyclic.coeffs_ofCoeffs]
    have hi : i.val < (xs.map (· % bgvQ κ)).length := by simp [hlen, i.isLt]
    have hi' : i.val < xs.length := by rw [hlen]; exact i.isLt
    rw [List.getD_eq_getElem _ _ hi, List.getElem_map, List.getD_eq_getElem _ _ hi',
      ZMod.natCast_mod, map_natCast]
  apply Prod.ext
  · have ha_poly0 : polyOfList (bgvN κ) (bgvQ κ) (modList (bgvQ κ) ((kgARows κ coins).getD 0 [])) = pe.1.a := by
      dsimp only [coins]
      rw [hmodList_poly _ (hA_len ⟨0, by omega⟩), hA_poly ⟨0, by omega⟩]; rfl
    have hb_poly0 : polyOfList (bgvN κ) (bgvQ κ) (modList (bgvQ κ) (polyAddList (bgvN κ) (bgvQP κ)
        (polyMulList (bgvN κ) (bgvQP κ) (kgSecretQP κ coins) ((kgARows κ coins).getD 0 []))
        (polyScaleList (bgvN κ) (bgvQP κ) 3 ((kgERows κ coins).getD 0 [])))) = pe.1.b := by
      dsimp only [coins]
      rw [hmodList_poly _ (length_polyAddList _ _ _ _)]
      rw [polyOfList_polyAddList, polyOfList_polyMulList, polyOfList_polyScaleList,
        hs_poly, hA_poly ⟨0, by omega⟩, hE_poly ⟨0, by omega⟩]
      change projRingQP κ (Negacyclic.ofCoeffs (s 0) * Negacyclic.ofCoeffs (A ⟨0, by omega⟩ 0) +
        ((3 : ZMod (bgvQP κ)) • Negacyclic.ofCoeffs (e ⟨0, by omega⟩))) =
        projRingQP κ (Negacyclic.ofCoeffs (B ⟨0, by omega⟩))
      apply congrArg (projRingQP κ)
      refine (hsample_row ⟨0, by omega⟩).symm.trans ?_
      ext i
      change Cslib.Crypto.ModuleLWE.sample A s (CircularQuadRLWE.scaleErrors (bgvCircParams κ) e) ⟨0, by omega⟩ i =
        Cslib.Crypto.ModuleLWE.sample A s (CircularQuadRLWE.scaleErrors (bgvCircParams κ) e) ⟨0, by omega⟩ i +
          shift ⟨0, by omega⟩ i
      rw [congrFun hshift_row0 i, Pi.zero_apply, add_zero]
    dsimp only [kgPkBits]
    exact keyGen_extract_pk_bits κ ((kgARows κ coins).getD 0 [])
      (polyAddList (bgvN κ) (bgvQP κ)
        (polyMulList (bgvN κ) (bgvQP κ) (kgSecretQP κ coins) ((kgARows κ coins).getD 0 []))
        (polyScaleList (bgvN κ) (bgvQP κ) 3 ((kgERows κ coins).getD 0 [])))
      pe.1 (hA_len ⟨0, by omega⟩) (length_polyAddList _ _ _ _) ha_poly0 hb_poly0
  · dsimp only [kgEvkBits, coins]
    have hrk1_len : (kgRk1Rows κ (kgSecretQP κ (rS ++ rA ++ rE)) (kgARows κ (rS ++ rA ++ rE)) (kgERows κ (rS ++ rA ++ rE))).length = bgvWQ κ := by
      simp only [kgRk1Rows, List.length_map, List.length_range]
    have hrk1_elem_len : ∀ j : Fin (bgvWQ κ),
        ((kgRk1Rows κ (kgSecretQP κ (rS ++ rA ++ rE)) (kgARows κ (rS ++ rA ++ rE)) (kgERows κ (rS ++ rA ++ rE))).getD j.val []).length = bgvN κ := by
      intro j
      rw [List.getD_eq_getElem _ _ (by rw [hrk1_len]; exact j.isLt)]
      simp only [kgRk1Rows, List.getElem_map, List.getElem_range, length_polyAddList]
    have hrk1_elem_lt : ∀ j : Fin (bgvWQ κ),
        ∀ x ∈ (kgRk1Rows κ (kgSecretQP κ (rS ++ rA ++ rE)) (kgARows κ (rS ++ rA ++ rE)) (kgERows κ (rS ++ rA ++ rE))).getD j.val [], x < bgvQP κ := by
      intro j
      rw [List.getD_eq_getElem _ _ (by rw [hrk1_len]; exact j.isLt)]
      simp only [kgRk1Rows, List.getElem_map, List.getElem_range]
      exact fun x hx => mem_polyAddList_lt hQP_pos _ _ hx
    have hrk1_poly : ∀ j : Fin (bgvWQ κ),
        polyOfList (bgvN κ) (bgvQP κ)
          ((kgRk1Rows κ (kgSecretQP κ (rS ++ rA ++ rE)) (kgARows κ (rS ++ rA ++ rE)) (kgERows κ (rS ++ rA ++ rE))).getD j.val []) = pe.2.rk1 j := by
      intro j
      rw [List.getD_eq_getElem _ _ (by rw [hrk1_len]; exact j.isLt)]
      simp only [kgRk1Rows, List.getElem_map, List.getElem_range]
      rw [polyOfList_polyAddList, polyOfList_polyAddList, polyOfList_polyMulList,
        polyOfList_polyScaleList, polyOfList_polyScaleList, polyOfList_polyMulList,
        hs_poly, hA_poly ⟨j.val + 1, by have := j.isLt; rw [hrows]; omega⟩,
        hE_poly ⟨j.val + 1, by have := j.isLt; rw [hrows]; omega⟩]
      change (Negacyclic.ofCoeffs (s 0) * Negacyclic.ofCoeffs (A ⟨j.val + 1, by have := j.isLt; rw [hrows]; omega⟩ 0) +
          ((3 : ZMod (bgvQP κ)) • Negacyclic.ofCoeffs (e ⟨j.val + 1, by have := j.isLt; rw [hrows]; omega⟩))) +
          (((bgvP κ * 2 ^ j.val : ℕ) : ZMod (bgvQP κ)) •
            (Negacyclic.ofCoeffs (s 0) * Negacyclic.ofCoeffs (s 0))) =
        Negacyclic.ofCoeffs (B ⟨j.val + 1, by have := j.isLt; rw [hrows]; omega⟩)
      rw [← hsample_row ⟨j.val + 1, by have := j.isLt; rw [hrows]; omega⟩, ← hshift_rowJ j]
      ext i
      simp only [Negacyclic.coeffs_add, Negacyclic.coeffs_ofCoeffs, pe, extractPkEvk, B, Pi.add_apply]
    exact keyGen_extract_evk_bits κ (kgARows κ (rS ++ rA ++ rE))
      (kgRk1Rows κ (kgSecretQP κ (rS ++ rA ++ rE)) (kgARows κ (rS ++ rA ++ rE)) (kgERows κ (rS ++ rA ++ rE))) pe.2
      (fun j => hA_len ⟨j.val + 1, by have := j.isLt; rw [hrows]; omega⟩)
      (fun j => hA_lt ⟨j.val + 1, by have := j.isLt; rw [hrows]; omega⟩)
      (fun j => hA_poly ⟨j.val + 1, by have := j.isLt; rw [hrows]; omega⟩)
      hrk1_len hrk1_elem_len hrk1_elem_lt hrk1_poly

/-- Exact law of `KeyGen`'s `(pk, evk)` output: identically `extractPkEvk <$> CircularQuadRLWE.sampleLaw`. -/
theorem keyGen_pkEvk_eq_circRLWE (κ : ℕ) :
    ((bgvImpl κ).run .KeyGen (bits (unary κ)) []).map (fun ws => (ws.getD 0 [], ws.getD 2 [])) =
      (CircularQuadRLWE.sampleLaw (bgvCircParams κ)).map
        (fun pair => let pe := extractPkEvk κ pair; (bits pe.1, bits pe.2)) := by
  rw [bgvImpl_run_keyGen, PMF.map_comp]
  unfold keyGenCoins
  rw [BitString.uniformList_add, BitString.uniformList_add]
  -- Match the three independent draws: `s`, `A`, `e`
  have hs_law : (BitString.uniformList (bgvN κ * 2)).map
      (fun rS (_ : Fin 1) (i : Fin (bgvN κ)) =>
        ((sampleCbdList (bgvN κ) 1 (bgvQP κ) rS).getD i.val 0 : ZMod (bgvQP κ))) =
      (sampleList (ModuleLWE.coeffLaw (bgvQP κ) (.cbd 1)) (1 * bgvN κ)).map
        (fun l (r : Fin 1) (i : Fin (bgvN κ)) => l.getD (r.val * bgvN κ + i.val) 0) := by
    rw [one_mul, ← uniformList_cbdList_zmod (bgvN κ) 1 (bgvQP κ), PMF.map_comp]
    congr 1; funext rS; funext r i
    have hr0 : r.val = 0 := by omega
    simp only [Function.comp_apply, sampleCbdList, hr0, Nat.zero_mul, zero_add]
    have hi : i.val < ((BitString.listRows (bgvN κ) 2 rS).map (cbdCoeff 1 (bgvQP κ))).length := by
      simp [i.isLt]
    have hi' : i.val < ((BitString.listRows (bgvN κ) 2 rS).map (fun row => (cbdCoeff 1 (bgvQP κ) row : ZMod (bgvQP κ)))).length := by
      simp [i.isLt]
    rw [List.getD_eq_getElem _ _ hi, List.getD_eq_getElem _ _ hi', List.getElem_map, List.getElem_map]
  have hrows : (bgvCircParams κ).rows = 1 + bgvWQ κ := bgvCircParams_rows κ
  have hA_law : (BitString.uniformList ((1 + bgvWQ κ) * bgvN κ * bgvWQP κ)).map
      (fun rA => Matrix.of fun (r : Fin (bgvCircParams κ).rows) (_ : Fin 1) (i : Fin (bgvN κ)) =>
        ((decodeFixedNatList ((1 + bgvWQ κ) * bgvN κ) (bgvWQP κ) rA).getD (r.val * bgvN κ + i.val) 0 : ZMod (bgvQP κ))) =
      PMF.uniformOfFintype (Matrix (Fin (bgvCircParams κ).rows) (Fin 1) (Fin (bgvN κ) → ZMod (bgvQP κ))) := by
    let eMat : (Fin ((1 + bgvWQ κ) * bgvN κ) → ZMod (bgvQP κ)) ≃
        Matrix (Fin (bgvCircParams κ).rows) (Fin 1) (Fin (bgvN κ) → ZMod (bgvQP κ)) :=
      { toFun := fun f r _ i => f ⟨r.val * bgvN κ + i.val, by
          have hr : r.val < 1 + bgvWQ κ := hrows ▸ r.isLt
          have hi := i.isLt
          calc r.val * bgvN κ + i.val < r.val * bgvN κ + bgvN κ := by omega
            _ = (r.val + 1) * bgvN κ := by ring
            _ ≤ (1 + bgvWQ κ) * bgvN κ := Nat.mul_le_mul_right _ (by omega)⟩
        invFun := fun M idx => M ⟨idx.val / bgvN κ, by
          rw [hrows]
          exact (Nat.div_lt_iff_lt_mul (bgvN_pos κ)).mpr idx.isLt⟩ 0
          ⟨idx.val % bgvN κ, Nat.mod_lt _ (bgvN_pos κ)⟩
        left_inv := fun f => by
          funext idx
          apply congrArg f
          apply Fin.ext
          dsimp
          rw [mul_comm]
          exact Nat.div_add_mod idx.val (bgvN κ)
        right_inv := fun M => by
          funext r c i; have hc : c = 0 := Subsingleton.elim c 0; subst hc
          have hdiv : (r.val * bgvN κ + i.val) / bgvN κ = r.val := by
            rw [mul_comm r.val, Nat.mul_add_div (bgvN_pos κ), Nat.div_eq_of_lt i.isLt, add_zero]
          have hmod : (r.val * bgvN κ + i.val) % bgvN κ = i.val := by
            rw [mul_comm r.val, Nat.mul_add_mod, Nat.mod_eq_of_lt i.isLt]
          simp [hdiv, hmod] }
    have huA : (BitString.uniformList ((1 + bgvWQ κ) * bgvN κ * bgvWQP κ)).map
        (fun rA => (decodeFixedNatList ((1 + bgvWQ κ) * bgvN κ) (bgvWQP κ) rA).map (fun x : ℕ => (x : ZMod (bgvQP κ)))) =
        sampleList (PMF.uniformOfFintype (ZMod (bgvQP κ))) ((1 + bgvWQ κ) * bgvN κ) :=
      uniformList_decodeFixedNatList_zmod_eq (q := bgvQP κ) rfl
    rw [← map_uniform_equiv eMat, ← sampleList_uniform_map_fin (α := ZMod (bgvQP κ)) ((1 + bgvWQ κ) * bgvN κ),
      ← huA, PMF.map_comp, PMF.map_comp]
    congr 1; funext rA; funext r c i
    have hlt : r.val * bgvN κ + i.val < (1 + bgvWQ κ) * bgvN κ := by
      have hr : r.val < 1 + bgvWQ κ := lt_of_lt_of_eq r.isLt hrows
      have hi := i.isLt
      calc r.val * bgvN κ + i.val < r.val * bgvN κ + bgvN κ := by omega
        _ = (r.val + 1) * bgvN κ := by ring
        _ ≤ (1 + bgvWQ κ) * bgvN κ := Nat.mul_le_mul_right _ (by omega)
    have hlen : (decodeFixedNatList ((1 + bgvWQ κ) * bgvN κ) (bgvWQP κ) rA).length = (1 + bgvWQ κ) * bgvN κ :=
      length_decodeFixedNatList _ _ _
    have hlen' : ((decodeFixedNatList ((1 + bgvWQ κ) * bgvN κ) (bgvWQP κ) rA).map
        (fun x : ℕ => (x : ZMod (bgvQP κ)))).length = (1 + bgvWQ κ) * bgvN κ := by simp [hlen]
    have hlhs : ((decodeFixedNatList ((1 + bgvWQ κ) * bgvN κ) (bgvWQP κ) rA).getD (r.val * bgvN κ + i.val) 0 : ZMod (bgvQP κ)) =
        ((decodeFixedNatList ((1 + bgvWQ κ) * bgvN κ) (bgvWQP κ) rA).map (fun x : ℕ => (x : ZMod (bgvQP κ)))).getD
          (r.val * bgvN κ + i.val) 0 := by
      rw [List.getD_eq_getElem _ _ (by rw [hlen]; exact hlt),
        List.getD_eq_getElem _ _ (by rw [hlen']; exact hlt), List.getElem_map]
    exact hlhs
  have hE_law : (BitString.uniformList ((1 + bgvWQ κ) * bgvN κ * (2 * bgvEta κ))).map
      (fun rE (r : Fin (bgvCircParams κ).rows) (i : Fin (bgvN κ)) =>
        ((sampleCbdList ((1 + bgvWQ κ) * bgvN κ) (bgvEta κ) (bgvQP κ) rE).getD (r.val * bgvN κ + i.val) 0 : ZMod (bgvQP κ))) =
      (sampleList (ModuleLWE.coeffLaw (bgvQP κ) (.cbd (bgvEta κ))) ((bgvCircParams κ).rows * bgvN κ)).map
        (fun l (r : Fin (bgvCircParams κ).rows) (i : Fin (bgvN κ)) => l.getD (r.val * bgvN κ + i.val) 0) := by
    have hcbd := uniformList_cbdList_zmod ((1 + bgvWQ κ) * bgvN κ) (bgvEta κ) (bgvQP κ)
    rw [hrows, ← hcbd, PMF.map_comp]
    congr 1; funext rE; funext r i
    have hlt : r.val * bgvN κ + i.val < (1 + bgvWQ κ) * bgvN κ := by
      have hr : r.val < 1 + bgvWQ κ := r.isLt
      have hi := i.isLt
      calc r.val * bgvN κ + i.val < r.val * bgvN κ + bgvN κ := by omega
        _ = (r.val + 1) * bgvN κ := by ring
        _ ≤ (1 + bgvWQ κ) * bgvN κ := Nat.mul_le_mul_right _ (by omega)
    simp only [Function.comp_apply, sampleCbdList]
    have hi : r.val * bgvN κ + i.val < ((BitString.listRows ((1 + bgvWQ κ) * bgvN κ) (2 * bgvEta κ) rE).map
        (cbdCoeff (bgvEta κ) (bgvQP κ))).length := by simp [hlt]
    have hi' : r.val * bgvN κ + i.val < ((BitString.listRows ((1 + bgvWQ κ) * bgvN κ) (2 * bgvEta κ) rE).map
        (fun row => (cbdCoeff (bgvEta κ) (bgvQP κ) row : ZMod (bgvQP κ)))).length := by simp [hlt]
    rw [List.getD_eq_getElem _ _ hi, List.getD_eq_getElem _ _ hi', List.getElem_map, List.getElem_map]
  -- Substitute `hs_law`, `hA_law`, `hE_law` on the RHS and match point-by-point
  have hrhs_eq :
      (CircularQuadRLWE.sampleLaw (bgvCircParams κ)).map
          (fun pair => let pe := extractPkEvk κ pair; (bits pe.1, bits pe.2)) =
      ((sampleList (ModuleLWE.coeffLaw (bgvQP κ) (.cbd 1)) (1 * bgvN κ)).map
          (fun l (r : Fin 1) (i : Fin (bgvN κ)) => l.getD (r.val * bgvN κ + i.val) 0)).bind fun s =>
        (PMF.uniformOfFintype (Matrix (Fin (bgvCircParams κ).rows) (Fin 1) (Fin (bgvN κ) → ZMod (bgvQP κ)))).bind fun A =>
        ((sampleList (ModuleLWE.coeffLaw (bgvQP κ) (.cbd (bgvEta κ))) ((bgvCircParams κ).rows * bgvN κ)).map
          (fun l (r : Fin (bgvCircParams κ).rows) (i : Fin (bgvN κ)) => l.getD (r.val * bgvN κ + i.val) 0)).map fun e =>
          let shift : Fin (bgvCircParams κ).rows → Fin (bgvN κ) → ZMod (bgvQP κ) :=
            CircularQuadRLWE.keyShift (bgvCircParams κ) (s 0)
          let B : Fin (bgvCircParams κ).rows → Fin (bgvN κ) → ZMod (bgvQP κ) :=
            Cslib.Crypto.ModuleLWE.sample A s (CircularQuadRLWE.scaleErrors (bgvCircParams κ) e) + shift
          let pe := extractPkEvk κ (A, B)
          (bits pe.1, bits pe.2) := by
    unfold CircularQuadRLWE.sampleLaw
    change PMF.map _
      (PMF.bind (CircularQuadRLWE.secretLaw (bgvCircParams κ)) fun s =>
        PMF.bind (PMF.uniformOfFintype _) fun A =>
        PMF.bind (CircularQuadRLWE.errorLaw (bgvCircParams κ)) fun e =>
        PMF.pure _) = _
    simp only [PMF.map_bind, PMF.pure_map]
    rfl
  rw [hrhs_eq, ← hs_law, ← hA_law, ← hE_law]
  simp only [PMF.bind_bind, PMF.map_bind, PMF.bind_map, PMF.map_comp, Function.comp_apply]
  apply PMF.bind_congr_on_support; intro rS hrS
  have hrS_len := BitString.length_of_mem_support_uniformList hrS
  dsimp only [Function.comp_apply]
  apply PMF.bind_congr_on_support; intro rA hrA
  have hrA_len := BitString.length_of_mem_support_uniformList hrA
  dsimp only [Function.comp_apply]
  refine Eq.trans ?_ (PMF.map_comp _ (BitString.uniformList ((1 + bgvWQ κ) * bgvN κ * (2 * bgvEta κ))) _).symm
  apply PMF.map_congr_on_support; intro rE hrE
  have hrE_len := BitString.length_of_mem_support_uniformList hrE
  have hκ : ([bits (unary κ)].getD 0 []).length = κ := by simp [bits_unary]
  have hdet := keyGen_extract_deterministic κ rS rA rE hrS_len hrA_len hrE_len
  dsimp only [Function.comp_apply, keyGenFn]
  rw [hκ]
  simp only [List.getD_cons_zero, List.getD_cons_succ, ← List.append_assoc]
  exact hdet

/-- Ideal `CircularQuadRLWE` mapped through `extractPkEvk` is exact uniform `(pk, evk)`. -/
theorem extractPkEvk_uniform (κ : ℕ) :
    (PMF.uniformOfFintype (ModuleLWE.Pair (bgvCircParams κ).toModule)).map (extractPkEvk κ) =
      PMF.uniformOfFintype (BgvPK κ × BgvEvk κ) := by
  have hrows : (bgvCircParams κ).toModule.m = 1 + bgvWQ κ := bgvCircParams_rows κ
  let col0 : Fin (bgvCircParams κ).toModule.rank := ⟨0, by rw [circ_toModule_rank]; omega⟩
  let eSplit : ModuleLWE.Pair (bgvCircParams κ).toModule ≃
      ((Fin (bgvN κ) → ZMod (bgvQP κ)) × (Fin (bgvN κ) → ZMod (bgvQP κ))) ×
      ((Fin (bgvWQ κ) → Fin (bgvN κ) → ZMod (bgvQP κ)) ×
       (Fin (bgvWQ κ) → Fin (bgvN κ) → ZMod (bgvQP κ))) :=
    { toFun := fun p =>
        ((p.1 ⟨0, by rw [hrows]; omega⟩ col0, p.2 ⟨0, by rw [hrows]; omega⟩),
         (fun j => p.1 ⟨j.val + 1, by rw [hrows]; omega⟩ col0, fun j => p.2 ⟨j.val + 1, by rw [hrows]; omega⟩))
      invFun := fun q =>
        (fun r _ => if h : r.val = 0 then q.1.1 else q.2.1 ⟨r.val - 1, by
            have hlt : r.val < 1 + bgvWQ κ := lt_of_lt_of_eq r.isLt hrows; omega⟩,
         fun r => if h : r.val = 0 then q.1.2 else q.2.2 ⟨r.val - 1, by
            have hlt : r.val < 1 + bgvWQ κ := lt_of_lt_of_eq r.isLt hrows; omega⟩)
      left_inv := fun ⟨A, B⟩ => by
        apply Prod.ext
        · funext r c i
          have hclt : c.val < 1 := lt_of_lt_of_eq c.isLt (circ_toModule_rank κ)
          have hc : c = col0 := Fin.ext (by dsimp [col0]; omega)
          subst hc
          by_cases h : r.val = 0
          · have hr : r = ⟨0, by rw [hrows]; omega⟩ := Fin.ext h
            simp [hr]
          · simp only [h, ↓reduceDIte]
            have hrlt : r.val < 1 + bgvWQ κ := lt_of_lt_of_eq r.isLt hrows
            have hlt' : r.val - 1 + 1 < (bgvCircParams κ).toModule.m :=
              lt_of_lt_of_eq (by omega) hrows.symm
            have hr : (⟨r.val - 1 + 1, hlt'⟩ : Fin (bgvCircParams κ).toModule.m) = r :=
              Fin.ext (by dsimp; omega)
            rw [hr]
        · funext r i
          by_cases h : r.val = 0
          · have hr : r = ⟨0, by rw [hrows]; omega⟩ := Fin.ext h
            simp [hr]
          · simp only [h, ↓reduceDIte]
            have hrlt : r.val < 1 + bgvWQ κ := lt_of_lt_of_eq r.isLt hrows
            have hlt' : r.val - 1 + 1 < (bgvCircParams κ).toModule.m :=
              lt_of_lt_of_eq (by omega) hrows.symm
            have hr : (⟨r.val - 1 + 1, hlt'⟩ : Fin (bgvCircParams κ).toModule.m) = r :=
              Fin.ext (by dsimp; omega)
            rw [hr]
      right_inv := fun ⟨⟨a0, b0⟩, ⟨rk0, rk1⟩⟩ => by
        ext <;> simp }
  rw [← map_uniform_equiv eSplit.symm, PMF.map_comp,
    ← map_uniform_equiv (Equiv.prodCongr (bgvPKEquiv κ) (bgvEvkEquiv κ)).symm]
  rw [← PMF.uniformOfFintype_prod, ← PMF.uniformOfFintype_prod,
    ← PMF.uniformOfFintype_prod, ← PMF.uniformOfFintype_prod]
  simp only [PMF.map_bind, PMF.bind_map, PMF.bind_bind, Function.comp_apply]
  have h1 : (PMF.uniformOfFintype (Fin (bgvN κ) → ZMod (bgvQP κ))).bind (fun a0 =>
      (PMF.uniformOfFintype (Fin (bgvN κ) → ZMod (bgvQP κ))).map (fun b0 =>
        ((projRingQP κ (Negacyclic.ofCoeffs a0)).coeffs,
         (projRingQP κ (Negacyclic.ofCoeffs b0)).coeffs))) =
      (PMF.uniformOfFintype (Fin (bgvN κ) → ZMod (bgvQ κ))).bind (fun a0 =>
        (PMF.uniformOfFintype (Fin (bgvN κ) → ZMod (bgvQ κ))).map (fun b0 => (a0, b0))) := by
    rw [← uniform_projRingQP κ]
    simp only [PMF.bind_map, PMF.map_comp]
    rfl
  calc _ = (PMF.uniformOfFintype (Fin (bgvN κ) → ZMod (bgvQP κ))).bind (fun a0 =>
        (PMF.uniformOfFintype (Fin (bgvN κ) → ZMod (bgvQP κ))).bind (fun b0 =>
          (PMF.uniformOfFintype (Fin (bgvWQ κ) → Fin (bgvN κ) → ZMod (bgvQP κ))).bind (fun rk0 =>
            (PMF.uniformOfFintype (Fin (bgvWQ κ) → Fin (bgvN κ) → ZMod (bgvQP κ))).map (fun rk1 =>
              (Equiv.prodCongr (bgvPKEquiv κ) (bgvEvkEquiv κ)).symm
                (((projRingQP κ (Negacyclic.ofCoeffs a0)).coeffs,
                  (projRingQP κ (Negacyclic.ofCoeffs b0)).coeffs), (rk0, rk1)))))) := by
        apply PMF.bind_congr_on_support; intro a0 _
        apply PMF.bind_congr_on_support; intro b0 _
        apply PMF.bind_congr_on_support; intro rk0 _
        simp only [PMF.map_comp]
        apply PMF.map_congr_on_support; intro rk1 _
        have hpk_val : (extractPkEvk κ (eSplit.symm ((a0, b0), (rk0, rk1)))).1 =
            (bgvPKEquiv κ).symm
              ((projRingQP κ (Negacyclic.ofCoeffs a0)).coeffs,
               (projRingQP κ (Negacyclic.ofCoeffs b0)).coeffs) := by
          dsimp only [extractPkEvk, eSplit, bgvPKEquiv, Equiv.coe_fn_symm_mk]
          simp only [↓reduceDIte, Negacyclic.ofCoeffs_coeffs]
        have hevk_val : (extractPkEvk κ (eSplit.symm ((a0, b0), (rk0, rk1)))).2 =
            (bgvEvkEquiv κ).symm (rk0, rk1) := by
          have hrk0 : (extractPkEvk κ (eSplit.symm ((a0, b0), (rk0, rk1)))).2.rk0 =
              fun j => Negacyclic.ofCoeffs (rk0 j) := by
            funext j; ext i
            change (if h : j.val + 1 = 0 then a0 else rk0 ⟨j.val + 1 - 1, _⟩) i = rk0 j i
            rw [dif_neg (Nat.succ_ne_zero j.val)]
            exact congrFun (congrArg rk0 (Fin.ext (Nat.add_sub_cancel j.val 1))) i
          have hrk1 : (extractPkEvk κ (eSplit.symm ((a0, b0), (rk0, rk1)))).2.rk1 =
              fun j => Negacyclic.ofCoeffs (rk1 j) := by
            funext j; ext i
            change (if h : j.val + 1 = 0 then b0 else rk1 ⟨j.val + 1 - 1, _⟩) i = rk1 j i
            rw [dif_neg (Nat.succ_ne_zero j.val)]
            exact congrFun (congrArg rk1 (Fin.ext (Nat.add_sub_cancel j.val 1))) i
          cases h : (extractPkEvk κ (eSplit.symm ((a0, b0), (rk0, rk1)))).2 with
          | mk x y =>
            rw [h] at hrk0 hrk1
            exact congrArg₂ BgvEvk.mk hrk0 hrk1
        exact Prod.ext hpk_val hevk_val
    _ = ((PMF.uniformOfFintype (Fin (bgvN κ) → ZMod (bgvQP κ))).bind (fun a0 =>
          (PMF.uniformOfFintype (Fin (bgvN κ) → ZMod (bgvQP κ))).map (fun b0 =>
            ((projRingQP κ (Negacyclic.ofCoeffs a0)).coeffs,
             (projRingQP κ (Negacyclic.ofCoeffs b0)).coeffs)))).bind (fun p =>
          (PMF.uniformOfFintype (Fin (bgvWQ κ) → Fin (bgvN κ) → ZMod (bgvQP κ))).bind (fun rk0 =>
            (PMF.uniformOfFintype (Fin (bgvWQ κ) → Fin (bgvN κ) → ZMod (bgvQP κ))).map (fun rk1 =>
              (Equiv.prodCongr (bgvPKEquiv κ) (bgvEvkEquiv κ)).symm (p, (rk0, rk1))))) := by
        simp only [PMF.bind_bind, PMF.bind_map, Function.comp_def]
    _ = _ := by
        rw [h1]
        rw [← PMF.uniformOfFintype_prod, ← PMF.uniformOfFintype_prod]
        simp only [PMF.bind_bind, PMF.bind_map, PMF.map_bind, PMF.map_comp, Function.comp_def]

/-! ## 3. Exact `Enc` base law, Ring-LWE unit-3 scaling, and Hybrid-2 invariance -/

/-- Distribution of the plaintext-independent encryption mask `(a*u + 3*e₁, b*u + 3*e₂) ∈ R_Q × R_Q`. -/
noncomputable def encBaseLaw (κ : ℕ) (pk : BgvPK κ) :
    PMF (Negacyclic (ZMod (bgvQ κ)) (bgvN κ) × Negacyclic (ZMod (bgvQ κ)) (bgvN κ)) :=
  (ModuleLWE.secretLaw (bgvEncParams κ).toModule).bind fun u =>
  (ModuleLWE.errorLaw (bgvEncParams κ).toModule).map fun e =>
    let u0 : Negacyclic (ZMod (bgvQ κ)) (bgvN κ) :=
      Negacyclic.ofCoeffs (u ⟨0, by rw [enc_toModule_rank]; omega⟩)
    let e0 : Negacyclic (ZMod (bgvQ κ)) (bgvN κ) :=
      Negacyclic.ofCoeffs (e ⟨0, by rw [enc_toModule_m]; omega⟩)
    let e1 : Negacyclic (ZMod (bgvQ κ)) (bgvN κ) :=
      Negacyclic.ofCoeffs (e ⟨1, by rw [enc_toModule_m]; omega⟩)
    (pk.a * u0 + (3 : ZMod (bgvQ κ)) • e0,
     pk.b * u0 + (3 : ZMod (bgvQ κ)) • e1)

/-- `bgvImpl.Enc pk μ` equals drawing `(c0, c1) ← encBaseLaw κ pk` and shifting `c1` by `liftPlain μ`. -/
theorem bgvImpl_run_enc_eq_shift (κ : ℕ) (pk : BgvPK κ) (μ : BgvPoly (bgvN κ)) :
    (bgvImpl κ).run .Enc (bits (unary κ)) [bits pk, bits μ] =
      (encBaseLaw κ pk).map fun base =>
        [bits (BgvCT.fresh base.1 (base.2 + redPoly (bgvQ κ) (bgvN κ) (liftPlain μ)))] := by
  have hQ_pos : 0 < bgvQ κ := by unfold bgvQ; positivity
  have hpk_dec : decodeFixedNatList (2 * bgvN κ) (bgvWQ κ) (bits pk) = listOfPoly pk.a ++ listOfPoly pk.b := by
    have hlen : (listOfPoly pk.a ++ listOfPoly pk.b).length = 2 * bgvN κ := by simp; ring
    have hlt : ∀ x ∈ listOfPoly pk.a ++ listOfPoly pk.b, x < 2 ^ bgvWQ κ := by
      intro x hx; rcases List.mem_append.mp hx with hx | hx
      · exact mem_listOfPoly_lt pk.a hx
      · exact mem_listOfPoly_lt pk.b hx
    change decodeFixedNatList (2 * bgvN κ) (bgvWQ κ) (fixedNatList (bgvWQ κ) (listOfPoly pk.a ++ listOfPoly pk.b)) = _
    simpa [hlen] using decodeFixedNatList_fixedNatList (w := bgvWQ κ) (listOfPoly pk.a ++ listOfPoly pk.b) hlt
  have htake_a : (decodeFixedNatList (2 * bgvN κ) (bgvWQ κ) (bits pk)).take (bgvN κ) = listOfPoly pk.a := by
    rw [hpk_dec, List.take_left' (length_listOfPoly pk.a)]
  have htake_b : ((decodeFixedNatList (2 * bgvN κ) (bgvWQ κ) (bits pk)).drop (bgvN κ)).take (bgvN κ) = listOfPoly pk.b := by
    rw [hpk_dec, List.drop_left' (length_listOfPoly pk.a), List.take_of_length_le (by simp)]
  rw [bgvImpl_run_enc]
  unfold encCoins
  rw [BitString.uniformList_add, BitString.uniformList_add]
  have hu_law : (BitString.uniformList (bgvN κ * 2)).map
      (fun rU (_ : Fin 1) (i : Fin (bgvN κ)) =>
        ((sampleCbdList (bgvN κ) 1 (bgvQ κ) rU).getD i.val 0 : ZMod (bgvQ κ))) =
      (sampleList (ModuleLWE.coeffLaw (bgvQ κ) (.cbd 1)) (1 * bgvN κ)).map
        (fun l (r : Fin 1) (i : Fin (bgvN κ)) => l.getD (r.val * bgvN κ + i.val) 0) := by
    rw [one_mul, ← uniformList_cbdList_zmod (bgvN κ) 1 (bgvQ κ), PMF.map_comp]
    congr 1; funext rU; funext r i
    have hr0 : r.val = 0 := by omega
    simp only [Function.comp_apply, sampleCbdList, hr0, Nat.zero_mul, zero_add]
    have hi : i.val < ((BitString.listRows (bgvN κ) 2 rU).map (cbdCoeff 1 (bgvQ κ))).length := by simp [i.isLt]
    have hi' : i.val < ((BitString.listRows (bgvN κ) 2 rU).map (fun row => (cbdCoeff 1 (bgvQ κ) row : ZMod (bgvQ κ)))).length := by simp [i.isLt]
    rw [List.getD_eq_getElem _ _ hi, List.getD_eq_getElem _ _ hi', List.getElem_map, List.getElem_map]
  have he_law : ((BitString.uniformList (bgvN κ * (2 * bgvEta κ))).bind fun r1 =>
      (BitString.uniformList (bgvN κ * (2 * bgvEta κ))).map fun r2 =>
        (fun (r : Fin 2) (i : Fin (bgvN κ)) =>
          if r.val = 0 then ((sampleCbdList (bgvN κ) (bgvEta κ) (bgvQ κ) r1).getD i.val 0 : ZMod (bgvQ κ))
          else ((sampleCbdList (bgvN κ) (bgvEta κ) (bgvQ κ) r2).getD i.val 0 : ZMod (bgvQ κ)))) =
      (sampleList (ModuleLWE.coeffLaw (bgvQ κ) (.cbd (bgvEta κ))) (2 * bgvN κ)).map
        (fun l (r : Fin 2) (i : Fin (bgvN κ)) => l.getD (r.val * bgvN κ + i.val) 0) := by
    rw [← uniformList_cbdList_zmod (2 * bgvN κ) (bgvEta κ) (bgvQ κ)]
    have h2 : 2 * bgvN κ * (2 * bgvEta κ) = bgvN κ * (2 * bgvEta κ) + bgvN κ * (2 * bgvEta κ) := by ring
    rw [h2, BitString.uniformList_add, PMF.map_bind, PMF.map_bind]
    apply PMF.bind_congr_on_support; intro r1 hr1
    have hr1_len := BitString.length_of_mem_support_uniformList hr1
    rw [PMF.map_comp, PMF.map_comp]
    apply PMF.map_congr_on_support; intro r2 hr2
    have hr2_len := BitString.length_of_mem_support_uniformList hr2
    funext r i
    have hrow : ∀ (idx : ℕ), idx < 2 * bgvN κ →
        ((BitString.listRows (2 * bgvN κ) (2 * bgvEta κ) (r1 ++ r2)).map
          (fun row => (cbdCoeff (bgvEta κ) (bgvQ κ) row : ZMod (bgvQ κ)))).getD idx 0 =
        (cbdCoeff (bgvEta κ) (bgvQ κ) (BitString.listRow (2 * bgvEta κ) idx (r1 ++ r2)) : ZMod (bgvQ κ)) := fun idx hidx => by
      have hi : idx < ((BitString.listRows (2 * bgvN κ) (2 * bgvEta κ) (r1 ++ r2)).map
          (fun row => (cbdCoeff (bgvEta κ) (bgvQ κ) row : ZMod (bgvQ κ)))).length := by simp [hidx]
      rw [List.getD_eq_getElem _ _ hi, List.getElem_map]
      simp [BitString.listRows]
    fin_cases r
    · simp only [Fin.zero_eta, Fin.val_zero, ↓reduceIte, Nat.zero_mul, zero_add, Function.comp_apply]
      rw [hrow i.val (by omega)]
      have hi : i.val < (sampleCbdList (bgvN κ) (bgvEta κ) (bgvQ κ) r1).length := by simp [sampleCbdList, i.isLt]
      rw [List.getD_eq_getElem _ _ hi]
      simp only [sampleCbdList, List.getElem_map, BitString.listRows, List.getElem_range]
      congr 2
      simp only [BitString.listRow]
      have hd : (r1 ++ r2).drop (i.val * (2 * bgvEta κ)) = r1.drop (i.val * (2 * bgvEta κ)) ++ r2 := by
        rw [List.drop_append_of_le_length (by rw [hr1_len]; exact Nat.mul_le_mul_right _ (le_of_lt i.isLt))]
      have hlen_drop : 2 * bgvEta κ ≤ (r1.drop (i.val * (2 * bgvEta κ))).length := by
        rw [List.length_drop, hr1_len]
        have : (i.val + 1) * (2 * bgvEta κ) ≤ bgvN κ * (2 * bgvEta κ) := Nat.mul_le_mul_right _ i.isLt
        have : (i.val + 1) * (2 * bgvEta κ) = i.val * (2 * bgvEta κ) + 2 * bgvEta κ := by ring
        omega
      rw [hd, List.append_assoc, List.take_append_of_le_length hlen_drop,
        List.take_append_of_le_length hlen_drop]
    · simp only [Fin.mk_one, Fin.val_one, one_ne_zero, ↓reduceIte, one_mul, Function.comp_apply]
      rw [hrow (bgvN κ + i.val) (by omega)]
      have hi : i.val < (sampleCbdList (bgvN κ) (bgvEta κ) (bgvQ κ) r2).length := by simp [sampleCbdList, i.isLt]
      rw [List.getD_eq_getElem _ _ hi]
      simp only [sampleCbdList, List.getElem_map, BitString.listRows, List.getElem_range]
      congr 2
      simp only [BitString.listRow]
      have hmul : (bgvN κ + i.val) * (2 * bgvEta κ) = bgvN κ * (2 * bgvEta κ) + i.val * (2 * bgvEta κ) := by ring
      rw [hmul, ← List.drop_drop, List.drop_left' hr1_len]
  have hrhs_enc :
      (encBaseLaw κ pk).map (fun base =>
          [bits (BgvCT.fresh base.1 (base.2 + redPoly (bgvQ κ) (bgvN κ) (liftPlain μ)))]) =
      (ModuleLWE.secretLaw (bgvEncParams κ).toModule).bind fun u =>
        (ModuleLWE.errorLaw (bgvEncParams κ).toModule).map fun e =>
          [bits (BgvCT.fresh
            (pk.a * (Negacyclic.ofCoeffs (u ⟨0, by rw [enc_toModule_rank]; omega⟩) : Negacyclic (ZMod (bgvQ κ)) (bgvN κ)) +
              (3 : ZMod (bgvQ κ)) • (Negacyclic.ofCoeffs (e ⟨0, by rw [enc_toModule_m]; omega⟩) : Negacyclic (ZMod (bgvQ κ)) (bgvN κ)))
            (pk.b * (Negacyclic.ofCoeffs (u ⟨0, by rw [enc_toModule_rank]; omega⟩) : Negacyclic (ZMod (bgvQ κ)) (bgvN κ)) +
              (3 : ZMod (bgvQ κ)) • (Negacyclic.ofCoeffs (e ⟨1, by rw [enc_toModule_m]; omega⟩) : Negacyclic (ZMod (bgvQ κ)) (bgvN κ)) +
              redPoly (bgvQ κ) (bgvN κ) (liftPlain μ)))] := by
    unfold encBaseLaw
    rw [PMF.map_bind]
    simp only [PMF.map_comp, Function.comp_def]
  have hu_law' : (BitString.uniformList (bgvN κ * 2)).map
      (fun rU (_ : Fin (bgvEncParams κ).toModule.rank) (i : Fin (bgvEncParams κ).toModule.N) =>
        ((sampleCbdList (bgvN κ) 1 (bgvQ κ) rU).getD i.val 0 : ZMod (bgvEncParams κ).toModule.q)) =
      ModuleLWE.secretLaw (bgvEncParams κ).toModule := hu_law
  have he_law' : ((BitString.uniformList (bgvN κ * (2 * bgvEta κ))).bind fun r1 =>
      (BitString.uniformList (bgvN κ * (2 * bgvEta κ))).map fun r2 =>
        (fun (r : Fin (bgvEncParams κ).toModule.m) (i : Fin (bgvEncParams κ).toModule.N) =>
          if r.val = 0 then ((sampleCbdList (bgvN κ) (bgvEta κ) (bgvQ κ) r1).getD i.val 0 : ZMod (bgvEncParams κ).toModule.q)
          else ((sampleCbdList (bgvN κ) (bgvEta κ) (bgvQ κ) r2).getD i.val 0 : ZMod (bgvEncParams κ).toModule.q))) =
      ModuleLWE.errorLaw (bgvEncParams κ).toModule := he_law
  rw [hrhs_enc, ← hu_law', ← he_law']
  simp only [PMF.bind_bind, PMF.map_bind, PMF.map_comp]
  refine Eq.trans ?_ (PMF.bind_map _ _ _).symm
  apply PMF.bind_congr_on_support; intro rU hrU
  have hrU_len := BitString.length_of_mem_support_uniformList hrU
  dsimp only [Function.comp_apply]
  refine (PMF.bind_map _ _ _).trans ?_
  apply PMF.bind_congr_on_support; intro r1 hr1
  have hr1_len := BitString.length_of_mem_support_uniformList hr1
  dsimp only [Function.comp_apply]
  apply PMF.map_congr_on_support; intro r2 hr2
  have hr2_len := BitString.length_of_mem_support_uniformList hr2
  have hκ : ([bits (unary κ), bits pk, bits μ].getD 0 []).length = κ := by simp [bits_unary]
  dsimp only [Function.comp_apply, encFn]
  rw [hκ]
  simp only [List.getD_cons_zero, List.getD_cons_succ, htake_a, htake_b, List.append_assoc,
    List.take_left' hrU_len, List.drop_left' hrU_len, List.take_left' hr1_len,
    List.drop_left' hr1_len, List.take_of_length_le (le_of_eq hr2_len), ↓reduceIte, one_ne_zero]
  set c0L := polyAddList (bgvN κ) (bgvQ κ)
    (polyMulList (bgvN κ) (bgvQ κ) (listOfPoly pk.a) (sampleCbdList (bgvN κ) 1 (bgvQ κ) rU))
    (polyScaleList (bgvN κ) (bgvQ κ) 3 (sampleCbdList (bgvN κ) (bgvEta κ) (bgvQ κ) r1))
  set c1L := polyAddList (bgvN κ) (bgvQ κ)
    (polyAddList (bgvN κ) (bgvQ κ)
      (polyMulList (bgvN κ) (bgvQ κ) (listOfPoly pk.b) (sampleCbdList (bgvN κ) 1 (bgvQ κ) rU))
      (polyScaleList (bgvN κ) (bgvQ κ) 3 (sampleCbdList (bgvN κ) (bgvEta κ) (bgvQ κ) r2)))
    (decodePlainLiftList (bgvN κ) (bgvQ κ) (bits μ))
  have hc0 : polyOfList (bgvN κ) (bgvQ κ) c0L =
      pk.a * (Negacyclic.ofCoeffs (fun i : Fin (bgvN κ) => ((sampleCbdList (bgvN κ) 1 (bgvQ κ) rU).getD i.val 0 : ZMod (bgvQ κ)))) +
      (3 : ZMod (bgvQ κ)) • (Negacyclic.ofCoeffs (fun i : Fin (bgvN κ) => ((sampleCbdList (bgvN κ) (bgvEta κ) (bgvQ κ) r1).getD i.val 0 : ZMod (bgvQ κ)))) := by
    simp only [c0L, polyOfList_polyAddList, polyOfList_polyMulList, polyOfList_polyScaleList,
      polyOfList_listOfPoly]
    rfl
  have hc1 : polyOfList (bgvN κ) (bgvQ κ) c1L =
      pk.b * (Negacyclic.ofCoeffs (fun i : Fin (bgvN κ) => ((sampleCbdList (bgvN κ) 1 (bgvQ κ) rU).getD i.val 0 : ZMod (bgvQ κ)))) +
      (3 : ZMod (bgvQ κ)) • (Negacyclic.ofCoeffs (fun i : Fin (bgvN κ) => ((sampleCbdList (bgvN κ) (bgvEta κ) (bgvQ κ) r2).getD i.val 0 : ZMod (bgvQ κ)))) +
      redPoly (bgvQ κ) (bgvN κ) (liftPlain μ) := by
    simp only [c1L, polyOfList_polyAddList, polyOfList_polyMulList, polyOfList_polyScaleList,
      polyOfList_listOfPoly, polyOfList_decodePlainLiftList (show 1 ≤ bgvQ κ from hQ_pos) μ]
    rfl
  change [false :: fixedNatList (bgvWQ κ) (c0L ++ c1L)] = [false :: fixedNatList (bgvWQ κ) (listOfPoly _ ++ listOfPoly _)]
  congr 1; congr 1; congr 1; congr 1
  · change c0L = listOfPoly (pk.a * (Negacyclic.ofCoeffs (fun i : Fin (bgvN κ) => ((sampleCbdList (bgvN κ) 1 (bgvQ κ) rU).getD i.val 0 : ZMod (bgvQ κ)))) +
      (3 : ZMod (bgvQ κ)) • (Negacyclic.ofCoeffs (fun i : Fin (bgvN κ) => ((sampleCbdList (bgvN κ) (bgvEta κ) (bgvQ κ) r1).getD i.val 0 : ZMod (bgvQ κ)))))
    rw [← hc0]
    exact (listOfPoly_polyOfList c0L (length_polyAddList _ _ _ _)
      (fun x hx => mem_polyAddList_lt hQ_pos _ _ hx)).symm
  · change c1L = listOfPoly (pk.b * (Negacyclic.ofCoeffs (fun i : Fin (bgvN κ) => ((sampleCbdList (bgvN κ) 1 (bgvQ κ) rU).getD i.val 0 : ZMod (bgvQ κ)))) +
      (3 : ZMod (bgvQ κ)) • (Negacyclic.ofCoeffs (fun i : Fin (bgvN κ) => ((sampleCbdList (bgvN κ) (bgvEta κ) (bgvQ κ) r2).getD i.val 0 : ZMod (bgvQ κ)))) +
      redPoly (bgvQ κ) (bgvN κ) (liftPlain μ))
    rw [← hc1]
    exact (listOfPoly_polyOfList c1L (length_polyAddList _ _ _ _)
      (fun x hx => mem_polyAddList_lt hQ_pos _ _ hx)).symm

/-- Scale a 2-sample `RingLWE` pair `(A, B)` over `R_Q` by the unit `3` to form `(pk, (c0_base, c1_base))`. -/
noncomputable def scale3Pair (κ : ℕ) (pair : ModuleLWE.Pair (bgvEncParams κ).toModule) :
    BgvPK κ × (Negacyclic (ZMod (bgvQ κ)) (bgvN κ) × Negacyclic (ZMod (bgvQ κ)) (bgvN κ)) :=
  let r0 : Fin (bgvEncParams κ).toModule.m := ⟨0, by rw [enc_toModule_m]; omega⟩
  let r1 : Fin (bgvEncParams κ).toModule.m := ⟨1, by rw [enc_toModule_m]; omega⟩
  let c0 : Fin (bgvEncParams κ).toModule.rank := ⟨0, by rw [enc_toModule_rank]; omega⟩
  (⟨mulThreeEquiv κ (Negacyclic.ofCoeffs (pair.1 r0 c0)),
    mulThreeEquiv κ (Negacyclic.ofCoeffs (pair.1 r1 c0))⟩,
   (mulThreeEquiv κ (Negacyclic.ofCoeffs (pair.2 r0)),
    mulThreeEquiv κ (Negacyclic.ofCoeffs (pair.2 r1))))

/-- Real `RingLWE` scaled by unit `3` gives exact Hybrid 1: uniform `pk` paired with `encBaseLaw κ pk`. -/
theorem scale3Pair_real (κ : ℕ) :
    (Cslib.Crypto.ModuleLWE.sampleLaw
        (ModuleLWE.secretLaw (bgvEncParams κ).toModule)
        (ModuleLWE.errorLaw (bgvEncParams κ).toModule)).map (scale3Pair κ) =
      (PMF.uniformOfFintype (BgvPK κ)).bind fun pk =>
        (encBaseLaw κ pk).map fun base => (pk, base) := by
  let r0 : Fin (bgvEncParams κ).toModule.m := ⟨0, by rw [enc_toModule_m]; omega⟩
  let r1 : Fin (bgvEncParams κ).toModule.m := ⟨1, by rw [enc_toModule_m]; omega⟩
  let c0 : Fin (bgvEncParams κ).toModule.rank := ⟨0, by rw [enc_toModule_rank]; omega⟩
  let eA : Matrix (Fin (bgvEncParams κ).toModule.m) (Fin (bgvEncParams κ).toModule.rank)
      (Fin (bgvEncParams κ).toModule.N → ZMod (bgvEncParams κ).toModule.q) ≃ BgvPK κ :=
    { toFun := fun A => ⟨mulThreeEquiv κ (Negacyclic.ofCoeffs (A r0 c0)),
                         mulThreeEquiv κ (Negacyclic.ofCoeffs (A r1 c0))⟩
      invFun := fun pk r _ =>
        if r.val = 0 then ((mulThreeEquiv κ).symm pk.a).coeffs
        else ((mulThreeEquiv κ).symm pk.b).coeffs
      left_inv := fun A => by
        funext r c i
        have hclt : c.val < 1 := lt_of_lt_of_eq c.isLt (enc_toModule_rank κ)
        have hc : c = c0 := Fin.ext (by dsimp [c0]; omega)
        rw [hc]
        have hrlt : r.val < 2 := lt_of_lt_of_eq r.isLt (enc_toModule_m κ)
        rcases (show r.val = 0 ∨ r.val = 1 by omega) with h0 | h1
        · have hreq : r = r0 := Fin.ext h0; rw [hreq]; simp [r0, c0]
        · have hreq : r = r1 := Fin.ext h1; rw [hreq]; simp [r1, c0]
      right_inv := fun pk => by cases pk; simp [r0, r1, c0] }
  unfold Cslib.Crypto.ModuleLWE.sampleLaw encBaseLaw
  rw [← map_uniform_equiv eA]
  simp only [Bind.bind, Pure.pure, PMF.map_bind, PMF.bind_map, PMF.map_comp, PMF.pure_map]
  rw [PMF.bind_comm]
  apply PMF.bind_congr_on_support; intro A _
  apply PMF.bind_congr_on_support; intro u _
  apply PMF.map_congr_on_support; intro e _
  simp only [Function.comp_apply, scale3Pair, eA]
  have hrow : ∀ r : Fin (bgvEncParams κ).toModule.m,
      mulThreeEquiv κ (Negacyclic.ofCoeffs (Cslib.Crypto.ModuleLWE.sample A u e r)) =
        mulThreeEquiv κ (Negacyclic.ofCoeffs (A r c0)) *
            (Negacyclic.ofCoeffs (u c0) : Negacyclic (ZMod (bgvQ κ)) (bgvN κ)) +
          (3 : ZMod (bgvQ κ)) • (Negacyclic.ofCoeffs (e r) : Negacyclic (ZMod (bgvQ κ)) (bgvN κ)) := fun r => by
    have h1 := congrFun (Cslib.Crypto.ModuleLWE.ofCoeffs_comp_sample A u e) r
    simp only [Function.comp_apply, Pi.add_apply, Matrix.mulVec, dotProduct,
      Matrix.map_apply] at h1
    have hsum : ∑ c : Fin (bgvEncParams κ).toModule.rank,
        Negacyclic.ofCoeffs (A r c) * Negacyclic.ofCoeffs (u c) =
        Negacyclic.ofCoeffs (A r c0) * Negacyclic.ofCoeffs (u c0) := by
      rw [Finset.sum_eq_single c0]
      · intro c _ hne
        have hclt : c.val < 1 := lt_of_lt_of_eq c.isLt (enc_toModule_rank κ)
        exact absurd (Fin.ext (by dsimp [c0]; omega)) hne
      · intro h; exact absurd (Finset.mem_univ c0) h
    rw [hsum] at h1
    have h1' : (Negacyclic.ofCoeffs (Cslib.Crypto.ModuleLWE.sample A u e r) : Negacyclic (ZMod (bgvQ κ)) (bgvN κ)) =
        (Negacyclic.ofCoeffs (A r c0) : Negacyclic (ZMod (bgvQ κ)) (bgvN κ)) *
          (Negacyclic.ofCoeffs (u c0) : Negacyclic (ZMod (bgvQ κ)) (bgvN κ)) +
        (Negacyclic.ofCoeffs (e r) : Negacyclic (ZMod (bgvQ κ)) (bgvN κ)) := h1
    rw [h1']
    simp only [mulThreeEquiv, Equiv.coe_fn_mk, IsUnit.unit_spec, smul_add, smul_mul_assoc]
    rfl
  exact Prod.ext rfl (Prod.ext (hrow r0) (hrow r1))

/-- Ideal `RingLWE` scaled by unit `3` is exact uniform `(pk, (c0_base, c1_base))`. -/
theorem scale3Pair_ideal (κ : ℕ) :
    (PMF.uniformOfFintype (ModuleLWE.Pair (bgvEncParams κ).toModule)).map (scale3Pair κ) =
      PMF.uniformOfFintype
        (BgvPK κ × (Negacyclic (ZMod (bgvQ κ)) (bgvN κ) × Negacyclic (ZMod (bgvQ κ)) (bgvN κ))) := by
  let e : ModuleLWE.Pair (bgvEncParams κ).toModule ≃
      BgvPK κ × (Negacyclic (ZMod (bgvQ κ)) (bgvN κ) × Negacyclic (ZMod (bgvQ κ)) (bgvN κ)) :=
    { toFun := scale3Pair κ
      invFun := fun p =>
        (fun r _ => if r.val = 0 then ((mulThreeEquiv κ).symm p.1.a).coeffs
                    else ((mulThreeEquiv κ).symm p.1.b).coeffs,
         fun r => if r.val = 0 then ((mulThreeEquiv κ).symm p.2.1).coeffs
                  else ((mulThreeEquiv κ).symm p.2.2).coeffs)
      left_inv := fun ⟨A, B⟩ => by
        let r0 : Fin (bgvEncParams κ).toModule.m := ⟨0, by rw [enc_toModule_m]; omega⟩
        let r1 : Fin (bgvEncParams κ).toModule.m := ⟨1, by rw [enc_toModule_m]; omega⟩
        let c0 : Fin (bgvEncParams κ).toModule.rank := ⟨0, by rw [enc_toModule_rank]; omega⟩
        apply Prod.ext
        · funext r c i
          have hclt : c.val < 1 := lt_of_lt_of_eq c.isLt (enc_toModule_rank κ)
          have hc : c = c0 := Fin.ext (by dsimp [c0]; omega)
          rw [hc]
          have hrlt : r.val < 2 := lt_of_lt_of_eq r.isLt (enc_toModule_m κ)
          rcases (show r.val = 0 ∨ r.val = 1 by omega) with h0 | h1
          · have hreq : r = r0 := Fin.ext h0
            rw [hreq]; simp [scale3Pair, r0, c0]
          · have hreq : r = r1 := Fin.ext h1
            rw [hreq]; simp [scale3Pair, r1, c0]
        · funext r i
          have hrlt : r.val < 2 := lt_of_lt_of_eq r.isLt (enc_toModule_m κ)
          rcases (show r.val = 0 ∨ r.val = 1 by omega) with h0 | h1
          · have hreq : r = r0 := Fin.ext h0
            rw [hreq]; simp [scale3Pair, r0]
          · have hreq : r = r1 := Fin.ext h1
            rw [hreq]; simp [scale3Pair, r1]
      right_inv := fun ⟨⟨a, b⟩, ⟨c0, c1⟩⟩ => by
        simp [scale3Pair] }
  exact map_uniform_equiv e

/-- Shifting `c1_base` by `liftPlain μ` preserves the uniform distribution on `R_Q × R_Q`. -/
theorem uniform_shift_plain (κ : ℕ) (μ : BgvPoly (bgvN κ)) :
    (PMF.uniformOfFintype (Negacyclic (ZMod (bgvQ κ)) (bgvN κ) × Negacyclic (ZMod (bgvQ κ)) (bgvN κ))).map
        (fun base => (base.1, base.2 + redPoly (bgvQ κ) (bgvN κ) (liftPlain μ))) =
      PMF.uniformOfFintype _ := by
  let e : (Negacyclic (ZMod (bgvQ κ)) (bgvN κ) × Negacyclic (ZMod (bgvQ κ)) (bgvN κ)) ≃
      (Negacyclic (ZMod (bgvQ κ)) (bgvN κ) × Negacyclic (ZMod (bgvQ κ)) (bgvN κ)) :=
    { toFun := fun p => (p.1, p.2 + redPoly (bgvQ κ) (bgvN κ) (liftPlain μ))
      invFun := fun p => (p.1, p.2 - redPoly (bgvQ κ) (bgvN κ) (liftPlain μ))
      left_inv := fun ⟨a, b⟩ => by simp
      right_inv := fun ⟨a, b⟩ => by simp }
  exact map_uniform_equiv e

end MxxImplFHEBgv
