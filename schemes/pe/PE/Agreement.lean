import PE.Experiment

/-!
# The experiment gives the requirements of `PredicateEncryption`

The proofs use the experiments of `PE.Experiment`. The function `toImpl` selects the four
machines of the primitive. For a predicate class `P`, `correctness_of_correct` connects their
decryption law to the DSL when the evaluator accepts every authorized description.
`PE.AgreementHiding` establishes the analogous connection for attribute hiding.

The definition gives every algorithm `givenWord n = (1^n, 1^n, ε)`, so the bridges assume that the
experiments' parameter word is that word (`paramsWord (U n) (p n) = givenWord n`).
-/

namespace AdvancedEncryption.PE

open SigabaNeo SigabaNeo.DSL

/-! ### Words and outputs -/

theorem length_decodeTuple (n : ℕ) (w : List Bool) : (decodeTuple n w).length = n := by
  unfold decodeTuple
  split
  · rename_i h; exact (Classical.choose_spec h).1
  · exact List.length_replicate

/-- The outputs of an algorithm are as many words as its signature says. -/
theorem length_of_mem_run {Alg : Type} {sig : Alg → AlgSig} (impl : Impl sig) (a : Alg)
    (pw : List Bool) (xs : List (List Bool)) {o : List (List Bool)}
    (ho : o ∈ (impl.run a pw xs).support) : o.length = (sig a).outputs.length := by
  unfold Impl.run at ho
  obtain ⟨w, -, rfl⟩ := (PMF.mem_support_map_iff _ _ _).mp ho
  exact length_decodeTuple _ _

/-- Reading the only output word of a law of one-word outputs. -/
theorem map_getD_apply (μ : PMF (List (List Bool))) (h : ∀ o ∈ μ.support, o.length = 1)
    (w : List Bool) : (μ.map fun o => o.getD 0 []) w = μ [w] := by
  rw [PMF.map_apply, tsum_eq_single [w]]
  · simp
  · intro o ho
    by_cases hs : o ∈ μ.support
    · obtain ⟨v, rfl⟩ := List.length_eq_one_iff.mp (h o hs)
      have : v ≠ w := fun e => ho (by rw [e])
      simp [this.symm]
    · simp [(PMF.apply_eq_zero_iff μ o).mpr hs]

/-- The experiment's decoding is the definition's. -/
theorem decode_eq {α : Type} (e : α ↪ List Bool) (w : List Bool) :
    PE.decode e w = (@fromBits α ⟨e⟩ w) := by
  let _ : HasBits α := ⟨e⟩
  unfold PE.decode
  split
  · rename_i h
    exact (HasBits.fromBits_eq_some.mpr (Classical.choose_spec h)).symm
  · rename_i h
    cases hd : (fromBits w : Option α) with
    | none => rfl
    | some a => exact absurd ⟨a, HasBits.fromBits_eq_some.mp hd⟩ h

/-! ### Submissions from implementations -/

/-- The primitive's four machines of an implementation. -/
def toImpl (impl : Impl sig) : Impl PredicateEncryption.sig where
  machine
    | .setup => impl.machine .setup
    | .enc => impl.machine .enc
    | .keyGen => impl.machine .keyGen
    | .dec => impl.machine .dec
  deterministic a h := by
    cases a
    · cases h
    · cases h
    · cases h
    · exact impl.deterministic .dec rfl

@[simp] theorem run_toImpl_setup (impl : Impl sig) (pw : Bits) (xs : List Bits) :
    (toImpl impl).run .setup pw xs = impl.run .setup pw xs := rfl
@[simp] theorem run_toImpl_enc (impl : Impl sig) (pw : Bits) (xs : List Bits) :
    (toImpl impl).run .enc pw xs = impl.run .enc pw xs := rfl
@[simp] theorem run_toImpl_keyGen (impl : Impl sig) (pw : Bits) (xs : List Bits) :
    (toImpl impl).run .keyGen pw xs = impl.run .keyGen pw xs := rfl
@[simp] theorem run_toImpl_dec (impl : Impl sig) (pw : Bits) (xs : List Bits) :
    (toImpl impl).run .dec pw xs = impl.run .dec pw xs := rfl

/-- The word the definition gives every algorithm at `n`: `(1^n, 1^n, ε)`. -/
def givenWord (n : ℕ) : Bits := encodeTuple [bits (unary n), bits (unary n), bits ([] : Bits)]

/-- Predicate encryption over the experiments' universes and the problem's predicate class. -/
noncomputable abbrev primitiveWith (U : ℕ → Universe) (P : (n : ℕ) → FunctionClass (U n).Attr Bool)
    (tc th : Growth) : Primitive :=
  PredicateEncryption (fun n => (U n).Attr) (fun n => (U n).Msg) P tc th []

end AdvancedEncryption.PE

namespace AdvancedEncryption.PE
open SigabaNeo SigabaNeo.DSL

/-- A law of one-word outputs, read as its word. -/
theorem bind_one {γ : Type} (μ : PMF (List (List Bool))) (h : ∀ o ∈ μ.support, o.length = 1)
    (f : List (List Bool) → PMF γ) (g : List Bool → PMF γ) (hfg : ∀ w, f [w] = g w) :
    μ.bind f = (μ.map fun o => o.getD 0 []).bind g := by
  rw [PMF.bind_map]
  apply PMF.bind_congr_support
  intro o ho
  obtain ⟨w, rfl⟩ := List.length_eq_one_iff.mp (h o ho)
  exact hfg w

/-- A law of two-word outputs, read as its pair of words. -/
theorem bind_two {γ : Type} (μ : PMF (List (List Bool))) (h : ∀ o ∈ μ.support, o.length = 2)
    (f : List (List Bool) → PMF γ) (g : List Bool × List Bool → PMF γ)
    (hfg : ∀ a b, f [a, b] = g (a, b)) :
    μ.bind f = (μ.map fun o => (o.getD 0 [], o.getD 1 [])).bind g := by
  rw [PMF.bind_map]
  apply PMF.bind_congr_support
  intro o ho
  match o, h o ho with
  | [a, b], _ => exact hfg a b

variable {U : Universe} {p : Params} (impl : Impl sig)

theorem run_len (a : Alg) (xs : List (List Bool)) :
    ∀ o ∈ (impl.run a (paramsWord U p) xs).support, o.length = (sig a).outputs.length :=
  fun _ ho => length_of_mem_run impl _ _ _ ho

end AdvancedEncryption.PE

namespace AdvancedEncryption.PE
open SigabaNeo SigabaNeo.DSL

theorem bind_one' {γ : Type} (μ : PMF (List (List Bool))) (h : ∀ o ∈ μ.support, o.length = 1)
    (f : List (List Bool) → PMF γ) :
    μ.bind f = (μ.map fun o => o.getD 0 []).bind fun w => f [w] :=
  bind_one μ h f _ fun _ => rfl

theorem bind_two' {γ : Type} (μ : PMF (List (List Bool))) (h : ∀ o ∈ μ.support, o.length = 2)
    (f : List (List Bool) → PMF γ) :
    μ.bind f = (μ.map fun o => (o.getD 0 [], o.getD 1 [])).bind fun ab => f [ab.1, ab.2] :=
  bind_two μ h f _ fun _ _ => rfl

theorem prob_eq_map {β : Type} (ν : PMF β) (E : β → Bool) : prob ν E = ((ν.map E) true).toReal := by
  unfold prob
  rw [← PMF.toOuterMeasure_apply_singleton, PMF.toOuterMeasure_map_apply]
  rfl

theorem map_ne_true {β : Type} [DecidableEq β] (ν : PMF β) (e : β) :
    ((ν.map fun w => decide (w ≠ e)) true).toReal = 1 - (ν e).toReal := by
  have hf : (ν.map fun w => decide (w ≠ e)) false = ν e := by
    rw [PMF.map_apply, tsum_eq_single e]
    · simp
    · intro w hw; simp [hw]
  have hs := PMF.tsum_coe (ν.map fun w => decide (w ≠ e))
  rw [tsum_bool, hf] at hs
  have h1 : (ν.map fun w => decide (w ≠ e)) true = 1 - ν e := by
    rw [← hs, ENNReal.add_sub_cancel_left (PMF.apply_ne_top _ _)]
  rw [h1, ENNReal.toReal_sub_of_le (PMF.coe_le_one _ _) ENNReal.one_ne_top, ENNReal.toReal_one]

/-- The correctness game after the inputs and the `require`, the algorithms given the word `w`. -/
noncomputable def corrTail (w : Bits) (U : Universe) (impl : Impl sig) (x : U.Attr)
    (C : List Bool) (μ : U.Msg) : Prog Bool :=
  Drawable.prog (AlgCall.ofImpl (β := List Bool × List Bool) (toImpl impl) .setup w [])
    fun keys => Drawable.prog (AlgCall.ofImpl (β := List Bool) (toImpl impl) .keyGen w
      [bits keys.2, bits C])
    fun sk => Drawable.prog (AlgCall.ofImpl (β := List Bool) (toImpl impl) .enc w
      [bits keys.1, bits x, bits μ])
    fun ct => Drawable.prog (AlgCall.ofImpl (β := U.Msg) (toImpl impl) .dec w
      [bits sk, bits C, bits ct])
    fun μ' => Prog.ret (μ' ≠ μ)

theorem corrTail_event (U : Universe) (p : Params) (impl : Impl sig) (x : U.Attr)
    (C : List Bool) (μ : U.Msg) (c : Ctx) (hc : c.faulted = false) :
    prob (Prog.drain (corrTail (paramsWord U p) U impl x C μ) [] c)
      (fun e => Result.event ⟨[], e.1, e.2⟩) =
      1 - (decryptLaw U p impl x C μ (U.encMsg μ)).toReal := by
  have hl := run_len (U := U) (p := p) impl
  rw [prob_eq_map, ← map_ne_true]
  congr 2
  unfold corrTail decryptLaw PE.setup PE.keyGen PE.enc PE.dec
  simp only [Prog.drain_drawable_call, AlgCall.ofImpl, PMF.map_bind, run_toImpl_setup,
    run_toImpl_keyGen, run_toImpl_enc, run_toImpl_dec]
  rw [bind_two' _ (hl .setup [])]
  simp only [Cslib.Probability.PMF.monad_bind_eq_bind, PMF.map_bind]
  refine congrArg _ (funext fun ab => ?_)
  simp only [Outs.decodeOuts, Prog.fromBits_word, Option.bind_some, Option.map_some,
    Prog.drain_drawable_call, Prog.bits_word]
  rw [bind_one' _ (hl .keyGen _), PMF.map_bind]
  refine congrArg _ (funext fun sk => ?_)
  simp only [Prog.drain_drawable_call]
  rw [bind_one' _ (hl .enc _), PMF.map_bind]
  refine congrArg _ (funext fun ct => ?_)
  simp only [Prog.decodeOuts_single, Prog.fromBits_word, Prog.drain_drawable_call]
  rw [PMF.map_comp, PMF.map_bind, ← PMF.bind_pure_comp]
  apply PMF.bind_congr_support
  intro o ho
  obtain ⟨w, rfl⟩ := List.length_eq_one_iff.mp ((hl .dec _ o ho).trans rfl)
  simp only [Function.comp_apply, Prog.decodeOuts_single, List.getD_cons_zero]
  cases hd : (fromBits w : Option U.Msg) with
  | none =>
    have hw : w ≠ U.encMsg μ := fun e => by
      rw [e] at hd; exact absurd ((HasBits.fromBits_bits (α := U.Msg) μ).symm.trans hd) (by simp)
    simp [Result.event, hw, Prog.drain, PMF.pure_map]
  | some μ' =>
    have hw : U.encMsg μ' = w := HasBits.fromBits_eq_some.mp hd
    subst hw
    simp only [Result.event, Prog.drain_ret, PMF.pure_map, hc, Bool.false_or]
    congr 1
    by_cases h : μ' = μ
    · subst h; simp
    · simp [h, U.encMsg.injective.ne h]

/-- `2^{-m}` is below `1 / t` for `t = 2^κ`, at every `n ≤ m`, with any slack. -/
theorem le_inv_linearExponent {n m : ℕ} (h : n ≤ m) {ε : ℝ} (hε : 0 < ε) :
    (2 : ℝ) ^ (-(m : ℤ)) ≤ 1 / Growth.linearExponent.bound (-ε) n := by
  simp only [Growth.bound, Growth.scale, Growth.linearExponent, Rat.cast_one, Rat.cast_zero,
    Real.rpow_one, Real.rpow_zero, mul_one, zpow_neg, zpow_natCast, one_div]
  refine inv_anti₀ (by positivity) ?_
  rw [← Real.rpow_natCast]
  refine Real.rpow_le_rpow_of_exponent_le (by norm_num) ?_
  have : (n : ℝ) ≤ m := by exact_mod_cast h
  nlinarith [(n.cast_nonneg : (0 : ℝ) ≤ n)]

/-- **Correctness** of a submission with the predicates `P`, at `t = 2^κ`, from correctness of the
experiment with at least `κ` bits, when the bits of every description authorized for `x` are. -/
theorem correctness_of_correct (U : ℕ → Universe)
    (P : (n : ℕ) → FunctionClass (U n).Attr Bool)
    (p : ℕ → Params) (th : Growth) (I : ℕ → Impl sig)
    (hw : ∀ n, paramsWord (U n) (p n) = givenWord n) (hbits : ∀ n, n ≤ (p n).corrBits)
    (hP : ∀ n (C : (P n).Desc) (x : (U n).Attr), (P n).eval C x = true →
      Authorized (p n) (I n) (bits C) x)
    (h : ∀ n, Correct (U n) (p n) (I n)) (J : ℕ → OracleImpl Oracle.none.ops) :
    (primitiveWith U P Growth.linearExponent th).prop .correctness Oracle.none
      (fun n => toImpl (I n)) J := by
  show PrLeInv _ _ _ _ _
  refine PrLeInv.of_prLe (δ := fun n => (2 : ℝ) ^ (-((p n).corrBits : ℤ))) (fun n => ?_)
    fun ε hε => Filter.Eventually.of_forall fun n => le_inv_linearExponent (hbits n) hε
  show PrLe _ (Prog.recv fun v : (U n).Attr × (P n).Desc × (U n).Msg =>
      Prog.require ((P n).eval v.2.1 v.1 = true)
        (corrTail (givenWord n) (U n) (I n) v.1 (bits v.2.1) v.2.2)) (givenWord n) _ _
  rw [← hw n]
  refine PrLe.of_forall_inputs (fun _ => Prog.closed_require _ (Prog.closed_drawable_call _ fun _ =>
    Prog.closed_drawable_call _ fun _ => Prog.closed_drawable_call _ fun _ =>
    Prog.closed_drawable_call _ fun _ => Prog.closed_ret _)) rfl (by positivity) ?_
  rintro ⟨x, C, μ⟩ hadm
  dsimp only at hadm ⊢
  rw [Prog.drain_require] at hadm ⊢
  split_ifs at hadm ⊢ with hA
  swap
  · exfalso
    simpa [Ctx.violate] using hadm _ (PMF.mem_support_pure_iff _ _ |>.mpr rfl)
  have hA' : Authorized (p n) (I n) (bits C) x := hP n C x hA
  refine (corrTail_event (U n) (p n) (I n) x (bits C) μ _ rfl).trans_le ?_
  have := h n x (bits C) hA' μ
  rw [zpow_neg, zpow_natCast]
  linarith

end AdvancedEncryption.PE
