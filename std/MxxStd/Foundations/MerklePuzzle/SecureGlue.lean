import MxxStd.Foundations.MerklePuzzle.Interface
import MxxStd.Foundations.MerklePuzzle.MachineSpec
import MxxStd.Foundations.MerklePuzzle.Lazy
import Mathlib.Data.Nat.Size

/-! # The lazy security target from the machine laws

`secureTarget_of_hasLaws`: an implementation whose machines have the target laws of
`MachineSpec` meets `Interface.SecureTarget`.

**Proof.**
1. *Laws* (`recovery_run`): from `N₀` on, the run of `recoveryProg` is that of `Qp κ (samplePoints κ)`,
   the honest protocol written with the target programs.
2. *Points* (`lose_ge`, `samplePoints_ge`): each point drawn by rejection sampling has mass at
   least `(1 - 2⁻ᵏ)/(κ² + 1)`, so replacing both point vectors by uniform ones lowers the
   probability of losing by at most a factor `c = (1 - 2⁻ᵏ)^(2κ) ≥ 1 - 2κ 2⁻ᵏ`.
3. *Lazy history* (`win_hist_cache`): the lazily sampled `lazyImpl`, keyed by the history, is the
   fully lazy oracle of `Lazy.lean` on the cache the history stands for.
4. *Search program* (`qp_qHash`, `qHash_search`): with uniform points the run is `searchProg` of
   `Lazy.lean` for the finisher `recFinish` (transcript `(m₁, m₂)`, solution Bob's key), whose
   solutions all decode to a hidden point (`recHidden`). The adversary, a `Machine 3` whose
   channel `0` carries its guess, becomes a randomized program over `Hash` alone: on fixed coins a
   query tree (`route3`) with at most `A.time` queries.
5. `search_prog_bound` (added to `Lazy.lean`) bounds the success probability by
   `2 (A.time + 1)/(κ² + 1)` (`gain_bound` adds `2κ 2⁻ᵏ` for the points), and `A.time ≤ A.cost`
   gives `κ^(2-ε)` per unit success (`secureTarget_of_hasLaws`). Query charges are not needed.
-/

namespace SigabaNeo.MerklePuzzle.SecureGlue

open Cslib SigabaNeo SigabaNeo.DSL SigabaNeo.Foundations
open SigabaNeo.MerklePuzzle.Interface (ImplFam progProb roExt lazyImpl recoveryProg algProg
  pubQuery SecureTarget advRoute O kappaSq OProg)
open SigabaNeo.MerklePuzzle.MachineSpec (HasLaws Realizes alice₁ bob N₀ samplePoints samplePoint
  msg₁ state msg₂ bobOut Prog2 width firstValid)

/-! ### Running programs -/

section Run

variable {σ : Type} (o : Fin 2 × List Bool → StateT σ PMF (List Bool))

theorem run_bind_congr {α β : Type} {p q : Prog2 α} {k k' : α → Prog2 β}
    (hp : ProbOracleComp.runWith o p = ProbOracleComp.runWith o q)
    (hk : ∀ a, ProbOracleComp.runWith o (k a) = ProbOracleComp.runWith o (k' a)) :
    ProbOracleComp.runWith o (p >>= k) = ProbOracleComp.runWith o (q >>= k') := by
  funext s
  simp only [ProbOracleComp.runWith_bind, hp]
  exact congrArg _ (funext fun x => congrFun (hk x.1) x.2)

theorem run_of_realizes {M : Machine 2} {x : List Bool} {P : Prog2 (List Bool)}
    (h : Realizes M x P) :
    ProbOracleComp.runWith o (M.machine.runOracle M.time x) = ProbOracleComp.runWith o P :=
  funext fun s => h σ o s

end Run

theorem decode2 (u v : List Bool) : decodeTuple 2 (encodeTuple [u, v]) = [u, v] :=
  decodeTuple_encodeTuple [u, v]

/-- The adversary of `KeyRecovery`. -/
abbrev Adv := Machine (1 + O.ops + 0)

/-- The adversary's part of `recoveryProg`: its run, the guess routed by `advRoute`. -/
noncomputable def advPart (A : Adv) (x : Bits) : Prog2 (Bits × Option Bits) :=
  (OracleComp.interpret
    (OracleComp.sumHandler (fun n => StateT.lift (ProbOracleComp.sample (ProbComp.unifFin n)))
      advRoute) (A.machine.runOracle A.time x)).run none

/-- `KeyRecovery` with the target programs, the points drawn from `D`. -/
noncomputable def Qp (κ : ℕ) (D : ProbComp (Points κ)) (A : Adv) : Prog2 Bool := do
  let xs ← ProbOracleComp.sample D
  let a ← MachineSpec.tags xs
  let ys ← ProbOracleComp.sample D
  let b ← MachineSpec.tags ys
  let r := firstMatch a b
  let res ← advPart A (Prog.instanceWord [MachineSpec.pw κ, bits (msg₁ a, msg₂ r)])
  pure (decide (res.2.getD res.1 = bobOut ys r))

/-- `recoveryProg` over the channels `Fin 2`. -/
noncomputable def recovery2 (impl : ℕ → Impl KeyAgreement.sig 2) (A : Adv) (κ : ℕ) :
    Prog2 Bool := do
  let o₁ := decodeTuple 2 (← ((impl κ).machine .Alice₁).machine.runOracle
    ((impl κ).machine .Alice₁).time (encodeTuple [MachineSpec.pw κ]))
  let o₂ := decodeTuple 2 (← ((impl κ).machine .Bob).machine.runOracle
    ((impl κ).machine .Bob).time (encodeTuple [MachineSpec.pw κ, o₁.getD 0 []]))
  let x := Prog.instanceWord [MachineSpec.pw κ, bits (o₁.getD 0 [], o₂.getD 0 [])]
  let r ← advPart A x
  pure (decide (r.2.getD r.1 = o₂.getD 1 []))

theorem recoveryProg_eq (impl : ImplFam) (A : Adv) (κ : ℕ) :
    recoveryProg impl A κ = recovery2 impl A κ := rfl

/-- **Step 1.** From `N₀` on, `recoveryProg` runs as `Qp κ (samplePoints κ)`. -/
theorem recovery_run (impl : ImplFam) (hL : HasLaws impl) (κ : ℕ) (hκ : ¬ κ < N₀) (A : Adv)
    {σ : Type} (o : Fin 2 × List Bool → StateT σ PMF (List Bool)) :
    ProbOracleComp.runWith o (recoveryProg impl A κ) =
      ProbOracleComp.runWith o (Qp κ (samplePoints κ) A) := by
  obtain ⟨h1, h2, -⟩ := hL
  rw [recoveryProg_eq]
  unfold recovery2
  refine (run_bind_congr o (run_of_realizes o (h1 κ)) fun w => rfl).trans ?_
  simp only [alice₁, hκ, ↓reduceIte, bind_assoc, pure_bind, decode2, List.getD_cons_zero]
  unfold Qp
  refine run_bind_congr o rfl fun xs => MachineSpec.run_bind_congr_on o
    (fun a : Fin κ → List Bool => ∀ i, (a i).length ≤ quadraticTagLen κ)
    (MachineSpec.run_tags_short o xs) fun a ha => ?_
  have hb := h2 κ a ha
  simp only [hκ, ↓reduceIte] at hb
  refine (run_bind_congr o (run_of_realizes o hb) fun w => rfl).trans ?_
  simp only [bob, hκ, ↓reduceIte, bind_assoc, pure_bind, decode2, List.getD_cons_zero,
    List.getD_cons_succ]

/-! ### Step 2: rejection-sampled points -/

section Points

open scoped ENNReal

theorem firstValid_cons (n v : ℕ) (vs : List ℕ) :
    firstValid n (v :: vs) = if h : v < n ^ 2 + 1 then ⟨v, h⟩ else firstValid n vs := by
  by_cases h : v < n ^ 2 + 1
  · have h' : v ≤ n ^ 2 := by omega
    simp [firstValid, h']
  · simp only [firstValid, List.find?_cons, h, decide_false, dite_false]

/-- The law of the first valid attempt among `m`. -/
noncomputable def attempts (n m : ℕ) : PMF (Point n) :=
  ProbComp.eval ((fun vs : List (Fin (2 ^ width n)) => firstValid n (vs.map Fin.val)) <$>
    OracleComp.replicate m (ProbComp.uniform (Fin (2 ^ width n))))

theorem samplePoint_eval (n : ℕ) : ProbComp.eval (samplePoint n) = attempts n n := rfl

theorem attempts_succ_eq (n m : ℕ) :
    attempts n (m + 1) = (Probability.PMF.uniformOfFintype (Fin (2 ^ width n))).bind fun v =>
      if h : v.val < n ^ 2 + 1 then PMF.pure ⟨v.val, h⟩ else attempts n m := by
  simp only [attempts, OracleComp.replicate_succ, ProbComp.eval_map, ProbComp.eval_bind,
    ProbComp.eval_uniform, PMF.map_bind, PMF.map_comp, Function.comp_def, List.map_cons,
    firstValid_cons]
  refine congrArg _ (funext fun v => ?_)
  split_ifs with h
  · exact PMF.map_const _ _
  · rfl

theorem le_width (n : ℕ) : n ^ 2 + 1 ≤ 2 ^ width n := Nat.lt_size_self _

theorem width_le (n : ℕ) : 2 ^ width n ≤ 2 * (n ^ 2 + 1) := by
  unfold width
  rcases Nat.eq_zero_or_pos (Nat.size (n ^ 2)) with h | h
  · rw [h]; omega
  · have : ¬ n ^ 2 < 2 ^ (Nat.size (n ^ 2) - 1) := by
      intro hlt
      have := Nat.size_le.mpr hlt
      omega
    have e : 2 ^ Nat.size (n ^ 2) = 2 * 2 ^ (Nat.size (n ^ 2) - 1) := by
      rw [← pow_succ']; congr 1; omega
    omega

theorem attempts_succ_apply (n m : ℕ) (x : Point n) :
    attempts n (m + 1) x = ((2 ^ width n : ℕ) : ℝ≥0∞)⁻¹ *
      (1 + ((2 ^ width n - (n ^ 2 + 1) : ℕ) : ℝ≥0∞) * attempts n m x) := by
  classical
  rw [attempts_succ_eq, PMF.bind_apply, tsum_fintype]
  simp only [Probability.PMF.uniformOfFintype_apply, Fintype.card_fin]
  rw [← Finset.mul_sum]
  congr 1
  have hx : x.val < 2 ^ width n := lt_of_lt_of_le x.isLt (le_width n)
  have hg (v : Fin (2 ^ width n)) :
      (if h : v.val < n ^ 2 + 1 then PMF.pure (⟨v.val, h⟩ : Point n) else attempts n m) x =
        (if v = ⟨x.val, hx⟩ then 1 else 0) + (if n ^ 2 + 1 ≤ v.val then attempts n m x else 0) := by
    by_cases hv : v.val < n ^ 2 + 1
    · have hn : ¬ n ^ 2 + 1 ≤ v.val := by omega
      simp only [hv, dite_true, PMF.pure_apply, hn, ite_false, add_zero]
      congr 1
      apply propext
      constructor
      · intro h; subst h; rfl
      · intro h; apply Fin.ext; simp [h]
    · have hn : n ^ 2 + 1 ≤ v.val := by omega
      have hne : v ≠ ⟨x.val, hx⟩ := fun h => hv (h ▸ x.isLt)
      simp [hv, hn, hne]
  simp only [hg, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
  rw [← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul]
  congr 2
  have h := Finset.card_filter_add_card_filter_not (s := Finset.univ)
    (p := fun i : Fin (2 ^ width n) => i.val < n ^ 2 + 1)
  simp only [Fin.card_filter_val_lt, Finset.card_univ, Fintype.card_fin,
    Nat.min_eq_right (le_width n), not_lt] at h
  norm_cast
  omega

theorem attempts_ge (n m : ℕ) (x : Point n) :
    (1 - (1 / 2 : ℝ) ^ m) / (n ^ 2 + 1) ≤ (attempts n m x).toReal := by
  induction m with
  | zero => simp
  | succ m ih =>
    rw [attempts_succ_apply]
    have hM : (0 : ℝ) < (2 ^ width n : ℕ) := by positivity
    have hle := le_width n
    have hle2 := width_le n
    rw [ENNReal.toReal_mul, ENNReal.toReal_inv, ENNReal.toReal_natCast,
      ENNReal.toReal_add ENNReal.one_ne_top (ENNReal.mul_ne_top (ENNReal.natCast_ne_top _)
        (PMF.apply_ne_top _ _)), ENNReal.toReal_mul, ENNReal.toReal_natCast, ENNReal.toReal_one,
      Nat.cast_sub hle]
    set M : ℝ := ((2 ^ width n : ℕ) : ℝ)
    set a := (attempts n m x).toReal
    have hMN : M ≤ 2 * ((n : ℝ) ^ 2 + 1) := by
      have : ((2 ^ width n : ℕ) : ℝ) ≤ ((2 * (n ^ 2 + 1) : ℕ) : ℝ) := by exact_mod_cast hle2
      simpa [M] using this
    have hNM : (n : ℝ) ^ 2 + 1 ≤ M := by
      have : (((n ^ 2 + 1 : ℕ)) : ℝ) ≤ ((2 ^ width n : ℕ) : ℝ) := by exact_mod_cast hle
      simpa [M] using this
    have hN : (0 : ℝ) < (n : ℝ) ^ 2 + 1 := by positivity
    have hh : (0 : ℝ) ≤ (1 / 2) ^ m := by positivity
    have ih' : 1 - (1 / 2 : ℝ) ^ m ≤ a * ((n : ℝ) ^ 2 + 1) := (div_le_iff₀ hN).mp ih
    rw [div_le_iff₀ hN, ← div_eq_inv_mul, div_mul_eq_mul_div, le_div_iff₀ hM]
    push_cast
    have hdiff : 0 ≤ M - ((n : ℝ) ^ 2 + 1) := by linarith
    have key : (M - ((n : ℝ) ^ 2 + 1)) * (1 - (1 / 2) ^ m) ≤
        (M - ((n : ℝ) ^ 2 + 1)) * (a * ((n : ℝ) ^ 2 + 1)) :=
      mul_le_mul_of_nonneg_left ih' hdiff
    have hp : (1 / 2 : ℝ) ^ (m + 1) = (1 / 2) ^ m / 2 := by rw [pow_succ]; ring
    rw [hp]
    nlinarith

end Points

/-! ### Step 3: the lazy history as a cache -/

section Cache

variable (κ : ℕ)

/-- The tag a word stands for (its first bits). -/
def toTag (l : List Bool) : Tag κ := fun i => l.getD i false

theorem toTag_ofFn (t : Tag κ) : toTag κ (List.ofFn t) = t := by
  funext i
  simp only [toTag]
  rw [List.getD_eq_getElem _ _ (by rw [List.length_ofFn]; exact i.isLt), List.getElem_ofFn]

theorem ofFn_toTag {l : List Bool} (hl : l.length = quadraticTagLen κ) :
    List.ofFn (toTag κ l) = l := by
  apply List.ext_getElem (by simp [hl, quadraticTagLen])
  intro i h₁ h₂
  rw [List.getElem_ofFn]
  simp only [toTag]
  rw [List.getD_eq_getElem _ _ h₂]

/-- The history of a log of `Hash` queries. -/
def histOf (lg : List (Bits × Bits)) : List ExtEntry := lg.map fun e => (0, e.1, e.2)

/-- The cache a history stands for. -/
def cacheOf (hist : List ExtEntry) : Cache κ :=
  fun w => ((hist.map fun e => (e.2.1, e.2.2)).lookup w).map (toTag κ)

theorem cacheOf_histOf (lg : List (Bits × Bits)) (w : Bits) :
    cacheOf κ (histOf lg) w = (lg.lookup w).map (toTag κ) := by
  have : ((histOf lg).map fun e => (e.2.1, e.2.2)) = lg := by
    induction lg with
    | nil => rfl
    | cons e lg ih => simp [histOf]
  simp [cacheOf, this]

/-- Every history the lazy oracle reaches: `Hash` entries with `ℓ κ`-bit answers. -/
def HistInv (hist : List ExtEntry) : Prop :=
  ∃ lg : List (Bits × Bits), hist = histOf lg ∧ ∀ e ∈ lg, e.2.length = quadraticTagLen κ

/-- The handler over the cache: `Hash` is the fully lazy oracle, `Program` answers `[]`. -/
noncomputable def cacheHandle (q : Fin 2 × Bits) : StateT (Cache κ) PMF Bits := fun C =>
  if q.1 = 0 then fullHandle κ (0, q.2) C else PMF.pure ([], C)

theorem cacheHandle_ne (q : Fin 2 × Bits) (h : q.1.val ≠ 0) (C : Cache κ) :
    cacheHandle κ q C = PMF.pure ([], C) := by
  simp [cacheHandle, Fin.ext_iff, h]

theorem lookup_append {β : Type} (l₁ l₂ : List (Bits × β)) (y : Bits) :
    (l₁ ++ l₂).lookup y = (l₁.lookup y).or (l₂.lookup y) := by
  induction l₁ with
  | nil => rfl
  | cons e l ih =>
    by_cases h : y = e.1
    · subst h; simp [List.lookup]
    · have he : (y == e.1) = false := by simpa using h
      simp [List.lookup, he, ih]

theorem lookup_single {β : Type} (x y : Bits) (b : β) :
    [(x, b)].lookup y = if y = x then some b else none := by
  by_cases h : y = x
  · subst h; simp [List.lookup]
  · have he : (y == x) = false := by simpa using h
    simp [List.lookup, he, h]

theorem mem_of_lookup {β : Type} {l : List (Bits × β)} {x : Bits} {b : β}
    (h : l.lookup x = some b) : (x, b) ∈ l := by
  induction l with
  | nil => simp [List.lookup] at h
  | cons e l ih =>
    by_cases hx : x = e.1
    · subst hx
      simp only [List.lookup, beq_self_eq_true] at h
      cases h
      exact List.mem_cons_self
    · have he : (x == e.1) = false := by simpa using hx
      simp only [List.lookup, he] at h
      exact List.mem_cons_of_mem _ (ih h)

theorem pubQuery_hash (lg : List (Bits × Bits)) (x : Bits) (h0 : 0 < O.ops) :
    pubQuery (roExt (lazyImpl quadraticTagLen κ)) ((⟨0, h0⟩ : Fin O.ops), x) (histOf lg) =
      (match lg.lookup x with
        | some a => PMF.pure a
        | none => (uniform (BitVec (quadraticTagLen κ))).map bits).map
        fun a => (a, histOf (lg ++ [(x, a)])) := by
  have hf : (List.map (fun e => e.2) (List.filter (fun e => decide (e.1 = (0 : Fin 2)))
      (List.map (Prod.mk (0 : Fin 2)) lg))) = lg := by
    induction lg with
    | nil => rfl
    | cons e lg ih => simpa using ih
  simp [pubQuery, Ext.query, roExt, Ext.ofImpl, lazyImpl, hf, histOf]
  rfl

theorem pubQuery_program (hist : List ExtEntry) (x : Bits) (h1 : 1 < O.ops) :
    pubQuery (roExt (lazyImpl quadraticTagLen κ)) ((⟨1, h1⟩ : Fin O.ops), x) hist =
      PMF.pure ([], hist) := by
  simp [pubQuery, Ext.query, roExt, Ext.ofImpl]

theorem uniform_bits_map {γ : Type} (g : Tag κ → γ) :
    (uniform (BitVec (quadraticTagLen κ))).map (fun v => g (toTag κ (bits v))) =
      (Probability.PMF.uniformOfFintype (Tag κ)).map g := by
  let e : BitVec (quadraticTagLen κ) → Tag κ := fun v i => v.getLsbD i
  have hb (v : BitVec (quadraticTagLen κ)) : bits v = List.ofFn (e v) := rfl
  have he : Function.Bijective e := by
    rw [Fintype.bijective_iff_injective_and_card]
    refine ⟨fun v v' h => HasBits.bits_injective (by rw [hb, hb, h]), ?_⟩
    show Fintype.card (BitVec (quadraticTagLen κ)) = Fintype.card (Fin (quadraticTagLen κ) → Bool)
    rw [Fintype.card_congr (⟨BitVec.toFin, BitVec.ofFin, fun _ => rfl, fun _ => rfl⟩ :
      BitVec (quadraticTagLen κ) ≃ Fin (2 ^ quadraticTagLen κ)), Fintype.card_fin,
      Fintype.card_fun, Fintype.card_bool, Fintype.card_fin]
  have hmap : (uniform (BitVec (quadraticTagLen κ))).map e =
      Probability.PMF.uniformOfFintype (Tag κ) :=
    Probability.PMF.uniformOfFintype_map_equiv (Equiv.ofBijective e he)
  simp only [hb, toTag_ofFn]
  rw [← hmap, PMF.map_comp]
  rfl

theorem histOf_append (lg : List (Bits × Bits)) (x a : Bits) :
    histOf (lg ++ [(x, a)]) = histOf lg ++ [(0, x, a)] := by
  simp [histOf]

theorem length_bits_bitVec (v : BitVec (quadraticTagLen κ)) :
    (bits v).length = quadraticTagLen κ := by
  show (List.ofFn fun i : Fin (quadraticTagLen κ) => v.getLsbD i).length = _
  simp

/-- The lazy history as a cache: one step. -/
theorem hist_step (q : Fin 2 × Bits) (hist : List ExtEntry) (hs : HistInv κ hist) :
    (pubQuery (roExt (lazyImpl quadraticTagLen κ)) q hist).map
        (fun x => (x.1, cacheOf κ x.2)) = cacheHandle κ q (cacheOf κ hist) := by
  obtain ⟨lg, rfl, hlen⟩ := hs
  obtain ⟨⟨i, hi⟩, x⟩ := q
  have h2 : O.ops = 2 := rfl
  by_cases h0 : i = 0
  · subst h0
    have hq := pubQuery_hash κ lg x (by decide)
    simp only [cacheHandle, Fin.zero_eta, ite_true]
    erw [hq]
    unfold fullHandle
    cases hx : lg.lookup x with
    | some a =>
      have hC : cacheOf κ (histOf lg) x = some (toTag κ a) := by rw [cacheOf_histOf, hx]; rfl
      rw [RandomOracle.answer_of_some _ _ _ _ hC]
      simp only [PMF.pure_map]
      have hl : a.length = quadraticTagLen κ := hlen _ (mem_of_lookup hx)
      have hc : cacheOf κ (histOf (lg ++ [(x, a)])) = cacheOf κ (histOf lg) := by
        funext w
        rw [cacheOf_histOf, cacheOf_histOf, lookup_append, lookup_single]
        by_cases hw : w = x
        · subst hw; simp [hx]
        · simp [hw]
      rw [hc, ofFn_toTag κ hl]
    | none =>
      have hC : cacheOf κ (histOf lg) x = none := by rw [cacheOf_histOf, hx]; rfl
      rw [RandomOracle.answer_of_none _ _ _ hC]
      simp only [PMF.map_comp, Function.comp_def]
      have hc (a : Bits) : cacheOf κ (histOf (lg ++ [(x, a)])) =
          Function.update (cacheOf κ (histOf lg)) x (some (toTag κ a)) := by
        funext w
        rw [cacheOf_histOf, lookup_append, lookup_single]
        by_cases hw : w = x
        · subst hw; simp [hx]
        · simp [hw, cacheOf_histOf]
      simp only [hc]
      have := uniform_bits_map κ (fun t => (List.ofFn t,
        Function.update (cacheOf κ (histOf lg)) x (some t)))
      rw [← this]
      congr 1
      funext v
      rw [ofFn_toTag κ (length_bits_bitVec κ v)]
  · obtain rfl : i = 1 := by omega
    have hq := pubQuery_program κ (histOf lg) x (by decide)
    erw [hq]
    simp [cacheHandle]

theorem hist_preserve (q : Fin 2 × Bits) (hist : List ExtEntry) (hs : HistInv κ hist)
    (a : Bits) (s' : List ExtEntry)
    (h : (a, s') ∈ (pubQuery (roExt (lazyImpl quadraticTagLen κ)) q hist).support) :
    HistInv κ s' := by
  obtain ⟨lg, rfl, hlen⟩ := hs
  obtain ⟨⟨i, hi⟩, x⟩ := q
  by_cases h0 : i = 0
  · subst h0
    have hq := pubQuery_hash κ lg x (by decide)
    erw [hq] at h
    rw [PMF.mem_support_map_iff] at h
    obtain ⟨b, hb, he⟩ := h
    simp only [Prod.mk.injEq] at he
    obtain ⟨rfl, rfl⟩ := he
    refine ⟨lg ++ [(x, b)], rfl, fun e he => ?_⟩
    rcases List.mem_append.mp he with he | he
    · exact hlen e he
    · simp only [List.mem_singleton] at he
      subst he
      cases hx : lg.lookup x with
      | some c =>
        rw [hx] at hb
        simp only [PMF.support_pure, Set.mem_singleton_iff] at hb
        subst hb
        exact hlen _ (mem_of_lookup hx)
      | none =>
        rw [hx] at hb
        obtain ⟨v, -, rfl⟩ := (PMF.mem_support_map_iff _ _ _).mp hb
        exact length_bits_bitVec κ v
  · obtain rfl : i = 1 := by omega
    have hq := pubQuery_program κ (histOf lg) x (by decide)
    erw [hq] at h
    simp only [PMF.support_pure, Set.mem_singleton_iff, Prod.mk.injEq] at h
    obtain ⟨-, rfl⟩ := h
    exact ⟨lg, rfl, hlen⟩

end Cache

/-! ### Step 4a: the adversary over `Hash` alone -/

section Adversary

/-- A fixed-coin run of a `Machine 1` adversary over `Hash` alone. -/
abbrev Tree1 := OracleComp (fun _ : Fin 1 × List Bool => List Bool) (List Bool)

/-- A fixed-coin run of a `KeyRecovery` adversary. -/
abbrev Tree3 := OracleComp (fun _ : Fin (1 + O.ops + 0) × List Bool => List Bool) (List Bool)

/-- The run of a `KeyRecovery` adversary on fixed coins. -/
noncomputable def replay3 (A : Adv) (coins x : List Bool) : Tree3 :=
  A.machine.runCoins (fun op bits => OracleComp.query (op, bits)) coins x

/-- Route a fixed-coin run as `advRoute` does, its output the guess: the first message on
channel `0` (answered `encodeTuple []`, later ones `[]`), or its output if it sends none;
channel `1` is `Hash`, channel `2` (`Program`) is answered `[]`. -/
noncomputable def route3 : Option Bits → Tree3 → Tree1
  | st, .pure out => .pure (st.getD out)
  | st, .liftBind q next =>
    if q.1.val = 0 then
      match st with
      | none => route3 (some q.2) (next (encodeTuple []))
      | some g => route3 (some g) (next [])
    else if q.1.val = 1 then .liftBind (0, q.2) fun a => route3 st (next a)
    else route3 st (next [])

theorem route3_bounded {t : Tree3} {b : ℕ} (h : t.IsQueryBounded b) (st : Option Bits) :
    (route3 st t).IsQueryBounded b := by
  induction h generalizing st with
  | pure a n => exact .pure _ n
  | liftBind q cont n _ ih =>
    change (route3 st (.liftBind q cont)).IsQueryBounded (n + 1)
    unfold route3
    split_ifs with h0 h1
    · cases st with
      | none => exact (ih _ _).mono (by omega)
      | some g => exact (ih _ _).mono (by omega)
    · exact OracleComp.IsCostBounded.liftBind (0, q.2) _ n fun a => ih a st
    · exact (ih _ _).mono (by omega)

theorem replay3_bounded (A : Adv) (coins x : List Bool) :
    (replay3 A coins x).IsQueryBounded coins.length := by
  simpa only [replay3, Nat.mul_one] using A.machine.isCostBounded_runCoins
    (fun op bits => OracleComp.query (spec := fun _ : Fin (1 + O.ops + 0) × List Bool =>
      List Bool) (op, bits))
    1 (fun op bits => OracleComp.IsCostBounded.query (cost := fun _ => 1) (op, bits)) coins x

/-- `advRoute` with `Hash` as the only channel. -/
noncomputable def advRoute1 (q : Fin (1 + O.ops + 0) × Bits) :
    StateT (Option Bits) (OracleProgram 1) Bits := fun s =>
  if q.1.val = 0 then
    match s with
    | none => pure (encodeTuple [], some q.2)
    | some g => pure ([], some g)
  else if q.1.val = 1 then
    (fun a => (a, s)) <$> ProbOracleComp.query (spec := fun _ : Fin 1 × List Bool => List Bool)
      (0, q.2)
  else pure ([], s)

/-- The adversary as a program over `Hash`, returning its guess. -/
noncomputable def advProg (A : Adv) (x : Bits) : OracleProgram 1 (List Bool) :=
  (fun r => r.2.getD r.1) <$> (OracleComp.interpret
    (OracleComp.sumHandler (fun n => StateT.lift (ProbOracleComp.sample (ProbComp.unifFin n)))
      advRoute1) (A.machine.runOracle A.time x)).run none

/-- A machine's run averages its fixed-coin runs, against any stateful oracle. -/
theorem machine_coins {ops : ℕ} {τ : Type} (A : Machine ops)
    (J : Fin ops × List Bool → StateT τ PMF (List Bool)) (x : List Bool) (t : τ) :
    ProbOracleComp.runWith J (A.machine.runOracle A.time x) t =
      (BitString.uniformList A.time).bind fun coins =>
        (OracleComp.interpret J (A.machine.runCoins
          (fun op bits => OracleComp.query (spec := fun _ : Fin ops × List Bool => List Bool)
            (op, bits)) coins x)).run t := by
  let sumH := OracleComp.sumHandler (fun k => StateT.lift (ProbComp.unifOracle k)) J
  let coin : ProbOracleComp (fun _ : Fin ops × List Bool => List Bool) Bool :=
    ProbOracleComp.sample (ProbComp.uniform Bool)
  let query : Fin ops → List Bool → ProbOracleComp (fun _ : Fin ops × List Bool => List Bool)
      (List Bool) := fun op bits => ProbOracleComp.query (op, bits)
  have hc (s : τ) : (OracleComp.interpret sumH coin).run s =
      (Probability.PMF.uniformOfFintype Bool).map (fun bit => (bit, s)) := by
    rw [ProbOracleComp.run_interpret_sample, ProbComp.eval_uniform]
  have law := A.machine.run_interpret_runConfigFrom_eq_coins coin query sumH hc A.time
    (A.machine.initialConfig x) t
  have liftReplay coins : OracleComp.interpret (fun q => ProbOracleComp.query q)
      (A.machine.runCoins (fun op bits => OracleComp.query
        (spec := fun _ : Fin ops × List Bool => List Bool) (op, bits)) coins x) =
        A.machine.runCoins query coins x := by
    simp only [Turing.MultiTapePTM.interpret_runCoins, OracleComp.interpret_query, query]
  have fixed coins : (OracleComp.interpret sumH (A.machine.runCoins query coins x)).run t =
      (OracleComp.interpret J (A.machine.runCoins (fun op bits => OracleComp.query
        (spec := fun _ : Fin ops × List Bool => List Bool) (op, bits)) coins x)).run t := by
    rw [← liftReplay, OracleComp.interpret_interpret]
    simp only [sumH, ProbOracleComp.interpret_query]
  unfold ProbOracleComp.runWith OracleComp.runWith
  change (OracleComp.interpret sumH (A.machine.run coin query A.time x)).run t = _
  simp only [Turing.MultiTapePTM.run, Turing.MultiTapePTM.runFrom, OracleComp.run_interpret_map,
    law, PMF.monad_map_eq_map, PMF.map_bind]
  refine congrArg (PMF.bind _) (funext fun coins => ?_)
  rw [← fixed coins]
  simp only [Turing.MultiTapePTM.runCoins, Turing.MultiTapePTM.runFromCoins,
    OracleComp.run_interpret_map, PMF.monad_map_eq_map]

/-- The joint handler of `advRoute1` and an oracle. -/
noncomputable def joint {σ : Type} (oracle : Fin 1 × List Bool → StateT σ PMF (List Bool))
    (q : Fin (1 + O.ops + 0) × Bits) : StateT (Option Bits × σ) PMF Bits := fun st =>
  (ProbOracleComp.runWith oracle ((advRoute1 q).run st.1) st.2).map
    fun r => (r.1.1, r.1.2, r.2)

theorem route3_run {σ : Type} (oracle : Fin 1 × List Bool → StateT σ PMF (List Bool))
    (t : Tree3) (st : Option Bits) (s : σ) :
    ((OracleComp.interpret (joint oracle) t).run (st, s)).map
        (fun r => (r.2.1.getD r.1, r.2.2)) =
      (OracleComp.interpret oracle (route3 st t)).run s := by
  induction t generalizing st s with
  | pure a =>
    show PMF.map _ (PMF.pure (a, (st, s))) = PMF.pure (st.getD a, s)
    rw [PMF.pure_map]
  | liftBind q next ih =>
    change ((OracleComp.interpret (joint oracle) (OracleComp.query q >>= next)).run (st, s)).map _
      = (OracleComp.interpret oracle (route3 st (.liftBind q next))).run s
    rw [OracleComp.run_interpret_bind, OracleComp.run_interpret_query]
    unfold route3
    by_cases h0 : q.1.val = 0
    · cases st with
      | none =>
        simp only [h0, ite_true]
        rw [← ih]
        simp [joint, advRoute1, h0, StateT.run]
      | some g =>
        simp only [h0, ite_true]
        rw [← ih]
        simp [joint, advRoute1, h0, StateT.run]
    · by_cases h1 : q.1.val = 1
      · simp only [h1, one_ne_zero, ite_false, ite_true]
        change _ = (OracleComp.interpret oracle (OracleComp.query (0, q.2) >>= fun a =>
          route3 st (next a))).run s
        rw [OracleComp.run_interpret_bind, OracleComp.run_interpret_query]
        simp only [joint, advRoute1, h1, one_ne_zero, ite_false, ite_true, StateT.run,
          ProbOracleComp.runWith_map, ProbOracleComp.runWith_query]
        change PMF.map _ (PMF.bind _ _) = PMF.bind _ _
        rw [PMF.map_bind, PMF.bind_map, PMF.bind_map]
        refine congrArg _ (funext fun r => ?_)
        exact ih r.1 st r.2
      · simp only [h0, h1, ite_false]
        rw [← ih]
        simp [joint, advRoute1, h0, h1, StateT.run]

/-- The adversary program averages, over its coins, the routed fixed-coin runs. -/
theorem advProg_dec (A : Adv) (σ : Type) (oracle : Fin 1 × List Bool → StateT σ PMF (List Bool))
    (x : List Bool) (s : σ) :
    ProbOracleComp.runWith oracle (advProg A x) s =
      (BitString.uniformList A.time).bind fun c =>
        (OracleComp.interpret oracle (route3 none (replay3 A c x))).run s := by
  unfold advProg
  rw [ProbOracleComp.runWith_map, ProbOracleComp.runWith_run_interpret, machine_coins]
  simp only [PMF.map_bind, PMF.map_comp]
  refine congrArg _ (funext fun c => ?_)
  rw [← route3_run]
  rfl

end Adversary

/-! ### Step 4b: the search program -/

section Search

open private word decode decode_word labels labels_relabel relabel
  from MxxStd.Foundations.MerklePuzzle

/-- `KeyRecovery` as a finisher: the transcript `(m₁, m₂)` with the parameters' word, and Bob's
key as the solution. -/
noncomputable def recFinish (κ : ℕ) : Finisher κ := fun _xs ys a b =>
  (Prog.instanceWord [MachineSpec.pw κ, bits (msg₁ a, msg₂ (firstMatch a b))],
    {bobOut ys (firstMatch a b)})

/-- Bob's key decodes to a hidden point. -/
noncomputable def recHidden {κ : ℕ} (hκ : 0 < κ) : Hidden (recFinish κ) where
  key w := match firstMatch (labels w.1 w.2.1) (labels w.1 w.2.2) with
    | none => w.2.2 ⟨0, hκ⟩
    | some (_, j) => w.2.2 j
  key_relabel π w := by
    simp only [relabel, labels_relabel]
    split <;> rfl
  transcript_relabel π w := by
    simp only [instWith, recFinish, relabel, labels_relabel]
  decode_of_mem w out h := by
    simp only [instWith, recFinish, Set.mem_singleton_iff] at h
    subst h
    show decode κ (bobOut w.2.2 (firstMatch (labels w.1 w.2.1) (labels w.1 w.2.2))) = _
    rcases hm : firstMatch (labels w.1 w.2.1) (labels w.1 w.2.2) with _ | ⟨i, j⟩
    · simp only [bobOut, abortKey, hκ, dite_true]
      exact decode_word _
    · exact decode_word _

variable {Q Q' σ β : Type} {spec : Q → Type} {spec' : Q' → Type}

theorem run_bind_congr2 {α γ : Type} (o : (q : Q) → StateT σ PMF (spec q))
    (o' : (q : Q') → StateT σ PMF (spec' q)) {p : ProbOracleComp spec α}
    {p' : ProbOracleComp spec' α} {k : α → ProbOracleComp spec γ}
    {k' : α → ProbOracleComp spec' γ}
    (hp : ProbOracleComp.runWith o p = ProbOracleComp.runWith o' p')
    (hk : ∀ a, ProbOracleComp.runWith o (k a) = ProbOracleComp.runWith o' (k' a)) :
    ProbOracleComp.runWith o (p >>= k) = ProbOracleComp.runWith o' (p' >>= k') := by
  funext s
  simp only [ProbOracleComp.runWith_bind, hp]
  exact congrArg _ (funext fun x => congrFun (hk x.1) x.2)

theorem run_pi_congr (o : (q : Q) → StateT σ PMF (spec q))
    (o' : (q : Q') → StateT σ PMF (spec' q)) :
    ∀ {m : ℕ} (p : Fin m → ProbOracleComp spec β) (p' : Fin m → ProbOracleComp spec' β),
      (∀ i, ProbOracleComp.runWith o (p i) = ProbOracleComp.runWith o' (p' i)) →
      ProbOracleComp.runWith o (OracleComp.pi p) = ProbOracleComp.runWith o' (OracleComp.pi p')
  | 0, _, _, _ => by
    funext s
    simp only [OracleComp.pi_zero, ProbOracleComp.runWith_pure]
  | m + 1, p, p', h => by
    rw [OracleComp.pi_succ, OracleComp.pi_succ]
    refine run_bind_congr2 o o' (h 0) fun a => ?_
    funext s
    simp only [ProbOracleComp.runWith_map]
    rw [run_pi_congr o o' (fun i => p i.succ) (fun i => p' i.succ) (fun i => h i.succ)]

theorem run_tag (κ : ℕ) (x : Point κ) :
    ProbOracleComp.runWith (cacheHandle κ) (MachineSpec.tag κ x) =
      ProbOracleComp.runWith (fullHandle κ)
        (ProbOracleComp.query (spec := fun _ : Fin 1 × List Bool => List Bool) (0, word x)) := by
  funext C
  simp only [MachineSpec.tag, ProbOracleComp.runWith_map, ProbOracleComp.runWith_query,
    cacheHandle, ite_true]
  unfold fullHandle
  rw [PMF.map_comp]
  congr 1
  funext r
  simp only [Function.comp_apply, Prod.map_apply, id_eq]
  rw [List.take_of_length_le (by simp [quadraticTagLen])]

theorem run_tags (κ : ℕ) (xs : Points κ) :
    ProbOracleComp.runWith (cacheHandle κ) (MachineSpec.tags xs) =
      ProbOracleComp.runWith (fullHandle κ) (tags xs) :=
  run_pi_congr _ _ _ _ fun i => run_tag κ (xs i)

theorem run_adv (κ : ℕ) (A : Adv) (x : Bits) (g : Bits → Bool) :
    ProbOracleComp.runWith (cacheHandle κ)
        (advPart A x >>= fun res => pure (g (res.2.getD res.1))) =
      ProbOracleComp.runWith (fullHandle κ) (advProg A x >>= fun out => pure (g out)) := by
  funext C
  have hJ : (fun q (st : Option Bits × Cache κ) =>
      (ProbOracleComp.runWith (cacheHandle κ) ((advRoute q).run st.1) st.2).map
        fun r => (r.1.1, r.1.2, r.2)) = joint (fullHandle κ) := by
    funext q st
    unfold joint
    obtain ⟨⟨j, hj⟩, w⟩ := q
    obtain ⟨g', C'⟩ := st
    have hO0 : 0 < O.ops := by decide
    have hO1 : 1 < O.ops := by decide
    by_cases h0 : j = 0
    · subst h0
      cases g' <;>
      · simp only [advRoute, advRoute1, StateT.run, ite_true]
        erw [ProbOracleComp.runWith_pure]
    · by_cases h1 : j = 1
      · subst h1
        simp [advRoute, advRoute1, StateT.run, hO0]
        rfl
      · have h2 : j = 2 := by
          have : j < 3 := hj
          omega
        subst h2
        simp only [advRoute, advRoute1, StateT.run, hO1, dite_true, h0, h1, ite_false]
        erw [ProbOracleComp.runWith_map, ProbOracleComp.runWith_query,
          cacheHandle_ne κ _ (by simp)]
        simp
  have hL : ProbOracleComp.runWith (cacheHandle κ) (advPart A x) C =
      (ProbOracleComp.runWith (fun q (st : Option Bits × Cache κ) =>
        (ProbOracleComp.runWith (cacheHandle κ) ((advRoute q).run st.1) st.2).map
          fun r => (r.1.1, r.1.2, r.2)) (A.machine.runOracle A.time x) (none, C)).map
        fun r => ((r.1, r.2.1), r.2.2) :=
    ProbOracleComp.runWith_run_interpret advRoute (cacheHandle κ) _ none C
  have hR : ProbOracleComp.runWith (fullHandle κ) (advProg A x) C =
      ((ProbOracleComp.runWith (joint (fullHandle κ)) (A.machine.runOracle A.time x)
        (none, C)).map fun r => ((r.1, r.2.1), r.2.2)).map
          (Prod.map (fun r => r.2.getD r.1) id) := by
    unfold advProg
    rw [ProbOracleComp.runWith_map]
    congr 1
    exact ProbOracleComp.runWith_run_interpret advRoute1 (fullHandle κ) _ none C
  have hb1 := ProbOracleComp.runWith_bind (oracle := cacheHandle κ) (advPart A x)
    (fun res => pure (g (res.2.getD res.1))) C
  have hb2 := ProbOracleComp.runWith_bind (oracle := fullHandle κ) (advProg A x)
    (fun out => pure (g out)) C
  rw [hb1, hb2, hL, hR, hJ]
  simp only [PMF.bind_map, ProbOracleComp.runWith_pure]
  rfl

/-- `Qp` with uniform points, over `Hash` alone. -/
noncomputable def qHash (κ : ℕ) (A : Adv) : OracleProgram 1 Bool := do
  let xs ← ProbOracleComp.sample (ProbComp.uniform (Points κ))
  let a ← tags xs
  let ys ← ProbOracleComp.sample (ProbComp.uniform (Points κ))
  let b ← tags ys
  let r := firstMatch a b
  let out ← advProg A (Prog.instanceWord [MachineSpec.pw κ, bits (msg₁ a, msg₂ r)])
  pure (@decide (out ∈ ({bobOut ys r} : Set Bits)) (Classical.propDecidable _))

theorem dec_singleton (x k : Bits) :
    decide (x = k) = @decide (x ∈ ({k} : Set Bits)) (Classical.propDecidable _) := by
  rw [decide_eq_decide]
  exact Set.mem_singleton_iff.symm

theorem run_sample_congr {α : Type} (o : (q : Q) → StateT σ PMF (spec q))
    (o' : (q : Q') → StateT σ PMF (spec' q)) (D : ProbComp α) :
    ProbOracleComp.runWith o (ProbOracleComp.sample D) =
      ProbOracleComp.runWith o' (ProbOracleComp.sample D) := by
  funext s
  simp only [ProbOracleComp.runWith_sample]

theorem qp_qHash (κ : ℕ) (A : Adv) :
    ProbOracleComp.runWith (cacheHandle κ) (Qp κ (ProbComp.uniform (Points κ)) A) =
      ProbOracleComp.runWith (fullHandle κ) (qHash κ A) := by
  classical
  unfold Qp qHash
  refine run_bind_congr2 _ _ (run_sample_congr _ _ _) fun xs => ?_
  refine run_bind_congr2 _ _ (run_tags κ xs) fun a => ?_
  refine run_bind_congr2 _ _ (run_sample_congr _ _ _) fun ys => ?_
  refine run_bind_congr2 _ _ (run_tags κ ys) fun b => ?_
  have h := run_adv κ A (Prog.instanceWord [MachineSpec.pw κ, bits (msg₁ a, msg₂ (firstMatch a b))])
    (fun out => @decide (out ∈ ({bobOut ys (firstMatch a b)} : Set Bits))
      (Classical.propDecidable _))
  rw [← h]
  simp only [dec_singleton]

theorem qHash_search (κ : ℕ) (A : Adv) :
    ProbOracleComp.runWith (fullHandle κ) (qHash κ A) =
      ProbOracleComp.runWith (fullHandle κ) (searchProg (recFinish κ) (advProg A)) := by
  classical
  unfold qHash searchProg challengeWith
  simp only [bind_assoc, pure_bind]
  refine run_bind_congr2 _ _ rfl fun xs => ?_
  funext s
  exact (ProbOracleComp.runWith_sample_bind_comm (fullHandle κ) (ProbComp.uniform (Points κ))
    (tags xs) (fun ys a => tags ys >>= fun b => advProg A (recFinish κ xs ys a b).1 >>= fun out =>
      pure (decide (out ∈ (recFinish κ xs ys a b).2))) s).symm

end Search

/-! ### Assembly -/

section Assembly

open scoped ENNReal

variable {σ : Type}

/-- Probability of winning (the event is the first component). -/
noncomputable def winMass (μ : PMF (Bool × σ)) : ℝ≥0∞ := μ.toOuterMeasure {z | z.1 = true}

/-- Probability of losing. -/
noncomputable def loseMass (μ : PMF (Bool × σ)) : ℝ≥0∞ := μ.toOuterMeasure {z | z.1 = false}

theorem win_add_lose (μ : PMF (Bool × σ)) : winMass μ + loseMass μ = 1 := by
  unfold winMass loseMass
  rw [PMF.toOuterMeasure_apply, PMF.toOuterMeasure_apply, ← tsum_add, ← μ.tsum_coe]
  congr 1
  funext z
  rcases z with ⟨b, t⟩
  cases b <;> simp [Set.indicator]

theorem mass_bind_le {α β : Type} (μ : PMF α) {k k' : α → PMF β} (S : Set β) (c : ℝ≥0∞)
    (h : ∀ a, c * (k' a).toOuterMeasure S ≤ (k a).toOuterMeasure S) :
    c * (μ.bind k').toOuterMeasure S ≤ (μ.bind k).toOuterMeasure S := by
  rw [PMF.toOuterMeasure_bind_apply, PMF.toOuterMeasure_bind_apply, ← ENNReal.tsum_mul_left]
  exact tsum_le_tsum fun a => by
    rw [mul_left_comm]
    exact mul_le_mul_right (h a) _

theorem mass_bind_le' {α β : Type} {μ ν : PMF α} (k : α → PMF β) (S : Set β) (c : ℝ≥0∞)
    (h : ∀ a, c * ν a ≤ μ a) :
    c * (ν.bind k).toOuterMeasure S ≤ (μ.bind k).toOuterMeasure S := by
  rw [PMF.toOuterMeasure_bind_apply, PMF.toOuterMeasure_bind_apply, ← ENNReal.tsum_mul_left]
  exact tsum_le_tsum fun a => by
    rw [← mul_assoc]
    exact mul_le_mul_left (h a) _

/-- **Step 2.** Points drawn from `D ≥ c · uniform` lose at least `c²` times as often. -/
theorem lose_ge (κ : ℕ) (A : Adv) (o : Fin 2 × List Bool → StateT σ PMF (List Bool)) (s : σ)
    (D : ProbComp (Points κ)) (c : ℝ≥0∞)
    (hD : ∀ xs, c * ProbComp.eval (ProbComp.uniform (Points κ)) xs ≤ ProbComp.eval D xs) :
    c * c * loseMass (ProbOracleComp.runWith o (Qp κ (ProbComp.uniform (Points κ)) A) s) ≤
      loseMass (ProbOracleComp.runWith o (Qp κ D A) s) := by
  unfold loseMass Qp
  rw [ProbOracleComp.runWith_sample_bind, ProbOracleComp.runWith_sample_bind, mul_assoc]
  refine le_trans (mul_le_mul_right (mass_bind_le' _ _ c hD) c) ?_
  refine mass_bind_le _ _ c fun xs => ?_
  rw [ProbOracleComp.runWith_bind, ProbOracleComp.runWith_bind]
  refine mass_bind_le _ _ c fun a => ?_
  rw [ProbOracleComp.runWith_sample_bind, ProbOracleComp.runWith_sample_bind]
  exact mass_bind_le' _ _ c hD

theorem samplePoints_ge (κ : ℕ) (xs : Points κ) :
    ENNReal.ofReal (1 - (1 / 2 : ℝ) ^ κ) ^ κ *
        ProbComp.eval (ProbComp.uniform (Points κ)) xs ≤
      ProbComp.eval (samplePoints κ) xs := by
  rw [ProbComp.eval_uniform, Probability.PMF.uniformOfFintype_apply]
  unfold samplePoints
  rw [ProbComp.eval_replicateFin, Probability.PMF.pi_apply]
  have hcard : (Fintype.card (Points κ) : ℝ≥0∞) = ((κ ^ 2 + 1 : ℕ) : ℝ≥0∞) ^ κ := by
    simp
  rw [hcard, ENNReal.inv_pow, ← mul_pow]
  have hc : ∀ i : Fin κ, ENNReal.ofReal (1 - (1 / 2 : ℝ) ^ κ) * ((κ ^ 2 + 1 : ℕ) : ℝ≥0∞)⁻¹ ≤
      ProbComp.eval (samplePoint κ) (xs i) := by
    intro i
    rw [samplePoint_eval]
    have h := attempts_ge κ κ (xs i)
    have hN : (0 : ℝ) < (κ : ℝ) ^ 2 + 1 := by positivity
    rw [← ENNReal.ofReal_le_iff_le_toReal (PMF.apply_ne_top _ _)] at h
    have e : ENNReal.ofReal ((1 - (1 / 2 : ℝ) ^ κ) / ((κ : ℝ) ^ 2 + 1)) =
        ENNReal.ofReal (1 - (1 / 2 : ℝ) ^ κ) * ((κ ^ 2 + 1 : ℕ) : ℝ≥0∞)⁻¹ := by
      rw [ENNReal.ofReal_div_of_pos hN, div_eq_mul_inv]
      congr 2
      rw [show ((κ : ℝ) ^ 2 + 1) = ((κ ^ 2 + 1 : ℕ) : ℝ) by push_cast; ring,
        ENNReal.ofReal_natCast]
    rw [← e]
    exact h
  calc (ENNReal.ofReal (1 - (1 / 2 : ℝ) ^ κ) * ((κ ^ 2 + 1 : ℕ) : ℝ≥0∞)⁻¹) ^ κ
      = ∏ _i : Fin κ, ENNReal.ofReal (1 - (1 / 2 : ℝ) ^ κ) * ((κ ^ 2 + 1 : ℕ) : ℝ≥0∞)⁻¹ := by
        simp
    _ ≤ ∏ i : Fin κ, ProbComp.eval (samplePoint κ) (xs i) := Finset.prod_le_prod fun i _ => hc i

/-- **Step 3.** The lazy history and the cache give the same win probability. -/
theorem win_hist_cache (κ : ℕ) (p : Prog2 Bool) :
    winMass (ProbOracleComp.runWith (pubQuery (roExt (lazyImpl quadraticTagLen κ)) (n := 2)) p
        []) = winMass (ProbOracleComp.runWith (cacheHandle κ) p (fun _ => none)) := by
  have key := ProbOracleComp.runWith_map_state_of_invariant
    (pubQuery (roExt (lazyImpl quadraticTagLen κ)) (n := 2)) (cacheHandle κ) (cacheOf κ)
    (HistInv κ) (hist_preserve κ) (fun q s hs => hist_step κ q s hs) p [] ⟨[], rfl, by simp⟩
  have h0 : cacheOf κ [] = fun _ => none := rfl
  rw [h0] at key
  unfold winMass
  rw [← key, PMF.toOuterMeasure_map_apply]
  rfl

/-- **Steps 3 to 5.** With uniform points the adversary wins with probability at most
`2 (A.time + 1)/(κ² + 1)`. -/
theorem win_uniform_le (κ : ℕ) (hκ : 0 < κ) (A : Adv) :
    (winMass (ProbOracleComp.runWith (pubQuery (roExt (lazyImpl quadraticTagLen κ)) (n := 2))
      (Qp κ (ProbComp.uniform (Points κ)) A) [])).toReal ≤
        (2 * (A.time + 1) : ℝ) / (κ ^ 2 + 1) := by
  rw [win_hist_cache, qp_qHash, qHash_search]
  have hb := search_prog_bound (recHidden hκ) (BitString.uniformList A.time)
    (fun c x => route3 none (replay3 A c x)) A.time
    (fun c hc x => by
      have hl := BitString.length_of_mem_support_uniformList hc
      exact route3_bounded (hl ▸ replay3_bounded A c x) none)
    (advProg A) (advProg_dec A)
  refine le_of_eq_of_le ?_ hb
  unfold winMass
  rw [← PMF.toOuterMeasure_apply_singleton, PMF.toOuterMeasure_map_apply]
  rfl

/-- **The gain bound.** From `N₀` on, the eavesdropper recovers Bob's key with probability at most
`2 (A.time + 1)/(κ² + 1) + 2κ 2⁻ᵏ`. -/
theorem gain_bound (impl : ImplFam) (hL : HasLaws impl) (κ : ℕ) (hκ : N₀ ≤ κ) (A : Adv) :
    progProb (roExt (lazyImpl quadraticTagLen κ)) (recoveryProg impl A κ) ≤
      (2 * (A.time + 1) : ℝ) / (κ ^ 2 + 1) + 2 * κ * (1 / 2 : ℝ) ^ κ := by
  have hκ0 : 0 < κ := lt_of_lt_of_le (by decide) hκ
  let o := pubQuery (roExt (lazyImpl quadraticTagLen κ)) (n := 2)
  have hp : progProb (roExt (lazyImpl quadraticTagLen κ)) (recoveryProg impl A κ) =
      (winMass (ProbOracleComp.runWith o (recoveryProg impl A κ) [])).toReal := by
    unfold progProb prob winMass
    rw [PMF.toOuterMeasure_map_apply]
    rfl
  rw [hp, recovery_run impl hL κ (not_lt.mpr hκ) A o]
  set μD := ProbOracleComp.runWith o (Qp κ (samplePoints κ) A) []
  set μU := ProbOracleComp.runWith o (Qp κ (ProbComp.uniform (Points κ)) A) []
  set h : ℝ := (1 / 2 : ℝ) ^ κ
  have hh0 : 0 ≤ h := by positivity
  have hh1 : h ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
  set c1 : ℝ := 1 - h
  have hc0 : 0 ≤ c1 := by linarith
  have hc1 : c1 ≤ 1 := by linarith
  have hl := lose_ge κ A o [] (samplePoints κ) (ENNReal.ofReal c1 ^ κ) (samplePoints_ge κ)
  have hU := win_uniform_le κ hκ0 A
  have hsD := win_add_lose μD
  have hsU := win_add_lose μU
  have fin {μ : PMF (Bool × List ExtEntry)} : winMass μ ≠ ⊤ ∧ loseMass μ ≠ ⊤ :=
    ⟨ne_top_of_le_ne_top ENNReal.one_ne_top (by rw [← win_add_lose μ]; exact le_self_add),
      ne_top_of_le_ne_top ENNReal.one_ne_top (by rw [← win_add_lose μ]; exact le_add_self)⟩
  have rD : (winMass μD).toReal + (loseMass μD).toReal = 1 := by
    rw [← ENNReal.toReal_add fin.1 fin.2, hsD, ENNReal.toReal_one]
  have rU : (winMass μU).toReal + (loseMass μU).toReal = 1 := by
    rw [← ENNReal.toReal_add fin.1 fin.2, hsU, ENNReal.toReal_one]
  have hcr : (ENNReal.ofReal c1 ^ κ).toReal = c1 ^ κ := by
    rw [ENNReal.toReal_pow, ENNReal.toReal_ofReal hc0]
  have hl' : c1 ^ κ * c1 ^ κ * (loseMass μU).toReal ≤ (loseMass μD).toReal := by
    have := (ENNReal.toReal_le_toReal (by
      exact ENNReal.mul_ne_top (ENNReal.mul_ne_top (ENNReal.pow_ne_top ENNReal.ofReal_ne_top)
        (ENNReal.pow_ne_top ENNReal.ofReal_ne_top)) fin.2) fin.2).mpr hl
    rwa [ENNReal.toReal_mul, ENNReal.toReal_mul, hcr] at this
  have hpow : 1 - 2 * κ * h ≤ c1 ^ κ * c1 ^ κ := by
    rw [← pow_add, ← two_mul]
    have := one_add_mul_le_pow (a := -h) (by linarith) (2 * κ)
    rw [← sub_eq_add_neg] at this
    push_cast at this
    linarith
  have hck : c1 ^ κ * c1 ^ κ ≤ 1 := by
    rw [← pow_add]; exact pow_le_one₀ hc0 hc1
  have hw0 : 0 ≤ (winMass μU).toReal := ENNReal.toReal_nonneg
  have hcc0 : 0 ≤ c1 ^ κ * c1 ^ κ := by positivity
  nlinarith

end Assembly

/-! ### The asymptotics -/

theorem four_cube_le (n : ℕ) (hn : 20 ≤ n) : 4 * n ^ 3 ≤ 2 ^ n := by
  induction n, hn using Nat.le_induction with
  | base => norm_num
  | succ n hn ih =>
    have h1 : (n + 1) ^ 3 ≤ 2 * n ^ 3 := by
      have : 3 * n ^ 2 + 3 * n + 1 ≤ n ^ 3 := by nlinarith
      nlinarith
    calc 4 * (n + 1) ^ 3 ≤ 4 * (2 * n ^ 3) := Nat.mul_le_mul_left _ h1
      _ = 2 * (4 * n ^ 3) := by ring
      _ ≤ 2 * 2 ^ n := Nat.mul_le_mul_left _ ih
      _ = 2 ^ (n + 1) := by ring

theorem tail_le (n : ℕ) (hn : 20 ≤ n) : (n : ℝ) ^ 2 * (2 * n * (1 / 2 : ℝ) ^ n) ≤ 1 / 2 := by
  have h := four_cube_le n hn
  have h' : (4 : ℝ) * (n : ℝ) ^ 3 ≤ 2 ^ n := by exact_mod_cast h
  have hp : (0 : ℝ) < 2 ^ n := by positivity
  rw [one_div, inv_pow]
  have e : (n : ℝ) ^ 2 * (2 * n * (2 ^ n)⁻¹) = 2 * (n : ℝ) ^ 3 / 2 ^ n := by
    field_simp
  rw [e, div_le_iff₀ hp]
  linarith

open Filter Topology in
/-- **The lazy security target from the machine laws.** -/
theorem secureTarget_of_hasLaws (impl : ImplFam) (hL : HasLaws impl) : SecureTarget impl := by
  intro ε hε
  have limit := ((tendsto_rpow_atTop hε).comp
    (tendsto_natCast_atTop_atTop (R := ℝ))).eventually_ge_atTop 8
  filter_upwards [limit, eventually_ge_atTop (max N₀ 20)] with n hn hN
  intro A
  have hN0 : N₀ ≤ n := le_of_max_le_left hN
  have h20 : 20 ≤ n := le_of_max_le_right hN
  have hp : (0 : ℝ) < n := by exact_mod_cast (show 0 < n by omega)
  have hscale : kappaSq.bound (-ε) n = (n : ℝ) ^ 2 / (n : ℝ) ^ ε := by
    simp only [kappaSq, Growth.bound, Growth.polynomial, Growth.scale, Rat.cast_zero,
      Rat.cast_one, Real.rpow_zero, Real.rpow_one, one_mul, Rat.cast_ofNat]
    rw [mul_comm, Real.rpow_mul (by norm_num), Real.rpow_logb (by norm_num) (by norm_num) hp,
      ← sub_eq_add_neg, Real.rpow_sub hp, Real.rpow_two]
  have hg := gain_bound impl hL n hN0 A
  have hX : (8 : ℝ) ≤ (n : ℝ) ^ ε := hn
  have hX0 : (0 : ℝ) < (n : ℝ) ^ ε := by linarith
  have hc1 : (A.time : ℝ) ≤ A.costWith (Ext.advCost O n) := by
    exact_mod_cast (Nat.le_add_right A.time A.descLen).trans (A.cost_le_costWith _)
  have hc2 : (1 : ℝ) ≤ A.costWith (Ext.advCost O n) := by
    exact_mod_cast A.one_le_cost.trans (A.cost_le_costWith _)
  have hB : (n : ℝ) ^ 2 * ((2 * (A.time + 1) : ℝ) / (n ^ 2 + 1)) ≤ 2 * (A.time + 1) := by
    rw [mul_div_assoc', div_le_iff₀ (by positivity)]
    nlinarith
  have hδ := tail_le n h20
  rw [hscale]
  set B : ℝ := (2 * (A.time + 1) : ℝ) / (n ^ 2 + 1)
  set δ : ℝ := 2 * n * (1 / 2 : ℝ) ^ n
  have hB0 : 0 ≤ (n : ℝ) ^ 2 * B := by positivity
  have hδ0 : 0 ≤ (n : ℝ) ^ 2 * δ := by positivity
  calc (n : ℝ) ^ 2 / (n : ℝ) ^ ε *
        progProb (roExt (lazyImpl quadraticTagLen n)) (recoveryProg impl A n)
      ≤ (n : ℝ) ^ 2 / (n : ℝ) ^ ε * (B + δ) :=
        mul_le_mul_of_nonneg_left hg (by positivity)
    _ = (n : ℝ) ^ 2 * B / (n : ℝ) ^ ε + (n : ℝ) ^ 2 * δ / (n : ℝ) ^ ε := by ring
    _ ≤ (n : ℝ) ^ 2 * B / 8 + (n : ℝ) ^ 2 * δ / 8 := by
        gcongr
    _ ≤ A.costWith (Ext.advCost O n) := by
        have := div_le_div_of_nonneg_right hB (by norm_num : (0 : ℝ) ≤ 8)
        have := div_le_div_of_nonneg_right hδ (by norm_num : (0 : ℝ) ≤ 8)
        linarith

end SigabaNeo.MerklePuzzle.SecureGlue
