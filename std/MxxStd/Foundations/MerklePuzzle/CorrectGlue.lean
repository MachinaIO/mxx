import MxxStd.Foundations.MerklePuzzle.Interface
import MxxStd.Foundations.MerklePuzzle.MachineSpec
import Mathlib.Data.Nat.Size

/-! # `CorrectTarget` from the machine laws

`correctTarget_of_hasLaws`: an implementation whose machines have the laws of
`SigabaNeoStd.Foundations.MerklePuzzle.MachineSpec` (`HasLaws`) meets the lazy correctness target
`Interface.CorrectTarget`. (`HasLaws` takes `ℕ → Impl KeyAgreement.sig 2` and `ImplFam` is
`ℕ → Impl KeyAgreement.sig O.ops`; `O.ops = 2` by `rfl`, so the statement typechecks as is. The
`pw` of both files is `List.replicate κ true`, also by `rfl`.)

**Proof.**
* Below `N₀` the machines output the trivial words, so the keys agree (`progProb_small`).
* From `N₀` on, the machine laws turn `mismatchProg` into `honest` (`mismatch_run_large`).
* The lazy history oracle, queried only on encoded points, has the law of a uniform table on the
  points (`lazy_eq_eager`, from `Cslib.RandomOracle.interpret_eq_lazy` through the state
  representation `rep`), so the honest law is `aliceKey ≠ bobKey'` over the sampled points and a
  uniform table (`honest_law`).
* `samplePoint` puts mass at least `(1 - 2⁻ⁿ)/(n² + 1)` on every point (`samplePoint_lower`), so
  the law of `false` dominates `(1 - 2⁻ⁿ)^{2n}` times its uniform law (`bind_lower`). With the
  uniform bound `463/960` (`card_keys_ne_abort_slack`, the proof of `card_keys_ne_abort` with its
  constants kept) this gives `1/2` (`honest_bound`).
-/

namespace SigabaNeo.MerklePuzzle.CorrectGlue

open Cslib SigabaNeo SigabaNeo.DSL SigabaNeo.Foundations
open SigabaNeo.MerklePuzzle.Interface (ImplFam progProb roExt lazyImpl mismatchProg algProg
  pubQuery CorrectTarget)
open SigabaNeo.MerklePuzzle.MachineSpec (HasLaws Realizes alice₁ bob alice₂ N₀ samplePoints
  samplePoint msg₁ state msg₂ bobOut Prog2)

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

/-- The honest run with the machine laws substituted, from `N₀` on. -/
noncomputable def honest (κ : ℕ) : Prog2 Bool := do
  let xs ← ProbOracleComp.sample (samplePoints κ)
  let a ← MachineSpec.tags xs
  let ys ← ProbOracleComp.sample (samplePoints κ)
  let b ← MachineSpec.tags ys
  let r := firstMatch a b
  pure (decide ((decodeTuple 1 (alice₂ κ xs r)).getD 0 [] ≠ bobOut ys r))

theorem decode2 (u v : List Bool) : decodeTuple 2 (encodeTuple [u, v]) = [u, v] :=
  decodeTuple_encodeTuple [u, v]

/-- `mismatchProg` over the channels `Fin 2`. -/
noncomputable def mismatch2 (impl : ℕ → Impl KeyAgreement.sig 2) (κ : ℕ) : Prog2 Bool := do
  let o₁ := decodeTuple 2 (← ((impl κ).machine .Alice₁).machine.runOracle
    ((impl κ).machine .Alice₁).time (encodeTuple [MachineSpec.pw κ]))
  let o₂ := decodeTuple 2 (← ((impl κ).machine .Bob).machine.runOracle
    ((impl κ).machine .Bob).time (encodeTuple [MachineSpec.pw κ, o₁.getD 0 []]))
  let o₃ := decodeTuple 1 (← ((impl κ).machine .Alice₂).machine.runOracle
    ((impl κ).machine .Alice₂).time
    (encodeTuple [MachineSpec.pw κ, o₁.getD 1 [], o₂.getD 0 []]))
  pure (decide (o₃.getD 0 [] ≠ o₂.getD 1 []))

theorem mismatchProg_eq (impl : ImplFam) (κ : ℕ) : mismatchProg impl κ = mismatch2 impl κ := rfl

theorem decode1 (u : List Bool) : decodeTuple 1 (encodeTuple [u]) = [u] :=
  decodeTuple_encodeTuple [u]

theorem mismatch_run_large (impl : ℕ → Impl KeyAgreement.sig 2) (hL : HasLaws impl) (κ : ℕ) (hκ : ¬ κ < N₀) :
    ProbOracleComp.runWith o (mismatch2 impl κ) = ProbOracleComp.runWith o (honest κ) := by
  obtain ⟨h1, h2, h3⟩ := hL
  unfold mismatch2
  refine (run_bind_congr o (run_of_realizes o (h1 κ)) fun w => rfl).trans ?_
  simp only [alice₁, hκ, ↓reduceIte, bind_assoc, pure_bind, decode2, List.getD_cons_zero,
    List.getD_cons_succ]
  unfold honest
  refine run_bind_congr o rfl fun xs => MachineSpec.run_bind_congr_on o
    (fun a : Fin κ → List Bool => ∀ i, (a i).length ≤ quadraticTagLen κ)
    (MachineSpec.run_tags_short o xs) fun a ha => ?_
  have hb := h2 κ a ha
  simp only [hκ, ↓reduceIte] at hb
  refine (run_bind_congr o (run_of_realizes o hb) fun w => rfl).trans ?_
  simp only [bob, hκ, ↓reduceIte, bind_assoc, pure_bind, decode2, List.getD_cons_zero,
    List.getD_cons_succ]
  refine run_bind_congr o rfl fun ys => run_bind_congr o rfl fun b => ?_
  have ha := h3 κ xs (firstMatch a b)
  simp only [hκ, ↓reduceIte] at ha
  refine (run_bind_congr o (run_of_realizes o ha) fun w => rfl).trans ?_
  simp only [pure_bind]

theorem mismatch_run_small (impl : ℕ → Impl KeyAgreement.sig 2) (hL : HasLaws impl) (κ : ℕ) (hκ : κ < N₀) :
    ProbOracleComp.runWith o (mismatch2 impl κ) =
      ProbOracleComp.runWith o (pure false : Prog2 Bool) := by
  obtain ⟨h1, h2, h3⟩ := hL
  unfold mismatch2
  refine (run_bind_congr o (run_of_realizes o (h1 κ)) fun w => rfl).trans ?_
  simp only [alice₁, hκ, ↓reduceIte, pure_bind, decode2, List.getD_cons_zero, List.getD_cons_succ]
  have hb := h2 κ (fun _ => []) fun _ => Nat.zero_le _
  simp only [hκ, ↓reduceIte] at hb
  refine (run_bind_congr o (run_of_realizes o hb) fun w => rfl).trans ?_
  simp only [bob, hκ, ↓reduceIte, pure_bind, decode2, List.getD_cons_zero, List.getD_cons_succ]
  have ha := h3 κ (fun _ => 0) none
  simp only [hκ, ↓reduceIte] at ha
  refine (run_bind_congr o (run_of_realizes o ha) fun w => rfl).trans ?_
  simp only [pure_bind, alice₂, hκ, ↓reduceIte, decode1, List.getD_cons_zero, ne_eq,
    not_true_eq_false, decide_false]

end Run

/-! ### The lazily sampled oracle on points is a uniform table -/

section Lazy

variable (κ : ℕ)

/-- The lazily sampled oracle, as the honest machines query it. -/
noncomputable abbrev lazyO : Fin 2 × List Bool → StateT (List ExtEntry) PMF (List Bool) :=
  pubQuery (n := 2) (roExt (lazyImpl quadraticTagLen κ))

/-- The answers recorded in a history. -/
def hist (log : List ExtEntry) : List (Bits × Bits) := log.map (·.2)

/-- A history of `Hash` queries with answers of the tag length. -/
def Inv (log : List ExtEntry) : Prop := ∀ e ∈ log, e.1 = 0 ∧ e.2.2.length = quadraticTagLen κ

theorem filter_hist (log : List ExtEntry) (h : ∀ e ∈ log, e.1 = 0) :
    ((log.filterMap fun e => if h : e.1 < 2 then some ((⟨e.1, h⟩ : Fin 2), e.2) else none).filter
      (fun e => decide (e.1 = 0))).map (fun e => e.2) = hist log := by
  induction log with
  | nil => rfl
  | cons e log ih =>
    have he := h e (by simp)
    have := ih (fun e' he' => h e' (by simp [he']))
    obtain ⟨i, x, a⟩ := e
    simp only at he
    subst he
    simp [hist] at this ⊢
    exact this

theorem lazyO_zero (log : List ExtEntry) (hl : Inv κ log) (x : Bits) :
    lazyO κ (0, x) log =
      match (hist log).lookup x with
      | some a => PMF.pure (a, log ++ [(0, x, a)])
      | none => ((uniform (BitVec (quadraticTagLen κ))).map bits).map
          fun a => (a, log ++ [(0, x, a)]) := by
  have hf := filter_hist log (fun e he => (hl e he).1)
  simp only [lazyO, pubQuery, Ext.query, roExt, Ext.ofImpl, lazyImpl, hf]
  cases (hist log).lookup x <;> simp [PMF.pure_map]

/-- A tag from its bits. -/
def toTag (a : List Bool) : Tag κ := fun i => a.getD i false

theorem ofFn_toTag {a : List Bool} (h : a.length = quadraticTagLen κ) :
    List.ofFn (toTag κ a) = a := by
  apply List.ext_getElem (by simp [h, quadraticTagLen])
  intro i h₁ h₂
  rw [List.getElem_ofFn]
  simp only [toTag, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h₂, Option.getD_some]

theorem toTag_ofFn (t : Tag κ) : toTag κ (List.ofFn t) = t := by
  funext i
  rw [toTag, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (by rw [List.length_ofFn]; exact i.isLt),
    List.getElem_ofFn]
  rfl

theorem card_bitVec (k : ℕ) [Fintype (BitVec k)] : Fintype.card (BitVec k) = 2 ^ k := by
  rw [Fintype.card_eq_nat_card, Nat.card_congr (⟨BitVec.toFin, BitVec.ofFin, fun _ => rfl,
    fun _ => rfl⟩ : BitVec k ≃ Fin (2 ^ k)), Nat.card_eq_fintype_card, Fintype.card_fin]

theorem uniform_bits :
    (uniform (BitVec (quadraticTagLen κ))).map bits =
      (Probability.PMF.uniformOfFintype (Tag κ)).map List.ofFn := by
  let f : BitVec (quadraticTagLen κ) → Tag κ := fun b i => b.getLsbD i
  have hf : ∀ b, bits b = List.ofFn (f b) := fun _ => rfl
  have hinj : Function.Injective f := fun b c h =>
    HasBits.bits_injective (by rw [hf, hf, h])
  have hbij : Function.Bijective f := by
    rw [Fintype.bijective_iff_injective_and_card]
    refine ⟨hinj, ?_⟩
    rw [card_bitVec]
    simp only [Tag, Fintype.card_fun, Fintype.card_fin, Fintype.card_bool,
      quadraticTagLen]
  have e := Probability.PMF.uniformOfFintype_map_equiv (Equiv.ofBijective f hbij)
  rw [show (bits : BitVec (quadraticTagLen κ) → List Bool) = List.ofFn ∘ f from funext hf,
    ← PMF.map_comp]
  unfold uniform
  rw [show (f : _ → Tag κ) = Equiv.ofBijective f hbij from rfl, e]

/-- The table a history fixes on the points. -/
def rep (log : List ExtEntry) : RandomOracle.Cache (fun _ : Point κ => Tag κ) :=
  fun p => ((hist log).lookup (encodePoint p)).map (toTag κ)

theorem encodePoint_injective : Function.Injective (encodePoint (n := κ)) :=
  fun _ _ h => Fin.ext (Turing.MultiTapeTM.encNat.injective h)

theorem hist_append (log : List ExtEntry) (e : ExtEntry) : hist (log ++ [e]) = hist log ++ [e.2] := by
  simp [hist]

theorem rep_append_some (log : List ExtEntry) (p : Point κ) (a : Bits)
    (h : (hist log).lookup (encodePoint p) = some a) :
    rep κ (log ++ [(0, encodePoint p, a)]) = rep κ log := by
  funext p'
  simp only [rep, hist_append, List.lookup_append]
  cases h' : (hist log).lookup (encodePoint p') with
  | some b => rfl
  | none =>
    have : p' ≠ p := by rintro rfl; rw [h] at h'; cases h'
    have hne : (encodePoint p' == encodePoint p) = false :=
      beq_eq_false_iff_ne.mpr fun e => this (encodePoint_injective κ e)
    simp [List.lookup, hne]

theorem rep_append_none (log : List ExtEntry) (p : Point κ) (a : Bits)
    (h : (hist log).lookup (encodePoint p) = none) :
    rep κ (log ++ [(0, encodePoint p, a)]) = Function.update (rep κ log) p (some (toTag κ a)) := by
  funext p'
  by_cases hp : p' = p
  · subst hp
    simp [rep, hist_append, List.lookup_append, h, List.lookup]
  · have hne : (encodePoint p' == encodePoint p) = false :=
      beq_eq_false_iff_ne.mpr fun e => hp (encodePoint_injective κ e)
    rw [Function.update_of_ne hp]
    simp only [rep, hist_append, List.lookup_append]
    cases (hist log).lookup (encodePoint p') <;> simp [List.lookup, hne]

/-- One `Hash` query on a point, the answer cut to the tag length. -/
noncomputable def oracleP (p : Point κ) : StateT (List ExtEntry) PMF (List Bool) :=
  ProbOracleComp.runWith (lazyO κ) (MachineSpec.tag κ p)

/-- The eager random function on the points, from a cache. -/
noncomputable def oracleE (p : Point κ) :
    StateT (RandomOracle.Cache (fun _ : Point κ => Tag κ)) PMF (List Bool) := fun c =>
  (RandomOracle.answer (fun _ => Probability.PMF.uniformOfFintype (Tag κ)) p c).map
    fun r => (List.ofFn r.1, r.2)

theorem oracleP_eq (p : Point κ) (log : List ExtEntry) :
    oracleP κ p log = (lazyO κ (0, encodePoint p) log).map
      (fun r => (r.1.take (quadraticTagLen κ), r.2)) := by
  simp only [oracleP, MachineSpec.tag, ProbOracleComp.runWith_map, ProbOracleComp.runWith_query]
  rfl

theorem lookup_length {log : List ExtEntry} (hl : Inv κ log) {x a : Bits}
    (h : (hist log).lookup x = some a) : a.length = quadraticTagLen κ := by
  obtain ⟨l₁, l₂, hlist, -⟩ := List.lookup_eq_some_iff.mp h
  have hm : (x, a) ∈ hist log := by rw [hlist]; simp
  obtain ⟨e, he, hea⟩ := List.mem_map.mp hm
  have := (hl e he).2
  rw [hea] at this
  exact this

theorem oracleP_step (p : Point κ) (log : List ExtEntry) (hl : Inv κ log) :
    (oracleP κ p log).map (fun r => (r.1, rep κ r.2)) = oracleE κ p (rep κ log) := by
  rw [oracleP_eq, lazyO_zero κ log hl]
  unfold oracleE
  cases h : (hist log).lookup (encodePoint p) with
  | some a =>
    have hr : rep κ log p = some (toTag κ a) := by simp [rep, h]
    rw [RandomOracle.answer_of_some _ _ _ _ hr]
    simp only [PMF.pure_map, rep_append_some κ log p a h,
      ofFn_toTag κ (lookup_length κ hl h), List.take_of_length_le (le_of_eq (lookup_length κ hl h))]
  | none =>
    have hr : rep κ log p = none := by simp [rep, h]
    rw [RandomOracle.answer_of_none _ _ _ hr]
    simp only [uniform_bits, PMF.map_comp]
    congr 1
    funext t
    simp only [Function.comp_apply]
    rw [List.take_of_length_le (by rw [List.length_ofFn]; rfl), rep_append_none κ log p _ h,
      toTag_ofFn]

theorem inv_append {log : List ExtEntry} (hl : Inv κ log) (x a : Bits)
    (ha : a.length = quadraticTagLen κ) : Inv κ (log ++ [(0, x, a)]) := by
  intro e he
  rcases List.mem_append.mp he with he | he
  · exact hl e he
  · rw [List.mem_singleton.mp he]; exact ⟨rfl, ha⟩

theorem oracleP_preserve (p : Point κ) (log : List ExtEntry) (hl : Inv κ log) (a : List Bool)
    (s' : List ExtEntry) (h : (a, s') ∈ (oracleP κ p log).support) : Inv κ s' := by
  rw [oracleP_eq, lazyO_zero κ log hl] at h
  cases hk : (hist log).lookup (encodePoint p) with
  | some b =>
    rw [hk] at h
    simp only [PMF.pure_map, PMF.support_pure, Set.mem_singleton_iff, Prod.mk.injEq] at h
    rw [h.2]
    exact inv_append κ hl _ _ (lookup_length κ hl hk)
  | none =>
    rw [hk] at h
    simp only [PMF.support_map, Set.mem_image, Prod.mk.injEq] at h
    obtain ⟨⟨c, s''⟩, ⟨w, ⟨bv, -, rfl⟩, he⟩, -, rfl⟩ := h
    simp only [Prod.mk.injEq] at he
    rw [← he.2]
    refine inv_append κ hl _ _ ?_
    change (List.ofFn fun i : Fin _ => bv.getLsbD i).length = _
    simp

theorem rep_nil : rep κ [] = fun _ => none := rfl

/-- The lazy history oracle on points has the law of the cached random function. -/
theorem run_oracleP {β : Type} (Q : OracleComp (fun _ : Point κ => List Bool) β) :
    ((OracleComp.interpret (oracleP κ) Q).run []).map Prod.fst =
      ((OracleComp.interpret (oracleE κ) Q).run (fun _ => none)).map Prod.fst := by
  have h := OracleComp.run_interpret_map_state_of_invariant (oracleP κ) (oracleE κ) (rep κ) (Inv κ)
    (fun q s hs a s' h => oracleP_preserve κ q s hs a s' h)
    (fun q s hs => oracleP_step κ q s hs) Q [] (fun e he => by cases he)
  rw [rep_nil] at h
  rw [← h, PMF.map_comp]
  rfl

theorem oracleE_eq (p : Point κ) :
    oracleE κ p = OracleComp.interpret
      (RandomOracle.answer (fun _ => Probability.PMF.uniformOfFintype (Tag κ)))
      (List.ofFn <$> (OracleComp.query p : OracleComp (fun _ : Point κ => Tag κ) _)) := by
  rw [OracleComp.interpret_map, OracleComp.interpret_query]
  funext c
  simp only [oracleE]
  rfl

/-- **Lazy is eager** on the points: the history oracle has the law of a uniform table. -/
theorem lazy_eq_eager {β : Type} (Q : OracleComp (fun _ : Point κ => List Bool) β) :
    ((OracleComp.interpret (oracleP κ) Q).run []).map Prod.fst =
      (Probability.PMF.uniformOfFintype (Table κ)).bind
        (fun f => OracleComp.interpret (fun p => PMF.pure (List.ofFn (f p))) Q) := by
  classical
  rw [run_oracleP]
  have h1 : OracleComp.interpret (oracleE κ) Q = OracleComp.interpret
      (RandomOracle.answer (fun _ => Probability.PMF.uniformOfFintype (Tag κ)))
      (OracleComp.interpret (fun p => List.ofFn <$>
        (OracleComp.query p : OracleComp (fun _ : Point κ => Tag κ) _)) Q) := by
    rw [OracleComp.interpret_interpret]
    exact congrArg (fun h => OracleComp.interpret h Q) (funext fun p => oracleE_eq κ p)
  rw [h1, ← RandomOracle.interpret_eq_lazy, Probability.PMF.pi_uniformOfFintype]
  simp only [Probability.PMF.monad_bind_eq_bind]
  congr 1
  funext f
  rw [OracleComp.interpret_interpret]
  congr 1
  funext p
  rw [OracleComp.interpret_map, OracleComp.interpret_query, PMF.monad_map_eq_map,
    PMF.pure_map]

theorem interpret_pi_query {ι R : Type} {ι' : Type} {spec' : ι' → Type}
    (h : ι → OracleComp spec' R) {k : ℕ} (xs : Fin k → ι) :
    OracleComp.interpret h (OracleComp.pi fun i => (OracleComp.query (xs i) :
      OracleComp (fun _ : ι => R) R)) = OracleComp.pi fun i => h (xs i) := by
  induction k with
  | zero => rfl
  | succ k ih =>
    rw [OracleComp.pi_succ, OracleComp.pi_succ, OracleComp.interpret_bind,
      OracleComp.interpret_query]
    congr 1
    funext first
    rw [OracleComp.interpret_map, ih]

theorem interpret_pi_query_pure {ι R : Type} (F : ι → R) {k : ℕ} (xs : Fin k → ι) :
    OracleComp.interpret (fun q => PMF.pure (F q)) (OracleComp.pi fun i => (OracleComp.query (xs i) :
      OracleComp (fun _ : ι => R) R)) = PMF.pure fun i => F (xs i) := by
  induction k with
  | zero =>
    simp only [OracleComp.pi_zero, OracleComp.interpret_pure]
    congr 1
    funext i
    exact i.elim0
  | succ k ih =>
    rw [OracleComp.pi_succ, OracleComp.interpret_bind, OracleComp.interpret_query]
    simp only [OracleComp.interpret_map, ih (fun i => xs i.succ), Probability.PMF.monad_bind_eq_bind,
      PMF.pure_bind, PMF.monad_map_eq_map, PMF.pure_map]
    congr 1
    funext i
    refine Fin.cases rfl (fun _ => rfl) i

/-- The queries of the two parties, on points. -/
noncomputable def pointQ {β : Type} (xs ys : Points κ)
    (g : (Fin κ → List Bool) → (Fin κ → List Bool) → β) :
    OracleComp (fun _ : Point κ => List Bool) β := do
  let a ← OracleComp.pi fun i => OracleComp.query (xs i)
  let b ← OracleComp.pi fun i => OracleComp.query (ys i)
  pure (g a b)

theorem tags_eq_pointQ {β : Type} (xs ys : Points κ)
    (g : (Fin κ → List Bool) → (Fin κ → List Bool) → β) :
    (MachineSpec.tags xs >>= fun a => MachineSpec.tags ys >>= fun b => pure (g a b) : Prog2 β) =
      OracleComp.interpret (MachineSpec.tag κ) (pointQ κ xs ys g) := by
  simp only [pointQ, OracleComp.interpret_bind, interpret_pi_query, OracleComp.interpret_pure]
  rfl

theorem pointQ_eager {β : Type} (xs ys : Points κ)
    (g : (Fin κ → List Bool) → (Fin κ → List Bool) → β) (f : Table κ) :
    OracleComp.interpret (fun p => PMF.pure (List.ofFn (f p))) (pointQ κ xs ys g) =
      PMF.pure (g (tagsOf f xs) (tagsOf f ys)) := by
  simp only [pointQ, OracleComp.interpret_bind, interpret_pi_query_pure,
    Probability.PMF.monad_bind_eq_bind, PMF.pure_bind, OracleComp.interpret_pure]
  rfl

theorem run_tags (xs ys : Points κ) (g : (Fin κ → List Bool) → (Fin κ → List Bool) → Bool) :
    (ProbOracleComp.runWith (lazyO κ)
      (MachineSpec.tags xs >>= fun a => MachineSpec.tags ys >>= fun b => pure (g a b)) []).map
        Prod.fst =
      (Probability.PMF.uniformOfFintype (Table κ)).map fun f => g (tagsOf f xs) (tagsOf f ys) := by
  rw [tags_eq_pointQ, ProbOracleComp.runWith_interpret]
  change ((OracleComp.interpret (oracleP κ) _).run []).map Prod.fst = _
  rw [lazy_eq_eager]
  simp only [pointQ_eager]
  rfl

end Lazy

/-! ### The honest run against the lazy oracle -/

theorem keys_eq (κ : ℕ) (hκ : ¬ κ < N₀) (f : Table κ) (xs ys : Points κ) :
    (decodeTuple 1 (alice₂ κ xs (firstMatch (tagsOf f xs) (tagsOf f ys)))).getD 0 [] =
        aliceKey f xs ys ∧
      bobOut ys (firstMatch (tagsOf f xs) (tagsOf f ys)) = bobKey' f xs ys := by
  unfold aliceKey bobKey' alice₂ bobOut
  cases firstMatch (tagsOf f xs) (tagsOf f ys) with
  | none => simp [hκ, decode1]
  | some r => simp [hκ, decode1]

/-- The honest law from `N₀` on: points from `samplePoints`, a uniform table. -/
theorem honest_law (κ : ℕ) (hκ : ¬ κ < N₀) :
    (ProbOracleComp.runWith (lazyO κ) (honest κ) []).map Prod.fst =
      (ProbComp.eval (samplePoints κ)).bind fun xs => (ProbComp.eval (samplePoints κ)).bind
        fun ys => (Probability.PMF.uniformOfFintype (Table κ)).map
          fun f => decide (aliceKey f xs ys ≠ bobKey' f xs ys) := by
  unfold honest
  rw [ProbOracleComp.runWith_sample_bind, PMF.map_bind]
  congr 1
  funext xs
  rw [← ProbOracleComp.runWith_sample_bind_comm, ProbOracleComp.runWith_sample_bind, PMF.map_bind]
  congr 1
  funext ys
  refine (run_tags κ xs ys _).trans ?_
  congr 1
  funext f
  obtain ⟨ha, hb⟩ := keys_eq κ hκ f xs ys
  simp only [ha, hb]

theorem progProb_large (impl : ImplFam) (hL : HasLaws impl) (κ : ℕ) (hκ : ¬ κ < N₀) :
    progProb (roExt (lazyImpl quadraticTagLen κ)) (mismatchProg impl κ) =
      (((ProbComp.eval (samplePoints κ)).bind fun xs => (ProbComp.eval (samplePoints κ)).bind
        fun ys => (Probability.PMF.uniformOfFintype (Table κ)).map
          fun f => decide (aliceKey f xs ys ≠ bobKey' f xs ys)) true).toReal := by
  unfold progProb
  rw [mismatchProg_eq]
  change prob ((ProbOracleComp.runWith (lazyO κ) (mismatch2 impl κ) []).map Prod.fst) id = _
  rw [mismatch_run_large (lazyO κ) impl hL κ hκ, honest_law κ hκ]
  simp [prob]

theorem progProb_small (impl : ImplFam) (hL : HasLaws impl) (κ : ℕ) (hκ : κ < N₀) :
    progProb (roExt (lazyImpl quadraticTagLen κ)) (mismatchProg impl κ) = 0 := by
  unfold progProb
  rw [mismatchProg_eq]
  change prob ((ProbOracleComp.runWith (lazyO κ) (mismatch2 impl κ) []).map Prod.fst) id = _
  rw [mismatch_run_small (lazyO κ) impl hL κ hκ]
  simp [prob]

/-! ### Rejection sampling is nearly uniform -/

section Sampling

variable (n : ℕ)

/-- The law of the first valid attempt among `m`. -/
noncomputable def att (m : ℕ) : PMF (Point n) :=
  (ProbComp.eval (OracleComp.replicate m (ProbComp.uniform (Fin (2 ^ MachineSpec.width n))))).map
    fun vs => MachineSpec.firstValid n (vs.map Fin.val)

theorem eval_samplePoint : ProbComp.eval (samplePoint n) = att n n := by
  simp only [samplePoint, ProbComp.eval_map, att]

theorem att_zero : att n 0 = PMF.pure 0 := by
  simp only [att, OracleComp.replicate_zero, ProbComp.eval_pure, PMF.pure_map]
  rfl

theorem firstValid_cons (v : ℕ) (vs : List ℕ) :
    MachineSpec.firstValid n (v :: vs) =
      if h : v < n ^ 2 + 1 then ⟨v, h⟩ else MachineSpec.firstValid n vs := by
  unfold MachineSpec.firstValid
  by_cases h : v < n ^ 2 + 1
  · simp only [List.find?_cons, h, decide_true, ↓reduceDIte]
  · simp only [List.find?_cons, h, decide_false, ↓reduceDIte]

theorem att_succ (m : ℕ) :
    att n (m + 1) = (Probability.PMF.uniformOfFintype (Fin (2 ^ MachineSpec.width n))).bind
      fun v => if h : v.val < n ^ 2 + 1 then PMF.pure ⟨v.val, h⟩ else att n m := by
  simp only [att, OracleComp.replicate_succ, ProbComp.eval_bind, ProbComp.eval_map,
    ProbComp.eval_uniform, PMF.map_bind]
  congr 1
  funext v
  rw [PMF.map_comp]
  by_cases h : v.val < n ^ 2 + 1
  · simp only [h, ↓reduceDIte, Function.comp_def, List.map_cons, firstValid_cons]
    exact PMF.map_const _ _
  · simp only [h, ↓reduceDIte, Function.comp_def, List.map_cons, firstValid_cons]

theorem D_le_N : n ^ 2 + 1 ≤ 2 ^ MachineSpec.width n := Nat.lt_size_self (n ^ 2)

theorem N_le_two_D (hn : 0 < n) : 2 ^ MachineSpec.width n ≤ 2 * (n ^ 2 + 1) := by
  have hw : 0 < MachineSpec.width n := Nat.size_pos.mpr (by positivity)
  have h : 2 ^ (MachineSpec.width n - 1) ≤ n ^ 2 := Nat.lt_size.mp (by unfold MachineSpec.width at hw ⊢; omega)
  have e : 2 ^ MachineSpec.width n = 2 * 2 ^ (MachineSpec.width n - 1) := by
    rw [← pow_succ']; congr 1; omega
  omega

/-- One step of rejection sampling: a hit on `x` or a miss followed by the rest. -/
theorem att_succ_ge (m : ℕ) (x : Point n) :
    (1 + ((2 ^ MachineSpec.width n : ℕ) - (n ^ 2 + 1 : ℕ) : ℝ) * (att n m x).toReal) /
      (2 ^ MachineSpec.width n : ℕ) ≤ (att n (m + 1) x).toReal := by
  classical
  set N := 2 ^ MachineSpec.width n
  set D := n ^ 2 + 1
  have hDN : D ≤ N := D_le_N n
  have hN : 0 < N := Nat.pos_of_ne_zero (by positivity)
  have hxD : x.val < D := x.isLt
  let x' : Fin N := ⟨x.val, lt_of_lt_of_le hxD hDN⟩
  let S := Finset.univ.filter (fun v : Fin N => ¬ v.val < D)
  have hx' : x' ∉ S := by simp [S, x', hxD]
  have hcard : N - D ≤ S.card := by
    have h1 := Finset.card_filter_add_card_filter_not (s := (Finset.univ : Finset (Fin N)))
      (fun v : Fin N => v.val < D)
    have h2 : (Finset.univ.filter (fun v : Fin N => v.val < D)).card ≤ D := by
      calc _ ≤ (Finset.range D).card := Finset.card_le_card_of_injOn (fun v => v.val)
              (fun v hv => by simpa using hv) (fun a _ b _ h => Fin.ext h)
        _ = D := Finset.card_range D
    simp only [Finset.card_univ, Fintype.card_fin] at h1
    change N - D ≤ (Finset.univ.filter (fun v : Fin N => ¬ v.val < D)).card
    omega
  let g : Fin N → ENNReal := fun v =>
    (N : ENNReal)⁻¹ * (if h : v.val < D then PMF.pure (⟨v.val, h⟩ : Point n) else att n m) x
  have hsum : (att n (m + 1) x) = ∑ v, g v := by
    rw [att_succ, PMF.bind_apply, tsum_fintype]
    simp only [Probability.PMF.uniformOfFintype_apply, Fintype.card_fin, g]
    rfl
  have hge : g x' + ∑ v ∈ S, g v ≤ ∑ v, g v := by
    rw [← Finset.sum_insert hx']
    exact Finset.sum_le_sum_of_subset (Finset.subset_univ _)
  have hgx : g x' = (N : ENNReal)⁻¹ := by
    simp [g, x', hxD]
  have hgS : ∀ v ∈ S, g v = (N : ENNReal)⁻¹ * att n m x := by
    intro v hv
    simp only [S, Finset.mem_filter, Finset.mem_univ, true_and] at hv
    simp [g, hv]
  rw [Finset.sum_congr rfl hgS, Finset.sum_const, hgx, ← hsum] at hge
  have hfin : att n (m + 1) x ≠ ⊤ := PMF.apply_ne_top _ _
  have := ENNReal.toReal_mono hfin hge
  have hi : (N : ENNReal)⁻¹ ≠ ⊤ := ENNReal.inv_ne_top.mpr (by exact_mod_cast hN.ne')
  have hs : S.card • ((N : ENNReal)⁻¹ * att n m x) ≠ ⊤ := by
    rw [nsmul_eq_mul]
    exact ENNReal.mul_ne_top (ENNReal.natCast_ne_top _) (ENNReal.mul_ne_top hi (PMF.apply_ne_top _ _))
  rw [ENNReal.toReal_add hi hs,
    nsmul_eq_mul, ENNReal.toReal_mul, ENNReal.toReal_mul, ENNReal.toReal_inv] at this
  simp only [ENNReal.toReal_natCast] at this
  have hP : 0 ≤ (att n m x).toReal := ENNReal.toReal_nonneg
  have hNr : (0 : ℝ) < N := by exact_mod_cast hN
  rw [div_le_iff₀ hNr]
  have hc : ((N : ℝ) - D) ≤ S.card := by
    have : ((N - D : ℕ) : ℝ) ≤ S.card := by exact_mod_cast hcard
    rwa [Nat.cast_sub hDN] at this
  calc 1 + ((N : ℝ) - D) * (att n m x).toReal ≤ 1 + S.card * (att n m x).toReal := by
        gcongr
    _ = ((N : ℝ)⁻¹ + S.card * ((N : ℝ)⁻¹ * (att n m x).toReal)) * N := by
        field_simp
    _ ≤ _ := by gcongr

theorem step_alg (N D : ℝ) (m : ℕ) (hN : N ≠ 0) (hD : D ≠ 0) :
    (1 - ((N - D) / N) ^ (m + 1)) / D = (1 + (N - D) * ((1 - ((N - D) / N) ^ m) / D)) / N := by
  rw [pow_succ]
  field_simp
  ring

/-- The miss probability of one attempt. -/
noncomputable def miss : ℝ :=
  (((2 ^ MachineSpec.width n : ℕ) : ℝ) - (n ^ 2 + 1 : ℕ)) / (2 ^ MachineSpec.width n : ℕ)

theorem att_lower (m : ℕ) (x : Point n) :
    (1 - miss n ^ m) / (n ^ 2 + 1 : ℕ) ≤ (att n m x).toReal := by
  induction m with
  | zero => simp
  | succ m ih =>
    refine le_trans ?_ (att_succ_ge n m x)
    have hDN : ((n ^ 2 + 1 : ℕ) : ℝ) ≤ (2 ^ MachineSpec.width n : ℕ) := by
      exact_mod_cast D_le_N n
    have hD : (0 : ℝ) < (n ^ 2 + 1 : ℕ) := by positivity
    have hN : (0 : ℝ) < (2 ^ MachineSpec.width n : ℕ) := lt_of_lt_of_le hD hDN
    calc (1 - miss n ^ (m + 1)) / (n ^ 2 + 1 : ℕ) =
        (1 + (((2 ^ MachineSpec.width n : ℕ) : ℝ) - (n ^ 2 + 1 : ℕ)) *
          ((1 - miss n ^ m) / (n ^ 2 + 1 : ℕ))) / (2 ^ MachineSpec.width n : ℕ) :=
          step_alg _ _ m hN.ne' hD.ne'
      _ ≤ _ := by gcongr

theorem miss_nonneg : 0 ≤ miss n := by
  unfold miss
  have hDN : ((n ^ 2 + 1 : ℕ) : ℝ) ≤ (2 ^ MachineSpec.width n : ℕ) := by exact_mod_cast D_le_N n
  apply div_nonneg <;> [linarith; positivity]

theorem miss_le_half (hn : 0 < n) : miss n ≤ 1 / 2 := by
  unfold miss
  have h := N_le_two_D n hn
  have h' : ((2 ^ MachineSpec.width n : ℕ) : ℝ) ≤ 2 * (n ^ 2 + 1 : ℕ) := by exact_mod_cast h
  have hD : (0 : ℝ) < (n ^ 2 + 1 : ℕ) := by positivity
  have hN : (0 : ℝ) < (2 ^ MachineSpec.width n : ℕ) := by positivity
  rw [div_le_iff₀ hN]
  linarith

theorem samplePoint_lower (hn : 0 < n) (x : Point n) :
    ENNReal.ofReal (1 - (1 / 2) ^ n) * Probability.PMF.uniformOfFintype (Point n) x ≤
      ProbComp.eval (samplePoint n) x := by
  rw [eval_samplePoint, Probability.PMF.uniformOfFintype_apply, Fintype.card_fin]
  have hD : (0 : ℝ) < (n ^ 2 + 1 : ℕ) := by positivity
  have hq : miss n ^ n ≤ (1 / 2) ^ n :=
    pow_le_pow_left₀ (miss_nonneg n) (miss_le_half n hn) n
  have hb : (1 - (1 / 2 : ℝ) ^ n) / (n ^ 2 + 1 : ℕ) ≤ (att n n x).toReal :=
    le_trans (by gcongr) (att_lower n n x)
  have e : ENNReal.ofReal (1 - (1 / 2) ^ n) * ((n ^ 2 + 1 : ℕ) : ENNReal)⁻¹ =
      ENNReal.ofReal ((1 - (1 / 2 : ℝ) ^ n) / (n ^ 2 + 1 : ℕ)) := by
    rw [ENNReal.ofReal_div_of_pos hD, ENNReal.ofReal_natCast]
    exact (div_eq_mul_inv _ _).symm
  rw [e]
  exact (ENNReal.ofReal_le_iff_le_toReal (PMF.apply_ne_top _ _)).mpr hb

theorem samplePoints_lower (hn : 0 < n) (xs : Points n) :
    ENNReal.ofReal (1 - (1 / 2) ^ n) ^ n * Probability.PMF.uniformOfFintype (Points n) xs ≤
      ProbComp.eval (samplePoints n) xs := by
  classical
  rw [samplePoints, ProbComp.eval_replicateFin, ← Probability.PMF.pi_uniformOfFintype,
    Probability.PMF.pi_apply, Probability.PMF.pi_apply]
  have : ENNReal.ofReal (1 - (1 / 2) ^ n) ^ n =
      ∏ _i : Fin n, ENNReal.ofReal (1 - (1 / 2) ^ n) := by simp
  rw [this, ← Finset.prod_mul_distrib]
  exact Finset.prod_le_prod fun i _ => samplePoint_lower n hn (xs i)

end Sampling

/-! ### The bound -/

/-- `card_keys_ne_abort` with slack: from `n = 500` on, the keys differ in at most `463/960` of
the worlds (the proof of `card_keys_ne_abort`, with its constants kept). -/
theorem card_keys_ne_abort_slack {n : ℕ} (hn : 500 ≤ n) :
    (Finset.univ.filter (fun w : World n =>
      aliceKey w.1 w.2.1 w.2.2 ≠ bobKey' w.1 w.2.1 w.2.2)).card * 960 ≤
        463 * Fintype.card (World n) := by
  classical
  set A := Finset.univ.filter (fun w : World n => aliceKey w.1 w.2.1 w.2.2 ≠ bobKey' w.1 w.2.1 w.2.2)
  set N := Finset.univ.filter (fun w : World n => ∀ i j, w.2.1 i ≠ w.2.2 j)
  set F := Finset.univ.filter (fun w : World n => ∃ i j, collides i j w)
  set q := (Finset.univ.filter (fun xs : Points n => 20 ≤ (repeats xs).card)).card
  set D := n ^ 2 + 1
  set T := Fintype.card (Table n)
  have hW : Fintype.card (World n) = T * (D ^ n * D ^ n) := by
    simp [World, Fintype.card_prod, T, D]
  have hA : A.card ≤ N.card + F.card := by
    refine (Finset.card_le_card fun w hw => ?_).trans (Finset.card_union_le N F)
    simp only [A, Finset.mem_filter, Finset.mem_univ, true_and] at hw
    rcases disjoint_or_collision hw with h | h
    · exact Finset.mem_union_left _ (by simpa [N] using h)
    · refine Finset.mem_union_right _ ?_
      simp only [F, Finset.mem_filter, Finset.mem_univ, true_and]
      exact h
  have hN := card_disjoint_le n 20
  have hq : q * 20 ≤ D ^ n := card_many_repeats 20
  have hr := abort_tail hn
  have hF : F.card * 64 ≤ Fintype.card (World n) := by
    have h1 := card_collision_mul n
    have h2 := sixty_four_mul_sq_le_card_tag n
    have hpos : 0 < n ^ 2 := by positivity
    refine Nat.le_of_mul_le_mul_right (c := n ^ 2) ?_ hpos
    calc F.card * 64 * n ^ 2 = F.card * (64 * n ^ 2) := by ring
      _ ≤ F.card * Fintype.card (Tag n) := Nat.mul_le_mul_left _ h2
      _ ≤ n ^ 2 * Fintype.card (World n) := h1
      _ = _ := by ring
  have hN' : N.card * 960 ≤ 448 * Fintype.card (World n) := by
    rw [hW]
    calc N.card * 960 ≤ T * (q * D ^ n + D ^ n * (D + 20 - n) ^ n) * 960 :=
          Nat.mul_le_mul_right _ hN
      _ = T * (D ^ n * (q * 20) * 48 + D ^ n * ((D + 20 - n) ^ n * 12) * 80) := by ring
      _ ≤ T * (D ^ n * D ^ n * 48 + D ^ n * (5 * D ^ n) * 80) := by gcongr
      _ = _ := by ring
  clear_value A N F q D T
  linarith

/-- The keys differ with probability at most `463/960` over uniform points and a uniform table. -/
theorem uniform_keys_ne {n : ℕ} (hn : 500 ≤ n) :
    (((Probability.PMF.uniformOfFintype (Points n)).bind fun xs =>
      (Probability.PMF.uniformOfFintype (Points n)).bind fun ys =>
        (Probability.PMF.uniformOfFintype (Table n)).map
          fun f => decide (aliceKey f xs ys ≠ bobKey' f xs ys)) true).toReal ≤ 463 / 960 := by
  classical
  have e : ((Probability.PMF.uniformOfFintype (Points n)).bind fun xs =>
      (Probability.PMF.uniformOfFintype (Points n)).bind fun ys =>
        (Probability.PMF.uniformOfFintype (Table n)).map
          fun f => decide (aliceKey f xs ys ≠ bobKey' f xs ys)) =
      (do
        let f ← Probability.PMF.uniformOfFintype (Table n)
        let xs ← Probability.PMF.uniformOfFintype (Points n)
        let ys ← Probability.PMF.uniformOfFintype (Points n)
        pure (decide (aliceKey f xs ys ≠ bobKey' f xs ys)) : PMF Bool) := by
    simp only [Probability.PMF.monad_bind_eq_bind, Probability.PMF.monad_pure_eq_pure]
    calc _ = (Probability.PMF.uniformOfFintype (Points n)).bind fun xs =>
          (Probability.PMF.uniformOfFintype (Table n)).bind fun f =>
            (Probability.PMF.uniformOfFintype (Points n)).bind fun ys =>
              PMF.pure (decide (aliceKey f xs ys ≠ bobKey' f xs ys)) :=
          congrArg _ (funext fun xs => PMF.bind_comm _ _ _)
      _ = _ := PMF.bind_comm _ _ _
  rw [e, sample_eq_map n (fun f xs ys => decide (aliceKey f xs ys ≠ bobKey' f xs ys)),
    ← PMF.toOuterMeasure_apply_singleton, PMF.toOuterMeasure_map_apply,
    Probability.PMF.toOuterMeasure_uniformOfFintype_toReal,
    div_le_div_iff₀ (by exact_mod_cast Fintype.card_pos) (by norm_num)]
  have h := card_keys_ne_abort_slack hn
  have e' : (Finset.univ.filter (· ∈ (fun w : World n =>
      decide (aliceKey w.1 w.2.1 w.2.2 ≠ bobKey' w.1 w.2.1 w.2.2)) ⁻¹' {true})) =
      Finset.univ.filter (fun w : World n =>
        aliceKey w.1 w.2.1 w.2.2 ≠ bobKey' w.1 w.2.1 w.2.2) := by
    ext w; simp
  rw [e']
  exact_mod_cast h

theorem bind_lower {α β : Type} {μ ν : PMF α} {K K' : α → PMF β} {c c' : ENNReal}
    (hμ : ∀ a, c * ν a ≤ μ a) (hK : ∀ a b, c' * K' a b ≤ K a b) (b : β) :
    c * c' * (ν.bind K') b ≤ (μ.bind K) b := by
  rw [PMF.bind_apply, PMF.bind_apply, ← ENNReal.tsum_mul_left]
  refine Summable.tsum_le_tsum (fun a => ?_) CompleteLattice.summable
    CompleteLattice.summable
  calc c * c' * (ν a * K' a b) = (c * ν a) * (c' * K' a b) := by ring
    _ ≤ μ a * K a b := mul_le_mul' (hμ a) (hK a b)

theorem pmf_true (μ : PMF Bool) : (μ true).toReal = 1 - (μ false).toReal := by
  have h := μ.tsum_coe
  rw [tsum_fintype, Fintype.sum_bool] at h
  have := congrArg ENNReal.toReal h
  rw [ENNReal.toReal_add (PMF.apply_ne_top _ _) (PMF.apply_ne_top _ _)] at this
  simp only [ENNReal.toReal_one] at this
  linarith

theorem two_pow_ge {n : ℕ} (hn : 500 ≤ n) : 200 * n ≤ 2 ^ n := by
  have h1 := Nat.lt_two_pow_self (n := n - 8)
  have e : 2 ^ n = 2 ^ 8 * 2 ^ (n - 8) := by rw [← pow_add]; congr 1; omega
  rw [e]
  omega

/-- **Correctness from `N₀` on**, with the honest (rejection-sampled) points. -/
theorem honest_bound {n : ℕ} (hn : 500 ≤ n) :
    (((ProbComp.eval (samplePoints n)).bind fun xs => (ProbComp.eval (samplePoints n)).bind
      fun ys => (Probability.PMF.uniformOfFintype (Table n)).map
        fun f => decide (aliceKey f xs ys ≠ bobKey' f xs ys)) true).toReal ≤ 1 / 2 := by
  have hn0 : 0 < n := by omega
  set a := ENNReal.ofReal (1 - (1 / 2) ^ n) ^ n
  let M : Points n → Points n → PMF Bool := fun xs ys =>
    (Probability.PMF.uniformOfFintype (Table n)).map
      fun f => decide (aliceKey f xs ys ≠ bobKey' f xs ys)
  have inner : ∀ xs b, a * 1 *
      ((Probability.PMF.uniformOfFintype (Points n)).bind fun ys => M xs ys) b ≤
        ((ProbComp.eval (samplePoints n)).bind fun ys => M xs ys) b := fun xs b =>
    bind_lower (K := fun ys => M xs ys) (K' := fun ys => M xs ys)
      (fun ys => samplePoints_lower n hn0 ys) (fun ys b => by rw [one_mul]) b
  have hb := bind_lower (c := a) (c' := a * 1)
    (K := fun xs => (ProbComp.eval (samplePoints n)).bind fun ys => M xs ys)
    (K' := fun xs => (Probability.PMF.uniformOfFintype (Points n)).bind fun ys => M xs ys)
    (fun xs => samplePoints_lower n hn0 xs) inner false
  have hU := uniform_keys_ne hn
  rw [pmf_true] at hU ⊢
  have hfin : ∀ (μ : PMF Bool) b, μ b ≠ ⊤ := fun μ b => PMF.apply_ne_top μ b
  have hr := ENNReal.toReal_mono (hfin _ _) hb
  rw [mul_one, ENNReal.toReal_mul, ENNReal.toReal_mul] at hr
  simp only [M] at hr
  have hε1 : (1 / 2 : ℝ) ^ n ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
  have ha : a.toReal = (1 - (1 / 2) ^ n) ^ n := by
    simp only [a, ENNReal.toReal_pow, ENNReal.toReal_ofReal (by linarith : (0 : ℝ) ≤ 1 - (1 / 2) ^ n)]
  rw [ha] at hr
  set ε : ℝ := (1 / 2) ^ n
  have hε : 0 ≤ ε := by positivity
  have hnε : n * ε ≤ 1 / 200 := by
    have h2 : (200 * n : ℝ) ≤ 2 ^ n := by exact_mod_cast two_pow_ge hn
    have : ε = 1 / 2 ^ n := by simp [ε, one_div, inv_pow]
    rw [this, mul_one_div, div_le_div_iff₀ (by positivity) (by norm_num)]
    linarith
  have hber : 1 - n * ε ≤ (1 - ε) ^ n := by
    have := one_add_mul_le_pow (a := -ε) (by linarith) n
    simpa [sub_eq_add_neg] using this
  have hr0 : 0.995 ≤ (1 - ε) ^ n := by linarith
  set u := (((Probability.PMF.uniformOfFintype (Points n)).bind fun xs =>
      (Probability.PMF.uniformOfFintype (Points n)).bind fun ys =>
        (Probability.PMF.uniformOfFintype (Table n)).map
          fun f => decide (aliceKey f xs ys ≠ bobKey' f xs ys)) false).toReal
  have hu : 497 / 960 ≤ u := by linarith
  nlinarith

/-- **The lazy correctness target from the machine laws.** -/
theorem correctTarget_of_hasLaws (impl : ImplFam) (hL : HasLaws impl) : CorrectTarget impl := by
  intro κ
  by_cases hκ : κ < N₀
  · rw [progProb_small impl hL κ hκ]
    norm_num
  · rw [progProb_large impl hL κ hκ]
    exact honest_bound (by unfold N₀ at hκ; omega)

end SigabaNeo.MerklePuzzle.CorrectGlue
