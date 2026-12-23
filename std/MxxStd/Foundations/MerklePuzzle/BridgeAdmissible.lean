import MxxStd.Foundations.MerklePuzzle.Games

/-! # Admissibility and the join of one oracle for the `MerklePuzzle` interface

`SigabaNeoStd.Foundations.MerklePuzzle.Interface` uses `holds_join`, `mismatch_admissible`
and `recovery_admissible`.

Admissibility follows from a general fact: a script with no `require` (neither in its own steps nor
in the bodies of the game oracles it declares) never sets the `violated` flag, whatever the
adversary strategy (`admissibleS_of_noReq`).
-/

namespace SigabaNeo.MerklePuzzle.Interface

open Cslib SigabaNeo SigabaNeo.DSL SigabaNeo.Foundations

namespace NoReq

/-- An oracle body with no `require`. -/
inductive BodyNR : Body → Prop
  | answer (w : Bits) : BodyNR (.answer w)
  | invalid : BodyNR .invalid
  | fault : BodyNR .fault
  | sample (D : PMF Bits) (k : Bits → Body) : (∀ w, BodyNR (k w)) → BodyNR (.sample D k)
  | log (i : ℕ) (k : List (Bits × Bits) → Body) : (∀ l, BodyNR (k l)) → BodyNR (.log i k)
  | getVar (i : ℕ) (k : Bits → Body) : (∀ w, BodyNR (k w)) → BodyNR (.getVar i k)
  | setVar (i : ℕ) (v : Bits) (k : Body) : BodyNR k → BodyNR (.setVar i v k)
  | call (f : Ext → StateT (List ExtEntry) PMF Bits) (k : Bits → Body) :
      (∀ w, BodyNR (k w)) → BodyNR (.call f k)

/-- A script with no `require`, in its steps or in the bodies of its game oracles. -/
inductive ProgNR {α : Type} : Prog α → Prop
  | done (a : α) : ProgNR (.done a)
  | lose : ProgNR .lose
  | fault : ProgNR .fault
  | ignore : ProgNR .ignore
  | sample (D : PMF Bits) (k : Bits → Prog α) : (∀ w, ProgNR (k w)) → ProgNR (.sample D k)
  | send (w : Bits) (k : Prog α) : ProgNR k → ProgNR (.send w k)
  | receive (k : Bits → Prog α) : (∀ w, ProgNR (k w)) → ProgNR (.receive k)
  | oracle (m : Bool) (b : Bits → Body) (k : Prog α) :
      (∀ q, BodyNR (b q)) → ProgNR k → ProgNR (.oracle m b k)
  | close (i : ℕ) (k : Prog α) : ProgNR k → ProgNR (.close i k)
  | log (i : ℕ) (k : List (Bits × Bits) → Prog α) : (∀ l, ProgNR (k l)) → ProgNR (.log i k)
  | query (i : ℕ) (q : Bits) (k : Bits → Prog α) : (∀ w, ProgNR (k w)) → ProgNR (.query i q k)
  | newVar (v : Bits) (k : Prog α) : ProgNR k → ProgNR (.newVar v k)
  | getVar (i : ℕ) (k : Bits → Prog α) : (∀ w, ProgNR (k w)) → ProgNR (.getVar i k)
  | setVar (i : ℕ) (v : Bits) (k : Prog α) : ProgNR k → ProgNR (.setVar i v k)
  | call (f : Ext → StateT (List ExtEntry) PMF Bits) (k : Bits → Prog α) :
      (∀ w, ProgNR (k w)) → ProgNR (.call f k)

/-- No `require` has failed, and every declared game oracle has a body with no `require`. -/
def CtxOK (c : Ctx) : Prop := c.violated = false ∧ ∀ o ∈ c.oracles, ∀ q, BodyNR (o.body q)

/-- The invariant of the challenger's state. -/
def GSOK {α : Type} (s : GameState α) : Prop := ProgNR s.cont ∧ CtxOK s.ctx

theorem mem_modify {β : Type} {l : List β} {i : ℕ} {f : β → β} {o : β} (h : o ∈ l.modify i f) :
    o ∈ l ∨ ∃ o' ∈ l, o = f o' := by
  obtain ⟨j, hj⟩ := List.mem_iff_getElem?.mp h
  rw [List.getElem?_modify] at hj
  cases hl : l[j]? with
  | none => simp [hl] at hj
  | some a =>
    rw [hl] at hj
    have ha : a ∈ l := List.mem_of_getElem? hl
    by_cases hij : i = j
    · simp [hij] at hj
      exact Or.inr ⟨a, ha, hj.symm⟩
    · simp [hij] at hj
      exact Or.inl (hj ▸ ha)

theorem CtxOK.modify {c : Ctx} (hc : CtxOK c) (i : ℕ) (f : OracleState → OracleState)
    (hf : ∀ o, (f o).body = o.body) : CtxOK { c with oracles := c.oracles.modify i f } := by
  refine ⟨hc.1, fun o ho q => ?_⟩
  rcases mem_modify ho with ho | ⟨o', ho', rfl⟩
  · exact hc.2 o ho q
  · rw [hf]; exact hc.2 o' ho' q

theorem eval_ok {b : Body} (hb : BodyNR b) :
    ∀ c, CtxOK c → ∀ r ∈ (b.eval c).support, CtxOK r.2 := by
  induction hb with
  | answer w =>
    intro c hc r hr
    simp only [Body.eval, PMF.support_pure, Set.mem_singleton_iff] at hr
    subst hr; exact hc
  | invalid =>
    intro c hc r hr
    simp only [Body.eval, PMF.support_pure, Set.mem_singleton_iff] at hr
    subst hr; exact hc
  | fault =>
    intro c hc r hr
    simp only [Body.eval, PMF.support_pure, Set.mem_singleton_iff] at hr
    subst hr; exact hc
  | sample D k _ ih =>
    intro c hc r hr
    simp only [Body.eval, PMF.mem_support_bind_iff] at hr
    obtain ⟨w, _, hr⟩ := hr
    exact ih w c hc r hr
  | log i k _ ih =>
    intro c hc r hr
    simp only [Body.eval] at hr
    exact ih _ c hc r hr
  | getVar i k _ ih =>
    intro c hc r hr
    simp only [Body.eval] at hr
    exact ih _ c hc r hr
  | setVar i v k _ ih =>
    intro c hc r hr
    simp only [Body.eval] at hr
    refine ih _ ?_ r hr
    exact hc
  | call f k _ ih =>
    intro c hc r hr
    simp only [Body.eval, PMF.mem_support_bind_iff] at hr
    obtain ⟨r', hr', hr⟩ := hr
    refine ih _ r'.2 ?_ r hr
    simp only [Ctx.step, PMF.mem_support_map_iff] at hr'
    obtain ⟨x, _, rfl⟩ := hr'
    exact hc

theorem ask_ok {c : Ctx} (hc : CtxOK c) (i : ℕ) (q : Bits) :
    ∀ r ∈ (c.ask i q).support, CtxOK r.2 := by
  intro r hr
  unfold Ctx.ask at hr
  split at hr
  · simp only [PMF.support_pure, Set.mem_singleton_iff] at hr
    subst hr; exact hc
  · rename_i o ho
    have hbo : ∀ q, BodyNR (o.body q) := hc.2 o (List.mem_of_getElem? ho)
    split at hr
    · simp only [PMF.support_pure, Set.mem_singleton_iff] at hr
      subst hr; exact hc
    · simp only [PMF.mem_support_map_iff] at hr
      obtain ⟨r', hr', rfl⟩ := hr
      have h' := eval_ok (hbo q) c hc r' hr'
      split
      · exact h'
      · exact ⟨h'.1, h'.2⟩

theorem advance_ok {α : Type} {p : Prog α} (hp : ProgNR p) :
    ∀ c, CtxOK c → ∀ r ∈ (Prog.advance p c).support, ProgNR r.2.1 ∧ CtxOK r.2.2 := by
  induction hp with
  | done a =>
    intro c hc r hr
    simp only [Prog.advance, PMF.support_pure, Set.mem_singleton_iff] at hr
    subst hr; exact ⟨.done a, hc⟩
  | lose =>
    intro c hc r hr
    simp only [Prog.advance, PMF.support_pure, Set.mem_singleton_iff] at hr
    subst hr; exact ⟨.lose, hc⟩
  | fault =>
    intro c hc r hr
    simp only [Prog.advance, PMF.support_pure, Set.mem_singleton_iff] at hr
    subst hr; exact ⟨.fault, hc⟩
  | ignore =>
    intro c hc r hr
    simp only [Prog.advance, PMF.support_pure, Set.mem_singleton_iff] at hr
    subst hr; exact ⟨.lose, hc⟩
  | sample D k _ ih =>
    intro c hc r hr
    simp only [Prog.advance, PMF.mem_support_bind_iff] at hr
    obtain ⟨w, _, hr⟩ := hr
    exact ih w c hc r hr
  | send w k _ ih =>
    intro c hc r hr
    simp only [Prog.advance, PMF.mem_support_map_iff] at hr
    obtain ⟨r', hr', rfl⟩ := hr
    exact ih c hc r' hr'
  | receive k hk _ =>
    intro c hc r hr
    simp only [Prog.advance, PMF.support_pure, Set.mem_singleton_iff] at hr
    subst hr; exact ⟨.receive k hk, hc⟩
  | oracle m b k hb _ ih =>
    intro c hc r hr
    simp only [Prog.advance] at hr
    refine ih _ ?_ r hr
    refine ⟨hc.1, fun o ho q => ?_⟩
    rcases List.mem_append.mp ho with ho | ho
    · exact hc.2 o ho q
    · simp only [List.mem_singleton] at ho
      subst ho; exact hb q
  | close i k _ ih =>
    intro c hc r hr
    simp only [Prog.advance] at hr
    refine ih _ ?_ r hr
    exact hc.modify i _ fun _ => rfl
  | log i k _ ih =>
    intro c hc r hr
    simp only [Prog.advance] at hr
    exact ih _ c hc r hr
  | query i q k _ ih =>
    intro c hc r hr
    simp only [Prog.advance, PMF.mem_support_bind_iff] at hr
    obtain ⟨r', hr', hr⟩ := hr
    exact ih _ r'.2 (ask_ok hc i q r' hr') r hr
  | newVar v k _ ih =>
    intro c hc r hr
    simp only [Prog.advance] at hr
    refine ih _ ?_ r hr
    exact ⟨hc.1, hc.2⟩
  | getVar i k _ ih =>
    intro c hc r hr
    simp only [Prog.advance] at hr
    exact ih _ c hc r hr
  | setVar i v k _ ih =>
    intro c hc r hr
    simp only [Prog.advance] at hr
    refine ih _ ?_ r hr
    exact ⟨hc.1, hc.2⟩
  | call f k _ ih =>
    intro c hc r hr
    simp only [Prog.advance, PMF.mem_support_bind_iff] at hr
    obtain ⟨r', hr', hr⟩ := hr
    refine ih _ r'.2 ?_ r hr
    simp only [Ctx.step, PMF.mem_support_map_iff] at hr'
    obtain ⟨x, _, rfl⟩ := hr'
    exact hc

theorem drain_ok {α : Type} {p : Prog α} (hp : ProgNR p) :
    ∀ out c, CtxOK c → ∀ r ∈ (Prog.drain p out c).support, CtxOK r.2 := by
  induction hp with
  | done a =>
    intro out c hc r hr
    simp only [Prog.drain, PMF.support_pure, Set.mem_singleton_iff] at hr
    subst hr; exact hc
  | lose =>
    intro out c hc r hr
    simp only [Prog.drain, PMF.support_pure, Set.mem_singleton_iff] at hr
    subst hr; exact hc
  | fault =>
    intro out c hc r hr
    simp only [Prog.drain, PMF.support_pure, Set.mem_singleton_iff] at hr
    subst hr; exact hc
  | ignore =>
    intro out c hc r hr
    simp only [Prog.drain, PMF.support_pure, Set.mem_singleton_iff] at hr
    subst hr; exact hc
  | sample D k _ ih =>
    intro out c hc r hr
    simp only [Prog.drain, PMF.mem_support_bind_iff] at hr
    obtain ⟨w, _, hr⟩ := hr
    exact ih w out c hc r hr
  | send w k _ ih =>
    intro out c hc r hr
    simp only [Prog.drain] at hr
    exact ih out c hc r hr
  | receive k _ ih =>
    intro out c hc r hr
    simp only [Prog.drain] at hr
    exact ih out [] c hc r hr
  | oracle m b k hb _ ih =>
    intro out c hc r hr
    simp only [Prog.drain] at hr
    refine ih out _ ?_ r hr
    refine ⟨hc.1, fun o ho q => ?_⟩
    rcases List.mem_append.mp ho with ho | ho
    · exact hc.2 o ho q
    · simp only [List.mem_singleton] at ho
      subst ho; exact hb q
  | close i k _ ih =>
    intro out c hc r hr
    simp only [Prog.drain] at hr
    refine ih out _ ?_ r hr
    exact hc.modify i _ fun _ => rfl
  | log i k _ ih =>
    intro out c hc r hr
    simp only [Prog.drain] at hr
    exact ih _ out c hc r hr
  | query i q k _ ih =>
    intro out c hc r hr
    simp only [Prog.drain, PMF.mem_support_bind_iff] at hr
    obtain ⟨r', hr', hr⟩ := hr
    exact ih _ out r'.2 (ask_ok hc i q r' hr') r hr
  | newVar v k _ ih =>
    intro out c hc r hr
    simp only [Prog.drain] at hr
    refine ih out _ ?_ r hr
    exact ⟨hc.1, hc.2⟩
  | getVar i k _ ih =>
    intro out c hc r hr
    simp only [Prog.drain] at hr
    exact ih _ out c hc r hr
  | setVar i v k _ ih =>
    intro out c hc r hr
    simp only [Prog.drain] at hr
    refine ih out _ ?_ r hr
    exact ⟨hc.1, hc.2⟩
  | call f k _ ih =>
    intro out c hc r hr
    simp only [Prog.drain, PMF.mem_support_bind_iff] at hr
    obtain ⟨r', hr', hr⟩ := hr
    refine ih _ out r'.2 ?_ r hr
    simp only [Ctx.step, PMF.mem_support_map_iff] at hr'
    obtain ⟨x, _, rfl⟩ := hr'
    exact hc

theorem handler_ok {α : Type} {ops : ℕ} (q : Fin ops × Bits) (s : GameState α) (hs : GSOK s) :
    ∀ a s', (a, s') ∈ (handler q s).support → GSOK s' := by
  intro a s' h
  unfold handler at h
  split_ifs at h with h0 h1
  · split at h
    · rename_i k hk
      have hkn : ∀ w, ProgNR (k w) := by
        have := hs.1; rw [hk] at this; cases this; assumption
      split at h
      · simp only [PMF.support_pure, Set.mem_singleton_iff, Prod.mk.injEq] at h
        rw [h.2]; exact hs
      · rename_i p hp _
        simp only [PMF.mem_support_map_iff] at h
        obtain ⟨r, hr, hre⟩ := h
        simp only [Prod.mk.injEq] at hre
        rw [← hre.2]
        exact advance_ok (hkn q.2) s.ctx hs.2 r hr
    · simp only [PMF.support_pure, Set.mem_singleton_iff, Prod.mk.injEq] at h
      rw [h.2]; exact hs
  · unfold answerExt at h
    simp only [PMF.mem_support_map_iff] at h
    obtain ⟨r, _, hre⟩ := h
    simp only [Prod.mk.injEq] at hre
    rw [← hre.2]
    exact ⟨hs.1, hs.2.1, hs.2.2⟩
  · unfold answerOracle at h
    split at h
    · simp only [PMF.support_pure, Set.mem_singleton_iff, Prod.mk.injEq] at h
      rw [h.2]; exact hs
    · rename_i o ho
      have hbo : ∀ q, BodyNR (o.body q) := hs.2.2 o (List.mem_of_getElem? ho)
      split_ifs at h
      · simp only [PMF.support_pure, Set.mem_singleton_iff, Prod.mk.injEq] at h
        rw [h.2]; exact hs
      all_goals
        split at h
        · simp only [PMF.support_pure, Set.mem_singleton_iff, Prod.mk.injEq] at h
          rw [h.2]; exact hs
        · simp only [PMF.mem_support_map_iff] at h
          obtain ⟨r, hr, hre⟩ := h
          have h' := eval_ok (hbo _) s.ctx hs.2 r hr
          split at hre
          · simp only [Prod.mk.injEq] at hre
            rw [← hre.2]; exact ⟨hs.1, h'⟩
          · simp only [Prod.mk.injEq] at hre
            rw [← hre.2]
            exact ⟨hs.1, h'.modify _ _ fun _ => rfl⟩

theorem finish_ok {α : Type} (o : Bits × GameState α) (ho : GSOK o.2) :
    ∀ r ∈ (finish o).support, CtxOK r.ctx := by
  intro r hr
  unfold finish at hr
  split at hr
  · rename_i k hk
    have hkn : ∀ w, ProgNR (k w) := by
      have := ho.1; rw [hk] at this; cases this; assumption
    simp only [PMF.mem_support_map_iff] at hr
    obtain ⟨e, he, rfl⟩ := hr
    exact drain_ok (hkn o.1) [] o.2.ctx ho.2 e he
  · simp only [PMF.support_pure, Set.mem_singleton_iff] at hr
    subst hr; exact ho.2

/-- **A script with no `require` admits every strategy.** -/
theorem admissibleS_of_noReq {α : Type} {ops : ℕ} {g : Prog α} (hg : ProgNR g) (input : Bits)
    (S : Strategy ops) (E : Ext) : g.AdmissibleS input S E := by
  intro r hr
  unfold Prog.runStrategy at hr
  simp only [PMF.mem_support_bind_iff] at hr
  obtain ⟨r₀, hr₀, o, ho, hr⟩ := hr
  have h₀ := advance_ok hg { ext := E } ⟨rfl, by simp⟩ r₀ hr₀
  have hs : GSOK (⟨r₀.2.1, r₀.2.2⟩ : GameState α) := h₀
  have ho' : GSOK o.2 :=
    ProbOracleComp.runWith_invariant handler GSOK (fun q s hs a s' h => handler_ok q s hs a s' h)
      _ _ hs o.1 o.2 ho
  exact (finish_ok o ho' r hr).1

/-- **A script with no `require` admits every machine.** -/
theorem admissible_of_noReq {α : Type} {ops : ℕ} {g : Prog α} (hg : ProgNR g) (input : Bits)
    (A : Machine ops) (E : Ext) : g.Admissible input A E := by
  intro r hr
  rw [Prog.run_eq_runStrategy] at hr
  exact admissibleS_of_noReq hg input _ E r hr

/-! ### The typed statements have no `require` -/

theorem prog_call {α β : Type} [Outs β] (c : Call β) {k : β → Prog α} (hk : ∀ b, ProgNR (k b)) :
    ProgNR (Drawable.prog c k) := by
  cases c with
  | pure c =>
    refine .sample _ _ fun w => ?_
    split
    · exact hk _
    · exact .fault
  | ext f =>
    refine .call _ _ fun w => ?_
    split
    · exact hk _
    · exact .fault

theorem body_call {β : Type} [Outs β] (c : Call β) {k : β → Body} (hk : ∀ b, BodyNR (k b)) :
    BodyNR (Drawable.body c k) := by
  cases c with
  | pure c =>
    refine .sample _ _ fun w => ?_
    split
    · exact hk _
    · exact .fault
  | ext f =>
    refine .call _ _ fun w => ?_
    split
    · exact hk _
    · exact .fault

theorem body_draw {β : Type} [HasBits β] (D : PMF β) {k : β → Body} (hk : ∀ b, BodyNR (k b)) :
    BodyNR (Drawable.body D k) := by
  refine .sample _ _ fun w => ?_
  show BodyNR (match fromBits w with | some b => k b | none => .fault)
  split
  · exact hk _
  · exact .fault

theorem body_readVar {β : Type} [HasBits β] (i : ℕ) {k : β → Body} (hk : ∀ b, BodyNR (k b)) :
    BodyNR (Body.readVar i k) := by
  refine .getVar _ _ fun w => ?_
  split
  · exact hk _
  · exact .fault

theorem body_args {β : Type} [HasBits β] {k : β → Body} (hk : ∀ b, BodyNR (k b)) (q : Bits) :
    BodyNR (Body.args k q) := by
  unfold Body.args
  split
  · exact hk _
  · exact .invalid

theorem prog_readVar {α β : Type} [HasBits β] (i : ℕ) {k : β → Prog α}
    (hk : ∀ b, ProgNR (k b)) : ProgNR (Prog.readVar i k) := by
  refine .getVar _ _ fun w => ?_
  split
  · exact hk _
  · exact .fault

end NoReq

open NoReq

theorem mismatchGame_noReq (impl : ImplFam) (κ : ℕ) : ProgNR (mismatchGame impl κ) := by
  unfold mismatchGame
  refine prog_call _ fun v => ?_
  rcases v with ⟨m₁, st⟩
  refine prog_call _ fun v => ?_
  rcases v with ⟨m₂, kB⟩
  exact prog_call _ fun _ => .done _

theorem recoveryGame_noReq (impl : ImplFam) (κ : ℕ) : ProgNR (recoveryGame impl κ) := by
  unfold recoveryGame
  refine prog_call _ fun v => ?_
  rcases v with ⟨m₁, _⟩
  refine prog_call _ fun v => ?_
  rcases v with ⟨m₂, k⟩
  refine .send _ _ (.receive _ fun w => ?_)
  unfold Prog.recvK
  split
  · exact .done _
  · exact .ignore

/-! ### The lemmas -/

/-- Implementations side by side with no second oracle: the first answers as on its own. -/
theorem append_zero_apply {a : ℕ} (I : OracleImpl a) (K : OracleImpl 0) (L : List ExtEntry)
    (j : ℕ) (hj : j < a) (x : Bits) :
    I.append K (L.filterMap fun e => if h : e.1 < a + 0 then some (⟨e.1, h⟩, e.2) else none)
        (⟨j, hj⟩, x) =
      I (L.filterMap fun e => if h : e.1 < a then some (⟨e.1, h⟩, e.2) else none) (⟨j, hj⟩, x) := by
  have hc : ∀ (k : ℕ) (hk : k < a), (⟨k, hk⟩ : Fin (a + 0)) = Fin.castAdd 0 ⟨k, hk⟩ :=
    fun _ _ => rfl
  unfold OracleImpl.append
  dsimp only
  rw [hc j hj, Fin.addCases_left]
  congr 1
  unfold OracleImpl.leftPart
  rw [List.filterMap_filterMap]
  apply List.filterMap_congr
  intro e _
  by_cases he : e.1 < a
  · rw [dite_eq_left (show e.1 < a + 0 from he)]
    simp only [Option.bind_some]
    rw [hc e.1 he, Fin.addCases_left, dite_eq_left he]
  · rw [dite_eq_right (show ¬ e.1 < a + 0 from he), dite_eq_right he]
    rfl

/-- **The join of one oracle.** A family satisfying the properties of `O` is a family satisfying
those of `RandomOracle`, seen alike by every public query. -/
theorem holds_join (I : ℕ → OracleImpl O.ops) (hI : O.Holds I) :
    ∃ J : ℕ → OracleImpl 2, RO.Holds J ∧
      ∀ κ (q : Fin O.ops × Bits), pubQuery (Ext.of O (I κ)) q = pubQuery (roExt (J κ)) q := by
  obtain ⟨J, K, hJ, _, rfl⟩ := hI
  refine ⟨J, hJ, fun κ q => ?_⟩
  funext log
  rcases q with ⟨i, x⟩
  have hi : i.val < 2 := i.isLt
  have hi' : i.val < O.ops := i.isLt
  have hP : O.isPublic ⟨i.val, hi'⟩ = ![true, false] ⟨i.val, hi⟩ := by
    rcases i with ⟨_ | _ | j, hj⟩
    · rfl
    · rfl
    · exact absurd hi (by simp)
  simp only [pubQuery, Ext.query, Ext.of, roExt, Ext.ofImpl]
  rw [dite_eq_left hi', dite_eq_left hi, dite_eq_left hi', dite_eq_left hi, hP]
  simp only [hi, hi', true_and, Bool.false_eq_true, false_or]
  split_ifs
  · congr 1
    exact append_zero_apply (J κ) (K κ) log i.val hi x
  · rfl

/-- No `require`: every adversary is admissible for `KeyMismatch`. -/
theorem mismatch_admissible (impl : ImplFam) (κ : ℕ) (A : Machine (1 + O.ops + 0))
    (E : Ext) : (mismatchGame impl κ).Admissible (pw κ) A E :=
  admissible_of_noReq (mismatchGame_noReq impl κ) _ A E

/-- No `require`: every adversary is admissible for `KeyRecovery`. -/
theorem recovery_admissible (impl : ImplFam) (κ : ℕ) (A : Machine (1 + O.ops + 0))
    (E : Ext) : (recoveryGame impl κ).Admissible (pw κ) A E :=
  admissible_of_noReq (recoveryGame_noReq impl κ) _ A E

end SigabaNeo.MerklePuzzle.Interface
