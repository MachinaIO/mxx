import MxxImplFHEBgv.Correct
import MxxImplFHEBgv.SecurityLaws
import MxxImplFHEBgv.SecurityCommon

/-!
# Standard-Model IND-CPA Security of Leveled RNS-BGV (`MxxImplFHEBgv.Security`)

Proves `PublicKeyFHE.IndCPASecure` at `growth(2 ^ κ)` for `bgvImpl` from the two standard-model
assumptions registered in `MxxFHEPrimitive.BgvFHE`:
1. `CircRLWE`: `GeneralCircularRLWE.Game (bgvCircParams κ)` at `growth(2 ^ (32 * κ))`,
2. `EncRLWE`: `RingLWE.Game (bgvEncParams κ)` at `growth(2 ^ (32 * κ))`.

The reduction has zero statistical loss across two hybrids:
- **Hybrid 0** (real IND-CPA): `(pk, evk) ← KeyGen`, `base ← encBaseLaw κ pk`.
- **Hybrid 1** (`CircRLWE` ideal): `(pk, evk) ← Uniform`, `base ← encBaseLaw κ pk`.
- **Hybrid 2** (`EncRLWE` ideal): `(pk, evk) ← Uniform`, `base ← Uniform` (`Adv = 0` identically).

Each distinguisher composes `prependWordMachine`, a `PolyRandMachine` preprocessor,
`LatticeIR.inlineOracleClip` with query-length-guarded routines (`guardQueryLen`), and
`SigabaNeo.Inline.outputMachine`, paying total cost `≤ poly(κ) * (2 ^ κ) ^ 3 * A.cost`.
-/

namespace MxxImplFHEBgv

open MxxFHEPrimitive SigabaNeo SigabaNeo.DSL SigabaNeo.Lattices SigabaNeo.Inline
open LatticeIR Cslib Cslib.Probability Turing MultiTapeMachine MultiTapeTM
open Filter Topology

private theorem neZero_pow2 (k : ℕ) : NeZero (2 ^ k) := ⟨by positivity⟩
local instance (κ : ℕ) : NeZero (bgvQ κ) := neZero_pow2 (bgvWQ κ)
local instance (κ : ℕ) : NeZero (bgvP κ) := neZero_pow2 (bgvWP κ)
local instance (κ : ℕ) : NeZero (bgvQP κ) := neZero_pow2 (bgvWQP κ)

/-! ## 1. Generic `lawA` helpers: output length, bisimulation, and draw-early -/

private theorem lawA_output_length_le {kA ops : ℕ} {SA σ : Type}
    (M : MultiTapePTM kA Bool SA (Fin ops)) {x : List Bool}
    (oracle : Fin ops × List Bool → StateT σ PMF (List Bool))
    (n : ℕ) (c : Config kA Bool SA (Fin ops) x) (s : σ)
    (r : Config kA Bool SA (Fin ops) x × σ) (hr : r ∈ (lawA M oracle n c s).support) :
    r.1.tapes.output.length ≤ c.tapes.output.length + n := by
  induction n generalizing c s with
  | zero =>
    unfold lawA at hr
    rw [law_zero, PMF.mem_support_pure_iff] at hr
    subst hr; dsimp only; omega
  | succ n ih =>
    unfold lawA at hr
    cases hc : c.tapes.state with
    | none =>
      rw [law_halted _ _ _ _ _ hc, PMF.mem_support_pure_iff] at hr
      subst hr; dsimp only; omega
    | some q =>
      rw [law_succ_live _ _ _ _ _ hc] at hr
      obtain ⟨bit, -, hr⟩ := (PMF.mem_support_bind_iff _ _ _).mp hr
      cases hM : M.tr q c.tapes.inputSymbol c.tapes.workTapeSymbols c.answerSymbols bit with
      | step act sy mv =>
        rw [hM] at hr
        have h1 := ih (c.step act sy mv) s hr
        have hout : (c.step act sy mv).tapes.output.length ≤ c.tapes.output.length + 1 := by
          simp only [Config.step, Turing.Action.apply, List.length_append]
          cases act.output <;> simp
        omega
      | query o nx =>
        rw [hM] at hr
        obtain ⟨r', -, hr⟩ := (PMF.mem_support_bind_iff _ _ _).mp hr
        have h1 := ih (c.receive o nx r'.1) r'.2 hr
        have hout : (c.receive o nx r'.1).tapes.output.length = c.tapes.output.length := rfl
        omega

theorem runWith_output_length_le {ops : ℕ} {σ : Type} (A : Machine ops)
    (oracle : Fin ops × List Bool → StateT σ PMF (List Bool)) (x : List Bool) (s : σ)
    (r : List Bool × σ) (hr : r ∈ (A.runWith oracle x s).support) :
    r.1.length ≤ A.time := by
  have h1 : A.runWith oracle x s =
      (lawA A.machine oracle A.time (A.machine.initialConfig x) s).map
        (fun p => (p.1.tapes.output, p.2)) := by
    unfold Machine.runWith lawA
    rw [MultiTapePTM.runOracle_eq_map, ProbOracleComp.runWith_map]
    rfl
  rw [h1, PMF.mem_support_map_iff] at hr
  obtain ⟨p, hp, rfl⟩ := hr
  have hle := lawA_output_length_le A.machine oracle A.time (A.machine.initialConfig x) s p hp
  have hinit : (A.machine.initialConfig x).tapes.output.length = 0 := rfl
  dsimp only; omega

/-- Bisimulation of `lawA` along a state projection `π : σ₁ → σ₂`. -/
private theorem lawA_map_state {kA ops : ℕ} {SA σ₁ σ₂ : Type}
    (M : MultiTapePTM kA Bool SA (Fin ops)) {x : List Bool}
    (o₁ : Fin ops × List Bool → StateT σ₁ PMF (List Bool))
    (o₂ : Fin ops × List Bool → StateT σ₂ PMF (List Bool))
    (π : σ₁ → σ₂) (Inv : σ₁ → Prop)
    (hInv : ∀ q s, Inv s → ∀ r ∈ (o₁ q s).support, Inv r.2)
    (hstep : ∀ q s, Inv s → (o₁ q s).map (fun r => (r.1, π r.2)) = o₂ q (π s))
    (n : ℕ) (c : Config kA Bool SA (Fin ops) x) (s : σ₁) (hs : Inv s) :
    (lawA M o₁ n c s).map (fun p => (p.1, π p.2)) = lawA M o₂ n c (π s) := by
  induction n generalizing c s with
  | zero => simp [lawA, law_zero, PMF.pure_map]
  | succ n ih =>
    unfold lawA
    cases hc : c.tapes.state with
    | none => simp [law_halted _ _ _ _ _ hc, PMF.pure_map]
    | some q =>
      rw [law_succ_live _ _ _ _ _ hc, law_succ_live _ _ _ _ _ hc, PMF.map_bind]
      apply PMF.bind_congr_on_support; intro bit _
      cases hM : M.tr q c.tapes.inputSymbol c.tapes.workTapeSymbols c.answerSymbols bit with
      | step act sy mv => exact ih _ _ hs
      | query o nx =>
        simp only [stepLaw]
        rw [PMF.map_bind, ← hstep (o, (c.channels o).queryBuffer) s hs, PMF.bind_map]
        apply PMF.bind_congr_on_support; intro r hr
        exact ih _ r.2 (hInv _ s hs r hr)

/-- If an oracle ignores its state after a terminal condition, output distributions agree. -/
private theorem lawA_congr_output {kA ops : ℕ} {SA σ₁ σ₂ : Type}
    (M : MultiTapePTM kA Bool SA (Fin ops)) {x : List Bool}
    (o₁ : Fin ops × List Bool → StateT σ₁ PMF (List Bool))
    (o₂ : Fin ops × List Bool → StateT σ₂ PMF (List Bool))
    (R : σ₁ → σ₂ → Prop)
    (hstep : ∀ q s₁ s₂, R s₁ s₂ →
      ∃ (d : PMF (List Bool)) (t₁ : List Bool → σ₁) (t₂ : List Bool → σ₂),
        o₁ q s₁ = d.map (fun a => (a, t₁ a)) ∧
        o₂ q s₂ = d.map (fun a => (a, t₂ a)) ∧
        ∀ a ∈ d.support, R (t₁ a) (t₂ a))
    (n : ℕ) (c : Config kA Bool SA (Fin ops) x) (s₁ : σ₁) (s₂ : σ₂) (hR : R s₁ s₂) :
    (lawA M o₁ n c s₁).map Prod.fst = (lawA M o₂ n c s₂).map Prod.fst := by
  induction n generalizing c s₁ s₂ with
  | zero => simp [lawA, law_zero, PMF.pure_map]
  | succ n ih =>
    unfold lawA
    cases hc : c.tapes.state with
    | none => simp [law_halted _ _ _ _ _ hc, PMF.pure_map]
    | some q =>
      rw [law_succ_live _ _ _ _ _ hc, law_succ_live _ _ _ _ _ hc, PMF.map_bind, PMF.map_bind]
      apply PMF.bind_congr_on_support; intro bit _
      cases hM : M.tr q c.tapes.inputSymbol c.tapes.workTapeSymbols c.answerSymbols bit with
      | step act sy mv => exact ih _ _ _ hR
      | query o nx =>
        simp only [stepLaw]
        obtain ⟨d, t₁, t₂, ho₁, ho₂, hR'⟩ := hstep (o, (c.channels o).queryBuffer) s₁ s₂ hR
        rw [ho₁, ho₂, PMF.map_bind, PMF.map_bind, PMF.bind_map, PMF.bind_map]
        apply PMF.bind_congr_on_support; intro a ha
        exact ih _ (t₁ a) (t₂ a) (hR' a ha)

/-! ## 2. BGV IND-CPA game reduction to deterministic session oracle -/

/-- Type of the plaintext-independent encryption mask `(c₀, c₁) ∈ R_Q × R_Q`. -/
abbrev BgvBase (κ : ℕ) :=
  Negacyclic (ZMod (bgvQ κ)) (bgvN κ) × Negacyclic (ZMod (bgvQ κ)) (bgvN κ)

/-- Session state held by the inlined BGV IND-CPA oracle handler. -/
structure BgvSession (κ : ℕ) where
  pk    : BgvPK κ
  evk   : BgvEvk κ
  spent : Bool
  base  : BgvBase κ

/-- Public input bitstring given to the IND-CPA adversary. -/
def bgvPub (κ : ℕ) (pk : BgvPK κ) (evk : BgvEvk κ) : Bits :=
  encodeTuple [bits (unary κ), bits (pk, evk)]

/-- Build a fresh BGV ciphertext from a pre-sampled mask `base` and plaintext `μ`. -/
def maskCT (κ : ℕ) (base : BgvBase κ) (μ : BgvPoly (bgvN κ)) : BgvCT κ :=
  BgvCT.fresh base.1 (base.2 + redPoly (bgvQ κ) (bgvN κ) (liftPlain μ))

/-- Live one-shot challenge oracle parameterized by a mask law `D : PMF (BgvBase κ)`. -/
noncomputable def bgvLiveOracle (κ : ℕ) (D : PMF (BgvBase κ)) (b : Bool)
    (q : Fin 2 × Bits) : StateT Bool PMF Bits := fun spent =>
  if q.1.val = 1 then
    match fromBits (α := BgvPoly (bgvN κ) × BgvPoly (bgvN κ)) q.2 with
    | some (μ₀, μ₁) =>
      if !spent then
        D.map fun base => (bits (maskCT κ base (if b then μ₁ else μ₀)), true)
      else PMF.pure ([], spent)
    | none => PMF.pure ([], spent)
  else PMF.pure ([], spent)

/-- Deterministic one-shot challenge oracle using the pre-sampled `s.base`. -/
noncomputable def bgvDetOracle (κ : ℕ) (b : Bool)
    (q : Fin 2 × Bits) : StateT (BgvSession κ) PMF Bits := fun s =>
  if q.1.val = 1 then
    match fromBits (α := BgvPoly (bgvN κ) × BgvPoly (bgvN κ)) q.2 with
    | some (μ₀, μ₁) =>
      if !s.spent then
        PMF.pure (bits (maskCT κ s.base (if b then μ₁ else μ₀)), { s with spent := true })
      else PMF.pure ([], s)
    | none => PMF.pure ([], s)
  else PMF.pure ([], s)

/-- Once `spent = true`, `bgvLiveOracle` and `bgvDetOracle` are both no-ops regardless of `base`. -/
private theorem lawA_bgv_spent {kA : ℕ} {SA : Type} (M : MultiTapePTM kA Bool SA (Fin 2))
    {x : List Bool} (κ : ℕ) (D : PMF (BgvBase κ)) (b : Bool)
    (n : ℕ) (c : Config kA Bool SA (Fin 2) x) (s : BgvSession κ) (hs : s.spent = true) :
    (lawA M (bgvLiveOracle κ D b) n c true).map Prod.fst =
      (lawA M (bgvDetOracle κ b) n c s).map Prod.fst := by
  refine lawA_congr_output M (bgvLiveOracle κ D b) (bgvDetOracle κ b)
    (fun sp st => sp = true ∧ st.spent = true) ?_ n c true s ⟨rfl, hs⟩
  rintro ⟨o, q⟩ sp st ⟨rfl, hst⟩
  refine ⟨PMF.pure [], fun _ => true, fun _ => st, ?_, ?_, fun _ _ => ⟨rfl, hst⟩⟩
  · unfold bgvLiveOracle
    by_cases h1 : o.val = 1
    · dsimp only
      rw [if_pos h1]
      cases fromBits (α := BgvPoly (bgvN κ) × BgvPoly (bgvN κ)) q
      · simp [PMF.pure_map]
      · simp [PMF.pure_map]
    · dsimp only; rw [if_neg h1]; simp [PMF.pure_map]
  · unfold bgvDetOracle
    by_cases h1 : o.val = 1
    · dsimp only
      rw [if_pos h1]
      cases fromBits (α := BgvPoly (bgvN κ) × BgvPoly (bgvN κ)) q
      · simp [PMF.pure_map]
      · simp [hst, PMF.pure_map]
    · dsimp only; rw [if_neg h1]; simp [PMF.pure_map]

/-- **Draw-early lemma for one-shot BGV encryption**: drawing `base ← D` before running `A`
produces the exact same output distribution as drawing `base ← D` on the single valid challenge. -/
private theorem lawA_bgvDrawEarly {kA : ℕ} {SA : Type} (M : MultiTapePTM kA Bool SA (Fin 2))
    {x : List Bool} (κ : ℕ) (D : PMF (BgvBase κ)) (b : Bool) (pk : BgvPK κ) (evk : BgvEvk κ)
    (n : ℕ) (c : Config kA Bool SA (Fin 2) x) :
    (lawA M (bgvLiveOracle κ D b) n c false).map Prod.fst =
      D.bind fun base => (lawA M (bgvDetOracle κ b) n c ⟨pk, evk, false, base⟩).map Prod.fst := by
  induction n generalizing c with
  | zero => simp [lawA, law_zero, PMF.pure_map, PMF.bind_const]
  | succ n ih =>
    unfold lawA
    cases hc : c.tapes.state with
    | none => simp [law_halted _ _ _ _ _ hc, PMF.pure_map, PMF.bind_const]
    | some q =>
      simp only [law_succ_live _ _ _ _ _ hc, PMF.map_bind]
      rw [PMF.bind_comm]
      apply PMF.bind_congr_on_support; intro bit _
      cases hM : M.tr q c.tapes.inputSymbol c.tapes.workTapeSymbols c.answerSymbols bit with
      | step act sy mv => exact ih _
      | query o nx =>
        simp only [stepLaw]
        by_cases ho : o.val = 1
        · cases hdec : fromBits (α := BgvPoly (bgvN κ) × BgvPoly (bgvN κ)) (c.channels o).queryBuffer with
          | none =>
            simp only [bgvLiveOracle, bgvDetOracle, ho, ↓reduceIte, hdec, PMF.pure_bind]
            exact ih _
          | some msg =>
            rcases msg with ⟨μ₀, μ₁⟩
            simp only [bgvLiveOracle, bgvDetOracle, ho, ↓reduceIte, hdec, Bool.not_false,
              PMF.bind_map, PMF.pure_bind]
            rw [PMF.map_bind]
            apply PMF.bind_congr_on_support; intro base _
            exact lawA_bgv_spent M κ D b n _ ⟨pk, evk, true, base⟩ rfl
        · simp only [bgvLiveOracle, bgvDetOracle, ho, ↓reduceIte, PMF.pure_bind]
          exact ih _

theorem runWith_bgvDrawEarly (κ : ℕ) (D : PMF (BgvBase κ)) (b : Bool)
    (pk : BgvPK κ) (evk : BgvEvk κ) (A : Machine 2) (x : Bits) :
    (A.runWith (bgvLiveOracle κ D b) x false).map Prod.fst =
      D.bind fun base => (A.runWith (bgvDetOracle κ b) x ⟨pk, evk, false, base⟩).map Prod.fst := by
  have h1 : ∀ {σ : Type} (oracle : Fin 2 × List Bool → StateT σ PMF (List Bool)) (s : σ),
      (A.runWith oracle x s).map Prod.fst =
        ((lawA A.machine oracle A.time (A.machine.initialConfig x) s).map Prod.fst).map
          (fun c => c.tapes.output) := by
    intro σ oracle s
    unfold Machine.runWith lawA
    rw [MultiTapePTM.runOracle_eq_map, ProbOracleComp.runWith_map, PMF.map_comp, PMF.map_comp]
    rfl
  rw [h1, lawA_bgvDrawEarly A.machine κ D b pk evk A.time (A.machine.initialConfig x), PMF.map_bind]
  congr 1; funext base
  rw [h1]

/-- Under uniform `base`, `bgvLiveOracle` is completely independent of the challenge bit `b`. -/
theorem bgvLiveOracle_uniform_indep (κ : ℕ) (b : Bool) :
    bgvLiveOracle κ (PMF.uniformOfFintype (BgvBase κ)) b =
      bgvLiveOracle κ (PMF.uniformOfFintype (BgvBase κ)) false := by
  funext ⟨o, q⟩ spent
  unfold bgvLiveOracle
  by_cases ho : o.val = 1
  · simp only [ho, ↓reduceIte]
    cases fromBits (α := BgvPoly (bgvN κ) × BgvPoly (bgvN κ)) q with
    | none => rfl
    | some msg =>
      rcases msg with ⟨μ₀, μ₁⟩
      by_cases hs : spent = false
      · subst hs
        simp only [Bool.not_false, ↓reduceIte]
        have hstep : ∀ μ : BgvPoly (bgvN κ),
            (PMF.uniformOfFintype (BgvBase κ)).map
              (fun base => (bits (maskCT κ base μ), true)) =
            (PMF.uniformOfFintype (BgvBase κ)).map
              (fun base => (bits (BgvCT.fresh base.1 base.2), true)) := fun μ => by
          conv_rhs => rw [← uniform_shift_plain κ μ]
          rw [PMF.map_comp]
          rfl
        simp only [Bool.false_eq_true, ↓reduceIte]
        rw [hstep (if b then μ₁ else μ₀), hstep μ₀]
      · simp [hs]
  · simp [ho]

/-- Concrete BGV `IndCPA` game script for `O = Oracle.none` (`E = Ext.of Oracle.none I`). -/
noncomputable def bgvIndCPAProg (κ : ℕ) (b : Bool) : Prog Unit :=
  let sgbPw := bits (unary κ)
  let KeyGen : Call (BgvPK κ × BgvSK κ × BgvEvk κ) :=
    Call.ofImpl (bgvImpl κ) PublicKeyFHE.Alg.KeyGen sgbPw []
  let Enc : BgvPK κ → BgvPoly (bgvN κ) → Call (BgvCT κ) := fun pk μ =>
    Call.ofImpl (bgvImpl κ) PublicKeyFHE.Alg.Enc sgbPw [bits pk, bits μ]
  Drawable.prog KeyGen fun sgbV =>
    match sgbV with
    | (pk, _, evk) =>
      Prog.give (pk, evk)
        (Prog.oracle false
          (DSL.Body.args fun sgbV =>
            match sgbV with
            | (μ₀, μ₁) =>
              DSL.Body.log 0 fun sgbOwn =>
                if sgbOwn.isEmpty = true then
                  Answerable.answer (Enc pk (if b = true then μ₁ else μ₀))
                else DSL.Body.invalid)
          (Prog.done ()))

/-- Exact bridge from `bgvIndCPAProg` to `(GeneralCircularRLWE.singleSampleLaw, bgvLiveOracle)`. -/
theorem bgvIndCPA_run_eq (κ : ℕ) (b : Bool) (A : Machine 2) (I : OracleImpl Oracle.none.ops) :
    let E := Ext.of Oracle.none I
    ((bgvIndCPAProg κ b).run (bits (unary κ)) A E).map
      (fun r => (r.violated, r.ctx.faulted, Result.guess b r)) =
    ((GeneralCircularRLWE.singleSampleLaw (bgvCircComp κ) (bgvCircShift κ)).bind fun pair =>
      let pe := extractPkEvk κ pair
      (A.runWith (bgvLiveOracle κ (encBaseLaw κ pe.1) b) (bgvPub κ pe.1 pe.2) false).map
        fun res => (false, false, res.1 == [true])) := by
  intro E
  have hE_advOps : E.advOps = 0 := rfl
  -- Challenge body for a given `pk`
  let chalBody (pk : BgvPK κ) : Bits → DSL.Body :=
    DSL.Body.args (β := BgvPoly (bgvN κ) × BgvPoly (bgvN κ)) fun sgbV =>
      match sgbV with
      | (μ₀, μ₁) =>
        DSL.Body.log 0 fun sgbOwn =>
          if sgbOwn.isEmpty = true then
            Answerable.answer
              (Call.ofImpl (bgvImpl κ) PublicKeyFHE.Alg.Enc (bits (unary κ))
                [bits pk, bits (if b = true then μ₁ else μ₀)] : Call (BgvCT κ))
          else DSL.Body.invalid
  -- Show that `handler` on a state with `cont = .done ()` and oracle `0 = chalBody pk`
  -- projects cleanly onto `bgvLiveOracle κ (encBaseLaw κ pk) b`.
  have hGame_run : ∀ (pk : BgvPK κ) (evk : BgvEvk κ),
      let ctx0 : Ctx := { ext := E, oracles := [⟨false, chalBody pk, true, []⟩] }
      let s0 : GameState Unit := ⟨.done (), ctx0⟩
      ((A.runWith (handler (α := Unit) (ops := 2)) (bgvPub κ pk evk) s0).bind
        fun o => match o.2.cont with
          | .receive k => (Prog.drain (k o.1) [] o.2.ctx).map fun e => ⟨o.1, e.1, e.2⟩
          | p => PMF.pure ⟨o.1, p, o.2.ctx⟩).map
        (fun r => (r.violated, r.ctx.faulted, Result.guess b r)) =
      (A.runWith (bgvLiveOracle κ (encBaseLaw κ pk) b) (bgvPub κ pk evk) false).map
        fun res => (false, false, res.1 == [true]) := by
    intro pk evk ctx0 s0
    let Inv : GameState Unit → Prop := fun st =>
      st.cont = .done () ∧ st.ctx.violated = false ∧ st.ctx.faulted = false ∧
      st.ctx.ext = E ∧
      ∃ log, st.ctx.oracles = [⟨false, chalBody pk, true, log⟩]
    let π : GameState Unit → Bool := fun st =>
      match st.ctx.oracles[0]? with
      | some o => !o.log.isEmpty
      | none => true
    have hInv_step : ∀ (q : Fin 2 × Bits) (st : GameState Unit), Inv st →
        (∀ r ∈ (handler q st).support, Inv r.2) ∧
        (handler q st).map (fun r => (r.1, π r.2)) = bgvLiveOracle κ (encBaseLaw κ pk) b q (π st) := by
      rintro ⟨o, q⟩ st ⟨hcont, hviol, hfault, hext, log, horacles⟩
      have hπ : π st = !log.isEmpty := by simp [π, horacles]
      fin_cases o
      · -- Channel 0: message channel (`cont = .done ()` → no-op)
        have hhan : handler (α := Unit) (ops := 2) (⟨0, by decide⟩, q) st = PMF.pure ([], st) := by
          simp [handler, hcont]
        rw [hhan]
        refine ⟨fun r hr => by rw [PMF.mem_support_pure_iff] at hr; subst hr; exact ⟨hcont, hviol, hfault, hext, log, horacles⟩, ?_⟩
        simp [bgvLiveOracle, PMF.pure_map]
      · -- Channel 1: game oracle 0 (`Challenge`)
        have hhan : handler (α := Unit) (ops := 2) (⟨1, by decide⟩, q) st = answerOracle 0 q st := by
          simp [handler, hext, hE_advOps]
        rw [hhan]
        unfold answerOracle
        simp only [horacles, List.getElem?_cons_zero, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
          chalBody, DSL.Body.args]
        cases hdec : fromBits (α := BgvPoly (bgvN κ) × BgvPoly (bgvN κ)) q with
        | none =>
          simp only [DSL.Body.eval, PMF.pure_map]
          refine ⟨fun r hr => by rw [PMF.mem_support_pure_iff] at hr; subst hr; exact ⟨hcont, hviol, hfault, hext, log, horacles⟩, ?_⟩
          simp [bgvLiveOracle, hdec, PMF.pure_map]
        | some msg =>
          rcases msg with ⟨μ₀, μ₁⟩
          have hlogOf : st.ctx.logOf 0 = log := by simp [Ctx.logOf, horacles]
          simp only [DSL.Body.eval, hlogOf]
          by_cases hemp : log.isEmpty = true
          · simp only [hemp, ↓reduceIte]
            -- Evaluate `Answerable.answer (Enc pk μ)` (`ops = 0` → `AlgCall.ofImpl`)
            have hEnc_shift := bgvImpl_run_enc_eq_shift κ pk (if b = true then μ₁ else μ₀)
            have heval_body : (Answerable.answer
                (Call.ofImpl (bgvImpl κ) PublicKeyFHE.Alg.Enc
                  (bits (unary κ)) [bits pk, bits (if b = true then μ₁ else μ₀)] : Call (BgvCT κ))).eval st.ctx =
                (encBaseLaw κ pk).map fun base =>
                  (some (bits (maskCT κ base (if b = true then μ₁ else μ₀))), st.ctx) := by
              dsimp only [Answerable.answer, Call.ofImpl, Drawable.body, AlgCall.ofImpl, DSL.Body.eval]
              rw [hEnc_shift, PMF.map_comp, PMF.bind_map]
              simp only [Function.comp_def, HasBits.fromBits_bits, Option.bind_some, Outs.decodeOuts,
                DSL.Body.reply, DSL.Body.eval]
              exact PMF.bind_pure_comp _ _
            rw [heval_body, PMF.map_comp]
            constructor
            · intro r hr
              rw [PMF.mem_support_map_iff] at hr
              obtain ⟨base, _, rfl⟩ := hr
              refine ⟨hcont, hviol, hfault, hext, log ++ [(q, bits (maskCT κ base (if b = true then μ₁ else μ₀)))], ?_⟩
              simp [Ctx.record, horacles]
            · rw [PMF.map_comp]
              simp only [bgvLiveOracle, ↓reduceIte, hdec, hπ, hemp, Bool.not_true,
                Bool.not_false]
              congr 1; funext base
              simp only [Function.comp_apply, π, Ctx.record, horacles, List.modify]
              cases log <;> rfl
          · rw [if_neg hemp]
            simp only [DSL.Body.invalid, DSL.Body.eval, PMF.pure_map]
            refine ⟨fun r hr => by rw [PMF.mem_support_pure_iff] at hr; subst hr; exact ⟨hcont, hviol, hfault, hext, log, horacles⟩, ?_⟩
            have hne : log.isEmpty = false := Bool.eq_false_iff.mpr hemp
            simp [bgvLiveOracle, hdec, hπ, hne]
    -- Apply `lawA_map_state` to `A`
    have hInv0 : Inv s0 := ⟨rfl, rfl, rfl, rfl, [], rfl⟩
    have hbisim := lawA_map_state A.machine (handler (α := Unit) (ops := 2))
      (bgvLiveOracle κ (encBaseLaw κ pk) b) π Inv
      (fun q s hs => (hInv_step q s hs).1) (fun q s hs => (hInv_step q s hs).2)
      A.time (A.machine.initialConfig (bgvPub κ pk evk)) s0 hInv0
    have hInv_fin : ∀ r ∈ (A.runWith (handler (α := Unit) (ops := 2)) (bgvPub κ pk evk) s0).support,
        Inv r.2 := by
      intro r hr
      have h1 : A.runWith (handler (α := Unit) (ops := 2)) (bgvPub κ pk evk) s0 =
          (lawA A.machine (handler (α := Unit) (ops := 2)) A.time
            (A.machine.initialConfig (bgvPub κ pk evk)) s0).map (fun p => (p.1.tapes.output, p.2)) := by
        unfold Machine.runWith lawA
        rw [MultiTapePTM.runOracle_eq_map, ProbOracleComp.runWith_map]; rfl
      rw [h1, PMF.mem_support_map_iff] at hr
      obtain ⟨p, hp, rfl⟩ := hr
      exact lawA_inv A.machine (handler (α := Unit) (ops := 2)) Inv A.time
        (fun o q s _ hs r hr => (hInv_step (o, q) s hs).1 r hr) A.time
        (A.machine.initialConfig (bgvPub κ pk evk)) s0 hInv0
        (fun o => by simp [MultiTapeMachine.initialConfig]) p hp
    have hbind_eq :
        ((A.runWith (handler (α := Unit) (ops := 2)) (bgvPub κ pk evk) s0).bind
          fun o => match o.2.cont with
            | .receive k => (Prog.drain (k o.1) [] o.2.ctx).map fun e => ⟨o.1, e.1, e.2⟩
            | p => PMF.pure ⟨o.1, p, o.2.ctx⟩).map
          (fun r => (r.violated, r.ctx.faulted, Result.guess b r)) =
        (A.runWith (handler (α := Unit) (ops := 2)) (bgvPub κ pk evk) s0).map
          (fun o => (false, false, o.1 == [true])) := by
      rw [PMF.map_bind, ← PMF.bind_pure_comp]
      apply PMF.bind_congr_on_support; intro o ho
      obtain ⟨hcont, hviol, hfault, _, _, _⟩ := hInv_fin o ho
      simp only [hcont, PMF.pure_map, Result.violated, Result.guess, hviol, hfault,
        Bool.false_eq_true, ↓reduceIte, Function.comp_apply]
    rw [hbind_eq]
    have hrun_bisim :
        (A.runWith (handler (α := Unit) (ops := 2)) (bgvPub κ pk evk) s0).map (fun o => (o.1, π o.2)) =
        A.runWith (bgvLiveOracle κ (encBaseLaw κ pk) b) (bgvPub κ pk evk) false := by
      have hπ0 : π s0 = false := rfl
      rw [← hπ0]
      unfold Machine.runWith
      have hA1 : ProbOracleComp.runWith (handler (α := Unit) (ops := 2))
            (A.machine.runOracle A.time (bgvPub κ pk evk)) s0 =
          (lawA A.machine (handler (α := Unit) (ops := 2)) A.time
            (A.machine.initialConfig (bgvPub κ pk evk)) s0).map (fun p => (p.1.tapes.output, p.2)) := by
        unfold lawA; rw [MultiTapePTM.runOracle_eq_map, ProbOracleComp.runWith_map]; rfl
      have hA2 : ProbOracleComp.runWith (bgvLiveOracle κ (encBaseLaw κ pk) b)
            (A.machine.runOracle A.time (bgvPub κ pk evk)) (π s0) =
          (lawA A.machine (bgvLiveOracle κ (encBaseLaw κ pk) b) A.time
            (A.machine.initialConfig (bgvPub κ pk evk)) (π s0)).map (fun p => (p.1.tapes.output, p.2)) := by
        unfold lawA; rw [MultiTapePTM.runOracle_eq_map, ProbOracleComp.runWith_map]; rfl
      rw [hA1, hA2, PMF.map_comp, ← hbisim, PMF.map_comp]
      rfl
    have hproj := congrArg (PMF.map fun res : Bits × Bool => (false, false, res.1 == [true])) hrun_bisim
    rw [PMF.map_comp] at hproj
    exact hproj
  -- Step 2: evaluate `Prog.advance` for `KeyGen` (`ops = 0` → `AlgCall.ofImpl`)
  have hadv : Prog.advance (bgvIndCPAProg κ b) { ext := E } =
      (BitString.uniformList (keyGenCoins κ)).map fun r =>
        let ws := keyGenFn [bits (unary κ)] r
        let pk := (fromBits (α := BgvPK κ) (ws.getD 0 [])).getD ⟨0, 0⟩
        let evk := (fromBits (α := BgvEvk κ) (ws.getD 2 [])).getD ⟨fun _ => 0, fun _ => 0⟩
        ([bits (pk, evk)], Prog.done (),
          { ext := E, oracles := [⟨false, chalBody pk, true, []⟩] }) := by
    unfold bgvIndCPAProg
    dsimp only [Call.ofImpl, Drawable.prog, AlgCall.ofImpl, Prog.advance]
    rw [bgvImpl_run_keyGen, PMF.map_comp, PMF.bind_map, ← PMF.bind_pure_comp]
    apply PMF.bind_congr_on_support; intro r _
    obtain ⟨pk, sk, evk, _, _, _, hkg, _, _, _, _, _, _⟩ := keyGenFn_spec κ r
    simp only [Function.comp_apply, hkg, HasBits.fromBits_bits, Option.bind_some, Outs.decodeOuts,
      Option.map_some, List.getD_cons_zero, List.getD_cons_succ, Option.getD_some,
      Prog.give, Prog.advance, PMF.pure_map, List.nil_append]
    rfl
  unfold Prog.run
  rw [hadv, PMF.map_bind, PMF.bind_map]
  -- Rewrite through `keyGen_pkEvk_eq_circRLWE`
  have hkg_map : (BitString.uniformList (keyGenCoins κ)).map
      (fun r =>
        let ws := keyGenFn [bits (unary κ)] r
        (ws.getD 0 [], ws.getD 2 [])) =
      (GeneralCircularRLWE.singleSampleLaw (bgvCircComp κ) (bgvCircShift κ)).map
        (fun pair => let pe := extractPkEvk κ pair; (bits pe.1, bits pe.2)) := by
    have h := keyGen_pkEvk_eq_circRLWE κ
    rw [bgvImpl_run_keyGen, PMF.map_comp] at h
    exact h
  have hlhs_factor :
      ((BitString.uniformList (keyGenCoins κ)).bind fun r =>
        let ws := keyGenFn [bits (unary κ)] r
        let pk := (fromBits (α := BgvPK κ) (ws.getD 0 [])).getD ⟨0, 0⟩
        let evk := (fromBits (α := BgvEvk κ) (ws.getD 2 [])).getD ⟨fun _ => 0, fun _ => 0⟩
        ((A.runWith (handler (α := Unit) (ops := 2)) (bgvPub κ pk evk)
            ⟨.done (), { ext := E, oracles := [⟨false, chalBody pk, true, []⟩] }⟩).bind
          fun o => match o.2.cont with
            | .receive k => (Prog.drain (k o.1) [] o.2.ctx).map fun e => ⟨o.1, e.1, e.2⟩
            | p => PMF.pure ⟨o.1, p, o.2.ctx⟩).map
          (fun r => (r.violated, r.ctx.faulted, Result.guess b r))) =
      ((BitString.uniformList (keyGenCoins κ)).map fun r =>
        let ws := keyGenFn [bits (unary κ)] r
        (ws.getD 0 [], ws.getD 2 [])).bind fun p =>
        let pk := (fromBits (α := BgvPK κ) p.1).getD ⟨0, 0⟩
        let evk := (fromBits (α := BgvEvk κ) p.2).getD ⟨fun _ => 0, fun _ => 0⟩
        (A.runWith (bgvLiveOracle κ (encBaseLaw κ pk) b) (bgvPub κ pk evk) false).map
          fun res => (false, false, res.1 == [true]) := by
    rw [PMF.bind_map]
    apply PMF.bind_congr_on_support; intro r _
    dsimp only [Function.comp_apply]
    exact hGame_run _ _
  refine (Eq.trans ?_ hlhs_factor).trans ?_
  · apply PMF.bind_congr_on_support; intro r _
    simp only [Function.comp_apply, Prog.instanceWord, bgvPub]
    convert rfl
    rename_i x
    cases x.2.cont <;> rfl
  · rw [hkg_map, PMF.bind_map]
    apply PMF.bind_congr_on_support; intro pair _
    dsimp only [Function.comp_apply]
    set pe := extractPkEvk κ pair
    rw [HasBits.fromBits_bits pe.1, HasBits.fromBits_bits pe.2]
    rfl

/-- Exact guess probability of `A` in `bgvIndCPAProg` equals the Hybrid-0 acceptance probability. -/
theorem bgvIndCPA_guessProb (κ : ℕ) (b : Bool) (A : Machine 2) (I : OracleImpl Oracle.none.ops) :
    Prog.guessProb (fun b => bgvIndCPAProg κ b) (bits (unary κ)) A b (Ext.of Oracle.none I) =
    (((GeneralCircularRLWE.singleSampleLaw (bgvCircComp κ) (bgvCircShift κ)).bind fun pair =>
        let pe := extractPkEvk κ pair
        (encBaseLaw κ pe.1).bind fun base =>
          (A.runWith (bgvDetOracle κ b) (bgvPub κ pe.1 pe.2) ⟨pe.1, pe.2, false, base⟩).map Prod.fst)
      [true]).toReal := by
  have heq := bgvIndCPA_run_eq κ b A I
  unfold Prog.guessProb prob
  -- `prob μ E = ((μ.map E) true).toReal`
  have hprob : ∀ {β : Type} (μ : PMF β) (E : β → Bool),
      (μ.toOuterMeasure {x | E x = true}).toReal = ((μ.map E) true).toReal := by
    intro β μ E
    congr 1
    rw [PMF.toOuterMeasure_apply, PMF.map_apply]
    refine tsum_congr fun x => ?_
    by_cases hx : E x = true <;> simp [hx]
  rw [hprob]
  have hmap_proj := congrArg (PMF.map fun t : Bool × Bool × Bool => t.2.2) heq
  rw [PMF.map_comp, PMF.map_bind] at hmap_proj
  have hlhs : ((bgvIndCPAProg κ b).run (bits (unary κ)) A (Ext.of Oracle.none I)).map (Result.guess b) =
      (GeneralCircularRLWE.singleSampleLaw (bgvCircComp κ) (bgvCircShift κ)).bind fun pair =>
        let pe := extractPkEvk κ pair
        ((A.runWith (bgvLiveOracle κ (encBaseLaw κ pe.1) b) (bgvPub κ pe.1 pe.2) false).map Prod.fst).map
          (fun out => out == [true]) := by
    refine hmap_proj.trans ?_
    apply PMF.bind_congr_on_support; intro pair _
    rw [PMF.map_comp, PMF.map_comp]
    rfl
  rw [hlhs]
  have hrew :
      ((GeneralCircularRLWE.singleSampleLaw (bgvCircComp κ) (bgvCircShift κ)).bind fun pair =>
        let pe := extractPkEvk κ pair
        ((A.runWith (bgvLiveOracle κ (encBaseLaw κ pe.1) b) (bgvPub κ pe.1 pe.2) false).map Prod.fst).map
          (fun out => out == [true])) =
      ((GeneralCircularRLWE.singleSampleLaw (bgvCircComp κ) (bgvCircShift κ)).bind fun pair =>
        let pe := extractPkEvk κ pair
        (encBaseLaw κ pe.1).bind fun base =>
          (A.runWith (bgvDetOracle κ b) (bgvPub κ pe.1 pe.2) ⟨pe.1, pe.2, false, base⟩).map Prod.fst).map
        (fun out => out == [true]) := by
    rw [PMF.map_bind]
    apply PMF.bind_congr_on_support; intro pair _
    dsimp only
    rw [runWith_bgvDrawEarly κ (encBaseLaw κ (extractPkEvk κ pair).1) b
      (extractPkEvk κ pair).1 (extractPkEvk κ pair).2 A, PMF.map_bind]
  rw [hrew]
  congr 1
  rw [PMF.map_apply]
  rw [tsum_eq_single ([true] : Bits)]
  · simp
  · intro w hw
    have hne : (w == [true]) = false := beq_false_of_ne hw
    simp [hne]

/-! ## 3. Session encoding, query validation, and guarded poly-time oracle routine -/

/-- Exact fixed bit length of `encBgvSession κ s`. -/
def bgvStateLen (κ : ℕ) : ℕ :=
  bgvIndCPAPubLen κ + 1 + 2 * bgvN κ * bgvWQ κ

/-- Exact fixed bit length of a valid `Challenge` query `bits (μ₀, μ₁)`. -/
def bgvQueryLen (κ : ℕ) : ℕ :=
  8 * bgvN κ + 2

/-- Exact fixed bit length of a fresh ciphertext `bits (BgvCT.fresh c0 c1)`. -/
def bgvAnsLen (κ : ℕ) : ℕ :=
  1 + 2 * bgvN κ * bgvWQ κ

/-- Fixed-length encoding of `BgvSession κ` with exact prefix `bgvPub κ s.pk s.evk`. -/
def encBgvSession (κ : ℕ) (s : BgvSession κ) : Bits :=
  bgvPub κ s.pk s.evk ++ [s.spent] ++
    fixedNatList (bgvWQ κ) (listOfPoly s.base.1 ++ listOfPoly s.base.2)

theorem length_encBgvSession (κ : ℕ) (s : BgvSession κ) :
    (encBgvSession κ s).length = bgvStateLen κ := by
  unfold encBgvSession bgvStateLen bgvPub
  rw [List.length_append, List.length_append, length_bgvIndCPAPub, List.length_singleton,
    length_fixedNatList, List.length_append, length_listOfPoly, length_listOfPoly]
  ring

/-- Count leading `true` bits in a bitstring. -/
def countLeadingTrues : List Bool → ℕ
  | [] => 0
  | true :: bs => countLeadingTrues bs + 1
  | false :: _ => 0

private theorem countLeadingTrues_frame_unary (κ : ℕ) (rest : List Bool) :
    countLeadingTrues (frame (bits (unary κ)) ++ rest) = 2 * κ := by
  have h1 : ∀ k, countLeadingTrues (frame (List.replicate k true) ++ rest) = 2 * k := by
    intro k
    induction k with
    | zero => rfl
    | succ k ih =>
      change countLeadingTrues (frame (List.replicate k true) ++ rest) + 2 = 2 * (k + 1)
      rw [ih]; omega
  simpa [bits_unary] using h1 κ

theorem countLeadingTrues_encBgvSession (κ : ℕ) (s : BgvSession κ) :
    countLeadingTrues (encBgvSession κ s) / 2 = κ := by
  have h : encBgvSession κ s =
      frame (bits (unary κ)) ++
        (frame (bits (s.pk, s.evk)) ++ ([s.spent] ++
          fixedNatList (bgvWQ κ) (listOfPoly s.base.1 ++ listOfPoly s.base.2))) := by
    unfold encBgvSession bgvPub
    have ht : encodeTuple [bits (unary κ), bits (s.pk, s.evk)] =
        frame (bits (unary κ)) ++ frame (bits (s.pk, s.evk)) := by
      change frame (bits (unary κ)) ++ (frame (bits (s.pk, s.evk)) ++ []) = _
      simp
    rw [ht, List.append_assoc, List.append_assoc]
  rw [h, countLeadingTrues_frame_unary]
  exact Nat.mul_div_cancel_left κ (by decide)

/-- Check that `w` is a valid `frame` of an `L`-bit word (`w.length = 2 * L + 1`, odd indices `true`,
final bit `false`). -/
def checkFramedWord (L : ℕ) (w : List Bool) : Bool :=
  decide (w.length = 2 * L + 1) &&
  ((List.range L).all fun i => w.getD (2 * i) false) &&
  !(w.getD (2 * L) true)

/-- Extract the `L` payload bits from a framed word `w` of length `2 * L + 1`. -/
def extractFramedWord (L : ℕ) (w : List Bool) : List Bool :=
  (List.range L).map fun i => w.getD (2 * i + 1) false

/-- Check that a `2 * N`-bit word is a valid `BgvPoly N` encoding (no `11` pair). -/
def checkBgvPolyBits (N : ℕ) (w : List Bool) : Bool :=
  decide (w.length = 2 * N) &&
  ((List.range N).all fun i => !(w.getD (2 * i) false && w.getD (2 * i + 1) false))

/-- Check that `q` is a valid `bits (μ₀, μ₁)` query for `BgvPoly (bgvN κ) × BgvPoly (bgvN κ)`. -/
def checkBgvQuery (κ : ℕ) (q : List Bool) : Bool :=
  let L := 2 * bgvN κ
  let F := 2 * L + 1
  let f0 := q.take F
  let f1 := q.drop F
  decide (q.length = 2 * F) &&
  checkFramedWord L f0 && checkFramedWord L f1 &&
  checkBgvPolyBits (bgvN κ) (extractFramedWord L f0) &&
  checkBgvPolyBits (bgvN κ) (extractFramedWord L f1)

private theorem checkFramedWord_iff (L : ℕ) (w : List Bool) :
    checkFramedWord L w = true ↔ ∃ u : List Bool, u.length = L ∧ w = frame u := by
  constructor
  · intro h
    simp only [checkFramedWord, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true,
      List.mem_range, Bool.not_eq_true'] at h
    rcases h with ⟨⟨hlen, hall⟩, hlast⟩
    refine ⟨extractFramedWord L w, by simp [extractFramedWord], ?_⟩
    have hrec : ∀ (k : ℕ) (v : List Bool), v.length = 2 * k + 1 →
        (∀ i < k, v.getD (2 * i) false = true) → v.getD (2 * k) true = false →
        v = frame (extractFramedWord k v) := by
      intro k
      induction k with
      | zero =>
        intro v hv _ h0
        cases v with
        | nil => simp at hv
        | cons a tl =>
          cases tl with
          | nil =>
            have ha : a = false := by simpa using h0
            subst ha; rfl
          | cons _ _ => simp at hv
      | succ k ih =>
        intro v hv ha h0
        rcases v with _ | ⟨a, _ | ⟨b, tl⟩⟩
        · simp at hv
        · simp at hv
        · have ha0 : a = true := by simpa using ha 0 (Nat.zero_lt_succ k)
          subst ha0
          have htl_len : tl.length = 2 * k + 1 := by simp at hv; omega
          have htl_a : ∀ i < k, tl.getD (2 * i) false = true := fun i hi => by
            have h1 := ha (i + 1) (by omega)
            rw [show 2 * (i + 1) = (2 * i) + 2 by omega] at h1
            exact h1
          have htl_0 : tl.getD (2 * k) true = false := by
            rw [show 2 * (k + 1) = (2 * k) + 2 by omega] at h0
            exact h0
          have hsub : extractFramedWord (k + 1) (true :: b :: tl) = b :: extractFramedWord k tl := by
            apply List.ext_getElem (by simp [extractFramedWord])
            intro i hi _
            simp only [extractFramedWord] at hi ⊢
            cases i with
            | zero => simp
            | succ i =>
              simp only [List.getElem_cons_succ, List.getElem_map, List.getElem_range]
              change (true :: b :: tl).getD (2 * (i + 1) + 1) false = tl.getD (2 * i + 1) false
              rw [show 2 * (i + 1) + 1 = (2 * i + 1) + 2 by omega]; rfl
          rw [hsub]
          change true :: b :: tl = true :: b :: frame (extractFramedWord k tl)
          rw [← ih tl htl_len htl_a htl_0]
    exact hrec L w hlen hall hlast
  · rintro ⟨u, rfl, rfl⟩
    have hrec : ∀ (v : List Bool),
        (frame v).length = 2 * v.length + 1 ∧
        (∀ i < v.length, (frame v).getD (2 * i) false = true) ∧
        (frame v).getD (2 * v.length) true = false := by
      intro v; induction v with
      | nil => simp [frame]
      | cons b v ih =>
        refine ⟨by simp [frame, ih.1]; omega, fun i hi => ?_, ?_⟩
        · cases i with
          | zero => simp [frame]
          | succ i =>
            have h1 : 2 * (i + 1) = 2 * i + 2 := by omega
            rw [h1]; simpa [frame] using ih.2.1 i (by simpa using hi)
        · have h1 : 2 * (b :: v).length = 2 * v.length + 2 := by simp; omega
          rw [h1]; simpa [frame] using ih.2.2
    obtain ⟨h1, h2, h3⟩ := hrec u
    simp only [checkFramedWord, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true,
      List.mem_range, Bool.not_eq_true']
    exact ⟨⟨h1, h2⟩, h3⟩

private theorem extractFramedWord_frame (u : List Bool) :
    extractFramedWord u.length (frame u) = u := by
  induction u with
  | nil => rfl
  | cons b u ih =>
    have hsub : extractFramedWord (b :: u).length (frame (b :: u)) = b :: extractFramedWord u.length (frame u) := by
      apply List.ext_getElem (by simp [extractFramedWord])
      intro i hi _
      cases i with
      | zero => simp [extractFramedWord, frame]
      | succ i =>
        simp only [extractFramedWord, frame, List.getElem_cons_succ, List.getElem_map, List.getElem_range]
        change (true :: b :: frame u).getD (2 * (i + 1) + 1) false = (frame u).getD (2 * i + 1) false
        rw [show 2 * (i + 1) + 1 = (2 * i + 1) + 2 by omega]; rfl
    rw [hsub, ih]

private theorem checkBgvPolyBits_iff (N : ℕ) (w : List Bool) :
    checkBgvPolyBits N w = true ↔ ∃ μ : BgvPoly N, bits μ = w := by
  constructor
  · intro h
    simp only [checkBgvPolyBits, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true,
      List.mem_range, Bool.not_eq_true', Bool.and_eq_false_iff] at h
    rcases h with ⟨hlen, hall⟩
    let μ : BgvPoly N :=
      ⟨fun i => if w.getD (2 * i.val) false then (1 : ZMod 3)
                else if w.getD (2 * i.val + 1) false then (2 : ZMod 3) else (0 : ZMod 3)⟩
    refine ⟨μ, ?_⟩
    have hrec : ∀ (k : ℕ) (v : List Bool), v.length = 2 * k →
        (∀ i < k, v.getD (2 * i) false = false ∨ v.getD (2 * i + 1) false = false) →
        (List.ofFn fun i : Fin k =>
          if v.getD (2 * i.val) false then (1 : ZMod 3)
          else if v.getD (2 * i.val + 1) false then (2 : ZMod 3) else 0).flatMap encodeZMod3 = v := by
      intro k; induction k with
      | zero => intro v hv _; cases v with | nil => rfl | cons _ _ => simp at hv
      | succ k ih =>
        intro v hv ha
        rcases v with _ | ⟨a, _ | ⟨b, tl⟩⟩
        · simp at hv
        · simp at hv; omega
        · rw [List.ofFn_succ, List.flatMap_cons]
          have hpair : encodeZMod3 (if a = true then (1 : ZMod 3) else if b = true then 2 else 0) = [a, b] := by
            have h0 := ha 0 (Nat.zero_lt_succ k)
            cases a <;> cases b <;> simp at h0 ⊢ <;> decide
          have htl_a : ∀ i < k, tl.getD (2 * i) false = false ∨ tl.getD (2 * i + 1) false = false := fun i hi => by
            have h1 := ha (i + 1) (by omega)
            rw [show 2 * (i + 1) + 1 = (2 * i + 1) + 2 by omega,
                show 2 * (i + 1) = (2 * i) + 2 by omega] at h1
            exact h1
          have htl := ih tl (by simp at hv; omega) htl_a
          have hstep : (List.ofFn fun i : Fin k =>
              if (a :: b :: tl).getD (2 * i.succ.val) false then (1 : ZMod 3)
              else if (a :: b :: tl).getD (2 * i.succ.val + 1) false then (2 : ZMod 3) else 0) =
              (List.ofFn fun i : Fin k =>
                if tl.getD (2 * i.val) false then (1 : ZMod 3)
                else if tl.getD (2 * i.val + 1) false then (2 : ZMod 3) else 0) := rfl
          change encodeZMod3 (if a = true then (1 : ZMod 3) else if b = true then 2 else 0) ++ _ = _
          rw [hpair, hstep, htl]
          rfl
    exact hrec N w hlen hall
  · rintro ⟨μ, rfl⟩
    have hlen_b : (bits μ).length = 2 * N := by
      change ((List.ofFn μ.coeffs).flatMap encodeZMod3).length = 2 * N
      rw [List.length_flatMap]
      have hm : ((List.ofFn μ.coeffs).map fun x => (encodeZMod3 x).length) = List.replicate N 2 := by
        apply List.ext_getElem (by simp); intro j _ _; simp
      rw [hm, List.sum_replicate, smul_eq_mul, mul_comm]
    simp only [checkBgvPolyBits, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true,
      List.mem_range, Bool.not_eq_true', Bool.and_eq_false_iff]
    refine ⟨hlen_b, fun i hi => ?_⟩
    have hrow : ∀ (xs : List (ZMod 3)) (j : ℕ) (hj : j < xs.length),
        (xs.flatMap encodeZMod3).getD (2 * j) false = (encodeZMod3 xs[j]).getD 0 false ∧
        (xs.flatMap encodeZMod3).getD (2 * j + 1) false = (encodeZMod3 xs[j]).getD 1 false := by
      intro xs; induction xs with
      | nil => intro j hj; simp at hj
      | cons x xs ih =>
        intro j hj
        have hxlen : (encodeZMod3 x).length = 2 := encodeZMod3_length x
        rcases hxe : encodeZMod3 x with _ | ⟨b0, _ | ⟨b1, tl⟩⟩
        · simp [hxe] at hxlen
        · simp [hxe] at hxlen
        · cases tl with
          | cons _ _ => simp [hxe] at hxlen
          | nil =>
            cases j with
            | zero => simp [List.flatMap_cons, hxe]
            | succ j =>
              simp only [List.flatMap_cons, hxe, List.cons_append, List.nil_append,
                List.getElem_cons_succ]
              have h2 : 2 * (j + 1) + 1 = (2 * j + 1) + 2 := by omega
              have h1 : 2 * (j + 1) = (2 * j) + 2 := by omega
              rw [h2, h1]
              exact ih j (by simpa using hj)
    have hpair := hrow (List.ofFn μ.coeffs) i (by simp [hi])
    change (List.flatMap encodeZMod3 (List.ofFn μ.coeffs)).getD (2 * i) false = false ∨
      (List.flatMap encodeZMod3 (List.ofFn μ.coeffs)).getD (2 * i + 1) false = false
    rw [hpair.1, hpair.2, List.getElem_ofFn]
    have hv : (μ.coeffs ⟨i, hi⟩).val < 3 := (μ.coeffs ⟨i, hi⟩).val_lt
    rcases (show (μ.coeffs ⟨i, hi⟩).val = 0 ∨ (μ.coeffs ⟨i, hi⟩).val = 1 ∨
        (μ.coeffs ⟨i, hi⟩).val = 2 by omega) with h | h | h <;> simp [encodeZMod3, h]

private theorem checkBgvQuery_iff_aux (N : ℕ) (q : Bits) :
    (let L := 2 * N
     let F := 2 * L + 1
     let f0 := q.take F
     let f1 := q.drop F
     decide (q.length = 2 * F) &&
     checkFramedWord L f0 && checkFramedWord L f1 &&
     checkBgvPolyBits N (extractFramedWord L f0) &&
     checkBgvPolyBits N (extractFramedWord L f1)) = true ↔
      ∃ μ₀ μ₁ : BgvPoly N, q = bits (μ₀, μ₁) := by
  dsimp only
  set L := 2 * N
  set F := 2 * L + 1
  constructor
  · intro h
    simp only [Bool.and_eq_true, decide_eq_true_eq] at h
    rcases h with ⟨⟨⟨⟨hlen, hf0⟩, hf1⟩, hp0⟩, hp1⟩
    obtain ⟨w0, hw0_len, hw0_eq⟩ := (checkFramedWord_iff L (q.take F)).mp hf0
    obtain ⟨w1, hw1_len, hw1_eq⟩ := (checkFramedWord_iff L (q.drop F)).mp hf1
    rw [hw0_eq, ← hw0_len, extractFramedWord_frame] at hp0
    rw [hw1_eq, ← hw1_len, extractFramedWord_frame] at hp1
    obtain ⟨μ₀, hμ0⟩ := (checkBgvPolyBits_iff N w0).mp hp0
    obtain ⟨μ₁, hμ1⟩ := (checkBgvPolyBits_iff N w1).mp hp1
    refine ⟨μ₀, μ₁, ?_⟩
    have hq : q = q.take F ++ q.drop F := (List.take_append_drop F q).symm
    rw [hq, hw0_eq, hw1_eq, ← hμ0, ← hμ1]
    change frame (bits μ₀) ++ frame (bits μ₁) = frame (bits μ₀) ++ (frame (bits μ₁) ++ [])
    simp
  · rintro ⟨μ₀, μ₁, rfl⟩
    have hlen0 : (bits μ₀).length = L := by
      have := (checkBgvPolyBits_iff N (bits μ₀)).mpr ⟨μ₀, rfl⟩
      simp only [checkBgvPolyBits, Bool.and_eq_true, decide_eq_true_eq] at this
      exact this.1
    have hlen1 : (bits μ₁).length = L := by
      have := (checkBgvPolyBits_iff N (bits μ₁)).mpr ⟨μ₁, rfl⟩
      simp only [checkBgvPolyBits, Bool.and_eq_true, decide_eq_true_eq] at this
      exact this.1
    have hbits : bits (μ₀, μ₁) = frame (bits μ₀) ++ frame (bits μ₁) := by
      change frame (bits μ₀) ++ (frame (bits μ₁) ++ []) = _; simp
    have hflen0 : (frame (bits μ₀)).length = F := by
      have hf : ∀ u : List Bool, (frame u).length = 2 * u.length + 1 := fun u => by
        induction u with | nil => rfl | cons _ _ ih => simp [frame, ih]; omega
      rw [hf, hlen0]
    have hflen1 : (frame (bits μ₁)).length = F := by
      have hf : ∀ u : List Bool, (frame u).length = 2 * u.length + 1 := fun u => by
        induction u with | nil => rfl | cons _ _ ih => simp [frame, ih]; omega
      rw [hf, hlen1]
    have ht : (bits (μ₀, μ₁)).take F = frame (bits μ₀) := by rw [hbits, List.take_left' hflen0]
    have hd : (bits (μ₀, μ₁)).drop F = frame (bits μ₁) := by rw [hbits, List.drop_left' hflen0]
    simp only [Bool.and_eq_true, decide_eq_true_eq, ht, hd]
    refine ⟨⟨⟨⟨by rw [hbits, List.length_append, hflen0, hflen1]; omega,
      (checkFramedWord_iff L _).mpr ⟨bits μ₀, hlen0, rfl⟩⟩,
      (checkFramedWord_iff L _).mpr ⟨bits μ₁, hlen1, rfl⟩⟩, ?_⟩, ?_⟩
    · rw [← hlen0, extractFramedWord_frame]
      exact (checkBgvPolyBits_iff N (bits μ₀)).mpr ⟨μ₀, rfl⟩
    · rw [← hlen1, extractFramedWord_frame]
      exact (checkBgvPolyBits_iff N (bits μ₁)).mpr ⟨μ₁, rfl⟩

theorem checkBgvQuery_iff (κ : ℕ) (q : Bits) :
    checkBgvQuery κ q = true ↔
      ∃ μ₀ μ₁ : BgvPoly (bgvN κ), q = bits (μ₀, μ₁) :=
  checkBgvQuery_iff_aux (bgvN κ) q

/-- Pure deterministic handler function for `Challenge` channel `1`: `(q, st) ↦ (ans, st')`. -/
def bgvChalFn (b : Bool) (p : Bits × Bits) : Bits × Bits :=
  let q := p.1
  let st := p.2
  let κ := countLeadingTrues st / 2
  let pubLen := bgvIndCPAPubLen κ
  let pub := st.take pubLen
  let rest := st.drop pubLen
  let spent := rest.getD 0 false
  let baseBits := rest.drop 1
  if !spent && checkBgvQuery κ q then
    let N := bgvN κ
    let wQ := bgvWQ κ
    let Q := bgvQ κ
    let L := 2 * N
    let F := 2 * L + 1
    let msgBits := if b then extractFramedWord L (q.drop F) else extractFramedWord L (q.take F)
    let baseCoeffs := decodeFixedNatList (2 * N) wQ baseBits
    let c0 := baseCoeffs.take N
    let c1Base := (baseCoeffs.drop N).take N
    let m := decodePlainLiftList N Q msgBits
    let c1 := polyAddList N Q c1Base m
    (false :: fixedNatList wQ (c0 ++ c1), pub ++ [true] ++ baseBits)
  else
    ([], st)

theorem bgvChalFn_spec (κ : ℕ) (b : Bool) (q : Bits) (s : BgvSession κ) :
    bgvChalFn b (q, encBgvSession κ s) =
      match fromBits (α := BgvPoly (bgvN κ) × BgvPoly (bgvN κ)) q with
      | some (μ₀, μ₁) =>
        if !s.spent then
          (bits (maskCT κ s.base (if b then μ₁ else μ₀)),
           encBgvSession κ { s with spent := true })
        else ([], encBgvSession κ s)
      | none => ([], encBgvSession κ s) := by
  have hQ_pos : 0 < bgvQ κ := by unfold bgvQ; positivity
  have hκ : countLeadingTrues (encBgvSession κ s) / 2 = κ := countLeadingTrues_encBgvSession κ s
  have hpubLen : (bgvPub κ s.pk s.evk).length = bgvIndCPAPubLen κ := length_bgvIndCPAPub s.pk s.evk
  have htake_pub : (encBgvSession κ s).take (bgvIndCPAPubLen κ) = bgvPub κ s.pk s.evk := by
    unfold encBgvSession; rw [List.append_assoc, List.take_left' hpubLen]
  have hdrop_pub : (encBgvSession κ s).drop (bgvIndCPAPubLen κ) =
      [s.spent] ++ fixedNatList (bgvWQ κ) (listOfPoly s.base.1 ++ listOfPoly s.base.2) := by
    unfold encBgvSession; rw [List.append_assoc, List.drop_left' hpubLen]
  have hspent : ((encBgvSession κ s).drop (bgvIndCPAPubLen κ)).getD 0 false = s.spent := by
    rw [hdrop_pub]; rfl
  have hbaseBits : ((encBgvSession κ s).drop (bgvIndCPAPubLen κ)).drop 1 =
      fixedNatList (bgvWQ κ) (listOfPoly s.base.1 ++ listOfPoly s.base.2) := by
    rw [hdrop_pub]; rfl
  cases hdec : fromBits (α := BgvPoly (bgvN κ) × BgvPoly (bgvN κ)) q with
  | none =>
    have hchk : checkBgvQuery κ q = false := by
      cases h : checkBgvQuery κ q
      · rfl
      · obtain ⟨μ₀, μ₁, rfl⟩ := (checkBgvQuery_iff κ q).mp h
        simp [HasBits.fromBits_bits] at hdec
    unfold bgvChalFn
    dsimp only
    rw [hκ, hspent, hchk]
    simp
  | some msg =>
    rcases msg with ⟨μ₀, μ₁⟩
    have hq_eq : q = bits (μ₀, μ₁) := (HasBits.fromBits_eq_some.mp hdec).symm
    have hchk : checkBgvQuery κ q = true := (checkBgvQuery_iff κ q).mpr ⟨μ₀, μ₁, hq_eq⟩
    unfold bgvChalFn
    dsimp only
    rw [hκ, htake_pub, hspent, hbaseBits, hchk]
    cases hs : s.spent with
    | true => simp
    | false =>
      simp only [Bool.not_false, Bool.and_self, ↓reduceIte]
      have hL : ∀ μ : BgvPoly (bgvN κ), (bits μ).length = 2 * bgvN κ := by
        intro μ
        have := (checkBgvPolyBits_iff (bgvN κ) (bits μ)).mpr ⟨μ, rfl⟩
        simp only [checkBgvPolyBits, Bool.and_eq_true, decide_eq_true_eq] at this
        exact this.1
      have hF : ∀ μ : BgvPoly (bgvN κ), (frame (bits μ)).length = 2 * (2 * bgvN κ) + 1 := fun μ => by
        simp [frame, hL μ]; omega
      have hbits_pair : q = frame (bits μ₀) ++ frame (bits μ₁) := by
        rw [hq_eq]; change frame (bits μ₀) ++ (frame (bits μ₁) ++ []) = _; simp
      have hmsg : (if b = true then extractFramedWord (2 * bgvN κ) (q.drop (2 * (2 * bgvN κ) + 1))
          else extractFramedWord (2 * bgvN κ) (q.take (2 * (2 * bgvN κ) + 1))) =
          bits (if b = true then μ₁ else μ₀) := by
        rw [hbits_pair, List.drop_left' (hF μ₀), List.take_left' (hF μ₀)]
        cases b
        · simp only [Bool.false_eq_true, ↓reduceIte]
          conv_lhs => rw [← hL μ₀]
          exact extractFramedWord_frame (bits μ₀)
        · simp only [↓reduceIte]
          conv_lhs => rw [← hL μ₁]
          exact extractFramedWord_frame (bits μ₁)
      have hbase_dec : decodeFixedNatList (2 * bgvN κ) (bgvWQ κ)
          (fixedNatList (bgvWQ κ) (listOfPoly s.base.1 ++ listOfPoly s.base.2)) =
          listOfPoly s.base.1 ++ listOfPoly s.base.2 := by
        have hlen : (listOfPoly s.base.1 ++ listOfPoly s.base.2).length = 2 * bgvN κ := by simp; ring
        have hlt : ∀ x ∈ listOfPoly s.base.1 ++ listOfPoly s.base.2, x < 2 ^ bgvWQ κ := by
          intro x hx; rcases List.mem_append.mp hx with hx | hx
          · exact mem_listOfPoly_lt s.base.1 hx
          · exact mem_listOfPoly_lt s.base.2 hx
        simpa [hlen] using decodeFixedNatList_fixedNatList (w := bgvWQ κ) _ hlt
      have hc0 : (decodeFixedNatList (2 * bgvN κ) (bgvWQ κ)
          (fixedNatList (bgvWQ κ) (listOfPoly s.base.1 ++ listOfPoly s.base.2))).take (bgvN κ) =
          listOfPoly s.base.1 := by
        rw [hbase_dec, List.take_left' (length_listOfPoly s.base.1)]
      have hc1b : ((decodeFixedNatList (2 * bgvN κ) (bgvWQ κ)
          (fixedNatList (bgvWQ κ) (listOfPoly s.base.1 ++ listOfPoly s.base.2))).drop (bgvN κ)).take (bgvN κ) =
          listOfPoly s.base.2 := by
        rw [hbase_dec, List.drop_left' (length_listOfPoly s.base.1), List.take_of_length_le (by simp)]
      rw [hmsg, hc0, hc1b]
      apply Prod.ext
      · set c1L := polyAddList (bgvN κ) (bgvQ κ) (listOfPoly s.base.2)
          (decodePlainLiftList (bgvN κ) (bgvQ κ) (bits (if b = true then μ₁ else μ₀)))
        have hc1_alg : polyOfList (bgvN κ) (bgvQ κ) c1L =
            s.base.2 + redPoly (bgvQ κ) (bgvN κ) (liftPlain (if b = true then μ₁ else μ₀)) := by
          simp only [c1L, polyOfList_polyAddList, polyOfList_listOfPoly,
            polyOfList_decodePlainLiftList (show 1 ≤ bgvQ κ from hQ_pos)]
        change false :: fixedNatList (bgvWQ κ) (listOfPoly s.base.1 ++ c1L) =
          false :: fixedNatList (bgvWQ κ)
            (listOfPoly s.base.1 ++ listOfPoly (s.base.2 + redPoly (bgvQ κ) (bgvN κ) (liftPlain (if b = true then μ₁ else μ₀))))
        congr 1; congr 1; congr 1
        rw [← hc1_alg]
        exact (listOfPoly_polyOfList c1L (length_polyAddList _ _ _ _)
          (fun x hx => mem_polyAddList_lt hQ_pos _ _ hx)).symm
      · rfl

/-! ### Polynomial-time certificate for `bgvChalFn b` -/

private theorem polyBitsTake' {α : Type} {enc : α ↪ List Bool}
    {bs : α → List Bool} {n : α → ℕ}
    (hbs : ComputableInPolyTime bs enc encBits)
    (hn : ComputableInPolyTime n enc encUnary) :
    ComputableInPolyTime (fun x => (bs x).take (n x)) enc encBits := by
  have hL : ComputableInPolyTime bs enc (encList encBool) :=
    .of_tidy (ComputableTidilyInPolyTime.bitsToList.comp hbs.tidy)
  have ht : ComputableInPolyTime (fun x => (bs x).take (n x)) enc (encList encBool) := by fun_prop
  exact .of_tidy (ComputableTidilyInPolyTime.listToBits.comp ht.tidy)

private theorem polyBitsDrop' {α : Type} {enc : α ↪ List Bool}
    {bs : α → List Bool} {n : α → ℕ}
    (hbs : ComputableInPolyTime bs enc encBits)
    (hn : ComputableInPolyTime n enc encUnary) :
    ComputableInPolyTime (fun x => (bs x).drop (n x)) enc encBits := by
  have hL : ComputableInPolyTime bs enc (encList encBool) :=
    .of_tidy (ComputableTidilyInPolyTime.bitsToList.comp hbs.tidy)
  have hd : ComputableInPolyTime (fun x => (bs x).drop (n x)) enc (encList encBool) := by fun_prop
  exact .of_tidy (ComputableTidilyInPolyTime.listToBits.comp hd.tidy)

private theorem polyBitsAppend' {α : Type} {enc : α ↪ List Bool}
    {a b : α → List Bool}
    (ha : ComputableInPolyTime a enc encBits)
    (hb : ComputableInPolyTime b enc encBits) :
    ComputableInPolyTime (fun x => a x ++ b x) enc encBits := by
  have hLa : ComputableInPolyTime a enc (encList encBool) :=
    .of_tidy (ComputableTidilyInPolyTime.bitsToList.comp ha.tidy)
  have hLb : ComputableInPolyTime b enc (encList encBool) :=
    .of_tidy (ComputableTidilyInPolyTime.bitsToList.comp hb.tidy)
  have happ : ComputableInPolyTime (fun x => a x ++ b x) enc (encList encBool) :=
    ComputableInPolyTime.listAppend' hLa hLb
  exact .of_tidy (ComputableTidilyInPolyTime.listToBits.comp happ.tidy)

private theorem polyBitsCons' {α : Type} {enc : α ↪ List Bool}
    {b : α → Bool} {bs : α → List Bool}
    (hb : ComputableInPolyTime b enc encBool)
    (hbs : ComputableInPolyTime bs enc encBits) :
    ComputableInPolyTime (fun x => b x :: bs x) enc encBits := by
  have hL : ComputableInPolyTime bs enc (encList encBool) :=
    .of_tidy (ComputableTidilyInPolyTime.bitsToList.comp hbs.tidy)
  have hc : ComputableInPolyTime (fun x => b x :: bs x) enc (encList encBool) := by fun_prop
  exact .of_tidy (ComputableTidilyInPolyTime.listToBits.comp hc.tidy)

private theorem polyBitsGetD' {α : Type} {enc : α ↪ List Bool}
    {bs : α → List Bool} {n : α → ℕ} {d : Bool}
    (hbs : ComputableInPolyTime bs enc encBits)
    (hn : ComputableInPolyTime n enc encUnary) :
    ComputableInPolyTime (fun x => (bs x).getD (n x) d) enc encBool := by
  have hL : ComputableInPolyTime bs enc (encList encBool) :=
    .of_tidy (ComputableTidilyInPolyTime.bitsToList.comp hbs.tidy)
  fun_prop

private theorem polyBitsLen' {α : Type} {enc : α ↪ List Bool}
    {bs : α → List Bool} (hbs : ComputableInPolyTime bs enc encBits) :
    ComputableInPolyTime (fun x => (bs x).length) enc encUnary := by
  have hL : ComputableInPolyTime bs enc (encList encBool) :=
    .of_tidy (ComputableTidilyInPolyTime.bitsToList.comp hbs.tidy)
  fun_prop

private theorem polyListAllBool {α : Type} {enc : α ↪ List Bool}
    {l : α → List Bool} (hl : ComputableInPolyTime l enc (encList encBool)) :
    ComputableInPolyTime (fun x => (l x).all id) enc encBool := by
  have hcnt : ∀ xs : List Bool, xs.all id = decide ((xs.filter fun b => !b).length = 0) := by
    intro xs; induction xs with
    | nil => rfl
    | cons b tl ih => cases b <;> simp [ih]
  have hf : ComputableInPolyTime (fun x => (l x).filter fun b => !b) enc (encList encBool) := by
    have h1 : ComputableInPolyTime (fun xs : List Bool => xs.filter fun b => !b)
        (encList encBool) (encList encBool) := by fun_prop
    exact h1.comp hl
  have hd : ComputableInPolyTime (fun x => decide (((l x).filter fun b => !b).length = 0))
      enc encBool := by fun_prop
  convert hd using 1; funext x; exact hcnt (l x)

private theorem polyCountLeadingTrues {α : Type} {enc : α ↪ List Bool}
    {bs : α → List Bool} (hbs : ComputableInPolyTime bs enc encBits) :
    ComputableInPolyTime (fun x => countLeadingTrues (bs x)) enc encUnary := by
  have hfilt : ∀ l : List Bool,
      countLeadingTrues l =
        ((List.range l.length).filter fun i => ((l.take (i + 1)).all id)).length := by
    intro l
    induction l with
    | nil => rfl
    | cons b tl ih =>
      rw [List.length_cons, List.range_succ_eq_map]
      cases b
      · simp only [countLeadingTrues, List.filter_cons, List.take_succ_cons, List.take_zero,
          List.all_cons, id_eq, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
        have hz : ((List.map Nat.succ (List.range tl.length)).filter fun _ => false) = [] := by
          rw [List.filter_eq_nil_iff]; intro i _; simp
        rw [hz]; rfl
      · simp only [countLeadingTrues, List.filter_cons, List.take_succ_cons, List.take_zero,
          List.all_cons, List.all_nil, id_eq, Bool.and_self, Bool.true_and, ↓reduceIte,
          List.length_cons]
        have heq : ((List.map Nat.succ (List.range tl.length)).filter
            fun i => (tl.take i).all id).length =
            ((List.range tl.length).filter fun i => (tl.take (i + 1)).all id).length := by
          rw [List.filter_map, List.length_map]
          rfl
        rw [heq, ← ih]
  have hL : ComputableInPolyTime bs enc (encList encBool) :=
    .of_tidy (ComputableTidilyInPolyTime.bitsToList.comp hbs.tidy)
  have hR : ComputableInPolyTime (fun x => List.range (bs x).length) enc (encList encUnary) := by fun_prop
  have hpred : ComputableInPolyTime (fun p : α × ℕ => ((bs p.1).take (p.2 + 1)).all id)
      (encPair enc encUnary) encBool := by
    have htake : ComputableInPolyTime (fun p : α × ℕ => (bs p.1).take (p.2 + 1))
        (encPair enc encUnary) (encList encBool) := by
      have hL' := hL.comp (ComputableInPolyTime.fst enc encUnary)
      fun_prop
    exact polyListAllBool htake
  have hfl : ComputableInPolyTime
      (fun x => (List.range (bs x).length).filter fun i => ((bs x).take (i + 1)).all id)
      enc (encList encUnary) := by
    have hpair : ComputableInPolyTime
        (fun x => ((List.range (bs x).length).map fun i => (x, i)).filter fun p => ((bs p.1).take (p.2 + 1)).all id)
        enc (encList (encPair enc encUnary)) := by
      have hmap : ComputableInPolyTime (fun x => (List.range (bs x).length).map fun i => (x, i))
          enc (encList (encPair enc encUnary)) :=
        ComputableInPolyTime.mapWithInput hR (by fun_prop)
      have hfil : ComputableInPolyTime
          (fun ps : List (α × ℕ) => ps.filter fun p => ((bs p.1).take (p.2 + 1)).all id)
          (encList (encPair enc encUnary)) (encList (encPair enc encUnary)) := by fun_prop
      exact hfil.comp hmap
    have hsnd : ComputableInPolyTime (fun ps : List (α × ℕ) => ps.map Prod.snd)
        (encList (encPair enc encUnary)) (encList encUnary) := by fun_prop
    convert hsnd.comp hpair using 1
    funext x
    change List.filter _ (List.range (bs x).length) =
      List.map Prod.snd (List.filter (fun p : α × ℕ => ((bs p.1).take (p.2 + 1)).all id)
        (List.map (fun i => (x, i)) (List.range (bs x).length)))
    rw [List.filter_map, List.map_map]
    simp [Function.comp_def]
  have hlen : ComputableInPolyTime
      (fun x => ((List.range (bs x).length).filter fun i => ((bs x).take (i + 1)).all id).length)
      enc encUnary := by fun_prop
  convert hlen using 1
  funext x; exact hfilt (bs x)

private theorem polyExtractFramedWord {α : Type} {enc : α ↪ List Bool}
    {L : α → ℕ} {w : α → List Bool}
    (hL : ComputableInPolyTime L enc encUnary)
    (hw : ComputableInPolyTime w enc encBits) :
    ComputableInPolyTime (fun x => extractFramedWord (L x) (w x)) enc encBits := by
  unfold extractFramedWord
  have hR : ComputableInPolyTime (fun x => List.range (L x)) enc (encList encUnary) := by fun_prop
  have hm : ComputableInPolyTime (fun x => (List.range (L x)).map fun i => (w x).getD (2 * i + 1) false)
      enc (encList encBool) := by
    refine ComputableInPolyTime.mapWithInput hR ?_
    exact polyBitsGetD' (hw.comp (ComputableInPolyTime.fst _ _)) (by fun_prop)
  exact .of_tidy (ComputableTidilyInPolyTime.listToBits.comp hm.tidy)

private theorem polyCheckFramedWord {α : Type} {enc : α ↪ List Bool}
    {L : α → ℕ} {w : α → List Bool}
    (hL : ComputableInPolyTime L enc encUnary)
    (hw : ComputableInPolyTime w enc encBits) :
    ComputableInPolyTime (fun x => checkFramedWord (L x) (w x)) enc encBool := by
  unfold checkFramedWord
  have hlen : ComputableInPolyTime (fun x => decide ((w x).length = 2 * L x + 1)) enc encBool := by
    have hwl := polyBitsLen' hw; fun_prop
  have hR : ComputableInPolyTime (fun x => List.range (L x)) enc (encList encUnary) := by fun_prop
  have hm : ComputableInPolyTime (fun x => (List.range (L x)).map fun i => (w x).getD (2 * i) false)
      enc (encList encBool) := by
    refine ComputableInPolyTime.mapWithInput hR ?_
    exact polyBitsGetD' (hw.comp (ComputableInPolyTime.fst _ _)) (by fun_prop)
  have hall : ComputableInPolyTime (fun x => (List.range (L x)).all fun i => (w x).getD (2 * i) false)
      enc encBool := by
    have h := polyListAllBool hm
    convert h using 1; funext x; simp [List.all_map]
  have hlast : ComputableInPolyTime (fun x => !((w x).getD (2 * L x) true)) enc encBool := by
    have hg := polyBitsGetD' (d := true) hw (by fun_prop : ComputableInPolyTime (fun x => 2 * L x) enc encUnary)
    fun_prop
  fun_prop

private theorem polyCheckBgvPolyBits {α : Type} {enc : α ↪ List Bool}
    {N : α → ℕ} {w : α → List Bool}
    (hN : ComputableInPolyTime N enc encUnary)
    (hw : ComputableInPolyTime w enc encBits) :
    ComputableInPolyTime (fun x => checkBgvPolyBits (N x) (w x)) enc encBool := by
  unfold checkBgvPolyBits
  have hlen : ComputableInPolyTime (fun x => decide ((w x).length = 2 * N x)) enc encBool := by
    have hwl := polyBitsLen' hw; fun_prop
  have hR : ComputableInPolyTime (fun x => List.range (N x)) enc (encList encUnary) := by fun_prop
  have hm : ComputableInPolyTime
      (fun x => (List.range (N x)).map fun i => !((w x).getD (2 * i) false && (w x).getD (2 * i + 1) false))
      enc (encList encBool) := by
    refine ComputableInPolyTime.mapWithInput hR ?_
    have hi0 : ComputableInPolyTime (fun p : α × ℕ => 2 * p.2) (encPair enc encUnary) encUnary := by fun_prop
    have hi1 : ComputableInPolyTime (fun p : α × ℕ => 2 * p.2 + 1) (encPair enc encUnary) encUnary := by fun_prop
    have hg0 := polyBitsGetD' (d := false) (hw.comp (ComputableInPolyTime.fst enc encUnary)) hi0
    have hg1 := polyBitsGetD' (d := false) (hw.comp (ComputableInPolyTime.fst enc encUnary)) hi1
    fun_prop
  have hall : ComputableInPolyTime
      (fun x => (List.range (N x)).all fun i => !((w x).getD (2 * i) false && (w x).getD (2 * i + 1) false))
      enc encBool := by
    have h := polyListAllBool hm
    convert h using 1; funext x; simp [List.all_map]
  fun_prop

private theorem polyCheckBgvQuery {α : Type} {enc : α ↪ List Bool}
    {κ : α → ℕ} {q : α → List Bool}
    (hκ : ComputableInPolyTime κ enc encUnary)
    (hq : ComputableInPolyTime q enc encBits) :
    ComputableInPolyTime (fun x => checkBgvQuery (κ x) (q x)) enc encBool := by
  suffices h : ∀ {N : α → ℕ}, ComputableInPolyTime N enc encUnary →
      ComputableInPolyTime (fun x =>
        let L := 2 * N x
        let F := 2 * L + 1
        let f0 := (q x).take F
        let f1 := (q x).drop F
        decide ((q x).length = 2 * F) &&
        checkFramedWord L f0 && checkFramedWord L f1 &&
        checkBgvPolyBits (N x) (extractFramedWord L f0) &&
        checkBgvPolyBits (N x) (extractFramedWord L f1)) enc encBool from
    h (by fun_prop : ComputableInPolyTime (fun x => bgvN (κ x)) enc encUnary)
  intro N hN
  dsimp only
  have hL : ComputableInPolyTime (fun x => 2 * N x) enc encUnary := by fun_prop
  have hF : ComputableInPolyTime (fun x => 2 * (2 * N x) + 1) enc encUnary := by fun_prop
  have hf0 := polyBitsTake' hq hF
  have hf1 := polyBitsDrop' hq hF
  have hlen : ComputableInPolyTime (fun x => decide ((q x).length = 2 * (2 * (2 * N x) + 1))) enc encBool := by
    have hql := polyBitsLen' hq; fun_prop
  have hc0 := polyCheckFramedWord hL hf0
  have hc1 := polyCheckFramedWord hL hf1
  have hp0 := polyCheckBgvPolyBits hN (polyExtractFramedWord hL hf0)
  have hp1 := polyCheckBgvPolyBits hN (polyExtractFramedWord hL hf1)
  fun_prop

theorem computableInPolyTime_bgvChalFn (b : Bool) :
    ComputableInPolyTime (bgvChalFn b) (encPair encBits encBits) (encPair encBits encBits) := by
  unfold bgvChalFn
  let encIn := encPair encBits encBits
  have hq : ComputableInPolyTime (fun p : Bits × Bits => p.1) encIn encBits :=
    ComputableInPolyTime.fst _ _
  have hst : ComputableInPolyTime (fun p : Bits × Bits => p.2) encIn encBits :=
    ComputableInPolyTime.snd _ _
  have hκ : ComputableInPolyTime (fun p : Bits × Bits => countLeadingTrues p.2 / 2) encIn encUnary := by
    have hcl := polyCountLeadingTrues hst
    have hbin : ComputableInPolyTime (fun p : Bits × Bits => countLeadingTrues p.2) encIn encNat :=
      (ComputableInPolyTime.of_tidy ComputableTidilyInPolyTime.unary_to_binary).comp hcl
    have hdiv : ComputableInPolyTime (fun p : Bits × Bits => countLeadingTrues p.2 / 2) encIn encNat :=
      ComputableInPolyTime.binary_div' hbin (ComputableInPolyTime.const 2)
    exact ComputableInPolyTime.binary_to_unary_bounded hdiv hcl (fun p => Nat.div_le_self _ _)
  have hpubLen : ComputableInPolyTime (fun p : Bits × Bits => bgvIndCPAPubLen (countLeadingTrues p.2 / 2))
      encIn encUnary := by
    unfold bgvIndCPAPubLen; fun_prop
  have hpub := polyBitsTake' hst hpubLen
  have hrest := polyBitsDrop' hst hpubLen
  have hspent := polyBitsGetD' (d := false) hrest (ComputableInPolyTime.const 0)
  have hbaseBits := polyBitsDrop' hrest (ComputableInPolyTime.const 1)
  have hcond : ComputableInPolyTime
      (fun p : Bits × Bits => !(((p.2.drop (bgvIndCPAPubLen (countLeadingTrues p.2 / 2))).getD 0 false)) &&
        checkBgvQuery (countLeadingTrues p.2 / 2) p.1) encIn encBool := by
    have hchk := polyCheckBgvQuery hκ hq; fun_prop
  have hbranch : ComputableInPolyTime
      (fun p : Bits × Bits =>
        let κ := countLeadingTrues p.2 / 2
        let pub := p.2.take (bgvIndCPAPubLen κ)
        let baseBits := (p.2.drop (bgvIndCPAPubLen κ)).drop 1
        let N := bgvN κ
        let wQ := bgvWQ κ
        let Q := bgvQ κ
        let L := 2 * N
        let F := 2 * L + 1
        let msgBits := if b then extractFramedWord L (p.1.drop F) else extractFramedWord L (p.1.take F)
        let baseCoeffs := decodeFixedNatList (2 * N) wQ baseBits
        let c0 := baseCoeffs.take N
        let c1Base := (baseCoeffs.drop N).take N
        let m := decodePlainLiftList N Q msgBits
        let c1 := polyAddList N Q c1Base m
        (false :: fixedNatList wQ (c0 ++ c1), pub ++ [true] ++ baseBits))
      encIn (encPair encBits encBits) := by
    dsimp only
    have hN : ComputableInPolyTime (fun p : Bits × Bits => bgvN (countLeadingTrues p.2 / 2)) encIn encUnary := by fun_prop
    have h2N : ComputableInPolyTime (fun p : Bits × Bits => 2 * bgvN (countLeadingTrues p.2 / 2)) encIn encUnary := by fun_prop
    have hwQ : ComputableInPolyTime (fun p : Bits × Bits => bgvWQ (countLeadingTrues p.2 / 2)) encIn encUnary := by fun_prop
    have hQ : ComputableInPolyTime (fun p : Bits × Bits => bgvQ (countLeadingTrues p.2 / 2)) encIn encNat := by fun_prop
    have hF : ComputableInPolyTime (fun p : Bits × Bits => 2 * (2 * bgvN (countLeadingTrues p.2 / 2)) + 1) encIn encUnary := by fun_prop
    have hmsg : ComputableInPolyTime
        (fun p : Bits × Bits =>
          if b then extractFramedWord (2 * bgvN (countLeadingTrues p.2 / 2))
            (p.1.drop (2 * (2 * bgvN (countLeadingTrues p.2 / 2)) + 1))
          else extractFramedWord (2 * bgvN (countLeadingTrues p.2 / 2))
            (p.1.take (2 * (2 * bgvN (countLeadingTrues p.2 / 2)) + 1))) encIn encBits := by
      cases b
      · simpa using polyExtractFramedWord h2N (polyBitsTake' hq hF)
      · simpa using polyExtractFramedWord h2N (polyBitsDrop' hq hF)
    have hbaseCoeffs := computableInPolyTime_decodeFixedNatList h2N hwQ hbaseBits
    have htakeN : ComputableInPolyTime (fun r : List ℕ × ℕ => r.1.take r.2)
        (encPair (encList encNat) encUnary) (encList encNat) := by fun_prop
    have hdropN : ComputableInPolyTime (fun r : List ℕ × ℕ => r.1.drop r.2)
        (encPair (encList encNat) encUnary) (encList encNat) := by fun_prop
    have hc0 := htakeN.comp (hbaseCoeffs.prod hN)
    have hc1Base := htakeN.comp ((hdropN.comp (hbaseCoeffs.prod hN)).prod hN)
    have hm := computableInPolyTime_decodePlainLiftList hN hQ hmsg
    have hc1 := computableInPolyTime_polyAddList hN hQ hc1Base hm
    have hans := polyBitsCons' (ComputableInPolyTime.const false)
      (computableInPolyTime_fixedNatList hwQ (ComputableInPolyTime.listAppend' hc0 hc1))
    have hst' := polyBitsAppend' (polyBitsAppend' hpub (ComputableInPolyTime.const [true])) hbaseBits
    exact hans.prod hst'
  exact ComputableInPolyTime.ite' hcond hbranch
    ((ComputableInPolyTime.const []).prod hst)

/-- Packaged constant-state deterministic TM for `bgvChalFn b`. -/
structure ChalRoutinePkg (b : Bool) where
  m : ℕ
  S : Type
  [fin : Fintype S]
  [decEq : DecidableEq S]
  tm : MultiTapeTM (m + 3) Bool S
  c : ℕ
  e : ℕ
  runs : ∀ (L : ℕ) (q st : List Bool), q.length + st.length ≤ L →
    (routineOfDetTM tm (c * (L + 1) ^ e)).Runs (layout q [] st)
      (PMF.pure (layout q (bgvChalFn b (q, st)).1 (bgvChalFn b (q, st)).2))

attribute [instance] ChalRoutinePkg.fin ChalRoutinePkg.decEq

noncomputable def bgvChalPkg (b : Bool) : ChalRoutinePkg b := by
  have h := LatticeIR.exists_routine_ofTidyPolyTime (computableInPolyTime_bgvChalFn b).tidy
  exact
    { m := Classical.choose h
      S := Classical.choose (Classical.choose_spec h)
      fin := Classical.choose (Classical.choose_spec (Classical.choose_spec h))
      decEq := Classical.choose (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec h)))
      tm := Classical.choose (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec h))))
      c := Classical.choose (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec h)))))
      e := Classical.choose (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec h))))))
      runs := Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec h)))))) }

/-- Inner time bound for `bgvChalPkg b` on inputs of length `≤ bgvQueryLen κ + bgvStateLen κ`. -/
noncomputable def bgvChalInnerTime (b : Bool) (κ : ℕ) : ℕ :=
  (bgvChalPkg b).c * (bgvQueryLen κ + bgvStateLen κ + 1) ^ (bgvChalPkg b).e

/-- Worst-case step bound `Q(κ)` of the guarded BGV oracle routines (polynomial in `κ`). -/
noncomputable def bgvQTime (b : Bool) (κ : ℕ) : ℕ :=
  2 * bgvQueryLen κ + 2 + bgvChalInnerTime b κ

/-- The two inlined oracle routines (`0`: idle message channel, `1`: guarded `Challenge` oracle). -/
noncomputable def bgvRoutines (κ : ℕ) (b : Bool) : Fin 2 → Routine ((bgvChalPkg b).m + 3)
  | ⟨0, _⟩ => idleRoutine (bgvChalPkg b).m
  | ⟨1, _⟩ => guardQueryLen (bgvQueryLen κ) (bgvChalPkg b).tm (bgvChalInnerTime b κ)

theorem bgv_handles (κ : ℕ) (b : Bool) (A : Machine 2) :
    Handles A (bgvRoutines κ b) (bgvDetOracle κ b) (encBgvSession κ) (fun _ => True)
      (bgvQTime b κ) (bgvAnsLen κ) := by
  refine ⟨?_, ?_, ?_⟩
  · intro o; fin_cases o
    · change 1 ≤ bgvQTime b κ; unfold bgvQTime; omega
    · exact le_rfl
  · intro o q s _ _
    fin_cases o
    · simp only [bgvDetOracle, Fin.val_zero, zero_ne_one, ↓reduceIte, PMF.pure_map]
      exact idleRoutine_runs _ _
    · by_cases hlen : q.length ≤ bgvQueryLen κ
      · have htot : q.length + (encBgvSession κ s).length ≤ bgvQueryLen κ + bgvStateLen κ := by
          rw [length_encBgvSession]; omega
        have hinner := (bgvChalPkg b).runs (bgvQueryLen κ + bgvStateLen κ) q (encBgvSession κ s) htot
        have hguard := guardQueryLen_runs_short (bgvQueryLen κ) (bgvChalPkg b).tm
          (bgvChalInnerTime b κ) q (encBgvSession κ s)
          (bgvChalFn b (q, encBgvSession κ s)).1 (bgvChalFn b (q, encBgvSession κ s)).2 hlen hinner
        have hspec := bgvChalFn_spec κ b q s
        change (guardQueryLen (bgvQueryLen κ) (bgvChalPkg b).tm (bgvChalInnerTime b κ)).Runs
          (layout q [] (encBgvSession κ s)) _
        rw [hspec] at hguard
        unfold bgvDetOracle
        simp only [Fin.val_one, ↓reduceIte]
        cases hdec : fromBits (α := BgvPoly (bgvN κ) × BgvPoly (bgvN κ)) q with
        | none =>
          rw [hdec] at hguard; simpa [PMF.pure_map] using hguard
        | some msg =>
          rcases msg with ⟨μ₀, μ₁⟩
          rw [hdec] at hguard
          cases hs : s.spent <;> simpa [hs, PMF.pure_map] using hguard
      · have hlong : bgvQueryLen κ < q.length := by omega
        have hdec_none : fromBits (α := BgvPoly (bgvN κ) × BgvPoly (bgvN κ)) q = none := by
          cases hdec : fromBits (α := BgvPoly (bgvN κ) × BgvPoly (bgvN κ)) q with
          | none => rfl
          | some msg =>
            rcases msg with ⟨μ₀, μ₁⟩
            have hchk := (checkBgvQuery_iff κ q).mpr ⟨μ₀, μ₁, (HasBits.fromBits_eq_some.mp hdec).symm⟩
            simp only [checkBgvQuery, Bool.and_eq_true, decide_eq_true_eq] at hchk
            have : q.length = bgvQueryLen κ := by unfold bgvQueryLen; omega
            omega
        have hguard := guardQueryLen_runs_long (bgvQueryLen κ) (bgvChalPkg b).tm
          (bgvChalInnerTime b κ) q (encBgvSession κ s) hlong
        change (guardQueryLen (bgvQueryLen κ) (bgvChalPkg b).tm (bgvChalInnerTime b κ)).Runs
          (layout q [] (encBgvSession κ s)) _
        simpa [bgvDetOracle, hdec_none, PMF.pure_map] using hguard
  · intro o q s _ _ r hr
    refine ⟨trivial, ?_⟩
    unfold bgvDetOracle at hr
    by_cases ho : o.val = 1
    · simp only [ho, ↓reduceIte] at hr
      cases hdec : fromBits (α := BgvPoly (bgvN κ) × BgvPoly (bgvN κ)) q with
      | none =>
        rw [hdec] at hr; simp only [PMF.mem_support_pure_iff] at hr; subst hr; simp
      | some msg =>
        rcases msg with ⟨μ₀, μ₁⟩
        rw [hdec] at hr
        cases hs : s.spent with
        | false =>
          simp only [hs, Bool.not_false, ↓reduceIte, PMF.mem_support_pure_iff] at hr; subst hr
          change (false :: fixedNatList (bgvWQ κ) (listOfPoly _ ++ listOfPoly _)).length ≤ bgvAnsLen κ
          rw [List.length_cons, length_fixedNatList, List.length_append, length_listOfPoly, length_listOfPoly]
          unfold bgvAnsLen; ring_nf; omega
        | true =>
          simp only [hs, Bool.not_true, Bool.false_eq_true, ↓reduceIte, PMF.mem_support_pure_iff] at hr
          subst hr; simp
    · simp only [ho, ↓reduceIte, PMF.mem_support_pure_iff] at hr; subst hr; simp

/-! ## 4. Preprocessors `prep1` (`GeneralCircularRLWE`) and `prep2` (`RingLWE`) -/

/-- Exact extraction lemma for `ModuleLWE.encodeSample` at rank `1`:
`M_list[r*N + i][0] = (A r 0 i).val` and `b_list[r*N + i] = (b r i).val`. -/
private theorem encodeSample_rank1_unpack {m N q : ℕ} [NeZero q] (hN : 0 < N)
    (pair : Matrix (Fin m) (Fin 1) (Fin N → ZMod q) × (Fin m → Fin N → ZMod q)) :
    let M : List (List ℕ) :=
      List.ofFn fun i : Fin (m * N) =>
        List.ofFn fun j : Fin (1 * N) => (Cslib.Crypto.expandModuleMatrix pair.1 i j).val
    let b : List ℕ :=
      List.ofFn fun c : Fin (m * N) => (Cslib.Crypto.flattenPolyVec pair.2 c).val
    Cslib.Crypto.ModuleLWE.encodeSample pair =
      encPair (encList (encList encNat)) (encList encNat) (M, b) ∧
    (∀ (r : Fin m) (i : Fin N), (M.getD (r.val * N + i.val) []).getD 0 0 = (pair.1 r 0 i).val) ∧
    (∀ (r : Fin m) (i : Fin N), b.getD (r.val * N + i.val) 0 = (pair.2 r i).val) := by
  intro M b
  refine ⟨rfl, fun r i => ?_, fun r i => ?_⟩
  · have hlt : r.val * N + i.val < m * N := by
      have hi := i.isLt
      calc r.val * N + i.val < r.val * N + N := by omega
        _ = (r.val + 1) * N := by ring
        _ ≤ m * N := Nat.mul_le_mul_right N r.isLt
    have hM_len : r.val * N + i.val < M.length := by simp [M, hlt]
    rw [List.getD_eq_getElem _ _ hM_len]
    simp only [M, List.getElem_ofFn]
    have h0_lt : 0 < (List.ofFn fun j : Fin (1 * N) =>
        (Cslib.Crypto.expandModuleMatrix pair.1 ⟨r.val * N + i.val, hlt⟩ j).val).length := by
      simp [hN]
    rw [List.getD_eq_getElem _ _ h0_lt, List.getElem_ofFn]
    simp only [Cslib.Crypto.expandModuleMatrix, Matrix.of_apply, finProdFinEquiv_symm_apply]
    have hdiv : (⟨r.val * N + i.val, hlt⟩ : Fin (m * N)).divNat = r := by
      apply Fin.ext
      change (r.val * N + i.val) / N = r.val
      rw [mul_comm r.val, Nat.mul_add_div hN, Nat.div_eq_of_lt i.isLt, add_zero]
    have hmod : (⟨r.val * N + i.val, hlt⟩ : Fin (m * N)).modNat = i := by
      apply Fin.ext
      change (r.val * N + i.val) % N = i.val
      rw [mul_comm r.val, Nat.mul_add_mod, Nat.mod_eq_of_lt i.isLt]
    have hdiv0 : (⟨0, by omega⟩ : Fin (1 * N)).divNat = 0 := by
      apply Fin.ext; change 0 / N = 0; exact Nat.zero_div N
    have hmod0 : (⟨0, by omega⟩ : Fin (1 * N)).modNat = ⟨0, hN⟩ := by
      apply Fin.ext; change 0 % N = 0; exact Nat.zero_mod N
    rw [hdiv, hmod, hdiv0, hmod0]
    simp only [Cslib.rotMatrix, Matrix.of_apply, Fin.le_def, Nat.zero_le, ↓reduceDIte, Nat.sub_zero,
      Fin.eta]
  · have hlt : r.val * N + i.val < m * N := by
      have hi := i.isLt
      calc r.val * N + i.val < r.val * N + N := by omega
        _ = (r.val + 1) * N := by ring
        _ ≤ m * N := Nat.mul_le_mul_right N r.isLt
    have hb_len : r.val * N + i.val < b.length := by simp [b, hlt]
    rw [List.getD_eq_getElem _ _ hb_len]
    simp only [b, List.getElem_ofFn, Cslib.Crypto.flattenPolyVec, Function.comp_apply,
      Function.uncurry_apply_pair, finProdFinEquiv_symm_apply]
    have hdiv : (⟨r.val * N + i.val, hlt⟩ : Fin (m * N)).divNat = r := by
      apply Fin.ext
      change (r.val * N + i.val) / N = r.val
      rw [mul_comm r.val, Nat.mul_add_div hN, Nat.div_eq_of_lt i.isLt, add_zero]
    have hmod : (⟨r.val * N + i.val, hlt⟩ : Fin (m * N)).modNat = i := by
      apply Fin.ext
      change (r.val * N + i.val) % N = i.val
      rw [mul_comm r.val, Nat.mul_add_mod, Nat.mod_eq_of_lt i.isLt]
    rw [hdiv, hmod]

/-- Upper bound on the bit length of `ModuleLWE.encodeSample` for `rank = 1`, `m` rows, degree `N`,
and modulus `2 ^ w`. -/
private theorem length_encodeSample_rank1_le {m N w : ℕ}
    (pair : Matrix (Fin m) (Fin 1) (Fin N → ZMod (2 ^ w)) × (Fin m → Fin N → ZMod (2 ^ w))) :
    (Cslib.Crypto.ModuleLWE.encodeSample pair).length ≤
      2 * (m * N * (2 * (N * (2 * w + 1)) + 1)) + 1 + m * N * (2 * w + 1) := by
  have hencNat_le : ∀ z : ZMod (2 ^ w), (encNat z.val).length ≤ w := fun z => by
    have h1 : (encNat z.val).length = z.val.bits.length := rfl
    rw [h1, Nat.size_eq_bits_len]
    exact Nat.size_le.mpr z.val_lt
  have hsum_le : ∀ {α : Type} (l : List α) (f : α → ℕ) (B : ℕ),
      (∀ x ∈ l, f x ≤ B) → (l.map f).sum ≤ l.length * B := by
    intro α l f B hB
    induction l with
    | nil => simp
    | cons x xs ih =>
      simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.succ_mul]
      have h1 := hB x (by simp)
      have h2 := ih (fun y hy => hB y (by simp [hy]))
      omega
  have hM : (Cslib.Crypto.ModuleSIS.encodeMatrix pair.1).length ≤
      m * N * (2 * (N * (2 * w + 1)) + 1) := by
    change (encList (encList encNat) _).length ≤ _
    rw [length_encList]
    have h1 := hsum_le (List.ofFn fun i : Fin (m * N) =>
        List.ofFn fun j : Fin (1 * N) => (Cslib.Crypto.expandModuleMatrix pair.1 i j).val)
      (fun row => 2 * ((encList encNat) row).length + 1) (2 * (N * (2 * w + 1)) + 1) (fun row hrow => by
        obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hrow
        rw [length_encList]
        have hrow_le := hsum_le (List.ofFn fun j : Fin (1 * N) =>
            (Cslib.Crypto.expandModuleMatrix pair.1 i j).val)
          (fun v => 2 * (encNat v).length + 1) (2 * w + 1) (fun v hv => by
            obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hv
            have := hencNat_le (Cslib.Crypto.expandModuleMatrix pair.1 i j)
            omega)
        have hmul : 1 * N * (2 * w + 1) = N * (2 * w + 1) := by ring
        rw [List.length_ofFn, hmul] at hrow_le
        have : 2 * ((encList encNat) (List.ofFn fun j : Fin (1 * N) =>
            (Cslib.Crypto.expandModuleMatrix pair.1 i j).val)).length + 1 ≤
            2 * (N * (2 * w + 1)) + 1 := by
          rw [length_encList]; omega
        rw [← length_encList]; exact this)
    simpa [List.length_ofFn] using h1
  have hb : (encList encNat (List.ofFn fun c : Fin (m * N) =>
      (Cslib.Crypto.flattenPolyVec pair.2 c).val)).length ≤ m * N * (2 * w + 1) := by
    rw [length_encList]
    have h1 := hsum_le (List.ofFn fun c : Fin (m * N) =>
        (Cslib.Crypto.flattenPolyVec pair.2 c).val)
      (fun v => 2 * (encNat v).length + 1) (2 * w + 1) (fun v hv => by
        obtain ⟨c, rfl⟩ := List.mem_ofFn.mp hv
        have := hencNat_le (Cslib.Crypto.flattenPolyVec pair.2 c)
        omega)
    simpa [List.length_ofFn] using h1
  change (encPair encBits (encList encNat) _).length ≤ _
  rw [length_encPair]
  exact Nat.add_le_add (Nat.add_le_add_right (Nat.mul_le_mul_left 2 hM) 1) hb

/-- Polynomial upper bound on `GeneralCircularRLWE` sample bit length. -/
def circSampleMaxLen (κ : ℕ) : ℕ :=
  let m := 1 + bgvWQ κ
  let N := bgvN κ
  let w := bgvWQP κ
  2 * (m * N * (2 * (N * (2 * w + 1)) + 1)) + 1 + m * N * (2 * w + 1)

/-- Polynomial upper bound on `RingLWE` (2-sample) bit length. -/
def encSampleMaxLen (κ : ℕ) : ℕ :=
  let m := 2
  let N := bgvN κ
  let w := bgvWQ κ
  2 * (m * N * (2 * (N * (2 * w + 1)) + 1)) + 1 + m * N * (2 * w + 1)

theorem length_circSample_le (κ : ℕ) (pair : ModuleLWE.Pair (bgvCircMod κ)) :
    (Cslib.Crypto.ModuleLWE.encodeSample pair).length ≤ circSampleMaxLen κ := by
  have h := length_encodeSample_rank1_le (m := bgvCircRows κ) (N := bgvN κ) (w := bgvWQP κ) pair
  have hr : bgvCircRows κ = 1 + bgvWQ κ := bgvCircParams_rows κ
  unfold circSampleMaxLen
  dsimp only
  rw [← hr]
  exact h

theorem length_encSample_le (κ : ℕ) (pair : ModuleLWE.Pair (bgvEncParams κ).toModule) :
    (Cslib.Crypto.ModuleLWE.encodeSample pair).length ≤ encSampleMaxLen κ := by
  exact length_encodeSample_rank1_le (m := 2) (N := bgvN κ) (w := bgvWQ κ) pair

/-- Preprocessor 1 (`GeneralCircularRLWE` → `encBgvSession`): unpacks `(pk, evk)` from `(M, b)` and
samples fresh `base ← encBaseLaw κ pk` using `encCoins κ` coins. -/
def prep1Coins (x : ℕ × (List (List ℕ) × List ℕ)) : ℕ := encCoins x.1

def prep1Fn (p : (ℕ × (List (List ℕ) × List ℕ)) × List Bool) : Bits :=
  let κ := p.1.1
  let M := p.1.2.1
  let b := p.1.2.2
  let coins := p.2
  let N := bgvN κ
  let wQ := bgvWQ κ
  let wQP := bgvWQP κ
  let Q := bgvQ κ
  let η := bgvEta κ
  let a0QP := (List.range N).map fun i => (M.getD i []).getD 0 0
  let b0QP := (List.range N).map fun i => b.getD i 0
  let a0 := modList Q a0QP
  let b0 := modList Q b0QP
  let pkBits := fixedNatList wQ (a0 ++ b0)
  let rk0Flat := ((List.range wQ).map fun j =>
    (List.range N).map fun i => (M.getD ((j + 1) * N + i) []).getD 0 0).flatten
  let rk1Flat := ((List.range wQ).map fun j =>
    (List.range N).map fun i => b.getD ((j + 1) * N + i) 0).flatten
  let evkBits := fixedNatList wQP (rk0Flat ++ rk1Flat)
  let pub := encodeTuple [List.replicate κ true, encodeTuple [pkBits, evkBits]]
  let lenU := N * 2
  let lenE := N * (2 * η)
  let u := sampleCbdList N 1 Q (coins.take lenU)
  let e1 := sampleCbdList N η Q ((coins.drop lenU).take lenE)
  let e2 := sampleCbdList N η Q (((coins.drop lenU).drop lenE).take lenE)
  let c0 := polyAddList N Q (polyMulList N Q a0 u) (polyScaleList N Q 3 e1)
  let c1 := polyAddList N Q (polyMulList N Q b0 u) (polyScaleList N Q 3 e2)
  pub ++ [false] ++ fixedNatList wQ (c0 ++ c1)

/-- Preprocessor 2 (`RingLWE` → `encBgvSession`): scales `(A, b)` by unit `3` to obtain
`(pk, base)` and samples uniform `evk` from `2 * wQ * N * wQP` coins. -/
def prep2Coins (x : ℕ × (List (List ℕ) × List ℕ)) : ℕ :=
  2 * bgvWQ x.1 * bgvN x.1 * bgvWQP x.1

def prep2Fn (p : (ℕ × (List (List ℕ) × List ℕ)) × List Bool) : Bits :=
  let κ := p.1.1
  let M := p.1.2.1
  let b := p.1.2.2
  let coins := p.2
  let N := bgvN κ
  let wQ := bgvWQ κ
  let Q := bgvQ κ
  let a0 := polyScaleList N Q 3 ((List.range N).map fun i => (M.getD i []).getD 0 0)
  let a1 := polyScaleList N Q 3 ((List.range N).map fun i => (M.getD (N + i) []).getD 0 0)
  let b0 := polyScaleList N Q 3 ((List.range N).map fun i => b.getD i 0)
  let b1 := polyScaleList N Q 3 ((List.range N).map fun i => b.getD (N + i) 0)
  let pkBits := fixedNatList wQ (a0 ++ a1)
  let pub := encodeTuple [List.replicate κ true, encodeTuple [pkBits, coins]]
  pub ++ [false] ++ fixedNatList wQ (b0 ++ b1)

/-! ### Polynomial-time certificates for `prep1` and `prep2` -/

private abbrev PrepIn := ℕ × (List (List ℕ) × List ℕ)
private abbrev encPrepIn : PrepIn ↪ List Bool :=
  encPair encUnary (encPair (encList (encList encNat)) (encList encNat))

private theorem polyFrame {α : Type} {enc : α ↪ List Bool}
    {w : α → Bits} (hw : ComputableInPolyTime w enc encBits) :
    ComputableInPolyTime (fun x => frame (w x)) enc encBits := by
  have hbase : ComputableInPolyTime (fun bs : List Bool => frame bs) encBits encBits := by
    have hL : ComputableInPolyTime (fun bs : List Bool => bs) encBits (encList encBool) :=
      .of_tidy ComputableTidilyInPolyTime.bitsToList
    have hf : ComputableInPolyTime (fun bs : List Bool => bs.flatMap (fun b => [true, b])) encBits encBits :=
      .of_tidy (ComputableTidilyInPolyTime.flatMapToBitsWithInput hL.tidy
        (by
          have h2 : ComputableInPolyTime (fun p : List Bool × Bool => [true, p.2])
              (encPair encBits encBool) (encList encBool) := by fun_prop
          exact ComputableTidilyInPolyTime.listToBits.comp h2.tidy))
    have hfl : ComputableInPolyTime (fun bs : List Bool => bs.flatMap (fun b => [true, b]))
        encBits (encList encBool) := .of_tidy (ComputableTidilyInPolyTime.bitsToList.comp hf.tidy)
    have ha : ComputableInPolyTime (fun bs : List Bool => bs.flatMap (fun b => [true, b]) ++ [false])
        encBits (encList encBool) := ComputableInPolyTime.listAppend' hfl (ComputableInPolyTime.const [false])
    have h1 : ComputableInPolyTime (fun bs : List Bool => bs.flatMap (fun b => [true, b]) ++ [false])
        encBits encBits := .of_tidy (ComputableTidilyInPolyTime.listToBits.comp ha.tidy)
    convert h1 using 1
    funext bs; induction bs with | nil => rfl | cons b bs ih => simp [frame, ih]
  exact hbase.comp hw

private theorem polyEncodeTuple2 {α : Type} {enc : α ↪ List Bool}
    {a b : α → Bits}
    (ha : ComputableInPolyTime a enc encBits)
    (hb : ComputableInPolyTime b enc encBits) :
    ComputableInPolyTime (fun x => encodeTuple [a x, b x]) enc encBits := by
  have h : ComputableInPolyTime (fun x => frame (a x) ++ frame (b x)) enc encBits :=
    polyBitsAppend' (polyFrame ha) (polyFrame hb)
  convert h using 1
  funext x; change frame (a x) ++ (frame (b x) ++ []) = frame (a x) ++ frame (b x); simp

private theorem polyReplicateTrue {α : Type} {enc : α ↪ List Bool}
    {n : α → ℕ} (hn : ComputableInPolyTime n enc encUnary) :
    ComputableInPolyTime (fun x => List.replicate (n x) true) enc encBits := by
  have h : ComputableInPolyTime (fun k : ℕ => List.replicate k true) encUnary (encList encBool) := by fun_prop
  exact (ComputableInPolyTime.of_tidy (ComputableTidilyInPolyTime.listToBits.comp h.tidy)).comp hn

private theorem polyModList' {α : Type} {enc : α ↪ List Bool}
    {q : α → ℕ} {xs : α → List ℕ}
    (hq : ComputableInPolyTime q enc encNat)
    (hxs : ComputableInPolyTime xs enc (encList encNat)) :
    ComputableInPolyTime (fun x => modList (q x) (xs x)) enc (encList encNat) := by
  unfold modList
  refine ComputableInPolyTime.mapWithInput hxs ?_
  exact .of_tidy (ComputableTidilyInPolyTime.binary_mod'
    (ComputableTidilyInPolyTime.snd enc encNat) (hq.comp (ComputableInPolyTime.fst enc encNat)).tidy)

private theorem polySampleCbdList' {α : Type} {enc : α ↪ List Bool}
    {count η q : α → ℕ} {bs : α → List Bool}
    (hc : ComputableInPolyTime count enc encUnary)
    (hη : ComputableInPolyTime η enc encUnary)
    (hq : ComputableInPolyTime q enc encNat)
    (hbs : ComputableInPolyTime bs enc encBits) :
    ComputableInPolyTime (fun x => sampleCbdList (count x) (η x) (q x) (bs x)) enc (encList encNat) := by
  unfold sampleCbdList
  have hR : ComputableInPolyTime (fun x => BitString.listRows (count x) (2 * η x) (bs x))
      enc (encList encBits) := by fun_prop
  exact ComputableInPolyTime.mapWithInput hR (by fun_prop)

theorem computableInPolyTime_prep1Coins :
    ComputableInPolyTime prep1Coins encPrepIn encUnary := by
  unfold prep1Coins encCoins
  have hκ : ComputableInPolyTime (fun x : PrepIn => x.1) encPrepIn encUnary :=
    ComputableInPolyTime.fst _ _
  fun_prop

theorem computableInPolyTime_prep2Coins :
    ComputableInPolyTime prep2Coins encPrepIn encUnary := by
  unfold prep2Coins
  have hκ : ComputableInPolyTime (fun x : PrepIn => x.1) encPrepIn encUnary :=
    ComputableInPolyTime.fst _ _
  fun_prop

theorem computableInPolyTime_prep1Fn :
    ComputableInPolyTime prep1Fn (encPair encPrepIn encBits) encBits := by
  unfold prep1Fn
  let encIn := encPair encPrepIn encBits
  have hκ : ComputableInPolyTime (fun p : PrepIn × List Bool => p.1.1) encIn encUnary :=
    (ComputableInPolyTime.fst encUnary _).comp (ComputableInPolyTime.fst encPrepIn encBits)
  have hM : ComputableInPolyTime (fun p : PrepIn × List Bool => p.1.2.1) encIn (encList (encList encNat)) :=
    (ComputableInPolyTime.fst _ _).comp ((ComputableInPolyTime.snd _ _).comp (ComputableInPolyTime.fst _ _))
  have hb : ComputableInPolyTime (fun p : PrepIn × List Bool => p.1.2.2) encIn (encList encNat) :=
    (ComputableInPolyTime.snd _ _).comp ((ComputableInPolyTime.snd _ _).comp (ComputableInPolyTime.fst _ _))
  have hcoins : ComputableInPolyTime (fun p : PrepIn × List Bool => p.2) encIn encBits :=
    ComputableInPolyTime.snd _ _
  have hN : ComputableInPolyTime (fun p : PrepIn × List Bool => bgvN p.1.1) encIn encUnary := by fun_prop
  have hwQ : ComputableInPolyTime (fun p : PrepIn × List Bool => bgvWQ p.1.1) encIn encUnary := by fun_prop
  have hwQP : ComputableInPolyTime (fun p : PrepIn × List Bool => bgvWQP p.1.1) encIn encUnary := by fun_prop
  have hQ : ComputableInPolyTime (fun p : PrepIn × List Bool => bgvQ p.1.1) encIn encNat := by fun_prop
  have hη : ComputableInPolyTime (fun p : PrepIn × List Bool => bgvEta p.1.1) encIn encUnary := by fun_prop
  have hQ_pos : ∀ p : PrepIn × List Bool, 0 < bgvQ p.1.1 := fun _ => by unfold bgvQ; positivity
  have hRN : ComputableInPolyTime (fun p : PrepIn × List Bool => List.range (bgvN p.1.1)) encIn (encList encUnary) := by fun_prop
  have hRwQ : ComputableInPolyTime (fun p : PrepIn × List Bool => List.range (bgvWQ p.1.1)) encIn (encList encUnary) := by fun_prop
  have ha0QP : ComputableInPolyTime
      (fun p : PrepIn × List Bool => (List.range (bgvN p.1.1)).map fun i => (p.1.2.1.getD i []).getD 0 0)
      encIn (encList encNat) := by
    refine ComputableInPolyTime.mapWithInput hRN ?_
    have hM' := hM.comp (ComputableInPolyTime.fst encIn encUnary)
    fun_prop
  have hb0QP : ComputableInPolyTime
      (fun p : PrepIn × List Bool => (List.range (bgvN p.1.1)).map fun i => p.1.2.2.getD i 0)
      encIn (encList encNat) := by
    refine ComputableInPolyTime.mapWithInput hRN ?_
    have hb' := hb.comp (ComputableInPolyTime.fst encIn encUnary)
    fun_prop
  have ha0 := polyModList' hQ ha0QP
  have hb0 := polyModList' hQ hb0QP
  have hpkBits := computableInPolyTime_fixedNatList hwQ (ComputableInPolyTime.listAppend' ha0 hb0)
  have hflat : ComputableInPolyTime (fun xs : List (List ℕ) => xs.flatten) (encList (encList encNat)) (encList encNat) := by
    fun_prop
  have hrk0 : ComputableInPolyTime
      (fun p : PrepIn × List Bool =>
        ((List.range (bgvWQ p.1.1)).map fun j =>
          (List.range (bgvN p.1.1)).map fun i => (p.1.2.1.getD ((j + 1) * bgvN p.1.1 + i) []).getD 0 0).flatten)
      encIn (encList encNat) := by
    refine hflat.comp (ComputableInPolyTime.mapWithInput hRwQ ?_)
    have hRNj : ComputableInPolyTime (fun q : (PrepIn × List Bool) × ℕ => List.range (bgvN q.1.1.1))
        (encPair encIn encUnary) (encList encUnary) := by
      have hκ' := hκ.comp (ComputableInPolyTime.fst encIn encUnary); fun_prop
    refine ComputableInPolyTime.mapWithInput hRNj ?_
    have hM' : ComputableInPolyTime (fun r : ((PrepIn × List Bool) × ℕ) × ℕ => r.1.1.1.2.1)
        (encPair (encPair encIn encUnary) encUnary) (encList (encList encNat)) :=
      hM.comp ((ComputableInPolyTime.fst encIn encUnary).comp (ComputableInPolyTime.fst (encPair encIn encUnary) encUnary))
    have hN' : ComputableInPolyTime (fun r : ((PrepIn × List Bool) × ℕ) × ℕ => bgvN r.1.1.1.1)
        (encPair (encPair encIn encUnary) encUnary) encUnary :=
      hN.comp ((ComputableInPolyTime.fst encIn encUnary).comp (ComputableInPolyTime.fst (encPair encIn encUnary) encUnary))
    have hj : ComputableInPolyTime (fun r : ((PrepIn × List Bool) × ℕ) × ℕ => r.1.2)
        (encPair (encPair encIn encUnary) encUnary) encUnary := by fun_prop
    have hi : ComputableInPolyTime (fun r : ((PrepIn × List Bool) × ℕ) × ℕ => r.2)
        (encPair (encPair encIn encUnary) encUnary) encUnary := by fun_prop
    have hidx : ComputableInPolyTime (fun r : ((PrepIn × List Bool) × ℕ) × ℕ => (r.1.2 + 1) * bgvN r.1.1.1.1 + r.2)
        (encPair (encPair encIn encUnary) encUnary) encUnary := by fun_prop
    fun_prop
  have hrk1 : ComputableInPolyTime
      (fun p : PrepIn × List Bool =>
        ((List.range (bgvWQ p.1.1)).map fun j =>
          (List.range (bgvN p.1.1)).map fun i => p.1.2.2.getD ((j + 1) * bgvN p.1.1 + i) 0).flatten)
      encIn (encList encNat) := by
    refine hflat.comp (ComputableInPolyTime.mapWithInput hRwQ ?_)
    have hRNj : ComputableInPolyTime (fun q : (PrepIn × List Bool) × ℕ => List.range (bgvN q.1.1.1))
        (encPair encIn encUnary) (encList encUnary) := by
      have hκ' := hκ.comp (ComputableInPolyTime.fst encIn encUnary); fun_prop
    refine ComputableInPolyTime.mapWithInput hRNj ?_
    have hb' : ComputableInPolyTime (fun r : ((PrepIn × List Bool) × ℕ) × ℕ => r.1.1.1.2.2)
        (encPair (encPair encIn encUnary) encUnary) (encList encNat) :=
      hb.comp ((ComputableInPolyTime.fst encIn encUnary).comp (ComputableInPolyTime.fst (encPair encIn encUnary) encUnary))
    have hN' : ComputableInPolyTime (fun r : ((PrepIn × List Bool) × ℕ) × ℕ => bgvN r.1.1.1.1)
        (encPair (encPair encIn encUnary) encUnary) encUnary :=
      hN.comp ((ComputableInPolyTime.fst encIn encUnary).comp (ComputableInPolyTime.fst (encPair encIn encUnary) encUnary))
    have hj : ComputableInPolyTime (fun r : ((PrepIn × List Bool) × ℕ) × ℕ => r.1.2)
        (encPair (encPair encIn encUnary) encUnary) encUnary := by fun_prop
    have hi : ComputableInPolyTime (fun r : ((PrepIn × List Bool) × ℕ) × ℕ => r.2)
        (encPair (encPair encIn encUnary) encUnary) encUnary := by fun_prop
    have hidx : ComputableInPolyTime (fun r : ((PrepIn × List Bool) × ℕ) × ℕ => (r.1.2 + 1) * bgvN r.1.1.1.1 + r.2)
        (encPair (encPair encIn encUnary) encUnary) encUnary := by fun_prop
    fun_prop
  have hevkBits := computableInPolyTime_fixedNatList hwQP (ComputableInPolyTime.listAppend' hrk0 hrk1)
  have hpub := polyEncodeTuple2 (polyReplicateTrue hκ) (polyEncodeTuple2 hpkBits hevkBits)
  have hlenU : ComputableInPolyTime (fun p : PrepIn × List Bool => bgvN p.1.1 * 2) encIn encUnary := by fun_prop
  have hlenE : ComputableInPolyTime (fun p : PrepIn × List Bool => bgvN p.1.1 * (2 * bgvEta p.1.1)) encIn encUnary := by fun_prop
  have hu := polySampleCbdList' hN (ComputableInPolyTime.const 1) hQ (polyBitsTake' hcoins hlenU)
  have he1 := polySampleCbdList' hN hη hQ (polyBitsTake' (polyBitsDrop' hcoins hlenU) hlenE)
  have he2 := polySampleCbdList' hN hη hQ (polyBitsTake' (polyBitsDrop' (polyBitsDrop' hcoins hlenU) hlenE) hlenE)
  have hc0 := computableInPolyTime_polyAddList hN hQ
    (computableInPolyTime_polyMulList hN hQ hQ_pos ha0 hu)
    (computableInPolyTime_polyScaleList hN hQ (ComputableInPolyTime.const 3) he1)
  have hc1 := computableInPolyTime_polyAddList hN hQ
    (computableInPolyTime_polyMulList hN hQ hQ_pos hb0 hu)
    (computableInPolyTime_polyScaleList hN hQ (ComputableInPolyTime.const 3) he2)
  have hbase := computableInPolyTime_fixedNatList hwQ (ComputableInPolyTime.listAppend' hc0 hc1)
  exact polyBitsAppend' (polyBitsAppend' hpub (ComputableInPolyTime.const [false])) hbase

theorem computableInPolyTime_prep2Fn :
    ComputableInPolyTime prep2Fn (encPair encPrepIn encBits) encBits := by
  unfold prep2Fn
  let encIn := encPair encPrepIn encBits
  have hκ : ComputableInPolyTime (fun p : PrepIn × List Bool => p.1.1) encIn encUnary :=
    (ComputableInPolyTime.fst encUnary _).comp (ComputableInPolyTime.fst encPrepIn encBits)
  have hM : ComputableInPolyTime (fun p : PrepIn × List Bool => p.1.2.1) encIn (encList (encList encNat)) :=
    (ComputableInPolyTime.fst _ _).comp ((ComputableInPolyTime.snd _ _).comp (ComputableInPolyTime.fst _ _))
  have hb : ComputableInPolyTime (fun p : PrepIn × List Bool => p.1.2.2) encIn (encList encNat) :=
    (ComputableInPolyTime.snd _ _).comp ((ComputableInPolyTime.snd _ _).comp (ComputableInPolyTime.fst _ _))
  have hcoins : ComputableInPolyTime (fun p : PrepIn × List Bool => p.2) encIn encBits :=
    ComputableInPolyTime.snd _ _
  have hN : ComputableInPolyTime (fun p : PrepIn × List Bool => bgvN p.1.1) encIn encUnary := by fun_prop
  have hwQ : ComputableInPolyTime (fun p : PrepIn × List Bool => bgvWQ p.1.1) encIn encUnary := by fun_prop
  have hQ : ComputableInPolyTime (fun p : PrepIn × List Bool => bgvQ p.1.1) encIn encNat := by fun_prop
  have hRN : ComputableInPolyTime (fun p : PrepIn × List Bool => List.range (bgvN p.1.1)) encIn (encList encUnary) := by fun_prop
  have ha0r : ComputableInPolyTime
      (fun p : PrepIn × List Bool => (List.range (bgvN p.1.1)).map fun i => (p.1.2.1.getD i []).getD 0 0)
      encIn (encList encNat) := by
    refine ComputableInPolyTime.mapWithInput hRN ?_
    have hM' := hM.comp (ComputableInPolyTime.fst encIn encUnary); fun_prop
  have ha1r : ComputableInPolyTime
      (fun p : PrepIn × List Bool => (List.range (bgvN p.1.1)).map fun i => (p.1.2.1.getD (bgvN p.1.1 + i) []).getD 0 0)
      encIn (encList encNat) := by
    refine ComputableInPolyTime.mapWithInput hRN ?_
    have hM' := hM.comp (ComputableInPolyTime.fst encIn encUnary)
    have hN' := hN.comp (ComputableInPolyTime.fst encIn encUnary); fun_prop
  have hb0r : ComputableInPolyTime
      (fun p : PrepIn × List Bool => (List.range (bgvN p.1.1)).map fun i => p.1.2.2.getD i 0)
      encIn (encList encNat) := by
    refine ComputableInPolyTime.mapWithInput hRN ?_
    have hb' := hb.comp (ComputableInPolyTime.fst encIn encUnary); fun_prop
  have hb1r : ComputableInPolyTime
      (fun p : PrepIn × List Bool => (List.range (bgvN p.1.1)).map fun i => p.1.2.2.getD (bgvN p.1.1 + i) 0)
      encIn (encList encNat) := by
    refine ComputableInPolyTime.mapWithInput hRN ?_
    have hb' := hb.comp (ComputableInPolyTime.fst encIn encUnary)
    have hN' := hN.comp (ComputableInPolyTime.fst encIn encUnary); fun_prop
  have ha0 := computableInPolyTime_polyScaleList hN hQ (ComputableInPolyTime.const 3) ha0r
  have ha1 := computableInPolyTime_polyScaleList hN hQ (ComputableInPolyTime.const 3) ha1r
  have hb0 := computableInPolyTime_polyScaleList hN hQ (ComputableInPolyTime.const 3) hb0r
  have hb1 := computableInPolyTime_polyScaleList hN hQ (ComputableInPolyTime.const 3) hb1r
  have hpkBits := computableInPolyTime_fixedNatList hwQ (ComputableInPolyTime.listAppend' ha0 ha1)
  have hpub := polyEncodeTuple2 (polyReplicateTrue hκ) (polyEncodeTuple2 hpkBits hcoins)
  have hbase := computableInPolyTime_fixedNatList hwQ (ComputableInPolyTime.listAppend' hb0 hb1)
  exact polyBitsAppend' (polyBitsAppend' hpub (ComputableInPolyTime.const [false])) hbase

/-- Packaged constant-state randomized preprocessor machine. -/
structure PrepPkg (coins : PrepIn → ℕ) (G : PrepIn × List Bool → Bits) where
  k : ℕ
  S : Type
  [fin : Finite S]
  ptm : MultiTapePTM k Bool (Option S)
  c : ℕ
  e : ℕ
  run_eq : ∀ T a, c * ((encPrepIn a).length + 1) ^ e ≤ T →
    (Machine.ofPTM ptm T).run (encPrepIn a) =
      (BitString.uniformList (coins a)).map (fun w => G (a, w))

attribute [instance] PrepPkg.fin

noncomputable def mkPrepPkg {coins : PrepIn → ℕ} {G : PrepIn × List Bool → Bits}
    (hc : ComputableInPolyTime coins encPrepIn encUnary)
    (hG : ComputableInPolyTime G (encPair encPrepIn encBits) encBits) :
    PrepPkg coins G := by
  have h := LatticeIR.exists_polyRandMachine (encIn := encPrepIn) (encOut := encBits) hc hG
  exact
    { k := Classical.choose h
      S := Classical.choose (Classical.choose_spec h)
      fin := Classical.choose (Classical.choose_spec (Classical.choose_spec h))
      ptm := Classical.choose (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec h)))
      c := Classical.choose (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec h))))
      e := Classical.choose (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec h)))))
      run_eq := (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec h)))))).2.2 }

noncomputable def prep1Pkg := mkPrepPkg computableInPolyTime_prep1Coins computableInPolyTime_prep1Fn
noncomputable def prep2Pkg := mkPrepPkg computableInPolyTime_prep2Coins computableInPolyTime_prep2Fn

/-- Preprocessor 1 machine on `(κ, GeneralCircularRLWE sample)` with polynomial clock. -/
noncomputable def prep1Machine (κ : ℕ) : Machine 0 :=
  Machine.ofPTM prep1Pkg.ptm
    (prep1Pkg.c * (2 * κ + 1 + circSampleMaxLen κ + 1) ^ prep1Pkg.e)

/-- Preprocessor 2 machine on `(κ, RingLWE sample)` with polynomial clock. -/
noncomputable def prep2Machine (κ : ℕ) : Machine 0 :=
  Machine.ofPTM prep2Pkg.ptm
    (prep2Pkg.c * (2 * κ + 1 + encSampleMaxLen κ + 1) ^ prep2Pkg.e)

/-! ### Exact output laws of `prep1Machine` and `prep2Machine` -/

private theorem uniform_bits_evk (κ : ℕ) :
    BitString.uniformList (2 * bgvWQ κ * bgvN κ * bgvWQP κ) =
      (PMF.uniformOfFintype (BgvEvk κ)).map bits := by
  let L := 2 * bgvWQ κ * bgvN κ * bgvWQP κ
  have hcard : Fintype.card (BgvEvk κ) = 2 ^ L := by
    rw [Fintype.card_congr (bgvEvkEquiv κ)]
    simp only [Fintype.card_prod, Fintype.card_fun, Fintype.card_fin, ZMod.card]
    rw [bgvQP, ← pow_mul, ← pow_mul, ← pow_add]
    dsimp only [L]; congr 1; ring
  let toVec : BgvEvk κ → (Fin L → Bool) := fun evk i =>
    (bits evk)[i.val]'(by rw [bits_bgvEvk_length]; exact i.isLt)
  have hbij : Function.Bijective toVec := by
    rw [Fintype.bijective_iff_injective_and_card]
    refine ⟨fun a b h => HasBits.bits_injective (List.ext_getElem
      ((bits_bgvEvk_length a).trans (bits_bgvEvk_length b).symm) fun i hi _ => by
        exact congrFun h ⟨i, by dsimp only [L]; rw [← bits_bgvEvk_length a]; exact hi⟩), ?_⟩
    dsimp only [L] at hcard ⊢
    rw [hcard, Fintype.card_fun, Fintype.card_bool, Fintype.card_fin]
  let e : BgvEvk κ ≃ (Fin L → Bool) := Equiv.ofBijective toVec hbij
  have hmap : (PMF.uniformOfFintype (BgvEvk κ)).map e = PMF.uniformOfFintype (Fin L → Bool) := by
    classical
    ext y
    rw [PMF.map_apply, tsum_eq_single (e.symm y)]
    · simp [PMF.uniformOfFintype_apply, Fintype.card_congr e]
    · intro a ha
      have hne : y ≠ e a := fun h => ha (by rw [h, e.symm_apply_apply])
      simp [hne]
  change (PMF.uniformOfFintype (Fin L → Bool)).map List.ofFn = _
  rw [← hmap, PMF.map_comp]
  congr 1; funext evk
  apply List.ext_getElem (by simp [bits_bgvEvk_length, L])
  intro i hi _
  simp [Function.comp_apply, e, toVec]

private theorem length_frame_word (w : List Bool) : (frame w).length = 2 * w.length + 1 := by
  induction w with
  | nil => rfl
  | cons b w ih => simp [frame, ih]; omega

private theorem listOfPoly_getElem_val {N q : ℕ} {inst : NeZero q}
    (p : Negacyclic (ZMod q) N) (i : ℕ) (hi : i < N) :
    (@listOfPoly N q inst p)[i]'(by simp [listOfPoly, hi]) = (p.coeffs ⟨i, hi⟩).val := by
  simp [listOfPoly]

private theorem evk_bits_from_lists (κ : ℕ) (evk : BgvEvk κ) (rk0 rk1 : List (List ℕ))
    (hrk0_len : rk0.length = bgvWQ κ) (hrk1_len : rk1.length = bgvWQ κ)
    (hrk0 : ∀ (j : Fin (bgvWQ κ)), rk0[j.val]'(by rw [hrk0_len]; exact j.isLt) = listOfPoly (evk.rk0 j))
    (hrk1 : ∀ (j : Fin (bgvWQ κ)), rk1[j.val]'(by rw [hrk1_len]; exact j.isLt) = listOfPoly (evk.rk1 j)) :
    fixedNatList (bgvWQP κ) (rk0.flatten ++ rk1.flatten) = bits evk := by
  have heq_flat : ∀ (xs : List (List ℕ)) (F : Fin (bgvWQ κ) → Negacyclic (ZMod (bgvQP κ)) (bgvN κ))
      (hlen : xs.length = bgvWQ κ),
      (∀ (j : Fin (bgvWQ κ)), xs[j.val]'(by rw [hlen]; exact j.isLt) = listOfPoly (F j)) →
      xs.flatten = (List.finRange (bgvWQ κ)).flatMap fun j => listOfPoly (F j) := by
    intro xs F hlen hget
    have hxs : xs = (List.finRange (bgvWQ κ)).map fun j => listOfPoly (F j) := by
      apply List.ext_getElem (by simp [hlen])
      intro i hi _
      simp only [List.getElem_map, List.getElem_finRange]
      exact hget ⟨i, by omega⟩
    rw [hxs, List.flatten_eq_flatMap, List.flatMap_map]; rfl
  change fixedNatList (bgvWQP κ) (rk0.flatten ++ rk1.flatten) = fixedNatList (bgvWQP κ) (evkCoeffs evk)
  congr 1; unfold evkCoeffs
  have h1 := heq_flat rk0 evk.rk0 hrk0_len hrk0
  have h2 := heq_flat rk1 evk.rk1 hrk1_len hrk1
  rw [h1, h2]

/-- Running `prependWordMachine` then `prep1Machine` on `encodeSample pair` yields
`encBgvSession κ ⟨pe.1, pe.2, false, base⟩` with `base ← encBaseLaw κ pe.1`. -/
theorem run_prep1_sample (κ : ℕ) (pair : ModuleLWE.Pair (bgvCircMod κ)) :
    let pe := extractPkEvk κ pair
    ((prependWordMachine (frame (encUnary κ)) (circSampleMaxLen κ)).andThenLin
      (prep1Machine κ)).run (Cslib.Crypto.ModuleLWE.encodeSample pair) =
    (encBaseLaw κ pe.1).map fun base => encBgvSession κ ⟨pe.1, pe.2, false, base⟩ := by
  intro pe
  have hNpos : 0 < bgvN κ := by unfold bgvN; positivity
  have hQ_pos : 0 < bgvQ κ := by unfold bgvQ; positivity
  have hrows : (bgvCircMod κ).m = 1 + bgvWQ κ := bgvCircParams_rows κ
  let M := List.ofFn fun i : Fin ((bgvCircMod κ).m * bgvN κ) =>
    List.ofFn fun j : Fin (1 * bgvN κ) => (Cslib.Crypto.expandModuleMatrix pair.1 i j).val
  let b := List.ofFn fun c : Fin ((bgvCircMod κ).m * bgvN κ) =>
    (Cslib.Crypto.flattenPolyVec pair.2 c).val
  obtain ⟨henc, hM_get, hb_get⟩ :=
    encodeSample_rank1_unpack (m := (bgvCircMod κ).m) (N := bgvN κ)
      (q := (bgvCircMod κ).q) hNpos pair
  rw [Machine.run_andThenLin, run_prependWordMachine _ _ (length_circSample_le κ pair), PMF.pure_bind]
  have hcat : frame (encUnary κ) ++ Cslib.Crypto.ModuleLWE.encodeSample pair = encPrepIn (κ, (M, b)) :=
    congrArg (frame (encUnary κ) ++ ·) henc
  rw [hcat]
  have hin_len : (encPrepIn (κ, (M, b))).length ≤ 2 * κ + 1 + circSampleMaxLen κ := by
    rw [← hcat, List.length_append, length_frame_word]
    have hu : (encUnary κ).length = κ := List.length_replicate
    have hs := length_circSample_le κ pair
    omega
  rw [prep1Machine, prep1Pkg.run_eq _ (κ, (M, b))
    (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left (Nat.add_le_add_right hin_len 1) _))]
  -- Show `a0 = listOfPoly pe.1.a`, `b0 = listOfPoly pe.1.b`, and `evkBits = bits pe.2`
  have hproj_val : ∀ z : ZMod (bgvQP κ), z.val % bgvQ κ = (projQP κ z).val := fun z => by
    unfold projQP
    have hdvd : bgvQ κ ∣ bgvQP κ := by rw [bgvQP_eq_mul κ]; exact dvd_mul_right _ _
    rw [ZMod.castHom_apply, ZMod.cast_eq_val, ZMod.val_natCast]
  have ha0_eq : modList (bgvQ κ) ((List.range (bgvN κ)).map fun i => (M.getD i []).getD 0 0) =
      listOfPoly pe.1.a := by
    apply List.ext_getElem (by simp [modList])
    intro i hi _
    have hiN : i < bgvN κ := by simpa [modList] using hi
    simp only [modList, List.getElem_map, List.getElem_range]
    rw [listOfPoly_getElem_val pe.1.a i hiN]
    have hm := hM_get ⟨0, by rw [hrows]; omega⟩ ⟨i, hiN⟩
    simp only [Nat.zero_mul, zero_add] at hm
    change (M.getD i []).getD 0 0 = _ at hm
    rw [hm]
    exact hproj_val (pair.1 ⟨0, by rw [hrows]; omega⟩ ⟨0, by simp [bgvCircMod]⟩ ⟨i, hiN⟩)
  have hb0_eq : modList (bgvQ κ) ((List.range (bgvN κ)).map fun i => b.getD i 0) =
      listOfPoly pe.1.b := by
    apply List.ext_getElem (by simp [modList])
    intro i hi _
    have hiN : i < bgvN κ := by simpa [modList] using hi
    simp only [modList, List.getElem_map, List.getElem_range]
    rw [listOfPoly_getElem_val pe.1.b i hiN]
    have hb' := hb_get ⟨0, by rw [hrows]; omega⟩ ⟨i, hiN⟩
    simp only [Nat.zero_mul, zero_add] at hb'
    change b.getD i 0 = _ at hb'
    rw [hb']
    exact hproj_val (pair.2 ⟨0, by rw [hrows]; omega⟩ ⟨i, hiN⟩)
  have hevk_eq : fixedNatList (bgvWQP κ)
      (((List.range (bgvWQ κ)).map fun j =>
          (List.range (bgvN κ)).map fun i => (M.getD ((j + 1) * bgvN κ + i) []).getD 0 0).flatten ++
       ((List.range (bgvWQ κ)).map fun j =>
          (List.range (bgvN κ)).map fun i => b.getD ((j + 1) * bgvN κ + i) 0).flatten) = bits pe.2 := by
    refine evk_bits_from_lists κ pe.2 _ _ (by simp) (by simp) (fun j => ?_) (fun j => ?_)
    · apply List.ext_getElem (by simp)
      intro i hi _
      have hiN : i < bgvN κ := by simpa using hi
      simp only [List.getElem_map, List.getElem_range]
      rw [listOfPoly_getElem_val (pe.2.rk0 j) i hiN]
      exact hM_get ⟨j.val + 1, by rw [hrows]; omega⟩ ⟨i, hiN⟩
    · apply List.ext_getElem (by simp)
      intro i hi _
      have hiN : i < bgvN κ := by simpa using hi
      simp only [List.getElem_map, List.getElem_range]
      rw [listOfPoly_getElem_val (pe.2.rk1 j) i hiN]
      exact hb_get ⟨j.val + 1, by rw [hrows]; omega⟩ ⟨i, hiN⟩
  -- Match the random `base` law using `bgvImpl_run_enc_eq_shift` at `μ = 0`!
  have henc0 := bgvImpl_run_enc_eq_shift κ pe.1 ⟨fun _ => 0⟩
  rw [bgvImpl_run_enc] at henc0
  have hlift0 : liftPlain (⟨fun _ => 0⟩ : BgvPoly (bgvN κ)) = 0 := by
    ext i; simp [liftPlain, liftMod3]
  have hdec0 : decodePlainLiftList (bgvN κ) (bgvQ κ) (bits (⟨fun _ => 0⟩ : BgvPoly (bgvN κ))) =
      List.replicate (bgvN κ) 0 := by
    apply List.ext_getElem (by simp [decodePlainLiftList])
    intro i hi _
    have hiN : i < bgvN κ := by simpa [decodePlainLiftList] using hi
    simp only [decodePlainLiftList, List.getElem_map, BitString.listRows, List.getElem_range,
      List.getElem_replicate]
    have hrow : BitString.listRow 2 i (bits (⟨fun _ => 0⟩ : BgvPoly (bgvN κ))) = encodeZMod3 0 := by
      have hbits : bits (⟨fun _ => 0⟩ : BgvPoly (bgvN κ)) =
          (List.ofFn (fun _ : Fin (bgvN κ) => (0 : ZMod 3))).flatMap encodeZMod3 := rfl
      rw [hbits]
      simpa [List.append_nil] using
        BitString.listRow_flatMap_append encodeZMod3 (List.ofFn fun _ : Fin (bgvN κ) => (0 : ZMod 3))
          (fun _ _ => encodeZMod3_length _) [] i (by simp [hiN])
    rw [hrow]; rfl
  have hadd0 : ∀ (xs : List ℕ), xs.length = bgvN κ → (∀ x ∈ xs, x < bgvQ κ) →
      polyAddList (bgvN κ) (bgvQ κ) xs (List.replicate (bgvN κ) 0) = xs := fun xs hlen hlt => by
    apply List.ext_getElem (by simp [polyAddList, hlen])
    intro i hi _
    have hiN : i < bgvN κ := by simpa [polyAddList] using hi
    have hrep : (List.replicate (bgvN κ) 0).getD i 0 = 0 := by
      rw [List.getD_eq_getElem _ _ (by simp [hiN]), List.getElem_replicate]
    simp only [polyAddList, List.getElem_map, List.getElem_range,
      List.getD_eq_getElem _ _ (by rw [hlen]; exact hiN), hrep, add_zero]
    exact Nat.mod_eq_of_lt (hlt _ (List.getElem_mem _))
  -- Map `henc0` by stripping the leading `false` tag and prepending `bgvPub ++ [false]`!
  have hstrip := congrArg (PMF.map fun ws : List Bits =>
      bgvPub κ pe.1 pe.2 ++ [false] ++ (ws.getD 0 []).drop 1) henc0
  rw [PMF.map_comp, PMF.map_comp] at hstrip
  have hsubQ : ∀ (p : Negacyclic (ZMod (bgvQ κ)) (bgvN κ)) {i1 i2 : NeZero (bgvQ κ)},
      @listOfPoly (bgvN κ) (bgvQ κ) i1 p = @listOfPoly (bgvN κ) (bgvQ κ) i2 p := fun _ {i1 i2} => by
    cases Subsingleton.elim i1 i2; rfl
  refine Eq.trans ?_ (hstrip.trans ?_)
  · apply PMF.map_congr_on_support; intro coins _
    dsimp only [Function.comp_apply, prep1Fn, encFn]
    have hκ0 : ([bits (unary κ), bits pe.1, bits (⟨fun _ => 0⟩ : BgvPoly (bgvN κ))].getD 0 []).length = κ := by
      simp [bits_unary]
    have hpk_dec : decodeFixedNatList (2 * bgvN κ) (bgvWQ κ) (bits pe.1) =
        listOfPoly pe.1.a ++ listOfPoly pe.1.b := by
      have hlen : (listOfPoly pe.1.a ++ listOfPoly pe.1.b).length = 2 * bgvN κ := by simp; ring
      have hlt : ∀ x ∈ listOfPoly pe.1.a ++ listOfPoly pe.1.b, x < 2 ^ bgvWQ κ := by
        intro x hx; rcases List.mem_append.mp hx with hx | hx
        · exact mem_listOfPoly_lt pe.1.a hx
        · exact mem_listOfPoly_lt pe.1.b hx
      have hbits_pk : bits pe.1 = fixedNatList (bgvWQ κ) (listOfPoly pe.1.a ++ listOfPoly pe.1.b) := by
        change fixedNatList (bgvWQ κ) _ = fixedNatList (bgvWQ κ) _
        congr 1
      rw [hbits_pk]
      simpa [hlen] using decodeFixedNatList_fixedNatList (w := bgvWQ κ) _ hlt
    have hta : (decodeFixedNatList (2 * bgvN κ) (bgvWQ κ) (bits pe.1)).take (bgvN κ) = listOfPoly pe.1.a := by
      rw [hpk_dec, List.take_left' (length_listOfPoly pe.1.a)]
    have htb : ((decodeFixedNatList (2 * bgvN κ) (bgvWQ κ) (bits pe.1)).drop (bgvN κ)).take (bgvN κ) =
        listOfPoly pe.1.b := by
      rw [hpk_dec, List.drop_left' (length_listOfPoly pe.1.a), List.take_of_length_le (by simp)]
    rw [hκ0]
    simp only [List.getD_cons_zero, List.getD_cons_succ, hta, htb, hdec0, List.drop_succ_cons,
      List.drop_zero, ha0_eq, hb0_eq, hevk_eq]
    rw [hadd0 _ (length_polyAddList _ _ _ _) (fun x hx => mem_polyAddList_lt hQ_pos _ _ hx)]
    have hpk_b : fixedNatList (bgvWQ κ) (listOfPoly pe.1.a ++ listOfPoly pe.1.b) = bits pe.1 := by
      change fixedNatList (bgvWQ κ) _ = fixedNatList (bgvWQ κ) _
      congr 1
    rw [hpk_b]; rfl
  · apply PMF.map_congr_on_support; intro base _
    simp only [Function.comp_apply, hlift0, map_zero, add_zero, List.getD_cons_zero]
    change bgvPub κ pe.1 pe.2 ++ [false] ++ fixedNatList (bgvWQ κ) _ =
      bgvPub κ pe.1 pe.2 ++ [false] ++ fixedNatList (bgvWQ κ) _
    congr 1

/-- Running `prependWordMachine` then `prep2Machine` on `encodeSample pair` yields
`encBgvSession κ ⟨sc.1, evk, false, sc.2⟩` with `sc = scale3Pair κ pair` and `evk ← Uniform`. -/
theorem run_prep2_sample (κ : ℕ) (pair : ModuleLWE.Pair (bgvEncParams κ).toModule) :
    let sc := scale3Pair κ pair
    ((prependWordMachine (frame (encUnary κ)) (encSampleMaxLen κ)).andThenLin
      (prep2Machine κ)).run (Cslib.Crypto.ModuleLWE.encodeSample pair) =
    (PMF.uniformOfFintype (BgvEvk κ)).map fun evk => encBgvSession κ ⟨sc.1, evk, false, sc.2⟩ := by
  intro sc
  have hNpos : 0 < bgvN κ := by unfold bgvN; positivity
  let M := List.ofFn fun i : Fin ((bgvEncParams κ).toModule.m * bgvN κ) =>
    List.ofFn fun j : Fin (1 * bgvN κ) => (Cslib.Crypto.expandModuleMatrix pair.1 i j).val
  let b := List.ofFn fun c : Fin ((bgvEncParams κ).toModule.m * bgvN κ) =>
    (Cslib.Crypto.flattenPolyVec pair.2 c).val
  obtain ⟨henc, hM_get, hb_get⟩ :=
    encodeSample_rank1_unpack (m := (bgvEncParams κ).toModule.m) (N := bgvN κ)
      (q := (bgvEncParams κ).toModule.q) hNpos pair
  rw [Machine.run_andThenLin, run_prependWordMachine _ _ (length_encSample_le κ pair), PMF.pure_bind]
  have hcat : frame (encUnary κ) ++ Cslib.Crypto.ModuleLWE.encodeSample pair = encPrepIn (κ, (M, b)) :=
    congrArg (frame (encUnary κ) ++ ·) henc
  rw [hcat]
  have hin_len : (encPrepIn (κ, (M, b))).length ≤ 2 * κ + 1 + encSampleMaxLen κ := by
    rw [← hcat, List.length_append, length_frame_word]
    have hu : (encUnary κ).length = κ := List.length_replicate
    have hs := length_encSample_le κ pair
    omega
  rw [prep2Machine, prep2Pkg.run_eq _ (κ, (M, b))
    (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left (Nat.add_le_add_right hin_len 1) _))]
  dsimp only [prep2Coins]
  rw [uniform_bits_evk κ, PMF.map_comp]
  have h3lt : 3 < bgvQ κ := by
    unfold bgvQ bgvWQ bgvQHalf bgvLowHalf bgvDropHalf
    have : 2 ^ 2 ≤ 2 ^ (2 * (10 + 4 * Nat.size (κ + 1) + (10 + 4 * Nat.size (κ + 1)))) :=
      Nat.pow_le_pow_right (by decide) (by omega)
    omega
  have h3val : (3 : ZMod (bgvQ κ)).val = 3 := by
    rw [show (3 : ZMod (bgvQ κ)) = ((3 : ℕ) : ZMod (bgvQ κ)) by rfl,
      ZMod.val_natCast, Nat.mod_eq_of_lt h3lt]
  have hscale_eq : ∀ (f : Fin (bgvN κ) → ZMod (bgvQ κ)) (xs : List ℕ),
      (∀ i : Fin (bgvN κ), xs.getD i.val 0 = (f i).val) →
      polyScaleList (bgvN κ) (bgvQ κ) 3 xs = listOfPoly (mulThreeEquiv κ (Negacyclic.ofCoeffs f)) := by
    intro f xs hxs
    apply List.ext_getElem (by simp [polyScaleList])
    intro i hi _
    have hiN : i < bgvN κ := by simpa [polyScaleList] using hi
    simp only [polyScaleList, List.getElem_map, List.getElem_range, hxs ⟨i, hiN⟩]
    rw [listOfPoly_getElem_val _ i hiN]
    simp only [mulThreeEquiv, Equiv.coe_fn_mk, IsUnit.unit_spec]
    change 3 * (f ⟨i, hiN⟩).val % bgvQ κ = (((3 : ℕ) : ZMod (bgvQ κ)) * f ⟨i, hiN⟩).val
    rw [ZMod.val_mul, ZMod.val_natCast, Nat.mod_eq_of_lt h3lt]
  have hm0 : 0 < (bgvEncParams κ).toModule.m := by simp [bgvEncParams, RingLWE.Params.toModule]
  have hm1 : 1 < (bgvEncParams κ).toModule.m := by simp [bgvEncParams, RingLWE.Params.toModule]
  have ha0 : polyScaleList (bgvN κ) (bgvQ κ) 3 ((List.range (bgvN κ)).map fun i => (M.getD i []).getD 0 0) =
      listOfPoly sc.1.a :=
    hscale_eq _ _ fun i => by
      have hi : i.val < ((List.range (bgvN κ)).map fun i => (M.getD i []).getD 0 0).length := by simp [i.isLt]
      rw [List.getD_eq_getElem _ _ hi, List.getElem_map, List.getElem_range]
      have hm := hM_get ⟨0, hm0⟩ i
      rw [show (0 : ℕ) * bgvN κ + i.val = i.val by ring] at hm
      change (M.getD i.val []).getD 0 0 = _ at hm
      rw [hm]
      exact congrArg ZMod.val (congrFun (congrArg₂ pair.1 (Fin.ext rfl) (Fin.ext rfl)) i)
  have ha1 : polyScaleList (bgvN κ) (bgvQ κ) 3 ((List.range (bgvN κ)).map fun i => (M.getD (bgvN κ + i) []).getD 0 0) =
      listOfPoly sc.1.b :=
    hscale_eq _ _ fun i => by
      have hi : i.val < ((List.range (bgvN κ)).map fun i => (M.getD (bgvN κ + i) []).getD 0 0).length := by simp [i.isLt]
      rw [List.getD_eq_getElem _ _ hi, List.getElem_map, List.getElem_range]
      have hm := hM_get ⟨1, hm1⟩ i
      rw [show (1 : ℕ) * bgvN κ + i.val = bgvN κ + i.val by ring] at hm
      change (M.getD (bgvN κ + i.val) []).getD 0 0 = _ at hm
      rw [hm]
      exact congrArg ZMod.val (congrFun (congrArg₂ pair.1 (Fin.ext rfl) (Fin.ext rfl)) i)
  have hb0 : polyScaleList (bgvN κ) (bgvQ κ) 3 ((List.range (bgvN κ)).map fun i => b.getD i 0) =
      listOfPoly sc.2.1 :=
    hscale_eq _ _ fun i => by
      have hi : i.val < ((List.range (bgvN κ)).map fun i => b.getD i 0).length := by simp [i.isLt]
      rw [List.getD_eq_getElem _ _ hi, List.getElem_map, List.getElem_range]
      have hb' := hb_get ⟨0, hm0⟩ i
      rw [show (0 : ℕ) * bgvN κ + i.val = i.val by ring] at hb'
      change b.getD i.val 0 = _ at hb'
      rw [hb']
      exact congrArg ZMod.val (congrFun (congrArg pair.2 (Fin.ext rfl)) i)
  have hb1 : polyScaleList (bgvN κ) (bgvQ κ) 3 ((List.range (bgvN κ)).map fun i => b.getD (bgvN κ + i) 0) =
      listOfPoly sc.2.2 :=
    hscale_eq _ _ fun i => by
      have hi : i.val < ((List.range (bgvN κ)).map fun i => b.getD (bgvN κ + i) 0).length := by simp [i.isLt]
      rw [List.getD_eq_getElem _ _ hi, List.getElem_map, List.getElem_range]
      have hb' := hb_get ⟨1, hm1⟩ i
      rw [show (1 : ℕ) * bgvN κ + i.val = bgvN κ + i.val by ring] at hb'
      change b.getD (bgvN κ + i.val) 0 = _ at hb'
      rw [hb']
      exact congrArg ZMod.val (congrFun (congrArg pair.2 (Fin.ext rfl)) i)
  apply PMF.map_congr_on_support; intro evk _
  dsimp only [Function.comp_apply, prep2Fn]
  rw [ha0, ha1, hb0, hb1]
  have hsubQ : ∀ (p : Negacyclic (ZMod (bgvQ κ)) (bgvN κ)) {i1 i2 : NeZero (bgvQ κ)},
      @listOfPoly (bgvN κ) (bgvQ κ) i1 p = @listOfPoly (bgvN κ) (bgvQ κ) i2 p := fun _ {i1 i2} => by
    cases Subsingleton.elim i1 i2; rfl
  have hpk_b : fixedNatList (bgvWQ κ) (listOfPoly sc.1.a ++ listOfPoly sc.1.b) = bits sc.1 := by
    change fixedNatList (bgvWQ κ) (listOfPoly sc.1.a ++ listOfPoly sc.1.b) =
      fixedNatList (bgvWQ κ) (listOfPoly sc.1.a ++ listOfPoly sc.1.b)
    exact congrArg (fixedNatList (bgvWQ κ)) (congrArg₂ (· ++ ·) (hsubQ sc.1.a) (hsubQ sc.1.b))
  rw [hpk_b]
  unfold encBgvSession bgvPub
  rfl

/-! ## 5. 4-stage distinguishers, acceptance probabilities, and cost bounds -/

/-- Upper bound on `pairOut o (encBgvSession κ s)` length whenever `A.time ≤ 2 ^ κ`. -/
def bgvPairBound (κ : ℕ) : ℕ :=
  2 ^ κ + 2 + 2 * bgvStateLen κ

/-- Tail machine: inline `A` with guarded routines, then project `A`'s output via `outputMachine`. -/
noncomputable def bgvTail (κ : ℕ) (b : Bool) (A : Machine 2) : Machine 0 :=
  (inlineOracleClip A (bgvRoutines κ b) (bgvIndCPAPubLen κ) (bgvStateLen κ)
    (bgvQTime b κ) (bgvAnsLen κ)).andThenLin
  (outputMachine (bgvPairBound κ))

/-- Distinguisher `B₁(κ, b, A)` against `GeneralCircularRLWE.Game (bgvCircParams κ)`. -/
noncomputable def bgvDist1 (κ : ℕ) (b : Bool) (A : Machine 2) : Machine 0 :=
  ((prependWordMachine (frame (encUnary κ)) (circSampleMaxLen κ)).andThenLin (prep1Machine κ)).andThenLin
    (bgvTail κ b A)

/-- Distinguisher `B₂(κ, b, A)` against `RingLWE.Game (bgvEncParams κ)`. -/
noncomputable def bgvDist2 (κ : ℕ) (b : Bool) (A : Machine 2) : Machine 0 :=
  ((prependWordMachine (frame (encUnary κ)) (encSampleMaxLen κ)).andThenLin (prep2Machine κ)).andThenLin
    (bgvTail κ b A)

/-- Running the inline + output tail on `encBgvSession κ s` yields `A.runWith bgvDetOracle`. -/
private theorem run_tail_session (κ : ℕ) (b : Bool) (A : Machine 2) (hT : A.time ≤ 2 ^ κ)
    (s : BgvSession κ) :
    (bgvTail κ b A).run (encBgvSession κ s) =
    (A.runWith (bgvDetOracle κ b) (bgvPub κ s.pk s.evk) s).map Prod.fst := by
  unfold bgvTail
  have hpub_len : (bgvPub κ s.pk s.evk).length = bgvIndCPAPubLen κ := length_bgvIndCPAPub s.pk s.evk
  have henc : encBgvSession κ s =
      bgvPub κ s.pk s.evk ++
        ([s.spent] ++ fixedNatList (bgvWQ κ) (listOfPoly s.base.1 ++ listOfPoly s.base.2)) := by
    unfold encBgvSession; rw [List.append_assoc]
  rw [Machine.run_andThenLin
      (inlineOracleClip A (bgvRoutines κ b) (bgvIndCPAPubLen κ) (bgvStateLen κ) (bgvQTime b κ) (bgvAnsLen κ))
      (outputMachine (bgvPairBound κ)),
    henc,
    run_inlineOracleClip A (bgvRoutines κ b) (bgvIndCPAPubLen κ) (bgvStateLen κ)
      (bgvQTime b κ) (bgvAnsLen κ) (bgvDetOracle κ b) (encBgvSession κ) (fun _ => True)
      (bgv_handles κ b A) (fun s' _ => (length_encBgvSession κ s').le) s trivial
      (bgvPub κ s.pk s.evk) _ hpub_len henc,
    PMF.bind_map, ← PMF.bind_pure_comp]
  apply PMF.bind_congr_on_support; intro r hr
  dsimp only [Function.comp_apply]
  have ho_le : r.1.length ≤ 2 ^ κ := (runWith_output_length_le A _ _ _ r hr).trans hT
  have hpair_le : (pairOut r.1 (encBgvSession κ r.2)).length ≤ bgvPairBound κ := by
    rw [length_pairOut, length_encBgvSession]
    unfold bgvPairBound; omega
  exact run_outputMachine r.1 (encBgvSession κ r.2) hpair_le

/-- Hybrid acceptance probabilities (`H0`, `H1`, `H2`). -/
noncomputable def bgvH0 (κ : ℕ) (b : Bool) (A : Machine 2) : ℝ :=
  (((GeneralCircularRLWE.singleSampleLaw (bgvCircComp κ) (bgvCircShift κ)).bind fun pair =>
      let pe := extractPkEvk κ pair
      (encBaseLaw κ pe.1).bind fun base =>
        (A.runWith (bgvDetOracle κ b) (bgvPub κ pe.1 pe.2) ⟨pe.1, pe.2, false, base⟩).map Prod.fst)
    [true]).toReal

noncomputable def bgvH1 (κ : ℕ) (b : Bool) (A : Machine 2) : ℝ :=
  (((PMF.uniformOfFintype (BgvPK κ × BgvEvk κ)).bind fun pe =>
      (encBaseLaw κ pe.1).bind fun base =>
        (A.runWith (bgvDetOracle κ b) (bgvPub κ pe.1 pe.2) ⟨pe.1, pe.2, false, base⟩).map Prod.fst)
    [true]).toReal

noncomputable def bgvH2 (κ : ℕ) (b : Bool) (A : Machine 2) : ℝ :=
  (((PMF.uniformOfFintype (BgvPK κ × BgvEvk κ)).bind fun pe =>
      (PMF.uniformOfFintype (BgvBase κ)).bind fun base =>
        (A.runWith (bgvDetOracle κ b) (bgvPub κ pe.1 pe.2) ⟨pe.1, pe.2, false, base⟩).map Prod.fst)
    [true]).toReal

theorem bgvH2_eq (κ : ℕ) (A : Machine 2) : bgvH2 κ true A = bgvH2 κ false A := by
  unfold bgvH2
  refine congrArg (fun μ : PMF Bits => (μ [true]).toReal) ?_
  apply PMF.bind_congr_on_support; intro pe _
  rw [← runWith_bgvDrawEarly, ← runWith_bgvDrawEarly, bgvLiveOracle_uniform_indep]

theorem acceptProb_bgvDist1_real (κ : ℕ) (b : Bool) (A : Machine 2) (hT : A.time ≤ 2 ^ κ) :
    (bgvDist1 κ b A).acceptProb (GeneralCircularRLWE.realLaw (bgvCircParams κ)) = bgvH0 κ b A := by
  unfold bgvDist1 bgvH0
  rw [Machine.acceptProb_andThenLin
    ((prependWordMachine (frame (encUnary κ)) (circSampleMaxLen κ)).andThenLin (prep1Machine κ))
    (bgvTail κ b A)]
  unfold Machine.acceptProb
  rw [bgvCircParams, GeneralCircularRLWE.realLaw_single (bgvCircComp κ) (bgvCircShift κ),
    PMF.bind_map, PMF.bind_bind]
  refine congrArg (fun μ : PMF Bits => (μ [true]).toReal) ?_
  apply PMF.bind_congr_on_support; intro pair _
  dsimp only [Function.comp_apply]
  rw [run_prep1_sample κ pair, PMF.bind_map]
  apply PMF.bind_congr_on_support; intro base _
  exact run_tail_session κ b A hT _

theorem acceptProb_bgvDist1_ideal (κ : ℕ) (b : Bool) (A : Machine 2) (hT : A.time ≤ 2 ^ κ) :
    (bgvDist1 κ b A).acceptProb (GeneralCircularRLWE.idealLaw (bgvCircParams κ)) = bgvH1 κ b A := by
  unfold bgvDist1 bgvH1
  rw [Machine.acceptProb_andThenLin
    ((prependWordMachine (frame (encUnary κ)) (circSampleMaxLen κ)).andThenLin (prep1Machine κ))
    (bgvTail κ b A)]
  unfold Machine.acceptProb
  rw [bgvCircParams, GeneralCircularRLWE.idealLaw_single (bgvCircComp κ) (bgvCircShift κ),
    ModuleLWE.idealLaw_eq (bgvCircMod κ),
    ← extractPkEvk_uniform κ, PMF.bind_map, PMF.bind_map, PMF.bind_bind]
  refine congrArg (fun μ : PMF Bits => (μ [true]).toReal) ?_
  apply PMF.bind_congr_on_support; intro pair _
  dsimp only [Function.comp_apply]
  rw [run_prep1_sample κ pair, PMF.bind_map]
  apply PMF.bind_congr_on_support; intro base _
  exact run_tail_session κ b A hT _

theorem acceptProb_bgvDist2_real (κ : ℕ) (b : Bool) (A : Machine 2) (hT : A.time ≤ 2 ^ κ) :
    (bgvDist2 κ b A).acceptProb (ModuleLWE.realLaw (bgvEncParams κ).toModule) = bgvH1 κ b A := by
  unfold bgvDist2 bgvH1
  rw [Machine.acceptProb_andThenLin
    ((prependWordMachine (frame (encUnary κ)) (encSampleMaxLen κ)).andThenLin (prep2Machine κ))
    (bgvTail κ b A)]
  unfold Machine.acceptProb
  rw [ModuleLWE.realLaw_eq, PMF.bind_map, PMF.bind_bind]
  refine congrArg (fun μ : PMF Bits => (μ [true]).toReal) ?_
  dsimp only [Function.comp_apply]
  have h1 : (Cslib.Crypto.ModuleLWE.sampleLaw (ModuleLWE.secretLaw (bgvEncParams κ).toModule)
        (ModuleLWE.errorLaw (bgvEncParams κ).toModule)).bind
      (fun pair =>
        (((prependWordMachine (frame (encUnary κ)) (encSampleMaxLen κ)).andThenLin
          (prep2Machine κ)).run (Cslib.Crypto.ModuleLWE.encodeSample pair)).bind (bgvTail κ b A).run) =
      ((Cslib.Crypto.ModuleLWE.sampleLaw (ModuleLWE.secretLaw (bgvEncParams κ).toModule)
        (ModuleLWE.errorLaw (bgvEncParams κ).toModule)).map (scale3Pair κ)).bind fun sc =>
        (PMF.uniformOfFintype (BgvEvk κ)).bind fun evk =>
          (A.runWith (bgvDetOracle κ b) (bgvPub κ sc.1 evk) ⟨sc.1, evk, false, sc.2⟩).map Prod.fst := by
    rw [PMF.bind_map]
    apply PMF.bind_congr_on_support; intro pair _
    dsimp only [Function.comp_apply]
    rw [run_prep2_sample κ pair, PMF.bind_map]
    apply PMF.bind_congr_on_support; intro evk _
    exact run_tail_session κ b A hT _
  rw [h1, scale3Pair_real, ← PMF.uniformOfFintype_prod (α := BgvPK κ) (β := BgvEvk κ),
    PMF.bind_bind, PMF.bind_bind]
  apply PMF.bind_congr_on_support; intro pk _
  rw [PMF.bind_map, PMF.bind_map]
  simp only [Function.comp_def]
  rw [PMF.bind_comm]

theorem acceptProb_bgvDist2_ideal (κ : ℕ) (b : Bool) (A : Machine 2) (hT : A.time ≤ 2 ^ κ) :
    (bgvDist2 κ b A).acceptProb (ModuleLWE.idealLaw (bgvEncParams κ).toModule) = bgvH2 κ b A := by
  unfold bgvDist2 bgvH2
  rw [Machine.acceptProb_andThenLin
    ((prependWordMachine (frame (encUnary κ)) (encSampleMaxLen κ)).andThenLin (prep2Machine κ))
    (bgvTail κ b A)]
  unfold Machine.acceptProb
  rw [ModuleLWE.idealLaw_eq, PMF.bind_map, PMF.bind_bind]
  refine congrArg (fun μ : PMF Bits => (μ [true]).toReal) ?_
  dsimp only [Function.comp_apply]
  have h1 : (PMF.uniformOfFintype (ModuleLWE.Pair (bgvEncParams κ).toModule)).bind
      (fun pair =>
        (((prependWordMachine (frame (encUnary κ)) (encSampleMaxLen κ)).andThenLin
          (prep2Machine κ)).run (Cslib.Crypto.ModuleLWE.encodeSample pair)).bind (bgvTail κ b A).run) =
      ((PMF.uniformOfFintype (ModuleLWE.Pair (bgvEncParams κ).toModule)).map (scale3Pair κ)).bind fun sc =>
        (PMF.uniformOfFintype (BgvEvk κ)).bind fun evk =>
          (A.runWith (bgvDetOracle κ b) (bgvPub κ sc.1 evk) ⟨sc.1, evk, false, sc.2⟩).map Prod.fst := by
    rw [PMF.bind_map]
    apply PMF.bind_congr_on_support; intro pair _
    dsimp only [Function.comp_apply]
    rw [run_prep2_sample κ pair, PMF.bind_map]
    apply PMF.bind_congr_on_support; intro evk _
    exact run_tail_session κ b A hT _
  rw [h1, scale3Pair_ideal]
  conv_lhs => rw [← PMF.uniformOfFintype_prod (α := BgvPK κ) (β := BgvBase κ)]
  conv_rhs => rw [← PMF.uniformOfFintype_prod (α := BgvPK κ) (β := BgvEvk κ)]
  rw [PMF.bind_bind, PMF.bind_bind]
  apply PMF.bind_congr_on_support; intro pk _
  rw [PMF.bind_map, PMF.bind_map]
  simp only [Function.comp_def]
  rw [PMF.bind_comm]

/-! ### Polynomial overhead bounds on `bgvDist1` and `bgvDist2` -/

private theorem eventually_poly_le_two_pow (d : ℕ) (C : ℕ) :
    ∀ᶠ κ : ℕ in atTop, C * (κ + 1) ^ d ≤ 2 ^ κ := by
  have hlim : Tendsto (fun κ : ℕ => ((C : ℝ) * ((κ : ℝ) + 1) ^ d) / (2 : ℝ) ^ κ) atTop (𝓝 0) := by
    have h1 := ((Real.isLittleO_pow_exp_atTop (n := d)).tendsto_div_nhds_zero.comp
      ((tendsto_natCast_atTop_atTop (R := ℝ)).const_mul_atTop (Real.log_pos (by norm_num : (1 : ℝ) < 2))))
    have h2 : Tendsto (fun κ : ℕ => ((κ : ℝ) + 1) ^ d / (2 : ℝ) ^ κ) atTop (𝓝 0) := by
      have hshift : Tendsto (fun κ : ℕ => ((κ + 1 : ℕ) : ℝ) ^ d / (2 : ℝ) ^ (κ + 1)) atTop (𝓝 0) := by
        have hbase : Tendsto (fun n : ℕ => (n : ℝ) ^ d / (2 : ℝ) ^ n) atTop (𝓝 0) := by
          have hlog : 0 < Real.log 2 := Real.log_pos (by norm_num)
          have h := (h1.div_const ((Real.log 2) ^ d))
          rw [zero_div] at h
          apply h.congr'
          filter_upwards with n
          simp only [Function.comp_apply, mul_pow]
          rw [mul_comm (Real.log 2) (n : ℝ), Real.exp_nat_mul, Real.exp_log (by norm_num : (0 : ℝ) < 2),
            div_div, mul_comm ((2 : ℝ) ^ n), ← div_div,
            mul_div_cancel_left₀ _ (pow_ne_zero d hlog.ne')]
        exact hbase.comp (tendsto_add_atTop_nat 1)
      have hmul := hshift.const_mul (2 : ℝ)
      rw [mul_zero] at hmul
      apply hmul.congr'
      filter_upwards with κ
      simp only [Function.comp_apply, Nat.cast_add, Nat.cast_one, pow_succ]
      ring
    simpa [mul_div_assoc] using h2.const_mul (C : ℝ)
  filter_upwards [hlim.eventually_le_const (show (0 : ℝ) < 1 by norm_num)] with κ hκ
  have hpos : (0 : ℝ) < (2 : ℝ) ^ κ := by positivity
  rw [div_le_one hpos] at hκ
  exact_mod_cast hκ

private theorem poly_bound_bgv_params :
    ∃ C : ℕ, ∀ κ : ℕ,
      bgvIndCPAPubLen κ ≤ C * (κ + 1) ^ 8 ∧
      bgvStateLen κ ≤ C * (κ + 1) ^ 8 ∧
      bgvQueryLen κ ≤ C * (κ + 1) ^ 8 ∧
      bgvAnsLen κ ≤ C * (κ + 1) ^ 8 ∧
      circSampleMaxLen κ ≤ C * (κ + 1) ^ 8 ∧
      encSampleMaxLen κ ≤ C * (κ + 1) ^ 8 := by
  refine ⟨10 ^ 12, fun κ => ?_⟩
  have hN : bgvN κ ≤ 2 * (κ + 1) := bgvN_le κ
  have hs : Nat.size (κ + 1) ≤ κ + 1 := Nat.size_le.mpr Nat.lt_two_pow_self
  have hwQ : bgvWQ κ ≤ 56 * (κ + 1) := by unfold bgvWQ bgvQHalf bgvLowHalf bgvDropHalf; omega
  have hwQP : bgvWQP κ ≤ 78 * (κ + 1) := by unfold bgvWQP bgvWP bgvPHalf; omega
  have h1 : 1 ≤ κ + 1 := Nat.succ_pos κ
  have hp : ∀ k ≤ 8, (κ + 1) ^ k ≤ (κ + 1) ^ 8 := fun k hk => Nat.pow_le_pow_right h1 hk
  have hNwQ : bgvN κ * bgvWQ κ ≤ 112 * (κ + 1) ^ 2 := by
    have := Nat.mul_le_mul hN hwQ; linarith [show 2 * (κ + 1) * (56 * (κ + 1)) = 112 * (κ + 1) ^ 2 by ring]
  have hNwQP : bgvN κ * bgvWQP κ ≤ 156 * (κ + 1) ^ 2 := by
    have := Nat.mul_le_mul hN hwQP; linarith [show 2 * (κ + 1) * (78 * (κ + 1)) = 156 * (κ + 1) ^ 2 by ring]
  have htriple : bgvWQ κ * bgvN κ * bgvWQP κ ≤ 8736 * (κ + 1) ^ 3 := by
    have h1' : bgvWQ κ * bgvN κ ≤ 112 * (κ + 1) ^ 2 := by linarith [mul_comm (bgvWQ κ) (bgvN κ)]
    have := Nat.mul_le_mul h1' hwQP
    linarith [show 112 * (κ + 1) ^ 2 * (78 * (κ + 1)) = 8736 * (κ + 1) ^ 3 by ring]
  have hpub : bgvIndCPAPubLen κ ≤ 10 ^ 6 * (κ + 1) ^ 3 := by
    unfold bgvIndCPAPubLen
    have ha : (κ + 1) ≤ (κ + 1) ^ 3 := Nat.le_self_pow (by decide) (κ + 1)
    have hb : (κ + 1) ^ 2 ≤ (κ + 1) ^ 3 := Nat.pow_le_pow_right h1 (by decide)
    have hc : 1 ≤ (κ + 1) ^ 3 := Nat.one_le_pow 3 _ h1
    have h2a : 2 * bgvN κ * bgvWQ κ = 2 * (bgvN κ * bgvWQ κ) := by ring
    have h2b : 2 * bgvWQ κ * bgvN κ * bgvWQP κ = 2 * (bgvWQ κ * bgvN κ * bgvWQP κ) := by ring
    omega
  have hcirc : circSampleMaxLen κ ≤ 10 ^ 10 * (κ + 1) ^ 5 := by
    unfold circSampleMaxLen
    dsimp only
    have hm : 1 + bgvWQ κ ≤ 57 * (κ + 1) := by omega
    have hmN : (1 + bgvWQ κ) * bgvN κ ≤ 114 * (κ + 1) ^ 2 := by
      have := Nat.mul_le_mul hm hN; linarith [show 57 * (κ + 1) * (2 * (κ + 1)) = 114 * (κ + 1) ^ 2 by ring]
    have h2w1 : 2 * bgvWQP κ + 1 ≤ 157 * (κ + 1) := by omega
    have hinner : bgvN κ * (2 * bgvWQP κ + 1) ≤ 314 * (κ + 1) ^ 2 := by
      have := Nat.mul_le_mul hN h2w1; linarith [show 2 * (κ + 1) * (157 * (κ + 1)) = 314 * (κ + 1) ^ 2 by ring]
    have hinner2 : 2 * (bgvN κ * (2 * bgvWQP κ + 1)) + 1 ≤ 629 * (κ + 1) ^ 2 := by
      have : 1 ≤ (κ + 1) ^ 2 := Nat.one_le_pow 2 _ h1; omega
    have hprod1 : (1 + bgvWQ κ) * bgvN κ * (2 * (bgvN κ * (2 * bgvWQP κ + 1)) + 1) ≤ 71706 * (κ + 1) ^ 4 := by
      have := Nat.mul_le_mul hmN hinner2
      linarith [show 114 * (κ + 1) ^ 2 * (629 * (κ + 1) ^ 2) = 71706 * (κ + 1) ^ 4 by ring]
    have hprod2 : (1 + bgvWQ κ) * bgvN κ * (2 * bgvWQP κ + 1) ≤ 17898 * (κ + 1) ^ 3 := by
      have := Nat.mul_le_mul hmN h2w1
      linarith [show 114 * (κ + 1) ^ 2 * (157 * (κ + 1)) = 17898 * (κ + 1) ^ 3 by ring]
    have h35 : (κ + 1) ^ 3 ≤ (κ + 1) ^ 5 := Nat.pow_le_pow_right h1 (by decide)
    have h45 : (κ + 1) ^ 4 ≤ (κ + 1) ^ 5 := Nat.pow_le_pow_right h1 (by decide)
    have h05 : 1 ≤ (κ + 1) ^ 5 := Nat.one_le_pow 5 _ h1
    omega
  have henc : encSampleMaxLen κ ≤ 10 ^ 10 * (κ + 1) ^ 5 := by
    unfold encSampleMaxLen
    dsimp only
    have hmN : 2 * bgvN κ ≤ 4 * (κ + 1) := by omega
    have h2w1 : 2 * bgvWQ κ + 1 ≤ 113 * (κ + 1) := by omega
    have hinner : bgvN κ * (2 * bgvWQ κ + 1) ≤ 226 * (κ + 1) ^ 2 := by
      have := Nat.mul_le_mul hN h2w1; linarith [show 2 * (κ + 1) * (113 * (κ + 1)) = 226 * (κ + 1) ^ 2 by ring]
    have hinner2 : 2 * (bgvN κ * (2 * bgvWQ κ + 1)) + 1 ≤ 453 * (κ + 1) ^ 2 := by
      have : 1 ≤ (κ + 1) ^ 2 := Nat.one_le_pow 2 _ h1; omega
    have hprod1 : 2 * bgvN κ * (2 * (bgvN κ * (2 * bgvWQ κ + 1)) + 1) ≤ 1812 * (κ + 1) ^ 3 := by
      have := Nat.mul_le_mul hmN hinner2
      linarith [show 4 * (κ + 1) * (453 * (κ + 1) ^ 2) = 1812 * (κ + 1) ^ 3 by ring]
    have hprod2 : 2 * bgvN κ * (2 * bgvWQ κ + 1) ≤ 452 * (κ + 1) ^ 2 := by
      have := Nat.mul_le_mul hmN h2w1
      linarith [show 4 * (κ + 1) * (113 * (κ + 1)) = 452 * (κ + 1) ^ 2 by ring]
    have h25 : (κ + 1) ^ 2 ≤ (κ + 1) ^ 5 := Nat.pow_le_pow_right h1 (by decide)
    have h35 : (κ + 1) ^ 3 ≤ (κ + 1) ^ 5 := Nat.pow_le_pow_right h1 (by decide)
    have h05 : 1 ≤ (κ + 1) ^ 5 := Nat.one_le_pow 5 _ h1
    omega
  have h38 := hp 3 (by decide)
  have h28 := hp 2 (by decide)
  have h18 : κ + 1 ≤ (κ + 1) ^ 8 := Nat.le_self_pow (by decide) (κ + 1)
  have h58 := hp 5 (by decide)
  have h08 : 1 ≤ (κ + 1) ^ 8 := Nat.one_le_pow 8 _ h1
  have h2NwQ : 2 * bgvN κ * bgvWQ κ ≤ 224 * (κ + 1) ^ 2 := by
    have : 2 * bgvN κ * bgvWQ κ = 2 * (bgvN κ * bgvWQ κ) := by ring
    omega
  refine ⟨by omega, ?_, ?_, ?_, by omega, by omega⟩
  · unfold bgvStateLen; omega
  · unfold bgvQueryLen; omega
  · unfold bgvAnsLen; omega

private theorem poly_bound_bgv_initFactor (b : Bool) :
    ∃ Ci di : ℕ, ∀ κ : ℕ,
      initFactor (bgvRoutines κ b) (bgvQTime b κ) (bgvAnsLen κ) (bgvIndCPAPubLen κ) (bgvStateLen κ) ≤
        Ci * (κ + 1) ^ di := by
  obtain ⟨C0, hP⟩ := poly_bound_bgv_params
  let S_ch := Fintype.card (bgvChalPkg b).S
  let K' := 2 * 2 + 2 + (bgvChalPkg b).m
  let Zbd (κ : ℕ) := 1 + (9 + 1) + (9 + (3 * (bgvQueryLen κ + 1) + S_ch))
  have hZ_eq : ∀ κ, 1 + ∑ o : Fin 2, (9 + (bgvRoutines κ b o).states) = Zbd κ := fun κ => by
    rw [Fin.sum_univ_two]
    have h0 : (bgvRoutines κ b 0).states = 1 := by
      change (idleRoutine (bgvChalPkg b).m).states = 1
      unfold idleRoutine routineOfDetTM Routine.states
      exact Fintype.card_unit
    have h1 : (bgvRoutines κ b 1).states = 3 * (bgvQueryLen κ + 1) + S_ch := by
      change (guardQueryLen (bgvQueryLen κ) (bgvChalPkg b).tm (bgvChalInnerTime b κ)).states = _
      unfold guardQueryLen routineOfDetTM Routine.states
      exact card_guardState (bgvQueryLen κ) (bgvChalPkg b).S
    rw [h0, h1]
    dsimp only [Zbd]
    ring
  have hQ_poly : ∃ Cq dq, ∀ κ, bgvQTime b κ ≤ Cq * (κ + 1) ^ dq := by
    refine ⟨2 * C0 + 2 + (bgvChalPkg b).c * (2 * C0 + 1) ^ (bgvChalPkg b).e, 8 * (bgvChalPkg b).e + 8, fun κ => ?_⟩
    have h1 := (hP κ).2.1
    have h2 := (hP κ).2.2.1
    have hge1 : 1 ≤ (κ + 1) ^ 8 := Nat.one_le_pow _ _ (Nat.succ_pos κ)
    have hsum : bgvQueryLen κ + bgvStateLen κ + 1 ≤ (2 * C0 + 1) * (κ + 1) ^ 8 := by nlinarith
    have hpow : (bgvQueryLen κ + bgvStateLen κ + 1) ^ (bgvChalPkg b).e ≤
        (2 * C0 + 1) ^ (bgvChalPkg b).e * (κ + 1) ^ (8 * (bgvChalPkg b).e) := by
      calc _ ≤ ((2 * C0 + 1) * (κ + 1) ^ 8) ^ (bgvChalPkg b).e := Nat.pow_le_pow_left hsum _
        _ = (2 * C0 + 1) ^ (bgvChalPkg b).e * ((κ + 1) ^ 8) ^ (bgvChalPkg b).e := mul_pow _ _ _
        _ = _ := by rw [← pow_mul]
    have ha : (κ + 1) ^ 8 ≤ (κ + 1) ^ (8 * (bgvChalPkg b).e + 8) :=
      Nat.pow_le_pow_right (Nat.succ_pos κ) (by omega)
    have hb : (κ + 1) ^ (8 * (bgvChalPkg b).e) ≤ (κ + 1) ^ (8 * (bgvChalPkg b).e + 8) :=
      Nat.pow_le_pow_right (Nat.succ_pos κ) (by omega)
    have hc : 1 ≤ (κ + 1) ^ (8 * (bgvChalPkg b).e + 8) := Nat.one_le_pow _ _ (Nat.succ_pos κ)
    unfold bgvQTime bgvChalInnerTime
    have ht1 : 2 * bgvQueryLen κ ≤ 2 * C0 * (κ + 1) ^ (8 * (bgvChalPkg b).e + 8) := by
      calc 2 * bgvQueryLen κ ≤ 2 * (C0 * (κ + 1) ^ 8) := Nat.mul_le_mul_left 2 h2
        _ = 2 * C0 * (κ + 1) ^ 8 := by ring
        _ ≤ 2 * C0 * (κ + 1) ^ (8 * (bgvChalPkg b).e + 8) := Nat.mul_le_mul_left _ ha
    have ht2 : (bgvChalPkg b).c * (bgvQueryLen κ + bgvStateLen κ + 1) ^ (bgvChalPkg b).e ≤
        (bgvChalPkg b).c * (2 * C0 + 1) ^ (bgvChalPkg b).e * (κ + 1) ^ (8 * (bgvChalPkg b).e + 8) := by
      calc _ ≤ (bgvChalPkg b).c * ((2 * C0 + 1) ^ (bgvChalPkg b).e * (κ + 1) ^ (8 * (bgvChalPkg b).e)) :=
            Nat.mul_le_mul_left _ hpow
        _ = (bgvChalPkg b).c * (2 * C0 + 1) ^ (bgvChalPkg b).e * (κ + 1) ^ (8 * (bgvChalPkg b).e) := by ring
        _ ≤ _ := Nat.mul_le_mul_left _ hb
    have ht3 : 2 ≤ 2 * (κ + 1) ^ (8 * (bgvChalPkg b).e + 8) := by omega
    have htot : (2 * C0 + 2 + (bgvChalPkg b).c * (2 * C0 + 1) ^ (bgvChalPkg b).e) *
        (κ + 1) ^ (8 * (bgvChalPkg b).e + 8) =
        2 * C0 * (κ + 1) ^ (8 * (bgvChalPkg b).e + 8) +
        2 * (κ + 1) ^ (8 * (bgvChalPkg b).e + 8) +
        (bgvChalPkg b).c * (2 * C0 + 1) ^ (bgvChalPkg b).e * (κ + 1) ^ (8 * (bgvChalPkg b).e + 8) := by ring
    omega
  obtain ⟨Cq, dq, hQbd⟩ := hQ_poly
  let CZ := 23 + 3 * C0 + S_ch
  have hZbd : ∀ κ, Zbd κ ≤ CZ * (κ + 1) ^ 8 := fun κ => by
    have h1 := (hP κ).2.2.1
    have hge : 1 ≤ (κ + 1) ^ 8 := Nat.one_le_pow _ _ (Nat.succ_pos κ)
    dsimp only [Zbd, CZ]
    calc 1 + (9 + 1) + (9 + (3 * (bgvQueryLen κ + 1) + S_ch))
        ≤ 23 + 3 * (C0 * (κ + 1) ^ 8) + S_ch := by omega
      _ ≤ 23 * (κ + 1) ^ 8 + 3 * C0 * (κ + 1) ^ 8 + S_ch * (κ + 1) ^ 8 := by
          have ha : 23 ≤ 23 * (κ + 1) ^ 8 := Nat.le_mul_of_pos_right 23 hge
          have hb : S_ch ≤ S_ch * (κ + 1) ^ 8 := Nat.le_mul_of_pos_right S_ch hge
          nlinarith
      _ = (23 + 3 * C0 + S_ch) * (κ + 1) ^ 8 := by ring
  let Cld := 360 * 3 ^ K' * (CZ + 4) * (4 * K' + 14 + CZ)
  have hld : ∀ κ, linDescFactor (bgvRoutines κ b) ≤ Cld * (κ + 1) ^ 16 := fun κ => by
    unfold linDescFactor
    rw [hZ_eq κ]
    have hZ := hZbd κ
    have hsz : Nat.size (Zbd κ) ≤ Zbd κ := Nat.size_le.mpr Nat.lt_two_pow_self
    have hge : 1 ≤ (κ + 1) ^ 8 := Nat.one_le_pow _ _ (Nat.succ_pos κ)
    have ha : Zbd κ + 4 ≤ (CZ + 4) * (κ + 1) ^ 8 := by
      calc Zbd κ + 4 ≤ CZ * (κ + 1) ^ 8 + 4 * (κ + 1) ^ 8 := Nat.add_le_add hZ (Nat.le_mul_of_pos_right 4 hge)
        _ = (CZ + 4) * (κ + 1) ^ 8 := by ring
    have hb : 4 * K' + 14 + Nat.size (Zbd κ) ≤ (4 * K' + 14 + CZ) * (κ + 1) ^ 8 := by
      calc 4 * K' + 14 + Nat.size (Zbd κ) ≤ (4 * K' + 14) * (κ + 1) ^ 8 + CZ * (κ + 1) ^ 8 :=
            Nat.add_le_add (Nat.le_mul_of_pos_right _ hge) (hsz.trans hZ)
        _ = (4 * K' + 14 + CZ) * (κ + 1) ^ 8 := by ring
    calc 360 * 3 ^ K' * (Zbd κ + 4) * (4 * K' + 14 + Nat.size (Zbd κ))
        ≤ 360 * 3 ^ K' * ((CZ + 4) * (κ + 1) ^ 8) * ((4 * K' + 14 + CZ) * (κ + 1) ^ 8) := by gcongr
      _ = Cld * ((κ + 1) ^ 8 * (κ + 1) ^ 8) := by dsimp [Cld]; ring
      _ = Cld * (κ + 1) ^ 16 := by rw [← pow_add]
  have hfix : ∀ κ, fixFactor (bgvIndCPAPubLen κ) ≤ (C0 + 3) ^ 2 * (κ + 1) ^ 16 := fun κ => by
    unfold fixFactor
    have hp := (hP κ).1
    have hge : 1 ≤ (κ + 1) ^ 8 := Nat.one_le_pow _ _ (Nat.succ_pos κ)
    have h1 : bgvIndCPAPubLen κ + 2 ≤ (C0 + 3) * (κ + 1) ^ 8 := by nlinarith
    have h2 : Nat.size (bgvIndCPAPubLen κ + 2) + 1 ≤ (C0 + 3) * (κ + 1) ^ 8 := by
      have hsz := Nat.size_le.mpr (Nat.lt_two_pow_self (n := bgvIndCPAPubLen κ + 2))
      nlinarith
    calc (bgvIndCPAPubLen κ + 2) * (Nat.size (bgvIndCPAPubLen κ + 2) + 1)
        ≤ ((C0 + 3) * (κ + 1) ^ 8) * ((C0 + 3) * (κ + 1) ^ 8) := Nat.mul_le_mul h1 h2
      _ = (C0 + 3) ^ 2 * ((κ + 1) ^ 8 * (κ + 1) ^ 8) := by ring
      _ = (C0 + 3) ^ 2 * (κ + 1) ^ 16 := by rw [← pow_add]
  let dTot := max 32 dq
  refine ⟨10 * Cld * (C0 + 3) ^ 2 + Cq + 6 * C0 + 46, dTot, fun κ => ?_⟩
  unfold initFactor
  have hge1 : 1 ≤ (κ + 1) ^ dTot := Nat.one_le_pow _ _ (Nat.succ_pos κ)
  have h4 : (κ + 1) ^ 32 ≤ (κ + 1) ^ dTot := Nat.pow_le_pow_right (Nat.succ_pos κ) (le_max_left _ _)
  have hq : (κ + 1) ^ dq ≤ (κ + 1) ^ dTot := Nat.pow_le_pow_right (Nat.succ_pos κ) (le_max_right _ _)
  have hd : (κ + 1) ^ 8 ≤ (κ + 1) ^ dTot := Nat.pow_le_pow_right (Nat.succ_pos κ) (by omega)
  have ht1 : 10 * linDescFactor (bgvRoutines κ b) * fixFactor (bgvIndCPAPubLen κ) ≤
      10 * Cld * (C0 + 3) ^ 2 * (κ + 1) ^ dTot := by
    calc 10 * linDescFactor (bgvRoutines κ b) * fixFactor (bgvIndCPAPubLen κ)
        ≤ 10 * (Cld * (κ + 1) ^ 16) * ((C0 + 3) ^ 2 * (κ + 1) ^ 16) := by
          exact Nat.mul_le_mul (Nat.mul_le_mul_left 10 (hld κ)) (hfix κ)
      _ = 10 * Cld * (C0 + 3) ^ 2 * ((κ + 1) ^ 16 * (κ + 1) ^ 16) := by ring
      _ = 10 * Cld * (C0 + 3) ^ 2 * (κ + 1) ^ 32 := by rw [← pow_add]
      _ ≤ _ := Nat.mul_le_mul_left _ h4
  have ht2 : bgvQTime b κ ≤ Cq * (κ + 1) ^ dTot := (hQbd κ).trans (Nat.mul_le_mul_left _ hq)
  have ht3 : 2 * bgvAnsLen κ + 4 * bgvStateLen κ ≤ 6 * C0 * (κ + 1) ^ dTot := by
    have ha := (hP κ).2.2.2.1; have hb := (hP κ).2.1
    calc 2 * bgvAnsLen κ + 4 * bgvStateLen κ ≤ 6 * C0 * (κ + 1) ^ 8 := by nlinarith
      _ ≤ 6 * C0 * (κ + 1) ^ dTot := Nat.mul_le_mul_left _ hd
  have ht4 : 4 * 2 + 17 + 21 ≤ 46 * (κ + 1) ^ dTot := by omega
  have hsum : (10 * Cld * (C0 + 3) ^ 2 + Cq + 6 * C0 + 46) * (κ + 1) ^ dTot =
      10 * Cld * (C0 + 3) ^ 2 * (κ + 1) ^ dTot + Cq * (κ + 1) ^ dTot +
      6 * C0 * (κ + 1) ^ dTot + 46 * (κ + 1) ^ dTot := by ring
  omega

private theorem poly_bound_bgv_prep :
    ∃ Cp dp : ℕ, ∀ κ : ℕ,
      ((prependWordMachine (frame (encUnary κ)) (circSampleMaxLen κ)).andThenLin (prep1Machine κ)).cost ≤
        Cp * (κ + 1) ^ dp ∧
      ((prependWordMachine (frame (encUnary κ)) (encSampleMaxLen κ)).andThenLin (prep2Machine κ)).cost ≤
        Cp * (κ + 1) ^ dp := by
  obtain ⟨C0, hP⟩ := poly_bound_bgv_params
  let D1 := (Machine.ofPTM prep1Pkg.ptm 0).descLen
  let D2 := (Machine.ofPTM prep2Pkg.ptm 0).descLen
  have hdesc1 : ∀ κ, (prep1Machine κ).cost =
      prep1Pkg.c * (2 * κ + 1 + circSampleMaxLen κ + 1) ^ prep1Pkg.e + D1 := fun κ => by
    unfold prep1Machine Machine.cost; rfl
  have hdesc2 : ∀ κ, (prep2Machine κ).cost =
      prep2Pkg.c * (2 * κ + 1 + encSampleMaxLen κ + 1) ^ prep2Pkg.e + D2 := fun κ => by
    unfold prep2Machine Machine.cost; rfl
  have hpre_le : ∀ (M : ℕ → ℕ) (hM : ∀ κ, M κ ≤ C0 * (κ + 1) ^ 8) (κ : ℕ),
      (prependWordMachine (frame (encUnary κ)) (M κ)).cost ≤ (100 + C0) * (κ + 1) ^ 10 := by
    intro M hM κ
    have hc := cost_prependWordMachine_le (frame (encUnary κ)) (M κ)
    have hflen : (frame (encUnary κ)).length = 2 * κ + 1 := by
      rw [length_frame_word]; change 2 * (List.replicate κ true).length + 1 = 2 * κ + 1
      simp
    rw [hflen] at hc
    have hsz : Nat.size (2 * κ + 1 + 1) ≤ 2 * κ + 2 := Nat.size_le.mpr Nat.lt_two_pow_self
    have hprod : 6 * (2 * κ + 1 + 1) * (4 + Nat.size (2 * κ + 1 + 1)) ≤ 96 * (κ + 1) ^ 2 := by
      have h1 : 4 + Nat.size (2 * κ + 1 + 1) ≤ 8 * (κ + 1) := by omega
      have h2 : 6 * (2 * κ + 1 + 1) = 12 * (κ + 1) := by ring
      calc 6 * (2 * κ + 1 + 1) * (4 + Nat.size (2 * κ + 1 + 1))
          ≤ 12 * (κ + 1) * (8 * (κ + 1)) := by rw [h2]; exact Nat.mul_le_mul_left _ h1
        _ = 96 * (κ + 1) ^ 2 := by ring
    have h2d : (κ + 1) ^ 2 ≤ (κ + 1) ^ 10 := Nat.pow_le_pow_right (Nat.succ_pos κ) (by decide)
    have hd : (κ + 1) ^ 8 ≤ (κ + 1) ^ 10 := Nat.pow_le_pow_right (Nat.succ_pos κ) (by decide)
    have h1d : (κ + 1) ≤ (κ + 1) ^ 10 := Nat.le_self_pow (by decide) (κ + 1)
    have h0d : 1 ≤ (κ + 1) ^ 10 := Nat.one_le_pow _ _ (Nat.succ_pos κ)
    have hMκ := hM κ
    have h96 := Nat.mul_le_mul_left 96 h2d
    have hC0 := Nat.mul_le_mul_left C0 hd
    calc (prependWordMachine (frame (encUnary κ)) (M κ)).cost
        ≤ 96 * (κ + 1) ^ 2 + (2 * κ + 1 + C0 * (κ + 1) ^ 8 + 1) := by omega
      _ ≤ 96 * (κ + 1) ^ 10 + 4 * (κ + 1) ^ 10 + C0 * (κ + 1) ^ 10 := by omega
      _ = (100 + C0) * (κ + 1) ^ 10 := by ring
  let Cstep := max (prep1Pkg.c * (C0 + 4) ^ prep1Pkg.e + D1) (prep2Pkg.c * (C0 + 4) ^ prep2Pkg.e + D2)
  let dstep := 8 * max prep1Pkg.e prep2Pkg.e
  refine ⟨500000 * (100 + C0) * Cstep, 10 + dstep, fun κ => ?_⟩
  have hge : 1 ≤ (κ + 1) ^ 8 := Nat.one_le_pow _ _ (Nat.succ_pos κ)
  have h1d : κ + 1 ≤ (κ + 1) ^ 8 := Nat.le_self_pow (by decide) (κ + 1)
  have hp1 : (prep1Machine κ).cost ≤ Cstep * (κ + 1) ^ dstep := by
    rw [hdesc1 κ]
    have hcs := (hP κ).2.2.2.2.1
    have harg : 2 * κ + 1 + circSampleMaxLen κ + 1 ≤ (C0 + 4) * (κ + 1) ^ 8 := by nlinarith
    have hpow : (2 * κ + 1 + circSampleMaxLen κ + 1) ^ prep1Pkg.e ≤
        (C0 + 4) ^ prep1Pkg.e * (κ + 1) ^ (8 * prep1Pkg.e) := by
      calc _ ≤ ((C0 + 4) * (κ + 1) ^ 8) ^ prep1Pkg.e := Nat.pow_le_pow_left harg _
        _ = (C0 + 4) ^ prep1Pkg.e * ((κ + 1) ^ 8) ^ prep1Pkg.e := mul_pow _ _ _
        _ = _ := by rw [← pow_mul]
    have hde : (κ + 1) ^ (8 * prep1Pkg.e) ≤ (κ + 1) ^ dstep :=
      Nat.pow_le_pow_right (Nat.succ_pos κ) (Nat.mul_le_mul_left 8 (le_max_left _ _))
    have h0 : 1 ≤ (κ + 1) ^ dstep := Nat.one_le_pow _ _ (Nat.succ_pos κ)
    calc prep1Pkg.c * (2 * κ + 1 + circSampleMaxLen κ + 1) ^ prep1Pkg.e + D1
        ≤ prep1Pkg.c * ((C0 + 4) ^ prep1Pkg.e * (κ + 1) ^ (8 * prep1Pkg.e)) + D1 :=
          Nat.add_le_add_right (Nat.mul_le_mul_left _ hpow) D1
      _ ≤ prep1Pkg.c * (C0 + 4) ^ prep1Pkg.e * (κ + 1) ^ dstep + D1 * (κ + 1) ^ dstep := by
          rw [← mul_assoc]
          exact Nat.add_le_add (Nat.mul_le_mul_left _ hde) (Nat.le_mul_of_pos_right D1 h0)
      _ = (prep1Pkg.c * (C0 + 4) ^ prep1Pkg.e + D1) * (κ + 1) ^ dstep := by ring
      _ ≤ Cstep * (κ + 1) ^ dstep := Nat.mul_le_mul_right _ (le_max_left _ _)
  have hp2 : (prep2Machine κ).cost ≤ Cstep * (κ + 1) ^ dstep := by
    rw [hdesc2 κ]
    have hcs := (hP κ).2.2.2.2.2
    have harg : 2 * κ + 1 + encSampleMaxLen κ + 1 ≤ (C0 + 4) * (κ + 1) ^ 8 := by nlinarith
    have hpow : (2 * κ + 1 + encSampleMaxLen κ + 1) ^ prep2Pkg.e ≤
        (C0 + 4) ^ prep2Pkg.e * (κ + 1) ^ (8 * prep2Pkg.e) := by
      calc _ ≤ ((C0 + 4) * (κ + 1) ^ 8) ^ prep2Pkg.e := Nat.pow_le_pow_left harg _
        _ = (C0 + 4) ^ prep2Pkg.e * ((κ + 1) ^ 8) ^ prep2Pkg.e := mul_pow _ _ _
        _ = _ := by rw [← pow_mul]
    have hde : (κ + 1) ^ (8 * prep2Pkg.e) ≤ (κ + 1) ^ dstep :=
      Nat.pow_le_pow_right (Nat.succ_pos κ) (Nat.mul_le_mul_left 8 (le_max_right _ _))
    have h0 : 1 ≤ (κ + 1) ^ dstep := Nat.one_le_pow _ _ (Nat.succ_pos κ)
    calc prep2Pkg.c * (2 * κ + 1 + encSampleMaxLen κ + 1) ^ prep2Pkg.e + D2
        ≤ prep2Pkg.c * ((C0 + 4) ^ prep2Pkg.e * (κ + 1) ^ (8 * prep2Pkg.e)) + D2 :=
          Nat.add_le_add_right (Nat.mul_le_mul_left _ hpow) D2
      _ ≤ prep2Pkg.c * (C0 + 4) ^ prep2Pkg.e * (κ + 1) ^ dstep + D2 * (κ + 1) ^ dstep := by
          rw [← mul_assoc]
          exact Nat.add_le_add (Nat.mul_le_mul_left _ hde) (Nat.le_mul_of_pos_right D2 h0)
      _ = (prep2Pkg.c * (C0 + 4) ^ prep2Pkg.e + D2) * (κ + 1) ^ dstep := by ring
      _ ≤ Cstep * (κ + 1) ^ dstep := Nat.mul_le_mul_right _ (le_max_right _ _)
  constructor
  · calc ((prependWordMachine (frame (encUnary κ)) (circSampleMaxLen κ)).andThenLin (prep1Machine κ)).cost
        ≤ 500000 * (prependWordMachine (frame (encUnary κ)) (circSampleMaxLen κ)).cost * (prep1Machine κ).cost :=
          Machine.cost_andThenLin_le_mul _ _
      _ ≤ 500000 * ((100 + C0) * (κ + 1) ^ 10) * (Cstep * (κ + 1) ^ dstep) :=
          Nat.mul_le_mul (Nat.mul_le_mul_left 500000 (hpre_le circSampleMaxLen (fun k => (hP k).2.2.2.2.1) κ)) hp1
      _ = 500000 * (100 + C0) * Cstep * ((κ + 1) ^ 10 * (κ + 1) ^ dstep) := by ring
      _ = 500000 * (100 + C0) * Cstep * (κ + 1) ^ (10 + dstep) := by rw [← pow_add]
  · calc ((prependWordMachine (frame (encUnary κ)) (encSampleMaxLen κ)).andThenLin (prep2Machine κ)).cost
        ≤ 500000 * (prependWordMachine (frame (encUnary κ)) (encSampleMaxLen κ)).cost * (prep2Machine κ).cost :=
          Machine.cost_andThenLin_le_mul _ _
      _ ≤ 500000 * ((100 + C0) * (κ + 1) ^ 10) * (Cstep * (κ + 1) ^ dstep) :=
          Nat.mul_le_mul (Nat.mul_le_mul_left 500000 (hpre_le encSampleMaxLen (fun k => (hP k).2.2.2.2.2) κ)) hp2
      _ = 500000 * (100 + C0) * Cstep * ((κ + 1) ^ 10 * (κ + 1) ^ dstep) := by ring
      _ = 500000 * (100 + C0) * Cstep * (κ + 1) ^ (10 + dstep) := by rw [← pow_add]

/-- Total cost overhead of `bgvDist1` and `bgvDist2`: eventually `≤ 2 ^ (4 * κ) * A.cost`. -/
theorem bgvDist_cost_eventually_le (b : Bool) :
    ∀ᶠ κ : ℕ in atTop, ∀ A : Machine 2,
      (bgvDist1 κ b A).cost ≤ 2 ^ (4 * κ) * A.cost ∧
      (bgvDist2 κ b A).cost ≤ 2 ^ (4 * κ) * A.cost := by
  obtain ⟨C0, hP⟩ := poly_bound_bgv_params
  obtain ⟨Ci, di, hInit⟩ := poly_bound_bgv_initFactor b
  obtain ⟨Cp, dp, hPrep⟩ := poly_bound_bgv_prep
  have hpb_top : Tendsto bgvPairBound atTop atTop := by
    refine tendsto_atTop_mono (fun κ => show κ ≤ bgvPairBound κ by
      unfold bgvPairBound; have := Nat.lt_two_pow_self (n := κ); omega) tendsto_id
  have hout_ev := hpb_top.eventually outputMachine_cost_eventually_le
  have hst_ev := eventually_poly_le_two_pow 8 (2 * C0 + 2)
  have hpol_ev := eventually_poly_le_two_pow (dp + di) (500000 * 500000 * 8 * Cp * Ci)
  filter_upwards [hout_ev, hst_ev, hpol_ev] with κ hout hst hpol A
  have hpb_le : bgvPairBound κ ≤ 2 * 2 ^ κ := by
    unfold bgvPairBound
    have hs := (hP κ).2.1
    have hge : 1 ≤ (κ + 1) ^ 8 := Nat.one_le_pow _ _ (Nat.succ_pos κ)
    have h2 : 2 + 2 * bgvStateLen κ ≤ (2 * C0 + 2) * (κ + 1) ^ 8 := by nlinarith
    omega
  have hout_le : (outputMachine (bgvPairBound κ)).cost ≤ 8 * (2 ^ κ) ^ 3 := by
    calc (outputMachine (bgvPairBound κ)).cost
        ≤ (bgvPairBound κ) ^ 3 := hout
      _ ≤ (2 * 2 ^ κ) ^ 3 := Nat.pow_le_pow_left hpb_le 3
      _ = 8 * (2 ^ κ) ^ 3 := by ring
  have htail_le :
      (bgvTail κ b A).cost ≤
      500000 * (Ci * (κ + 1) ^ di) * (8 * (2 ^ κ) ^ 3) * A.cost := by
    unfold bgvTail
    have hc1 := Machine.cost_andThenLin_le_mul
      (inlineOracleClip A (bgvRoutines κ b) (bgvIndCPAPubLen κ) (bgvStateLen κ) (bgvQTime b κ) (bgvAnsLen κ))
      (outputMachine (bgvPairBound κ))
    have hc2 := cost_inlineOracleClip_le A (bgvRoutines κ b) (bgvIndCPAPubLen κ) (bgvStateLen κ)
      (bgvQTime b κ) (bgvAnsLen κ)
    have hI := hInit κ
    calc ((inlineOracleClip A (bgvRoutines κ b) (bgvIndCPAPubLen κ) (bgvStateLen κ)
              (bgvQTime b κ) (bgvAnsLen κ)).andThenLin
            (outputMachine (bgvPairBound κ))).cost
        ≤ 500000 * (inlineOracleClip A (bgvRoutines κ b) (bgvIndCPAPubLen κ) (bgvStateLen κ)
            (bgvQTime b κ) (bgvAnsLen κ)).cost * (outputMachine (bgvPairBound κ)).cost := hc1
      _ ≤ 500000 * (initFactor (bgvRoutines κ b) (bgvQTime b κ) (bgvAnsLen κ)
              (bgvIndCPAPubLen κ) (bgvStateLen κ) * A.cost) * (8 * (2 ^ κ) ^ 3) :=
            Nat.mul_le_mul (Nat.mul_le_mul_left 500000 hc2) hout_le
      _ ≤ 500000 * ((Ci * (κ + 1) ^ di) * A.cost) * (8 * (2 ^ κ) ^ 3) :=
            Nat.mul_le_mul_right _ (Nat.mul_le_mul_left 500000 (Nat.mul_le_mul_right _ hI))
      _ = 500000 * (Ci * (κ + 1) ^ di) * (8 * (2 ^ κ) ^ 3) * A.cost := by ring
  have h4k : 2 ^ κ * (2 ^ κ) ^ 3 = 2 ^ (4 * κ) := by
    rw [← pow_mul, ← pow_add]; congr 1; ring
  have hcomb : ∀ P : Machine 0, P.cost ≤ Cp * (κ + 1) ^ dp →
      (P.andThenLin (bgvTail κ b A)).cost ≤
      2 ^ (4 * κ) * A.cost := fun P hPcost => by
    calc _ ≤ 500000 * P.cost * (bgvTail κ b A).cost :=
            Machine.cost_andThenLin_le_mul _ _
      _ ≤ 500000 * (Cp * (κ + 1) ^ dp) * (500000 * (Ci * (κ + 1) ^ di) * (8 * (2 ^ κ) ^ 3) * A.cost) :=
            Nat.mul_le_mul (Nat.mul_le_mul_left 500000 hPcost) htail_le
      _ = (500000 * 500000 * 8 * Cp * Ci * ((κ + 1) ^ dp * (κ + 1) ^ di)) * (2 ^ κ) ^ 3 * A.cost := by ring
      _ = (500000 * 500000 * 8 * Cp * Ci * (κ + 1) ^ (dp + di)) * (2 ^ κ) ^ 3 * A.cost := by rw [← pow_add]
      _ ≤ 2 ^ κ * (2 ^ κ) ^ 3 * A.cost := Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ hpol)
      _ = 2 ^ (4 * κ) * A.cost := by rw [h4k]
  exact ⟨hcomb _ (hPrep κ).1, hcomb _ (hPrep κ).2⟩

/-! ## 6. Main IND-CPA security theorem -/

private theorem sq_four_add (a b c d : ℝ) :
    (a + b + c + d) ^ 2 ≤ 4 * (a ^ 2 + b ^ 2 + c ^ 2 + d ^ 2) := by
  nlinarith [sq_nonneg (a - b), sq_nonneg (a - c), sq_nonneg (a - d),
    sq_nonneg (b - c), sq_nonneg (b - d), sq_nonneg (c - d)]

/-- **Exponential IND-CPA security of leveled RNS-BGV** (`growth(2 ^ κ)`) from
`GeneralCircularRLWE` (`growth(2 ^ (32 * κ))`) and `RingLWE` (`growth(2 ^ (32 * κ))`). -/
theorem bgv_indcpa
    (hCirc : Hard (fun κ => (GeneralCircularRLWE.Game (bgvCircParams κ)).problem)
      { c := 32, d := 1, e := 0, c_pos := by decide, growing := Or.inl (by decide) })
    (hEnc : Hard (fun κ => (RingLWE.Game (bgvEncParams κ)).problem)
      { c := 32, d := 1, e := 0, c_pos := by decide, growing := Or.inl (by decide) })
    (I : ℕ → OracleImpl Oracle.none.ops) :
    DecisionHard (1 + Oracle.none.ops + 1)
      (fun κ => Ext.advCost Oracle.none κ)
      (fun κ => bgvIndCPAProg κ)
      (fun κ => bits (unary κ))
      (fun κ => Ext.of Oracle.none (I κ))
      { c := 1, d := 1, e := 0, c_pos := by decide, growing := Or.inl (by decide) } := by
  intro ε hε
  have hCirc31 := hCirc 1 zero_lt_one
  have hEnc31 := hEnc 1 zero_lt_one
  have hCostT := bgvDist_cost_eventually_le true
  have hCostF := bgvDist_cost_eventually_le false
  filter_upwards [hCirc31, hEnc31, hCostT, hCostF, eventually_ge_atTop (4 : ℕ)]
    with κ hC hE hcT hcF hκ4 A
  -- Zero oracle cost since `Oracle.none.ops = 0`
  have hcostWith : A.costWith (Ext.advCost (ops := 1 + Oracle.none.ops + 1) Oracle.none κ) = A.cost := by
    have h0 : Ext.advCost (ops := 1 + Oracle.none.ops + 1) Oracle.none κ = (fun _ => 0) := by
      funext q; simp [Ext.advCost, Oracle.none]
    rw [h0, Machine.costWith_zero]
  rw [hcostWith]
  -- Evaluate the target growth bound `(2 : ℝ) ^ ((1 - ε) * κ) ≤ 2 ^ κ`
  let gTarget : Growth :=
    { c := 1, d := 1, e := 0, c_pos := by decide, growing := Or.inl (by decide) }
  have ht_le : gTarget.bound (-ε) κ ≤ (2 : ℝ) ^ κ := by
    unfold gTarget Growth.bound Growth.scale
    simp only [Rat.cast_one, Rat.cast_zero, Real.rpow_one, Real.rpow_zero, mul_one]
    rw [← Real.rpow_natCast]
    apply Real.rpow_le_rpow_of_exponent_le (by norm_num)
    have hκ0 : (0 : ℝ) ≤ (κ : ℝ) := Nat.cast_nonneg κ
    nlinarith
  have hgain_nonneg : 0 ≤ advGain (bgvIndCPAProg κ) (bits (unary κ)) (Ext.of Oracle.none (I κ)) A := by
    unfold advGain; split_ifs <;> [exact sq_nonneg _; exact le_rfl]
  have hgain_le_one : advGain (bgvIndCPAProg κ) (bits (unary κ)) (Ext.of Oracle.none (I κ)) A ≤ 1 := by
    unfold advGain
    split_ifs with hadm
    · unfold advantage
      have hp1 : 0 ≤ Prog.guessProb (bgvIndCPAProg κ) (bits (unary κ)) A true (Ext.of Oracle.none (I κ)) := by
        unfold Prog.guessProb prob; exact ENNReal.toReal_nonneg
      have hp2 : 0 ≤ Prog.guessProb (bgvIndCPAProg κ) (bits (unary κ)) A false (Ext.of Oracle.none (I κ)) := by
        unfold Prog.guessProb prob; exact ENNReal.toReal_nonneg
      have hprob_le_one : ∀ {β : Type} (μ : PMF β) (E : β → Bool), prob μ E ≤ 1 := fun μ E => by
        unfold prob
        have h1 : μ.toOuterMeasure {x | E x = true} ≤ 1 := by
          rw [PMF.toOuterMeasure_apply]
          calc ∑' a, Set.indicator {x | E x = true} μ a ≤ ∑' a, μ a :=
                ENNReal.tsum_le_tsum fun a => Set.indicator_le_self _ _ a
            _ = 1 := μ.tsum_coe
        exact (ENNReal.toReal_le_toReal (ne_top_of_le_ne_top ENNReal.one_ne_top h1) ENNReal.one_ne_top).mpr h1 |>.trans_eq ENNReal.toReal_one
      have hu1 : Prog.guessProb (bgvIndCPAProg κ) (bits (unary κ)) A true (Ext.of Oracle.none (I κ)) ≤ 1 :=
        hprob_le_one _ _
      have hu2 : Prog.guessProb (bgvIndCPAProg κ) (bits (unary κ)) A false (Ext.of Oracle.none (I κ)) ≤ 1 :=
        hprob_le_one _ _
      nlinarith
    · norm_num
  -- Split on whether `A.cost ≤ 2 ^ κ`
  by_cases hA_big : 2 ^ κ < A.cost
  · calc _ ≤ (2 : ℝ) ^ κ * 1 := mul_le_mul ht_le hgain_le_one hgain_nonneg (by positivity)
      _ = ((2 ^ κ : ℕ) : ℝ) := by simp
      _ ≤ (A.cost : ℝ) := by exact_mod_cast le_of_lt hA_big
  · have hA_le : A.cost ≤ 2 ^ κ := Nat.le_of_not_lt hA_big
    have hT : A.time ≤ 2 ^ κ := (Nat.le_add_right A.time A.descLen).trans hA_le
    -- Apply `hC` and `hE` to the four distinguishers
    let g32 : Growth :=
      { c := 32, d := 1, e := 0, c_pos := by decide, growing := Or.inl (by decide) }
    have h31 : g32.bound (-1) κ = (2 : ℝ) ^ (31 * κ) := by
      unfold g32 Growth.bound Growth.scale
      simp only [Rat.cast_ofNat, Rat.cast_one, Rat.cast_zero, Real.rpow_one, Real.rpow_zero, mul_one]
      rw [show ((32 : ℝ) + -1) * (κ : ℝ) = ((31 * κ : ℕ) : ℝ) by push_cast; ring, Real.rpow_natCast]
    have hC_T := hC (bgvDist1 κ true A)
    have hC_F := hC (bgvDist1 κ false A)
    have hE_T := hE (bgvDist2 κ true A)
    have hE_F := hE (bgvDist2 κ false A)
    rw [h31] at hC_T hC_F hE_T hE_F
    have hgC_T : ((GeneralCircularRLWE.Game (bgvCircParams κ)).problem).gain (bgvDist1 κ true A) =
        (bgvH0 κ true A - bgvH1 κ true A) ^ 2 := by
      change ((bgvDist1 κ true A).acceptProb (GeneralCircularRLWE.realLaw (bgvCircParams κ)) -
        (bgvDist1 κ true A).acceptProb (GeneralCircularRLWE.idealLaw (bgvCircParams κ))) ^ 2 = _
      rw [acceptProb_bgvDist1_real κ true A hT, acceptProb_bgvDist1_ideal κ true A hT]
    have hgC_F : ((GeneralCircularRLWE.Game (bgvCircParams κ)).problem).gain (bgvDist1 κ false A) =
        (bgvH0 κ false A - bgvH1 κ false A) ^ 2 := by
      change ((bgvDist1 κ false A).acceptProb (GeneralCircularRLWE.realLaw (bgvCircParams κ)) -
        (bgvDist1 κ false A).acceptProb (GeneralCircularRLWE.idealLaw (bgvCircParams κ))) ^ 2 = _
      rw [acceptProb_bgvDist1_real κ false A hT, acceptProb_bgvDist1_ideal κ false A hT]
    have hgE_T : ((RingLWE.Game (bgvEncParams κ)).problem).gain (bgvDist2 κ true A) =
        (bgvH1 κ true A - bgvH2 κ true A) ^ 2 := by
      change ((bgvDist2 κ true A).acceptProb (ModuleLWE.realLaw (bgvEncParams κ).toModule) -
        (bgvDist2 κ true A).acceptProb (ModuleLWE.idealLaw (bgvEncParams κ).toModule)) ^ 2 = _
      rw [acceptProb_bgvDist2_real κ true A hT, acceptProb_bgvDist2_ideal κ true A hT]
    have hgE_F : ((RingLWE.Game (bgvEncParams κ)).problem).gain (bgvDist2 κ false A) =
        (bgvH1 κ false A - bgvH2 κ false A) ^ 2 := by
      change ((bgvDist2 κ false A).acceptProb (ModuleLWE.realLaw (bgvEncParams κ).toModule) -
        (bgvDist2 κ false A).acceptProb (ModuleLWE.idealLaw (bgvEncParams κ).toModule)) ^ 2 = _
      rw [acceptProb_bgvDist2_real κ false A hT, acceptProb_bgvDist2_ideal κ false A hT]
    rw [hgC_T] at hC_T; rw [hgC_F] at hC_F; rw [hgE_T] at hE_T; rw [hgE_F] at hE_F
    have hAdv_eq : advantage (bgvIndCPAProg κ) (bits (unary κ)) A (Ext.of Oracle.none (I κ)) =
        (bgvH0 κ true A - bgvH1 κ true A) + (bgvH1 κ true A - bgvH2 κ true A) +
        (bgvH2 κ false A - bgvH1 κ false A) + (bgvH1 κ false A - bgvH0 κ false A) := by
      unfold advantage
      have hgt : Prog.guessProb (bgvIndCPAProg κ) (bits (unary κ)) A true (Ext.of Oracle.none (I κ)) =
          bgvH0 κ true A := bgvIndCPA_guessProb κ true A (I κ)
      have hgf : Prog.guessProb (bgvIndCPAProg κ) (bits (unary κ)) A false (Ext.of Oracle.none (I κ)) =
          bgvH0 κ false A := bgvIndCPA_guessProb κ false A (I κ)
      rw [hgt, hgf]
      have h2 := bgvH2_eq κ A
      linarith
    have hgain_le_sum : advGain (bgvIndCPAProg κ) (bits (unary κ)) (Ext.of Oracle.none (I κ)) A ≤
        4 * ((bgvH0 κ true A - bgvH1 κ true A) ^ 2 + (bgvH1 κ true A - bgvH2 κ true A) ^ 2 +
             (bgvH0 κ false A - bgvH1 κ false A) ^ 2 + (bgvH1 κ false A - bgvH2 κ false A) ^ 2) := by
      unfold advGain
      split_ifs
      · rw [hAdv_eq]
        have hsq := sq_four_add (bgvH0 κ true A - bgvH1 κ true A) (bgvH1 κ true A - bgvH2 κ true A)
          (bgvH2 κ false A - bgvH1 κ false A) (bgvH1 κ false A - bgvH0 κ false A)
        have ha : (bgvH2 κ false A - bgvH1 κ false A) ^ 2 = (bgvH1 κ false A - bgvH2 κ false A) ^ 2 := by ring
        have hb : (bgvH1 κ false A - bgvH0 κ false A) ^ 2 = (bgvH0 κ false A - bgvH1 κ false A) ^ 2 := by ring
        linarith
      · positivity
    have hcost_sum :
        ((bgvDist1 κ true A).cost : ℝ) + ((bgvDist2 κ true A).cost : ℝ) +
        ((bgvDist1 κ false A).cost : ℝ) + ((bgvDist2 κ false A).cost : ℝ) ≤
        4 * (2 : ℝ) ^ (4 * κ) * (A.cost : ℝ) := by
      have h1 : ((bgvDist1 κ true A).cost : ℝ) ≤ (2 : ℝ) ^ (4 * κ) * (A.cost : ℝ) := by
        exact_mod_cast (hcT A).1
      have h2 : ((bgvDist2 κ true A).cost : ℝ) ≤ (2 : ℝ) ^ (4 * κ) * (A.cost : ℝ) := by
        exact_mod_cast (hcT A).2
      have h3 : ((bgvDist1 κ false A).cost : ℝ) ≤ (2 : ℝ) ^ (4 * κ) * (A.cost : ℝ) := by
        exact_mod_cast (hcF A).1
      have h4 : ((bgvDist2 κ false A).cost : ℝ) ≤ (2 : ℝ) ^ (4 * κ) * (A.cost : ℝ) := by
        exact_mod_cast (hcF A).2
      linarith
    have h16 : 16 * (2 : ℝ) ^ (4 * κ) * (2 : ℝ) ^ κ ≤ (2 : ℝ) ^ (31 * κ) := by
      have h16_eq : (16 : ℝ) = (2 : ℝ) ^ (4 : ℕ) := by norm_num
      rw [h16_eq, ← pow_add, ← pow_add]
      exact pow_le_pow_right₀ (by norm_num) (by omega)
    have hpos31 : (0 : ℝ) < (2 : ℝ) ^ (31 * κ) := by positivity
    have hstep1 : (2 : ℝ) ^ (31 * κ) *
        advGain (bgvIndCPAProg κ) (bits (unary κ)) (Ext.of Oracle.none (I κ)) A ≤
        16 * (2 : ℝ) ^ (4 * κ) * (A.cost : ℝ) := by
      calc (2 : ℝ) ^ (31 * κ) *
            advGain (bgvIndCPAProg κ) (bits (unary κ)) (Ext.of Oracle.none (I κ)) A
          ≤ (2 : ℝ) ^ (31 * κ) *
              (4 * ((bgvH0 κ true A - bgvH1 κ true A) ^ 2 + (bgvH1 κ true A - bgvH2 κ true A) ^ 2 +
                    (bgvH0 κ false A - bgvH1 κ false A) ^ 2 + (bgvH1 κ false A - bgvH2 κ false A) ^ 2)) :=
            mul_le_mul_of_nonneg_left hgain_le_sum hpos31.le
        _ = 4 * ((2 : ℝ) ^ (31 * κ) * (bgvH0 κ true A - bgvH1 κ true A) ^ 2 +
                 (2 : ℝ) ^ (31 * κ) * (bgvH1 κ true A - bgvH2 κ true A) ^ 2 +
                 (2 : ℝ) ^ (31 * κ) * (bgvH0 κ false A - bgvH1 κ false A) ^ 2 +
                 (2 : ℝ) ^ (31 * κ) * (bgvH1 κ false A - bgvH2 κ false A) ^ 2) := by ring
        _ ≤ 4 * (((bgvDist1 κ true A).cost : ℝ) + ((bgvDist2 κ true A).cost : ℝ) +
                 ((bgvDist1 κ false A).cost : ℝ) + ((bgvDist2 κ false A).cost : ℝ)) := by linarith
        _ ≤ 4 * (4 * (2 : ℝ) ^ (4 * κ) * (A.cost : ℝ)) := by linarith
        _ = 16 * (2 : ℝ) ^ (4 * κ) * (A.cost : ℝ) := by ring
    have hstep2 : (2 : ℝ) ^ (31 * κ) *
        ((2 : ℝ) ^ κ * advGain (bgvIndCPAProg κ) (bits (unary κ)) (Ext.of Oracle.none (I κ)) A) ≤
        (2 : ℝ) ^ (31 * κ) * (A.cost : ℝ) := by
      calc (2 : ℝ) ^ (31 * κ) *
            ((2 : ℝ) ^ κ * advGain (bgvIndCPAProg κ) (bits (unary κ)) (Ext.of Oracle.none (I κ)) A)
          = (2 : ℝ) ^ κ * ((2 : ℝ) ^ (31 * κ) *
              advGain (bgvIndCPAProg κ) (bits (unary κ)) (Ext.of Oracle.none (I κ)) A) := by ring
        _ ≤ (2 : ℝ) ^ κ * (16 * (2 : ℝ) ^ (4 * κ) * (A.cost : ℝ)) :=
            mul_le_mul_of_nonneg_left hstep1 (by positivity)
        _ = (16 * (2 : ℝ) ^ (4 * κ) * (2 : ℝ) ^ κ) * (A.cost : ℝ) := by ring
        _ ≤ (2 : ℝ) ^ (31 * κ) * (A.cost : ℝ) :=
            mul_le_mul_of_nonneg_right h16 (Nat.cast_nonneg _)
    have hstep3 : (2 : ℝ) ^ κ *
        advGain (bgvIndCPAProg κ) (bits (unary κ)) (Ext.of Oracle.none (I κ)) A ≤ (A.cost : ℝ) :=
      le_of_mul_le_mul_left hstep2 hpos31
    exact (mul_le_mul_of_nonneg_right ht_le hgain_nonneg).trans hstep3

end MxxImplFHEBgv
