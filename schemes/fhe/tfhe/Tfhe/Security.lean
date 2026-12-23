import Tfhe.Correct
import Tfhe.SecurityLaws
import Tfhe.SecurityCommon

/-!
# Standard-Model IND-CPA Security of Public-Key Bootstrapped CGGI TFHE (`Tfhe.Security`)

Proves `PublicKeyFHE.IndCPASecure` at `growth(2 ^ κ)` for `tfheImpl` from the single
standard-model assumption registered in `Tfhe.TfheFHE`:

- `CircTFHE`: `GeneralCircularRLWE.Game (tfheCircParams κ)` at `growth(2 ^ (32 * κ))`.

The reduction uses two hybrids:
- **Hybrid 0** (real IND-CPA): `(pk, evk) ← extractTfhe (GeneralCircularRLWE.pairSampleLaw ...)`,
  `base ← pkEncBaseLaw κ pk`.
- **Hybrid 1** (`CircTFHE` ideal): `(pk, evk) ← Uniform`, `base ← pkEncBaseLaw κ pk`
  (computational distance bounded by `CircTFHE` via `tfheDist κ b A`).
- **Hybrid 2** (Leftover Hash Lemma): `(pk, evk) ← Uniform`, `base ← Uniform`
  (statistical distance `≤ 1 / 2 ^ (κ + 2)` via `abs_prob_pkEnc_sub_uniform_le`;
  `Adv = 0` identically in Hybrid 2 by `uniform_maskCT`).

The distinguisher `tfheDist κ b A` composes `prependWordMachine`, a randomized `PolyRandMachine`
preprocessor unpacking `GeneralCircularRLWE.encodePair` and computing `pkEncBase`,
`LatticeIR.inlineOracleClip` with query-length-guarded `Challenge` (`qMax = 6`), and
`SigabaNeo.Inline.outputMachine`, paying total cost `≤ 2 ^ (4 * κ) * A.cost` eventually.
-/

namespace Tfhe

open FHE SigabaNeo SigabaNeo.DSL SigabaNeo.Lattices SigabaNeo.Inline
open LatticeIR Cslib Cslib.Probability Turing MultiTapeMachine MultiTapeTM
open Filter Topology

private theorem neZero_pow2 (k : ℕ) : NeZero (2 ^ k) := ⟨by positivity⟩
local instance (κ : ℕ) : NeZero (tfheQ κ) := neZero_pow2 (tfheW κ)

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

/-- If two oracles agree in output distribution along a relation `R`, `lawA` outputs agree. -/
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

/-! ## 2. Public-key TFHE IND-CPA game reduction to deterministic session oracle (`ops = 2`) -/

/-- Session state held by the inlined TFHE IND-CPA oracle handler. -/
structure TfheSession (κ : ℕ) where
  pk    : TfhePK κ
  evk   : TfheEvk κ
  spent : Bool
  base  : TfheCT κ

/-- Public input bitstring given to the TFHE IND-CPA adversary (`[unary κ, (pk, evk)]`). -/
def tfhePub (κ : ℕ) (pk : TfhePK κ) (evk : TfheEvk κ) : Bits :=
  encodeTuple [bits (unary κ), bits (pk, evk)]

/-- Public-key subset-sum mask law `r^T · pk` for `r ← {0, 1}^{m_pk}` uniform. -/
noncomputable def pkEncBaseLaw (κ : ℕ) (pk : TfhePK κ) : PMF (TfheCT κ) :=
  (PMF.uniformOfFintype (Fin (tfhePkRows κ) → Bool)).map (pkEncBase κ pk)

/-- Live one-shot challenge oracle parameterized by mask law `D : PMF (TfheCT κ)`. -/
noncomputable def tfheLiveOracle (κ : ℕ) (D : PMF (TfheCT κ)) (b : Bool)
    (q : Fin 2 × Bits) : StateT Bool PMF Bits := fun spent =>
  if q.1.val = 1 then
    match fromBits (α := Bool × Bool) q.2 with
    | some (μ₀, μ₁) =>
      if !spent then
        D.map fun base => (bits (maskCT κ base (if b then μ₁ else μ₀)), true)
      else PMF.pure ([], spent)
    | none => PMF.pure ([], spent)
  else PMF.pure ([], spent)

/-- Deterministic one-shot challenge oracle using the pre-sampled `s.base`. -/
noncomputable def tfheDetOracle (κ : ℕ) (b : Bool)
    (q : Fin 2 × Bits) : StateT (TfheSession κ) PMF Bits := fun s =>
  if q.1.val = 1 then
    match fromBits (α := Bool × Bool) q.2 with
    | some (μ₀, μ₁) =>
      if !s.spent then
        PMF.pure (bits (maskCT κ s.base (if b then μ₁ else μ₀)), { s with spent := true })
      else PMF.pure ([], s)
    | none => PMF.pure ([], s)
  else PMF.pure ([], s)

/-- Once `spent = true`, `tfheLiveOracle` and `tfheDetOracle` are both no-ops regardless of `base`. -/
private theorem lawA_tfhe_spent {kA : ℕ} {SA : Type} (M : MultiTapePTM kA Bool SA (Fin 2))
    {x : List Bool} (κ : ℕ) (D : PMF (TfheCT κ)) (b : Bool)
    (n : ℕ) (c : Config kA Bool SA (Fin 2) x) (s : TfheSession κ) (hs : s.spent = true) :
    (lawA M (tfheLiveOracle κ D b) n c true).map Prod.fst =
      (lawA M (tfheDetOracle κ b) n c s).map Prod.fst := by
  refine lawA_congr_output M (tfheLiveOracle κ D b) (tfheDetOracle κ b)
    (fun sp st => sp = true ∧ st.spent = true) ?_ n c true s ⟨rfl, hs⟩
  rintro ⟨o, q⟩ sp st ⟨rfl, hst⟩
  refine ⟨PMF.pure [], fun _ => true, fun _ => st, ?_, ?_, fun _ _ => ⟨rfl, hst⟩⟩
  · unfold tfheLiveOracle
    by_cases h1 : o.val = 1
    · dsimp only; rw [if_pos h1]
      cases fromBits (α := Bool × Bool) q <;> simp [PMF.pure_map]
    · dsimp only; rw [if_neg h1]; simp [PMF.pure_map]
  · unfold tfheDetOracle
    by_cases h1 : o.val = 1
    · dsimp only; rw [if_pos h1]
      cases fromBits (α := Bool × Bool) q <;> simp [hst, PMF.pure_map]
    · dsimp only; rw [if_neg h1]; simp [PMF.pure_map]

/-- **Draw-early lemma for one-shot public-key TFHE encryption**: drawing `base ← D` before
running `A` yields the exact same output distribution as drawing `base ← D` on the challenge. -/
private theorem lawA_tfheDrawEarly {kA : ℕ} {SA : Type} (M : MultiTapePTM kA Bool SA (Fin 2))
    {x : List Bool} (κ : ℕ) (D : PMF (TfheCT κ)) (b : Bool) (pk : TfhePK κ) (evk : TfheEvk κ)
    (n : ℕ) (c : Config kA Bool SA (Fin 2) x) :
    (lawA M (tfheLiveOracle κ D b) n c false).map Prod.fst =
      D.bind fun base => (lawA M (tfheDetOracle κ b) n c ⟨pk, evk, false, base⟩).map Prod.fst := by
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
        · cases hdec : fromBits (α := Bool × Bool) (c.channels o).queryBuffer with
          | none =>
            simp only [tfheLiveOracle, tfheDetOracle, ho, ↓reduceIte, hdec, PMF.pure_bind]
            exact ih _
          | some msg =>
            rcases msg with ⟨μ₀, μ₁⟩
            simp only [tfheLiveOracle, tfheDetOracle, ho, ↓reduceIte, hdec, Bool.not_false,
              PMF.bind_map, PMF.pure_bind]
            rw [PMF.map_bind]
            apply PMF.bind_congr_on_support; intro base _
            exact lawA_tfhe_spent M κ D b n _ ⟨pk, evk, true, base⟩ rfl
        · simp only [tfheLiveOracle, tfheDetOracle, ho, ↓reduceIte, PMF.pure_bind]
          exact ih _

theorem runWith_tfheDrawEarly (κ : ℕ) (D : PMF (TfheCT κ)) (b : Bool)
    (pk : TfhePK κ) (evk : TfheEvk κ) (A : Machine 2) (x : Bits) :
    (A.runWith (tfheLiveOracle κ D b) x false).map Prod.fst =
      D.bind fun base => (A.runWith (tfheDetOracle κ b) x ⟨pk, evk, false, base⟩).map Prod.fst := by
  have h1 : ∀ {σ : Type} (oracle : Fin 2 × List Bool → StateT σ PMF (List Bool)) (s : σ),
      (A.runWith oracle x s).map Prod.fst =
        ((lawA A.machine oracle A.time (A.machine.initialConfig x) s).map Prod.fst).map
          (fun c => c.tapes.output) := by
    intro σ oracle s
    unfold Machine.runWith lawA
    rw [MultiTapePTM.runOracle_eq_map, ProbOracleComp.runWith_map, PMF.map_comp, PMF.map_comp]
    rfl
  rw [h1, lawA_tfheDrawEarly A.machine κ D b pk evk A.time (A.machine.initialConfig x), PMF.map_bind]
  congr 1; funext base
  rw [h1]

/-- Under uniform `base`, `tfheLiveOracle` is completely independent of the challenge bit `b`. -/
theorem tfheLiveOracle_uniform_indep (κ : ℕ) (b : Bool) :
    tfheLiveOracle κ (PMF.uniformOfFintype (TfheCT κ)) b =
      tfheLiveOracle κ (PMF.uniformOfFintype (TfheCT κ)) false := by
  funext ⟨o, q⟩ spent
  unfold tfheLiveOracle
  by_cases ho : o.val = 1
  · simp only [ho, ↓reduceIte]
    cases fromBits (α := Bool × Bool) q with
    | none => rfl
    | some msg =>
      rcases msg with ⟨μ₀, μ₁⟩
      by_cases hs : spent = false
      · subst hs
        simp only [Bool.not_false, ↓reduceIte]
        have hstep : ∀ μ : Bool,
            (PMF.uniformOfFintype (TfheCT κ)).map (fun base => (bits (maskCT κ base μ), true)) =
            (PMF.uniformOfFintype (TfheCT κ)).map (fun base => (bits base, true)) := fun μ => by
          conv_rhs => rw [← uniform_maskCT κ μ]
          rw [PMF.map_comp]; rfl
        simp only [Bool.false_eq_true, ↓reduceIte]
        rw [hstep (if b then μ₁ else μ₀), hstep μ₀]
      · simp [hs]
  · simp [ho]

/-- Concrete public-key TFHE `IndCPA` game script for `O = Oracle.none`. -/
noncomputable def tfheIndCPAProg (κ : ℕ) (b : Bool) : Prog Unit :=
  let sgbPw := bits (unary κ)
  let KeyGen : Call (TfhePK κ × TfheSK κ × TfheEvk κ) :=
    Call.ofImpl (tfheImpl κ) PublicKeyFHE.Alg.KeyGen sgbPw []
  let Enc : TfhePK κ → Bool → Call (TfheCT κ) := fun pk μ =>
    Call.ofImpl (tfheImpl κ) PublicKeyFHE.Alg.Enc sgbPw [bits pk, bits μ]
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

/-- Exact bridge from `tfheIndCPAProg` to `(GeneralCircularRLWE.pairSampleLaw, tfheLiveOracle)`. -/
theorem tfheIndCPA_run_eq (κ : ℕ) (b : Bool) (A : Machine 2) (I : OracleImpl Oracle.none.ops) :
    let E := Ext.of Oracle.none I
    ((tfheIndCPAProg κ b).run (bits (unary κ)) A E).map
      (fun r => (r.violated, r.ctx.faulted, Result.guess b r)) =
    ((GeneralCircularRLWE.pairSampleLaw (tfheBkComp κ) (tfheLweComp κ) (tfheBkShift κ) (tfheLweShift κ)).bind
      fun pair =>
        let pe := extractTfhe κ pair
        (A.runWith (tfheLiveOracle κ (pkEncBaseLaw κ pe.1) b) (tfhePub κ pe.1 pe.2) false).map
          fun res => (false, false, res.1 == [true])) := by
  intro E
  have hE_advOps : E.advOps = 0 := rfl
  let chalBody (pk : TfhePK κ) : Bits → DSL.Body :=
    DSL.Body.args (β := Bool × Bool) fun sgbV =>
      match sgbV with
      | (μ₀, μ₁) =>
        DSL.Body.log 0 fun sgbOwn =>
          if sgbOwn.isEmpty = true then
            Answerable.answer
              (Call.ofImpl (tfheImpl κ) PublicKeyFHE.Alg.Enc (bits (unary κ))
                [bits pk, bits (if b = true then μ₁ else μ₀)] : Call (TfheCT κ))
          else DSL.Body.invalid
  have hGame_run : ∀ (pk : TfhePK κ) (evk : TfheEvk κ),
      let ctx0 : Ctx := { ext := E, oracles := [⟨false, chalBody pk, true, []⟩] }
      let s0 : GameState Unit := ⟨.done (), ctx0⟩
      ((A.runWith (handler (α := Unit) (ops := 2)) (tfhePub κ pk evk) s0).bind
        fun o => match o.2.cont with
          | .receive k => (Prog.drain (k o.1) [] o.2.ctx).map fun e => ⟨o.1, e.1, e.2⟩
          | p => PMF.pure ⟨o.1, p, o.2.ctx⟩).map
        (fun r => (r.violated, r.ctx.faulted, Result.guess b r)) =
      (A.runWith (tfheLiveOracle κ (pkEncBaseLaw κ pk) b) (tfhePub κ pk evk) false).map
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
        (handler q st).map (fun r => (r.1, π r.2)) = tfheLiveOracle κ (pkEncBaseLaw κ pk) b q (π st) := by
      rintro ⟨o, q⟩ st ⟨hcont, hviol, hfault, hext, log, horacles⟩
      have hπ : π st = !log.isEmpty := by simp [π, horacles]
      fin_cases o
      · have hhan : handler (α := Unit) (ops := 2) (⟨0, by decide⟩, q) st = PMF.pure ([], st) := by
          simp [handler, hcont]
        rw [hhan]
        refine ⟨fun r hr => by rw [PMF.mem_support_pure_iff] at hr; subst hr; exact ⟨hcont, hviol, hfault, hext, log, horacles⟩, ?_⟩
        simp [tfheLiveOracle, PMF.pure_map]
      · have hhan : handler (α := Unit) (ops := 2) (⟨1, by decide⟩, q) st = answerOracle 0 q st := by
          simp [handler, hext, hE_advOps]
        rw [hhan]
        unfold answerOracle
        simp only [horacles, List.getElem?_cons_zero, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
          chalBody, DSL.Body.args]
        cases hdec : fromBits (α := Bool × Bool) q with
        | none =>
          simp only [DSL.Body.eval, PMF.pure_map]
          refine ⟨fun r hr => by rw [PMF.mem_support_pure_iff] at hr; subst hr; exact ⟨hcont, hviol, hfault, hext, log, horacles⟩, ?_⟩
          simp [tfheLiveOracle, hdec, PMF.pure_map]
        | some msg =>
          rcases msg with ⟨μ₀, μ₁⟩
          have hlogOf : st.ctx.logOf 0 = log := by simp [Ctx.logOf, horacles]
          simp only [DSL.Body.eval, hlogOf]
          by_cases hemp : log.isEmpty = true
          · simp only [hemp, ↓reduceIte]
            have hEnc_eq := tfheImpl_run_enc_eq κ pk (if b = true then μ₁ else μ₀)
            have heval_body : (Answerable.answer
                (Call.ofImpl (tfheImpl κ) PublicKeyFHE.Alg.Enc
                  (bits (unary κ)) [bits pk, bits (if b = true then μ₁ else μ₀)] : Call (TfheCT κ))).eval st.ctx =
                (pkEncBaseLaw κ pk).map fun base =>
                  (some (bits (maskCT κ base (if b = true then μ₁ else μ₀))), st.ctx) := by
              dsimp only [Answerable.answer, Call.ofImpl, Drawable.body, AlgCall.ofImpl, DSL.Body.eval]
              rw [hEnc_eq, pkEncBaseLaw, PMF.map_comp, PMF.map_comp, PMF.bind_map]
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
              simp only [tfheLiveOracle, ↓reduceIte, hdec, hπ, hemp, Bool.not_true, Bool.not_false]
              congr 1; funext base
              simp only [Function.comp_apply, π, Ctx.record, horacles, List.modify]
              cases log <;> rfl
          · rw [if_neg hemp]
            simp only [DSL.Body.invalid, DSL.Body.eval, PMF.pure_map]
            refine ⟨fun r hr => by rw [PMF.mem_support_pure_iff] at hr; subst hr; exact ⟨hcont, hviol, hfault, hext, log, horacles⟩, ?_⟩
            have hne : log.isEmpty = false := Bool.eq_false_iff.mpr hemp
            simp [tfheLiveOracle, hdec, hπ, hne]
    have hInv0 : Inv s0 := ⟨rfl, rfl, rfl, rfl, [], rfl⟩
    have hbisim := lawA_map_state A.machine (handler (α := Unit) (ops := 2))
      (tfheLiveOracle κ (pkEncBaseLaw κ pk) b) π Inv
      (fun q s hs => (hInv_step q s hs).1) (fun q s hs => (hInv_step q s hs).2)
      A.time (A.machine.initialConfig (tfhePub κ pk evk)) s0 hInv0
    have hInv_fin : ∀ r ∈ (A.runWith (handler (α := Unit) (ops := 2)) (tfhePub κ pk evk) s0).support,
        Inv r.2 := by
      intro r hr
      have h1 : A.runWith (handler (α := Unit) (ops := 2)) (tfhePub κ pk evk) s0 =
          (lawA A.machine (handler (α := Unit) (ops := 2)) A.time
            (A.machine.initialConfig (tfhePub κ pk evk)) s0).map (fun p => (p.1.tapes.output, p.2)) := by
        unfold Machine.runWith lawA
        rw [MultiTapePTM.runOracle_eq_map, ProbOracleComp.runWith_map]; rfl
      rw [h1, PMF.mem_support_map_iff] at hr
      obtain ⟨p, hp, rfl⟩ := hr
      exact lawA_inv A.machine (handler (α := Unit) (ops := 2)) Inv A.time
        (fun o q s _ hs r hr => (hInv_step (o, q) s hs).1 r hr) A.time
        (A.machine.initialConfig (tfhePub κ pk evk)) s0 hInv0
        (fun o => by simp [MultiTapeMachine.initialConfig]) p hp
    have hbind_eq :
        ((A.runWith (handler (α := Unit) (ops := 2)) (tfhePub κ pk evk) s0).bind
          fun o => match o.2.cont with
            | .receive k => (Prog.drain (k o.1) [] o.2.ctx).map fun e => ⟨o.1, e.1, e.2⟩
            | p => PMF.pure ⟨o.1, p, o.2.ctx⟩).map
          (fun r => (r.violated, r.ctx.faulted, Result.guess b r)) =
        (A.runWith (handler (α := Unit) (ops := 2)) (tfhePub κ pk evk) s0).map
          (fun o => (false, false, o.1 == [true])) := by
      rw [PMF.map_bind, ← PMF.bind_pure_comp]
      apply PMF.bind_congr_on_support; intro o ho
      obtain ⟨hcont, hviol, hfault, _, _, _⟩ := hInv_fin o ho
      simp only [hcont, PMF.pure_map, Result.violated, Result.guess, hviol, hfault,
        Bool.false_eq_true, ↓reduceIte, Function.comp_apply]
    rw [hbind_eq]
    have hrun_bisim :
        (A.runWith (handler (α := Unit) (ops := 2)) (tfhePub κ pk evk) s0).map (fun o => (o.1, π o.2)) =
        A.runWith (tfheLiveOracle κ (pkEncBaseLaw κ pk) b) (tfhePub κ pk evk) false := by
      have hπ0 : π s0 = false := rfl
      rw [← hπ0]
      unfold Machine.runWith
      have hA1 : ProbOracleComp.runWith (handler (α := Unit) (ops := 2))
            (A.machine.runOracle A.time (tfhePub κ pk evk)) s0 =
          (lawA A.machine (handler (α := Unit) (ops := 2)) A.time
            (A.machine.initialConfig (tfhePub κ pk evk)) s0).map (fun p => (p.1.tapes.output, p.2)) := by
        unfold lawA; rw [MultiTapePTM.runOracle_eq_map, ProbOracleComp.runWith_map]; rfl
      have hA2 : ProbOracleComp.runWith (tfheLiveOracle κ (pkEncBaseLaw κ pk) b)
            (A.machine.runOracle A.time (tfhePub κ pk evk)) (π s0) =
          (lawA A.machine (tfheLiveOracle κ (pkEncBaseLaw κ pk) b) A.time
            (A.machine.initialConfig (tfhePub κ pk evk)) (π s0)).map (fun p => (p.1.tapes.output, p.2)) := by
        unfold lawA; rw [MultiTapePTM.runOracle_eq_map, ProbOracleComp.runWith_map]; rfl
      rw [hA1, hA2, PMF.map_comp, ← hbisim, PMF.map_comp]
      rfl
    have hproj := congrArg (PMF.map fun res : Bits × Bool => (false, false, res.1 == [true])) hrun_bisim
    rw [PMF.map_comp] at hproj
    exact hproj
  have hadv : Prog.advance (tfheIndCPAProg κ b) { ext := E } =
      (keyGenLaw κ).map fun p =>
        ([bits (p.1, p.2.2)], Prog.done (),
          { ext := E, oracles := [⟨false, chalBody p.1, true, []⟩] }) := by
    unfold tfheIndCPAProg
    dsimp only [Call.ofImpl, Drawable.prog, AlgCall.ofImpl, Prog.advance]
    rw [tfheImpl_run_keyGen_eq, PMF.map_comp, PMF.bind_map, ← PMF.bind_pure_comp]
    apply PMF.bind_congr_on_support; intro p _
    simp only [Function.comp_apply, HasBits.fromBits_bits, Option.bind_some, Outs.decodeOuts,
      Option.map_some, Prog.give, Prog.advance, PMF.pure_map, List.nil_append]
    rfl
  unfold Prog.run
  rw [hadv, PMF.map_bind, PMF.bind_map]
  have hfac :
      ((keyGenLaw κ).bind fun p =>
        ((A.runWith (handler (α := Unit) (ops := 2)) (tfhePub κ p.1 p.2.2)
            ⟨.done (), { ext := E, oracles := [⟨false, chalBody p.1, true, []⟩] }⟩).bind
          fun o => match o.2.cont with
            | .receive k => (Prog.drain (k o.1) [] o.2.ctx).map fun e => ⟨o.1, e.1, e.2⟩
            | p' => PMF.pure ⟨o.1, p', o.2.ctx⟩).map
          (fun r => (r.violated, r.ctx.faulted, Result.guess b r))) =
      ((keyGenLaw κ).map fun p => (p.1, p.2.2)).bind fun pe =>
        (A.runWith (tfheLiveOracle κ (pkEncBaseLaw κ pe.1) b) (tfhePub κ pe.1 pe.2) false).map
          fun res => (false, false, res.1 == [true]) := by
    rw [PMF.bind_map]
    apply PMF.bind_congr_on_support; intro p _
    exact hGame_run p.1 p.2.2
  refine (Eq.trans ?_ hfac).trans ?_
  · apply PMF.bind_congr_on_support; intro p _
    simp only [Function.comp_apply, Prog.instanceWord, tfhePub]
    convert rfl
    rename_i x
    cases x.2.cont <;> rfl
  · rw [keyGen_pkEvk_eq_circTfhe κ, PMF.bind_map]
    rfl

/-- Hybrid acceptance probabilities (`H0`: real IND-CPA, `H1`: uniform `(pk, evk)` + real `Enc`,
`H2`: uniform `(pk, evk)` + uniform `base`). -/
noncomputable def tfheH0 (κ : ℕ) (b : Bool) (A : Machine 2) : ℝ :=
  (((GeneralCircularRLWE.pairSampleLaw (tfheBkComp κ) (tfheLweComp κ) (tfheBkShift κ) (tfheLweShift κ)).bind
      fun pair =>
        let pe := extractTfhe κ pair
        (pkEncBaseLaw κ pe.1).bind fun base =>
          (A.runWith (tfheDetOracle κ b) (tfhePub κ pe.1 pe.2) ⟨pe.1, pe.2, false, base⟩).map Prod.fst)
    [true]).toReal

noncomputable def tfheH1 (κ : ℕ) (b : Bool) (A : Machine 2) : ℝ :=
  (((PMF.uniformOfFintype (TfhePK κ × TfheEvk κ)).bind fun pe =>
      (pkEncBaseLaw κ pe.1).bind fun base =>
        (A.runWith (tfheDetOracle κ b) (tfhePub κ pe.1 pe.2) ⟨pe.1, pe.2, false, base⟩).map Prod.fst)
    [true]).toReal

noncomputable def tfheH2 (κ : ℕ) (b : Bool) (A : Machine 2) : ℝ :=
  (((PMF.uniformOfFintype (TfhePK κ × TfheEvk κ)).bind fun pe =>
      (PMF.uniformOfFintype (TfheCT κ)).bind fun base =>
        (A.runWith (tfheDetOracle κ b) (tfhePub κ pe.1 pe.2) ⟨pe.1, pe.2, false, base⟩).map Prod.fst)
    [true]).toReal

theorem tfheH2_eq (κ : ℕ) (A : Machine 2) : tfheH2 κ true A = tfheH2 κ false A := by
  unfold tfheH2
  refine congrArg (fun μ : PMF Bits => (μ [true]).toReal) ?_
  apply PMF.bind_congr_on_support; intro pe _
  rw [← runWith_tfheDrawEarly, ← runWith_tfheDrawEarly, tfheLiveOracle_uniform_indep]

/-- Statistical closeness `|H1 - H2| ≤ 1 / 2 ^ (κ + 2)` from the Leftover Hash Lemma. -/
theorem abs_tfheH1_sub_H2_le (κ : ℕ) (b : Bool) (A : Machine 2) :
    |tfheH1 κ b A - tfheH2 κ b A| ≤ (1 : ℝ) / (2 : ℝ) ^ (κ + 2) := by
  let F : TfhePK κ → TfheCT κ → PMF Bits := fun pk base =>
    (PMF.uniformOfFintype (TfheEvk κ)).bind fun evk =>
      (A.runWith (tfheDetOracle κ b) (tfhePub κ pk evk) ⟨pk, evk, false, base⟩).map Prod.fst
  let E : Bits → Bool := fun out => out == [true]
  have hprob_eq : ∀ μ : PMF Bits, prob μ E = (μ [true]).toReal := fun μ => by
    unfold prob
    congr 1
    rw [PMF.toOuterMeasure_apply, tsum_eq_single ([true] : Bits)]
    · simp [E]
    · intro x hx
      have hne : x ∉ {w : Bits | E w = true} := by simp [E, hx]
      simp [Set.indicator_of_notMem hne]
  have hH1 : tfheH1 κ b A =
      prob ((PMF.uniformOfFintype (TfhePK κ)).bind fun pk =>
        (PMF.uniformOfFintype (Fin (tfhePkRows κ) → Bool)).bind fun r =>
          F pk (pkEncBase κ pk r)) E := by
    rw [hprob_eq]
    unfold tfheH1 pkEncBaseLaw F
    refine congrArg (fun μ : PMF Bits => (μ [true]).toReal) ?_
    rw [← PMF.uniformOfFintype_prod (α := TfhePK κ) (β := TfheEvk κ), PMF.bind_bind]
    apply PMF.bind_congr_on_support; intro pk _
    rw [PMF.bind_map]
    simp only [Function.comp_def]
    have hinner :
        ((PMF.uniformOfFintype (TfheEvk κ)).bind fun evk =>
          ((PMF.uniformOfFintype (Fin (tfhePkRows κ) → Bool)).map (pkEncBase κ pk)).bind fun base =>
            (A.runWith (tfheDetOracle κ b) (tfhePub κ pk evk) ⟨pk, evk, false, base⟩).map Prod.fst) =
        ((PMF.uniformOfFintype (TfheEvk κ)).bind fun evk =>
          (PMF.uniformOfFintype (Fin (tfhePkRows κ) → Bool)).bind fun r =>
            (A.runWith (tfheDetOracle κ b) (tfhePub κ pk evk) ⟨pk, evk, false, pkEncBase κ pk r⟩).map Prod.fst) := by
      apply PMF.bind_congr_on_support; intro evk _
      rw [PMF.bind_map]; rfl
    rw [hinner, PMF.bind_comm]
  have hH2 : tfheH2 κ b A =
      prob ((PMF.uniformOfFintype (TfhePK κ)).bind fun pk =>
        (PMF.uniformOfFintype (TfheCT κ)).bind fun ct =>
          F pk ct) E := by
    rw [hprob_eq]
    unfold tfheH2 F
    refine congrArg (fun μ : PMF Bits => (μ [true]).toReal) ?_
    rw [← PMF.uniformOfFintype_prod (α := TfhePK κ) (β := TfheEvk κ), PMF.bind_bind]
    apply PMF.bind_congr_on_support; intro pk _
    rw [PMF.bind_map]
    simp only [Function.comp_def]
    rw [PMF.bind_comm]
  rw [hH1, hH2]
  exact abs_prob_pkEnc_sub_uniform_le κ F E

/-- Exact guess probability of `A` in `tfheIndCPAProg` equals `tfheH0 κ b A`. -/
theorem tfheIndCPA_guessProb (κ : ℕ) (b : Bool) (A : Machine 2) (I : OracleImpl Oracle.none.ops) :
    Prog.guessProb (fun b => tfheIndCPAProg κ b) (bits (unary κ)) A b (Ext.of Oracle.none I) =
      tfheH0 κ b A := by
  have heq := tfheIndCPA_run_eq κ b A I
  unfold Prog.guessProb prob tfheH0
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
  have hlhs : ((tfheIndCPAProg κ b).run (bits (unary κ)) A (Ext.of Oracle.none I)).map (Result.guess b) =
      (GeneralCircularRLWE.pairSampleLaw (tfheBkComp κ) (tfheLweComp κ) (tfheBkShift κ) (tfheLweShift κ)).bind
        fun pair =>
          let pe := extractTfhe κ pair
          ((A.runWith (tfheLiveOracle κ (pkEncBaseLaw κ pe.1) b) (tfhePub κ pe.1 pe.2) false).map Prod.fst).map
            (fun out => out == [true]) := by
    refine hmap_proj.trans ?_
    apply PMF.bind_congr_on_support; intro pair _
    rw [PMF.map_comp, PMF.map_comp]
    rfl
  rw [hlhs]
  have hrew :
      ((GeneralCircularRLWE.pairSampleLaw (tfheBkComp κ) (tfheLweComp κ) (tfheBkShift κ) (tfheLweShift κ)).bind
        fun pair =>
          let pe := extractTfhe κ pair
          ((A.runWith (tfheLiveOracle κ (pkEncBaseLaw κ pe.1) b) (tfhePub κ pe.1 pe.2) false).map Prod.fst).map
            (fun out => out == [true])) =
      ((GeneralCircularRLWE.pairSampleLaw (tfheBkComp κ) (tfheLweComp κ) (tfheBkShift κ) (tfheLweShift κ)).bind
        fun pair =>
          let pe := extractTfhe κ pair
          (pkEncBaseLaw κ pe.1).bind fun base =>
            (A.runWith (tfheDetOracle κ b) (tfhePub κ pe.1 pe.2) ⟨pe.1, pe.2, false, base⟩).map Prod.fst).map
        (fun out => out == [true]) := by
    rw [PMF.map_bind]
    apply PMF.bind_congr_on_support; intro pair _
    dsimp only
    rw [runWith_tfheDrawEarly κ (pkEncBaseLaw κ (extractTfhe κ pair).1) b
      (extractTfhe κ pair).1 (extractTfhe κ pair).2 A, PMF.map_bind]
  rw [hrew]
  congr 1
  rw [PMF.map_apply, tsum_eq_single ([true] : Bits)]
  · simp
  · intro w hw
    have hne : (w == [true]) = false := beq_false_of_ne hw
    simp [hne]

/-! ## 3. Session encoding, query validation, and guarded poly-time `Challenge` routine -/

def tfhePkBitLen (κ : ℕ) : ℕ :=
  tfhePkRows κ * (tfheN κ + 1) * tfheW κ

def tfheEvkBitLen (κ : ℕ) : ℕ :=
  (2 * (tfheN κ * (2 * tfheW κ)) * tfheRingN κ +
    tfheRingN κ * tfheW κ * (tfheN κ + 1)) * tfheW κ

def tfheCtBitLen (κ : ℕ) : ℕ :=
  (tfheN κ + 1) * tfheW κ

def tfheIndCPAPubLen (κ : ℕ) : ℕ :=
  (2 * κ + 1) + (2 * ((2 * tfhePkBitLen κ + 1) + (2 * tfheEvkBitLen κ + 1)) + 1)

def tfheStateLen (κ : ℕ) : ℕ :=
  tfheIndCPAPubLen κ + 1 + tfheCtBitLen κ

def tfheChalQueryLen : ℕ := 6
def tfheAnsLen (κ : ℕ) : ℕ := tfheCtBitLen κ

private theorem length_frame_word (w : List Bool) : (frame w).length = 2 * w.length + 1 := by
  induction w with
  | nil => rfl
  | cons _ w ih => simp [frame, ih]; omega

private theorem length_bits_tfhePK {κ : ℕ} (pk : TfhePK κ) :
    (bits pk).length = tfhePkBitLen κ := by
  change (fixedNatList (tfheW κ) (pkCoeffs pk)).length = _
  rw [length_fixedNatList, pkCoeffs_length]; rfl

private theorem length_bits_tfheEvk {κ : ℕ} (evk : TfheEvk κ) :
    (bits evk).length = tfheEvkBitLen κ := by
  have h : bits evk = fixedNatList (tfheW κ) (evkCoeffs evk) := by unfold HasBits.bits; rfl
  rw [h, length_fixedNatList, evkCoeffs_length]; rfl

private theorem length_bits_tfheCT {κ : ℕ} (ct : TfheCT κ) :
    (bits ct).length = tfheCtBitLen κ := by
  change (fixedNatList (tfheW κ) ((List.ofFn fun i => (ct.a i).val) ++ [ct.b.val])).length = _
  rw [length_fixedNatList]; simp [tfheCtBitLen]

private theorem encodeTuple_two (a b : Bits) :
    encodeTuple [a, b] = frame a ++ frame b := by
  change frame a ++ (frame b ++ []) = _; simp

private theorem length_tfhePub (κ : ℕ) (pk : TfhePK κ) (evk : TfheEvk κ) :
    (tfhePub κ pk evk).length = tfheIndCPAPubLen κ := by
  unfold tfhePub tfheIndCPAPubLen
  have hpe : bits (pk, evk) = frame (bits pk) ++ frame (bits evk) := by
    rw [show bits (pk, evk) = encodeTuple [bits pk, bits evk] from rfl, encodeTuple_two]
  rw [encodeTuple_two, List.length_append, length_frame_word, length_frame_word,
    hpe, List.length_append, length_frame_word, length_frame_word,
    bits_unary, List.length_replicate, length_bits_tfhePK, length_bits_tfheEvk]

/-- Fixed-length encoding of `TfheSession κ` with exact prefix `tfhePub κ s.pk s.evk`. -/
def encTfheSession (κ : ℕ) (s : TfheSession κ) : Bits :=
  tfhePub κ s.pk s.evk ++ [s.spent] ++ bits s.base

theorem length_encTfheSession (κ : ℕ) (s : TfheSession κ) :
    (encTfheSession κ s).length = tfheStateLen κ := by
  unfold encTfheSession tfheStateLen
  rw [List.length_append, List.length_append, length_tfhePub, List.length_singleton,
    length_bits_tfheCT]

/-- Count leading `true` bits in a bitstring. -/
def countLeadingTrues : List Bool → ℕ
  | [] => 0
  | true :: bs => countLeadingTrues bs + 1
  | false :: _ => 0

private theorem countLeadingTrues_frame_unary (κ : ℕ) (rest : List Bool) :
    countLeadingTrues (frame (bits (unary κ)) ++ rest) = 2 * κ := by
  have h1 : ∀ k, countLeadingTrues (frame (List.replicate k true) ++ rest) = 2 * k := by
    intro k; induction k with
    | zero => rfl
    | succ k ih =>
      change countLeadingTrues (frame (List.replicate k true) ++ rest) + 2 = 2 * (k + 1)
      rw [ih]; omega
  simpa [bits_unary] using h1 κ

theorem countLeadingTrues_encTfheSession (κ : ℕ) (s : TfheSession κ) :
    countLeadingTrues (encTfheSession κ s) / 2 = κ := by
  have h : encTfheSession κ s =
      frame (bits (unary κ)) ++ (frame (bits (s.pk, s.evk)) ++ ([s.spent] ++ bits s.base)) := by
    unfold encTfheSession tfhePub
    rw [encodeTuple_two, List.append_assoc, List.append_assoc]
  rw [h, countLeadingTrues_frame_unary]
  exact Nat.mul_div_cancel_left κ (by decide)

/-- Check that `q` is a valid `bits (μ₀, μ₁)` encoding for `Bool × Bool` (length 6: `[true, μ₀, false, true, μ₁, false]`). -/
def checkTfheChalQuery (q : Bits) : Bool :=
  decide (q.length = 6) && q.getD 0 false && !(q.getD 2 true) && q.getD 3 false && !(q.getD 5 true)

theorem checkTfheChalQuery_iff (q : Bits) :
    checkTfheChalQuery q = true ↔ ∃ μ₀ μ₁ : Bool, q = bits (μ₀, μ₁) := by
  constructor
  · intro h
    simp only [checkTfheChalQuery, Bool.and_eq_true, decide_eq_true_eq, Bool.not_eq_true'] at h
    rcases h with ⟨⟨⟨⟨hlen, h0⟩, h2⟩, h3⟩, h5⟩
    rcases q with _ | ⟨b0, _ | ⟨b1, _ | ⟨b2, _ | ⟨b3, _ | ⟨b4, _ | ⟨b5, tl⟩⟩⟩⟩⟩⟩ <;> simp at hlen
    cases tl with
    | cons _ _ => simp at hlen
    | nil =>
      simp only [List.getD_cons_zero, List.getD_cons_succ] at h0 h2 h3 h5
      subst h0 h2 h3 h5
      exact ⟨b1, b4, rfl⟩
  · rintro ⟨μ₀, μ₁, rfl⟩
    change checkTfheChalQuery [true, μ₀, false, true, μ₁, false] = true
    simp [checkTfheChalQuery]

/-- Bit-level implementation of `bits (maskCT κ ct μ)` from `bits ct` and `μ`. -/
def maskCtBits (κ : ℕ) (ctBits : Bits) (μ : Bool) : Bits :=
  let n := tfheN κ
  let W := tfheW κ
  let Q := tfheQ κ
  let Δ := tfheDelta κ
  let coeffs := decodeFixedNatList (n + 1) W ctBits
  let a := coeffs.take n
  let b := coeffs.getD n 0
  let shift := if μ then Δ else Q - Δ
  fixedNatList W (a ++ [(b + shift) % Q])

theorem maskCtBits_spec (κ : ℕ) (ct : TfheCT κ) (μ : Bool) :
    maskCtBits κ (bits ct) μ = bits (maskCT κ ct μ) := by
  have hQpos : 0 < tfheQ κ := by unfold tfheQ; positivity
  let cs := (List.ofFn fun i => (ct.a i).val) ++ [ct.b.val]
  have hlen : cs.length = tfheN κ + 1 := by simp [cs]
  have hlt : ∀ x ∈ cs, x < 2 ^ tfheW κ := fun x hx => by
    rcases List.mem_append.mp hx with hx | hx
    · obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hx; exact (ct.a i).val_lt
    · simp only [List.mem_singleton] at hx; subst hx; exact ct.b.val_lt
  have hdec : decodeFixedNatList (tfheN κ + 1) (tfheW κ) (bits ct) = cs := by
    change decodeFixedNatList (tfheN κ + 1) (tfheW κ) (fixedNatList (tfheW κ) cs) = cs
    rw [← hlen]; exact decodeFixedNatList_fixedNatList _ hlt
  have ha : cs.take (tfheN κ) = List.ofFn fun i => (ct.a i).val :=
    List.take_left' (by simp)
  have hb : cs.getD (tfheN κ) 0 = ct.b.val := by
    rw [List.getD_eq_getElem _ _ (by rw [hlen]; omega)]
    have hge : (List.ofFn fun i => (ct.a i).val).length ≤ tfheN κ := by simp
    rw [List.getElem_append_right hge]; simp
  unfold maskCtBits; dsimp only
  rw [hdec, ha, hb]
  change fixedNatList (tfheW κ)
    ((List.ofFn fun i => (ct.a i).val) ++ [((ct.b.val + (if μ then tfheDelta κ else tfheQ κ - tfheDelta κ)) % tfheQ κ)]) =
    fixedNatList (tfheW κ)
      ((List.ofFn fun i => ((maskCT κ ct μ).a i).val) ++ [(maskCT κ ct μ).b.val])
  congr 1; congr 1; congr 1
  have hcast : (((ct.b.val + (if μ then tfheDelta κ else tfheQ κ - tfheDelta κ)) % tfheQ κ : ℕ) : ZMod (tfheQ κ)) =
      (maskCT κ ct μ).b := by
    simp only [maskCT, ZMod.natCast_mod, Nat.cast_add, ZMod.natCast_zmod_val]
  rw [← hcast, ZMod.val_natCast, Nat.mod_eq_of_lt (Nat.mod_lt _ hQpos)]

/-- Pure deterministic handler function for `Challenge` channel `1`: `(q, st) ↦ (ans, st')`. -/
def tfheChalFn (b : Bool) (p : Bits × Bits) : Bits × Bits :=
  let q := p.1
  let st := p.2
  let κ := countLeadingTrues st / 2
  let pubLen := tfheIndCPAPubLen κ
  let pub := st.take pubLen
  let rest := st.drop pubLen
  let spent := rest.getD 0 false
  let baseBits := rest.drop 1
  if !spent && checkTfheChalQuery q then
    let μ := if b then q.getD 4 false else q.getD 1 false
    (maskCtBits κ baseBits μ, pub ++ [true] ++ baseBits)
  else
    ([], st)

theorem tfheChalFn_spec (κ : ℕ) (b : Bool) (q : Bits) (s : TfheSession κ) :
    tfheChalFn b (q, encTfheSession κ s) =
      match fromBits (α := Bool × Bool) q with
      | some (μ₀, μ₁) =>
        if !s.spent then
          (bits (maskCT κ s.base (if b then μ₁ else μ₀)),
           encTfheSession κ { s with spent := true })
        else ([], encTfheSession κ s)
      | none => ([], encTfheSession κ s) := by
  have hκ : countLeadingTrues (encTfheSession κ s) / 2 = κ := countLeadingTrues_encTfheSession κ s
  have hpubLen : (tfhePub κ s.pk s.evk).length = tfheIndCPAPubLen κ := length_tfhePub κ s.pk s.evk
  have htake_pub : (encTfheSession κ s).take (tfheIndCPAPubLen κ) = tfhePub κ s.pk s.evk := by
    unfold encTfheSession; rw [List.append_assoc, List.take_left' hpubLen]
  have hdrop_pub : (encTfheSession κ s).drop (tfheIndCPAPubLen κ) = [s.spent] ++ bits s.base := by
    unfold encTfheSession; rw [List.append_assoc, List.drop_left' hpubLen]
  have hspent : ((encTfheSession κ s).drop (tfheIndCPAPubLen κ)).getD 0 false = s.spent := by
    rw [hdrop_pub]; rfl
  have hbase : ((encTfheSession κ s).drop (tfheIndCPAPubLen κ)).drop 1 = bits s.base := by
    rw [hdrop_pub]; rfl
  cases hdec : fromBits (α := Bool × Bool) q with
  | none =>
    have hchk : checkTfheChalQuery q = false := by
      cases h : checkTfheChalQuery q
      · rfl
      · obtain ⟨μ₀, μ₁, rfl⟩ := (checkTfheChalQuery_iff q).mp h
        simp [HasBits.fromBits_bits] at hdec
    unfold tfheChalFn; dsimp only; rw [hκ, hspent, hchk]; simp
  | some msg =>
    rcases msg with ⟨μ₀, μ₁⟩
    have hq_eq : q = bits (μ₀, μ₁) := (HasBits.fromBits_eq_some.mp hdec).symm
    have hchk : checkTfheChalQuery q = true := (checkTfheChalQuery_iff q).mpr ⟨μ₀, μ₁, hq_eq⟩
    unfold tfheChalFn; dsimp only; rw [hκ, htake_pub, hspent, hbase, hchk]
    cases hs : s.spent with
    | true => simp
    | false =>
      simp only [Bool.not_false, Bool.and_self, ↓reduceIte]
      have hμ : (if b = true then q.getD 4 false else q.getD 1 false) = (if b = true then μ₁ else μ₀) := by
        rw [hq_eq]; cases b <;> rfl
      rw [hμ, maskCtBits_spec]; rfl

/-! ### Polynomial-time certificate for `tfheChalFn b` -/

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
          rw [List.filter_map, List.length_map]; rfl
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
    rw [List.filter_map, List.map_map]; simp [Function.comp_def]
  have hlen : ComputableInPolyTime
      (fun x => ((List.range (bs x).length).filter fun i => ((bs x).take (i + 1)).all id).length)
      enc encUnary := by fun_prop
  convert hlen using 1
  funext x; exact hfilt (bs x)

private theorem polyMaskCtBits {α : Type} {enc : α ↪ List Bool}
    {κ : α → ℕ} {ctBits : α → Bits} {μ : α → Bool}
    (hκ : ComputableInPolyTime κ enc encUnary)
    (hct : ComputableInPolyTime ctBits enc encBits)
    (hμ : ComputableInPolyTime μ enc encBool) :
    ComputableInPolyTime (fun x => maskCtBits (κ x) (ctBits x) (μ x)) enc encBits := by
  unfold maskCtBits
  have hn : ComputableInPolyTime (fun x => tfheN (κ x)) enc encUnary := by fun_prop
  have hn1 : ComputableInPolyTime (fun x => tfheN (κ x) + 1) enc encUnary := by fun_prop
  have hW : ComputableInPolyTime (fun x => tfheW (κ x)) enc encUnary := by fun_prop
  have hQ : ComputableInPolyTime (fun x => tfheQ (κ x)) enc encNat := by fun_prop
  have hΔ : ComputableInPolyTime (fun x => tfheDelta (κ x)) enc encNat := by fun_prop
  have hcoeffs := computableInPolyTime_decodeFixedNatList hn1 hW hct
  have htake : ComputableInPolyTime (fun r : List ℕ × ℕ => r.1.take r.2)
      (encPair (encList encNat) encUnary) (encList encNat) := by fun_prop
  have ha := htake.comp (hcoeffs.prod hn)
  have hb : ComputableInPolyTime (fun x => (decodeFixedNatList (tfheN (κ x) + 1) (tfheW (κ x)) (ctBits x)).getD (tfheN (κ x)) 0)
      enc encNat := by fun_prop
  have hQsub : ComputableInPolyTime (fun x => tfheQ (κ x) - tfheDelta (κ x)) enc encNat :=
    ComputableInPolyTime.binary_sub' hQ hΔ
  have hshift : ComputableInPolyTime (fun x => if μ x then tfheDelta (κ x) else tfheQ (κ x) - tfheDelta (κ x))
      enc encNat := ComputableInPolyTime.ite' hμ hΔ hQsub
  have hb' : ComputableInPolyTime
      (fun x => ((decodeFixedNatList (tfheN (κ x) + 1) (tfheW (κ x)) (ctBits x)).getD (tfheN (κ x)) 0 +
        (if μ x then tfheDelta (κ x) else tfheQ (κ x) - tfheDelta (κ x))) % tfheQ (κ x))
      enc encNat :=
    .of_tidy (ComputableTidilyInPolyTime.binary_mod' (ComputableInPolyTime.binary_add' hb hshift).tidy hQ.tidy)
  have hbList : ComputableInPolyTime
      (fun x => [((decodeFixedNatList (tfheN (κ x) + 1) (tfheW (κ x)) (ctBits x)).getD (tfheN (κ x)) 0 +
        (if μ x then tfheDelta (κ x) else tfheQ (κ x) - tfheDelta (κ x))) % tfheQ (κ x)])
      enc (encList encNat) := by fun_prop
  exact computableInPolyTime_fixedNatList hW (ComputableInPolyTime.listAppend' ha hbList)

theorem computableInPolyTime_tfheChalFn (b : Bool) :
    ComputableInPolyTime (tfheChalFn b) (encPair encBits encBits) (encPair encBits encBits) := by
  unfold tfheChalFn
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
  have hpubLen : ComputableInPolyTime (fun p : Bits × Bits => tfheIndCPAPubLen (countLeadingTrues p.2 / 2))
      encIn encUnary := by unfold tfheIndCPAPubLen tfhePkBitLen tfheEvkBitLen; fun_prop
  have hpub := polyBitsTake' hst hpubLen
  have hrest := polyBitsDrop' hst hpubLen
  have hspent := polyBitsGetD' (d := false) hrest (ComputableInPolyTime.const 0)
  have hbase := polyBitsDrop' hrest (ComputableInPolyTime.const 1)
  have hchk : ComputableInPolyTime (fun p : Bits × Bits => checkTfheChalQuery p.1) encIn encBool := by
    unfold checkTfheChalQuery
    have hql := polyBitsLen' hq
    have hg0 := polyBitsGetD' (d := false) hq (ComputableInPolyTime.const 0)
    have hg2 := polyBitsGetD' (d := true) hq (ComputableInPolyTime.const 2)
    have hg3 := polyBitsGetD' (d := false) hq (ComputableInPolyTime.const 3)
    have hg5 := polyBitsGetD' (d := true) hq (ComputableInPolyTime.const 5)
    fun_prop
  have hcond : ComputableInPolyTime
      (fun p : Bits × Bits => !((p.2.drop (tfheIndCPAPubLen (countLeadingTrues p.2 / 2))).getD 0 false) &&
        checkTfheChalQuery p.1) encIn encBool := by fun_prop
  have hμ : ComputableInPolyTime (fun p : Bits × Bits => if b then p.1.getD 4 false else p.1.getD 1 false)
      encIn encBool := by
    cases b
    · simpa using polyBitsGetD' (d := false) hq (ComputableInPolyTime.const 1)
    · simpa using polyBitsGetD' (d := false) hq (ComputableInPolyTime.const 4)
  have hans := polyMaskCtBits hκ hbase hμ
  have hst' := polyBitsAppend' (polyBitsAppend' hpub (ComputableInPolyTime.const [true])) hbase
  exact ComputableInPolyTime.ite' hcond (hans.prod hst') ((ComputableInPolyTime.const []).prod hst)

/-- Packaged constant-state deterministic TM routine. -/
structure HandlerRoutinePkg (f : Bits × Bits → Bits × Bits) where
  m : ℕ
  S : Type
  [fin : Fintype S]
  [decEq : DecidableEq S]
  tm : MultiTapeTM (m + 3) Bool S
  c : ℕ
  e : ℕ
  runs : ∀ (L : ℕ) (q st : List Bool), q.length + st.length ≤ L →
    (routineOfDetTM tm (c * (L + 1) ^ e)).Runs (layout q [] st)
      (PMF.pure (layout q (f (q, st)).1 (f (q, st)).2))

attribute [instance] HandlerRoutinePkg.fin HandlerRoutinePkg.decEq

noncomputable def mkHandlerPkg {f : Bits × Bits → Bits × Bits}
    (hf : ComputableInPolyTime f (encPair encBits encBits) (encPair encBits encBits)) :
    HandlerRoutinePkg f := by
  have h := LatticeIR.exists_routine_ofTidyPolyTime hf.tidy
  exact
    { m := Classical.choose h
      S := Classical.choose (Classical.choose_spec h)
      fin := Classical.choose (Classical.choose_spec (Classical.choose_spec h))
      decEq := Classical.choose (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec h)))
      tm := Classical.choose (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec h))))
      c := Classical.choose (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec h)))))
      e := Classical.choose (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec h))))))
      runs := Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec h)))))) }

noncomputable def tfheChalPkg (b : Bool) := mkHandlerPkg (computableInPolyTime_tfheChalFn b)

noncomputable def tfheChalInnerTime (b : Bool) (κ : ℕ) : ℕ :=
  (tfheChalPkg b).c * (tfheChalQueryLen + tfheStateLen κ + 1) ^ (tfheChalPkg b).e

noncomputable def tfheQTime (b : Bool) (κ : ℕ) : ℕ :=
  2 * tfheChalQueryLen + 2 + tfheChalInnerTime b κ

/-- The two inlined oracle routines (`0`: idle, `1`: guarded `Challenge`). -/
noncomputable def tfheRoutines (κ : ℕ) (b : Bool) : Fin 2 → Routine ((tfheChalPkg b).m + 3)
  | ⟨0, _⟩ => idleRoutine (tfheChalPkg b).m
  | ⟨1, _⟩ => guardQueryLen tfheChalQueryLen (tfheChalPkg b).tm (tfheChalInnerTime b κ)

theorem tfhe_handles (κ : ℕ) (b : Bool) (A : Machine 2) :
    Handles A (tfheRoutines κ b) (tfheDetOracle κ b) (encTfheSession κ)
      (fun _ => True) (tfheQTime b κ) (tfheAnsLen κ) := by
  refine ⟨?_, ?_, ?_⟩
  · intro o; fin_cases o
    · change 1 ≤ tfheQTime b κ; unfold tfheQTime; omega
    · change 2 * tfheChalQueryLen + 2 + tfheChalInnerTime b κ ≤ tfheQTime b κ; exact le_rfl
  · intro o q s _ _
    fin_cases o
    · simp only [tfheDetOracle, Fin.val_zero, zero_ne_one, ↓reduceIte, PMF.pure_map]
      exact idleRoutine_runs _ _
    · by_cases hlen : q.length ≤ tfheChalQueryLen
      · have htot : q.length + (encTfheSession κ s).length ≤ tfheChalQueryLen + tfheStateLen κ := by
          rw [length_encTfheSession]; omega
        have hinner := (tfheChalPkg b).runs (tfheChalQueryLen + tfheStateLen κ) q (encTfheSession κ s) htot
        have hguard := guardQueryLen_runs_short tfheChalQueryLen (tfheChalPkg b).tm (tfheChalInnerTime b κ)
          q (encTfheSession κ s) (tfheChalFn b (q, encTfheSession κ s)).1
          (tfheChalFn b (q, encTfheSession κ s)).2 hlen hinner
        rw [tfheChalFn_spec κ b q s] at hguard
        change (guardQueryLen tfheChalQueryLen (tfheChalPkg b).tm (tfheChalInnerTime b κ)).Runs
          (layout q [] (encTfheSession κ s)) _
        unfold tfheDetOracle
        simp only [Fin.val_one, ↓reduceIte]
        cases hdec : fromBits (α := Bool × Bool) q with
        | none => rw [hdec] at hguard; simpa [PMF.pure_map] using hguard
        | some msg =>
          rcases msg with ⟨μ₀, μ₁⟩
          rw [hdec] at hguard
          cases hsp : s.spent <;> simpa [hsp, PMF.pure_map] using hguard
      · have hlong : tfheChalQueryLen < q.length := by omega
        have hdec_none : fromBits (α := Bool × Bool) q = none := by
          cases hdec : fromBits (α := Bool × Bool) q with
          | none => rfl
          | some msg =>
            rcases msg with ⟨μ₀, μ₁⟩
            have hchk := (checkTfheChalQuery_iff q).mpr ⟨μ₀, μ₁, (HasBits.fromBits_eq_some.mp hdec).symm⟩
            simp only [checkTfheChalQuery, Bool.and_eq_true, decide_eq_true_eq] at hchk
            unfold tfheChalQueryLen at hlong; omega
        have hguard := guardQueryLen_runs_long tfheChalQueryLen (tfheChalPkg b).tm (tfheChalInnerTime b κ)
          q (encTfheSession κ s) hlong
        change (guardQueryLen tfheChalQueryLen (tfheChalPkg b).tm (tfheChalInnerTime b κ)).Runs
          (layout q [] (encTfheSession κ s)) _
        simpa [tfheDetOracle, hdec_none, PMF.pure_map] using hguard
  · intro o q s _ _ r hr
    unfold tfheDetOracle at hr
    by_cases h1 : o.val = 1
    · simp only [h1, ↓reduceIte] at hr
      cases hdec : fromBits (α := Bool × Bool) q with
      | none => rw [hdec, PMF.mem_support_pure_iff] at hr; subst hr; exact ⟨trivial, Nat.zero_le _⟩
      | some msg =>
        rcases msg with ⟨μ₀, μ₁⟩
        rw [hdec] at hr
        cases hsp : s.spent with
        | false =>
          simp only [hsp, Bool.not_false, ↓reduceIte, PMF.mem_support_pure_iff] at hr; subst hr
          exact ⟨trivial, (length_bits_tfheCT _).le⟩
        | true =>
          simp only [hsp, Bool.not_true, Bool.false_eq_true, ↓reduceIte, PMF.mem_support_pure_iff] at hr
          subst hr; exact ⟨trivial, Nat.zero_le _⟩
    · simp only [h1, ↓reduceIte, PMF.mem_support_pure_iff] at hr; subst hr
      exact ⟨trivial, Nat.zero_le _⟩

/-! ## 4. Randomized preprocessor (`GeneralCircularRLWE.encodePair` → `encTfheSession`) -/

private theorem encodeSample_rank1_unpack {m N q : ℕ} [NeZero q] (hN : 0 < N)
    (pair : Matrix (Fin m) (Fin 1) (Fin N → ZMod q) × (Fin m → Fin N → ZMod q)) :
    ∃ (M : List (List ℕ)) (b : List ℕ),
      Cslib.Crypto.ModuleLWE.encodeSample pair =
        encPair (encList (encList encNat)) (encList encNat) (M, b) ∧
      (∀ (r : Fin m) (i : Fin N), (M.getD (r.val * N + i.val) []).getD 0 0 = (pair.1 r 0 i).val) ∧
      (∀ (r : Fin m) (i : Fin N), b.getD (r.val * N + i.val) 0 = (pair.2 r i).val) := by
  let M : List (List ℕ) :=
    List.ofFn fun i : Fin (m * N) =>
      List.ofFn fun j : Fin (1 * N) => (Cslib.Crypto.expandModuleMatrix pair.1 i j).val
  let b : List ℕ :=
    List.ofFn fun c : Fin (m * N) => (Cslib.Crypto.flattenPolyVec pair.2 c).val
  refine ⟨M, b, rfl, fun r i => ?_, fun r i => ?_⟩
  · have hlt : r.val * N + i.val < m * N := by
      calc r.val * N + i.val < r.val * N + N := by have := i.isLt; omega
        _ = (r.val + 1) * N := by ring
        _ ≤ m * N := Nat.mul_le_mul_right N r.isLt
    rw [List.getD_eq_getElem M _ (by simp only [M, List.length_ofFn]; exact hlt)]
    simp only [M, List.getElem_ofFn]
    rw [List.getD_eq_getElem _ _ (by simp only [List.length_ofFn]; omega), List.getElem_ofFn]
    simp only [Cslib.Crypto.expandModuleMatrix, Matrix.of_apply, finProdFinEquiv_symm_apply]
    have hdiv : (⟨r.val * N + i.val, hlt⟩ : Fin (m * N)).divNat = r := by
      apply Fin.ext; change (r.val * N + i.val) / N = r.val
      rw [mul_comm r.val, Nat.mul_add_div hN, Nat.div_eq_of_lt i.isLt, add_zero]
    have hmod : (⟨r.val * N + i.val, hlt⟩ : Fin (m * N)).modNat = i := by
      apply Fin.ext; change (r.val * N + i.val) % N = i.val
      rw [mul_comm r.val, Nat.mul_add_mod, Nat.mod_eq_of_lt i.isLt]
    have hdiv0 : (⟨0, by omega⟩ : Fin (1 * N)).divNat = 0 := Fin.ext (Nat.zero_div N)
    have hmod0 : (⟨0, by omega⟩ : Fin (1 * N)).modNat = ⟨0, hN⟩ := Fin.ext (Nat.zero_mod N)
    rw [hdiv, hmod, hdiv0, hmod0]
    simp only [Cslib.rotMatrix, Matrix.of_apply, Fin.le_def, Nat.zero_le, ↓reduceDIte, Nat.sub_zero, Fin.eta]
  · have hlt : r.val * N + i.val < m * N := by
      calc r.val * N + i.val < r.val * N + N := by have := i.isLt; omega
        _ = (r.val + 1) * N := by ring
        _ ≤ m * N := Nat.mul_le_mul_right N r.isLt
    rw [List.getD_eq_getElem _ _ (by simp [b, hlt])]
    simp only [b, List.getElem_ofFn, Cslib.Crypto.flattenPolyVec, Function.comp_apply,
      Function.uncurry_apply_pair, finProdFinEquiv_symm_apply]
    have hdiv : (⟨r.val * N + i.val, hlt⟩ : Fin (m * N)).divNat = r := by
      apply Fin.ext; change (r.val * N + i.val) / N = r.val
      rw [mul_comm r.val, Nat.mul_add_div hN, Nat.div_eq_of_lt i.isLt, add_zero]
    have hmod : (⟨r.val * N + i.val, hlt⟩ : Fin (m * N)).modNat = i := by
      apply Fin.ext; change (r.val * N + i.val) % N = i.val
      rw [mul_comm r.val, Nat.mul_add_mod, Nat.mod_eq_of_lt i.isLt]
    rw [hdiv, hmod]

private theorem encodeSample_deg1_unpack {m n q : ℕ} [NeZero q]
    (pair : Matrix (Fin m) (Fin n) (Fin 1 → ZMod q) × (Fin m → Fin 1 → ZMod q)) :
    ∃ (M : List (List ℕ)) (b : List ℕ),
      Cslib.Crypto.ModuleLWE.encodeSample pair =
        encPair (encList (encList encNat)) (encList encNat) (M, b) ∧
      (∀ (r : Fin m) (c : Fin n), (M.getD r.val []).getD c.val 0 = (pair.1 r c ⟨0, Nat.zero_lt_one⟩).val) ∧
      (∀ (r : Fin m), b.getD r.val 0 = (pair.2 r ⟨0, Nat.zero_lt_one⟩).val) := by
  let M : List (List ℕ) :=
    List.ofFn fun i : Fin (m * 1) =>
      List.ofFn fun j : Fin (n * 1) => (Cslib.Crypto.expandModuleMatrix pair.1 i j).val
  let b : List ℕ :=
    List.ofFn fun c : Fin (m * 1) => (Cslib.Crypto.flattenPolyVec pair.2 c).val
  refine ⟨M, b, rfl, fun r c => ?_, fun r => ?_⟩
  · have hr : r.val < m * 1 := by omega
    have hc : c.val < n * 1 := by omega
    rw [List.getD_eq_getElem M _ (by simp only [M, List.length_ofFn]; exact hr)]
    simp only [M, List.getElem_ofFn]
    rw [List.getD_eq_getElem _ _ (by simp only [List.length_ofFn]; exact hc), List.getElem_ofFn]
    simp only [Cslib.Crypto.expandModuleMatrix, Matrix.of_apply, finProdFinEquiv_symm_apply]
    have hdivr : (⟨r.val, hr⟩ : Fin (m * 1)).divNat = r := Fin.ext (Nat.div_one r.val)
    have hmodr : (⟨r.val, hr⟩ : Fin (m * 1)).modNat = ⟨0, Nat.zero_lt_one⟩ := Fin.ext (Nat.mod_one r.val)
    have hdivc : (⟨c.val, hc⟩ : Fin (n * 1)).divNat = c := Fin.ext (Nat.div_one c.val)
    have hmodc : (⟨c.val, hc⟩ : Fin (n * 1)).modNat = ⟨0, Nat.zero_lt_one⟩ := Fin.ext (Nat.mod_one c.val)
    rw [hdivr, hmodr, hdivc, hmodc]
    simp only [Cslib.rotMatrix, Matrix.of_apply, Fin.le_def, Nat.le_refl, ↓reduceDIte, Nat.sub_self]
  · have hr : r.val < m * 1 := by simpa using r.isLt
    rw [List.getD_eq_getElem _ _ (by simp [b, hr])]
    simp only [b, List.getElem_ofFn, Cslib.Crypto.flattenPolyVec, Function.comp_apply,
      Function.uncurry_apply_pair, finProdFinEquiv_symm_apply]
    have hdivr : (⟨r.val, hr⟩ : Fin (m * 1)).divNat = r := Fin.ext (Nat.div_one r.val)
    have hmodr : (⟨r.val, hr⟩ : Fin (m * 1)).modNat = ⟨0, Nat.zero_lt_one⟩ := Fin.ext (Nat.mod_one r.val)
    rw [hdivr, hmodr]

private theorem length_encodeSample_le {m rank N w : ℕ}
    (pair : Matrix (Fin m) (Fin rank) (Fin N → ZMod (2 ^ w)) × (Fin m → Fin N → ZMod (2 ^ w))) :
    (Cslib.Crypto.ModuleLWE.encodeSample pair).length ≤
      2 * (m * N * (2 * (rank * N * (2 * w + 1)) + 1)) + 1 + m * N * (2 * w + 1) := by
  have hencNat_le : ∀ z : ZMod (2 ^ w), (encNat z.val).length ≤ w := fun z => by
    have h1 : (encNat z.val).length = z.val.bits.length := rfl
    rw [h1, Nat.size_eq_bits_len]; exact Nat.size_le.mpr z.val_lt
  have hsum_le : ∀ {α : Type} (l : List α) (f : α → ℕ) (B : ℕ),
      (∀ x ∈ l, f x ≤ B) → (l.map f).sum ≤ l.length * B := by
    intro α l f B hB; induction l with
    | nil => simp
    | cons x xs ih =>
      simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.succ_mul]
      have h1 := hB x (by simp); have h2 := ih (fun y hy => hB y (by simp [hy])); omega
  have hM : (Cslib.Crypto.ModuleSIS.encodeMatrix pair.1).length ≤
      m * N * (2 * (rank * N * (2 * w + 1)) + 1) := by
    change (encList (encList encNat) _).length ≤ _
    rw [length_encList]
    have h1 := hsum_le (List.ofFn fun i : Fin (m * N) =>
        List.ofFn fun j : Fin (rank * N) => (Cslib.Crypto.expandModuleMatrix pair.1 i j).val)
      (fun row => 2 * ((encList encNat) row).length + 1) (2 * (rank * N * (2 * w + 1)) + 1) (fun row hrow => by
        obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hrow
        rw [length_encList]
        have hrow_le := hsum_le (List.ofFn fun j : Fin (rank * N) =>
            (Cslib.Crypto.expandModuleMatrix pair.1 i j).val)
          (fun v => 2 * (encNat v).length + 1) (2 * w + 1) (fun v hv => by
            obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hv
            have := hencNat_le (Cslib.Crypto.expandModuleMatrix pair.1 i j); omega)
        rw [List.length_ofFn] at hrow_le
        omega)
    simpa [List.length_ofFn] using h1
  have hb : (encList encNat (List.ofFn fun c : Fin (m * N) =>
      (Cslib.Crypto.flattenPolyVec pair.2 c).val)).length ≤ m * N * (2 * w + 1) := by
    rw [length_encList]
    have h1 := hsum_le (List.ofFn fun c : Fin (m * N) =>
        (Cslib.Crypto.flattenPolyVec pair.2 c).val)
      (fun v => 2 * (encNat v).length + 1) (2 * w + 1) (fun v hv => by
        obtain ⟨c, rfl⟩ := List.mem_ofFn.mp hv
        have := hencNat_le (Cslib.Crypto.flattenPolyVec pair.2 c); omega)
    simpa [List.length_ofFn] using h1
  change (encPair encBits (encList encNat) _).length ≤ _
  rw [length_encPair]
  exact Nat.add_le_add (Nat.add_le_add_right (Nat.mul_le_mul_left 2 hM) 1) hb

/-- Polynomial upper bound on `GeneralCircularRLWE.encodePair` bit length. -/
def circTfheMaxLen (κ : ℕ) : ℕ :=
  let n := tfheN κ
  let N := tfheRingN κ
  let W := tfheW κ
  let bkRows := n * (2 * W)
  let lweRows := N * W + tfhePkRows κ
  let bkMax := 2 * (bkRows * N * (2 * (1 * N * (2 * W + 1)) + 1)) + 1 + bkRows * N * (2 * W + 1)
  let lweMax := 2 * (lweRows * 1 * (2 * (n * 1 * (2 * W + 1)) + 1)) + 1 + lweRows * 1 * (2 * W + 1)
  (2 * bkMax + 1) + (2 * lweMax + 1)

theorem length_encodeJoint_le (κ : ℕ)
    (pair : ModuleLWE.Pair (tfheBkMod κ) × ModuleLWE.Pair (tfheLweMod κ)) :
    (GeneralCircularRLWE.encodePair (tfheBkComp κ) (tfheLweComp κ) pair).length ≤ circTfheMaxLen κ := by
  unfold GeneralCircularRLWE.encodePair circTfheMaxLen
  change (frame (Cslib.Crypto.ModuleLWE.encodeSample pair.1) ++
    (frame (Cslib.Crypto.ModuleLWE.encodeSample pair.2) ++ [])).length ≤ _
  rw [List.append_nil, List.length_append, length_frame_word, length_frame_word]
  have h1 : (Cslib.Crypto.ModuleLWE.encodeSample pair.1).length ≤
      2 * ((tfheN κ * (2 * tfheW κ)) * tfheRingN κ * (2 * (1 * tfheRingN κ * (2 * tfheW κ + 1)) + 1)) + 1 +
        (tfheN κ * (2 * tfheW κ)) * tfheRingN κ * (2 * tfheW κ + 1) :=
    (length_encodeSample_le (m := (tfheBkMod κ).m) (rank := 1)
      (N := tfheRingN κ) (w := tfheW κ) pair.1).trans (le_of_eq (by
        have hbk : (tfheBkMod κ).m = tfheN κ * (2 * tfheW κ) := tfheCircParams_bkRows κ
        rw [hbk]))
  have h2 : (Cslib.Crypto.ModuleLWE.encodeSample pair.2).length ≤
      2 * ((tfheRingN κ * tfheW κ + tfhePkRows κ) * 1 * (2 * (tfheN κ * 1 * (2 * tfheW κ + 1)) + 1)) + 1 +
        (tfheRingN κ * tfheW κ + tfhePkRows κ) * 1 * (2 * tfheW κ + 1) :=
    (length_encodeSample_le (m := (tfheLweMod κ).m) (rank := tfheN κ)
      (N := 1) (w := tfheW κ) pair.2).trans (le_of_eq (by
        have hlwe : (tfheLweMod κ).m = tfheRingN κ * tfheW κ + tfhePkRows κ :=
          tfheCircParams_lweTotalRows κ
        rw [hlwe]))
  dsimp only
  omega

private abbrev SampleEnc := List (List ℕ) × List ℕ
private abbrev encSampleEnc : SampleEnc ↪ List Bool :=
  encPair (encList (encList encNat)) (encList encNat)
private abbrev PrepIn := ℕ × (SampleEnc × (SampleEnc × List Bool))
private abbrev encPrepIn : PrepIn ↪ List Bool :=
  encPair encUnary (encPair encSampleEnc (encPair encSampleEnc encBits))

/-- Coins required by the randomized TFHE preprocessor: `tfhePkRows κ` binary subset-sum bits. -/
def prepCoins (x : PrepIn) : ℕ :=
  tfhePkRows x.1

/-- Randomized preprocessor mapping `((κ, ((M_bk, b_bk), ((M_lwe, b_lwe), []))), r)` to
`encTfheSession κ ⟨pk, evk, false, pkEncBase κ pk r⟩`. -/
def prepFn (p : PrepIn × List Bool) : Bits :=
  let x := p.1
  let coins := p.2
  let κ := x.1
  let Mbk := x.2.1.1
  let bbk := x.2.1.2
  let Mlwe := x.2.2.1.1
  let blwe := x.2.2.1.2
  let n := tfheN κ
  let N := tfheRingN κ
  let W := tfheW κ
  let Q := tfheQ κ
  let bkRows := n * (2 * W)
  let kskRows := N * W
  let pkRows := tfhePkRows κ
  let bkAFlat := ((List.range bkRows).map fun r =>
    (List.range N).map fun i => (Mbk.getD (r * N + i) []).getD 0 0).flatten
  let bkBFlat := ((List.range bkRows).map fun r =>
    (List.range N).map fun i => bbk.getD (r * N + i) 0).flatten
  let kskAFlat := ((List.range kskRows).map fun r =>
    (List.range n).map fun c => (Mlwe.getD r []).getD c 0).flatten
  let kskB := (List.range kskRows).map fun r => blwe.getD r 0
  let evkBits := fixedNatList W (bkAFlat ++ bkBFlat ++ kskAFlat ++ kskB)
  let pkARows := (List.range pkRows).map fun t =>
    (List.range n).map fun c => (Mlwe.getD (kskRows + t) []).getD c 0
  let pkB := (List.range pkRows).map fun t => blwe.getD (kskRows + t) 0
  let pkBits := fixedNatList W (pkARows.flatten ++ pkB)
  let pub := encodeTuple [List.replicate κ true, encodeTuple [pkBits, evkBits]]
  let rowsA := (List.range pkRows).map fun t =>
    if coins.getD t false then pkARows.getD t [] else []
  let rowsB := (List.range pkRows).map fun t =>
    if coins.getD t false then [pkB.getD t 0] else []
  let aBase := polySumList n Q rowsA
  let bBase := (polySumList 1 Q rowsB).getD 0 0
  let baseBits := fixedNatList W (aBase ++ [bBase])
  pub ++ [false] ++ baseBits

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

theorem computableInPolyTime_prepCoins :
    ComputableInPolyTime prepCoins encPrepIn encUnary := by
  unfold prepCoins
  have hκ : ComputableInPolyTime (fun x : PrepIn => x.1) encPrepIn encUnary :=
    ComputableInPolyTime.fst _ _
  fun_prop

theorem computableInPolyTime_prepFn :
    ComputableInPolyTime prepFn (encPair encPrepIn encBits) encBits := by
  unfold prepFn
  let encIn := encPair encPrepIn encBits
  have hx : ComputableInPolyTime (fun p : PrepIn × List Bool => p.1) encIn encPrepIn :=
    ComputableInPolyTime.fst _ _
  have hcoins : ComputableInPolyTime (fun p : PrepIn × List Bool => p.2) encIn encBits :=
    ComputableInPolyTime.snd _ _
  have hκ : ComputableInPolyTime (fun p : PrepIn × List Bool => p.1.1) encIn encUnary :=
    (ComputableInPolyTime.fst encUnary _).comp hx
  have hrest : ComputableInPolyTime (fun p : PrepIn × List Bool => p.1.2) encIn
      (encPair encSampleEnc (encPair encSampleEnc encBits)) :=
    (ComputableInPolyTime.snd encUnary _).comp hx
  have hbkPair : ComputableInPolyTime (fun p : PrepIn × List Bool => p.1.2.1) encIn encSampleEnc :=
    (ComputableInPolyTime.fst encSampleEnc _).comp hrest
  have hlwePair : ComputableInPolyTime (fun p : PrepIn × List Bool => p.1.2.2.1) encIn encSampleEnc :=
    (ComputableInPolyTime.fst encSampleEnc encBits).comp ((ComputableInPolyTime.snd encSampleEnc _).comp hrest)
  have hMbk : ComputableInPolyTime (fun p : PrepIn × List Bool => p.1.2.1.1) encIn
      (encList (encList encNat)) := (ComputableInPolyTime.fst _ _).comp hbkPair
  have hbbk : ComputableInPolyTime (fun p : PrepIn × List Bool => p.1.2.1.2) encIn
      (encList encNat) := (ComputableInPolyTime.snd _ _).comp hbkPair
  have hMlwe : ComputableInPolyTime (fun p : PrepIn × List Bool => p.1.2.2.1.1) encIn
      (encList (encList encNat)) := (ComputableInPolyTime.fst _ _).comp hlwePair
  have hblwe : ComputableInPolyTime (fun p : PrepIn × List Bool => p.1.2.2.1.2) encIn
      (encList encNat) := (ComputableInPolyTime.snd _ _).comp hlwePair
  have hn : ComputableInPolyTime (fun p : PrepIn × List Bool => tfheN p.1.1) encIn encUnary := by fun_prop
  have hN : ComputableInPolyTime (fun p : PrepIn × List Bool => tfheRingN p.1.1) encIn encUnary := by fun_prop
  have hW : ComputableInPolyTime (fun p : PrepIn × List Bool => tfheW p.1.1) encIn encUnary := by fun_prop
  have hQ : ComputableInPolyTime (fun p : PrepIn × List Bool => tfheQ p.1.1) encIn encNat := by fun_prop
  have hQ_pos : ∀ p : PrepIn × List Bool, 0 < tfheQ p.1.1 := fun _ => by unfold tfheQ; positivity
  have hbkRows : ComputableInPolyTime (fun p : PrepIn × List Bool => tfheN p.1.1 * (2 * tfheW p.1.1)) encIn encUnary := by fun_prop
  have hkskRows : ComputableInPolyTime (fun p : PrepIn × List Bool => tfheRingN p.1.1 * tfheW p.1.1) encIn encUnary := by fun_prop
  have hpkRows : ComputableInPolyTime (fun p : PrepIn × List Bool => tfhePkRows p.1.1) encIn encUnary := by fun_prop
  have hflat : ComputableInPolyTime (fun l : List (List ℕ) => l.flatten)
      (encList (encList encNat)) (encList encNat) := by fun_prop
  let fst2 : ComputableInPolyTime (fun r : ((PrepIn × List Bool) × ℕ) × ℕ => r.1.1)
      (encPair (encPair encIn encUnary) encUnary) encIn :=
    (ComputableInPolyTime.fst encIn encUnary).comp
      (ComputableInPolyTime.fst (encPair encIn encUnary) encUnary)
  have hbkA : ComputableInPolyTime
      (fun p : PrepIn × List Bool =>
        ((List.range (tfheN p.1.1 * (2 * tfheW p.1.1))).map fun r =>
          (List.range (tfheRingN p.1.1)).map fun i => (p.1.2.1.1.getD (r * tfheRingN p.1.1 + i) []).getD 0 0).flatten)
      encIn (encList encNat) := by
    have hR1 : ComputableInPolyTime (fun p : PrepIn × List Bool => List.range (tfheN p.1.1 * (2 * tfheW p.1.1)))
        encIn (encList encUnary) := by fun_prop
    refine hflat.comp (ComputableInPolyTime.mapWithInput hR1 ?_)
    have hR2 : ComputableInPolyTime (fun q : (PrepIn × List Bool) × ℕ => List.range (tfheRingN q.1.1.1))
        (encPair encIn encUnary) (encList encUnary) := by
      have hκ' := hκ.comp (ComputableInPolyTime.fst encIn encUnary); fun_prop
    refine ComputableInPolyTime.mapWithInput hR2 ?_
    have hM' := hMbk.comp fst2
    have hN' := hN.comp fst2
    have hr : ComputableInPolyTime (fun r : ((PrepIn × List Bool) × ℕ) × ℕ => r.1.2)
        (encPair (encPair encIn encUnary) encUnary) encUnary := by fun_prop
    have hi : ComputableInPolyTime (fun r : ((PrepIn × List Bool) × ℕ) × ℕ => r.2)
        (encPair (encPair encIn encUnary) encUnary) encUnary := by fun_prop
    have hidx : ComputableInPolyTime (fun r : ((PrepIn × List Bool) × ℕ) × ℕ => r.1.2 * tfheRingN r.1.1.1.1 + r.2)
        (encPair (encPair encIn encUnary) encUnary) encUnary := by fun_prop
    fun_prop
  have hbkB : ComputableInPolyTime
      (fun p : PrepIn × List Bool =>
        ((List.range (tfheN p.1.1 * (2 * tfheW p.1.1))).map fun r =>
          (List.range (tfheRingN p.1.1)).map fun i => p.1.2.1.2.getD (r * tfheRingN p.1.1 + i) 0).flatten)
      encIn (encList encNat) := by
    have hR1 : ComputableInPolyTime (fun p : PrepIn × List Bool => List.range (tfheN p.1.1 * (2 * tfheW p.1.1)))
        encIn (encList encUnary) := by fun_prop
    refine hflat.comp (ComputableInPolyTime.mapWithInput hR1 ?_)
    have hR2 : ComputableInPolyTime (fun q : (PrepIn × List Bool) × ℕ => List.range (tfheRingN q.1.1.1))
        (encPair encIn encUnary) (encList encUnary) := by
      have hκ' := hκ.comp (ComputableInPolyTime.fst encIn encUnary); fun_prop
    refine ComputableInPolyTime.mapWithInput hR2 ?_
    have hb' := hbbk.comp fst2
    have hN' := hN.comp fst2
    have hr : ComputableInPolyTime (fun r : ((PrepIn × List Bool) × ℕ) × ℕ => r.1.2)
        (encPair (encPair encIn encUnary) encUnary) encUnary := by fun_prop
    have hi : ComputableInPolyTime (fun r : ((PrepIn × List Bool) × ℕ) × ℕ => r.2)
        (encPair (encPair encIn encUnary) encUnary) encUnary := by fun_prop
    have hidx : ComputableInPolyTime (fun r : ((PrepIn × List Bool) × ℕ) × ℕ => r.1.2 * tfheRingN r.1.1.1.1 + r.2)
        (encPair (encPair encIn encUnary) encUnary) encUnary := by fun_prop
    fun_prop
  have hkskA : ComputableInPolyTime
      (fun p : PrepIn × List Bool =>
        ((List.range (tfheRingN p.1.1 * tfheW p.1.1)).map fun r =>
          (List.range (tfheN p.1.1)).map fun c => (p.1.2.2.1.1.getD r []).getD c 0).flatten)
      encIn (encList encNat) := by
    have hR1 : ComputableInPolyTime (fun p : PrepIn × List Bool => List.range (tfheRingN p.1.1 * tfheW p.1.1))
        encIn (encList encUnary) := by fun_prop
    refine hflat.comp (ComputableInPolyTime.mapWithInput hR1 ?_)
    have hR2 : ComputableInPolyTime (fun q : (PrepIn × List Bool) × ℕ => List.range (tfheN q.1.1.1))
        (encPair encIn encUnary) (encList encUnary) := by
      have hκ' := hκ.comp (ComputableInPolyTime.fst encIn encUnary); fun_prop
    refine ComputableInPolyTime.mapWithInput hR2 ?_
    have hM' := hMlwe.comp fst2
    have hr : ComputableInPolyTime (fun r : ((PrepIn × List Bool) × ℕ) × ℕ => r.1.2)
        (encPair (encPair encIn encUnary) encUnary) encUnary := by fun_prop
    have hc : ComputableInPolyTime (fun r : ((PrepIn × List Bool) × ℕ) × ℕ => r.2)
        (encPair (encPair encIn encUnary) encUnary) encUnary := by fun_prop
    fun_prop
  have hkskB : ComputableInPolyTime
      (fun p : PrepIn × List Bool => (List.range (tfheRingN p.1.1 * tfheW p.1.1)).map fun r => p.1.2.2.1.2.getD r 0)
      encIn (encList encNat) := by
    have hR1 : ComputableInPolyTime (fun p : PrepIn × List Bool => List.range (tfheRingN p.1.1 * tfheW p.1.1))
        encIn (encList encUnary) := by fun_prop
    refine ComputableInPolyTime.mapWithInput hR1 ?_
    have hb' := hblwe.comp (ComputableInPolyTime.fst encIn encUnary)
    fun_prop
  have hevkBits := computableInPolyTime_fixedNatList hW
    (ComputableInPolyTime.listAppend'
      (ComputableInPolyTime.listAppend' (ComputableInPolyTime.listAppend' hbkA hbkB) hkskA) hkskB)
  have hRpk : ComputableInPolyTime (fun p : PrepIn × List Bool => List.range (tfhePkRows p.1.1))
      encIn (encList encUnary) := by fun_prop
  have hpkARows : ComputableInPolyTime
      (fun p : PrepIn × List Bool =>
        (List.range (tfhePkRows p.1.1)).map fun t =>
          (List.range (tfheN p.1.1)).map fun c => (p.1.2.2.1.1.getD (tfheRingN p.1.1 * tfheW p.1.1 + t) []).getD c 0)
      encIn (encList (encList encNat)) := by
    refine ComputableInPolyTime.mapWithInput hRpk ?_
    have hR2 : ComputableInPolyTime (fun q : (PrepIn × List Bool) × ℕ => List.range (tfheN q.1.1.1))
        (encPair encIn encUnary) (encList encUnary) := by
      have hκ' := hκ.comp (ComputableInPolyTime.fst encIn encUnary); fun_prop
    refine ComputableInPolyTime.mapWithInput hR2 ?_
    have hM' := hMlwe.comp fst2
    have hk' := hkskRows.comp fst2
    have ht : ComputableInPolyTime (fun r : ((PrepIn × List Bool) × ℕ) × ℕ => r.1.2)
        (encPair (encPair encIn encUnary) encUnary) encUnary := by fun_prop
    have hc : ComputableInPolyTime (fun r : ((PrepIn × List Bool) × ℕ) × ℕ => r.2)
        (encPair (encPair encIn encUnary) encUnary) encUnary := by fun_prop
    have hidx : ComputableInPolyTime (fun r : ((PrepIn × List Bool) × ℕ) × ℕ =>
        tfheRingN r.1.1.1.1 * tfheW r.1.1.1.1 + r.1.2)
        (encPair (encPair encIn encUnary) encUnary) encUnary := by fun_prop
    fun_prop
  have hpkB : ComputableInPolyTime
      (fun p : PrepIn × List Bool =>
        (List.range (tfhePkRows p.1.1)).map fun t => p.1.2.2.1.2.getD (tfheRingN p.1.1 * tfheW p.1.1 + t) 0)
      encIn (encList encNat) := by
    refine ComputableInPolyTime.mapWithInput hRpk ?_
    have hb' := hblwe.comp (ComputableInPolyTime.fst encIn encUnary)
    have hk' := hkskRows.comp (ComputableInPolyTime.fst encIn encUnary)
    fun_prop
  have hpkBits := computableInPolyTime_fixedNatList hW
    (ComputableInPolyTime.listAppend' (hflat.comp hpkARows) hpkB)
  have hpub := polyEncodeTuple2 (polyReplicateTrue hκ) (polyEncodeTuple2 hpkBits hevkBits)
  have hrowsA : ComputableInPolyTime
      (fun p : PrepIn × List Bool =>
        (List.range (tfhePkRows p.1.1)).map fun t =>
          if p.2.getD t false then
            ((List.range (tfhePkRows p.1.1)).map fun t' =>
              (List.range (tfheN p.1.1)).map fun c => (p.1.2.2.1.1.getD (tfheRingN p.1.1 * tfheW p.1.1 + t') []).getD c 0).getD t []
          else []) encIn (encList (encList encNat)) := by
    refine ComputableInPolyTime.mapWithInput hRpk ?_
    have hcond := polyBitsGetD' (d := false) (hcoins.comp (ComputableInPolyTime.fst encIn encUnary))
      (ComputableInPolyTime.snd _ _)
    have hpkA1 := hpkARows.comp (ComputableInPolyTime.fst encIn encUnary)
    have hget : ComputableInPolyTime (fun z : List (List ℕ) × ℕ => z.1.getD z.2 [])
        (encPair (encList (encList encNat)) encUnary) (encList encNat) := by fun_prop
    exact ComputableInPolyTime.ite' hcond (hget.comp (hpkA1.prod (ComputableInPolyTime.snd _ _)))
      (ComputableInPolyTime.const [])
  have hrowsB : ComputableInPolyTime
      (fun p : PrepIn × List Bool =>
        (List.range (tfhePkRows p.1.1)).map fun t =>
          if p.2.getD t false then
            [((List.range (tfhePkRows p.1.1)).map fun t' =>
              p.1.2.2.1.2.getD (tfheRingN p.1.1 * tfheW p.1.1 + t') 0).getD t 0]
          else []) encIn (encList (encList encNat)) := by
    refine ComputableInPolyTime.mapWithInput hRpk ?_
    have hcond := polyBitsGetD' (d := false) (hcoins.comp (ComputableInPolyTime.fst encIn encUnary))
      (ComputableInPolyTime.snd _ _)
    have hpkB1 := hpkB.comp (ComputableInPolyTime.fst encIn encUnary)
    have hget : ComputableInPolyTime (fun z : List ℕ × ℕ => z.1.getD z.2 0)
        (encPair (encList encNat) encUnary) encNat := by fun_prop
    have hsing : ComputableInPolyTime (fun v : ℕ => [v]) encNat (encList encNat) := by fun_prop
    exact ComputableInPolyTime.ite' hcond (hsing.comp (hget.comp (hpkB1.prod (ComputableInPolyTime.snd _ _))))
      (ComputableInPolyTime.const [])
  have haBase := computableInPolyTime_polySumList hn hQ hQ_pos hrowsA
  have hbSum := computableInPolyTime_polySumList (ComputableInPolyTime.const 1) hQ hQ_pos hrowsB
  have hbBase : ComputableInPolyTime (fun xs : List ℕ => [xs.getD 0 0]) (encList encNat) (encList encNat) := by
    fun_prop
  have hbaseBits := computableInPolyTime_fixedNatList hW
    (ComputableInPolyTime.listAppend' haBase (hbBase.comp hbSum))
  exact polyBitsAppend' (polyBitsAppend' hpub (ComputableInPolyTime.const [false])) hbaseBits

/-- Packaged constant-state randomized preprocessor machine. -/
structure PrepRandPkg (coins : PrepIn → ℕ) (G : PrepIn × List Bool → Bits) where
  k : ℕ
  S : Type
  [fin : Finite S]
  ptm : MultiTapePTM k Bool (Option S)
  c : ℕ
  e : ℕ
  run_eq : ∀ T a, c * ((encPrepIn a).length + 1) ^ e ≤ T →
    (Machine.ofPTM ptm T).run (encPrepIn a) =
      (BitString.uniformList (coins a)).map (fun w => G (a, w))

attribute [instance] PrepRandPkg.fin

noncomputable def prepPkg : PrepRandPkg prepCoins prepFn := by
  have h := LatticeIR.exists_polyRandMachine (encIn := encPrepIn) (encOut := encBits)
    computableInPolyTime_prepCoins computableInPolyTime_prepFn
  exact
    { k := Classical.choose h
      S := Classical.choose (Classical.choose_spec h)
      fin := Classical.choose (Classical.choose_spec (Classical.choose_spec h))
      ptm := Classical.choose (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec h)))
      c := Classical.choose (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec h))))
      e := Classical.choose (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec h)))))
      run_eq := (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec h)))))).2.2 }

noncomputable def prepMachine (κ : ℕ) : Machine 0 :=
  Machine.ofPTM prepPkg.ptm (prepPkg.c * (2 * κ + 1 + circTfheMaxLen κ + 1) ^ prepPkg.e)

private theorem polySumList_getElem_cast' {len q : ℕ} [NeZero q] (hpos : 0 < q)
    (rows : List (List ℕ)) (i : ℕ) (hi : i < len) :
    (((polySumList len q rows).getD i 0 : ℕ) : ZMod q) =
      ((rows.map fun r => ((r.getD i 0 : ℕ) : ZMod q)).sum) := by
  have hfold : ∀ (rs : List (List ℕ)) (acc : List ℕ),
      acc.length = len →
      (((rs.foldl (polyAddList len q) acc).getD i 0 : ℕ) : ZMod q) =
        ((acc.getD i 0 : ℕ) : ZMod q) + (rs.map fun r => ((r.getD i 0 : ℕ) : ZMod q)).sum := by
    intro rs; induction rs with
    | nil => intro acc _; simp
    | cons r rs ih =>
      intro acc hacc
      simp only [List.foldl_cons, List.map_cons, List.sum_cons]
      rw [ih (polyAddList len q acc r) (length_polyAddList len q acc r)]
      have hadd : (((polyAddList len q acc r).getD i 0 : ℕ) : ZMod q) =
          ((acc.getD i 0 : ℕ) : ZMod q) + ((r.getD i 0 : ℕ) : ZMod q) := by
        have hlt : i < (polyAddList len q acc r).length := by rw [length_polyAddList]; exact hi
        rw [List.getD_eq_getElem _ _ hlt]
        simp only [polyAddList, List.getElem_map, List.getElem_range, ZMod.natCast_mod, Nat.cast_add]
      rw [hadd]; ring
  unfold polySumList
  rw [hfold rows (List.replicate len 0) (List.length_replicate)]
  have hz : ((List.replicate len 0).getD i 0 : ℕ) = 0 := by
    rw [List.getD_eq_getElem _ _ (by simp [hi]), List.getElem_replicate]
  rw [hz, Nat.cast_zero, zero_add]

private theorem bits_tfhePK {κ : ℕ} (pk : TfhePK κ) :
    bits pk = fixedNatList (tfheW κ) (pkCoeffs pk) := by
  unfold HasBits.bits; rfl

private theorem bits_tfheEvk {κ : ℕ} (evk : TfheEvk κ) :
    bits evk = fixedNatList (tfheW κ) (evkCoeffs evk) := by
  unfold HasBits.bits; rfl

private theorem prepFn_eq_session (κ : ℕ) (pk : TfhePK κ) (evk : TfheEvk κ)
    (Mbk : List (List ℕ)) (bbk : List ℕ) (Mlwe : List (List ℕ)) (blwe : List ℕ)
    (coins : List Bool)
    (hbkA : ∀ (r : Fin (tfheN κ * (2 * tfheW κ))) (i : Fin (tfheRingN κ)),
      (Mbk.getD (r.val * tfheRingN κ + i.val) []).getD 0 0 = ((evk.bkA r).coeffs i).val)
    (hbkB : ∀ (r : Fin (tfheN κ * (2 * tfheW κ))) (i : Fin (tfheRingN κ)),
      bbk.getD (r.val * tfheRingN κ + i.val) 0 = ((evk.bkB r).coeffs i).val)
    (hkskA : ∀ (r : Fin (tfheRingN κ * tfheW κ)) (c : Fin (tfheN κ)),
      (Mlwe.getD r.val []).getD c.val 0 = (evk.kskA r c).val)
    (hkskB : ∀ (r : Fin (tfheRingN κ * tfheW κ)),
      blwe.getD r.val 0 = (evk.kskB r).val)
    (hpkA : ∀ (t : Fin (tfhePkRows κ)) (c : Fin (tfheN κ)),
      (Mlwe.getD (tfheRingN κ * tfheW κ + t.val) []).getD c.val 0 = (pk.a t c).val)
    (hpkB : ∀ (t : Fin (tfhePkRows κ)),
      blwe.getD (tfheRingN κ * tfheW κ + t.val) 0 = (pk.b t).val) :
    prepFn ((κ, ((Mbk, bbk), ((Mlwe, blwe), []))), coins) =
      encTfheSession κ ⟨pk, evk, false, pkEncBase κ pk (fun t => coins.getD t.val false)⟩ := by
  have hQpos : 0 < tfheQ κ := by unfold tfheQ; positivity
  have hflat_fin : ∀ {m : ℕ} (f : ℕ → List ℕ) (g : Fin m → List ℕ),
      (∀ r : Fin m, f r.val = g r) →
      ((List.range m).map f).flatten = (List.finRange m).flatMap g := by
    intro m f g hfg
    have hm : (List.range m).map f = (List.finRange m).map g :=
      List.ext_getElem (by simp) fun i hi _ => by
        simp only [List.getElem_map, List.getElem_range, List.getElem_finRange]
        exact hfg ⟨i, by simpa using hi⟩
    rw [hm, List.flatten_eq_flatMap, List.flatMap_map]; rfl
  have hbkA_eq : ((List.range (tfheN κ * (2 * tfheW κ))).map fun r =>
      (List.range (tfheRingN κ)).map fun i => (Mbk.getD (r * tfheRingN κ + i) []).getD 0 0).flatten =
      (List.finRange (tfheN κ * (2 * tfheW κ))).flatMap fun r => listOfPoly (evk.bkA r) := by
    refine hflat_fin _ _ fun r => List.ext_getElem (by simp [listOfPoly]) fun i hi _ => ?_
    have hiN : i < tfheRingN κ := by simpa using hi
    simp only [List.getElem_map, List.getElem_range, listOfPoly, List.getElem_ofFn]
    exact hbkA r ⟨i, hiN⟩
  have hbkB_eq : ((List.range (tfheN κ * (2 * tfheW κ))).map fun r =>
      (List.range (tfheRingN κ)).map fun i => bbk.getD (r * tfheRingN κ + i) 0).flatten =
      (List.finRange (tfheN κ * (2 * tfheW κ))).flatMap fun r => listOfPoly (evk.bkB r) := by
    refine hflat_fin _ _ fun r => List.ext_getElem (by simp [listOfPoly]) fun i hi _ => ?_
    have hiN : i < tfheRingN κ := by simpa using hi
    simp only [List.getElem_map, List.getElem_range, listOfPoly, List.getElem_ofFn]
    exact hbkB r ⟨i, hiN⟩
  have hkskA_eq : ((List.range (tfheRingN κ * tfheW κ)).map fun r =>
      (List.range (tfheN κ)).map fun c => (Mlwe.getD r []).getD c 0).flatten =
      (List.finRange (tfheRingN κ * tfheW κ)).flatMap fun r => List.ofFn fun c => (evk.kskA r c).val := by
    refine hflat_fin _ _ fun r => List.ext_getElem (by simp) fun c hc _ => ?_
    have hcn : c < tfheN κ := by simpa using hc
    simp only [List.getElem_map, List.getElem_range, List.getElem_ofFn]
    exact hkskA r ⟨c, hcn⟩
  have hkskB_eq : ((List.range (tfheRingN κ * tfheW κ)).map fun r => blwe.getD r 0) =
      List.ofFn fun r : Fin (tfheRingN κ * tfheW κ) => (evk.kskB r).val := by
    apply List.ext_getElem (by simp)
    intro r hr _
    have hrk : r < tfheRingN κ * tfheW κ := by simpa using hr
    simp only [List.getElem_map, List.getElem_range, List.getElem_ofFn]
    exact hkskB ⟨r, hrk⟩
  let pkARows := (List.range (tfhePkRows κ)).map fun t =>
    (List.range (tfheN κ)).map fun c => (Mlwe.getD (tfheRingN κ * tfheW κ + t) []).getD c 0
  let pkB := (List.range (tfhePkRows κ)).map fun t => blwe.getD (tfheRingN κ * tfheW κ + t) 0
  have hpkA_eq : pkARows.flatten =
      (List.finRange (tfhePkRows κ)).flatMap fun t => List.ofFn fun c => (pk.a t c).val := by
    refine hflat_fin _ _ fun t => List.ext_getElem (by simp) fun c hc _ => ?_
    have hcn : c < tfheN κ := by simpa using hc
    simp only [List.getElem_map, List.getElem_range, List.getElem_ofFn]
    exact hpkA t ⟨c, hcn⟩
  have hpkB_eq : pkB = List.ofFn fun t : Fin (tfhePkRows κ) => (pk.b t).val := by
    apply List.ext_getElem (by simp [pkB])
    intro t ht _
    have htm : t < tfhePkRows κ := by simpa [pkB] using ht
    simp only [pkB, List.getElem_map, List.getElem_range, List.getElem_ofFn]
    exact hpkB ⟨t, htm⟩
  let base := pkEncBase κ pk (fun t => coins.getD t.val false)
  let rowsA := (List.range (tfhePkRows κ)).map fun t => if coins.getD t false then pkARows.getD t [] else []
  let rowsB := (List.range (tfhePkRows κ)).map fun t => if coins.getD t false then [pkB.getD t 0] else []
  let aBase := polySumList (tfheN κ) (tfheQ κ) rowsA
  let bBase := (polySumList 1 (tfheQ κ) rowsB).getD 0 0
  have haBase_len : aBase.length = tfheN κ := length_polySumList _ _ _
  have haBase_lt : ∀ i : Fin (tfheN κ), aBase.getD i.val 0 < tfheQ κ := fun i => by
    have hmem : aBase.getD i.val 0 ∈ aBase := by
      rw [List.getD_eq_getElem _ _ (by rw [haBase_len]; exact i.isLt)]; exact List.getElem_mem _
    exact mem_polySumList_lt hQpos rowsA hmem
  have hbBase_lt : bBase < tfheQ κ := by
    have hmem : bBase ∈ polySumList 1 (tfheQ κ) rowsB := by
      dsimp only [bBase]
      rw [List.getD_eq_getElem _ _ (by rw [length_polySumList]; decide)]; exact List.getElem_mem _
    exact mem_polySumList_lt hQpos rowsB hmem
  have haBase_cast : ∀ i : Fin (tfheN κ), ((aBase.getD i.val 0 : ℕ) : ZMod (tfheQ κ)) = base.a i := fun i => by
    dsimp only [aBase, base, pkEncBase]
    rw [polySumList_getElem_cast' hQpos rowsA i.val i.isLt]
    dsimp only [rowsA]
    rw [List.map_map, ← List.sum_ofFn (f := fun t : Fin (tfhePkRows κ) => if coins.getD t.val false then pk.a t i else 0)]
    congr 1
    apply List.ext_getElem (by simp)
    intro t ht _
    have htm : t < tfhePkRows κ := by simpa using ht
    simp only [List.getElem_map, List.getElem_range, List.getElem_ofFn, Function.comp_apply]
    split_ifs
    · have ht1 : t < pkARows.length := by simp [pkARows, htm]
      rw [List.getD_eq_getElem _ _ ht1]
      simp only [pkARows, List.getElem_map, List.getElem_range]
      rw [List.getD_eq_getElem _ _ (by simp [i.isLt]), List.getElem_map, List.getElem_range]
      rw [hpkA ⟨t, htm⟩ i, ZMod.natCast_zmod_val]
    · simp
  have hbBase_cast : (bBase : ZMod (tfheQ κ)) = base.b := by
    dsimp only [bBase, base, pkEncBase]
    rw [polySumList_getElem_cast' hQpos rowsB 0 (by decide)]
    dsimp only [rowsB]
    rw [List.map_map, ← List.sum_ofFn (f := fun t : Fin (tfhePkRows κ) => if coins.getD t.val false then pk.b t else 0)]
    congr 1
    apply List.ext_getElem (by simp)
    intro t ht _
    have htm : t < tfhePkRows κ := by simpa using ht
    simp only [List.getElem_map, List.getElem_range, List.getElem_ofFn, Function.comp_apply]
    split_ifs
    · simp only [List.getD_cons_zero]
      rw [List.getD_eq_getElem _ _ (by simp [pkB, htm])]
      simp only [pkB, List.getElem_map, List.getElem_range]
      rw [hpkB ⟨t, htm⟩, ZMod.natCast_zmod_val]
    · simp
  have haBase_eq : aBase = List.ofFn fun i : Fin (tfheN κ) => (base.a i).val := by
    apply List.ext_getElem (by simp [haBase_len])
    intro i hi _
    have hi' : i < tfheN κ := by rw [← haBase_len]; exact hi
    rw [List.getElem_ofFn, ← haBase_cast ⟨i, hi'⟩, ZMod.val_natCast,
      Nat.mod_eq_of_lt (haBase_lt ⟨i, hi'⟩), List.getD_eq_getElem _ _ hi]
  have hbBase_eq : bBase = base.b.val := by
    rw [← hbBase_cast, ZMod.val_natCast, Nat.mod_eq_of_lt hbBase_lt]
  have hpk_bits : fixedNatList (tfheW κ) (pkARows.flatten ++ pkB) = bits pk := by
    rw [bits_tfhePK pk]
    exact congrArg (fixedNatList (tfheW κ)) (by unfold pkCoeffs; rw [hpkA_eq, hpkB_eq])
  have hevk_bits : fixedNatList (tfheW κ)
      (((((List.range (tfheN κ * (2 * tfheW κ))).map fun r =>
            (List.range (tfheRingN κ)).map fun i => (Mbk.getD (r * tfheRingN κ + i) []).getD 0 0).flatten ++
          ((List.range (tfheN κ * (2 * tfheW κ))).map fun r =>
            (List.range (tfheRingN κ)).map fun i => bbk.getD (r * tfheRingN κ + i) 0).flatten) ++
          ((List.range (tfheRingN κ * tfheW κ)).map fun r =>
            (List.range (tfheN κ)).map fun c => (Mlwe.getD r []).getD c 0).flatten) ++
          ((List.range (tfheRingN κ * tfheW κ)).map fun r => blwe.getD r 0)) = bits evk := by
    rw [bits_tfheEvk evk]
    exact congrArg (fixedNatList (tfheW κ)) (by unfold evkCoeffs; rw [hbkA_eq, hbkB_eq, hkskA_eq, hkskB_eq])
  have hbase_bits : fixedNatList (tfheW κ) (aBase ++ [bBase]) = bits base := by
    change fixedNatList (tfheW κ) _ = fixedNatList (tfheW κ) ((List.ofFn fun i => (base.a i).val) ++ [base.b.val])
    rw [haBase_eq, hbBase_eq]
  have hpub_eq : encodeTuple [List.replicate κ true, encodeTuple [bits pk, bits evk]] = tfhePub κ pk evk := by
    unfold tfhePub
    rw [bits_unary]
    rfl
  unfold prepFn encTfheSession
  dsimp only
  change encodeTuple [List.replicate κ true,
      encodeTuple [fixedNatList (tfheW κ) (pkARows.flatten ++ pkB), _]] ++
      [false] ++ fixedNatList (tfheW κ) (aBase ++ [bBase]) = _
  rw [hpk_bits, hevk_bits, hbase_bits, hpub_eq]

private theorem uniformList_map_fin_bool' (n : ℕ) :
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

set_option maxHeartbeats 800000 in
/-- Running `prependWordMachine` then `prepMachine` on `GeneralCircularRLWE.encodePair` yields
`encTfheSession κ ⟨pe.1, pe.2, false, base⟩` with `base ← pkEncBaseLaw κ pe.1`. -/
theorem run_prep_sample (κ : ℕ)
    (pair : ModuleLWE.Pair (tfheBkMod κ) × ModuleLWE.Pair (tfheLweMod κ)) :
    let pe := extractTfhe κ pair
    ((prependWordMachine (frame (encUnary κ)) (circTfheMaxLen κ)).andThenLin
      (prepMachine κ)).run (GeneralCircularRLWE.encodePair (tfheBkComp κ) (tfheLweComp κ) pair) =
    (pkEncBaseLaw κ pe.1).map fun base => encTfheSession κ ⟨pe.1, pe.2, false, base⟩ := by
  intro pe
  have hNpos : 0 < tfheRingN κ := by unfold tfheRingN; positivity
  have hbkRows : (tfheBkMod κ).m = tfheN κ * (2 * tfheW κ) := tfheCircParams_bkRows κ
  have hlweRows : (tfheLweMod κ).m = tfheRingN κ * tfheW κ + tfhePkRows κ :=
    tfheCircParams_lweTotalRows κ
  obtain ⟨Mbk, bbk, henc1, hMbk, hbbk⟩ := encodeSample_rank1_unpack
    (m := (tfheBkMod κ).m) (N := (tfheBkMod κ).N) (q := (tfheBkMod κ).q) hNpos pair.1
  obtain ⟨Mlwe, blwe, henc2, hMlwe, hblwe⟩ := encodeSample_deg1_unpack
    (m := (tfheLweMod κ).m) (n := (tfheLweMod κ).rank) (q := (tfheLweMod κ).q) pair.2
  rw [Machine.run_andThenLin, run_prependWordMachine _ _ (length_encodeJoint_le κ pair), PMF.pure_bind]
  have hcat : frame (encUnary κ) ++ GeneralCircularRLWE.encodePair (tfheBkComp κ) (tfheLweComp κ) pair =
      encPrepIn (κ, ((Mbk, bbk), ((Mlwe, blwe), []))) := by
    have hencPrep : ∀ (k : ℕ) (p1 p2 : SampleEnc),
        encPrepIn (k, (p1, (p2, []))) =
          frame (encUnary k) ++ (frame (encSampleEnc p1) ++ (frame (encSampleEnc p2) ++ [])) :=
      fun _ _ _ => rfl
    rw [GeneralCircularRLWE.encodePair, encodeTuple_two, hencPrep, List.append_nil]
    exact congrArg (frame (encUnary κ) ++ ·)
      (congrArg₂ (fun u v => frame u ++ frame v) henc1 henc2)
  rw [hcat]
  have hin_len : (encPrepIn (κ, ((Mbk, bbk), ((Mlwe, blwe), [])))).length ≤ 2 * κ + 1 + circTfheMaxLen κ := by
    have hlen_eq : (encPrepIn (κ, ((Mbk, bbk), ((Mlwe, blwe), [])))).length =
        (frame (encUnary κ) ++ GeneralCircularRLWE.encodePair (tfheBkComp κ) (tfheLweComp κ) pair).length :=
      congrArg List.length hcat.symm
    rw [hlen_eq, List.length_append, length_frame_word]
    have hu : (encUnary κ).length = κ := List.length_replicate
    have hs := length_encodeJoint_le κ pair
    omega
  rw [prepMachine, prepPkg.run_eq _ (κ, ((Mbk, bbk), ((Mlwe, blwe), [])))
    (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left (Nat.add_le_add_right hin_len 1) _))]
  dsimp only [prepCoins]
  rw [pkEncBaseLaw, ← uniformList_map_fin_bool' (tfhePkRows κ), PMF.map_comp, PMF.map_comp]
  apply PMF.map_congr_on_support; intro coins _
  dsimp only [Function.comp_apply]
  refine prepFn_eq_session κ pe.1 pe.2 Mbk bbk Mlwe blwe coins ?_ ?_ ?_ ?_ ?_ ?_
  · intro r i; exact hMbk ⟨r.val, by rw [hbkRows]; exact r.isLt⟩ i
  · intro r i; exact hbbk ⟨r.val, by rw [hbkRows]; exact r.isLt⟩ i
  · intro r c; exact hMlwe ⟨r.val, by rw [hlweRows]; have := r.isLt; omega⟩ c
  · intro r; exact hblwe ⟨r.val, by rw [hlweRows]; have := r.isLt; omega⟩
  · intro t c; exact hMlwe ⟨tfheRingN κ * tfheW κ + t.val, by rw [hlweRows]; have := t.isLt; omega⟩ c
  · intro t; exact hblwe ⟨tfheRingN κ * tfheW κ + t.val, by rw [hlweRows]; have := t.isLt; omega⟩

/-! ## 5. Distinguisher, acceptance probabilities, and cost bounds -/

def tfhePairBound (κ : ℕ) : ℕ :=
  2 ^ κ + 2 + 2 * tfheStateLen κ

noncomputable def tfheTail (κ : ℕ) (b : Bool) (A : Machine 2) : Machine 0 :=
  (inlineOracleClip A (tfheRoutines κ b) (tfheIndCPAPubLen κ) (tfheStateLen κ)
    (tfheQTime b κ) (tfheAnsLen κ)).andThenLin
  (outputMachine (tfhePairBound κ))

/-- Distinguisher `B(κ, b, A)` against `GeneralCircularRLWE.Game (tfheCircParams κ)`. -/
noncomputable def tfheDist (κ : ℕ) (b : Bool) (A : Machine 2) : Machine 0 :=
  ((prependWordMachine (frame (encUnary κ)) (circTfheMaxLen κ)).andThenLin (prepMachine κ)).andThenLin
    (tfheTail κ b A)

private theorem run_tail_session (κ : ℕ) (b : Bool) (A : Machine 2) (hT : A.time ≤ 2 ^ κ)
    (s : TfheSession κ) :
    (tfheTail κ b A).run (encTfheSession κ s) =
    (A.runWith (tfheDetOracle κ b) (tfhePub κ s.pk s.evk) s).map Prod.fst := by
  unfold tfheTail
  have hpub_len : (tfhePub κ s.pk s.evk).length = tfheIndCPAPubLen κ := length_tfhePub κ s.pk s.evk
  have henc : encTfheSession κ s = tfhePub κ s.pk s.evk ++ ([s.spent] ++ bits s.base) := by
    unfold encTfheSession; rw [List.append_assoc]
  rw [Machine.run_andThenLin
      (inlineOracleClip A (tfheRoutines κ b) (tfheIndCPAPubLen κ) (tfheStateLen κ) (tfheQTime b κ) (tfheAnsLen κ))
      (outputMachine (tfhePairBound κ)),
    henc,
    run_inlineOracleClip A (tfheRoutines κ b) (tfheIndCPAPubLen κ) (tfheStateLen κ)
      (tfheQTime b κ) (tfheAnsLen κ) (tfheDetOracle κ b) (encTfheSession κ) (fun _ => True)
      (tfhe_handles κ b A) (fun s' _ => (length_encTfheSession κ s').le) s trivial
      (tfhePub κ s.pk s.evk) _ hpub_len henc,
    PMF.bind_map, ← PMF.bind_pure_comp]
  apply PMF.bind_congr_on_support; intro r hr
  dsimp only [Function.comp_apply]
  have ho_le : r.1.length ≤ 2 ^ κ := (runWith_output_length_le A _ _ _ r hr).trans hT
  have hpair_le : (pairOut r.1 (encTfheSession κ r.2)).length ≤ tfhePairBound κ := by
    rw [length_pairOut, length_encTfheSession]
    unfold tfhePairBound; omega
  exact run_outputMachine r.1 (encTfheSession κ r.2) hpair_le

theorem acceptProb_tfheDist_real (κ : ℕ) (b : Bool) (A : Machine 2) (hT : A.time ≤ 2 ^ κ) :
    (tfheDist κ b A).acceptProb (GeneralCircularRLWE.realLaw (tfheCircParams κ)) = tfheH0 κ b A := by
  unfold tfheDist tfheH0
  rw [Machine.acceptProb_andThenLin
    ((prependWordMachine (frame (encUnary κ)) (circTfheMaxLen κ)).andThenLin (prepMachine κ))
    (tfheTail κ b A)]
  unfold Machine.acceptProb
  rw [tfheCircParams, GeneralCircularRLWE.realLaw_pair (tfheBkComp κ) (tfheLweComp κ) (tfheBkShift κ) (tfheLweShift κ),
    PMF.bind_map, PMF.bind_bind]
  refine congrArg (fun μ : PMF Bits => (μ [true]).toReal) ?_
  apply PMF.bind_congr_on_support; intro pair _
  dsimp only [Function.comp_apply]
  rw [run_prep_sample κ pair, PMF.bind_map]
  apply PMF.bind_congr_on_support; intro base _
  exact run_tail_session κ b A hT _

theorem acceptProb_tfheDist_ideal (κ : ℕ) (b : Bool) (A : Machine 2) (hT : A.time ≤ 2 ^ κ) :
    (tfheDist κ b A).acceptProb (GeneralCircularRLWE.idealLaw (tfheCircParams κ)) = tfheH1 κ b A := by
  unfold tfheDist tfheH1
  rw [Machine.acceptProb_andThenLin
    ((prependWordMachine (frame (encUnary κ)) (circTfheMaxLen κ)).andThenLin (prepMachine κ))
    (tfheTail κ b A)]
  unfold Machine.acceptProb
  rw [idealLaw_eq κ, ← extractTfhe_uniform κ, PMF.bind_map, PMF.bind_map, PMF.bind_bind]
  refine congrArg (fun μ : PMF Bits => (μ [true]).toReal) ?_
  apply PMF.bind_congr_on_support; intro pair _
  dsimp only [Function.comp_apply]
  rw [run_prep_sample κ pair, PMF.bind_map]
  apply PMF.bind_congr_on_support; intro base _
  exact run_tail_session κ b A hT _

/-! ### Polynomial overhead bounds on `tfheDist` -/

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

private theorem poly_bound_tfhe_params :
    ∃ C : ℕ, ∀ κ : ℕ,
      tfheIndCPAPubLen κ ≤ C * (κ + 1) ^ 8 ∧
      tfheStateLen κ ≤ C * (κ + 1) ^ 8 ∧
      tfheAnsLen κ ≤ C * (κ + 1) ^ 8 ∧
      circTfheMaxLen κ ≤ C * (κ + 1) ^ 8 := by
  refine ⟨10 ^ 14, fun κ => ?_⟩
  have h1 : 1 ≤ κ + 1 := Nat.succ_pos κ
  have hp : ∀ k ≤ 8, (κ + 1) ^ k ≤ (κ + 1) ^ 8 := fun k hk => Nat.pow_le_pow_right h1 hk
  have hn : tfheN κ = κ + 1 := rfl
  have hN : tfheRingN κ ≤ 16 * (κ + 1) := by have := tfheRingN_le κ; omega
  have hs : Nat.size (κ + 1) ≤ κ + 1 := Nat.size_le.mpr Nat.lt_two_pow_self
  have hW : tfheW κ ≤ 22 * (κ + 1) := by unfold tfheW; omega
  have hmPk : tfhePkRows κ ≤ 46 * (κ + 1) ^ 2 := by
    unfold tfhePkRows tfheN
    have h1' : (κ + 1 + 1) * tfheW κ ≤ 44 * (κ + 1) ^ 2 := by
      have := Nat.mul_le_mul (show κ + 1 + 1 ≤ 2 * (κ + 1) by omega) hW
      linarith [show 2 * (κ + 1) * (22 * (κ + 1)) = 44 * (κ + 1) ^ 2 by ring]
    have h12 : κ + 1 ≤ (κ + 1) ^ 2 := Nat.le_self_pow (by decide) (κ + 1)
    omega
  have hbkRows : tfheN κ * (2 * tfheW κ) ≤ 44 * (κ + 1) ^ 2 := by
    have := Nat.mul_le_mul (le_of_eq hn) (show 2 * tfheW κ ≤ 44 * (κ + 1) by omega)
    linarith [show (κ + 1) * (44 * (κ + 1)) = 44 * (κ + 1) ^ 2 by ring]
  have hbkN : tfheN κ * (2 * tfheW κ) * tfheRingN κ ≤ 704 * (κ + 1) ^ 3 := by
    have := Nat.mul_le_mul hbkRows hN
    linarith [show 44 * (κ + 1) ^ 2 * (16 * (κ + 1)) = 704 * (κ + 1) ^ 3 by ring]
  have hkskRows : tfheRingN κ * tfheW κ ≤ 352 * (κ + 1) ^ 2 := by
    have := Nat.mul_le_mul hN hW
    linarith [show 16 * (κ + 1) * (22 * (κ + 1)) = 352 * (κ + 1) ^ 2 by ring]
  have hkskN1 : tfheRingN κ * tfheW κ * (tfheN κ + 1) ≤ 704 * (κ + 1) ^ 3 := by
    have := Nat.mul_le_mul hkskRows (show tfheN κ + 1 ≤ 2 * (κ + 1) by omega)
    linarith [show 352 * (κ + 1) ^ 2 * (2 * (κ + 1)) = 704 * (κ + 1) ^ 3 by ring]
  have hpkBit : tfhePkBitLen κ ≤ 2024 * (κ + 1) ^ 4 := by
    unfold tfhePkBitLen
    have h1' : tfhePkRows κ * (tfheN κ + 1) ≤ 92 * (κ + 1) ^ 3 := by
      have := Nat.mul_le_mul hmPk (show tfheN κ + 1 ≤ 2 * (κ + 1) by omega)
      linarith [show 46 * (κ + 1) ^ 2 * (2 * (κ + 1)) = 92 * (κ + 1) ^ 3 by ring]
    have := Nat.mul_le_mul h1' hW
    linarith [show 92 * (κ + 1) ^ 3 * (22 * (κ + 1)) = 2024 * (κ + 1) ^ 4 by ring]
  have hevk : tfheEvkBitLen κ ≤ 50000 * (κ + 1) ^ 4 := by
    unfold tfheEvkBitLen
    have hsum : 2 * (tfheN κ * (2 * tfheW κ)) * tfheRingN κ + tfheRingN κ * tfheW κ * (tfheN κ + 1) ≤
        2112 * (κ + 1) ^ 3 := by
      have h2a : 2 * (tfheN κ * (2 * tfheW κ)) * tfheRingN κ = 2 * (tfheN κ * (2 * tfheW κ) * tfheRingN κ) := by ring
      omega
    calc (2 * (tfheN κ * (2 * tfheW κ)) * tfheRingN κ + tfheRingN κ * tfheW κ * (tfheN κ + 1)) * tfheW κ
        ≤ 2112 * (κ + 1) ^ 3 * (22 * (κ + 1)) := Nat.mul_le_mul hsum hW
      _ = 46464 * (κ + 1) ^ 4 := by ring
      _ ≤ 50000 * (κ + 1) ^ 4 := Nat.mul_le_mul_right _ (by decide)
  have hct : tfheCtBitLen κ ≤ 44 * (κ + 1) ^ 2 := by
    unfold tfheCtBitLen
    have := Nat.mul_le_mul (show tfheN κ + 1 ≤ 2 * (κ + 1) by omega) hW
    linarith [show 2 * (κ + 1) * (22 * (κ + 1)) = 44 * (κ + 1) ^ 2 by ring]
  have hpub : tfheIndCPAPubLen κ ≤ 10 ^ 6 * (κ + 1) ^ 4 := by
    unfold tfheIndCPAPubLen
    have h04 : 1 ≤ (κ + 1) ^ 4 := Nat.one_le_pow _ _ h1
    have h14 : κ + 1 ≤ (κ + 1) ^ 4 := Nat.le_self_pow (by decide) (κ + 1)
    omega
  have hstate : tfheStateLen κ ≤ 10 ^ 7 * (κ + 1) ^ 4 := by
    unfold tfheStateLen
    have h24 : (κ + 1) ^ 2 ≤ (κ + 1) ^ 4 := Nat.pow_le_pow_right h1 (by decide)
    have h04 : 1 ≤ (κ + 1) ^ 4 := Nat.one_le_pow _ _ h1
    omega
  have hcirc : circTfheMaxLen κ ≤ 10 ^ 12 * (κ + 1) ^ 6 := by
    unfold circTfheMaxLen
    dsimp only
    have h2W1 : 2 * tfheW κ + 1 ≤ 45 * (κ + 1) := by omega
    have h1NW : 1 * tfheRingN κ * (2 * tfheW κ + 1) ≤ 720 * (κ + 1) ^ 2 := by
      rw [one_mul]; have := Nat.mul_le_mul hN h2W1
      linarith [show 16 * (κ + 1) * (45 * (κ + 1)) = 720 * (κ + 1) ^ 2 by ring]
    have hbkInner : 2 * (1 * tfheRingN κ * (2 * tfheW κ + 1)) + 1 ≤ 1441 * (κ + 1) ^ 2 := by
      have : 1 ≤ (κ + 1) ^ 2 := Nat.one_le_pow _ _ h1; omega
    have hbkTerm1 : tfheN κ * (2 * tfheW κ) * tfheRingN κ * (2 * (1 * tfheRingN κ * (2 * tfheW κ + 1)) + 1) ≤
        1014464 * (κ + 1) ^ 5 := by
      have := Nat.mul_le_mul hbkN hbkInner
      linarith [show 704 * (κ + 1) ^ 3 * (1441 * (κ + 1) ^ 2) = 1014464 * (κ + 1) ^ 5 by ring]
    have hbkTerm2 : tfheN κ * (2 * tfheW κ) * tfheRingN κ * (2 * tfheW κ + 1) ≤ 31680 * (κ + 1) ^ 4 := by
      have := Nat.mul_le_mul hbkN h2W1
      linarith [show 704 * (κ + 1) ^ 3 * (45 * (κ + 1)) = 31680 * (κ + 1) ^ 4 by ring]
    have hlweR : tfheRingN κ * tfheW κ + tfhePkRows κ ≤ 398 * (κ + 1) ^ 2 := by omega
    have hnW : tfheN κ * 1 * (2 * tfheW κ + 1) ≤ 45 * (κ + 1) ^ 2 := by
      rw [mul_one]; have := Nat.mul_le_mul (le_of_eq hn) h2W1
      linarith [show (κ + 1) * (45 * (κ + 1)) = 45 * (κ + 1) ^ 2 by ring]
    have hlweInner : 2 * (tfheN κ * 1 * (2 * tfheW κ + 1)) + 1 ≤ 91 * (κ + 1) ^ 2 := by
      have : 1 ≤ (κ + 1) ^ 2 := Nat.one_le_pow _ _ h1; omega
    have hlweTerm1 : (tfheRingN κ * tfheW κ + tfhePkRows κ) * 1 * (2 * (tfheN κ * 1 * (2 * tfheW κ + 1)) + 1) ≤
        36218 * (κ + 1) ^ 4 := by
      rw [mul_one]; have := Nat.mul_le_mul hlweR hlweInner
      linarith [show 398 * (κ + 1) ^ 2 * (91 * (κ + 1) ^ 2) = 36218 * (κ + 1) ^ 4 by ring]
    have hlweTerm2 : (tfheRingN κ * tfheW κ + tfhePkRows κ) * 1 * (2 * tfheW κ + 1) ≤ 17910 * (κ + 1) ^ 3 := by
      rw [mul_one]; have := Nat.mul_le_mul hlweR h2W1
      linarith [show 398 * (κ + 1) ^ 2 * (45 * (κ + 1)) = 17910 * (κ + 1) ^ 3 by ring]
    have h06 : 1 ≤ (κ + 1) ^ 6 := Nat.one_le_pow _ _ h1
    have h36 : (κ + 1) ^ 3 ≤ (κ + 1) ^ 6 := Nat.pow_le_pow_right h1 (by decide)
    have h46 : (κ + 1) ^ 4 ≤ (κ + 1) ^ 6 := Nat.pow_le_pow_right h1 (by decide)
    have h56 : (κ + 1) ^ 5 ≤ (κ + 1) ^ 6 := Nat.pow_le_pow_right h1 (by decide)
    omega
  have h28 := hp 2 (by decide); have h48 := hp 4 (by decide); have h68 := hp 6 (by decide)
  exact ⟨by omega, by omega, by unfold tfheAnsLen; omega, by omega⟩

private theorem poly_bound_tfhe_initFactor (b : Bool) :
    ∃ Ci di : ℕ, ∀ κ : ℕ,
      initFactor (tfheRoutines κ b) (tfheQTime b κ) (tfheAnsLen κ) (tfheIndCPAPubLen κ) (tfheStateLen κ) ≤
        Ci * (κ + 1) ^ di := by
  obtain ⟨C0, hP⟩ := poly_bound_tfhe_params
  let S_ch := Fintype.card (tfheChalPkg b).S
  let K' := 2 * 2 + 2 + (tfheChalPkg b).m
  let Zconst := 1 + (9 + 1) + (9 + (3 * (tfheChalQueryLen + 1) + S_ch))
  have hZ_eq : ∀ κ, 1 + ∑ o : Fin 2, (9 + (tfheRoutines κ b o).states) = Zconst := fun κ => by
    rw [Fin.sum_univ_two]
    have h0 : (tfheRoutines κ b 0).states = 1 := by
      change (idleRoutine (tfheChalPkg b).m).states = 1
      unfold idleRoutine routineOfDetTM Routine.states; exact Fintype.card_unit
    have h1 : (tfheRoutines κ b 1).states = 3 * (tfheChalQueryLen + 1) + S_ch := by
      change (guardQueryLen tfheChalQueryLen _ _).states = _
      unfold guardQueryLen routineOfDetTM Routine.states
      exact card_guardState tfheChalQueryLen (tfheChalPkg b).S
    rw [h0, h1]; dsimp only [Zconst]; ring
  let dq := 8 * (tfheChalPkg b).e + 8
  let Cq := 20 + (tfheChalPkg b).c * (C0 + 10) ^ (tfheChalPkg b).e
  have hQbd : ∀ κ, tfheQTime b κ ≤ Cq * (κ + 1) ^ dq := fun κ => by
    have hst := (hP κ).2.1
    have hge : 1 ≤ (κ + 1) ^ 8 := Nat.one_le_pow _ _ (Nat.succ_pos κ)
    have hsum : tfheChalQueryLen + tfheStateLen κ + 1 ≤ (C0 + 10) * (κ + 1) ^ 8 := by
      unfold tfheChalQueryLen; nlinarith
    have hpow : (tfheChalQueryLen + tfheStateLen κ + 1) ^ (tfheChalPkg b).e ≤
        (C0 + 10) ^ (tfheChalPkg b).e * (κ + 1) ^ (8 * (tfheChalPkg b).e) := by
      calc _ ≤ ((C0 + 10) * (κ + 1) ^ 8) ^ (tfheChalPkg b).e := Nat.pow_le_pow_left hsum _
        _ = (C0 + 10) ^ (tfheChalPkg b).e * ((κ + 1) ^ 8) ^ (tfheChalPkg b).e := mul_pow _ _ _
        _ = _ := by rw [← pow_mul]
    have he : (κ + 1) ^ (8 * (tfheChalPkg b).e) ≤ (κ + 1) ^ dq :=
      Nat.pow_le_pow_right (Nat.succ_pos κ) (by dsimp [dq]; omega)
    have h0 : 1 ≤ (κ + 1) ^ dq := Nat.one_le_pow _ _ (Nat.succ_pos κ)
    unfold tfheQTime tfheChalInnerTime tfheChalQueryLen
    have h1 : (tfheChalPkg b).c * (6 + tfheStateLen κ + 1) ^ (tfheChalPkg b).e ≤
        (tfheChalPkg b).c * (C0 + 10) ^ (tfheChalPkg b).e * (κ + 1) ^ dq := by
      calc _ ≤ (tfheChalPkg b).c * ((C0 + 10) ^ (tfheChalPkg b).e * (κ + 1) ^ (8 * (tfheChalPkg b).e)) :=
            Nat.mul_le_mul_left _ hpow
        _ = (tfheChalPkg b).c * (C0 + 10) ^ (tfheChalPkg b).e * (κ + 1) ^ (8 * (tfheChalPkg b).e) := by ring
        _ ≤ _ := Nat.mul_le_mul_left _ he
    have h2 : 2 * 6 + 2 ≤ 20 * (κ + 1) ^ dq := by omega
    have htot : Cq * (κ + 1) ^ dq = 20 * (κ + 1) ^ dq +
        (tfheChalPkg b).c * (C0 + 10) ^ (tfheChalPkg b).e * (κ + 1) ^ dq := by dsimp [Cq]; ring
    omega
  let Cld := 360 * 3 ^ K' * (Zconst + 4) * (4 * K' + 14 + Nat.size Zconst)
  have hld : ∀ κ, linDescFactor (tfheRoutines κ b) = Cld := fun κ => by
    unfold linDescFactor; rw [hZ_eq κ]
  have hfix : ∀ κ, fixFactor (tfheIndCPAPubLen κ) ≤ (C0 + 3) ^ 2 * (κ + 1) ^ 16 := fun κ => by
    unfold fixFactor
    have hp := (hP κ).1
    have hge : 1 ≤ (κ + 1) ^ 8 := Nat.one_le_pow _ _ (Nat.succ_pos κ)
    have h1 : tfheIndCPAPubLen κ + 2 ≤ (C0 + 3) * (κ + 1) ^ 8 := by nlinarith
    have h2 : Nat.size (tfheIndCPAPubLen κ + 2) + 1 ≤ (C0 + 3) * (κ + 1) ^ 8 := by
      have hsz := Nat.size_le.mpr (Nat.lt_two_pow_self (n := tfheIndCPAPubLen κ + 2))
      nlinarith
    calc (tfheIndCPAPubLen κ + 2) * (Nat.size (tfheIndCPAPubLen κ + 2) + 1)
        ≤ ((C0 + 3) * (κ + 1) ^ 8) * ((C0 + 3) * (κ + 1) ^ 8) := Nat.mul_le_mul h1 h2
      _ = (C0 + 3) ^ 2 * ((κ + 1) ^ 8 * (κ + 1) ^ 8) := by ring
      _ = (C0 + 3) ^ 2 * (κ + 1) ^ 16 := by rw [← pow_add]
  let dTot := max 16 dq
  refine ⟨10 * Cld * (C0 + 3) ^ 2 + Cq + 6 * C0 + 50, dTot, fun κ => ?_⟩
  unfold initFactor
  rw [hld κ]
  have hge1 : 1 ≤ (κ + 1) ^ dTot := Nat.one_le_pow _ _ (Nat.succ_pos κ)
  have h16 : (κ + 1) ^ 16 ≤ (κ + 1) ^ dTot := Nat.pow_le_pow_right (Nat.succ_pos κ) (le_max_left _ _)
  have hq : (κ + 1) ^ dq ≤ (κ + 1) ^ dTot := Nat.pow_le_pow_right (Nat.succ_pos κ) (le_max_right _ _)
  have hd : (κ + 1) ^ 8 ≤ (κ + 1) ^ dTot := Nat.pow_le_pow_right (Nat.succ_pos κ) (by omega)
  have ht1 : 10 * Cld * fixFactor (tfheIndCPAPubLen κ) ≤ 10 * Cld * (C0 + 3) ^ 2 * (κ + 1) ^ dTot := by
    calc 10 * Cld * fixFactor (tfheIndCPAPubLen κ)
        ≤ 10 * Cld * ((C0 + 3) ^ 2 * (κ + 1) ^ 16) := Nat.mul_le_mul_left _ (hfix κ)
      _ = 10 * Cld * (C0 + 3) ^ 2 * (κ + 1) ^ 16 := by ring
      _ ≤ _ := Nat.mul_le_mul_left _ h16
  have ht2 : tfheQTime b κ ≤ Cq * (κ + 1) ^ dTot := (hQbd κ).trans (Nat.mul_le_mul_left _ hq)
  have ht3 : 2 * tfheAnsLen κ + 4 * tfheStateLen κ ≤ 6 * C0 * (κ + 1) ^ dTot := by
    have ha := (hP κ).2.2.1; have hb := (hP κ).2.1
    calc 2 * tfheAnsLen κ + 4 * tfheStateLen κ ≤ 6 * C0 * (κ + 1) ^ 8 := by nlinarith
      _ ≤ 6 * C0 * (κ + 1) ^ dTot := Nat.mul_le_mul_left _ hd
  have ht4 : 4 * 2 + 17 + 21 ≤ 50 * (κ + 1) ^ dTot := by omega
  have hsum : (10 * Cld * (C0 + 3) ^ 2 + Cq + 6 * C0 + 50) * (κ + 1) ^ dTot =
      10 * Cld * (C0 + 3) ^ 2 * (κ + 1) ^ dTot + Cq * (κ + 1) ^ dTot +
      6 * C0 * (κ + 1) ^ dTot + 50 * (κ + 1) ^ dTot := by ring
  omega

private theorem poly_bound_tfhe_prep :
    ∃ Cp dp : ℕ, ∀ κ : ℕ,
      ((prependWordMachine (frame (encUnary κ)) (circTfheMaxLen κ)).andThenLin (prepMachine κ)).cost ≤
        Cp * (κ + 1) ^ dp := by
  obtain ⟨C0, hP⟩ := poly_bound_tfhe_params
  let D := (Machine.ofPTM prepPkg.ptm 0).descLen
  have hdesc : ∀ κ, (prepMachine κ).cost =
      prepPkg.c * (2 * κ + 1 + circTfheMaxLen κ + 1) ^ prepPkg.e + D := fun κ => by
    unfold prepMachine Machine.cost; rfl
  let Cstep := prepPkg.c * (C0 + 4) ^ prepPkg.e + D
  let dstep := 8 * prepPkg.e
  refine ⟨500000 * (100 + C0) * Cstep, 10 + dstep, fun κ => ?_⟩
  have hpre : (prependWordMachine (frame (encUnary κ)) (circTfheMaxLen κ)).cost ≤
      (100 + C0) * (κ + 1) ^ 10 := by
    have hc := cost_prependWordMachine_le (frame (encUnary κ)) (circTfheMaxLen κ)
    have hflen : (frame (encUnary κ)).length = 2 * κ + 1 := by
      rw [length_frame_word]; change 2 * (List.replicate κ true).length + 1 = 2 * κ + 1; simp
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
    have h1d : κ + 1 ≤ (κ + 1) ^ 10 := Nat.le_self_pow (by decide) (κ + 1)
    have h0d : 1 ≤ (κ + 1) ^ 10 := Nat.one_le_pow _ _ (Nat.succ_pos κ)
    have hMκ := (hP κ).2.2.2
    have h96 := Nat.mul_le_mul_left 96 h2d
    have hC0 := Nat.mul_le_mul_left C0 hd
    calc (prependWordMachine (frame (encUnary κ)) (circTfheMaxLen κ)).cost
        ≤ 96 * (κ + 1) ^ 2 + (2 * κ + 1 + C0 * (κ + 1) ^ 8 + 1) := by omega
      _ ≤ 96 * (κ + 1) ^ 10 + 4 * (κ + 1) ^ 10 + C0 * (κ + 1) ^ 10 := by omega
      _ = (100 + C0) * (κ + 1) ^ 10 := by ring
  have hp : (prepMachine κ).cost ≤ Cstep * (κ + 1) ^ dstep := by
    rw [hdesc κ]
    have hcs := (hP κ).2.2.2
    have hge : 1 ≤ (κ + 1) ^ 8 := Nat.one_le_pow _ _ (Nat.succ_pos κ)
    have h1d : κ + 1 ≤ (κ + 1) ^ 8 := Nat.le_self_pow (by decide) (κ + 1)
    have harg : 2 * κ + 1 + circTfheMaxLen κ + 1 ≤ (C0 + 4) * (κ + 1) ^ 8 := by nlinarith
    have hpow : (2 * κ + 1 + circTfheMaxLen κ + 1) ^ prepPkg.e ≤
        (C0 + 4) ^ prepPkg.e * (κ + 1) ^ dstep := by
      calc _ ≤ ((C0 + 4) * (κ + 1) ^ 8) ^ prepPkg.e := Nat.pow_le_pow_left harg _
        _ = (C0 + 4) ^ prepPkg.e * ((κ + 1) ^ 8) ^ prepPkg.e := mul_pow _ _ _
        _ = _ := by rw [← pow_mul]
    have h0 : 1 ≤ (κ + 1) ^ dstep := Nat.one_le_pow _ _ (Nat.succ_pos κ)
    calc prepPkg.c * (2 * κ + 1 + circTfheMaxLen κ + 1) ^ prepPkg.e + D
        ≤ prepPkg.c * ((C0 + 4) ^ prepPkg.e * (κ + 1) ^ dstep) + D :=
          Nat.add_le_add_right (Nat.mul_le_mul_left _ hpow) D
      _ ≤ prepPkg.c * (C0 + 4) ^ prepPkg.e * (κ + 1) ^ dstep + D * (κ + 1) ^ dstep := by
          rw [← mul_assoc]; exact Nat.add_le_add le_rfl (Nat.le_mul_of_pos_right D h0)
      _ = Cstep * (κ + 1) ^ dstep := by dsimp [Cstep]; ring
  calc ((prependWordMachine (frame (encUnary κ)) (circTfheMaxLen κ)).andThenLin (prepMachine κ)).cost
      ≤ 500000 * (prependWordMachine (frame (encUnary κ)) (circTfheMaxLen κ)).cost * (prepMachine κ).cost :=
        Machine.cost_andThenLin_le_mul _ _
    _ ≤ 500000 * ((100 + C0) * (κ + 1) ^ 10) * (Cstep * (κ + 1) ^ dstep) :=
        Nat.mul_le_mul (Nat.mul_le_mul_left 500000 hpre) hp
    _ = 500000 * (100 + C0) * Cstep * ((κ + 1) ^ 10 * (κ + 1) ^ dstep) := by ring
    _ = 500000 * (100 + C0) * Cstep * (κ + 1) ^ (10 + dstep) := by rw [← pow_add]

theorem tfheDist_cost_eventually_le (b : Bool) :
    ∀ᶠ κ : ℕ in atTop, ∀ A : Machine 2,
      (tfheDist κ b A).cost ≤ 2 ^ (4 * κ) * A.cost := by
  obtain ⟨C0, hP⟩ := poly_bound_tfhe_params
  obtain ⟨Ci, di, hInit⟩ := poly_bound_tfhe_initFactor b
  obtain ⟨Cp, dp, hPrep⟩ := poly_bound_tfhe_prep
  have hpb_top : Tendsto tfhePairBound atTop atTop :=
    tendsto_atTop_mono (fun κ => show κ ≤ tfhePairBound κ by
      unfold tfhePairBound; have := Nat.lt_two_pow_self (n := κ); omega) tendsto_id
  have hout_ev := hpb_top.eventually outputMachine_cost_eventually_le
  have hst_ev := eventually_poly_le_two_pow 8 (2 * C0 + 2)
  have hpol_ev := eventually_poly_le_two_pow (dp + di) (500000 * 500000 * 8 * Cp * Ci)
  filter_upwards [hout_ev, hst_ev, hpol_ev] with κ hout hst hpol A
  have hpb_le : tfhePairBound κ ≤ 2 * 2 ^ κ := by
    unfold tfhePairBound
    have hs := (hP κ).2.1
    have hge : 1 ≤ (κ + 1) ^ 8 := Nat.one_le_pow _ _ (Nat.succ_pos κ)
    have h2 : 2 + 2 * tfheStateLen κ ≤ (2 * C0 + 2) * (κ + 1) ^ 8 := by nlinarith
    omega
  have hout_le : (outputMachine (tfhePairBound κ)).cost ≤ 8 * (2 ^ κ) ^ 3 := by
    calc (outputMachine (tfhePairBound κ)).cost
        ≤ (tfhePairBound κ) ^ 3 := hout
      _ ≤ (2 * 2 ^ κ) ^ 3 := Nat.pow_le_pow_left hpb_le 3
      _ = 8 * (2 ^ κ) ^ 3 := by ring
  have htail_le :
      (tfheTail κ b A).cost ≤ 500000 * (Ci * (κ + 1) ^ di) * (8 * (2 ^ κ) ^ 3) * A.cost := by
    unfold tfheTail
    have hc1 := Machine.cost_andThenLin_le_mul
      (inlineOracleClip A (tfheRoutines κ b) (tfheIndCPAPubLen κ) (tfheStateLen κ) (tfheQTime b κ) (tfheAnsLen κ))
      (outputMachine (tfhePairBound κ))
    have hc2 := cost_inlineOracleClip_le A (tfheRoutines κ b) (tfheIndCPAPubLen κ) (tfheStateLen κ)
      (tfheQTime b κ) (tfheAnsLen κ)
    have hI := hInit κ
    calc _ ≤ 500000 * (inlineOracleClip A (tfheRoutines κ b) (tfheIndCPAPubLen κ) (tfheStateLen κ)
            (tfheQTime b κ) (tfheAnsLen κ)).cost * (outputMachine (tfhePairBound κ)).cost := hc1
      _ ≤ 500000 * (initFactor (tfheRoutines κ b) (tfheQTime b κ) (tfheAnsLen κ)
              (tfheIndCPAPubLen κ) (tfheStateLen κ) * A.cost) * (8 * (2 ^ κ) ^ 3) :=
            Nat.mul_le_mul (Nat.mul_le_mul_left 500000 hc2) hout_le
      _ ≤ 500000 * ((Ci * (κ + 1) ^ di) * A.cost) * (8 * (2 ^ κ) ^ 3) :=
            Nat.mul_le_mul_right _ (Nat.mul_le_mul_left 500000 (Nat.mul_le_mul_right _ hI))
      _ = 500000 * (Ci * (κ + 1) ^ di) * (8 * (2 ^ κ) ^ 3) * A.cost := by ring
  have h4k : 2 ^ κ * (2 ^ κ) ^ 3 = 2 ^ (4 * κ) := by
    rw [← pow_mul, ← pow_add]; congr 1; ring
  unfold tfheDist
  calc _ ≤ 500000 * ((prependWordMachine (frame (encUnary κ)) (circTfheMaxLen κ)).andThenLin
          (prepMachine κ)).cost * (tfheTail κ b A).cost :=
          Machine.cost_andThenLin_le_mul _ _
    _ ≤ 500000 * (Cp * (κ + 1) ^ dp) * (500000 * (Ci * (κ + 1) ^ di) * (8 * (2 ^ κ) ^ 3) * A.cost) :=
          Nat.mul_le_mul (Nat.mul_le_mul_left 500000 (hPrep κ)) htail_le
    _ = (500000 * 500000 * 8 * Cp * Ci * ((κ + 1) ^ dp * (κ + 1) ^ di)) * (2 ^ κ) ^ 3 * A.cost := by ring
    _ = (500000 * 500000 * 8 * Cp * Ci * (κ + 1) ^ (dp + di)) * (2 ^ κ) ^ 3 * A.cost := by rw [← pow_add]
    _ ≤ 2 ^ κ * (2 ^ κ) ^ 3 * A.cost := Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ hpol)
    _ = 2 ^ (4 * κ) * A.cost := by rw [h4k]

/-! ## 6. Main IND-CPA security theorem -/

private theorem sq_three_add (a b c : ℝ) : (a + b + c) ^ 2 ≤ 3 * (a ^ 2 + b ^ 2 + c ^ 2) := by
  nlinarith [sq_nonneg (a - b), sq_nonneg (a - c), sq_nonneg (b - c)]

/-- **Exponential IND-CPA security of public-key bootstrapped CGGI TFHE** (`growth(2 ^ κ)`)
from `GeneralCircularRLWE.Game (tfheCircParams κ)` (`growth(2 ^ (32 * κ))`) + Leftover Hash Lemma. -/
theorem tfhe_indcpa
    (hCirc : Hard (fun κ => (GeneralCircularRLWE.Game (tfheCircParams κ)).problem)
      { c := 32, d := 1, e := 0, c_pos := by decide, growing := Or.inl (by decide) })
    (I : ℕ → OracleImpl Oracle.none.ops) :
    DecisionHard (1 + Oracle.none.ops + 1)
      (fun κ => Ext.advCost Oracle.none κ)
      (fun κ => tfheIndCPAProg κ)
      (fun κ => bits (unary κ))
      (fun κ => Ext.of Oracle.none (I κ))
      { c := 1, d := 1, e := 0, c_pos := by decide, growing := Or.inl (by decide) } := by
  intro ε hε
  have hCirc31 := hCirc 1 zero_lt_one
  have hCostT := tfheDist_cost_eventually_le true
  have hCostF := tfheDist_cost_eventually_le false
  filter_upwards [hCirc31, hCostT, hCostF, eventually_ge_atTop (4 : ℕ)]
    with κ hC hcT hcF hκ4 A
  have hcostWith : A.costWith (Ext.advCost (ops := 1 + Oracle.none.ops + 1) Oracle.none κ) = A.cost := by
    have h0 : Ext.advCost (ops := 1 + Oracle.none.ops + 1) Oracle.none κ = (fun _ => 0) := by
      funext q; simp [Ext.advCost, Oracle.none]
    rw [h0, Machine.costWith_zero]
  rw [hcostWith]
  let gTarget : Growth :=
    { c := 1, d := 1, e := 0, c_pos := by decide, growing := Or.inl (by decide) }
  have ht_le : gTarget.bound (-ε) κ ≤ (2 : ℝ) ^ κ := by
    unfold gTarget Growth.bound Growth.scale
    simp only [Rat.cast_one, Rat.cast_zero, Real.rpow_one, Real.rpow_zero, mul_one]
    rw [← Real.rpow_natCast]
    apply Real.rpow_le_rpow_of_exponent_le (by norm_num)
    have hκ0 : (0 : ℝ) ≤ (κ : ℝ) := Nat.cast_nonneg κ
    nlinarith
  have hgain_nonneg : 0 ≤ advGain (tfheIndCPAProg κ) (bits (unary κ)) (Ext.of Oracle.none (I κ)) A := by
    unfold advGain; split_ifs <;> [exact sq_nonneg _; exact le_rfl]
  have hgain_le_one : advGain (tfheIndCPAProg κ) (bits (unary κ)) (Ext.of Oracle.none (I κ)) A ≤ 1 := by
    unfold advGain
    split_ifs with hadm
    · unfold advantage
      have hp1 : 0 ≤ Prog.guessProb (tfheIndCPAProg κ) (bits (unary κ)) A true (Ext.of Oracle.none (I κ)) := by
        unfold Prog.guessProb prob; exact ENNReal.toReal_nonneg
      have hp2 : 0 ≤ Prog.guessProb (tfheIndCPAProg κ) (bits (unary κ)) A false (Ext.of Oracle.none (I κ)) := by
        unfold Prog.guessProb prob; exact ENNReal.toReal_nonneg
      have hprob_le_one : ∀ {β : Type} (μ : PMF β) (E : β → Bool), prob μ E ≤ 1 := fun μ E => by
        unfold prob
        have h1 : μ.toOuterMeasure {x | E x = true} ≤ 1 := by
          rw [PMF.toOuterMeasure_apply]
          calc ∑' a, Set.indicator {x | E x = true} μ a ≤ ∑' a, μ a :=
                ENNReal.tsum_le_tsum fun a => Set.indicator_le_self _ _ a
            _ = 1 := μ.tsum_coe
        exact (ENNReal.toReal_le_toReal (ne_top_of_le_ne_top ENNReal.one_ne_top h1) ENNReal.one_ne_top).mpr h1 |>.trans_eq ENNReal.toReal_one
      have hu1 : Prog.guessProb (tfheIndCPAProg κ) (bits (unary κ)) A true (Ext.of Oracle.none (I κ)) ≤ 1 :=
        hprob_le_one ((tfheIndCPAProg κ true).run (bits (unary κ)) A (Ext.of Oracle.none (I κ))) (Result.guess true)
      have hu2 : Prog.guessProb (tfheIndCPAProg κ) (bits (unary κ)) A false (Ext.of Oracle.none (I κ)) ≤ 1 :=
        hprob_le_one ((tfheIndCPAProg κ false).run (bits (unary κ)) A (Ext.of Oracle.none (I κ))) (Result.guess false)
      nlinarith
    · norm_num
  by_cases hA_big : 2 ^ κ < A.cost
  · calc _ ≤ (2 : ℝ) ^ κ * 1 := mul_le_mul ht_le hgain_le_one hgain_nonneg (by positivity)
      _ = ((2 ^ κ : ℕ) : ℝ) := by simp
      _ ≤ (A.cost : ℝ) := by exact_mod_cast le_of_lt hA_big
  · have hA_le : A.cost ≤ 2 ^ κ := Nat.le_of_not_lt hA_big
    have hT : A.time ≤ 2 ^ κ := (Nat.le_add_right A.time A.descLen).trans hA_le
    let g32 : Growth :=
      { c := 32, d := 1, e := 0, c_pos := by decide, growing := Or.inl (by decide) }
    have h31 : g32.bound (-1) κ = (2 : ℝ) ^ (31 * κ) := by
      unfold g32 Growth.bound Growth.scale
      simp only [Rat.cast_ofNat, Rat.cast_one, Rat.cast_zero, Real.rpow_one, Real.rpow_zero, mul_one]
      rw [show ((32 : ℝ) + -1) * (κ : ℝ) = ((31 * κ : ℕ) : ℝ) by push_cast; ring, Real.rpow_natCast]
    have hC_T := hC (tfheDist κ true A)
    have hC_F := hC (tfheDist κ false A)
    rw [h31] at hC_T hC_F
    have hgC_T : ((GeneralCircularRLWE.Game (tfheCircParams κ)).problem).gain (tfheDist κ true A) =
        (tfheH0 κ true A - tfheH1 κ true A) ^ 2 := by
      change ((tfheDist κ true A).acceptProb (GeneralCircularRLWE.realLaw (tfheCircParams κ)) -
        (tfheDist κ true A).acceptProb (GeneralCircularRLWE.idealLaw (tfheCircParams κ))) ^ 2 = _
      rw [acceptProb_tfheDist_real κ true A hT, acceptProb_tfheDist_ideal κ true A hT]
    have hgC_F : ((GeneralCircularRLWE.Game (tfheCircParams κ)).problem).gain (tfheDist κ false A) =
        (tfheH0 κ false A - tfheH1 κ false A) ^ 2 := by
      change ((tfheDist κ false A).acceptProb (GeneralCircularRLWE.realLaw (tfheCircParams κ)) -
        (tfheDist κ false A).acceptProb (GeneralCircularRLWE.idealLaw (tfheCircParams κ))) ^ 2 = _
      rw [acceptProb_tfheDist_real κ false A hT, acceptProb_tfheDist_ideal κ false A hT]
    rw [hgC_T] at hC_T; rw [hgC_F] at hC_F
    set δLHL := (tfheH1 κ true A - tfheH2 κ true A) + (tfheH2 κ false A - tfheH1 κ false A)
    have hδLHL_abs : |δLHL| ≤ (1 : ℝ) / (2 : ℝ) ^ (κ + 1) := by
      have h1 := abs_tfheH1_sub_H2_le κ true A
      have h2 := abs_tfheH1_sub_H2_le κ false A
      rw [abs_sub_comm] at h2
      calc |δLHL| ≤ |tfheH1 κ true A - tfheH2 κ true A| + |tfheH2 κ false A - tfheH1 κ false A| :=
            abs_add_le _ _
        _ ≤ (1 : ℝ) / (2 : ℝ) ^ (κ + 2) + (1 : ℝ) / (2 : ℝ) ^ (κ + 2) := add_le_add h1 h2
        _ = (1 : ℝ) / (2 : ℝ) ^ (κ + 1) := by rw [pow_succ]; ring
    have hδLHL_sq : δLHL ^ 2 ≤ (1 : ℝ) / (4 * ((2 : ℝ) ^ κ) ^ 2) := by
      have hsq : δLHL ^ 2 ≤ ((1 : ℝ) / (2 : ℝ) ^ (κ + 1)) ^ 2 := by
        rw [← sq_abs]
        exact pow_le_pow_left₀ (abs_nonneg _) hδLHL_abs 2
      refine hsq.trans (le_of_eq ?_)
      rw [pow_succ]; ring
    have hgain_le_sum : advGain (tfheIndCPAProg κ) (bits (unary κ)) (Ext.of Oracle.none (I κ)) A ≤
        3 * ((tfheH0 κ true A - tfheH1 κ true A) ^ 2 + (tfheH0 κ false A - tfheH1 κ false A) ^ 2 +
          (1 : ℝ) / (4 * ((2 : ℝ) ^ κ) ^ 2)) := by
      unfold advGain
      split_ifs
      · have hAdv_eq : advantage (tfheIndCPAProg κ) (bits (unary κ)) A (Ext.of Oracle.none (I κ)) =
            (tfheH0 κ true A - tfheH1 κ true A) + (tfheH1 κ false A - tfheH0 κ false A) + δLHL := by
          unfold advantage
          have hgT : Prog.guessProb (tfheIndCPAProg κ) (bits (unary κ)) A true (Ext.of Oracle.none (I κ)) =
              tfheH0 κ true A := tfheIndCPA_guessProb κ true A (I κ)
          have hgF : Prog.guessProb (tfheIndCPAProg κ) (bits (unary κ)) A false (Ext.of Oracle.none (I κ)) =
              tfheH0 κ false A := tfheIndCPA_guessProb κ false A (I κ)
          rw [hgT, hgF]
          have h2 := tfheH2_eq κ A
          dsimp only [δLHL]; linarith
        rw [hAdv_eq]
        have hsq := sq_three_add (tfheH0 κ true A - tfheH1 κ true A) (tfheH1 κ false A - tfheH0 κ false A) δLHL
        have hb : (tfheH1 κ false A - tfheH0 κ false A) ^ 2 = (tfheH0 κ false A - tfheH1 κ false A) ^ 2 := by ring
        linarith
      · positivity
    have hcost_sum :
        ((tfheDist κ true A).cost : ℝ) + ((tfheDist κ false A).cost : ℝ) ≤
        2 * (2 : ℝ) ^ (4 * κ) * (A.cost : ℝ) := by
      have h1 : ((tfheDist κ true A).cost : ℝ) ≤ (2 : ℝ) ^ (4 * κ) * (A.cost : ℝ) := by
        exact_mod_cast hcT A
      have h2 : ((tfheDist κ false A).cost : ℝ) ≤ (2 : ℝ) ^ (4 * κ) * (A.cost : ℝ) := by
        exact_mod_cast hcF A
      linarith
    have hpos31 : (0 : ℝ) < (2 : ℝ) ^ (31 * κ) := by positivity
    have hposK : (0 : ℝ) < (2 : ℝ) ^ κ := by positivity
    have hcomp_part :
        3 * (2 : ℝ) ^ κ * ((tfheH0 κ true A - tfheH1 κ true A) ^ 2 +
          (tfheH0 κ false A - tfheH1 κ false A) ^ 2) ≤ (A.cost : ℝ) / 2 := by
      have h12 : 12 * (2 : ℝ) ^ (4 * κ) * (2 : ℝ) ^ κ ≤ (2 : ℝ) ^ (31 * κ) := by
        have h16 : (12 : ℝ) ≤ (2 : ℝ) ^ (4 : ℕ) := by norm_num
        calc 12 * (2 : ℝ) ^ (4 * κ) * (2 : ℝ) ^ κ
            ≤ (2 : ℝ) ^ (4 : ℕ) * (2 : ℝ) ^ (4 * κ) * (2 : ℝ) ^ κ := by gcongr
          _ = (2 : ℝ) ^ (4 + 4 * κ + κ) := by rw [← pow_add, ← pow_add]
          _ ≤ (2 : ℝ) ^ (31 * κ) := pow_le_pow_right₀ (by norm_num) (by omega)
      have hstep : (2 : ℝ) ^ (31 * κ) *
          (6 * (2 : ℝ) ^ κ * ((tfheH0 κ true A - tfheH1 κ true A) ^ 2 +
            (tfheH0 κ false A - tfheH1 κ false A) ^ 2)) ≤ (2 : ℝ) ^ (31 * κ) * (A.cost : ℝ) := by
        calc _ = 6 * (2 : ℝ) ^ κ *
              ((2 : ℝ) ^ (31 * κ) * (tfheH0 κ true A - tfheH1 κ true A) ^ 2 +
               (2 : ℝ) ^ (31 * κ) * (tfheH0 κ false A - tfheH1 κ false A) ^ 2) := by ring
          _ ≤ 6 * (2 : ℝ) ^ κ * (((tfheDist κ true A).cost : ℝ) + ((tfheDist κ false A).cost : ℝ)) := by
              nlinarith
          _ ≤ 6 * (2 : ℝ) ^ κ * (2 * (2 : ℝ) ^ (4 * κ) * (A.cost : ℝ)) := by nlinarith
          _ = (12 * (2 : ℝ) ^ (4 * κ) * (2 : ℝ) ^ κ) * (A.cost : ℝ) := by ring
          _ ≤ (2 : ℝ) ^ (31 * κ) * (A.cost : ℝ) := mul_le_mul_of_nonneg_right h12 (Nat.cast_nonneg _)
      have hle := le_of_mul_le_mul_left hstep hpos31
      linarith
    have hstat_part :
        3 * (2 : ℝ) ^ κ * ((1 : ℝ) / (4 * ((2 : ℝ) ^ κ) ^ 2)) ≤ (A.cost : ℝ) / 2 := by
      have hAcost : (1 : ℝ) ≤ (A.cost : ℝ) := by exact_mod_cast Machine.one_le_cost A
      have h2k : (2 : ℝ) ≤ (2 : ℝ) ^ κ := by
        calc (2 : ℝ) = (2 : ℝ) ^ (1 : ℕ) := by norm_num
          _ ≤ (2 : ℝ) ^ κ := pow_le_pow_right₀ (by norm_num) (by omega)
      have hsimp : 3 * (2 : ℝ) ^ κ * ((1 : ℝ) / (4 * ((2 : ℝ) ^ κ) ^ 2)) = 3 / (4 * (2 : ℝ) ^ κ) := by
        field_simp [hposK.ne']
      rw [hsimp]
      have hdiv : 3 / (4 * (2 : ℝ) ^ κ) ≤ 1 / 2 := by
        rw [div_le_div_iff₀ (by positivity) (by norm_num)]
        linarith
      linarith
    have hstep3 : (2 : ℝ) ^ κ *
        advGain (tfheIndCPAProg κ) (bits (unary κ)) (Ext.of Oracle.none (I κ)) A ≤ (A.cost : ℝ) := by
      calc (2 : ℝ) ^ κ * advGain (tfheIndCPAProg κ) (bits (unary κ)) (Ext.of Oracle.none (I κ)) A
          ≤ (2 : ℝ) ^ κ * (3 * ((tfheH0 κ true A - tfheH1 κ true A) ^ 2 +
              (tfheH0 κ false A - tfheH1 κ false A) ^ 2 + (1 : ℝ) / (4 * ((2 : ℝ) ^ κ) ^ 2))) :=
            mul_le_mul_of_nonneg_left hgain_le_sum hposK.le
        _ = 3 * (2 : ℝ) ^ κ * ((tfheH0 κ true A - tfheH1 κ true A) ^ 2 +
              (tfheH0 κ false A - tfheH1 κ false A) ^ 2) +
            3 * (2 : ℝ) ^ κ * ((1 : ℝ) / (4 * ((2 : ℝ) ^ κ) ^ 2)) := by ring
        _ ≤ (A.cost : ℝ) / 2 + (A.cost : ℝ) / 2 := add_le_add hcomp_part hstat_part
        _ = (A.cost : ℝ) := by ring
    exact (mul_le_mul_of_nonneg_right ht_le hgain_nonneg).trans hstep3

end Tfhe
