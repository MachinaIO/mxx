import MxxImplFHETfhe.Correct
import MxxImplFHETfhe.SecurityLaws
import MxxImplFHETfhe.SecurityCommon

/-!
# Standard-Model IND-CPA Security of Bootstrapped CGGI TFHE (`MxxImplFHETfhe.Security`)

Proves `SecretKeyFHE.IndCPASecure` at `qEnc = tfheEncQueries` (`κ`) and `growth(2 ^ κ)` for
`tfheImpl` from the single standard-model assumption registered in `MxxFHEPrimitive.TfheFHE`:

- `CircTFHE`: `GeneralCircularRLWE.Game (tfheCircParams κ)` at `growth(2 ^ (32 * κ))`.

The reduction has zero statistical loss across one hybrid:
- **Hybrid 0** (real IND-CPA): `(evk, bases[0..κ]) ← extractTfhe (GeneralCircularRLWE.pairSampleLaw ...)`.
- **Hybrid 1** (`CircTFHE` ideal): `(evk, bases[0..κ]) ← Uniform` (`Adv = 0` identically,
  because `bases[κ]` is an independent uniform LWE mask shifted once by `maskCT`).

The distinguisher `tfheDist κ b A` composes `prependWordMachine`, a deterministic
`PolyDetMachine` preprocessor unpacking `GeneralCircularRLWE.encodePair`, `LatticeIR.inlineOracleClip`
with query-length-guarded routines (`EncO` at `qMax = 1`, `Challenge` at `qMax = 6`), and
`SigabaNeo.Inline.outputMachine`, paying total cost `≤ 2 ^ (4 * κ) * A.cost` eventually.
-/

namespace MxxImplFHETfhe

open MxxFHEPrimitive SigabaNeo SigabaNeo.DSL SigabaNeo.Lattices SigabaNeo.Inline
open LatticeIR Cslib Cslib.Probability Turing MultiTapeMachine MultiTapeTM
open Filter Topology

private theorem neZero_pow2 (k : ℕ) : NeZero (2 ^ k) := ⟨by positivity⟩
local instance (κ : ℕ) : NeZero (tfheQ κ) := neZero_pow2 (tfheW κ)

/-! ## 1. Generic `lawA` helpers & work-tape padding -/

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

/-- Pad a deterministic `(m₁ + 3)`-tape TM with unused idle work tapes to `(m₂ + 3)` tapes. -/
noncomputable def padWorkTapes {m₁ m₂ : ℕ} (h : m₁ ≤ m₂) {S : Type} (tm : MultiTapeTM (m₁ + 3) Bool S) :
    MultiTapeTM (m₂ + 3) Bool S :=
  MultiTapeTM.ofTr tm.q₀ fun q inp work =>
    let ⟨im, wact, out, nx⟩ := tm.tr q inp (fun j => work ⟨j.val, by omega⟩)
    ⟨im,
     fun j => if hj : j.val < m₁ + 3 then wact ⟨j.val, hj⟩ else (none, 0),
     out, nx⟩

private theorem padWorkTapes_runFrom {m₁ m₂ : ℕ} (h : m₁ ≤ m₂) {S : Type}
    (tm : MultiTapeTM (m₁ + 3) Bool S) (n : ℕ) (c : Cfg (m₁ + 3) Bool S []) :
    let liftCfg (c : Cfg (m₁ + 3) Bool S []) : Cfg (m₂ + 3) Bool S [] :=
      ⟨c.state, c.inputPos,
       fun j => if hj : j.val < m₁ + 3 then c.workTapes ⟨j.val, hj⟩ else tapeOfList [],
       fun j => if hj : j.val < m₁ + 3 then c.workTapePos ⟨j.val, hj⟩ else 0,
       c.output⟩
    (padWorkTapes h tm).runFrom (liftCfg c) n = liftCfg (tm.runFrom c n) := by
  intro liftCfg
  induction n generalizing c with
  | zero => rfl
  | succ n ih =>
    rw [show n + 1 = 1 + n by omega, MultiTapeTM.runFrom_add, MultiTapeTM.runFrom_add]
    have h1 : (padWorkTapes h tm).runFrom (liftCfg c) 1 = liftCfg (tm.runFrom c 1) := by
      cases hc : c.state with
      | none =>
        have h1a : (padWorkTapes h tm).runFrom (liftCfg c) 1 = liftCfg c := by
          have := MultiTapeTM.runFrom_eq_of_halt (padWorkTapes h tm) (liftCfg c) (Nat.zero_le 1)
            (by simpa [MultiTapeTM.runFrom] using hc)
          simpa [MultiTapeTM.runFrom] using this
        have h1b : tm.runFrom c 1 = c := by
          have := MultiTapeTM.runFrom_eq_of_halt tm c (Nat.zero_le 1)
            (by simpa [MultiTapeTM.runFrom] using hc)
          simpa [MultiTapeTM.runFrom] using this
        rw [h1a, h1b]
      | some q =>
        simp only [MultiTapeTM.runFrom, Function.iterate_one]
        rw [MultiTapeTM.step_of_state hc, MultiTapeTM.step_of_state (show (liftCfg c).state = some q from hc)]
        have hws : (fun j : Fin (m₁ + 3) => (liftCfg c).workTapeSymbols ⟨j.val, by omega⟩) =
            c.workTapeSymbols := by
          funext j
          simp only [Cfg.workTapeSymbols, liftCfg, j.isLt, ↓reduceDIte, Fin.eta]
        have hinp : (liftCfg c).inputSymbol = c.inputSymbol := rfl
        simp only [padWorkTapes, MultiTapeTM.tr_ofTr, hinp, hws, Turing.Action.apply]
        refine Cfg.ext rfl rfl ?_ ?_ rfl
        · funext j
          dsimp only [liftCfg]
          by_cases hj : j.val < m₁ + 3 <;> simp only [hj, ↓reduceDIte]
        · funext j
          dsimp only [liftCfg]
          by_cases hj : j.val < m₁ + 3 <;> simp only [hj, ↓reduceDIte]; rfl
    rw [h1, ih]

private theorem padWorkTapes_runs {m₁ m₂ : ℕ} (h : m₁ ≤ m₂) {S : Type} [Fintype S] [DecidableEq S]
    (tm : MultiTapeTM (m₁ + 3) Bool S) (T : ℕ) (q ans st st' : List Bool)
    (hrun : (routineOfDetTM tm T).Runs (layout (m := m₁) q [] st)
      (PMF.pure (layout (m := m₁) q ans st'))) :
    (routineOfDetTM (padWorkTapes h tm) T).Runs (layout (m := m₂) q [] st)
      (PMF.pure (layout (m := m₂) q ans st')) := by
  have hlaw : ∀ {k : ℕ} {S' : Type} [Fintype S'] [DecidableEq S'] (M : MultiTapeTM k Bool S')
      (t : ℕ) (ws : Fin k → List Bool),
      (routineOfDetTM M t).law (routineOfDetTM M t).time ((routineOfDetTM M t).startCfg ws) =
        PMF.pure (⟨M.runFrom (wordsCfg [] (some M.q₀) ws []) t, fun o => o.elim⟩, ()) := by
    intro k S' _ _ M t ws
    unfold Routine.law routineOfDetTM Routine.startCfg ProbOracleComp.runWith OracleComp.runWith
      MultiTapePTM.runOracleConfigFrom
    have hstep := MultiTapePTM.run_interpret_runConfigFrom_ofDeterministic (Oracle := Empty) M
      (ProbOracleComp.sample (ProbComp.uniform Bool))
      (fun (o : Empty) (w : List Bool) =>
        (ProbOracleComp.query (o, w) :
          ProbOracleComp (fun _ : Empty × List Bool => List Bool) (List Bool)))
      (OracleComp.sumHandler (fun n => StateT.lift (ProbComp.unifOracle n))
        (fun e : Empty × List Bool => e.1.elim))
      (Probability.PMF.uniformOfFintype Bool)
      (fun st => by
        change ProbOracleComp.runWith (fun e : Empty × List Bool => e.1.elim)
          (ProbOracleComp.sample (ProbComp.uniform Bool)) st = _
        rw [ProbOracleComp.runWith_sample, ProbComp.eval_uniform])
      t ((routineOfDetTM M t).startCfg ws) ()
    exact hstep.trans (congrArg PMF.pure (Prod.ext (Config.ext rfl (funext fun o => o.elim)) rfl))
  rw [Routine.Runs, hlaw] at hrun ⊢
  obtain ⟨hhalt, hwords⟩ := hrun
  have hf_sup := hhalt _ ((PMF.mem_support_pure_iff _ _).mpr rfl)
  simp only [PMF.pure_map] at hwords
  have hwt : (tm.runFrom (wordsCfg [] (some tm.q₀) (layout (m := m₁) q [] st) []) T).workTapes =
      fun j => tapeOfList (layout (m := m₁) q ans st' j) :=
    (PMF.mem_support_pure_iff _ _).mp (by rw [← hwords]; simp)
  have hinit : wordsCfg [] (some (padWorkTapes h tm).q₀) (layout (m := m₂) q [] st) [] =
      ⟨(wordsCfg [] (some tm.q₀) (layout (m := m₁) q [] st) []).state,
       (wordsCfg [] (some tm.q₀) (layout (m := m₁) q [] st) []).inputPos,
       fun j => if hj : j.val < m₁ + 3 then (wordsCfg [] (some tm.q₀) (layout (m := m₁) q [] st) []).workTapes ⟨j.val, hj⟩ else tapeOfList [],
       fun j => if hj : j.val < m₁ + 3 then (wordsCfg [] (some tm.q₀) (layout (m := m₁) q [] st) []).workTapePos ⟨j.val, hj⟩ else 0,
       (wordsCfg [] (some tm.q₀) (layout (m := m₁) q [] st) []).output⟩ := by
    refine Cfg.ext rfl rfl ?_ ?_ rfl
    · funext j
      simp only [wordsCfg]
      by_cases hj : j.val < m₁ + 3
      · simp only [hj, ↓reduceDIte]
        congr 1
      · simp only [hj, ↓reduceDIte]
        have hgt : j.val ≠ 0 ∧ j.val ≠ 1 ∧ j.val ≠ 2 := by omega
        have hlay : layout (m := m₂) q [] st j = [] := by
          unfold layout; simp [hgt.1, hgt.2.1, hgt.2.2]
        rw [hlay]
    · funext j; simp [wordsCfg]
  have hstep := padWorkTapes_runFrom h tm T (wordsCfg [] (some tm.q₀) (layout (m := m₁) q [] st) [])
  dsimp only at hstep
  rw [← hinit] at hstep
  rw [hstep]
  refine ⟨fun f hf => ?_, ?_⟩
  · rw [PMF.mem_support_pure_iff] at hf; subst hf
    refine ⟨hf_sup.1, fun j => ?_⟩
    dsimp only
    by_cases hj : j.val < m₁ + 3
    · simp only [hj, ↓reduceDIte]; exact hf_sup.2 ⟨j.val, hj⟩
    · simp only [hj, ↓reduceDIte]
  · simp only [PMF.pure_map]
    congr 1
    funext j
    by_cases hj : j.val < m₁ + 3
    · simp only [hj, ↓reduceDIte]
      have hw := congrFun hwt ⟨j.val, hj⟩
      rw [hw]
      congr 1
    · simp only [hj, ↓reduceDIte]
      have hgt : j.val ≠ 0 ∧ j.val ≠ 1 ∧ j.val ≠ 2 := by omega
      have hlay : layout (m := m₂) q ans st' j = [] := by
        unfold layout; simp [hgt.1, hgt.2.1, hgt.2.2]
      rw [hlay]

/-! ## 2. TFHE IND-CPA game reduction to deterministic session oracle (`ops = 3`) -/

/-- Session state held by the inlined TFHE IND-CPA oracle handlers. -/
structure TfheSession (κ : ℕ) where
  evk      : TfheEvk κ
  encCount : ℕ
  spent    : Bool
  bases    : Fin (tfheEncQueries κ + 1) → TfheCT κ

/-- Public input bitstring given to the TFHE IND-CPA adversary (`[unary κ, evk]`). -/
def tfhePub (κ : ℕ) (evk : TfheEvk κ) : Bits :=
  encodeTuple [bits (unary κ), bits evk]

/-- Live TFHE IND-CPA oracle parameterized by mask law `D : PMF (TfheCT κ)`,
tracking `(encCount, spent, violated)` identically to `SecretKeyFHE.IndCPA`. -/
noncomputable def tfheLiveOracle (κ : ℕ) (D : PMF (TfheCT κ)) (b : Bool)
    (q : Fin 3 × Bits) : StateT (ℕ × Bool × Bool) PMF Bits := fun st =>
  let encCount := st.1
  let spent := st.2.1
  let viol := st.2.2
  if q.1.val = 1 then
    match fromBits (α := Bool) q.2 with
    | some μ =>
      D.map fun base =>
        (bits (maskCT κ base μ), (encCount + 1, spent, viol || decide (tfheEncQueries κ ≤ encCount)))
    | none => PMF.pure ([], st)
  else if q.1.val = 2 then
    match fromBits (α := Bool × Bool) q.2 with
    | some (μ₀, μ₁) =>
      if !spent then
        D.map fun base =>
          (bits (maskCT κ base (if b then μ₁ else μ₀)), (encCount, true, viol))
      else PMF.pure ([], st)
    | none => PMF.pure ([], st)
  else PMF.pure ([], st)

/-- Deterministic TFHE IND-CPA oracle using pre-sampled `s.bases[0..κ]`. -/
noncomputable def tfheDetOracle (κ : ℕ) (b : Bool)
    (q : Fin 3 × Bits) : StateT (TfheSession κ) PMF Bits := fun s =>
  if q.1.val = 1 then
    match fromBits (α := Bool) q.2 with
    | some μ =>
      if h : s.encCount < tfheEncQueries κ then
        PMF.pure (bits (maskCT κ (s.bases ⟨s.encCount, by omega⟩) μ),
          { s with encCount := s.encCount + 1 })
      else PMF.pure ([], s)
    | none => PMF.pure ([], s)
  else if q.1.val = 2 then
    match fromBits (α := Bool × Bool) q.2 with
    | some (μ₀, μ₁) =>
      if !s.spent then
        PMF.pure (bits (maskCT κ (s.bases ⟨tfheEncQueries κ, Nat.lt_succ_self _⟩) (if b then μ₁ else μ₀)),
          { s with spent := true })
      else PMF.pure ([], s)
    | none => PMF.pure ([], s)
  else PMF.pure ([], s)

/-- Semi-live oracle for Hybrid 1: `EncO` reads `s.bases`, `Challenge` draws live from `D`. -/
noncomputable def tfheChalLiveOracle (κ : ℕ) (D : PMF (TfheCT κ)) (b : Bool)
    (q : Fin 3 × Bits) : StateT (TfheSession κ) PMF Bits := fun s =>
  if q.1.val = 1 then
    match fromBits (α := Bool) q.2 with
    | some μ =>
      if h : s.encCount < tfheEncQueries κ then
        PMF.pure (bits (maskCT κ (s.bases ⟨s.encCount, by omega⟩) μ),
          { s with encCount := s.encCount + 1 })
      else PMF.pure ([], s)
    | none => PMF.pure ([], s)
  else if q.1.val = 2 then
    match fromBits (α := Bool × Bool) q.2 with
    | some (μ₀, μ₁) =>
      if !s.spent then
        D.map fun base =>
          (bits (maskCT κ base (if b then μ₁ else μ₀)), { s with spent := true })
      else PMF.pure ([], s)
    | none => PMF.pure ([], s)
  else PMF.pure ([], s)

/-! ### Hybrid-1 challenge draw-early & exact zero advantage -/

private theorem lawA_tfhe_chalSpent {kA : ℕ} {SA : Type} (M : MultiTapePTM kA Bool SA (Fin 3))
    {x : List Bool} (κ : ℕ) (D : PMF (TfheCT κ)) (b : Bool)
    (n : ℕ) (c : Config kA Bool SA (Fin 3) x) (s₁ s₂ : TfheSession κ)
    (hevk : s₁.evk = s₂.evk) (henc : s₁.encCount = s₂.encCount)
    (hsp1 : s₁.spent = true) (hsp2 : s₂.spent = true)
    (hbases : ∀ t : Fin (tfheEncQueries κ + 1), t.val < tfheEncQueries κ → s₁.bases t = s₂.bases t) :
    (lawA M (tfheChalLiveOracle κ D b) n c s₁).map Prod.fst =
      (lawA M (tfheDetOracle κ b) n c s₂).map Prod.fst := by
  let R : TfheSession κ → TfheSession κ → Prop := fun u v =>
    u.evk = v.evk ∧ u.encCount = v.encCount ∧ u.spent = true ∧ v.spent = true ∧
    ∀ t : Fin (tfheEncQueries κ + 1), t.val < tfheEncQueries κ → u.bases t = v.bases t
  refine lawA_congr_output M (tfheChalLiveOracle κ D b) (tfheDetOracle κ b) R ?_ n c s₁ s₂
    ⟨hevk, henc, hsp1, hsp2, hbases⟩
  rintro ⟨o, q⟩ u v ⟨he, hc, hsu, hsv, hb⟩
  unfold tfheChalLiveOracle tfheDetOracle
  by_cases h1 : o.val = 1
  · dsimp only; rw [if_pos h1, if_pos h1]
    cases fromBits (α := Bool) q with
    | none =>
      exact ⟨PMF.pure [], fun _ => u, fun _ => v, by simp [PMF.pure_map], by simp [PMF.pure_map],
        fun _ _ => ⟨he, hc, hsu, hsv, hb⟩⟩
    | some μ =>
      by_cases hlt : u.encCount < tfheEncQueries κ
      · have hlt' : v.encCount < tfheEncQueries κ := hc ▸ hlt
        have hbe : u.bases ⟨u.encCount, by omega⟩ = v.bases ⟨v.encCount, by omega⟩ := by
          rw [hb ⟨u.encCount, by omega⟩ hlt]; congr 1; exact Fin.ext hc
        refine ⟨PMF.pure (bits (maskCT κ (u.bases ⟨u.encCount, by omega⟩) μ)),
          fun _ => { u with encCount := u.encCount + 1 },
          fun _ => { v with encCount := v.encCount + 1 }, ?_, ?_, ?_⟩
        · simp [hlt, PMF.pure_map]
        · simp [hlt', hbe, PMF.pure_map]
        · intro _ _; exact ⟨he, by simp [hc], hsu, hsv, hb⟩
      · have hlt' : ¬ v.encCount < tfheEncQueries κ := hc ▸ hlt
        exact ⟨PMF.pure [], fun _ => u, fun _ => v, by simp [hlt, PMF.pure_map],
          by simp [hlt', PMF.pure_map], fun _ _ => ⟨he, hc, hsu, hsv, hb⟩⟩
  · dsimp only; rw [if_neg h1, if_neg h1]
    by_cases h2 : o.val = 2
    · rw [if_pos h2, if_pos h2]
      cases fromBits (α := Bool × Bool) q with
      | none =>
        exact ⟨PMF.pure [], fun _ => u, fun _ => v, by simp [PMF.pure_map], by simp [PMF.pure_map],
          fun _ _ => ⟨he, hc, hsu, hsv, hb⟩⟩
      | some msg =>
        rcases msg with ⟨μ₀, μ₁⟩
        exact ⟨PMF.pure [], fun _ => u, fun _ => v, by simp [hsu, PMF.pure_map],
          by simp [hsv, PMF.pure_map], fun _ _ => ⟨he, hc, hsu, hsv, hb⟩⟩
    · rw [if_neg h2, if_neg h2]
      exact ⟨PMF.pure [], fun _ => u, fun _ => v, by simp [PMF.pure_map], by simp [PMF.pure_map],
        fun _ _ => ⟨he, hc, hsu, hsv, hb⟩⟩

private theorem lawA_tfhe_chalDrawEarly {kA : ℕ} {SA : Type} (M : MultiTapePTM kA Bool SA (Fin 3))
    {x : List Bool} (κ : ℕ) (D : PMF (TfheCT κ)) (b : Bool)
    (evk : TfheEvk κ) (encBases : Fin (tfheEncQueries κ) → TfheCT κ)
    (n : ℕ) (c : Config kA Bool SA (Fin 3) x) (k : ℕ) :
    let mkBases (chal : TfheCT κ) : Fin (tfheEncQueries κ + 1) → TfheCT κ :=
      fun t => if h : t.val < tfheEncQueries κ then encBases ⟨t.val, h⟩ else chal
    (lawA M (tfheChalLiveOracle κ D b) n c ⟨evk, k, false, mkBases ⟨0, 0⟩⟩).map Prod.fst =
      D.bind fun chal =>
        (lawA M (tfheDetOracle κ b) n c ⟨evk, k, false, mkBases chal⟩).map Prod.fst := by
  intro mkBases
  induction n generalizing c k with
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
      | step act sy mv => exact ih _ k
      | query o nx =>
        simp only [stepLaw]
        by_cases h1 : o.val = 1
        · cases hdec : fromBits (α := Bool) (c.channels o).queryBuffer with
          | none =>
            simp only [tfheChalLiveOracle, tfheDetOracle, h1, ↓reduceIte, hdec, PMF.pure_bind]
            exact ih _ k
          | some μ =>
            by_cases hlt : k < tfheEncQueries κ
            · simp only [tfheChalLiveOracle, tfheDetOracle, h1, ↓reduceIte, hdec, hlt, ↓reduceDIte,
                PMF.pure_bind, mkBases]
              exact ih _ (k + 1)
            · simp only [tfheChalLiveOracle, tfheDetOracle, h1, ↓reduceIte, hdec, hlt, ↓reduceDIte,
                PMF.pure_bind]
              exact ih _ k
        · by_cases h2 : o.val = 2
          · cases hdec : fromBits (α := Bool × Bool) (c.channels o).queryBuffer with
            | none =>
              simp only [tfheChalLiveOracle, tfheDetOracle, h1, ↓reduceIte]
              simp only [h2, ↓reduceIte, hdec, PMF.pure_bind]
              exact ih _ k
            | some msg =>
              rcases msg with ⟨μ₀, μ₁⟩
              simp only [tfheChalLiveOracle, tfheDetOracle, h1, ↓reduceIte]
              simp only [h2, ↓reduceIte, hdec, Bool.not_false, PMF.bind_map, PMF.pure_bind]
              rw [PMF.map_bind]
              apply PMF.bind_congr_on_support; intro chal _
              have hnot : ¬ tfheEncQueries κ < tfheEncQueries κ := lt_irrefl _
              have hmk : mkBases chal ⟨tfheEncQueries κ, Nat.lt_succ_self _⟩ = chal := by
                simp [mkBases, hnot]
              rw [hmk]
              exact lawA_tfhe_chalSpent M κ D b n _ _ _ rfl rfl rfl rfl (fun t ht => by simp [mkBases, ht])
          · simp only [tfheChalLiveOracle, tfheDetOracle, h1, h2, ↓reduceIte, PMF.pure_bind]
            exact ih _ k

private theorem tfheChalLiveOracle_uniform_indep (κ : ℕ) (b : Bool) :
    tfheChalLiveOracle κ (PMF.uniformOfFintype (TfheCT κ)) b =
      tfheChalLiveOracle κ (PMF.uniformOfFintype (TfheCT κ)) false := by
  funext ⟨o, q⟩ s
  unfold tfheChalLiveOracle
  by_cases h1 : o.val = 1
  · simp [h1]
  · by_cases h2 : o.val = 2
    · simp only [h1, h2, ↓reduceIte]
      cases fromBits (α := Bool × Bool) q with
      | none => rfl
      | some msg =>
        rcases msg with ⟨μ₀, μ₁⟩
        cases hs : s.spent with
        | true => simp [hs]
        | false =>
          simp only [Bool.not_false, ↓reduceIte, Bool.false_eq_true]
          have hstep : ∀ μ : Bool,
              (PMF.uniformOfFintype (TfheCT κ)).map
                (fun base => (bits (maskCT κ base μ), { s with spent := true })) =
              (PMF.uniformOfFintype (TfheCT κ)).map
                (fun base => (bits base, { s with spent := true })) := fun μ => by
            conv_rhs => rw [← uniform_maskCT κ μ]
            rw [PMF.map_comp]; rfl
          rw [hstep (if b then μ₁ else μ₀), hstep μ₀]
    · simp [h1, h2]

/-! ### Multi-query draw-early for `EncO` (≤ κ) + `Challenge` (≤ 1) on admissible adversaries -/

/-- Sample `m` independent draws from `D`, keeping fixed entries `old` wherever `mask t = true`. -/
noncomputable def sampleUnused (κ : ℕ) (D : PMF (TfheCT κ)) (k : ℕ) (spent : Bool)
    (old : Fin (tfheEncQueries κ + 1) → TfheCT κ) :
    PMF (Fin (tfheEncQueries κ + 1) → TfheCT κ) :=
  (sampleList D (tfheEncQueries κ + 1)).map fun ls t =>
    if t.val < k ∨ (spent = true ∧ t.val = tfheEncQueries κ) then old t else ls.getD t.val ⟨0, 0⟩

private theorem sampleList_split_at {α : Type} (D : PMF α) (m idx : ℕ) (hidx : idx < m) :
    sampleList D m =
      D.bind fun x =>
      (sampleList D idx).bind fun pref =>
      (sampleList D (m - idx - 1)).map fun suf =>
        pref ++ x :: suf := by
  have hm : m = idx + (1 + (m - idx - 1)) := by omega
  have hadd : ∀ a b, sampleList D (a + b) =
      (sampleList D a).bind fun xs => (sampleList D b).map fun ys => xs ++ ys := by
    intro a b
    induction a with
    | zero =>
      rw [Nat.zero_add]; simp only [sampleList, PMF.pure_bind, List.nil_append]
      exact (PMF.map_id _).symm
    | succ a ih =>
      rw [Nat.succ_add]; simp only [sampleList, ih, PMF.bind_bind, PMF.map_bind, PMF.bind_map]
      congr 1; funext y; congr 1; funext xs; rw [PMF.map_comp]; rfl
  conv_lhs => rw [hm, hadd idx (1 + (m - idx - 1))]
  have h1 : sampleList D (1 + (m - idx - 1)) =
      D.bind fun x => (sampleList D (m - idx - 1)).map fun suf => x :: suf := by
    rw [show 1 + (m - idx - 1) = (m - idx - 1) + 1 by omega]; rfl
  rw [h1]
  simp only [PMF.map_bind, PMF.map_comp]
  rw [PMF.bind_comm]
  apply PMF.bind_congr_on_support; intro x _
  apply PMF.bind_congr_on_support; intro pref _
  rfl

private theorem sampleList_len_mem {α : Type} {D : PMF α} {m : ℕ} {l : List α}
    (hl : l ∈ (sampleList D m).support) : l.length = m := by
  induction m generalizing l with
  | zero => simp [sampleList] at hl; subst hl; rfl
  | succ m ih =>
    simp only [sampleList, PMF.mem_support_bind_iff, PMF.mem_support_map_iff] at hl
    obtain ⟨_, _, l', hl', rfl⟩ := hl
    simp [ih hl']

/-- Splitting off the `idx`-th unused coordinate of `sampleUnused` (used for both `EncO` at `k < κ`
and `Challenge` at `idx = κ`). -/
private theorem sampleUnused_split_enc (κ : ℕ) (D : PMF (TfheCT κ)) (k : ℕ)
    (hk : k < tfheEncQueries κ) (spent : Bool) (old : Fin (tfheEncQueries κ + 1) → TfheCT κ) :
    sampleUnused κ D k spent old =
      D.bind fun base =>
        sampleUnused κ D (k + 1) spent (Function.update old ⟨k, by omega⟩ base) := by
  unfold sampleUnused
  conv_lhs => rw [sampleList_split_at D (tfheEncQueries κ + 1) k (by omega)]
  conv_rhs =>
    arg 2; intro base
    rw [sampleList_split_at D (tfheEncQueries κ + 1) k (by omega)]
  simp only [PMF.map_bind, PMF.map_comp, Function.comp_def]
  apply PMF.bind_congr_on_support; intro base _
  have hdrop : (D.bind fun x =>
      (sampleList D k).bind fun pref =>
      (sampleList D (tfheEncQueries κ + 1 - k - 1)).map fun suf =>
        fun t : Fin (tfheEncQueries κ + 1) =>
          if t.val < k + 1 ∨ (spent = true ∧ t.val = tfheEncQueries κ) then
            Function.update old ⟨k, by omega⟩ base t
          else (pref ++ x :: suf).getD t.val ⟨0, 0⟩) =
      (sampleList D k).bind fun pref =>
      (sampleList D (tfheEncQueries κ + 1 - k - 1)).map fun suf =>
        fun t : Fin (tfheEncQueries κ + 1) =>
          if t.val < k ∨ (spent = true ∧ t.val = tfheEncQueries κ) then old t
          else (pref ++ base :: suf).getD t.val ⟨0, 0⟩ := by
    have hconst : ∀ x : TfheCT κ,
        ((sampleList D k).bind fun pref =>
         (sampleList D (tfheEncQueries κ + 1 - k - 1)).map fun suf =>
           fun t : Fin (tfheEncQueries κ + 1) =>
             if t.val < k + 1 ∨ (spent = true ∧ t.val = tfheEncQueries κ) then
               Function.update old ⟨k, by omega⟩ base t
             else (pref ++ x :: suf).getD t.val ⟨0, 0⟩) =
        ((sampleList D k).bind fun pref =>
         (sampleList D (tfheEncQueries κ + 1 - k - 1)).map fun suf =>
           fun t : Fin (tfheEncQueries κ + 1) =>
             if t.val < k ∨ (spent = true ∧ t.val = tfheEncQueries κ) then old t
             else (pref ++ base :: suf).getD t.val ⟨0, 0⟩) := fun x => by
      apply PMF.bind_congr_on_support; intro pref hpref
      have hplen : pref.length = k := sampleList_len_mem hpref
      apply PMF.map_congr_on_support; intro suf _
      funext t
      by_cases htk : t.val < k
      · have hne : t ≠ ⟨k, by omega⟩ := fun h => by have := congrArg Fin.val h; dsimp at this; omega
        simp [htk, show t.val < k + 1 by omega, Function.update_of_ne hne]
      · by_cases hteq : t.val = k
        · have hte : t = ⟨k, by omega⟩ := Fin.ext hteq
          have hnot_cond : ¬ (k < k ∨ (spent = true ∧ k = tfheEncQueries κ)) := by omega
          simp only [hte, Nat.lt_succ_self, true_or, ↓reduceIte, Function.update_self, hnot_cond]
          rw [List.getD_eq_getElem _ _ (by simp [hplen]), List.getElem_append_right (by omega)]
          simp [hplen]
        · have hgt : k < t.val := by omega
          have hne : t ≠ ⟨k, by omega⟩ := fun h => by have := congrArg Fin.val h; dsimp at this; omega
          have h1 : ¬ t.val < k + 1 := by omega
          have h2 : ¬ t.val < k := by omega
          by_cases hsp : spent = true ∧ t.val = tfheEncQueries κ
          · simp [hsp, Function.update_of_ne hne]
          · simp only [h1, h2, hsp, or_self, ↓reduceIte]
            by_cases hlt_len : t.val < (pref ++ x :: suf).length
            · have hlt_len' : t.val < (pref ++ base :: suf).length := by simp at hlt_len ⊢; exact hlt_len
              rw [List.getD_eq_getElem _ _ hlt_len, List.getD_eq_getElem _ _ hlt_len',
                List.getElem_append_right (by omega), List.getElem_append_right (by omega)]
              obtain ⟨j, hj⟩ : ∃ j, t.val - pref.length = j + 1 := ⟨t.val - pref.length - 1, by omega⟩
              simp [hj]
            · have hlt_len' : ¬ t.val < (pref ++ base :: suf).length := by simp at hlt_len ⊢; exact hlt_len
              rw [List.getD_eq_default _ _ (by omega), List.getD_eq_default _ _ (by omega)]
    have hfun : (fun x => (sampleList D k).bind fun pref =>
          (sampleList D (tfheEncQueries κ + 1 - k - 1)).map fun suf =>
            fun t : Fin (tfheEncQueries κ + 1) =>
              if t.val < k + 1 ∨ (spent = true ∧ t.val = tfheEncQueries κ) then
                Function.update old ⟨k, by omega⟩ base t
              else (pref ++ x :: suf).getD t.val ⟨0, 0⟩) =
        fun _ => (sampleList D k).bind fun pref =>
          (sampleList D (tfheEncQueries κ + 1 - k - 1)).map fun suf =>
            fun t : Fin (tfheEncQueries κ + 1) =>
              if t.val < k ∨ (spent = true ∧ t.val = tfheEncQueries κ) then old t
              else (pref ++ base :: suf).getD t.val ⟨0, 0⟩ := funext hconst
    rw [hfun, PMF.bind_const]
  exact hdrop.symm

private theorem sampleUnused_split_chal (κ : ℕ) (D : PMF (TfheCT κ)) (k : ℕ)
    (hk : k ≤ tfheEncQueries κ) (old : Fin (tfheEncQueries κ + 1) → TfheCT κ) :
    sampleUnused κ D k false old =
      D.bind fun base =>
        sampleUnused κ D k true (Function.update old ⟨tfheEncQueries κ, Nat.lt_succ_self _⟩ base) := by
  unfold sampleUnused
  conv_lhs => rw [sampleList_split_at D (tfheEncQueries κ + 1) (tfheEncQueries κ) (Nat.lt_succ_self _)]
  conv_rhs =>
    arg 2; intro base
    rw [sampleList_split_at D (tfheEncQueries κ + 1) (tfheEncQueries κ) (Nat.lt_succ_self _)]
  simp only [PMF.map_bind, PMF.map_comp, Function.comp_def, Bool.false_eq_true, false_and, or_false, true_and]
  apply PMF.bind_congr_on_support; intro base _
  have hconst : ∀ x : TfheCT κ,
      ((sampleList D (tfheEncQueries κ)).bind fun pref =>
       (sampleList D (tfheEncQueries κ + 1 - tfheEncQueries κ - 1)).map fun suf =>
         fun t : Fin (tfheEncQueries κ + 1) =>
           if t.val < k ∨ t.val = tfheEncQueries κ then
             Function.update old ⟨tfheEncQueries κ, Nat.lt_succ_self _⟩ base t
           else (pref ++ x :: suf).getD t.val ⟨0, 0⟩) =
      ((sampleList D (tfheEncQueries κ)).bind fun pref =>
       (sampleList D (tfheEncQueries κ + 1 - tfheEncQueries κ - 1)).map fun suf =>
         fun t : Fin (tfheEncQueries κ + 1) =>
           if t.val < k then old t
           else (pref ++ base :: suf).getD t.val ⟨0, 0⟩) := fun x => by
    apply PMF.bind_congr_on_support; intro pref hpref
    have hplen : pref.length = tfheEncQueries κ := sampleList_len_mem hpref
    apply PMF.map_congr_on_support; intro suf _
    funext t
    by_cases htk : t.val < k
    · have hne : t ≠ ⟨tfheEncQueries κ, Nat.lt_succ_self _⟩ := fun h => by
        have := congrArg Fin.val h; dsimp at this; omega
      simp [htk, Function.update_of_ne hne]
    · by_cases hteq : t.val = tfheEncQueries κ
      · have hte : t = ⟨tfheEncQueries κ, Nat.lt_succ_self _⟩ := Fin.ext hteq
        have hnot_k : ¬ tfheEncQueries κ < k := by omega
        simp only [hte, hnot_k, or_true, ↓reduceIte, Function.update_self]
        rw [List.getD_eq_getElem _ _ (by simp [hplen]), List.getElem_append_right (by omega)]
        simp [hplen]
      · have hlt_p : t.val < pref.length := by rw [hplen]; have := t.isLt; omega
        simp only [htk, hteq, or_self, ↓reduceIte]
        rw [List.getD_eq_getElem _ _ (by simp; omega), List.getD_eq_getElem _ _ (by simp; omega),
          List.getElem_append_left hlt_p, List.getElem_append_left hlt_p]
  have hfun : (fun x => (sampleList D (tfheEncQueries κ)).bind fun pref =>
        (sampleList D (tfheEncQueries κ + 1 - tfheEncQueries κ - 1)).map fun suf =>
          fun t : Fin (tfheEncQueries κ + 1) =>
            if t.val < k ∨ t.val = tfheEncQueries κ then
              Function.update old ⟨tfheEncQueries κ, Nat.lt_succ_self _⟩ base t
            else (pref ++ x :: suf).getD t.val ⟨0, 0⟩) =
      fun _ => (sampleList D (tfheEncQueries κ)).bind fun pref =>
        (sampleList D (tfheEncQueries κ + 1 - tfheEncQueries κ - 1)).map fun suf =>
          fun t : Fin (tfheEncQueries κ + 1) =>
            if t.val < k then old t
            else (pref ++ base :: suf).getD t.val ⟨0, 0⟩ := funext hconst
  rw [hfun, PMF.bind_const]

/-- `violated = true` is monotone in `lawA M (tfheLiveOracle κ D b)`. -/
private theorem lawA_tfheLive_viol_mono {kA : ℕ} {SA : Type}
    (M : MultiTapePTM kA Bool SA (Fin 3)) {x : List Bool}
    (κ : ℕ) (D : PMF (TfheCT κ)) (b : Bool)
    (n : ℕ) (c : Config kA Bool SA (Fin 3) x) (k : ℕ) (spent : Bool)
    (r : Config kA Bool SA (Fin 3) x × (ℕ × Bool × Bool))
    (hr : r ∈ (lawA M (tfheLiveOracle κ D b) n c (k, spent, true)).support) :
    r.2.2.2 = true := by
  induction n generalizing c k spent with
  | zero =>
    unfold lawA at hr; rw [law_zero, PMF.mem_support_pure_iff] at hr; subst hr; rfl
  | succ n ih =>
    unfold lawA at hr
    cases hc : c.tapes.state with
    | none => rw [law_halted _ _ _ _ _ hc, PMF.mem_support_pure_iff] at hr; subst hr; rfl
    | some q =>
      rw [law_succ_live _ _ _ _ _ hc] at hr
      obtain ⟨bit, -, hr⟩ := (PMF.mem_support_bind_iff _ _ _).mp hr
      cases hM : M.tr q c.tapes.inputSymbol c.tapes.workTapeSymbols c.answerSymbols bit with
      | step act sy mv => rw [hM] at hr; exact ih _ k spent hr
      | query o nx =>
        rw [hM] at hr
        obtain ⟨r', hr', hr⟩ := (PMF.mem_support_bind_iff _ _ _).mp hr
        have hv : r'.2.2.2 = true := by
          unfold tfheLiveOracle at hr'
          by_cases h1 : o.val = 1
          · simp only [h1, ↓reduceIte] at hr'
            cases hdec : fromBits (α := Bool) (c.channels o).queryBuffer with
            | none => rw [hdec, PMF.mem_support_pure_iff] at hr'; subst hr'; rfl
            | some μ =>
              rw [hdec, PMF.mem_support_map_iff] at hr'; obtain ⟨_, _, rfl⟩ := hr'; simp
          · by_cases h2 : o.val = 2
            · simp only [h1, ↓reduceIte] at hr'
              simp only [h2, ↓reduceIte] at hr'
              cases hdec : fromBits (α := Bool × Bool) (c.channels o).queryBuffer with
              | none => rw [hdec, PMF.mem_support_pure_iff] at hr'; subst hr'; rfl
              | some msg =>
                rcases msg with ⟨μ₀, μ₁⟩
                rw [hdec] at hr'
                cases spent <;> simp at hr'
                · obtain ⟨_, _, rfl⟩ := hr'; rfl
                · subst hr'; rfl
            · simp only [h1, h2, ↓reduceIte, PMF.mem_support_pure_iff] at hr'; subst hr'; rfl
        rcases r' with ⟨ans, k', sp', v'⟩
        dsimp only at hv; subst hv
        exact ih _ k' sp' hr

/-- **Multi-query draw-early theorem for admissible TFHE IND-CPA adversaries**:
if no reachable execution from `(k, spent, false)` (`k ≤ κ`) violates the `κ`-query limit on `EncO`,
then drawing all unused masks upfront via `sampleUnused` gives the exact same output distribution
as drawing them live! -/
private theorem lawA_tfheDrawEarly {kA : ℕ} {SA : Type}
    (M : MultiTapePTM kA Bool SA (Fin 3)) {x : List Bool}
    (κ : ℕ) (D : PMF (TfheCT κ)) (b : Bool) (evk : TfheEvk κ)
    (n : ℕ) (c : Config kA Bool SA (Fin 3) x) (k : ℕ) (hk : k ≤ tfheEncQueries κ)
    (spent : Bool) (old : Fin (tfheEncQueries κ + 1) → TfheCT κ)
    (hNoViol : ∀ r ∈ (lawA M (tfheLiveOracle κ D b) n c (k, spent, false)).support, r.2.2.2 = false) :
    (lawA M (tfheLiveOracle κ D b) n c (k, spent, false)).map Prod.fst =
      (sampleUnused κ D k spent old).bind fun bases =>
        (lawA M (tfheDetOracle κ b) n c ⟨evk, k, spent, bases⟩).map Prod.fst := by
  induction n generalizing c k spent old with
  | zero => simp [lawA, law_zero, PMF.pure_map, PMF.bind_const]
  | succ n ih =>
    unfold lawA at hNoViol ⊢
    cases hc : c.tapes.state with
    | none => simp [law_halted _ _ _ _ _ hc, PMF.pure_map, PMF.bind_const]
    | some q =>
      rw [law_succ_live _ _ _ _ _ hc] at hNoViol
      simp only [law_succ_live _ _ _ _ _ hc, PMF.map_bind]
      rw [PMF.bind_comm]
      apply PMF.bind_congr_on_support; intro bit hbit
      cases hM : M.tr q c.tapes.inputSymbol c.tapes.workTapeSymbols c.answerSymbols bit with
      | step act sy mv =>
        have hnv : ∀ r ∈ (lawA M (tfheLiveOracle κ D b) n (c.step act sy mv) (k, spent, false)).support,
            r.2.2.2 = false := fun r hr =>
          hNoViol r ((PMF.mem_support_bind_iff _ _ _).mpr ⟨bit, hbit, by simpa [lawA, stepLaw, hM] using hr⟩)
        exact ih _ k hk spent old hnv
      | query o nx =>
        simp only [stepLaw]
        have hnv_q : ∀ r' ∈ (tfheLiveOracle κ D b (o, (c.channels o).queryBuffer) (k, spent, false)).support,
            ∀ r ∈ (lawA M (tfheLiveOracle κ D b) n (c.receive o nx r'.1) r'.2).support,
              r.2.2.2 = false := fun r' hr' r hr =>
          hNoViol r ((PMF.mem_support_bind_iff _ _ _).mpr
            ⟨bit, hbit, by
              rw [stepLaw.eq_def, hM]
              exact (PMF.mem_support_bind_iff _ _ _).mpr ⟨r', hr', hr⟩⟩)
        by_cases h1 : o.val = 1
        · cases hdec : fromBits (α := Bool) (c.channels o).queryBuffer with
          | none =>
            simp only [tfheLiveOracle, tfheDetOracle, h1, ↓reduceIte, hdec, PMF.pure_bind]
            exact ih _ k hk spent old (hnv_q ([], (k, spent, false)) (by simp [tfheLiveOracle, h1, hdec]))
          | some μ =>
            -- Because `hNoViol` holds and `D` has nonempty support, we must have `k < tfheEncQueries κ`!
            have hlt : k < tfheEncQueries κ := by
              by_contra hge
              have hle : tfheEncQueries κ ≤ k := Nat.le_of_not_lt hge
              obtain ⟨base0, hbase0⟩ := D.support_nonempty
              have hr'_mem : (bits (maskCT κ base0 μ), (k + 1, spent, true)) ∈
                  (tfheLiveOracle κ D b (o, (c.channels o).queryBuffer) (k, spent, false)).support := by
                simp only [tfheLiveOracle, h1, ↓reduceIte, hdec, hle, decide_true, Bool.false_or,
                  PMF.mem_support_map_iff]
                exact ⟨base0, hbase0, rfl⟩
              obtain ⟨rFin, hrFin⟩ := (lawA M (tfheLiveOracle κ D b) n
                (c.receive o nx (bits (maskCT κ base0 μ))) (k + 1, spent, true)).support_nonempty
              have hfalse := hnv_q _ hr'_mem rFin hrFin
              have htrue := lawA_tfheLive_viol_mono M κ D b n _ (k + 1) spent rFin hrFin
              rw [htrue] at hfalse; cases hfalse
            have hnotle : ¬ tfheEncQueries κ ≤ k := by omega
            rw [sampleUnused_split_enc κ D k hlt spent old]
            simp only [tfheLiveOracle, tfheDetOracle, h1, ↓reduceIte, hdec, hnotle, decide_false,
              Bool.false_or, hlt, ↓reduceDIte, PMF.bind_map, PMF.map_bind, PMF.bind_bind, PMF.pure_bind,
              Function.comp_def]
            apply PMF.bind_congr_on_support; intro base hbase
            have hnv_b : ∀ r ∈ (lawA M (tfheLiveOracle κ D b) n
                (c.receive o nx (bits (maskCT κ base μ))) (k + 1, spent, false)).support,
                r.2.2.2 = false :=
              hnv_q (bits (maskCT κ base μ), (k + 1, spent, false)) (by
                simp only [tfheLiveOracle, h1, ↓reduceIte, hdec, hnotle, decide_false, Bool.false_or,
                  PMF.mem_support_map_iff]
                exact ⟨base, hbase, rfl⟩)
            have hih := ih (c.receive o nx (bits (maskCT κ base μ))) (k + 1) (by omega) spent
              (Function.update old ⟨k, by omega⟩ base) hnv_b
            unfold lawA at hih
            rw [hih]
            apply PMF.bind_congr_on_support; intro bases hbases
            -- Show `bases ⟨k, _⟩ = base` for every `bases` in the support of `sampleUnused (k+1)`
            have hbk : bases ⟨k, by omega⟩ = base := by
              unfold sampleUnused at hbases
              rw [PMF.mem_support_map_iff] at hbases
              obtain ⟨ls, _, rfl⟩ := hbases
              simp [Nat.lt_succ_self]
            rw [hbk]
        · by_cases h2 : o.val = 2
          · cases hdec : fromBits (α := Bool × Bool) (c.channels o).queryBuffer with
            | none =>
              simp only [tfheLiveOracle, tfheDetOracle, h1, ↓reduceIte]
              simp only [h2, ↓reduceIte, hdec, PMF.pure_bind]
              exact ih _ k hk spent old (hnv_q ([], (k, spent, false))
                (by simp only [tfheLiveOracle, h1, ↓reduceIte]; simp [h2, hdec]))
            | some msg =>
              rcases msg with ⟨μ₀, μ₁⟩
              cases spent with
              | true =>
                simp only [tfheLiveOracle, tfheDetOracle, h1, ↓reduceIte]
                simp only [h2, ↓reduceIte, hdec, Bool.not_true, Bool.false_eq_true, PMF.pure_bind]
                have hih := ih (c.receive o nx []) k hk true old (hnv_q ([], (k, true, false))
                  (by simp only [tfheLiveOracle, h1, ↓reduceIte]; simp [h2, hdec]))
                unfold lawA at hih
                exact hih
              | false =>
                rw [sampleUnused_split_chal κ D k hk old]
                simp only [tfheLiveOracle, tfheDetOracle, h1, ↓reduceIte]
                simp only [h2, ↓reduceIte, hdec, Bool.not_false,
                  PMF.bind_map, PMF.map_bind, PMF.bind_bind, PMF.pure_bind, Function.comp_def]
                apply PMF.bind_congr_on_support; intro base hbase
                have hnv_b : ∀ r ∈ (lawA M (tfheLiveOracle κ D b) n
                    (c.receive o nx (bits (maskCT κ base (if b then μ₁ else μ₀)))) (k, true, false)).support,
                    r.2.2.2 = false :=
                  hnv_q (bits (maskCT κ base (if b then μ₁ else μ₀)), (k, true, false)) (by
                    simp only [tfheLiveOracle, h1, ↓reduceIte]
                    simp only [h2, ↓reduceIte, hdec, Bool.not_false, PMF.mem_support_map_iff]
                    exact ⟨base, hbase, rfl⟩)
                have hih := ih (c.receive o nx (bits (maskCT κ base (if b then μ₁ else μ₀)))) k hk true
                  (Function.update old ⟨tfheEncQueries κ, Nat.lt_succ_self _⟩ base) hnv_b
                unfold lawA at hih
                rw [hih]
                apply PMF.bind_congr_on_support; intro bases hbases
                have hbc : bases ⟨tfheEncQueries κ, Nat.lt_succ_self _⟩ = base := by
                  unfold sampleUnused at hbases
                  rw [PMF.mem_support_map_iff] at hbases
                  obtain ⟨ls, _, rfl⟩ := hbases
                  simp
                rw [hbc]
          · simp only [tfheLiveOracle, tfheDetOracle, h1, h2, ↓reduceIte, PMF.pure_bind]
            exact ih _ k hk spent old (hnv_q ([], (k, spent, false)) (by simp [tfheLiveOracle, h1, h2]))

private theorem runWith_tfheDrawEarly (κ : ℕ) (D : PMF (TfheCT κ)) (b : Bool) (evk : TfheEvk κ)
    (A : Machine 3) (x : Bits)
    (hNoViol : ∀ r ∈ (A.runWith (tfheLiveOracle κ D b) x (0, false, false)).support, r.2.2.2 = false) :
    (A.runWith (tfheLiveOracle κ D b) x (0, false, false)).map Prod.fst =
      ((sampleList D (tfheEncQueries κ + 1)).map fun ls (t : Fin (tfheEncQueries κ + 1)) => ls.getD t.val ⟨0, 0⟩).bind
        fun bases => (A.runWith (tfheDetOracle κ b) x ⟨evk, 0, false, bases⟩).map Prod.fst := by
  have h1 : ∀ {σ : Type} (oracle : Fin 3 × List Bool → StateT σ PMF (List Bool)) (s : σ),
      (A.runWith oracle x s).map Prod.fst =
        ((lawA A.machine oracle A.time (A.machine.initialConfig x) s).map Prod.fst).map
          (fun c => c.tapes.output) := by
    intro σ oracle s
    unfold Machine.runWith lawA
    rw [MultiTapePTM.runOracle_eq_map, ProbOracleComp.runWith_map, PMF.map_comp, PMF.map_comp]
    rfl
  have hnv : ∀ r ∈ (lawA A.machine (tfheLiveOracle κ D b) A.time
      (A.machine.initialConfig x) (0, false, false)).support, r.2.2.2 = false := by
    intro r hr
    have hr' : (r.1.tapes.output, r.2) ∈ (A.runWith (tfheLiveOracle κ D b) x (0, false, false)).support := by
      have hrun : A.runWith (tfheLiveOracle κ D b) x (0, false, false) =
          (lawA A.machine (tfheLiveOracle κ D b) A.time (A.machine.initialConfig x) (0, false, false)).map
            (fun p => (p.1.tapes.output, p.2)) := by
        unfold Machine.runWith lawA; rw [MultiTapePTM.runOracle_eq_map, ProbOracleComp.runWith_map]; rfl
      rw [hrun, PMF.mem_support_map_iff]; exact ⟨r, hr, rfl⟩
    exact hNoViol _ hr'
  have hsu : sampleUnused κ D 0 false (fun _ => ⟨0, 0⟩) =
      (sampleList D (tfheEncQueries κ + 1)).map fun ls t => ls.getD t.val ⟨0, 0⟩ := by
    unfold sampleUnused; simp
  rw [h1, lawA_tfheDrawEarly A.machine κ D b evk A.time (A.machine.initialConfig x) 0 (Nat.zero_le _)
    false (fun _ => ⟨0, 0⟩) hnv, hsu, PMF.map_bind]
  congr 1; funext bases
  rw [h1]

/-- Concrete TFHE `IndCPA` game script for `O = Oracle.none` (`E = Ext.of Oracle.none I`). -/
noncomputable def tfheIndCPAProg (κ : ℕ) (b : Bool) : Prog Unit :=
  let sgbPw := bits (unary κ)
  let KeyGen : Call (TfheSK κ × TfheEvk κ) :=
    Call.ofImpl (tfheImpl κ) SecretKeyFHE.Alg.KeyGen sgbPw []
  let Enc : TfheSK κ → Bool → Call (TfheCT κ) := fun sk μ =>
    Call.ofImpl (tfheImpl κ) SecretKeyFHE.Alg.Enc sgbPw [bits sk, bits μ]
  Drawable.prog KeyGen fun sgbV =>
    match sgbV with
    | (sk, evk) =>
      Prog.give evk
        (Prog.oracle false
          (DSL.Body.args fun (μ : Bool) =>
            DSL.Body.log 0 fun sgbOwn =>
              DSL.Body.require (sgbOwn.length < tfheEncQueries κ)
                (Answerable.answer (Enc sk μ)))
          (Prog.oracle false
            (DSL.Body.args fun sgbV =>
              match sgbV with
              | (μ₀, μ₁) =>
                DSL.Body.log 1 fun sgbOwn =>
                  if sgbOwn.isEmpty = true then
                    Answerable.answer (Enc sk (if b = true then μ₁ else μ₀))
                  else DSL.Body.invalid)
            (Prog.done ())))

/-- Exact bridge from `tfheIndCPAProg` to `(keyGenLaw κ, tfheLiveOracle)`. -/
theorem tfheIndCPA_run_eq (κ : ℕ) (b : Bool) (A : Machine 3) (I : OracleImpl Oracle.none.ops) :
    let E := Ext.of Oracle.none I
    ((tfheIndCPAProg κ b).run (bits (unary κ)) A E).map
      (fun r => (r.violated, r.ctx.faulted, Result.guess b r)) =
    ((keyGenLaw κ).bind fun p =>
      (A.runWith (tfheLiveOracle κ (encBaseLaw κ p.1) b) (tfhePub κ p.2) (0, false, false)).map
        fun res => (res.2.2.2, false, res.1 == [true])) := by
  intro E
  have hE_advOps : E.advOps = 0 := rfl
  let encBody (sk : TfheSK κ) : Bits → DSL.Body :=
    DSL.Body.args (β := Bool) fun (μ : Bool) =>
      DSL.Body.log 0 fun sgbOwn =>
        DSL.Body.require (sgbOwn.length < tfheEncQueries κ)
          (Answerable.answer
            (Call.ofImpl (tfheImpl κ) SecretKeyFHE.Alg.Enc (bits (unary κ)) [bits sk, bits μ] : Call (TfheCT κ)))
  let chalBody (sk : TfheSK κ) : Bits → DSL.Body :=
    DSL.Body.args (β := Bool × Bool) fun sgbV =>
      match sgbV with
      | (μ₀, μ₁) =>
        DSL.Body.log 1 fun sgbOwn =>
          if sgbOwn.isEmpty = true then
            Answerable.answer
              (Call.ofImpl (tfheImpl κ) SecretKeyFHE.Alg.Enc (bits (unary κ))
                [bits sk, bits (if b = true then μ₁ else μ₀)] : Call (TfheCT κ))
          else DSL.Body.invalid
  have hGame_run : ∀ (sk : TfheSK κ) (evk : TfheEvk κ),
      let ctx0 : Ctx := { ext := E, oracles := [⟨false, encBody sk, true, []⟩, ⟨false, chalBody sk, true, []⟩] }
      let s0 : GameState Unit := ⟨.done (), ctx0⟩
      ((A.runWith (handler (α := Unit) (ops := 3)) (tfhePub κ evk) s0).bind
        fun o => match o.2.cont with
          | .receive k => (Prog.drain (k o.1) [] o.2.ctx).map fun e => ⟨o.1, e.1, e.2⟩
          | p => PMF.pure ⟨o.1, p, o.2.ctx⟩).map
        (fun r => (r.violated, r.ctx.faulted, Result.guess b r)) =
      (A.runWith (tfheLiveOracle κ (encBaseLaw κ sk) b) (tfhePub κ evk) (0, false, false)).map
        fun res => (res.2.2.2, false, res.1 == [true]) := by
    intro sk evk ctx0 s0
    let Inv : GameState Unit → Prop := fun st =>
      st.cont = .done () ∧ st.ctx.faulted = false ∧ st.ctx.ext = E ∧
      ∃ log0 log1, st.ctx.oracles = [⟨false, encBody sk, true, log0⟩, ⟨false, chalBody sk, true, log1⟩]
    let π : GameState Unit → ℕ × Bool × Bool := fun st =>
      let l0 := match st.ctx.oracles[0]? with | some o => o.log.length | none => 0
      let sp := match st.ctx.oracles[1]? with | some o => !o.log.isEmpty | none => true
      (l0, sp, st.ctx.violated)
    have hInv_step : ∀ (q : Fin 3 × Bits) (st : GameState Unit), Inv st →
        (∀ r ∈ (handler q st).support, Inv r.2) ∧
        (handler q st).map (fun r => (r.1, π r.2)) = tfheLiveOracle κ (encBaseLaw κ sk) b q (π st) := by
      rintro ⟨o, q⟩ st ⟨hcont, hfault, hext, log0, log1, horacles⟩
      have hπ : π st = (log0.length, !log1.isEmpty, st.ctx.violated) := by simp [π, horacles]
      fin_cases o
      · -- Channel 0: message channel (`cont = .done ()` → no-op)
        have hhan : handler (α := Unit) (ops := 3) (⟨0, by decide⟩, q) st = PMF.pure ([], st) := by
          simp [handler, hcont]
        rw [hhan]
        refine ⟨fun r hr => by rw [PMF.mem_support_pure_iff] at hr; subst hr; exact ⟨hcont, hfault, hext, log0, log1, horacles⟩, ?_⟩
        simp [tfheLiveOracle, PMF.pure_map]
      · -- Channel 1: game oracle 0 (`EncO`)
        have hhan : handler (α := Unit) (ops := 3) (⟨1, by decide⟩, q) st = answerOracle 0 q st := by
          simp [handler, hext, hE_advOps]
        rw [hhan]
        unfold answerOracle
        simp only [horacles, List.getElem?_cons_zero, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
          encBody, DSL.Body.args]
        cases hdec : fromBits (α := Bool) q with
        | none =>
          simp only [DSL.Body.eval, PMF.pure_map]
          refine ⟨fun r hr => by rw [PMF.mem_support_pure_iff] at hr; subst hr; exact ⟨hcont, hfault, hext, log0, log1, horacles⟩, ?_⟩
          simp [tfheLiveOracle, hdec, PMF.pure_map]
        | some μ =>
          have hlogOf : st.ctx.logOf 0 = log0 := by simp [Ctx.logOf, horacles]
          have hEnc_mask := tfheImpl_run_enc_eq_mask κ sk μ
          have heval_body : (Answerable.answer
              (Call.ofImpl (tfheImpl κ) SecretKeyFHE.Alg.Enc
                (bits (unary κ)) [bits sk, bits μ] : Call (TfheCT κ))).eval
                (st.ctx.check (log0.length < tfheEncQueries κ)) =
              (encBaseLaw κ sk).map fun base =>
                (some (bits (maskCT κ base μ)), st.ctx.check (log0.length < tfheEncQueries κ)) := by
            dsimp only [Answerable.answer, Call.ofImpl, Drawable.body, AlgCall.ofImpl, DSL.Body.eval]
            rw [hEnc_mask, PMF.map_comp, PMF.bind_map]
            simp only [Function.comp_def, HasBits.fromBits_bits, Option.bind_some, Outs.decodeOuts,
              DSL.Body.reply, DSL.Body.eval]
            exact PMF.bind_pure_comp _ _
          simp only [DSL.Body.eval, hlogOf]
          rw [heval_body, PMF.map_comp]
          have hchk_viol : (st.ctx.check (log0.length < tfheEncQueries κ)).violated =
              (st.ctx.violated || decide (tfheEncQueries κ ≤ log0.length)) := by
            unfold Ctx.check
            dsimp only
            by_cases hlt : log0.length < tfheEncQueries κ
            · have hnot : ¬ tfheEncQueries κ ≤ log0.length := by omega
              simp [hlt, hnot]
            · have hle : tfheEncQueries κ ≤ log0.length := by omega
              simp [hlt, hle]
          have hchk_fault : (st.ctx.check (log0.length < tfheEncQueries κ)).faulted = false := by
            unfold Ctx.check; exact hfault
          have hchk_ext : (st.ctx.check (log0.length < tfheEncQueries κ)).ext = E := by
            unfold Ctx.check; exact hext
          have hchk_oracles : (st.ctx.check (log0.length < tfheEncQueries κ)).oracles =
              [⟨false, encBody sk, true, log0⟩, ⟨false, chalBody sk, true, log1⟩] := by
            unfold Ctx.check; exact horacles
          constructor
          · intro r hr
            rw [PMF.mem_support_map_iff] at hr
            obtain ⟨base, _, rfl⟩ := hr
            refine ⟨hcont, hchk_fault, hchk_ext, log0 ++ [(q, bits (maskCT κ base μ))], log1, ?_⟩
            simp [Ctx.record, hchk_oracles]
          · rw [PMF.map_comp]
            simp only [tfheLiveOracle, ↓reduceIte, hdec, hπ]
            congr 1; funext base
            simp only [Function.comp_apply, π, Ctx.record, hchk_oracles, hchk_viol]
            simp [List.modify, List.modifyTailIdx, List.modifyTailIdx.go, List.modifyHead]
      · -- Channel 2: game oracle 1 (`Challenge`)
        have hhan : handler (α := Unit) (ops := 3) (⟨2, by decide⟩, q) st = answerOracle 1 q st := by
          simp [handler, hext, hE_advOps]
        rw [hhan]
        unfold answerOracle
        simp only [horacles, List.getElem?_cons_succ, List.getElem?_cons_zero, Bool.not_true,
          Bool.false_eq_true, ↓reduceIte, chalBody, DSL.Body.args]
        cases hdec : fromBits (α := Bool × Bool) q with
        | none =>
          simp only [DSL.Body.eval, PMF.pure_map]
          refine ⟨fun r hr => by rw [PMF.mem_support_pure_iff] at hr; subst hr; exact ⟨hcont, hfault, hext, log0, log1, horacles⟩, ?_⟩
          simp [tfheLiveOracle, hdec, PMF.pure_map]
        | some msg =>
          rcases msg with ⟨μ₀, μ₁⟩
          have hlogOf : st.ctx.logOf 1 = log1 := by simp [Ctx.logOf, horacles]
          simp only [DSL.Body.eval, hlogOf]
          by_cases hemp : log1.isEmpty = true
          · simp only [hemp, ↓reduceIte]
            have hEnc_mask := tfheImpl_run_enc_eq_mask κ sk (if b = true then μ₁ else μ₀)
            have heval_body : (Answerable.answer
                (Call.ofImpl (tfheImpl κ) SecretKeyFHE.Alg.Enc
                  (bits (unary κ)) [bits sk, bits (if b = true then μ₁ else μ₀)] : Call (TfheCT κ))).eval st.ctx =
                (encBaseLaw κ sk).map fun base =>
                  (some (bits (maskCT κ base (if b = true then μ₁ else μ₀))), st.ctx) := by
              dsimp only [Answerable.answer, Call.ofImpl, Drawable.body, AlgCall.ofImpl, DSL.Body.eval]
              rw [hEnc_mask, PMF.map_comp, PMF.bind_map]
              simp only [Function.comp_def, HasBits.fromBits_bits, Option.bind_some, Outs.decodeOuts,
                DSL.Body.reply, DSL.Body.eval]
              exact PMF.bind_pure_comp _ _
            rw [heval_body, PMF.map_comp]
            constructor
            · intro r hr
              rw [PMF.mem_support_map_iff] at hr
              obtain ⟨base, _, rfl⟩ := hr
              refine ⟨hcont, hfault, hext, log0, log1 ++ [(q, bits (maskCT κ base (if b = true then μ₁ else μ₀)))], ?_⟩
              simp [Ctx.record, horacles]
            · rw [PMF.map_comp]
              simp only [tfheLiveOracle, ↓reduceIte, hdec, hπ, hemp, Bool.not_true, Bool.not_false]
              congr 1; funext base
              simp only [Function.comp_apply, π, Ctx.record, horacles, List.modify]
              cases log1 <;> rfl
          · rw [if_neg hemp]
            simp only [DSL.Body.invalid, DSL.Body.eval, PMF.pure_map]
            refine ⟨fun r hr => by rw [PMF.mem_support_pure_iff] at hr; subst hr; exact ⟨hcont, hfault, hext, log0, log1, horacles⟩, ?_⟩
            have hne : log1.isEmpty = false := Bool.eq_false_iff.mpr hemp
            simp [tfheLiveOracle, hdec, hπ, hne]
    have hInv0 : Inv s0 := ⟨rfl, rfl, rfl, [], [], rfl⟩
    have hbisim := lawA_map_state A.machine (handler (α := Unit) (ops := 3))
      (tfheLiveOracle κ (encBaseLaw κ sk) b) π Inv
      (fun q s hs => (hInv_step q s hs).1) (fun q s hs => (hInv_step q s hs).2)
      A.time (A.machine.initialConfig (tfhePub κ evk)) s0 hInv0
    have hInv_fin : ∀ r ∈ (A.runWith (handler (α := Unit) (ops := 3)) (tfhePub κ evk) s0).support,
        Inv r.2 := by
      intro r hr
      have h1 : A.runWith (handler (α := Unit) (ops := 3)) (tfhePub κ evk) s0 =
          (lawA A.machine (handler (α := Unit) (ops := 3)) A.time
            (A.machine.initialConfig (tfhePub κ evk)) s0).map (fun p => (p.1.tapes.output, p.2)) := by
        unfold Machine.runWith lawA
        rw [MultiTapePTM.runOracle_eq_map, ProbOracleComp.runWith_map]; rfl
      rw [h1, PMF.mem_support_map_iff] at hr
      obtain ⟨p, hp, rfl⟩ := hr
      exact lawA_inv A.machine (handler (α := Unit) (ops := 3)) Inv A.time
        (fun o q s _ hs r hr => (hInv_step (o, q) s hs).1 r hr) A.time
        (A.machine.initialConfig (tfhePub κ evk)) s0 hInv0
        (fun o => by simp [MultiTapeMachine.initialConfig]) p hp
    have hbind_eq :
        ((A.runWith (handler (α := Unit) (ops := 3)) (tfhePub κ evk) s0).bind
          fun o => match o.2.cont with
            | .receive k => (Prog.drain (k o.1) [] o.2.ctx).map fun e => ⟨o.1, e.1, e.2⟩
            | p => PMF.pure ⟨o.1, p, o.2.ctx⟩).map
          (fun r => (r.violated, r.ctx.faulted, Result.guess b r)) =
        (A.runWith (handler (α := Unit) (ops := 3)) (tfhePub κ evk) s0).map
          (fun o => ((π o.2).2.2, false, o.1 == [true])) := by
      rw [PMF.map_bind, ← PMF.bind_pure_comp]
      apply PMF.bind_congr_on_support; intro o ho
      obtain ⟨hcont, hfault, _, _, _, _⟩ := hInv_fin o ho
      simp only [hcont, PMF.pure_map, Result.violated, Result.guess, hfault,
        Bool.false_eq_true, ↓reduceIte, Function.comp_apply, π]
    rw [hbind_eq]
    have hrun_bisim :
        (A.runWith (handler (α := Unit) (ops := 3)) (tfhePub κ evk) s0).map (fun o => (o.1, π o.2)) =
        A.runWith (tfheLiveOracle κ (encBaseLaw κ sk) b) (tfhePub κ evk) (0, false, false) := by
      have hπ0 : π s0 = (0, false, false) := rfl
      rw [← hπ0]
      unfold Machine.runWith
      have hA1 : ProbOracleComp.runWith (handler (α := Unit) (ops := 3))
            (A.machine.runOracle A.time (tfhePub κ evk)) s0 =
          (lawA A.machine (handler (α := Unit) (ops := 3)) A.time
            (A.machine.initialConfig (tfhePub κ evk)) s0).map (fun p => (p.1.tapes.output, p.2)) := by
        unfold lawA; rw [MultiTapePTM.runOracle_eq_map, ProbOracleComp.runWith_map]; rfl
      have hA2 : ProbOracleComp.runWith (tfheLiveOracle κ (encBaseLaw κ sk) b)
            (A.machine.runOracle A.time (tfhePub κ evk)) (π s0) =
          (lawA A.machine (tfheLiveOracle κ (encBaseLaw κ sk) b) A.time
            (A.machine.initialConfig (tfhePub κ evk)) (π s0)).map (fun p => (p.1.tapes.output, p.2)) := by
        unfold lawA; rw [MultiTapePTM.runOracle_eq_map, ProbOracleComp.runWith_map]; rfl
      rw [hA1, hA2, PMF.map_comp, ← hbisim, PMF.map_comp]
      rfl
    have hproj := congrArg (PMF.map fun res : Bits × (ℕ × Bool × Bool) => (res.2.2.2, false, res.1 == [true])) hrun_bisim
    rw [PMF.map_comp] at hproj
    exact hproj
  -- Evaluate `Prog.advance` for `KeyGen`
  have hadv : Prog.advance (tfheIndCPAProg κ b) { ext := E } =
      (keyGenLaw κ).map fun p =>
        ([bits p.2], Prog.done (),
          { ext := E, oracles := [⟨false, encBody p.1, true, []⟩, ⟨false, chalBody p.1, true, []⟩] }) := by
    unfold tfheIndCPAProg
    dsimp only [Call.ofImpl, Drawable.prog, AlgCall.ofImpl, Prog.advance]
    rw [tfheImpl_run_keyGen_eq, PMF.map_comp, PMF.bind_map, ← PMF.bind_pure_comp]
    apply PMF.bind_congr_on_support; intro p _
    simp only [Function.comp_apply, HasBits.fromBits_bits, Option.bind_some, Outs.decodeOuts,
      Option.map_some, List.getD_cons_zero, List.getD_cons_succ, Prog.give, Prog.advance,
      PMF.pure_map, List.nil_append]
    rfl
  unfold Prog.run
  rw [hadv, PMF.map_bind, PMF.bind_map]
  apply PMF.bind_congr_on_support; intro p _
  dsimp only [Function.comp_apply]
  have hinst : Prog.instanceWord [bits (unary κ), bits p.2] = tfhePub κ p.2 := rfl
  rw [hinst]
  refine Eq.trans ?_ (hGame_run p.1 p.2)
  congr 1
  apply PMF.bind_congr_on_support; intro o _
  cases o.2.cont <;> rfl

/-- Hybrid acceptance probabilities (`H0`: real `GeneralCircularRLWE`, `H1`: uniform `(evk, bases)`). -/
noncomputable def tfheH0 (κ : ℕ) (b : Bool) (A : Machine 3) : ℝ :=
  (((GeneralCircularRLWE.pairSampleLaw (tfheBkComp κ) (tfheLweComp κ) (tfheBkShift κ) (tfheLweShift κ)).bind fun pair =>
      let eb := extractTfhe κ pair
      (A.runWith (tfheDetOracle κ b) (tfhePub κ eb.1) ⟨eb.1, 0, false, eb.2⟩).map Prod.fst)
    [true]).toReal

noncomputable def tfheH1 (κ : ℕ) (b : Bool) (A : Machine 3) : ℝ :=
  (((PMF.uniformOfFintype (TfheEvk κ × (Fin (tfheEncQueries κ + 1) → TfheCT κ))).bind fun eb =>
      (A.runWith (tfheDetOracle κ b) (tfhePub κ eb.1) ⟨eb.1, 0, false, eb.2⟩).map Prod.fst)
    [true]).toReal

/-- Exact guess probability of any admissible `A` in `tfheIndCPAProg` equals `tfheH0`. -/
theorem tfheIndCPA_guessProb (κ : ℕ) (b : Bool) (A : Machine 3) (I : OracleImpl Oracle.none.ops)
    (hadm : (tfheIndCPAProg κ b).Admissible (bits (unary κ)) A (Ext.of Oracle.none I)) :
    Prog.guessProb (fun b => tfheIndCPAProg κ b) (bits (unary κ)) A b (Ext.of Oracle.none I) =
      tfheH0 κ b A := by
  have heq := tfheIndCPA_run_eq κ b A I
  -- Extract `hNoViol` for every `(sk, evk)` in the support of `keyGenLaw κ`
  have hNoViol_all : ∀ p ∈ (keyGenLaw κ).support,
      ∀ res ∈ (A.runWith (tfheLiveOracle κ (encBaseLaw κ p.1) b) (tfhePub κ p.2) (0, false, false)).support,
        res.2.2.2 = false := by
    intro p hp res hres
    have hmem : (res.2.2.2, false, res.1 == [true]) ∈
        (((tfheIndCPAProg κ b).run (bits (unary κ)) A (Ext.of Oracle.none I)).map
          (fun r => (r.violated, r.ctx.faulted, Result.guess b r))).support := by
      rw [heq, PMF.mem_support_bind_iff]
      exact ⟨p, hp, (PMF.mem_support_map_iff _ _ _).mpr ⟨res, hres, rfl⟩⟩
    rw [PMF.mem_support_map_iff] at hmem
    obtain ⟨r, hr, htuple⟩ := hmem
    have hv := hadm r hr
    have h1 := congrArg Prod.fst htuple
    dsimp only at h1
    rw [hv] at h1; exact h1.symm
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
      (keyGenLaw κ).bind fun p =>
        ((A.runWith (tfheLiveOracle κ (encBaseLaw κ p.1) b) (tfhePub κ p.2) (0, false, false)).map Prod.fst).map
          (fun out => out == [true]) := by
    refine hmap_proj.trans ?_
    apply PMF.bind_congr_on_support; intro p _
    rw [PMF.map_comp, PMF.map_comp]; rfl
  rw [hlhs]
  have hrew :
      ((keyGenLaw κ).bind fun p =>
        ((A.runWith (tfheLiveOracle κ (encBaseLaw κ p.1) b) (tfhePub κ p.2) (0, false, false)).map Prod.fst).map
          (fun out => out == [true])) =
      ((GeneralCircularRLWE.pairSampleLaw (tfheBkComp κ) (tfheLweComp κ) (tfheBkShift κ) (tfheLweShift κ)).bind fun pair =>
        let eb := extractTfhe κ pair
        (A.runWith (tfheDetOracle κ b) (tfhePub κ eb.1) ⟨eb.1, 0, false, eb.2⟩).map Prod.fst).map
        (fun out => out == [true]) := by
    have hdraw :
        ((keyGenLaw κ).bind fun p =>
          (A.runWith (tfheLiveOracle κ (encBaseLaw κ p.1) b) (tfhePub κ p.2) (0, false, false)).map Prod.fst) =
        ((keyGenLaw κ).bind fun p =>
          (sampleList (encBaseLaw κ p.1) (tfheEncQueries κ + 1)).map fun ls =>
            (p.2, fun t : Fin (tfheEncQueries κ + 1) => ls.getD t.val ⟨0, 0⟩)).bind fun eb =>
          (A.runWith (tfheDetOracle κ b) (tfhePub κ eb.1) ⟨eb.1, 0, false, eb.2⟩).map Prod.fst := by
      rw [PMF.bind_bind]
      apply PMF.bind_congr_on_support; intro p hp
      rw [PMF.bind_map, runWith_tfheDrawEarly κ (encBaseLaw κ p.1) b p.2 A _ (hNoViol_all p hp),
        PMF.bind_map]
      rfl
    rw [← PMF.map_bind, hdraw, keyGen_encBases_eq_circTfhe κ, PMF.bind_map]; rfl
  rw [hrew]
  congr 1
  rw [PMF.map_apply, tsum_eq_single ([true] : Bits)]
  · simp
  · intro w hw
    have hne : (w == [true]) = false := beq_false_of_ne hw
    simp [hne]

/-- In Hybrid 1 (uniform `(evk, bases)`), `A`'s acceptance probability is identically independent of `b`. -/
theorem tfheH1_eq (κ : ℕ) (A : Machine 3) : tfheH1 κ true A = tfheH1 κ false A := by
  unfold tfheH1
  refine congrArg (fun μ : PMF Bits => (μ [true]).toReal) ?_
  -- Split `Fin (κ + 1) → TfheCT κ` into `(Fin κ → TfheCT κ) × TfheCT κ`
  let eSplit : ((Fin (tfheEncQueries κ) → TfheCT κ) × TfheCT κ) ≃
      (Fin (tfheEncQueries κ + 1) → TfheCT κ) :=
    { toFun := fun ⟨encB, chal⟩ t => if h : t.val < tfheEncQueries κ then encB ⟨t.val, h⟩ else chal
      invFun := fun f => (fun t => f ⟨t.val, by have := t.isLt; omega⟩, f ⟨tfheEncQueries κ, Nat.lt_succ_self _⟩)
      left_inv := fun ⟨encB, chal⟩ => by
        apply Prod.ext
        · funext t; simp [t.isLt]
        · simp
      right_inv := fun f => by
        funext t
        by_cases h : t.val < tfheEncQueries κ
        · simp [h]
        · have heq : t = ⟨tfheEncQueries κ, Nat.lt_succ_self _⟩ := Fin.ext (by dsimp only; have := t.isLt; omega)
          simp [h, heq] }
  rw [← PMF.uniformOfFintype_prod, ← map_uniform_equiv eSplit, ← PMF.uniformOfFintype_prod]
  simp only [PMF.bind_bind, PMF.bind_map, Function.comp_def]
  apply PMF.bind_congr_on_support; intro evk _
  apply PMF.bind_congr_on_support; intro encB _
  have h1 : ∀ b : Bool,
      (A.runWith (tfheChalLiveOracle κ (PMF.uniformOfFintype (TfheCT κ)) b) (tfhePub κ evk)
        ⟨evk, 0, false, eSplit (encB, ⟨0, 0⟩)⟩).map Prod.fst =
      (PMF.uniformOfFintype (TfheCT κ)).bind (fun chal =>
        (A.runWith (tfheDetOracle κ b) (tfhePub κ evk) ⟨evk, 0, false, eSplit (encB, chal)⟩).map Prod.fst) := fun b => by
    have hA : ∀ {σ : Type} (oracle : Fin 3 × List Bool → StateT σ PMF (List Bool)) (s : σ),
        (A.runWith oracle (tfhePub κ evk) s).map Prod.fst =
          ((lawA A.machine oracle A.time (A.machine.initialConfig (tfhePub κ evk)) s).map Prod.fst).map
            (fun c => c.tapes.output) := by
      intro σ oracle s
      unfold Machine.runWith lawA
      rw [MultiTapePTM.runOracle_eq_map, ProbOracleComp.runWith_map, PMF.map_comp, PMF.map_comp]; rfl
    rw [hA]
    have hdraw := lawA_tfhe_chalDrawEarly A.machine κ (PMF.uniformOfFintype (TfheCT κ)) b evk encB
      A.time (A.machine.initialConfig (tfhePub κ evk)) 0
    have hbase : eSplit (encB, ⟨0, 0⟩) =
        (fun chal t => if h : t.val < tfheEncQueries κ then encB ⟨t.val, h⟩ else chal) ⟨0, 0⟩ := rfl
    rw [hbase, hdraw, PMF.map_bind]
    apply PMF.bind_congr_on_support; intro chal _
    exact (hA _ _).symm
  rw [← h1 true, ← h1 false, tfheChalLiveOracle_uniform_indep]

/-! ## 3. Fixed-length session encoding, poly-time oracle handlers, and guarded routines -/

/-- Exact fixed bit length of `bits (evk : TfheEvk κ)`. -/
def tfheEvkBitLen (κ : ℕ) : ℕ :=
  (2 * (tfheN κ * (2 * tfheW κ)) * tfheRingN κ +
    tfheRingN κ * tfheW κ * (tfheN κ + 1)) * tfheW κ

/-- Exact fixed bit length of `tfhePub κ evk = encodeTuple [bits (unary κ), bits evk]`. -/
def tfheIndCPAPubLen (κ : ℕ) : ℕ :=
  (2 * κ + 1) + (2 * tfheEvkBitLen κ + 1)

/-- Exact fixed bit length of `bits (ct : TfheCT κ)`. -/
def tfheCtBitLen (κ : ℕ) : ℕ :=
  (tfheN κ + 1) * tfheW κ

/-- Exact fixed bit length of `encTfheSession κ s`. -/
def tfheStateLen (κ : ℕ) : ℕ :=
  tfheIndCPAPubLen κ + tfheW κ + 1 + (tfheEncQueries κ + 1) * tfheCtBitLen κ

/-- Maximum query length across valid queries (`EncO`: 1, `Challenge`: 6). -/
def tfheEncOQueryLen : ℕ := 1
def tfheChalQueryLen : ℕ := 6

/-- Exact answer length for both `EncO` and `Challenge`. -/
def tfheAnsLen (κ : ℕ) : ℕ := tfheCtBitLen κ

/-- Flattened natural-number coefficients of `bases : Fin (κ + 1) → TfheCT κ`. -/
def basesCoeffs {κ : ℕ} (bases : Fin (tfheEncQueries κ + 1) → TfheCT κ) : List ℕ :=
  (List.finRange (tfheEncQueries κ + 1)).flatMap fun t =>
    (List.ofFn fun i => ((bases t).a i).val) ++ [(bases t).b.val]

/-- Fixed-length encoding of `TfheSession κ` with exact prefix `tfhePub κ s.evk`. -/
def encTfheSession (κ : ℕ) (s : TfheSession κ) : Bits :=
  tfhePub κ s.evk ++ fixedNat (tfheW κ) s.encCount ++ [s.spent] ++
    fixedNatList (tfheW κ) (basesCoeffs s.bases)

private theorem length_frame_word (w : List Bool) : (frame w).length = 2 * w.length + 1 := by
  induction w with
  | nil => rfl
  | cons b w ih => simp [frame, ih]; omega

private theorem encodeTuple_two (a b : List Bool) :
    encodeTuple [a, b] = frame a ++ (frame b ++ []) := rfl

private theorem bits_tfheEvk {κ : ℕ} (evk : TfheEvk κ) :
    bits evk = fixedNatList (tfheW κ) (evkCoeffs evk) := by
  dsimp only [bits, HasBits.enc, instHasBitsTfheEvk]
  exact congrFun (Function.Embedding.coeFn_mk _ _) evk

theorem length_bits_tfheEvk {κ : ℕ} (evk : TfheEvk κ) :
    (bits evk).length = tfheEvkBitLen κ := by
  rw [bits_tfheEvk, length_fixedNatList, evkCoeffs_length]
  unfold tfheEvkBitLen; ring

theorem length_tfhePub (κ : ℕ) (evk : TfheEvk κ) :
    (tfhePub κ evk).length = tfheIndCPAPubLen κ := by
  unfold tfhePub tfheIndCPAPubLen
  rw [encodeTuple_two, List.append_nil, List.length_append, length_frame_word, length_frame_word,
    bits_unary, List.length_replicate, length_bits_tfheEvk]

theorem length_bits_tfheCT {κ : ℕ} (ct : TfheCT κ) :
    (bits ct).length = tfheCtBitLen κ := by
  change (fixedNatList (tfheW κ) ((List.ofFn fun i => (ct.a i).val) ++ [ct.b.val])).length = _
  rw [length_fixedNatList, List.length_append, List.length_ofFn, List.length_singleton]
  rfl

private theorem length_basesCoeffs {κ : ℕ} (bases : Fin (tfheEncQueries κ + 1) → TfheCT κ) :
    (basesCoeffs bases).length = (tfheEncQueries κ + 1) * (tfheN κ + 1) := by
  unfold basesCoeffs
  rw [List.length_flatMap]
  have hm : ((List.finRange (tfheEncQueries κ + 1)).map fun t =>
      ((List.ofFn fun i => ((bases t).a i).val) ++ [(bases t).b.val]).length) =
      List.replicate (tfheEncQueries κ + 1) (tfheN κ + 1) :=
    List.ext_getElem (by simp) (by intro i _ _; simp)
  rw [hm, List.sum_replicate, smul_eq_mul]

theorem length_encTfheSession (κ : ℕ) (s : TfheSession κ) :
    (encTfheSession κ s).length = tfheStateLen κ := by
  unfold encTfheSession tfheStateLen tfheCtBitLen
  rw [List.length_append, List.length_append, List.length_append,
    length_tfhePub, length_fixedNat, List.length_singleton, length_fixedNatList,
    length_basesCoeffs]
  ring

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
      frame (bits (unary κ)) ++
        (frame (bits s.evk) ++ (fixedNat (tfheW κ) s.encCount ++
          ([s.spent] ++ fixedNatList (tfheW κ) (basesCoeffs s.bases)))) := by
    unfold encTfheSession tfhePub
    have ht : encodeTuple [bits (unary κ), bits s.evk] =
        frame (bits (unary κ)) ++ frame (bits s.evk) := by
      rw [encodeTuple_two, List.append_nil]
    rw [ht, List.append_assoc, List.append_assoc, List.append_assoc]
  rw [h, countLeadingTrues_frame_unary]
  exact Nat.mul_div_cancel_left κ (by decide)

private theorem tfheEncQueries_lt_Q (κ : ℕ) : tfheEncQueries κ < 2 ^ tfheW κ := by
  have h1 : κ + 1 < 2 ^ Nat.size (κ + 1) := Nat.lt_size_self (κ + 1)
  have h2 : 2 ^ Nat.size (κ + 1) ≤ 2 ^ tfheW κ :=
    Nat.pow_le_pow_right (by decide) (by unfold tfheW; omega)
  unfold tfheEncQueries; omega

/-- Slice the `idx`-th ciphertext from `fixedNatList W (basesCoeffs bases)`. -/
private theorem basesBits_slice {κ : ℕ} (bases : Fin (tfheEncQueries κ + 1) → TfheCT κ)
    (idx : Fin (tfheEncQueries κ + 1)) :
    ((fixedNatList (tfheW κ) (basesCoeffs bases)).drop (idx.val * tfheCtBitLen κ)).take (tfheCtBitLen κ) =
      bits (bases idx) := by
  have hbits_ct : ∀ ct : TfheCT κ,
      bits ct = fixedNatList (tfheW κ) ((List.ofFn fun i => (ct.a i).val) ++ [ct.b.val]) := fun _ => rfl
  have hflat : fixedNatList (tfheW κ) (basesCoeffs bases) =
      (List.finRange (tfheEncQueries κ + 1)).flatMap fun t => bits (bases t) := by
    unfold fixedNatList basesCoeffs
    rw [List.flatMap_assoc]
    congr 1
  rw [hflat]
  have hsplit : ∀ (l : List (Fin (tfheEncQueries κ + 1))) (j : ℕ) (hj : j < l.length),
      ((l.flatMap fun t => bits (bases t)).drop (j * tfheCtBitLen κ)).take (tfheCtBitLen κ) =
        bits (bases l[j]) := by
    intro l; induction l with
    | nil => intro _ hj; simp at hj
    | cons a as ih =>
      intro j hj
      cases j with
      | zero =>
        simp only [List.flatMap_cons, Nat.zero_mul, List.drop_zero, List.getElem_cons_zero]
        exact List.take_left' (length_bits_tfheCT (bases a))
      | succ j =>
        simp only [List.flatMap_cons, Nat.succ_mul, Nat.add_comm (j * tfheCtBitLen κ) (tfheCtBitLen κ),
          List.getElem_cons_succ]
        rw [← List.drop_drop, List.drop_left' (length_bits_tfheCT (bases a))]
        exact ih j (by simpa using hj)
  have hj : idx.val < (List.finRange (tfheEncQueries κ + 1)).length := by simp [idx.isLt]
  simpa [List.getElem_finRange] using hsplit (List.finRange (tfheEncQueries κ + 1)) idx.val hj

/-- Add plaintext shift for `μ : Bool` to an encoded `TfheCT κ` bitstring. -/
def maskCtBits (κ : ℕ) (ctBits : Bits) (μ : Bool) : Bits :=
  let n := tfheN κ
  let W := tfheW κ
  let Q := tfheQ κ
  let Δ := tfheDelta κ
  let coeffs := decodeFixedNatList (n + 1) W ctBits
  let a := coeffs.take n
  let b := coeffs.getD n 0
  let msgShift := if μ then Δ else Q - Δ
  fixedNatList W (a ++ [(b + msgShift) % Q])

private theorem maskCtBits_spec (κ : ℕ) (ct : TfheCT κ) (μ : Bool) :
    maskCtBits κ (bits ct) μ = bits (maskCT κ ct μ) := by
  have hQpos : 0 < tfheQ κ := by unfold tfheQ; positivity
  have hct_dec : decodeFixedNatList (tfheN κ + 1) (tfheW κ) (bits ct) =
      (List.ofFn fun i => (ct.a i).val) ++ [ct.b.val] := by
    have hb : bits ct = fixedNatList (tfheW κ) ((List.ofFn fun i => (ct.a i).val) ++ [ct.b.val]) := by
      unfold HasBits.bits; rfl
    rw [hb]
    have hlen : ((List.ofFn fun i : Fin (tfheN κ) => (ct.a i).val) ++ [ct.b.val]).length = tfheN κ + 1 := by simp
    rw [← hlen]
    exact decodeFixedNatList_fixedNatList _ fun x hx => by
      rcases List.mem_append.mp hx with hx | hx
      · obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hx; exact (ct.a i).val_lt
      · simp only [List.mem_singleton] at hx; subst hx; exact ct.b.val_lt
  have htake : ((List.ofFn fun i : Fin (tfheN κ) => (ct.a i).val) ++ [ct.b.val]).take (tfheN κ) =
      List.ofFn fun i => (ct.a i).val := List.take_left' (by simp)
  have hbget : ((List.ofFn fun i : Fin (tfheN κ) => (ct.a i).val) ++ [ct.b.val]).getD (tfheN κ) 0 = ct.b.val := by
    rw [List.getD_eq_getElem _ _ (by simp), List.getElem_append_right (by simp)]; simp
  unfold maskCtBits
  dsimp only
  rw [hct_dec, htake, hbget]
  change fixedNatList (tfheW κ) _ = fixedNatList (tfheW κ) _
  congr 1; congr 1; congr 1
  unfold maskCT
  dsimp only
  rw [ZMod.val_add, ZMod.val_natCast, Nat.add_mod_mod]

/-- Pure deterministic handler function for `EncO` (channel `1`): `(q, st) ↦ (ans, st')`. -/
def tfheEncOFn (p : Bits × Bits) : Bits × Bits :=
  let q := p.1
  let st := p.2
  let κ := countLeadingTrues st / 2
  let pubLen := tfheIndCPAPubLen κ
  let W := tfheW κ
  let pub := st.take pubLen
  let rest := st.drop pubLen
  let encCount := BitString.binaryValue (rest.take W)
  let afterCount := rest.drop W
  let spent := afterCount.getD 0 false
  let basesBits := afterCount.drop 1
  if q.length == 1 && encCount < tfheEncQueries κ then
    let ctLen := tfheCtBitLen κ
    let ctBits := (basesBits.drop (encCount * ctLen)).take ctLen
    let μ := q.getD 0 false
    (maskCtBits κ ctBits μ, pub ++ fixedNat W (encCount + 1) ++ [spent] ++ basesBits)
  else
    ([], st)

/-- Check that `q` is a valid `bits (μ₀, μ₁)` query (`[true, μ₀, false, true, μ₁, false]`). -/
def checkTfheChalQuery (q : Bits) : Bool :=
  decide (q.length = 6) &&
  q.getD 0 false && !(q.getD 2 true) && q.getD 3 false && !(q.getD 5 true)

private theorem checkTfheChalQuery_iff (q : Bits) :
    checkTfheChalQuery q = true ↔ ∃ μ₀ μ₁ : Bool, q = bits (μ₀, μ₁) := by
  constructor
  · intro h
    simp only [checkTfheChalQuery, Bool.and_eq_true, decide_eq_true_eq, Bool.not_eq_true'] at h
    rcases h with ⟨⟨⟨⟨hlen, h0⟩, h2⟩, h3⟩, h5⟩
    rcases q with _ | ⟨a0, _ | ⟨a1, _ | ⟨a2, _ | ⟨a3, _ | ⟨a4, _ | ⟨a5, tl⟩⟩⟩⟩⟩⟩ <;> simp at hlen
    cases tl with
    | cons _ _ => simp at hlen
    | nil =>
      simp only [List.getD_cons_zero, List.getD_cons_succ] at h0 h2 h3 h5
      subst h0; subst h2; subst h3; subst h5
      exact ⟨a1, a4, rfl⟩
  · rintro ⟨μ₀, μ₁, rfl⟩
    change checkTfheChalQuery [true, μ₀, false, true, μ₁, false] = true
    rfl

/-- Pure deterministic handler function for `Challenge` (channel `2`): `(q, st) ↦ (ans, st')`. -/
def tfheChalFn (b : Bool) (p : Bits × Bits) : Bits × Bits :=
  let q := p.1
  let st := p.2
  let κ := countLeadingTrues st / 2
  let pubLen := tfheIndCPAPubLen κ
  let W := tfheW κ
  let pub := st.take pubLen
  let rest := st.drop pubLen
  let countBits := rest.take W
  let afterCount := rest.drop W
  let spent := afterCount.getD 0 false
  let basesBits := afterCount.drop 1
  if !spent && checkTfheChalQuery q then
    let ctLen := tfheCtBitLen κ
    let ctBits := (basesBits.drop (tfheEncQueries κ * ctLen)).take ctLen
    let μ := if b then q.getD 4 false else q.getD 1 false
    (maskCtBits κ ctBits μ, pub ++ countBits ++ [true] ++ basesBits)
  else
    ([], st)

theorem tfheEncOFn_spec (κ : ℕ) (q : Bits) (s : TfheSession κ) (hs : s.encCount ≤ tfheEncQueries κ) :
    tfheEncOFn (q, encTfheSession κ s) =
      match fromBits (α := Bool) q with
      | some μ =>
        if h : s.encCount < tfheEncQueries κ then
          (bits (maskCT κ (s.bases ⟨s.encCount, by omega⟩) μ),
           encTfheSession κ { s with encCount := s.encCount + 1 })
        else ([], encTfheSession κ s)
      | none => ([], encTfheSession κ s) := by
  have hκ : countLeadingTrues (encTfheSession κ s) / 2 = κ := countLeadingTrues_encTfheSession κ s
  have hpubLen : (tfhePub κ s.evk).length = tfheIndCPAPubLen κ := length_tfhePub κ s.evk
  have htake_pub : (encTfheSession κ s).take (tfheIndCPAPubLen κ) = tfhePub κ s.evk := by
    unfold encTfheSession; rw [List.append_assoc, List.append_assoc, List.take_left' hpubLen]
  have hdrop_pub : (encTfheSession κ s).drop (tfheIndCPAPubLen κ) =
      fixedNat (tfheW κ) s.encCount ++ ([s.spent] ++ fixedNatList (tfheW κ) (basesCoeffs s.bases)) := by
    unfold encTfheSession; rw [List.append_assoc, List.append_assoc, List.drop_left' hpubLen]
  have hcnt_bits : ((encTfheSession κ s).drop (tfheIndCPAPubLen κ)).take (tfheW κ) =
      fixedNat (tfheW κ) s.encCount := by
    rw [hdrop_pub, List.take_left' (length_fixedNat _ _)]
  have hcnt_val : BitString.binaryValue (((encTfheSession κ s).drop (tfheIndCPAPubLen κ)).take (tfheW κ)) =
      s.encCount := by
    rw [hcnt_bits]
    exact binaryValue_fixedNat_of_lt (lt_of_le_of_lt hs (tfheEncQueries_lt_Q κ))
  have hafter : ((encTfheSession κ s).drop (tfheIndCPAPubLen κ)).drop (tfheW κ) =
      [s.spent] ++ fixedNatList (tfheW κ) (basesCoeffs s.bases) := by
    rw [hdrop_pub, List.drop_left' (length_fixedNat _ _)]
  have hspent : (((encTfheSession κ s).drop (tfheIndCPAPubLen κ)).drop (tfheW κ)).getD 0 false = s.spent := by
    rw [hafter]; rfl
  have hbases : (((encTfheSession κ s).drop (tfheIndCPAPubLen κ)).drop (tfheW κ)).drop 1 =
      fixedNatList (tfheW κ) (basesCoeffs s.bases) := by
    rw [hafter]; rfl
  cases hdec : fromBits (α := Bool) q with
  | none =>
    have hne1 : (q.length == 1) = false := by
      cases q with
      | nil => rfl
      | cons a tl =>
        cases tl with
        | nil =>
          have : fromBits (α := Bool) [a] = some a := HasBits.fromBits_bits a
          rw [this] at hdec; cases hdec
        | cons _ _ => rfl
    unfold tfheEncOFn; dsimp only
    rw [hκ, hcnt_val, hne1]; simp
  | some μ =>
    have hq_eq : q = [μ] := (HasBits.fromBits_eq_some.mp hdec).symm
    subst hq_eq
    unfold tfheEncOFn; dsimp only
    rw [hκ, htake_pub, hcnt_val, hspent, hbases]
    by_cases hlt : s.encCount < tfheEncQueries κ
    · simp only [List.length_singleton, beq_self_eq_true, hlt, decide_true, Bool.and_self,
        ↓reduceIte, ↓reduceDIte, List.getD_cons_zero]
      rw [basesBits_slice s.bases ⟨s.encCount, by omega⟩, maskCtBits_spec]
      rfl
    · simp only [List.length_singleton, beq_self_eq_true, hlt, decide_false, Bool.and_false,
        Bool.false_eq_true, ↓reduceIte, ↓reduceDIte]

theorem tfheChalFn_spec (κ : ℕ) (b : Bool) (q : Bits) (s : TfheSession κ) :
    tfheChalFn b (q, encTfheSession κ s) =
      match fromBits (α := Bool × Bool) q with
      | some (μ₀, μ₁) =>
        if !s.spent then
          (bits (maskCT κ (s.bases ⟨tfheEncQueries κ, Nat.lt_succ_self _⟩) (if b then μ₁ else μ₀)),
           encTfheSession κ { s with spent := true })
        else ([], encTfheSession κ s)
      | none => ([], encTfheSession κ s) := by
  have hκ : countLeadingTrues (encTfheSession κ s) / 2 = κ := countLeadingTrues_encTfheSession κ s
  have hpubLen : (tfhePub κ s.evk).length = tfheIndCPAPubLen κ := length_tfhePub κ s.evk
  have htake_pub : (encTfheSession κ s).take (tfheIndCPAPubLen κ) = tfhePub κ s.evk := by
    unfold encTfheSession; rw [List.append_assoc, List.append_assoc, List.take_left' hpubLen]
  have hdrop_pub : (encTfheSession κ s).drop (tfheIndCPAPubLen κ) =
      fixedNat (tfheW κ) s.encCount ++ ([s.spent] ++ fixedNatList (tfheW κ) (basesCoeffs s.bases)) := by
    unfold encTfheSession; rw [List.append_assoc, List.append_assoc, List.drop_left' hpubLen]
  have hcnt_bits : ((encTfheSession κ s).drop (tfheIndCPAPubLen κ)).take (tfheW κ) =
      fixedNat (tfheW κ) s.encCount := by
    rw [hdrop_pub, List.take_left' (length_fixedNat _ _)]
  have hafter : ((encTfheSession κ s).drop (tfheIndCPAPubLen κ)).drop (tfheW κ) =
      [s.spent] ++ fixedNatList (tfheW κ) (basesCoeffs s.bases) := by
    rw [hdrop_pub, List.drop_left' (length_fixedNat _ _)]
  have hspent : (((encTfheSession κ s).drop (tfheIndCPAPubLen κ)).drop (tfheW κ)).getD 0 false = s.spent := by
    rw [hafter]; rfl
  have hbases : (((encTfheSession κ s).drop (tfheIndCPAPubLen κ)).drop (tfheW κ)).drop 1 =
      fixedNatList (tfheW κ) (basesCoeffs s.bases) := by
    rw [hafter]; rfl
  cases hdec : fromBits (α := Bool × Bool) q with
  | none =>
    have hchk : checkTfheChalQuery q = false := by
      cases h : checkTfheChalQuery q
      · rfl
      · obtain ⟨μ₀, μ₁, rfl⟩ := (checkTfheChalQuery_iff q).mp h
        simp [HasBits.fromBits_bits] at hdec
    unfold tfheChalFn; dsimp only
    rw [hκ, hspent, hchk]; simp
  | some msg =>
    rcases msg with ⟨μ₀, μ₁⟩
    have hq_eq : q = bits (μ₀, μ₁) := (HasBits.fromBits_eq_some.mp hdec).symm
    have hchk : checkTfheChalQuery q = true := (checkTfheChalQuery_iff q).mpr ⟨μ₀, μ₁, hq_eq⟩
    unfold tfheChalFn; dsimp only
    rw [hκ, htake_pub, hcnt_bits, hspent, hbases, hchk]
    cases hs : s.spent with
    | true => simp
    | false =>
      simp only [Bool.not_false, Bool.and_self, ↓reduceIte]
      have hμ : (if b = true then q.getD 4 false else q.getD 1 false) =
          (if b = true then μ₁ else μ₀) := by
        rw [hq_eq]
        change (if b = true then ([true, μ₀, false, true, μ₁, false] : Bits).getD 4 false
                else ([true, μ₀, false, true, μ₁, false] : Bits).getD 1 false) = _
        cases b <;> rfl
      rw [hμ, basesBits_slice s.bases ⟨tfheEncQueries κ, Nat.lt_succ_self _⟩, maskCtBits_spec]
      rfl

/-! ### Polynomial-time certificates for `tfheEncOFn` and `tfheChalFn b` -/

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

theorem computableInPolyTime_tfheEncOFn :
    ComputableInPolyTime tfheEncOFn (encPair encBits encBits) (encPair encBits encBits) := by
  unfold tfheEncOFn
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
      encIn encUnary := by unfold tfheIndCPAPubLen tfheEvkBitLen; fun_prop
  have hW : ComputableInPolyTime (fun p : Bits × Bits => tfheW (countLeadingTrues p.2 / 2))
      encIn encUnary := by fun_prop
  have hpub := polyBitsTake' hst hpubLen
  have hrest := polyBitsDrop' hst hpubLen
  have hcntBits := polyBitsTake' hrest hW
  have hcntBin : ComputableInPolyTime
      (fun p : Bits × Bits => BitString.binaryValue ((p.2.drop (tfheIndCPAPubLen (countLeadingTrues p.2 / 2))).take (tfheW (countLeadingTrues p.2 / 2))))
      encIn encNat := by fun_prop
  have hqEncBin : ComputableInPolyTime (fun p : Bits × Bits => tfheEncQueries (countLeadingTrues p.2 / 2))
      encIn encNat :=
    (ComputableInPolyTime.of_tidy ComputableTidilyInPolyTime.unary_to_binary).comp hκ
  have hltEnc : ComputableInPolyTime
      (fun p : Bits × Bits => decide (BitString.binaryValue ((p.2.drop (tfheIndCPAPubLen (countLeadingTrues p.2 / 2))).take (tfheW (countLeadingTrues p.2 / 2))) <
        tfheEncQueries (countLeadingTrues p.2 / 2))) encIn encBool := by
    have hlt1 : ComputableInPolyTime
        (fun p : Bits × Bits => decide (BitString.binaryValue ((p.2.drop (tfheIndCPAPubLen (countLeadingTrues p.2 / 2))).take (tfheW (countLeadingTrues p.2 / 2))) + 1 ≤
          tfheEncQueries (countLeadingTrues p.2 / 2))) encIn encBool :=
      ComputableInPolyTime.binary_le' (ComputableInPolyTime.binary_add' hcntBin (ComputableInPolyTime.const 1)) hqEncBin
    exact hlt1
  have hlen1 : ComputableInPolyTime (fun p : Bits × Bits => p.1.length == 1) encIn encBool := by
    have hql := polyBitsLen' hq
    have hd : ComputableInPolyTime (fun p : Bits × Bits => decide (p.1.length = 1)) encIn encBool := by fun_prop
    exact hd
  have hcond : ComputableInPolyTime
      (fun p : Bits × Bits => (p.1.length == 1) &&
        decide (BitString.binaryValue ((p.2.drop (tfheIndCPAPubLen (countLeadingTrues p.2 / 2))).take (tfheW (countLeadingTrues p.2 / 2))) <
          tfheEncQueries (countLeadingTrues p.2 / 2))) encIn encBool := by fun_prop
  -- Cap `encCount` at `κ` in unary for slicing (identical when `encCount < κ`)
  have hcntCap : ComputableInPolyTime
      (fun p : Bits × Bits =>
        min (BitString.binaryValue ((p.2.drop (tfheIndCPAPubLen (countLeadingTrues p.2 / 2))).take (tfheW (countLeadingTrues p.2 / 2))))
          (tfheEncQueries (countLeadingTrues p.2 / 2))) encIn encUnary := by
    have hle := ComputableInPolyTime.binary_le' hcntBin hqEncBin
    have hminBin := ComputableInPolyTime.ite' hle hcntBin hqEncBin
    have hminBin' : ComputableInPolyTime
        (fun p : Bits × Bits => min (BitString.binaryValue ((p.2.drop (tfheIndCPAPubLen (countLeadingTrues p.2 / 2))).take (tfheW (countLeadingTrues p.2 / 2))))
          (tfheEncQueries (countLeadingTrues p.2 / 2))) encIn encNat := by
      convert hminBin using 1; funext p; simp [Nat.min_def]
    exact ComputableInPolyTime.binary_to_unary_bounded hminBin' (by unfold tfheEncQueries; fun_prop)
      (fun p => Nat.min_le_right _ _)
  have hafter := polyBitsDrop' hrest hW
  have hspent := polyBitsGetD' (d := false) hafter (ComputableInPolyTime.const 0)
  have hspentBits : ComputableInPolyTime
      (fun p : Bits × Bits => [(((p.2.drop (tfheIndCPAPubLen (countLeadingTrues p.2 / 2))).drop (tfheW (countLeadingTrues p.2 / 2))).getD 0 false)])
      encIn encBits := by
    have hL : ComputableInPolyTime
        (fun p : Bits × Bits => [(((p.2.drop (tfheIndCPAPubLen (countLeadingTrues p.2 / 2))).drop (tfheW (countLeadingTrues p.2 / 2))).getD 0 false)])
        encIn (encList encBool) := by fun_prop
    exact .of_tidy (ComputableTidilyInPolyTime.listToBits.comp hL.tidy)
  have hbases := polyBitsDrop' hafter (ComputableInPolyTime.const 1)
  have hctLen : ComputableInPolyTime (fun p : Bits × Bits => tfheCtBitLen (countLeadingTrues p.2 / 2))
      encIn encUnary := by unfold tfheCtBitLen; fun_prop
  have hoff : ComputableInPolyTime
      (fun p : Bits × Bits =>
        min (BitString.binaryValue ((p.2.drop (tfheIndCPAPubLen (countLeadingTrues p.2 / 2))).take (tfheW (countLeadingTrues p.2 / 2))))
          (tfheEncQueries (countLeadingTrues p.2 / 2)) * tfheCtBitLen (countLeadingTrues p.2 / 2))
      encIn encUnary := by fun_prop
  have hctSlice := polyBitsTake' (polyBitsDrop' hbases hoff) hctLen
  have hμ := polyBitsGetD' (d := false) hq (ComputableInPolyTime.const 0)
  have hans := polyMaskCtBits hκ hctSlice hμ
  have hcntSucc : ComputableInPolyTime
      (fun p : Bits × Bits => BitString.binaryValue ((p.2.drop (tfheIndCPAPubLen (countLeadingTrues p.2 / 2))).take (tfheW (countLeadingTrues p.2 / 2))) + 1)
      encIn encNat := ComputableInPolyTime.binary_add' hcntBin (ComputableInPolyTime.const 1)
  have hnextCnt : ComputableInPolyTime
      (fun p : Bits × Bits => fixedNat (tfheW (countLeadingTrues p.2 / 2))
        (BitString.binaryValue ((p.2.drop (tfheIndCPAPubLen (countLeadingTrues p.2 / 2))).take (tfheW (countLeadingTrues p.2 / 2))) + 1))
      encIn encBits := computableInPolyTime_fixedNat hW hcntSucc
  have hst' := polyBitsAppend' (polyBitsAppend' (polyBitsAppend' hpub hnextCnt) hspentBits) hbases
  have hfull := ComputableInPolyTime.ite' hcond (hans.prod hst') ((ComputableInPolyTime.const []).prod hst)
  convert hfull using 1
  funext p
  dsimp only
  split_ifs with h
  · simp only [Bool.and_eq_true, decide_eq_true_eq] at h
    have hmin : min (BitString.binaryValue ((p.2.drop (tfheIndCPAPubLen (countLeadingTrues p.2 / 2))).take (tfheW (countLeadingTrues p.2 / 2))))
        (tfheEncQueries (countLeadingTrues p.2 / 2)) =
        BitString.binaryValue ((p.2.drop (tfheIndCPAPubLen (countLeadingTrues p.2 / 2))).take (tfheW (countLeadingTrues p.2 / 2))) :=
      Nat.min_eq_left (le_of_lt h.2)
    rw [hmin]
  · rfl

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
      encIn encUnary := by unfold tfheIndCPAPubLen tfheEvkBitLen; fun_prop
  have hW : ComputableInPolyTime (fun p : Bits × Bits => tfheW (countLeadingTrues p.2 / 2))
      encIn encUnary := by fun_prop
  have hpub := polyBitsTake' hst hpubLen
  have hrest := polyBitsDrop' hst hpubLen
  have hcntBits := polyBitsTake' hrest hW
  have hafter := polyBitsDrop' hrest hW
  have hspent := polyBitsGetD' (d := false) hafter (ComputableInPolyTime.const 0)
  have hbases := polyBitsDrop' hafter (ComputableInPolyTime.const 1)
  have hchk : ComputableInPolyTime (fun p : Bits × Bits => checkTfheChalQuery p.1) encIn encBool := by
    unfold checkTfheChalQuery
    have hql := polyBitsLen' hq
    have hg0 := polyBitsGetD' (d := false) hq (ComputableInPolyTime.const 0)
    have hg2 := polyBitsGetD' (d := true) hq (ComputableInPolyTime.const 2)
    have hg3 := polyBitsGetD' (d := false) hq (ComputableInPolyTime.const 3)
    have hg5 := polyBitsGetD' (d := true) hq (ComputableInPolyTime.const 5)
    fun_prop
  have hcond : ComputableInPolyTime
      (fun p : Bits × Bits => !((((p.2.drop (tfheIndCPAPubLen (countLeadingTrues p.2 / 2))).drop
        (tfheW (countLeadingTrues p.2 / 2))).getD 0 false)) && checkTfheChalQuery p.1)
      encIn encBool := by fun_prop
  have hctLen : ComputableInPolyTime (fun p : Bits × Bits => tfheCtBitLen (countLeadingTrues p.2 / 2))
      encIn encUnary := by unfold tfheCtBitLen; fun_prop
  have hoff : ComputableInPolyTime
      (fun p : Bits × Bits => tfheEncQueries (countLeadingTrues p.2 / 2) * tfheCtBitLen (countLeadingTrues p.2 / 2))
      encIn encUnary := by unfold tfheEncQueries; fun_prop
  have hctSlice := polyBitsTake' (polyBitsDrop' hbases hoff) hctLen
  have hμ : ComputableInPolyTime (fun p : Bits × Bits => if b then p.1.getD 4 false else p.1.getD 1 false)
      encIn encBool := by
    cases b
    · simpa using polyBitsGetD' (d := false) hq (ComputableInPolyTime.const 1)
    · simpa using polyBitsGetD' (d := false) hq (ComputableInPolyTime.const 4)
  have hans := polyMaskCtBits hκ hctSlice hμ
  have hst' := polyBitsAppend' (polyBitsAppend' (polyBitsAppend' hpub hcntBits)
    (ComputableInPolyTime.const [true])) hbases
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

noncomputable def tfheEncOPkg := mkHandlerPkg computableInPolyTime_tfheEncOFn
noncomputable def tfheChalPkg (b : Bool) := mkHandlerPkg (computableInPolyTime_tfheChalFn b)

/-- Shared work-tape count for the three TFHE oracle routines. -/
noncomputable abbrev tfheWorkTapes (b : Bool) : ℕ :=
  max tfheEncOPkg.m (tfheChalPkg b).m

noncomputable def tfheEncOInnerTime (κ : ℕ) : ℕ :=
  tfheEncOPkg.c * (tfheEncOQueryLen + tfheStateLen κ + 1) ^ tfheEncOPkg.e

noncomputable def tfheChalInnerTime (b : Bool) (κ : ℕ) : ℕ :=
  (tfheChalPkg b).c * (tfheChalQueryLen + tfheStateLen κ + 1) ^ (tfheChalPkg b).e

/-- Worst-case step bound `Q(κ)` across all three guarded routines. -/
noncomputable def tfheQTime (b : Bool) (κ : ℕ) : ℕ :=
  max (2 * tfheEncOQueryLen + 2 + tfheEncOInnerTime κ)
      (2 * tfheChalQueryLen + 2 + tfheChalInnerTime b κ)

/-- The three inlined oracle routines (`0`: idle, `1`: guarded `EncO`, `2`: guarded `Challenge`). -/
noncomputable def tfheRoutines (κ : ℕ) (b : Bool) : Fin 3 → Routine (tfheWorkTapes b + 3)
  | ⟨0, _⟩ => idleRoutine (tfheWorkTapes b)
  | ⟨1, _⟩ => guardQueryLen tfheEncOQueryLen
      (padWorkTapes (le_max_left _ _) tfheEncOPkg.tm) (tfheEncOInnerTime κ)
  | ⟨2, _⟩ => guardQueryLen tfheChalQueryLen
      (padWorkTapes (le_max_right _ _) (tfheChalPkg b).tm) (tfheChalInnerTime b κ)

theorem tfhe_handles (κ : ℕ) (b : Bool) (A : Machine 3) :
    Handles A (tfheRoutines κ b) (tfheDetOracle κ b) (encTfheSession κ)
      (fun s => s.encCount ≤ tfheEncQueries κ) (tfheQTime b κ) (tfheAnsLen κ) := by
  refine ⟨?_, ?_, ?_⟩
  · intro o; fin_cases o
    · change 1 ≤ tfheQTime b κ; unfold tfheQTime; omega
    · change 2 * tfheEncOQueryLen + 2 + tfheEncOInnerTime κ ≤ tfheQTime b κ
      exact le_max_left _ _
    · change 2 * tfheChalQueryLen + 2 + tfheChalInnerTime b κ ≤ tfheQTime b κ
      exact le_max_right _ _
  · intro o q s _ hs
    fin_cases o
    · simp only [tfheDetOracle, Fin.val_zero, zero_ne_one, show (0 : ℕ) ≠ 2 by decide, ↓reduceIte, PMF.pure_map]
      exact idleRoutine_runs _ _
    · by_cases hlen : q.length ≤ tfheEncOQueryLen
      · have htot : q.length + (encTfheSession κ s).length ≤ tfheEncOQueryLen + tfheStateLen κ := by
          rw [length_encTfheSession]; omega
        have hinner := padWorkTapes_runs (le_max_left tfheEncOPkg.m (tfheChalPkg b).m) tfheEncOPkg.tm
          (tfheEncOInnerTime κ) q (tfheEncOFn (q, encTfheSession κ s)).1 (encTfheSession κ s)
          (tfheEncOFn (q, encTfheSession κ s)).2
          (tfheEncOPkg.runs (tfheEncOQueryLen + tfheStateLen κ) q (encTfheSession κ s) htot)
        have hguard := guardQueryLen_runs_short tfheEncOQueryLen
          (padWorkTapes (le_max_left tfheEncOPkg.m (tfheChalPkg b).m) tfheEncOPkg.tm) (tfheEncOInnerTime κ)
          q (encTfheSession κ s) (tfheEncOFn (q, encTfheSession κ s)).1
          (tfheEncOFn (q, encTfheSession κ s)).2 hlen hinner
        rw [tfheEncOFn_spec κ q s hs] at hguard
        change (guardQueryLen tfheEncOQueryLen
          (padWorkTapes (le_max_left tfheEncOPkg.m (tfheChalPkg b).m) tfheEncOPkg.tm)
          (tfheEncOInnerTime κ)).Runs (layout q [] (encTfheSession κ s)) _
        unfold tfheDetOracle
        simp only [Fin.val_one, ↓reduceIte]
        cases hdec : fromBits (α := Bool) q with
        | none => rw [hdec] at hguard; simpa [PMF.pure_map] using hguard
        | some μ =>
          rw [hdec] at hguard
          by_cases hlt : s.encCount < tfheEncQueries κ <;> simpa [hlt, PMF.pure_map] using hguard
      · have hlong : tfheEncOQueryLen < q.length := by omega
        have hdec_none : fromBits (α := Bool) q = none := by
          cases hdec : fromBits (α := Bool) q with
          | none => rfl
          | some μ =>
            have hq : q = [μ] := (HasBits.fromBits_eq_some.mp hdec).symm
            subst hq; simp [tfheEncOQueryLen] at hlong
        have hguard := guardQueryLen_runs_long tfheEncOQueryLen
          (padWorkTapes (le_max_left tfheEncOPkg.m (tfheChalPkg b).m) tfheEncOPkg.tm) (tfheEncOInnerTime κ)
          q (encTfheSession κ s) hlong
        change (guardQueryLen tfheEncOQueryLen
          (padWorkTapes (le_max_left tfheEncOPkg.m (tfheChalPkg b).m) tfheEncOPkg.tm)
          (tfheEncOInnerTime κ)).Runs (layout q [] (encTfheSession κ s)) _
        simpa [tfheDetOracle, hdec_none, PMF.pure_map] using hguard
    · by_cases hlen : q.length ≤ tfheChalQueryLen
      · have htot : q.length + (encTfheSession κ s).length ≤ tfheChalQueryLen + tfheStateLen κ := by
          rw [length_encTfheSession]; omega
        have hinner := padWorkTapes_runs (le_max_right tfheEncOPkg.m (tfheChalPkg b).m)
          (tfheChalPkg b).tm (tfheChalInnerTime b κ) q
          (tfheChalFn b (q, encTfheSession κ s)).1 (encTfheSession κ s)
          (tfheChalFn b (q, encTfheSession κ s)).2
          ((tfheChalPkg b).runs (tfheChalQueryLen + tfheStateLen κ) q (encTfheSession κ s) htot)
        have hguard := guardQueryLen_runs_short tfheChalQueryLen
          (padWorkTapes (le_max_right tfheEncOPkg.m (tfheChalPkg b).m) (tfheChalPkg b).tm) (tfheChalInnerTime b κ)
          q (encTfheSession κ s) (tfheChalFn b (q, encTfheSession κ s)).1
          (tfheChalFn b (q, encTfheSession κ s)).2 hlen hinner
        rw [tfheChalFn_spec κ b q s] at hguard
        change (guardQueryLen tfheChalQueryLen
          (padWorkTapes (le_max_right tfheEncOPkg.m (tfheChalPkg b).m) (tfheChalPkg b).tm)
          (tfheChalInnerTime b κ)).Runs (layout q [] (encTfheSession κ s)) _
        unfold tfheDetOracle
        simp only [Fin.val_two, show (2 : ℕ) ≠ 1 by decide, ↓reduceIte]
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
        have hguard := guardQueryLen_runs_long tfheChalQueryLen
          (padWorkTapes (le_max_right tfheEncOPkg.m (tfheChalPkg b).m) (tfheChalPkg b).tm) (tfheChalInnerTime b κ)
          q (encTfheSession κ s) hlong
        change (guardQueryLen tfheChalQueryLen
          (padWorkTapes (le_max_right tfheEncOPkg.m (tfheChalPkg b).m) (tfheChalPkg b).tm)
          (tfheChalInnerTime b κ)).Runs (layout q [] (encTfheSession κ s)) _
        simpa [tfheDetOracle, hdec_none, PMF.pure_map] using hguard
  · intro o q s _ hs r hr
    unfold tfheDetOracle at hr
    by_cases h1 : o.val = 1
    · simp only [h1, ↓reduceIte] at hr
      cases hdec : fromBits (α := Bool) q with
      | none => rw [hdec, PMF.mem_support_pure_iff] at hr; subst hr; exact ⟨hs, Nat.zero_le _⟩
      | some μ =>
        rw [hdec] at hr
        by_cases hlt : s.encCount < tfheEncQueries κ
        · simp only [hlt, ↓reduceDIte, PMF.mem_support_pure_iff] at hr; subst hr
          exact ⟨by dsimp; omega, (length_bits_tfheCT _).le⟩
        · simp only [hlt, ↓reduceDIte, PMF.mem_support_pure_iff] at hr; subst hr
          exact ⟨hs, Nat.zero_le _⟩
    · by_cases h2 : o.val = 2
      · simp only [h1, ↓reduceIte] at hr
        simp only [h2, ↓reduceIte] at hr
        cases hdec : fromBits (α := Bool × Bool) q with
        | none => rw [hdec, PMF.mem_support_pure_iff] at hr; subst hr; exact ⟨hs, Nat.zero_le _⟩
        | some msg =>
          rcases msg with ⟨μ₀, μ₁⟩
          rw [hdec] at hr
          cases hsp : s.spent with
          | false =>
            simp only [hsp, Bool.not_false, ↓reduceIte, PMF.mem_support_pure_iff] at hr; subst hr
            exact ⟨hs, (length_bits_tfheCT _).le⟩
          | true =>
            simp only [hsp, Bool.not_true, Bool.false_eq_true, ↓reduceIte, PMF.mem_support_pure_iff] at hr
            subst hr; exact ⟨hs, Nat.zero_le _⟩
      · simp only [h1, h2, ↓reduceIte, PMF.mem_support_pure_iff] at hr; subst hr
        exact ⟨hs, Nat.zero_le _⟩

/-! ## 4. Deterministic preprocessor (`GeneralCircularRLWE.encodePair` → `encTfheSession`) -/

/-- Unpack `ModuleLWE.encodeSample` at `rank = 1`, degree `N`. -/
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

/-- Unpack `ModuleLWE.encodeSample` at degree `N = 1`, arbitrary `rank = n`. -/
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

/-- Generic upper bound on `ModuleLWE.encodeSample` bit length. -/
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
  let lweRows := N * W + (tfheEncQueries κ + 1)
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
      2 * ((tfheRingN κ * tfheW κ + (tfheEncQueries κ + 1)) * 1 * (2 * (tfheN κ * 1 * (2 * tfheW κ + 1)) + 1)) + 1 +
        (tfheRingN κ * tfheW κ + (tfheEncQueries κ + 1)) * 1 * (2 * tfheW κ + 1) :=
    (length_encodeSample_le (m := (tfheLweMod κ).m) (rank := tfheN κ)
      (N := 1) (w := tfheW κ) pair.2).trans (le_of_eq (by
        have hlwe : (tfheLweMod κ).m = tfheRingN κ * tfheW κ + (tfheEncQueries κ + 1) :=
          tfheCircParams_lweTotalRows κ
        rw [hlwe]))
  dsimp only
  omega

/-- Input type for the deterministic TFHE preprocessor (`κ`, `((M_bk, b_bk), ((M_lwe, b_lwe), []))`). -/
private abbrev SampleEnc := List (List ℕ) × List ℕ
private abbrev encSampleEnc : SampleEnc ↪ List Bool :=
  encPair (encList (encList encNat)) (encList encNat)
private abbrev PrepIn := ℕ × (SampleEnc × (SampleEnc × List Bool))
private abbrev encPrepIn : PrepIn ↪ List Bool :=
  encPair encUnary (encPair encSampleEnc (encPair encSampleEnc encBits))

/-- Pure deterministic preprocessor mapping `(κ, ((M_bk, b_bk), ((M_lwe, b_lwe), [])))` to
`encTfheSession κ ⟨evk, 0, false, bases⟩`. -/
def prepFn (x : PrepIn) : Bits :=
  let κ := x.1
  let Mbk := x.2.1.1
  let bbk := x.2.1.2
  let Mlwe := x.2.2.1.1
  let blwe := x.2.2.1.2
  let n := tfheN κ
  let N := tfheRingN κ
  let W := tfheW κ
  let bkRows := n * (2 * W)
  let kskRows := N * W
  let mEnc := tfheEncQueries κ + 1
  let bkAFlat := ((List.range bkRows).map fun r =>
    (List.range N).map fun i => (Mbk.getD (r * N + i) []).getD 0 0).flatten
  let bkBFlat := ((List.range bkRows).map fun r =>
    (List.range N).map fun i => bbk.getD (r * N + i) 0).flatten
  let kskAFlat := ((List.range kskRows).map fun r =>
    (List.range n).map fun c => (Mlwe.getD r []).getD c 0).flatten
  let kskB := (List.range kskRows).map fun r => blwe.getD r 0
  let evkBits := fixedNatList W (bkAFlat ++ bkBFlat ++ kskAFlat ++ kskB)
  let pub := encodeTuple [List.replicate κ true, evkBits]
  let basesFlat := ((List.range mEnc).map fun t =>
    let row := kskRows + t
    ((List.range n).map fun c => (Mlwe.getD row []).getD c 0) ++ [blwe.getD row 0]).flatten
  pub ++ fixedNat W 0 ++ [false] ++ fixedNatList W basesFlat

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

theorem computableInPolyTime_prepFn :
    ComputableInPolyTime prepFn encPrepIn encBits := by
  unfold prepFn
  have hκ : ComputableInPolyTime (fun x : PrepIn => x.1) encPrepIn encUnary :=
    ComputableInPolyTime.fst encUnary (encPair encSampleEnc (encPair encSampleEnc encBits))
  have hrest : ComputableInPolyTime (fun x : PrepIn => x.2) encPrepIn
      (encPair encSampleEnc (encPair encSampleEnc encBits)) :=
    ComputableInPolyTime.snd encUnary (encPair encSampleEnc (encPair encSampleEnc encBits))
  have hbkPair : ComputableInPolyTime (fun x : PrepIn => x.2.1) encPrepIn encSampleEnc :=
    (ComputableInPolyTime.fst encSampleEnc (encPair encSampleEnc encBits)).comp hrest
  have hlwePair : ComputableInPolyTime (fun x : PrepIn => x.2.2.1) encPrepIn encSampleEnc :=
    (ComputableInPolyTime.fst encSampleEnc encBits).comp
      ((ComputableInPolyTime.snd encSampleEnc (encPair encSampleEnc encBits)).comp hrest)
  have hMbk : ComputableInPolyTime (fun x : PrepIn => x.2.1.1) encPrepIn
      (encList (encList encNat)) :=
    (ComputableInPolyTime.fst (encList (encList encNat)) (encList encNat)).comp hbkPair
  have hbbk : ComputableInPolyTime (fun x : PrepIn => x.2.1.2) encPrepIn
      (encList encNat) :=
    (ComputableInPolyTime.snd (encList (encList encNat)) (encList encNat)).comp hbkPair
  have hMlwe : ComputableInPolyTime (fun x : PrepIn => x.2.2.1.1) encPrepIn
      (encList (encList encNat)) :=
    (ComputableInPolyTime.fst (encList (encList encNat)) (encList encNat)).comp hlwePair
  have hblwe : ComputableInPolyTime (fun x : PrepIn => x.2.2.1.2) encPrepIn
      (encList encNat) :=
    (ComputableInPolyTime.snd (encList (encList encNat)) (encList encNat)).comp hlwePair
  have hn : ComputableInPolyTime (fun x : PrepIn => tfheN x.1) encPrepIn encUnary := by fun_prop
  have hN : ComputableInPolyTime (fun x : PrepIn => tfheRingN x.1) encPrepIn encUnary := by fun_prop
  have hW : ComputableInPolyTime (fun x : PrepIn => tfheW x.1) encPrepIn encUnary := by fun_prop
  have hbkRows : ComputableInPolyTime (fun x : PrepIn => tfheN x.1 * (2 * tfheW x.1)) encPrepIn encUnary := by fun_prop
  have hkskRows : ComputableInPolyTime (fun x : PrepIn => tfheRingN x.1 * tfheW x.1) encPrepIn encUnary := by fun_prop
  have hmEnc : ComputableInPolyTime (fun x : PrepIn => tfheEncQueries x.1 + 1) encPrepIn encUnary := by
    unfold tfheEncQueries; fun_prop
  have hflat : ComputableInPolyTime (fun l : List (List ℕ) => l.flatten)
      (encList (encList encNat)) (encList encNat) := by fun_prop
  let fst2 : ComputableInPolyTime (fun r : (PrepIn × ℕ) × ℕ => r.1.1)
      (encPair (encPair encPrepIn encUnary) encUnary) encPrepIn :=
    (ComputableInPolyTime.fst encPrepIn encUnary).comp
      (ComputableInPolyTime.fst (encPair encPrepIn encUnary) encUnary)
  have hbkA : ComputableInPolyTime
      (fun x : PrepIn =>
        ((List.range (tfheN x.1 * (2 * tfheW x.1))).map fun r =>
          (List.range (tfheRingN x.1)).map fun i => (x.2.1.1.getD (r * tfheRingN x.1 + i) []).getD 0 0).flatten)
      encPrepIn (encList encNat) := by
    have hR1 : ComputableInPolyTime (fun x : PrepIn => List.range (tfheN x.1 * (2 * tfheW x.1)))
        encPrepIn (encList encUnary) := by fun_prop
    refine hflat.comp (ComputableInPolyTime.mapWithInput hR1 ?_)
    have hR2 : ComputableInPolyTime (fun q : PrepIn × ℕ => List.range (tfheRingN q.1.1))
        (encPair encPrepIn encUnary) (encList encUnary) := by
      have hκ' := hκ.comp (ComputableInPolyTime.fst encPrepIn encUnary); fun_prop
    refine ComputableInPolyTime.mapWithInput hR2 ?_
    have hM' := hMbk.comp fst2
    have hN' := hN.comp fst2
    have hr : ComputableInPolyTime (fun r : (PrepIn × ℕ) × ℕ => r.1.2)
        (encPair (encPair encPrepIn encUnary) encUnary) encUnary := by fun_prop
    have hi : ComputableInPolyTime (fun r : (PrepIn × ℕ) × ℕ => r.2)
        (encPair (encPair encPrepIn encUnary) encUnary) encUnary := by fun_prop
    have hidx : ComputableInPolyTime (fun r : (PrepIn × ℕ) × ℕ => r.1.2 * tfheRingN r.1.1.1 + r.2)
        (encPair (encPair encPrepIn encUnary) encUnary) encUnary := by fun_prop
    fun_prop
  have hbkB : ComputableInPolyTime
      (fun x : PrepIn =>
        ((List.range (tfheN x.1 * (2 * tfheW x.1))).map fun r =>
          (List.range (tfheRingN x.1)).map fun i => x.2.1.2.getD (r * tfheRingN x.1 + i) 0).flatten)
      encPrepIn (encList encNat) := by
    have hR1 : ComputableInPolyTime (fun x : PrepIn => List.range (tfheN x.1 * (2 * tfheW x.1)))
        encPrepIn (encList encUnary) := by fun_prop
    refine hflat.comp (ComputableInPolyTime.mapWithInput hR1 ?_)
    have hR2 : ComputableInPolyTime (fun q : PrepIn × ℕ => List.range (tfheRingN q.1.1))
        (encPair encPrepIn encUnary) (encList encUnary) := by
      have hκ' := hκ.comp (ComputableInPolyTime.fst encPrepIn encUnary); fun_prop
    refine ComputableInPolyTime.mapWithInput hR2 ?_
    have hb' := hbbk.comp fst2
    have hN' := hN.comp fst2
    have hr : ComputableInPolyTime (fun r : (PrepIn × ℕ) × ℕ => r.1.2)
        (encPair (encPair encPrepIn encUnary) encUnary) encUnary := by fun_prop
    have hi : ComputableInPolyTime (fun r : (PrepIn × ℕ) × ℕ => r.2)
        (encPair (encPair encPrepIn encUnary) encUnary) encUnary := by fun_prop
    have hidx : ComputableInPolyTime (fun r : (PrepIn × ℕ) × ℕ => r.1.2 * tfheRingN r.1.1.1 + r.2)
        (encPair (encPair encPrepIn encUnary) encUnary) encUnary := by fun_prop
    fun_prop
  have hkskA : ComputableInPolyTime
      (fun x : PrepIn =>
        ((List.range (tfheRingN x.1 * tfheW x.1)).map fun r =>
          (List.range (tfheN x.1)).map fun c => (x.2.2.1.1.getD r []).getD c 0).flatten)
      encPrepIn (encList encNat) := by
    have hR1 : ComputableInPolyTime (fun x : PrepIn => List.range (tfheRingN x.1 * tfheW x.1))
        encPrepIn (encList encUnary) := by fun_prop
    refine hflat.comp (ComputableInPolyTime.mapWithInput hR1 ?_)
    have hR2 : ComputableInPolyTime (fun q : PrepIn × ℕ => List.range (tfheN q.1.1))
        (encPair encPrepIn encUnary) (encList encUnary) := by
      have hκ' := hκ.comp (ComputableInPolyTime.fst encPrepIn encUnary); fun_prop
    refine ComputableInPolyTime.mapWithInput hR2 ?_
    have hM' := hMlwe.comp fst2
    have hr : ComputableInPolyTime (fun r : (PrepIn × ℕ) × ℕ => r.1.2)
        (encPair (encPair encPrepIn encUnary) encUnary) encUnary := by fun_prop
    have hc : ComputableInPolyTime (fun r : (PrepIn × ℕ) × ℕ => r.2)
        (encPair (encPair encPrepIn encUnary) encUnary) encUnary := by fun_prop
    fun_prop
  have hkskB : ComputableInPolyTime
      (fun x : PrepIn => (List.range (tfheRingN x.1 * tfheW x.1)).map fun r => x.2.2.1.2.getD r 0)
      encPrepIn (encList encNat) := by
    have hR1 : ComputableInPolyTime (fun x : PrepIn => List.range (tfheRingN x.1 * tfheW x.1))
        encPrepIn (encList encUnary) := by fun_prop
    refine ComputableInPolyTime.mapWithInput hR1 ?_
    have hb' := hblwe.comp (ComputableInPolyTime.fst encPrepIn encUnary)
    fun_prop
  have hevkBits := computableInPolyTime_fixedNatList hW
    (ComputableInPolyTime.listAppend'
      (ComputableInPolyTime.listAppend' (ComputableInPolyTime.listAppend' hbkA hbkB) hkskA) hkskB)
  have hpub := polyEncodeTuple2 (polyReplicateTrue hκ) hevkBits
  have hbasesFlat : ComputableInPolyTime
      (fun x : PrepIn =>
        ((List.range (tfheEncQueries x.1 + 1)).map fun t =>
          let row := tfheRingN x.1 * tfheW x.1 + t
          ((List.range (tfheN x.1)).map fun c => (x.2.2.1.1.getD row []).getD c 0) ++
            [x.2.2.1.2.getD row 0]).flatten)
      encPrepIn (encList encNat) := by
    have hR1 : ComputableInPolyTime (fun x : PrepIn => List.range (tfheEncQueries x.1 + 1))
        encPrepIn (encList encUnary) := by unfold tfheEncQueries; fun_prop
    refine hflat.comp (ComputableInPolyTime.mapWithInput hR1 ?_)
    have hrow : ComputableInPolyTime (fun q : PrepIn × ℕ => tfheRingN q.1.1 * tfheW q.1.1 + q.2)
        (encPair encPrepIn encUnary) encUnary := by
      have hk' := hkskRows.comp (ComputableInPolyTime.fst encPrepIn encUnary); fun_prop
    have haRow : ComputableInPolyTime
        (fun q : PrepIn × ℕ =>
          (List.range (tfheN q.1.1)).map fun c =>
            (q.1.2.2.1.1.getD (tfheRingN q.1.1 * tfheW q.1.1 + q.2) []).getD c 0)
        (encPair encPrepIn encUnary) (encList encNat) := by
      have hR2 : ComputableInPolyTime (fun q : PrepIn × ℕ => List.range (tfheN q.1.1))
          (encPair encPrepIn encUnary) (encList encUnary) := by
        have hκ' := hκ.comp (ComputableInPolyTime.fst encPrepIn encUnary); fun_prop
      refine ComputableInPolyTime.mapWithInput hR2 ?_
      have hM' := hMlwe.comp fst2
      have hrow' := hrow.comp (ComputableInPolyTime.fst (encPair encPrepIn encUnary) encUnary)
      have hc : ComputableInPolyTime (fun r : (PrepIn × ℕ) × ℕ => r.2)
          (encPair (encPair encPrepIn encUnary) encUnary) encUnary := by fun_prop
      fun_prop
    have hbRow : ComputableInPolyTime
        (fun q : PrepIn × ℕ => [q.1.2.2.1.2.getD (tfheRingN q.1.1 * tfheW q.1.1 + q.2) 0])
        (encPair encPrepIn encUnary) (encList encNat) := by
      have hb' := hblwe.comp (ComputableInPolyTime.fst encPrepIn encUnary)
      fun_prop
    exact ComputableInPolyTime.listAppend' haRow hbRow
  have hzeroCnt := computableInPolyTime_fixedNat hW (ComputableInPolyTime.const 0)
  have hbasesBits := computableInPolyTime_fixedNatList hW hbasesFlat
  exact polyBitsAppend' (polyBitsAppend' (polyBitsAppend' hpub hzeroCnt) (ComputableInPolyTime.const [false])) hbasesBits

/-- Packaged constant-state deterministic preprocessor machine. -/
structure PrepDetPkg where
  k : ℕ
  S : Type
  [fin : Finite S]
  ptm : MultiTapePTM k Bool (Option S)
  c : ℕ
  e : ℕ
  run_eq : ∀ T a, c * ((encPrepIn a).length + 1) ^ e ≤ T →
    (Machine.ofPTM ptm T).run (encPrepIn a) = PMF.pure (prepFn a)

attribute [instance] PrepDetPkg.fin

noncomputable def prepPkg : PrepDetPkg := by
  have h := LatticeIR.exists_polyDetMachine (encIn := encPrepIn) (encOut := encBits) computableInPolyTime_prepFn
  exact
    { k := Classical.choose h
      S := Classical.choose (Classical.choose_spec h)
      fin := Classical.choose (Classical.choose_spec (Classical.choose_spec h))
      ptm := Classical.choose (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec h)))
      c := Classical.choose (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec h))))
      e := Classical.choose (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec h)))))
      run_eq := (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec h)))))).2.2.2 }

noncomputable def prepMachine (κ : ℕ) : Machine 0 :=
  Machine.ofPTM prepPkg.ptm (prepPkg.c * (2 * κ + 1 + circTfheMaxLen κ + 1) ^ prepPkg.e)

private theorem prepFn_eq_session (κ : ℕ) (evk : TfheEvk κ)
    (bases : Fin (tfheEncQueries κ + 1) → TfheCT κ)
    (Mbk : List (List ℕ)) (bbk : List ℕ) (Mlwe : List (List ℕ)) (blwe : List ℕ)
    (hbkA : ∀ (r : Fin (tfheN κ * (2 * tfheW κ))) (i : Fin (tfheRingN κ)),
      (Mbk.getD (r.val * tfheRingN κ + i.val) []).getD 0 0 = ((evk.bkA r).coeffs i).val)
    (hbkB : ∀ (r : Fin (tfheN κ * (2 * tfheW κ))) (i : Fin (tfheRingN κ)),
      bbk.getD (r.val * tfheRingN κ + i.val) 0 = ((evk.bkB r).coeffs i).val)
    (hkskA : ∀ (r : Fin (tfheRingN κ * tfheW κ)) (c : Fin (tfheN κ)),
      (Mlwe.getD r.val []).getD c.val 0 = (evk.kskA r c).val)
    (hkskB : ∀ (r : Fin (tfheRingN κ * tfheW κ)),
      blwe.getD r.val 0 = (evk.kskB r).val)
    (hbA : ∀ (t : Fin (tfheEncQueries κ + 1)) (c : Fin (tfheN κ)),
      (Mlwe.getD (tfheRingN κ * tfheW κ + t.val) []).getD c.val 0 = ((bases t).a c).val)
    (hbB : ∀ (t : Fin (tfheEncQueries κ + 1)),
      blwe.getD (tfheRingN κ * tfheW κ + t.val) 0 = (bases t).b.val) :
    prepFn (κ, ((Mbk, bbk), ((Mlwe, blwe), []))) = encTfheSession κ ⟨evk, 0, false, bases⟩ := by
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
  have hbases_eq : ((List.range (tfheEncQueries κ + 1)).map fun t =>
      ((List.range (tfheN κ)).map fun c => (Mlwe.getD (tfheRingN κ * tfheW κ + t) []).getD c 0) ++
        [blwe.getD (tfheRingN κ * tfheW κ + t) 0]).flatten =
      basesCoeffs bases := by
    unfold basesCoeffs
    refine hflat_fin _ _ fun t => congrArg₂ (· ++ ·) ?_ ?_
    · apply List.ext_getElem (by simp)
      intro c hc _
      have hcn : c < tfheN κ := by simpa using hc
      simp only [List.getElem_map, List.getElem_range, List.getElem_ofFn]
      exact hbA t ⟨c, hcn⟩
    · congr 1; exact hbB t
  have hprep_eq : ∀ {a1 b1 c1 d1 e1 a2 b2 c2 d2 e2 : List ℕ},
      a1 = a2 → b1 = b2 → c1 = c2 → d1 = d2 → e1 = e2 →
      encodeTuple [List.replicate κ true, fixedNatList (tfheW κ) (a1 ++ b1 ++ c1 ++ d1)] ++
        fixedNat (tfheW κ) 0 ++ [false] ++ fixedNatList (tfheW κ) e1 =
      encodeTuple [List.replicate κ true, fixedNatList (tfheW κ) (a2 ++ b2 ++ c2 ++ d2)] ++
        fixedNat (tfheW κ) 0 ++ [false] ++ fixedNatList (tfheW κ) e2 := by
    rintro _ _ _ _ _ _ _ _ _ _ rfl rfl rfl rfl rfl; rfl
  have hevk_eq : evkCoeffs evk =
      ((List.finRange (tfheN κ * (2 * tfheW κ))).flatMap fun r => listOfPoly (evk.bkA r)) ++
      ((List.finRange (tfheN κ * (2 * tfheW κ))).flatMap fun r => listOfPoly (evk.bkB r)) ++
      ((List.finRange (tfheRingN κ * tfheW κ)).flatMap fun r => List.ofFn fun c => (evk.kskA r c).val) ++
      List.ofFn fun r => (evk.kskB r).val := rfl
  rw [encTfheSession, tfhePub, bits_unary, bits_tfheEvk evk, hevk_eq]
  unfold prepFn
  exact hprep_eq hbkA_eq hbkB_eq hkskA_eq hkskB_eq hbases_eq

/-- Running `prependWordMachine` then `prepMachine` on `GeneralCircularRLWE.encodePair` yields
`PMF.pure (encTfheSession κ ⟨eb.1, 0, false, eb.2⟩)` deterministically. -/
theorem run_prep_sample (κ : ℕ)
    (pair : ModuleLWE.Pair (tfheBkMod κ) × ModuleLWE.Pair (tfheLweMod κ)) :
    let eb := extractTfhe κ pair
    ((prependWordMachine (frame (encUnary κ)) (circTfheMaxLen κ)).andThenLin
      (prepMachine κ)).run (GeneralCircularRLWE.encodePair (tfheBkComp κ) (tfheLweComp κ) pair) =
    PMF.pure (encTfheSession κ ⟨eb.1, 0, false, eb.2⟩) := by
  intro eb
  have hNpos : 0 < tfheRingN κ := by unfold tfheRingN; positivity
  have hbkRows : (tfheBkMod κ).m = tfheN κ * (2 * tfheW κ) := tfheCircParams_bkRows κ
  have hlweRows : (tfheLweMod κ).m = tfheRingN κ * tfheW κ + (tfheEncQueries κ + 1) :=
    tfheCircParams_lweTotalRows κ
  obtain ⟨Mbk, bbk, henc1, hMbk, hbbk⟩ := encodeSample_rank1_unpack
    (m := (tfheBkMod κ).m) (N := (tfheBkMod κ).N)
    (q := (tfheBkMod κ).q) hNpos pair.1
  obtain ⟨Mlwe, blwe, henc2, hMlwe, hblwe⟩ := encodeSample_deg1_unpack
    (m := (tfheLweMod κ).m) (n := (tfheLweMod κ).rank)
    (q := (tfheLweMod κ).q) pair.2
  rw [Machine.run_andThenLin, run_prependWordMachine _ _ (length_encodeJoint_le κ pair), PMF.pure_bind]
  have hcat : frame (encUnary κ) ++ GeneralCircularRLWE.encodePair (tfheBkComp κ) (tfheLweComp κ) pair =
      encPrepIn (κ, ((Mbk, bbk), ((Mlwe, blwe), []))) := by
    have hencPrep : ∀ (k : ℕ) (p1 p2 : SampleEnc),
        encPrepIn (k, (p1, (p2, []))) =
          frame (encUnary k) ++ (frame (encSampleEnc p1) ++ (frame (encSampleEnc p2) ++ [])) :=
      fun _ _ _ => rfl
    rw [GeneralCircularRLWE.encodePair, encodeTuple_two, hencPrep]
    exact congrArg (frame (encUnary κ) ++ ·)
      (congrArg₂ (fun u v => frame u ++ (frame v ++ [])) henc1 henc2)
  rw [hcat]
  have hin_len : (encPrepIn (κ, ((Mbk, bbk), ((Mlwe, blwe), [])))).length ≤ 2 * κ + 1 + circTfheMaxLen κ := by
    rw [← hcat, List.length_append, length_frame_word]
    have hu : (encUnary κ).length = κ := List.length_replicate
    have hs := length_encodeJoint_le κ pair
    omega
  rw [prepMachine, prepPkg.run_eq _ (κ, ((Mbk, bbk), ((Mlwe, blwe), [])))
    (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left (Nat.add_le_add_right hin_len 1) _))]
  refine congrArg PMF.pure (prepFn_eq_session κ eb.1 eb.2 Mbk bbk Mlwe blwe ?_ ?_ ?_ ?_ ?_ ?_)
  · intro r i; exact hMbk ⟨r.val, by rw [hbkRows]; exact r.isLt⟩ i
  · intro r i; exact hbbk ⟨r.val, by rw [hbkRows]; exact r.isLt⟩ i
  · intro r c; exact hMlwe ⟨r.val, by rw [hlweRows]; have := r.isLt; omega⟩ c
  · intro r; exact hblwe ⟨r.val, by rw [hlweRows]; have := r.isLt; omega⟩
  · intro t c; exact hMlwe ⟨tfheRingN κ * tfheW κ + t.val, by rw [hlweRows]; have := t.isLt; omega⟩ c
  · intro t; exact hblwe ⟨tfheRingN κ * tfheW κ + t.val, by rw [hlweRows]; have := t.isLt; omega⟩

/-! ## 5. Distinguisher, acceptance probabilities, and cost bounds -/

def tfhePairBound (κ : ℕ) : ℕ :=
  2 ^ κ + 2 + 2 * tfheStateLen κ

noncomputable def tfheTail (κ : ℕ) (b : Bool) (A : Machine 3) : Machine 0 :=
  (inlineOracleClip A (tfheRoutines κ b) (tfheIndCPAPubLen κ) (tfheStateLen κ)
    (tfheQTime b κ) (tfheAnsLen κ)).andThenLin
  (outputMachine (tfhePairBound κ))

/-- Distinguisher `B(κ, b, A)` against `GeneralCircularRLWE.Game (tfheCircParams κ)`. -/
noncomputable def tfheDist (κ : ℕ) (b : Bool) (A : Machine 3) : Machine 0 :=
  ((prependWordMachine (frame (encUnary κ)) (circTfheMaxLen κ)).andThenLin (prepMachine κ)).andThenLin
    (tfheTail κ b A)

private theorem run_tail_session (κ : ℕ) (b : Bool) (A : Machine 3) (hT : A.time ≤ 2 ^ κ)
    (s : TfheSession κ) (hs : s.encCount ≤ tfheEncQueries κ) :
    (tfheTail κ b A).run (encTfheSession κ s) =
    (A.runWith (tfheDetOracle κ b) (tfhePub κ s.evk) s).map Prod.fst := by
  unfold tfheTail
  have hpub_len : (tfhePub κ s.evk).length = tfheIndCPAPubLen κ := length_tfhePub κ s.evk
  have henc : encTfheSession κ s =
      tfhePub κ s.evk ++
        (fixedNat (tfheW κ) s.encCount ++ ([s.spent] ++ fixedNatList (tfheW κ) (basesCoeffs s.bases))) := by
    unfold encTfheSession; rw [List.append_assoc, List.append_assoc]
  rw [Machine.run_andThenLin
      (inlineOracleClip A (tfheRoutines κ b) (tfheIndCPAPubLen κ) (tfheStateLen κ) (tfheQTime b κ) (tfheAnsLen κ))
      (outputMachine (tfhePairBound κ)),
    henc,
    run_inlineOracleClip A (tfheRoutines κ b) (tfheIndCPAPubLen κ) (tfheStateLen κ)
      (tfheQTime b κ) (tfheAnsLen κ) (tfheDetOracle κ b) (encTfheSession κ)
      (fun s' => s'.encCount ≤ tfheEncQueries κ)
      (tfhe_handles κ b A) (fun s' _ => (length_encTfheSession κ s').le) s hs
      (tfhePub κ s.evk) _ hpub_len henc,
    PMF.bind_map, ← PMF.bind_pure_comp]
  apply PMF.bind_congr_on_support; intro r hr
  dsimp only [Function.comp_apply]
  have ho_le : r.1.length ≤ 2 ^ κ := (runWith_output_length_le A _ _ _ r hr).trans hT
  have hpair_le : (pairOut r.1 (encTfheSession κ r.2)).length ≤ tfhePairBound κ := by
    rw [length_pairOut, length_encTfheSession]
    unfold tfhePairBound; omega
  exact run_outputMachine r.1 (encTfheSession κ r.2) hpair_le

theorem acceptProb_tfheDist_real (κ : ℕ) (b : Bool) (A : Machine 3) (hT : A.time ≤ 2 ^ κ) :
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
  rw [run_prep_sample κ pair, PMF.pure_bind]
  exact run_tail_session κ b A hT _ (Nat.zero_le _)

theorem acceptProb_tfheDist_ideal (κ : ℕ) (b : Bool) (A : Machine 3) (hT : A.time ≤ 2 ^ κ) :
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
  rw [run_prep_sample κ pair, PMF.pure_bind]
  exact run_tail_session κ b A hT _ (Nat.zero_le _)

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
  have hN : tfheRingN κ ≤ 16 * (κ + 1) := by
    have := tfheRingN_le κ; omega
  have hs : Nat.size (κ + 1) ≤ κ + 1 := Nat.size_le.mpr Nat.lt_two_pow_self
  have hW : tfheW κ ≤ 22 * (κ + 1) := by unfold tfheW; omega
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
    have h14 := hp 1 (by decide); have h04 : 1 ≤ (κ + 1) ^ 4 := Nat.one_le_pow _ _ h1
    have h14' : κ + 1 ≤ (κ + 1) ^ 4 := Nat.le_self_pow (by decide) (κ + 1)
    omega
  have hstate : tfheStateLen κ ≤ 10 ^ 7 * (κ + 1) ^ 4 := by
    unfold tfheStateLen tfheEncQueries
    have hb : (κ + 1) * tfheCtBitLen κ ≤ 44 * (κ + 1) ^ 3 := by
      have := Nat.mul_le_mul_left (κ + 1) hct
      linarith [show (κ + 1) * (44 * (κ + 1) ^ 2) = 44 * (κ + 1) ^ 3 by ring]
    have h34 : (κ + 1) ^ 3 ≤ (κ + 1) ^ 4 := Nat.pow_le_pow_right h1 (by decide)
    have h14 : κ + 1 ≤ (κ + 1) ^ 4 := Nat.le_self_pow (by decide) (κ + 1)
    have h04 : 1 ≤ (κ + 1) ^ 4 := Nat.one_le_pow _ _ h1
    omega
  have hcirc : circTfheMaxLen κ ≤ 10 ^ 12 * (κ + 1) ^ 6 := by
    unfold circTfheMaxLen tfheEncQueries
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
    have hlweR : tfheRingN κ * tfheW κ + (κ + 1) ≤ 353 * (κ + 1) ^ 2 := by
      have : κ + 1 ≤ (κ + 1) ^ 2 := Nat.le_self_pow (by decide) (κ + 1); omega
    have hnW : tfheN κ * 1 * (2 * tfheW κ + 1) ≤ 45 * (κ + 1) ^ 2 := by
      rw [mul_one]; have := Nat.mul_le_mul (le_of_eq hn) h2W1
      linarith [show (κ + 1) * (45 * (κ + 1)) = 45 * (κ + 1) ^ 2 by ring]
    have hlweInner : 2 * (tfheN κ * 1 * (2 * tfheW κ + 1)) + 1 ≤ 91 * (κ + 1) ^ 2 := by
      have : 1 ≤ (κ + 1) ^ 2 := Nat.one_le_pow _ _ h1; omega
    have hlweTerm1 : (tfheRingN κ * tfheW κ + (κ + 1)) * 1 * (2 * (tfheN κ * 1 * (2 * tfheW κ + 1)) + 1) ≤
        32123 * (κ + 1) ^ 4 := by
      rw [mul_one]; have := Nat.mul_le_mul hlweR hlweInner
      linarith [show 353 * (κ + 1) ^ 2 * (91 * (κ + 1) ^ 2) = 32123 * (κ + 1) ^ 4 by ring]
    have hlweTerm2 : (tfheRingN κ * tfheW κ + (κ + 1)) * 1 * (2 * tfheW κ + 1) ≤ 15885 * (κ + 1) ^ 3 := by
      rw [mul_one]; have := Nat.mul_le_mul hlweR h2W1
      linarith [show 353 * (κ + 1) ^ 2 * (45 * (κ + 1)) = 15885 * (κ + 1) ^ 3 by ring]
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
  let S_enc := Fintype.card tfheEncOPkg.S
  let S_ch := Fintype.card (tfheChalPkg b).S
  let K' := 2 * 3 + 2 + tfheWorkTapes b
  let Zconst := 1 + (9 + 1) + (9 + (3 * (tfheEncOQueryLen + 1) + S_enc)) +
      (9 + (3 * (tfheChalQueryLen + 1) + S_ch))
  have hZ_eq : ∀ κ, 1 + ∑ o : Fin 3, (9 + (tfheRoutines κ b o).states) = Zconst := fun κ => by
    rw [Fin.sum_univ_three]
    have h0 : (tfheRoutines κ b 0).states = 1 := by
      change (idleRoutine (tfheWorkTapes b)).states = 1
      unfold idleRoutine routineOfDetTM Routine.states; exact Fintype.card_unit
    have h1 : (tfheRoutines κ b 1).states = 3 * (tfheEncOQueryLen + 1) + S_enc := by
      change (guardQueryLen tfheEncOQueryLen _ _).states = _
      unfold guardQueryLen routineOfDetTM Routine.states
      exact card_guardState tfheEncOQueryLen tfheEncOPkg.S
    have h2 : (tfheRoutines κ b 2).states = 3 * (tfheChalQueryLen + 1) + S_ch := by
      change (guardQueryLen tfheChalQueryLen _ _).states = _
      unfold guardQueryLen routineOfDetTM Routine.states
      exact card_guardState tfheChalQueryLen (tfheChalPkg b).S
    rw [h0, h1, h2]; dsimp only [Zconst]; ring
  let dq := 8 * max tfheEncOPkg.e (tfheChalPkg b).e + 8
  let Cq := 20 + tfheEncOPkg.c * (C0 + 10) ^ tfheEncOPkg.e +
      (tfheChalPkg b).c * (C0 + 10) ^ (tfheChalPkg b).e
  have hQbd : ∀ κ, tfheQTime b κ ≤ Cq * (κ + 1) ^ dq := fun κ => by
    have hst := (hP κ).2.1
    have hge : 1 ≤ (κ + 1) ^ 8 := Nat.one_le_pow _ _ (Nat.succ_pos κ)
    have hsum1 : tfheEncOQueryLen + tfheStateLen κ + 1 ≤ (C0 + 10) * (κ + 1) ^ 8 := by
      unfold tfheEncOQueryLen; nlinarith
    have hsum2 : tfheChalQueryLen + tfheStateLen κ + 1 ≤ (C0 + 10) * (κ + 1) ^ 8 := by
      unfold tfheChalQueryLen; nlinarith
    have hpow1 : (tfheEncOQueryLen + tfheStateLen κ + 1) ^ tfheEncOPkg.e ≤
        (C0 + 10) ^ tfheEncOPkg.e * (κ + 1) ^ (8 * tfheEncOPkg.e) := by
      calc _ ≤ ((C0 + 10) * (κ + 1) ^ 8) ^ tfheEncOPkg.e := Nat.pow_le_pow_left hsum1 _
        _ = (C0 + 10) ^ tfheEncOPkg.e * ((κ + 1) ^ 8) ^ tfheEncOPkg.e := mul_pow _ _ _
        _ = _ := by rw [← pow_mul]
    have hpow2 : (tfheChalQueryLen + tfheStateLen κ + 1) ^ (tfheChalPkg b).e ≤
        (C0 + 10) ^ (tfheChalPkg b).e * (κ + 1) ^ (8 * (tfheChalPkg b).e) := by
      calc _ ≤ ((C0 + 10) * (κ + 1) ^ 8) ^ (tfheChalPkg b).e := Nat.pow_le_pow_left hsum2 _
        _ = (C0 + 10) ^ (tfheChalPkg b).e * ((κ + 1) ^ 8) ^ (tfheChalPkg b).e := mul_pow _ _ _
        _ = _ := by rw [← pow_mul]
    have he1 : (κ + 1) ^ (8 * tfheEncOPkg.e) ≤ (κ + 1) ^ dq :=
      Nat.pow_le_pow_right (Nat.succ_pos κ) (by dsimp [dq]; omega)
    have he2 : (κ + 1) ^ (8 * (tfheChalPkg b).e) ≤ (κ + 1) ^ dq :=
      Nat.pow_le_pow_right (Nat.succ_pos κ) (by dsimp [dq]; omega)
    have h0 : 1 ≤ (κ + 1) ^ dq := Nat.one_le_pow _ _ (Nat.succ_pos κ)
    have ht1 : 2 * tfheEncOQueryLen + 2 + tfheEncOInnerTime κ ≤ Cq * (κ + 1) ^ dq := by
      unfold tfheEncOInnerTime tfheEncOQueryLen
      have h1 : tfheEncOPkg.c * (1 + tfheStateLen κ + 1) ^ tfheEncOPkg.e ≤
          tfheEncOPkg.c * (C0 + 10) ^ tfheEncOPkg.e * (κ + 1) ^ dq := by
        calc _ ≤ tfheEncOPkg.c * ((C0 + 10) ^ tfheEncOPkg.e * (κ + 1) ^ (8 * tfheEncOPkg.e)) :=
              Nat.mul_le_mul_left _ hpow1
          _ = tfheEncOPkg.c * (C0 + 10) ^ tfheEncOPkg.e * (κ + 1) ^ (8 * tfheEncOPkg.e) := by ring
          _ ≤ _ := Nat.mul_le_mul_left _ he1
      have h2 : 2 * 1 + 2 ≤ 20 * (κ + 1) ^ dq := by omega
      have htot : Cq * (κ + 1) ^ dq = 20 * (κ + 1) ^ dq +
          tfheEncOPkg.c * (C0 + 10) ^ tfheEncOPkg.e * (κ + 1) ^ dq +
          (tfheChalPkg b).c * (C0 + 10) ^ (tfheChalPkg b).e * (κ + 1) ^ dq := by dsimp [Cq]; ring
      omega
    have ht2 : 2 * tfheChalQueryLen + 2 + tfheChalInnerTime b κ ≤ Cq * (κ + 1) ^ dq := by
      unfold tfheChalInnerTime tfheChalQueryLen
      have h1 : (tfheChalPkg b).c * (6 + tfheStateLen κ + 1) ^ (tfheChalPkg b).e ≤
          (tfheChalPkg b).c * (C0 + 10) ^ (tfheChalPkg b).e * (κ + 1) ^ dq := by
        calc _ ≤ (tfheChalPkg b).c * ((C0 + 10) ^ (tfheChalPkg b).e * (κ + 1) ^ (8 * (tfheChalPkg b).e)) :=
              Nat.mul_le_mul_left _ hpow2
          _ = (tfheChalPkg b).c * (C0 + 10) ^ (tfheChalPkg b).e * (κ + 1) ^ (8 * (tfheChalPkg b).e) := by ring
          _ ≤ _ := Nat.mul_le_mul_left _ he2
      have h2 : 2 * 6 + 2 ≤ 20 * (κ + 1) ^ dq := by omega
      have htot : Cq * (κ + 1) ^ dq = 20 * (κ + 1) ^ dq +
          tfheEncOPkg.c * (C0 + 10) ^ tfheEncOPkg.e * (κ + 1) ^ dq +
          (tfheChalPkg b).c * (C0 + 10) ^ (tfheChalPkg b).e * (κ + 1) ^ dq := by dsimp [Cq]; ring
      omega
    exact max_le ht1 ht2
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
  have ht4 : 4 * 3 + 17 + 21 ≤ 50 * (κ + 1) ^ dTot := by omega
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
    ∀ᶠ κ : ℕ in atTop, ∀ A : Machine 3,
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

private theorem sq_two_add (a b : ℝ) : (a + b) ^ 2 ≤ 2 * (a ^ 2 + b ^ 2) := by
  nlinarith [sq_nonneg (a - b)]

/-- **Exponential IND-CPA security of bootstrapped CGGI TFHE** (`growth(2 ^ κ)`,
`qEnc = tfheEncQueries`) from `GeneralCircularRLWE.Game (tfheCircParams κ)` (`growth(2 ^ (32 * κ))`). -/
theorem tfhe_indcpa
    (hCirc : Hard (fun κ => (GeneralCircularRLWE.Game (tfheCircParams κ)).problem)
      { c := 32, d := 1, e := 0, c_pos := by decide, growing := Or.inl (by decide) })
    (I : ℕ → OracleImpl Oracle.none.ops) :
    DecisionHard (1 + Oracle.none.ops + 2)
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
  have hcostWith : A.costWith (Ext.advCost (ops := 1 + Oracle.none.ops + 2) Oracle.none κ) = A.cost := by
    have h0 : Ext.advCost (ops := 1 + Oracle.none.ops + 2) Oracle.none κ = (fun _ => 0) := by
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
    have hgain_le_sum : advGain (tfheIndCPAProg κ) (bits (unary κ)) (Ext.of Oracle.none (I κ)) A ≤
        2 * ((tfheH0 κ true A - tfheH1 κ true A) ^ 2 + (tfheH0 κ false A - tfheH1 κ false A) ^ 2) := by
      unfold advGain
      split_ifs with hadm
      · have hAdv_eq : advantage (tfheIndCPAProg κ) (bits (unary κ)) A (Ext.of Oracle.none (I κ)) =
            (tfheH0 κ true A - tfheH1 κ true A) + (tfheH1 κ false A - tfheH0 κ false A) := by
          unfold advantage
          have hgT : Prog.guessProb (tfheIndCPAProg κ) (bits (unary κ)) A true (Ext.of Oracle.none (I κ)) =
              tfheH0 κ true A := tfheIndCPA_guessProb κ true A (I κ) hadm.1
          have hgF : Prog.guessProb (tfheIndCPAProg κ) (bits (unary κ)) A false (Ext.of Oracle.none (I κ)) =
              tfheH0 κ false A := tfheIndCPA_guessProb κ false A (I κ) hadm.2
          rw [hgT, hgF]
          have h1 := tfheH1_eq κ A
          linarith
        rw [hAdv_eq]
        have hsq := sq_two_add (tfheH0 κ true A - tfheH1 κ true A) (tfheH1 κ false A - tfheH0 κ false A)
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
    have h4 : 4 * (2 : ℝ) ^ (4 * κ) * (2 : ℝ) ^ κ ≤ (2 : ℝ) ^ (31 * κ) := by
      have h4_eq : (4 : ℝ) = (2 : ℝ) ^ (2 : ℕ) := by norm_num
      rw [h4_eq, ← pow_add, ← pow_add]
      exact pow_le_pow_right₀ (by norm_num) (by omega)
    have hpos31 : (0 : ℝ) < (2 : ℝ) ^ (31 * κ) := by positivity
    have hstep1 : (2 : ℝ) ^ (31 * κ) *
        advGain (tfheIndCPAProg κ) (bits (unary κ)) (Ext.of Oracle.none (I κ)) A ≤
        4 * (2 : ℝ) ^ (4 * κ) * (A.cost : ℝ) := by
      calc (2 : ℝ) ^ (31 * κ) *
            advGain (tfheIndCPAProg κ) (bits (unary κ)) (Ext.of Oracle.none (I κ)) A
          ≤ (2 : ℝ) ^ (31 * κ) *
              (2 * ((tfheH0 κ true A - tfheH1 κ true A) ^ 2 + (tfheH0 κ false A - tfheH1 κ false A) ^ 2)) :=
            mul_le_mul_of_nonneg_left hgain_le_sum hpos31.le
        _ = 2 * ((2 : ℝ) ^ (31 * κ) * (tfheH0 κ true A - tfheH1 κ true A) ^ 2 +
                 (2 : ℝ) ^ (31 * κ) * (tfheH0 κ false A - tfheH1 κ false A) ^ 2) := by ring
        _ ≤ 2 * (((tfheDist κ true A).cost : ℝ) + ((tfheDist κ false A).cost : ℝ)) := by linarith
        _ ≤ 2 * (2 * (2 : ℝ) ^ (4 * κ) * (A.cost : ℝ)) := by linarith
        _ = 4 * (2 : ℝ) ^ (4 * κ) * (A.cost : ℝ) := by ring
    have hstep2 : (2 : ℝ) ^ (31 * κ) *
        ((2 : ℝ) ^ κ * advGain (tfheIndCPAProg κ) (bits (unary κ)) (Ext.of Oracle.none (I κ)) A) ≤
        (2 : ℝ) ^ (31 * κ) * (A.cost : ℝ) := by
      calc (2 : ℝ) ^ (31 * κ) *
            ((2 : ℝ) ^ κ * advGain (tfheIndCPAProg κ) (bits (unary κ)) (Ext.of Oracle.none (I κ)) A)
          = (2 : ℝ) ^ κ * ((2 : ℝ) ^ (31 * κ) *
              advGain (tfheIndCPAProg κ) (bits (unary κ)) (Ext.of Oracle.none (I κ)) A) := by ring
        _ ≤ (2 : ℝ) ^ κ * (4 * (2 : ℝ) ^ (4 * κ) * (A.cost : ℝ)) :=
            mul_le_mul_of_nonneg_left hstep1 (by positivity)
        _ = (4 * (2 : ℝ) ^ (4 * κ) * (2 : ℝ) ^ κ) * (A.cost : ℝ) := by ring
        _ ≤ (2 : ℝ) ^ (31 * κ) * (A.cost : ℝ) :=
            mul_le_mul_of_nonneg_right h4 (Nat.cast_nonneg _)
    have hstep3 : (2 : ℝ) ^ κ *
        advGain (tfheIndCPAProg κ) (bits (unary κ)) (Ext.of Oracle.none (I κ)) A ≤ (A.cost : ℝ) :=
      le_of_mul_le_mul_left hstep2 hpos31
    exact (mul_le_mul_of_nonneg_right ht_le hgain_nonneg).trans hstep3

end MxxImplFHETfhe
