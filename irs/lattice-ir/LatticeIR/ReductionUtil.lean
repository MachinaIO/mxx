import SigabaNeoStd.Machines.Inline.InitMain
import SigabaNeoStd.Machines.Inline.InitCost
import SigabaNeoStd.Machines.Inline.Output
import SigabaNeoStd.Machines.Compose.AndThenLin
import SigabaNeoStd.Machines.Compose.LinCost
import SigabaNeoStd.Machines.FromPolyTime
import Cslib.Computability.Machines.Turing.MultiTape.Plumbing.ClearWork
import CslibFrontier.Computability.Machines.Turing.MultiTape.Plumbing.ExtendTapes
import Cslib.Computability.Machines.Turing.MultiTape.Plumbing.Sequential
import CslibFrontier.Computability.Machines.Turing.MultiTape.Plumbing.OnWords
import CslibFrontier.Computability.Machines.Turing.MultiTape.Complexity.PolyTime.Plain

/-!
# Reusable Reduction Utilities for Shared `LatticeIR` Implementations

Provides two scheme-agnostic Turing-machine combinators used by standard-model FHE
security reductions (`BGV` and `TFHE`) without duplicating low-level TM plumbing:

1. **`clipInput` & `Machine.inlineOracleClip`**: runs an oracle machine `A : Machine ops`
   on the fixed-length public prefix `pub` (`pub.length = Lpub`) of its input `pub ++ sec`,
   while initializing the oracle handler state tape with the full input `pub ++ sec`.
   `A` never observes `sec` through its input tape, and its cost overhead is identical to
   `Machine.cost_inlineOracleInit_le` (`≤ initFactor H Q L Lpub E * A.cost`).
2. **`Routine.exists_ofTidyPolyTime`**: compiles any deterministic polynomial-time
   handler `f : Bits × Bits → Bits × Bits` (`ComputableTidilyInPolyTime`) into a
   constant-state `Routine (k + 3)` with polynomial clock `c * (L + 1) ^ e` and exact
   `Routine.Runs` law on `Inline.layout q [] st`.
-/

namespace LatticeIR

open SigabaNeo SigabaNeo.Inline Cslib Turing MultiTapeMachine MultiTapeTM

/-! ## 1. Prefix-clipped input for oracle inlining -/

section ClipInput

variable {kA ops : ℕ} {SA : Type}

/-- Clamped input-head move: moves the real input head only when the virtual position `p`
actually changes inside `Fin (L + 2)`. -/
def clipMove {L : ℕ} (p : Fin (L + 2)) (m : SignType) : SignType :=
  if (moveInputPos p m).val = p.val then 0 else m

/-- Virtual input symbol seen by `A` at virtual position `p : Fin (L + 2)`:
`none` at left sentinel `0` and right sentinel `L + 1`, real `inp` inside `1..L`. -/
def clipSym {L : ℕ} (p : Fin (L + 2)) (inp : Option Bool) : Option Bool :=
  if p.val = 0 ∨ p.val = L + 1 then none else inp

/-- Action of `clipInput`: tracks virtual input position `p : Fin (L + 2)` in control state
and moves the real input head in lockstep without ever reading past `L`. -/
def clipAct {L : ℕ} (p : Fin (L + 2)) :
    MultiTapeMachine.Action kA Bool SA (Fin ops) →
      MultiTapeMachine.Action kA Bool (SA × Fin (L + 2)) (Fin ops)
  | .step a sy mv =>
    .step ⟨clipMove p a.inputTape, a.workTapes, a.output,
      a.state.map fun q => (q, moveInputPos p a.inputTape)⟩ sy mv
  | .query o nx => .query o (nx, p)

/-- **`M` clipped to the first `L` bits of its input tape**: on any input `pub ++ sec` with
`pub.length = L`, behaves identically to `M` on `pub` alone (never observing `sec`). -/
def clipInput (M : MultiTapePTM kA Bool SA (Fin ops)) (L : ℕ) :
    MultiTapePTM kA Bool (SA × Fin (L + 2)) (Fin ops) where
  initial := (M.initial, 1)
  tr q inp work ans := fun bit => clipAct q.2 (M.tr q.1 (clipSym q.2 inp) work ans bit)

/-- Embedding a configuration of `M` on `pub` (length `L`) into a configuration of
`clipInput M L` on `pub ++ sec`. -/
def clipCfg {pub sec : List Bool} {L : ℕ} (hL : pub.length = L)
    (c : Config kA Bool SA (Fin ops) pub) :
    Config kA Bool (SA × Fin (L + 2)) (Fin ops) (pub ++ sec) :=
  ⟨⟨c.tapes.state.map (fun q => (q, c.tapes.inputPos.cast (by omega))),
    ⟨c.tapes.inputPos.val, by have := c.tapes.inputPos.isLt; simp; omega⟩,
    c.tapes.workTapes, c.tapes.workTapePos, c.tapes.output⟩, c.channels⟩

private lemma moveInputPos_val {n : ℕ} (p : Fin (n + 2)) (m : SignType) :
    (moveInputPos p m).val =
      match m with
      | .neg => p.val - 1
      | .zero => p.val
      | .pos => if p.val + 1 < n + 2 then p.val + 1 else p.val := by
  have hp := p.isLt
  cases m with
  | neg =>
    unfold moveInputPos
    have hcast : ((SignType.neg.cast : ℤ)) = -1 := rfl
    rw [hcast]
    have hto : ((p.val : ℤ) + (-1 : ℤ)).toNat = p.val - 1 := by omega
    rw [hto]
    have hlt : p.val - 1 < n + 2 := by omega
    simp [hlt]
  | zero => simp [moveInputPos]
  | pos =>
    unfold moveInputPos
    have hcast : ((SignType.pos.cast : ℤ)) = 1 := rfl
    rw [hcast]
    have hto : ((p.val : ℤ) + (1 : ℤ)).toNat = p.val + 1 := by omega
    rw [hto]
    by_cases h : p.val + 1 < n + 2
    · simp [h]
    · simp only [h, ↓reduceDIte, ↓reduceIte]; omega

private lemma clipSym_clipCfg {pub sec : List Bool} {L : ℕ} (hL : pub.length = L)
    (c : Config kA Bool SA (Fin ops) pub) :
    clipSym (c.tapes.inputPos.cast (by omega) : Fin (L + 2))
      (clipCfg (sec := sec) hL c).tapes.inputSymbol = c.tapes.inputSymbol := by
  rw [inputSymbol_eq_inSym, inputSymbol_eq_inSym]
  unfold clipSym inSym
  simp only [Fin.val_cast, clipCfg]
  have hlt : c.tapes.inputPos.val < pub.length + 2 := c.tapes.inputPos.isLt
  by_cases h0 : c.tapes.inputPos.val = 0
  · simp [h0]
  · by_cases h1 : c.tapes.inputPos.val = L + 1
    · simp only [h1, or_true, ↓reduceIte]
      rw [List.getElem?_eq_none (by omega)]
      simp
    · have hbound : c.tapes.inputPos.val - 1 < pub.length := by omega
      simp only [h0, h1, or_self, ↓reduceIte]
      exact List.getElem?_append_left hbound

private lemma moveInputPos_clipMove {pub sec : List Bool} {L : ℕ} (hL : pub.length = L)
    (p : Fin (pub.length + 2)) (m : SignType) :
    (moveInputPos (⟨p.val, by have := p.isLt; simp; omega⟩ : Fin ((pub ++ sec).length + 2))
      (clipMove (p.cast (by omega) : Fin (L + 2)) m)).val =
    (moveInputPos p m).val := by
  have hp := p.isLt
  cases m with
  | zero => simp [clipMove]
  | neg =>
    by_cases h0 : p.val = 0
    · simp [clipMove, moveInputPos_val, h0]
    · have hne : ¬ (p.val - 1 = p.val) := by omega
      simp [clipMove, moveInputPos_val, hne]
  | pos =>
    by_cases h1 : p.val + 1 < pub.length + 2
    · have h1L : p.val + 1 < L + 2 := by omega
      have hne : ¬ (p.val + 1 = p.val) := by omega
      simp only [clipMove, moveInputPos_val, Fin.val_cast, h1, h1L, hne, ↓reduceIte,
        List.length_append]
      split_ifs <;> omega
    · have h1L : ¬ (p.val + 1 < L + 2) := by omega
      simp [clipMove, moveInputPos_val, h1, h1L]

private lemma clipCfg_initial (M : MultiTapePTM kA Bool SA (Fin ops))
    {pub sec : List Bool} {L : ℕ} (hL : pub.length = L) :
    clipCfg (sec := sec) hL (M.initialConfig pub) = (clipInput M L).initialConfig (pub ++ sec) := by
  refine Config.ext (Cfg.ext ?_ ?_ rfl rfl rfl) rfl
  · simp only [clipCfg, clipInput, MultiTapeMachine.initialConfig, Cfg.init, Option.map_some,
      Option.some.injEq, Prod.mk.injEq, true_and]
    ext; simp [Fin.val_one']
  · simp only [clipCfg, clipInput, MultiTapeMachine.initialConfig, Cfg.init]
    ext; simp [Fin.val_one']

private lemma clipCfg_step {pub sec : List Bool} {L : ℕ} (hL : pub.length = L)
    (c : Config kA Bool SA (Fin ops) pub) (a : Turing.Action kA Bool SA)
    (sy : Fin ops → Option Bool) (mv : Fin ops → SignType) :
    (clipCfg (sec := sec) hL c).step
        ⟨clipMove (c.tapes.inputPos.cast (by omega) : Fin (L + 2)) a.inputTape,
         a.workTapes, a.output,
         a.state.map fun q => (q, moveInputPos (c.tapes.inputPos.cast (by omega) : Fin (L + 2)) a.inputTape)⟩
        sy mv = clipCfg (sec := sec) hL (c.step a sy mv) := by
  simp only [clipCfg, Config.step, Turing.Action.apply]
  congr 1; congr 1
  · cases a.state with
    | none => rfl
    | some q =>
      simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq, true_and]
      ext
      simp only [Fin.val_cast, moveInputPos_val]
      cases a.inputTape <;> simp [hL]
  · ext
    exact moveInputPos_clipMove hL c.tapes.inputPos a.inputTape

private lemma clipInput_one (M : MultiTapePTM kA Bool SA (Fin ops))
    {pub sec : List Bool} {L : ℕ} (hL : pub.length = L)
    {Query : Type} {spec : OracleSpec.{0, 0} Query}
    (coin : OracleComp spec Bool) (query : Fin ops → List Bool → OracleComp spec (List Bool))
    (c : Config kA Bool SA (Fin ops) pub) :
    MultiTapeMachine.runConfigFrom (clipInput M L) (fun choices => choices <$> coin) query 1
        (clipCfg (sec := sec) hL c) =
      clipCfg (sec := sec) hL <$>
        MultiTapeMachine.runConfigFrom M (fun choices => choices <$> coin) query 1 c := by
  cases hs : c.tapes.state with
  | none =>
    have hs' : (clipCfg (sec := sec) hL c).tapes.state = none := by simp [clipCfg, hs]
    simp [MultiTapeMachine.runConfigFrom, hs, hs']
  | some q =>
    have hs' : (clipCfg (sec := sec) hL c).tapes.state =
        some (q, c.tapes.inputPos.cast (by omega)) := by simp [clipCfg, hs]
    simp only [MultiTapeMachine.runConfigFrom, hs, hs', map_bind]
    have htr : ((clipInput M L).tr (q, c.tapes.inputPos.cast (by omega))
        (clipCfg (sec := sec) hL c).tapes.inputSymbol
        (clipCfg (sec := sec) hL c).tapes.workTapeSymbols
        (clipCfg (sec := sec) hL c).answerSymbols) <$> coin =
        clipAct (c.tapes.inputPos.cast (by omega)) <$>
          (M.tr q c.tapes.inputSymbol c.tapes.workTapeSymbols c.answerSymbols <$> coin) := by
      change (fun bit => clipAct (c.tapes.inputPos.cast (by omega))
        (M.tr q (clipSym (c.tapes.inputPos.cast (by omega)) (clipCfg (sec := sec) hL c).tapes.inputSymbol)
          (clipCfg (sec := sec) hL c).tapes.workTapeSymbols
          (clipCfg (sec := sec) hL c).answerSymbols bit)) <$> coin = _
      rw [clipSym_clipCfg hL c, Functor.map_map]
      rfl
    rw [htr, bind_map_left]
    congr 1
    funext act
    rcases act with ⟨a, sy, mv⟩ | ⟨o, nx⟩
    · simp only [clipAct, map_pure]
      rw [clipCfg_step]
    · simp only [clipAct, map_bind, map_pure]
      rfl

/-- **Run law of `clipInput`**: on `pub ++ sec` with `pub.length = L`, `clipInput M L`
simulates `M` on `pub` step for step. -/
theorem lawA_clipInput (M : MultiTapePTM kA Bool SA (Fin ops))
    {pub sec : List Bool} {L : ℕ} (hL : pub.length = L)
    {σ : Type} (oracle : Fin ops × List Bool → StateT σ PMF (List Bool))
    (n : ℕ) (c : Config kA Bool SA (Fin ops) pub) (s : σ) :
    lawA (clipInput M L) oracle n (clipCfg (sec := sec) hL c) s =
      (lawA M oracle n c s).map (fun r => (clipCfg (sec := sec) hL r.1, r.2)) := by
  unfold lawA
  have h : (clipInput M L).runOracleConfigFrom n (clipCfg (sec := sec) hL c) =
      clipCfg (sec := sec) hL <$> M.runOracleConfigFrom n c :=
    MultiTapeMachine.runConfigFrom_map
      (spec := probOracleSpec (fun _ : Fin ops × List Bool => List Bool))
      M (clipInput M L)
      (fun choices => choices <$> ProbOracleComp.sample (ProbComp.uniform Bool))
      (fun choices => choices <$> ProbOracleComp.sample (ProbComp.uniform Bool))
      (fun op word => ProbOracleComp.query (op, word))
      (fun op word => ProbOracleComp.query (op, word))
      (clipCfg (sec := sec) hL) (fun c => clipInput_one M hL _ _ c) n c
  rw [h, ProbOracleComp.runWith_map]
  rfl

/-- **Inlining an oracle handler with prefix-clipped adversary input**:
on input `x = pub ++ sec` (`pub.length = Lpub`), copies `x` into the handler state tape,
runs `A` on `pub` (hiding `sec`), and outputs `pairOut o (enc final_state)`. -/
noncomputable def inlineOracleClip {ops m : ℕ} (A : Machine ops)
    (H : Fin ops → Routine (m + 3)) (Lpub E Q L : ℕ) : Machine :=
  Machine.ofPTMOps (initM H (clipInput A.machine Lpub) A.time)
    (inlineTimeInit A.time (clockDigits A.tapes (A.time + 1)).length Q L ops E)

/-- Exact output law of `inlineOracleClip`. -/
theorem run_inlineOracleClip {ops m : ℕ} {σ : Type} (A : Machine ops)
    (H : Fin ops → Routine (m + 3)) (Lpub E Q L : ℕ)
    (oracle : Fin ops × List Bool → StateT σ PMF (List Bool))
    (enc : σ → List Bool) (InvS : σ → Prop)
    (hH : Handles A H oracle enc InvS Q L)
    (hE : ∀ s, InvS s → (enc s).length ≤ E)
    (s₀ : σ) (hs₀ : InvS s₀) (pub sec : List Bool) (hLpub : pub.length = Lpub)
    (henc : enc s₀ = pub ++ sec) :
    (inlineOracleClip A H Lpub E Q L).run (pub ++ sec) =
      (A.runWith oracle pub s₀).map (fun r => pairOut r.1 (enc r.2)) := by
  have hlaw := lawM_initM H (clipInput A.machine Lpub) A.time oracle enc InvS L Q E
    hH.time_le hH.runs hH.inv hE s₀ hs₀ henc
  rw [← clipCfg_initial A.machine hLpub, lawA_clipInput A.machine hLpub, PMF.map_comp] at hlaw
  have hfst := congrArg (PMF.map Prod.fst) hlaw
  rw [PMF.map_comp, PMF.map_comp] at hfst
  rw [Machine.run_eq_runWith _ (fun e : Fin 0 × List Bool => e.1.elim0) (pub ++ sec) (),
    inlineOracleClip, Machine.runWith_ofPTMOps, MultiTapePTM.runOracle_eq_map,
    ProbOracleComp.runWith_map, PMF.map_comp]
  refine hfst.trans ?_
  unfold Machine.runWith lawA
  rw [MultiTapePTM.runOracle_eq_map, ProbOracleComp.runWith_map, PMF.map_comp]
  rfl

/-- **Linear cost bound for `inlineOracleClip`**: identical factor to `Machine.cost_inlineOracleInit_le`. -/
theorem cost_inlineOracleClip_le {ops m : ℕ} (A : Machine ops)
    (H : Fin ops → Routine (m + 3)) (Lpub E Q L : ℕ) :
    (inlineOracleClip A H Lpub E Q L).cost ≤ initFactor H Q L Lpub E * A.cost := by
  have hfake : (inlineOracleClip A H Lpub E Q L).cost =
      (A.inlineOracleInit H (List.replicate Lpub false) E Q L).cost := by
    unfold Machine.cost Machine.descLen
    have ht : (inlineOracleClip A H Lpub E Q L).tapes =
        (A.inlineOracleInit H (List.replicate Lpub false) E Q L).tapes := rfl
    have htm : (inlineOracleClip A H Lpub E Q L).time =
        (A.inlineOracleInit H (List.replicate Lpub false) E Q L).time := rfl
    have hs : (inlineOracleClip A H Lpub E Q L).states =
        (A.inlineOracleInit H (List.replicate Lpub false) E Q L).states := by
      simp only [inlineOracleClip, Machine.inlineOracleInit, Machine.states_ofPTMOps, IState,
        LState, Ctl, Fintype.card_sum, Fintype.card_prod, Fintype.card_fin, List.length_replicate]
    rw [ht, htm, hs]
  rw [hfake]
  simpa [List.length_replicate] using A.cost_inlineOracleInit_le H (List.replicate Lpub false) E Q L

end ClipInput

/-! ## 2. Compiling any tidy polynomial-time handler into a constant-state `Routine` -/

section PolyRoutine

/-- Control states for framing tape `0` and appending tape `1` onto blank tape `2`. -/
inductive FrameBodyState where
  | readQ
  | emitQ (b : Bool)
  | copySt
  deriving DecidableEq

instance : Fintype FrameBodyState :=
  ⟨⟨([FrameBodyState.readQ, .emitQ false, .emitQ true, .copySt] : List FrameBodyState), by decide⟩,
    fun s => by cases s with | readQ => decide | copySt => decide | emitQ b => cases b <;> decide⟩

/-- 3-tape machine writing `frame (ws 0) ++ ws 1` onto blank tape `2`, leaving heads at ends. -/
def frameBodyTM : MultiTapeTM 3 Bool FrameBodyState :=
  ofTr .readQ fun q _ work =>
    match q with
    | .readQ =>
      match work 0 with
      | some b => ⟨0, ![ (none, 0), (none, 0), (some (some true), 1) ], none, some (.emitQ b)⟩
      | none => ⟨0, ![ (none, 0), (none, 0), (some (some false), 1) ], none, some .copySt⟩
    | .emitQ b => ⟨0, ![ (none, 1), (none, 0), (some (some b), 1) ], none, some .readQ⟩
    | .copySt =>
      match work 1 with
      | some b => ⟨0, ![ (none, 0), (none, 1), (some (some b), 1) ], none, some .copySt⟩
      | none => ⟨0, ![ (none, 0), (none, 0), (none, 0) ], none, none⟩

private lemma frameBody_readQ (input q₁ q₂ st acc out : List Bool) :
    frameBodyTM.runFrom
      (⟨some .readQ, 1, ![tapeOfList (q₁ ++ q₂), tapeOfList st, tapeOfList acc],
        ![(q₁.length : ℤ), 0, (acc.length : ℤ)], out⟩ : Cfg 3 Bool FrameBodyState input)
      (2 * q₂.length + 1) =
    ⟨some .copySt, 1,
      ![tapeOfList (q₁ ++ q₂), tapeOfList st, tapeOfList (acc ++ frame q₂)],
      ![((q₁ ++ q₂).length : ℤ), 0, ((acc ++ frame q₂).length : ℤ)], out⟩ := by
  induction q₂ generalizing q₁ acc with
  | nil =>
    simp only [List.length_nil, Nat.mul_zero, zero_add, List.append_nil, frame]
    have h0 : tapeOfList q₁ (q₁.length : ℤ) = none := by rw [tapeOfList_eq_none_iff]; omega
    change frameBodyTM.step ⟨some .readQ, 1, ![tapeOfList q₁, tapeOfList st, tapeOfList acc],
      ![(q₁.length : ℤ), 0, (acc.length : ℤ)], out⟩ = _
    rw [step_of_state rfl, frameBodyTM, tr_ofTr]
    simp only [Cfg.workTapeSymbols, Matrix.cons_val_zero, h0, Action.apply,
      moveInputPos_zero, Option.toList_none, List.append_nil]
    refine Cfg.ext rfl rfl ?_ ?_ rfl
    · funext i; fin_cases i
      · simp
      · simp
      · simp [tapeOfList_append_single]
    · funext i; fin_cases i <;> simp
  | cons b q₂ ih =>
    have hstep1 : 2 * (b :: q₂).length + 1 = 1 + (1 + (2 * q₂.length + 1)) := by simp; omega
    rw [hstep1, MultiTapeTM.runFrom_add, MultiTapeTM.runFrom_add]
    have hb0 : tapeOfList (q₁ ++ b :: q₂) (q₁.length : ℤ) = some b := by
      rw [tapeOfList_ofNat, List.getElem?_append_right (le_refl _)]
      simp
    have h1 : frameBodyTM.runFrom
        (⟨some .readQ, 1, ![tapeOfList (q₁ ++ b :: q₂), tapeOfList st, tapeOfList acc],
          ![(q₁.length : ℤ), 0, (acc.length : ℤ)], out⟩ : Cfg 3 Bool FrameBodyState input) 1 =
        ⟨some (.emitQ b), 1,
          ![tapeOfList (q₁ ++ b :: q₂), tapeOfList st, tapeOfList (acc ++ [true])],
          ![(q₁.length : ℤ), 0, ((acc ++ [true]).length : ℤ)], out⟩ := by
      change frameBodyTM.step ⟨some .readQ, 1, ![tapeOfList (q₁ ++ b :: q₂), tapeOfList st, tapeOfList acc],
          ![(q₁.length : ℤ), 0, (acc.length : ℤ)], out⟩ = _
      rw [step_of_state rfl, frameBodyTM, tr_ofTr]
      simp only [Cfg.workTapeSymbols, Matrix.cons_val_zero, hb0, Action.apply,
        moveInputPos_zero, Option.toList_none, List.append_nil]
      refine Cfg.ext rfl rfl ?_ ?_ rfl
      · funext i; fin_cases i <;> simp [tapeOfList_append_single]
      · funext i; fin_cases i <;> simp
    rw [h1]
    have h2 : frameBodyTM.runFrom
        (⟨some (.emitQ b), 1,
          ![tapeOfList (q₁ ++ b :: q₂), tapeOfList st, tapeOfList (acc ++ [true])],
          ![(q₁.length : ℤ), 0, ((acc ++ [true]).length : ℤ)], out⟩ : Cfg 3 Bool FrameBodyState input) 1 =
        ⟨some .readQ, 1,
          ![tapeOfList ((q₁ ++ [b]) ++ q₂), tapeOfList st, tapeOfList (acc ++ [true, b])],
          ![((q₁ ++ [b]).length : ℤ), 0, ((acc ++ [true, b]).length : ℤ)], out⟩ := by
      change frameBodyTM.step ⟨some (.emitQ b), 1,
          ![tapeOfList (q₁ ++ b :: q₂), tapeOfList st, tapeOfList (acc ++ [true])],
          ![(q₁.length : ℤ), 0, ((acc ++ [true]).length : ℤ)], out⟩ = _
      rw [step_of_state rfl, frameBodyTM, tr_ofTr]
      simp only [Action.apply, moveInputPos_zero, Option.toList_none, List.append_nil]
      refine Cfg.ext rfl rfl ?_ ?_ rfl
      · funext i; fin_cases i
        · simp [List.append_assoc]
        · simp
        · change Function.update (tapeOfList (acc ++ [true])) ((acc ++ [true]).length : ℤ) (some b) =
            tapeOfList (acc ++ [true, b])
          rw [show acc ++ [true, b] = (acc ++ [true]) ++ [b] by simp]
          exact (tapeOfList_append_single (acc ++ [true]) b).symm
      · funext i; fin_cases i <;> simp <;> omega
    rw [h2]
    simpa [List.append_assoc, frame] using ih (q₁ ++ [b]) (acc ++ [true, b])

private lemma frameBody_copySt (input q st₁ st₂ acc out : List Bool) :
    frameBodyTM.runFrom
      (⟨some .copySt, 1, ![tapeOfList q, tapeOfList (st₁ ++ st₂), tapeOfList acc],
        ![(q.length : ℤ), (st₁.length : ℤ), (acc.length : ℤ)], out⟩ : Cfg 3 Bool FrameBodyState input)
      (st₂.length + 1) =
    ⟨none, 1,
      ![tapeOfList q, tapeOfList (st₁ ++ st₂), tapeOfList (acc ++ st₂)],
      ![(q.length : ℤ), ((st₁ ++ st₂).length : ℤ), ((acc ++ st₂).length : ℤ)], out⟩ := by
  induction st₂ generalizing st₁ acc with
  | nil =>
    simp only [List.length_nil, zero_add, List.append_nil]
    change frameBodyTM.step ⟨some .copySt, 1, ![tapeOfList q, tapeOfList st₁, tapeOfList acc],
        ![(q.length : ℤ), (st₁.length : ℤ), (acc.length : ℤ)], out⟩ = _
    have h1 : tapeOfList st₁ (st₁.length : ℤ) = none := by rw [tapeOfList_eq_none_iff]; omega
    rw [step_of_state rfl, frameBodyTM, tr_ofTr]
    simp only [Cfg.workTapeSymbols, Matrix.cons_val_one, Matrix.cons_val_zero, h1,
      Action.apply, moveInputPos_zero, Option.toList_none, List.append_nil]
    refine Cfg.ext rfl rfl ?_ ?_ rfl
    · funext i; fin_cases i <;> simp
    · funext i; fin_cases i <;> simp
  | cons b st₂ ih =>
    rw [show (b :: st₂).length + 1 = 1 + (st₂.length + 1) by simp; omega, MultiTapeTM.runFrom_add]
    have hb1 : tapeOfList (st₁ ++ b :: st₂) (st₁.length : ℤ) = some b := by
      rw [tapeOfList_ofNat, List.getElem?_append_right (le_refl _)]
      simp
    have h1 : frameBodyTM.runFrom
        (⟨some .copySt, 1, ![tapeOfList q, tapeOfList (st₁ ++ b :: st₂), tapeOfList acc],
          ![(q.length : ℤ), (st₁.length : ℤ), (acc.length : ℤ)], out⟩ : Cfg 3 Bool FrameBodyState input) 1 =
        ⟨some .copySt, 1,
          ![tapeOfList q, tapeOfList ((st₁ ++ [b]) ++ st₂), tapeOfList (acc ++ [b])],
          ![(q.length : ℤ), ((st₁ ++ [b]).length : ℤ), ((acc ++ [b]).length : ℤ)], out⟩ := by
      change frameBodyTM.step ⟨some .copySt, 1, ![tapeOfList q, tapeOfList (st₁ ++ b :: st₂), tapeOfList acc],
          ![(q.length : ℤ), (st₁.length : ℤ), (acc.length : ℤ)], out⟩ = _
      rw [step_of_state rfl, frameBodyTM, tr_ofTr]
      simp only [Cfg.workTapeSymbols, Matrix.cons_val_one, Matrix.cons_val_zero, hb1,
        Action.apply, moveInputPos_zero, Option.toList_none, List.append_nil]
      refine Cfg.ext rfl rfl ?_ ?_ rfl
      · funext i; fin_cases i
        · simp
        · simp [List.append_assoc]
        · simp [tapeOfList_append_single]
      · funext i; fin_cases i <;> simp
    rw [h1]
    simpa [List.append_assoc] using ih (st₁ ++ [b]) (acc ++ [b])

/-- 3-tape machine writing `encPair encBits encBits (ws 0, ws 1)` onto blank tape `2`
and rewinding all three work-tape heads to `0`. -/
noncomputable def framePairTM :
    MultiTapeTM 3 Bool
      (FrameBodyState ⊕ (RewindWorkState ⊕ (RewindWorkState ⊕ RewindWorkState))) :=
  frameBodyTM.seq
    (((rewindWork Bool none).extendTapes (tapeEmb 0)).seq
      (((rewindWork Bool none).extendTapes (tapeEmb 1)).seq
        ((rewindWork Bool none).extendTapes (tapeEmb 2))))

theorem transformsTapes_framePairTM (q st : List Bool) :
    TransformsTapes framePairTM
      (fun _ ws => ws 0 = q ∧ ws 1 = st ∧ ws 2 = [])
      (fun _ _ ws' emitted =>
        ws' = ![q, st, encPair encBits encBits (q, st)] ∧ emitted = [])
      (6 * q.length + 4 * st.length + 12)
      (20 * q.length + 14 * st.length + 40) := by
  intro input ws out ⟨h0, h1, h2⟩
  have hws : ws = ![q, st, []] := by
    funext i; fin_cases i <;> simp [h0, h1, h2]
  subst hws
  let p0 := MultiTapeNTM.RunPath.ofDeterministic frameBodyTM
    (wordsCfg input (some .readQ) ![q, st, []] out) (2 * q.length + 1 + (st.length + 1))
  have hp0 : p0.last = ⟨none, 1,
      ![tapeOfList q, tapeOfList st, tapeOfList (frame q ++ st)],
      ![(q.length : ℤ), (st.length : ℤ), ((frame q ++ st).length : ℤ)], out⟩ := by
    have hlast_eq : p0.last = frameBodyTM.runFrom (wordsCfg input (some FrameBodyState.readQ) ![q, st, []] out)
        (2 * q.length + 1 + (st.length + 1)) := rfl
    rw [hlast_eq, MultiTapeTM.runFrom_add]
    have ha := frameBody_readQ input [] q st [] out
    simp only [List.nil_append, List.length_nil, Nat.cast_zero] at ha
    have hinit : wordsCfg input (some FrameBodyState.readQ) ![q, st, []] out =
        ⟨some FrameBodyState.readQ, 1, ![tapeOfList q, tapeOfList st, tapeOfList []], ![0, 0, 0], out⟩ := by
      refine Cfg.ext rfl rfl ?_ ?_ rfl <;> (funext i; fin_cases i <;> simp [wordsCfg])
    rw [hinit, ha]
    have hb := frameBody_copySt input q [] st (frame q) out
    simp only [List.nil_append, List.length_nil, Nat.cast_zero] at hb
    exact hb
  -- Rewind tape 0, tape 1, tape 2
  let r0 := MultiTapeNTM.RunPath.ofDeterministic ((rewindWork Bool none).extendTapes (tapeEmb 0))
    (⟨some .start, 1,
      ![tapeOfList q, tapeOfList st, tapeOfList (frame q ++ st)],
      ![(q.length : ℤ), (st.length : ℤ), ((frame q ++ st).length : ℤ)], out⟩ :
      Cfg 3 Bool RewindWorkState input) (q.length + 2)
  have hr0 : r0.last = ⟨none, 1,
      ![tapeOfList q, tapeOfList st, tapeOfList (frame q ++ st)],
      ![0, (st.length : ℤ), ((frame q ++ st).length : ℤ)], out⟩ := by
    have hlast_eq : r0.last = ((rewindWork Bool none).extendTapes (tapeEmb 0)).runFrom _ (q.length + 2) := rfl
    rw [hlast_eq, runFrom_tapeEmb]
    have hw : (rewindWork Bool none).runFrom
        (⟨some .start, 1, fun _ => tapeOfList q, fun _ => (q.length : ℤ), out⟩ :
          Cfg 1 Bool RewindWorkState input) (q.length + 2) =
        ⟨none, 1, fun _ => tapeOfList q, fun _ => 0, out⟩ :=
      runFrom_rewindWork_none 1 (tapeOfList q) out rfl le_rfl
    change embed (tapeEmb 0) ((rewindWork Bool none).runFrom
        (⟨some .start, 1, fun _ => tapeOfList q, fun _ => (q.length : ℤ), out⟩ :
          Cfg 1 Bool RewindWorkState input) (q.length + 2)) _ _ = _
    rw [hw]
    refine Cfg.ext rfl rfl ?_ ?_ rfl <;> (funext i; fin_cases i <;> simp [embed_tapeEmb])
  let r1 := MultiTapeNTM.RunPath.ofDeterministic ((rewindWork Bool none).extendTapes (tapeEmb 1))
    (⟨some .start, 1,
      ![tapeOfList q, tapeOfList st, tapeOfList (frame q ++ st)],
      ![0, (st.length : ℤ), ((frame q ++ st).length : ℤ)], out⟩ :
      Cfg 3 Bool RewindWorkState input) (st.length + 2)
  have hr1 : r1.last = ⟨none, 1,
      ![tapeOfList q, tapeOfList st, tapeOfList (frame q ++ st)],
      ![0, 0, ((frame q ++ st).length : ℤ)], out⟩ := by
    have hlast_eq : r1.last = ((rewindWork Bool none).extendTapes (tapeEmb 1)).runFrom _ (st.length + 2) := rfl
    rw [hlast_eq, runFrom_tapeEmb]
    have hw : (rewindWork Bool none).runFrom
        (⟨some .start, 1, fun _ => tapeOfList st, fun _ => (st.length : ℤ), out⟩ :
          Cfg 1 Bool RewindWorkState input) (st.length + 2) =
        ⟨none, 1, fun _ => tapeOfList st, fun _ => 0, out⟩ :=
      runFrom_rewindWork_none 1 (tapeOfList st) out rfl le_rfl
    change embed (tapeEmb 1) ((rewindWork Bool none).runFrom
        (⟨some .start, 1, fun _ => tapeOfList st, fun _ => (st.length : ℤ), out⟩ :
          Cfg 1 Bool RewindWorkState input) (st.length + 2)) _ _ = _
    rw [hw]
    refine Cfg.ext rfl rfl ?_ ?_ rfl <;> (funext i; fin_cases i <;> simp [embed_tapeEmb])
  let r2 := MultiTapeNTM.RunPath.ofDeterministic ((rewindWork Bool none).extendTapes (tapeEmb 2))
    (⟨some .start, 1,
      ![tapeOfList q, tapeOfList st, tapeOfList (frame q ++ st)],
      ![0, 0, ((frame q ++ st).length : ℤ)], out⟩ :
      Cfg 3 Bool RewindWorkState input) ((frame q ++ st).length + 2)
  have hr2 : r2.last = wordsCfg input none ![q, st, encPair encBits encBits (q, st)] out := by
    have hlast_eq : r2.last = ((rewindWork Bool none).extendTapes (tapeEmb 2)).runFrom _ ((frame q ++ st).length + 2) := rfl
    rw [hlast_eq, runFrom_tapeEmb]
    have hw : (rewindWork Bool none).runFrom
        (⟨some .start, 1, fun _ => tapeOfList (frame q ++ st),
          fun _ => ((frame q ++ st).length : ℤ), out⟩ :
          Cfg 1 Bool RewindWorkState input) ((frame q ++ st).length + 2) =
        ⟨none, 1, fun _ => tapeOfList (frame q ++ st), fun _ => 0, out⟩ :=
      runFrom_rewindWork_none 1 (tapeOfList (frame q ++ st)) out rfl le_rfl
    change embed (tapeEmb 2) ((rewindWork Bool none).runFrom
        (⟨some .start, 1, fun _ => tapeOfList (frame q ++ st),
          fun _ => ((frame q ++ st).length : ℤ), out⟩ :
          Cfg 1 Bool RewindWorkState input) ((frame q ++ st).length + 2)) _ _ = _
    rw [hw]
    refine Cfg.ext rfl rfl ?_ ?_ rfl <;> (funext i; fin_cases i <;> simp [embed_tapeEmb, wordsCfg, encPair])
  obtain ⟨p12, h12h, h12l, h12t, _⟩ := exists_runPath_seq (p₀ := r1) (p₁ := r2)
    (by rw [hr1]) (by rw [hr1]; rfl)
  obtain ⟨p012, h012h, h012l, h012t, _⟩ := exists_runPath_seq (p₀ := r0) (p₁ := p12)
    (by rw [hr0]) (by rw [hr0, h12h]; rfl)
  obtain ⟨p, hph, hpl, hpt, _⟩ := exists_runPath_seq (p₀ := p0) (p₁ := p012)
    (by rw [hp0]) (by rw [hp0, h012h]; simp [r0, MultiTapeNTM.RunPath.ofDeterministic, RelSeries.head,
      Cfg.mapState, Cfg.withState, handOver]; rfl)
  have hlenF : (frame q ++ st).length = 2 * q.length + 1 + st.length := by
    simp [length_frame]
  have htime : p.time ≤ 6 * q.length + 4 * st.length + 12 := by
    change p.length ≤ _
    have hp0l : p0.length = 2 * q.length + 1 + (st.length + 1) := rfl
    have hr0l : r0.length = q.length + 2 := rfl
    have hr1l : r1.length = st.length + 2 := rfl
    have hr2l : r2.length = (frame q ++ st).length + 2 := rfl
    omega
  refine ⟨![q, st, encPair encBits encBits (q, st)], [], ⟨rfl, rfl⟩, p, ?_, ?_, htime, ?_⟩
  · exact hph.trans (by
      change (wordsCfg input (some FrameBodyState.readQ) ![q, st, []] out).mapState _ = _
      rfl)
  · exact hpl.trans (by rw [h012l, h12l, hr2]; simp [Cfg.mapState, wordsCfg])
  · have hsp : p.space ≤ 3 * (p.length + 1) := by
      unfold MultiTapeNTM.RunPath.space MultiTapeNTM.RunPath.spaceUsedByTape
      calc ∑ i : Fin 3, (p.visitedByTapeHead i).card
          ≤ ∑ _i : Fin 3, (p.length + 1) := by
            refine Finset.sum_le_sum fun i _ => ?_
            unfold MultiTapeNTM.RunPath.visitedByTapeHead
            exact (Finset.card_image_le).trans (by simp)
        _ = 3 * (p.length + 1) := by simp
    exact hsp.trans (by have : p.length ≤ 6 * q.length + 4 * st.length + 12 := htime; omega)

/-- Lift a deterministic `MultiTapeTM k Bool S` to a `Routine k`. -/
noncomputable def routineOfDetTM {k : ℕ} {S : Type} [Fintype S] [DecidableEq S]
    (tm : MultiTapeTM k Bool S) (time : ℕ) : Routine k where
  State := S
  fintype := inferInstance
  decEq := inferInstance
  machine := MultiTapePTM.ofDeterministic tm
  time := time

private lemma runPath_last_eq_runFrom {k : ℕ} {S : Type} {input : List Bool}
    (tm : MultiTapeTM k Bool S) (p : tm.RunPath input) :
    p.last = tm.runFrom p.head p.length := by
  have heq := MultiTapeNTM.RunPath.eq_ofDeterministic p
  conv_lhs => rw [heq]
  rfl

/-- A `TransformsTapes` certificate on `[]` directly gives `Routine.Runs`. -/
theorem routineOfDetTM_runs {k : ℕ} {S : Type} [Fintype S] [DecidableEq S]
    (tm : MultiTapeTM k Bool S) (time : ℕ) (ws₀ ws₁ : Fin k → List Bool) {t s : ℕ}
    (hT : t ≤ time)
    (h : TransformsTapes tm (fun _ ws => ws = ws₀)
      (fun _ _ ws' emitted => ws' = ws₁ ∧ emitted = []) t s) :
    (routineOfDetTM tm time).Runs ws₀ (PMF.pure ws₁) := by
  obtain ⟨ws', emitted, ⟨hws', hem⟩, p, hhead, hlast, htime, _⟩ := h [] ws₀ [] rfl
  rw [hws', hem, List.nil_append] at hlast
  have hrun_p : tm.runFrom (wordsCfg [] (some tm.q₀) ws₀ []) p.length =
      wordsCfg [] none ws₁ [] := by
    rw [← hhead, ← runPath_last_eq_runFrom tm p, hlast]
  have htime' : p.length ≤ time := htime.trans hT
  have hrun : tm.runFrom (wordsCfg [] (some tm.q₀) ws₀ []) time =
      wordsCfg [] none ws₁ [] :=
    (MultiTapeTM.runFrom_eq_of_halt _ _ htime' (by rw [hrun_p]; rfl)).trans hrun_p
  have hlaw : (routineOfDetTM tm time).law (routineOfDetTM tm time).time
      ((routineOfDetTM tm time).startCfg ws₀) =
      PMF.pure (⟨wordsCfg [] none ws₁ [], fun o => o.elim⟩, ()) := by
    unfold Routine.law routineOfDetTM Routine.startCfg ProbOracleComp.runWith OracleComp.runWith
      MultiTapePTM.runOracleConfigFrom
    have hstep := MultiTapePTM.run_interpret_runConfigFrom_ofDeterministic (Oracle := Empty) tm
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
      time ((routineOfDetTM tm time).startCfg ws₀) ()
    have htapes : ((routineOfDetTM tm time).startCfg ws₀).tapes =
        wordsCfg [] (some tm.q₀) ws₀ [] := rfl
    rw [htapes, hrun] at hstep
    exact hstep.trans (congrArg PMF.pure (Prod.ext (Config.ext rfl (funext fun o => o.elim)) rfl))
  rw [Routine.Runs, hlaw]
  refine ⟨fun f hf => ?_, ?_⟩
  · rw [PMF.mem_support_pure_iff] at hf
    subst hf
    exact ⟨rfl, fun _ => rfl⟩
  · simp [PMF.pure_map, wordsCfg]

/-- **Universal polynomial-time handler compiler**: any deterministic `ComputableTidilyInPolyTime`
oracle handler `(q, st) ↦ (ans, st')` compiles into a single fixed-state machine with
polynomial clock `c * (L + 1) ^ e` and exact `Routine.Runs` law on `Inline.layout q [] st`. -/
theorem exists_routine_ofTidyPolyTime {f : List Bool × List Bool → List Bool × List Bool}
    (hf : ComputableTidilyInPolyTime f (encPair encBits encBits) (encPair encBits encBits)) :
    ∃ (m : ℕ) (S : Type) (_ : Fintype S) (_ : DecidableEq S)
      (tm : MultiTapeTM (m + 3) Bool S) (c e : ℕ),
      ∀ (L : ℕ) (q st : List Bool), q.length + st.length ≤ L →
        (routineOfDetTM tm (c * (L + 1) ^ e)).Runs (layout q [] st)
          (PMF.pure (layout q (f (q, st)).1 (f (q, st)).2)) := by
  classical
  -- Step 1: compile f, fst, snd on work tapes via `exists_onWords`
  obtain ⟨tf, sf, htf, hsf, hcf⟩ := hf
  obtain ⟨cf, ef, hbf⟩ := htf.exists_le
  obtain ⟨kf, Sf, hfinF, tmf, if_, of_, hne_f, hwf⟩ := hcf.exists_onWords
  have hfst_pt : ComputableTidilyInPolyTime (Prod.fst : List Bool × List Bool → List Bool)
      (encPair encBits encBits) encBits := ComputableTidilyInPolyTime.fst encBits encBits
  have hsnd_pt : ComputableTidilyInPolyTime (Prod.snd : List Bool × List Bool → List Bool)
      (encPair encBits encBits) encBits := ComputableTidilyInPolyTime.snd encBits encBits
  obtain ⟨t1, s1, ht1, _, hc1⟩ := hfst_pt
  obtain ⟨c1, e1, hb1⟩ := ht1.exists_le
  obtain ⟨k1, S1, hfin1, tm1, i1, o1, hne1, hw1⟩ := hc1.exists_onWords
  obtain ⟨t2, s2, ht2, _, hc2⟩ := hsnd_pt
  obtain ⟨c2, e2, hb2⟩ := ht2.exists_le
  obtain ⟨k2, S2, hfin2, tm2, i2, o2, hne2, hw2⟩ := hc2.exists_onWords
  -- Allocate disjoint work-tape regions inside `m + 3` tapes:
  -- 0 = query, 1 = ans, 2 = st,
  -- 3 = inBuf, 4 = outBuf,
  -- [5 .. 5 + kf + 1) = scratch for tmf (mapping if_ -> 3, of_ -> 4),
  -- [5 + kf + 1 .. 5 + kf + 1 + k1 + 1) = scratch for tm1 (mapping i1 -> 4, o1 -> 1),
  -- [5 + kf + k1 + 2 .. 5 + kf + k1 + k2 + 3) = scratch for tm2 (mapping i2 -> 4, o2 -> 2).
  let m := 2 + (kf + 1 + 2) + (k1 + 1 + 2) + (k2 + 1 + 2)
  have hK : m + 3 = 5 + (kf + 1 + 2) + (k1 + 1 + 2) + (k2 + 1 + 2) := by omega
  let mkEmb : ∀ (r : ℕ) (src dst : Fin (r + 1 + 2)), src ≠ dst →
      ∀ (dstSrc dstOut : Fin (m + 3)), dstSrc ≠ dstOut →
      ∀ (base : ℕ), base + (r + 1 + 2) ≤ m + 3 →
      dstSrc.val < base → dstOut.val < base →
      Fin (r + 1 + 2) ↪ Fin (m + 3) :=
    fun r src dst hne dstSrc dstOut hneOut base hbase hsBase hoBase =>
      ⟨fun j => if j = src then dstSrc else if j = dst then dstOut else ⟨base + j.val, by have := j.isLt; omega⟩,
       by
        intro a b hab
        have ha := a.isLt; have hb := b.isLt
        by_cases ha1 : a = src <;> by_cases hb1 : b = src
        · rw [ha1, hb1]
        · simp only [ha1, hb1, ↓reduceIte] at hab
          by_cases hb2 : b = dst
          · simp only [hb2, ↓reduceIte] at hab; exact absurd hab hneOut
          · simp only [hb2, ↓reduceIte] at hab
            have := congrArg Fin.val hab; simp at this; omega
        · simp only [ha1, hb1, ↓reduceIte] at hab
          by_cases ha2 : a = dst
          · simp only [ha2, ↓reduceIte] at hab; exact absurd hab.symm hneOut
          · simp only [ha2, ↓reduceIte] at hab
            have := congrArg Fin.val hab; simp at this; omega
        · simp only [ha1, hb1, ↓reduceIte] at hab
          by_cases ha2 : a = dst <;> by_cases hb2 : b = dst
          · rw [ha2, hb2]
          · simp only [ha2, hb2, ↓reduceIte] at hab
            have := congrArg Fin.val hab; simp at this; omega
          · simp only [ha2, hb2, ↓reduceIte] at hab
            have := congrArg Fin.val hab; simp at this; omega
          · simp only [ha2, hb2, ↓reduceIte] at hab
            have := congrArg Fin.val hab; simp at this; exact Fin.ext (by omega)⟩
  let t0 : Fin (m + 3) := ⟨0, by omega⟩
  let t1_ : Fin (m + 3) := ⟨1, by omega⟩
  let t2_ : Fin (m + 3) := ⟨2, by omega⟩
  let tIn : Fin (m + 3) := ⟨3, by omega⟩
  let tOut : Fin (m + 3) := ⟨4, by omega⟩
  let embFrame : Fin 3 ↪ Fin (m + 3) :=
    ⟨![t0, t2_, tIn], by intro a b h; fin_cases a <;> fin_cases b <;> simp [t0, t2_, tIn] at h ⊢⟩
  let embF := mkEmb kf if_ of_ hne_f tIn tOut (by intro h; have := congrArg Fin.val h; simp [tIn, tOut] at this)
    5 (by dsimp [m]; omega) (by show 3 < 5; omega) (by show 4 < 5; omega)
  let emb1 := mkEmb k1 i1 o1 hne1 tOut t1_ (by intro h; have := congrArg Fin.val h; simp [tOut, t1_] at this)
    (5 + (kf + 1 + 2)) (by dsimp [m]; omega) (by show 4 < 5 + (kf + 1 + 2); omega)
    (by show 1 < 5 + (kf + 1 + 2); omega)
  let emb2 := mkEmb k2 i2 o2 hne2 tOut t2_ (by intro h; have := congrArg Fin.val h; simp [tOut, t2_] at this)
    (5 + (kf + 1 + 2) + (k1 + 1 + 2)) (by dsimp [m]; omega)
    (by show 4 < 5 + (kf + 1 + 2) + (k1 + 1 + 2); omega)
    (by show 2 < 5 + (kf + 1 + 2) + (k1 + 1 + 2); omega)
  -- Compose the 7 deterministic stages:
  -- 1. framePairTM on (t0, t2_, tIn)
  -- 2. tmf on embF (tIn -> tOut)
  -- 3. clearWork on t2_
  -- 4. clearWork on tIn
  -- 5. tm1 on emb1 (tOut -> t1_)
  -- 6. tm2 on emb2 (tOut -> t2_)
  -- 7. clearWork on tOut
  let stage1 := framePairTM.extendTapes embFrame
  let stage2 := tmf.extendTapes embF
  let stage3 := (clearWork Bool).extendTapes (tapeEmb t2_)
  let stage4 := (clearWork Bool).extendTapes (tapeEmb tIn)
  let stage5 := tm1.extendTapes emb1
  let stage6 := tm2.extendTapes emb2
  let stage7 := (clearWork Bool).extendTapes (tapeEmb tOut)
  let tmAll := stage1.seq (stage2.seq (stage3.seq (stage4.seq (stage5.seq (stage6.seq stage7)))))
  -- Bound the total time polynomially in `L + 1` where `q.length + st.length ≤ L`.
  -- `|encPair (q, st)| = 2*|q| + 1 + |st| ≤ 2*(L+1)`
  -- `|encPair (f(q, st))| ≤ tf (q, st) ≤ cf * (2*(L+1) + 1)^ef ≤ cf * (3*(L+1))^ef`
  let E := max (max ef e1) e2
  let E_tot := max 1 (ef * (max e1 e2 + 1) + 1)
  let C_f := cf * 3 ^ ef + 1
  let C_tot := 100 + 20 * C_f + (c1 + c2 + 10) * (2 * C_f) ^ (max e1 e2 + 1)
  haveI : Fintype Sf := Fintype.ofFinite Sf
  haveI : Fintype S1 := Fintype.ofFinite S1
  haveI : Fintype S2 := Fintype.ofFinite S2
  refine ⟨m, _, inferInstance, inferInstance, tmAll, C_tot, E_tot, fun L q st hL => ?_⟩
  -- Short helper for updating layout
  set xIn : List Bool := encPair encBits encBits (q, st)
  set yOut : List Bool := encPair encBits encBits (f (q, st))
  set ans : List Bool := (f (q, st)).1
  set st' : List Bool := (f (q, st)).2
  have hxIn_len : xIn.length ≤ 2 * (L + 1) := by
    simp only [xIn, length_encPair, encBits_apply]; omega
  have htf_le : tf (q, st) ≤ C_f * (L + 1) ^ ef := by
    have h1 := hbf (q, st)
    have h2 : xIn.length + 1 ≤ 3 * (L + 1) := by omega
    calc tf (q, st) ≤ cf * (xIn.length + 1) ^ ef := h1
      _ ≤ cf * (3 * (L + 1)) ^ ef := Nat.mul_le_mul_left _ (Nat.pow_le_pow_left h2 _)
      _ = cf * 3 ^ ef * (L + 1) ^ ef := by rw [Nat.mul_pow, mul_assoc]
      _ ≤ C_f * (L + 1) ^ ef := Nat.mul_le_mul_right _ (by omega)
  have hyOut_len : yOut.length ≤ C_f * (L + 1) ^ ef :=
    (hcf.length_le (q, st)).trans htf_le
  have ht1_le : t1 (f (q, st)) ≤ c1 * (2 * C_f) ^ e1 * (L + 1) ^ (ef * e1) := by
    have h1 := hb1 (f (q, st))
    have hpow1 : 1 ≤ C_f * (L + 1) ^ ef := Nat.one_le_iff_ne_zero.mpr (by dsimp [C_f]; positivity)
    have h2 : yOut.length + 1 ≤ 2 * C_f * (L + 1) ^ ef := by
      have : 2 * C_f * (L + 1) ^ ef = C_f * (L + 1) ^ ef + C_f * (L + 1) ^ ef := by ring
      omega
    calc t1 (f (q, st)) ≤ c1 * (yOut.length + 1) ^ e1 := h1
      _ ≤ c1 * (2 * C_f * (L + 1) ^ ef) ^ e1 := Nat.mul_le_mul_left _ (Nat.pow_le_pow_left h2 _)
      _ = c1 * (2 * C_f) ^ e1 * (L + 1) ^ (ef * e1) := by rw [Nat.mul_pow, ← pow_mul, mul_assoc]
  have ht2_le : t2 (f (q, st)) ≤ c2 * (2 * C_f) ^ e2 * (L + 1) ^ (ef * e2) := by
    have h1 := hb2 (f (q, st))
    have hpow1 : 1 ≤ C_f * (L + 1) ^ ef := Nat.one_le_iff_ne_zero.mpr (by dsimp [C_f]; positivity)
    have h2 : yOut.length + 1 ≤ 2 * C_f * (L + 1) ^ ef := by
      have : 2 * C_f * (L + 1) ^ ef = C_f * (L + 1) ^ ef + C_f * (L + 1) ^ ef := by ring
      omega
    calc t2 (f (q, st)) ≤ c2 * (yOut.length + 1) ^ e2 := h1
      _ ≤ c2 * (2 * C_f * (L + 1) ^ ef) ^ e2 := Nat.mul_le_mul_left _ (Nat.pow_le_pow_left h2 _)
      _ = c2 * (2 * C_f) ^ e2 * (L + 1) ^ (ef * e2) := by rw [Nat.mul_pow, ← pow_mul, mul_assoc]
  have hans_len : ans.length ≤ C_f * (L + 1) ^ ef := by
    have := length_le_encPair_left encBits encBits (f (q, st))
    exact this.trans hyOut_len
  have hst'_len : st'.length ≤ C_f * (L + 1) ^ ef := by
    have := length_le_encPair_right encBits encBits (f (q, st))
    exact this.trans hyOut_len
  -- Intermediate word states after each stage:
  let ws0 : Fin (m + 3) → List Bool := layout q [] st
  let ws1 : Fin (m + 3) → List Bool := Function.update ws0 tIn xIn
  let ws2 : Fin (m + 3) → List Bool := Function.update ws1 tOut yOut
  let ws3 : Fin (m + 3) → List Bool := Function.update ws2 t2_ []
  let ws4 : Fin (m + 3) → List Bool := Function.update ws3 tIn []
  let ws5 : Fin (m + 3) → List Bool := Function.update ws4 t1_ ans
  let ws6 : Fin (m + 3) → List Bool := Function.update ws5 t2_ st'
  let ws7 : Fin (m + 3) → List Bool := Function.update ws6 tOut []
  have hws7_eq : ws7 = layout q ans st' := by
    funext i
    simp only [ws7, ws6, ws5, ws4, ws3, ws2, ws1, ws0, layout, Function.update_apply]
    by_cases hi0 : i.val = 0
    · have : i = t0 := Fin.ext hi0
      subst this; simp [t0, t1_, t2_, tIn, tOut]
    · by_cases hi1 : i.val = 1
      · have : i = t1_ := Fin.ext hi1
        subst this; simp [t1_, t2_, tIn, tOut]
      · by_cases hi2 : i.val = 2
        · have : i = t2_ := Fin.ext hi2
          subst this; simp [t1_, t2_, tIn, tOut]
        · by_cases hi3 : i.val = 3
          · have : i = tIn := Fin.ext hi3
            subst this; simp [t1_, t2_, tIn, tOut]
          · by_cases hi4 : i.val = 4
            · have : i = tOut := Fin.ext hi4
              subst this; simp [t1_, t2_, tIn, tOut]
            · have hne1 : i ≠ t1_ := fun h => hi1 (congrArg Fin.val h)
              have hne2 : i ≠ t2_ := fun h => hi2 (congrArg Fin.val h)
              have hne3 : i ≠ tIn := fun h => hi3 (congrArg Fin.val h)
              have hne4 : i ≠ tOut := fun h => hi4 (congrArg Fin.val h)
              simp [hne1, hne2, hne3, hne4, hi0, hi1, hi2]
  -- Helper: stage 1 (`framePairTM`)
  have hs1 : TransformsTapes stage1 (fun _ ws => ws = ws0)
      (fun _ _ ws' e => ws' = ws1 ∧ e = [])
      (6 * q.length + 4 * st.length + 12) (20 * q.length + 14 * st.length + 40 + (m + 3 - 3)) := by
    refine ((transformsTapes_framePairTM q st).extendTapes embFrame).imp ?_ ?_ le_rfl le_rfl
    · intro _ ws hws; subst hws
      refine ⟨?_, ?_, ?_⟩
      · change layout q [] st t0 = q; simp [layout, t0]
      · change layout q [] st t2_ = st; simp [layout, t2_]
      · change layout q [] st tIn = []; simp [layout, tIn]
    · intro _ ws ws' e hws ⟨⟨hpost, rfl⟩, hout⟩
      subst hws
      refine ⟨?_, rfl⟩
      funext i
      by_cases hi : i = t0
      · subst hi
        have h := congrFun hpost 0
        change ws' t0 = q at h
        rw [h]; simp [ws1, ws0, layout, t0, tIn]
      · by_cases hi2 : i = t2_
        · subst hi2
          have h := congrFun hpost 1
          change ws' t2_ = st at h
          rw [h]; simp [ws1, ws0, layout, t2_, tIn]
        · by_cases hi3 : i = tIn
          · subst hi3
            have h := congrFun hpost 2
            change ws' tIn = xIn at h
            rw [h]; simp [ws1]
          · have hnot : i ∉ Set.range embFrame := by
              rintro ⟨j, hj⟩
              fin_cases j
              · exact hi hj.symm
              · exact hi2 hj.symm
              · exact hi3 hj.symm
            rw [hout i hnot]; simp [ws1, hi3]
  -- Generic helper for `exists_onWords` embedded via `mkEmb`
  have embedOnWords : ∀ {r : ℕ} {St : Type} (tm : MultiTapeTM (r + 1 + 2) Bool St)
      (src dst : Fin (r + 1 + 2)) (hne : src ≠ dst)
      (dstSrc dstOut : Fin (m + 3)) (hneOut : dstSrc ≠ dstOut)
      (base : ℕ) (hbase : base + (r + 1 + 2) ≤ m + 3)
      (hsBase : dstSrc.val < base) (hoBase : dstOut.val < base)
      (wsA : Fin (m + 3) → List Bool) (wIn wOut : List Bool) (t s : ℕ),
      TransformsTapes tm (fun _ ws => ws = Function.update (fun _ => []) src wIn)
        (fun _ ws ws' e => ws' = Function.update ws dst wOut ∧ e = []) t s →
      wsA dstSrc = wIn → wsA dstOut = [] → (∀ l : Fin (m + 3), base ≤ l.val → wsA l = []) →
      TransformsTapes (tm.extendTapes (mkEmb r src dst hne dstSrc dstOut hneOut base hbase hsBase hoBase))
        (fun _ ws => ws = wsA)
        (fun _ _ ws' e => ws' = Function.update wsA dstOut wOut ∧ e = []) t (s + (m + 3 - (r + 1 + 2))) := by
    intro r St tm src dst hne dstSrc dstOut hneOut base hbase hsBase hoBase wsA wIn wOut t s
      htm hsrc hdst hrest
    let emb := mkEmb r src dst hne dstSrc dstOut hneOut base hbase hsBase hoBase
    have hemb_src : emb src = dstSrc := by
      change (if src = src then dstSrc else _) = dstSrc; simp
    have hemb_dst : emb dst = dstOut := by
      change (if dst = src then dstSrc else if dst = dst then dstOut else _) = dstOut
      simp [hne.symm]
    refine (htm.extendTapes emb).imp ?_ ?_ le_rfl le_rfl
    · intro _ ws hws; subst hws
      funext j
      by_cases hj1 : j = src
      · subst hj1; rw [hemb_src, Function.update_self, hsrc]
      · by_cases hj2 : j = dst
        · subst hj2; rw [hemb_dst, Function.update_of_ne hj1, hdst]
        · rw [Function.update_of_ne hj1]
          have hval : emb j = ⟨base + j.val, by have := j.isLt; omega⟩ := by
            change (if j = src then dstSrc else if j = dst then dstOut else _) = _
            simp [hj1, hj2]
          rw [hval]
          exact hrest ⟨base + j.val, by have := j.isLt; omega⟩ (by simp)
    · intro _ ws ws' e hws ⟨⟨hpost, rfl⟩, hout⟩
      subst hws
      refine ⟨?_, rfl⟩
      funext l
      by_cases hl : l ∈ Set.range emb
      · obtain ⟨j, rfl⟩ := hl
        have hj := congrFun hpost j
        by_cases hjd : j = dst
        · subst hjd
          rw [Function.update_self] at hj
          rw [hemb_dst, Function.update_self]
          rwa [hemb_dst] at hj
        · rw [Function.update_of_ne hjd] at hj
          have hne_l : emb j ≠ dstOut := by
            intro heq; apply hjd; exact emb.injective (heq.trans hemb_dst.symm)
          rw [hj, Function.update_of_ne hne_l]
      · have hne_l : l ≠ dstOut := by
          intro heq; subst heq; exact hl ⟨dst, hemb_dst⟩
        rw [hout l hl, Function.update_of_ne hne_l]
  have hs2 := embedOnWords tmf if_ of_ hne_f tIn tOut
    (by intro h; have := congrArg Fin.val h; simp [tIn, tOut] at this)
    5 (by dsimp [m]; omega) (by show 3 < 5; omega) (by show 4 < 5; omega)
    ws1 xIn yOut _ _ (hwf (q, st))
    (by simp [ws1]) (by simp [ws1, ws0, layout, tOut, tIn])
    (fun l hl => by
      have hne : l ≠ tIn := fun h => by subst h; simp [tIn] at hl
      simp [ws1, ws0, layout, hne, show l.val ≠ 0 by omega, show l.val ≠ 1 by omega,
        show l.val ≠ 2 by omega])
  have hs3 : TransformsTapes stage3 (fun _ ws => ws = ws2)
      (fun _ _ ws' e => ws' = ws3 ∧ e = [])
      (3 * (st.length + 1)) (st.length + 1 + (m + 3)) := by
    refine (transformsTapes_clearWork_tapeEmb t2_ st).imp ?_ ?_ le_rfl le_rfl
    · intro _ ws hws; subst hws
      simp [ws2, ws1, ws0, layout, t2_, tIn, tOut]
    · intro _ ws ws' e hws ⟨hupd, he⟩; subst hws; subst he; exact ⟨hupd, rfl⟩
  have hs4 : TransformsTapes stage4 (fun _ ws => ws = ws3)
      (fun _ _ ws' e => ws' = ws4 ∧ e = [])
      (3 * (xIn.length + 1)) (xIn.length + 1 + (m + 3)) := by
    refine (transformsTapes_clearWork_tapeEmb tIn xIn).imp ?_ ?_ le_rfl le_rfl
    · intro _ ws hws; subst hws
      simp [ws3, ws2, ws1, t2_, tIn, tOut]
    · intro _ ws ws' e hws ⟨hupd, he⟩; subst hws; subst he; exact ⟨hupd, rfl⟩
  have hs5 := embedOnWords tm1 i1 o1 hne1 tOut t1_
    (by intro h; have := congrArg Fin.val h; simp [tOut, t1_] at this)
    (5 + (kf + 1 + 2)) (by dsimp [m]; omega)
    (by show 4 < 5 + (kf + 1 + 2); omega) (by show 1 < 5 + (kf + 1 + 2); omega)
    ws4 yOut ans _ _ (hw1 (f (q, st)))
    (by simp [ws4, ws3, ws2, tIn, t2_, tOut])
    (by simp [ws4, ws3, ws2, ws1, ws0, layout, t1_, t2_, tIn, tOut])
    (fun l hl => by
      have hne1_ : l ≠ tIn := fun h => by subst h; simp [tIn] at hl; omega
      have hne2_ : l ≠ t2_ := fun h => by subst h; simp [t2_] at hl; omega
      have hne3_ : l ≠ tOut := fun h => by subst h; simp [tOut] at hl; omega
      simp [ws4, ws3, ws2, ws1, ws0, layout, hne1_, hne2_, hne3_,
        show l.val ≠ 0 by omega, show l.val ≠ 1 by omega, show l.val ≠ 2 by omega])
  have hs6 := embedOnWords tm2 i2 o2 hne2 tOut t2_
    (by intro h; have := congrArg Fin.val h; simp [tOut, t2_] at this)
    (5 + (kf + 1 + 2) + (k1 + 1 + 2)) (by dsimp [m]; omega)
    (by show 4 < 5 + (kf + 1 + 2) + (k1 + 1 + 2); omega)
    (by show 2 < 5 + (kf + 1 + 2) + (k1 + 1 + 2); omega)
    ws5 yOut st' _ _ (hw2 (f (q, st)))
    (by simp [ws5, ws4, ws3, ws2, t1_, tIn, t2_, tOut])
    (by simp [ws5, ws4, ws3, t1_, tIn, t2_])
    (fun l hl => by
      have hne0_ : l ≠ t1_ := fun h => by subst h; simp [t1_] at hl; omega
      have hne1_ : l ≠ tIn := fun h => by subst h; simp [tIn] at hl; omega
      have hne2_ : l ≠ t2_ := fun h => by subst h; simp [t2_] at hl; omega
      have hne3_ : l ≠ tOut := fun h => by subst h; simp [tOut] at hl; omega
      simp [ws5, ws4, ws3, ws2, ws1, ws0, layout, hne0_, hne1_, hne2_, hne3_,
        show l.val ≠ 0 by omega, show l.val ≠ 1 by omega, show l.val ≠ 2 by omega])
  have hs7 : TransformsTapes stage7 (fun _ ws => ws = ws6)
      (fun _ _ ws' e => ws' = ws7 ∧ e = [])
      (3 * (yOut.length + 1)) (yOut.length + 1 + (m + 3)) := by
    refine (transformsTapes_clearWork_tapeEmb tOut yOut).imp ?_ ?_ le_rfl le_rfl
    · intro _ ws hws; subst hws
      simp [ws6, ws5, ws4, ws3, ws2, t1_, t2_, tIn, tOut]
    · intro _ ws ws' e hws ⟨hupd, he⟩; subst hws; subst he; exact ⟨hupd, rfl⟩
  -- Chain all 7 stages cleanly
  have seqChain : ∀ {k : ℕ} {Sa Sb : Type} {ma : MultiTapeTM k Bool Sa} {mb : MultiTapeTM k Bool Sb}
      {wA wB wC : Fin k → List Bool} {ta sa tb sb : ℕ},
      TransformsTapes ma (fun _ ws => ws = wA) (fun _ _ ws' e => ws' = wB ∧ e = []) ta sa →
      TransformsTapes mb (fun _ ws => ws = wB) (fun _ _ ws' e => ws' = wC ∧ e = []) tb sb →
      TransformsTapes (ma.seq mb) (fun _ ws => ws = wA) (fun _ _ ws' e => ws' = wC ∧ e = [])
        (ta + tb) (sa + sb) := by
    intro k Sa Sb ma mb wA wB wC ta sb_ tb sb ha hb
    refine (transformsTapes_seq ha hb (fun _ _ _ _ _ h => h.1)).imp (fun _ _ h => h) ?_ le_rfl le_rfl
    rintro _ _ _ _ _ ⟨_, _, _, ⟨rfl, rfl⟩, ⟨rfl, rfl⟩, rfl⟩
    exact ⟨rfl, rfl⟩
  have hall := seqChain hs1 (seqChain hs2 (seqChain hs3 (seqChain hs4 (seqChain hs5 (seqChain hs6 hs7)))))
  rw [hws7_eq] at hall
  refine routineOfDetTM_runs tmAll (C_tot * (L + 1) ^ E_tot) (layout q [] st)
    (layout q ans st') ?_ hall
  -- Final arithmetic check: sum of the 7 stage time bounds ≤ C_tot * (L + 1) ^ E_tot
  have hL1 : 1 ≤ L + 1 := by omega
  have hp1 : L + 1 ≤ (L + 1) ^ E_tot := by
    simpa using Nat.pow_le_pow_right hL1 (show 1 ≤ E_tot by omega)
  have hpef : (L + 1) ^ ef ≤ (L + 1) ^ E_tot :=
    Nat.pow_le_pow_right hL1 (by have : ef ≤ ef * (max e1 e2 + 1) := Nat.le_mul_of_pos_right _ (by omega); omega)
  have hpe1 : (L + 1) ^ (ef * e1) ≤ (L + 1) ^ E_tot :=
    Nat.pow_le_pow_right hL1 (by
      have : ef * e1 ≤ ef * (max e1 e2 + 1) := Nat.mul_le_mul_left _ (by omega)
      omega)
  have hpe2 : (L + 1) ^ (ef * e2) ≤ (L + 1) ^ E_tot :=
    Nat.pow_le_pow_right hL1 (by
      have : ef * e2 ≤ ef * (max e1 e2 + 1) := Nat.mul_le_mul_left _ (by omega)
      omega)
  have hc1_le : (2 * C_f) ^ e1 ≤ (2 * C_f) ^ (max e1 e2 + 1) :=
    Nat.pow_le_pow_right (by omega) (by omega)
  have hc2_le : (2 * C_f) ^ e2 ≤ (2 * C_f) ^ (max e1 e2 + 1) :=
    Nat.pow_le_pow_right (by omega) (by omega)
  have h1_le : 1 ≤ (L + 1) ^ E_tot := Nat.one_le_pow _ _ hL1
  have hsum1 : 6 * q.length + 4 * st.length + 12 + (3 * (st.length + 1) + 3 * (xIn.length + 1)) ≤
      40 * (L + 1) := by omega
  have hsum2 : (tf (q, st) + yOut.length + 6) + (ans.length + 6) + (st'.length + 6) +
      3 * (yOut.length + 1) ≤ 7 * C_f * (L + 1) ^ ef + 21 := by
    have h7 : 7 * C_f * (L + 1) ^ ef = 7 * (C_f * (L + 1) ^ ef) := by ring
    omega
  have hsum3 : t1 (f (q, st)) + t2 (f (q, st)) ≤
      (c1 + c2) * (2 * C_f) ^ (max e1 e2 + 1) * (L + 1) ^ E_tot := by
    have ha : t1 (f (q, st)) ≤ c1 * (2 * C_f) ^ (max e1 e2 + 1) * (L + 1) ^ E_tot :=
      ht1_le.trans (Nat.mul_le_mul (Nat.mul_le_mul_left _ hc1_le) hpe1)
    have hb : t2 (f (q, st)) ≤ c2 * (2 * C_f) ^ (max e1 e2 + 1) * (L + 1) ^ E_tot :=
      ht2_le.trans (Nat.mul_le_mul (Nat.mul_le_mul_left _ hc2_le) hpe2)
    calc t1 (f (q, st)) + t2 (f (q, st))
        ≤ c1 * (2 * C_f) ^ (max e1 e2 + 1) * (L + 1) ^ E_tot +
          c2 * (2 * C_f) ^ (max e1 e2 + 1) * (L + 1) ^ E_tot := Nat.add_le_add ha hb
      _ = (c1 + c2) * (2 * C_f) ^ (max e1 e2 + 1) * (L + 1) ^ E_tot := by ring
  have hmul1 : 40 * (L + 1) ≤ 40 * (L + 1) ^ E_tot := Nat.mul_le_mul_left _ hp1
  have hmul2 : 7 * C_f * (L + 1) ^ ef ≤ 7 * C_f * (L + 1) ^ E_tot := Nat.mul_le_mul_left _ hpef
  have hmul3 : 21 ≤ 21 * (L + 1) ^ E_tot := Nat.le_mul_of_pos_right _ h1_le
  have hC : 40 + 7 * C_f + 21 + (c1 + c2) * (2 * C_f) ^ (max e1 e2 + 1) ≤ C_tot := by
    dsimp only [C_tot]
    have hmul : (c1 + c2) * (2 * C_f) ^ (max e1 e2 + 1) ≤
        (c1 + c2 + 10) * (2 * C_f) ^ (max e1 e2 + 1) := Nat.mul_le_mul_right _ (by omega)
    omega
  have hfinal : (40 + 7 * C_f + 21 + (c1 + c2) * (2 * C_f) ^ (max e1 e2 + 1)) * (L + 1) ^ E_tot ≤
      C_tot * (L + 1) ^ E_tot := Nat.mul_le_mul_right _ hC
  have h1' : ((encPair encBits encBits) (f (q, st))).length = yOut.length := rfl
  have h2' : (encBits (f (q, st)).1).length = ans.length := rfl
  have h3' : (encBits (f (q, st)).2).length = st'.length := rfl
  rw [h1', h2', h3']
  linarith

end PolyRoutine

end LatticeIR
