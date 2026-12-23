import MxxStd.Foundations.MerklePuzzle.Games

/-! # The games of the `MerklePuzzle` submission as oracle programs

`mismatch_eventProb` and `recovery_eventProb`: each game's event law is that of an oracle
program, used by `SigabaNeoStd.Foundations.MerklePuzzle.Interface`.

**Generic lemmas** (namespace `SigabaNeo.DSL`; candidates for `SigabaNeoDSL/Vocab`). Unlike the
pending-receive lemmas of `SigabaNeoDSL.Vocab.Lemmas`, they allow adversary channels to the
submission's oracles (`advOps ≠ 0`):

* `Prog.advance_drawable_ext`, `Prog.advance_drawable_ofImpl`: a call that uses the oracles runs
  the machine on the shared history.
* `runWith_ended`: once the script has ended and declares no game oracle, the adversary's queries
  change only the history (`Ctx.extLog`).
* `eventProb_of_ended`: so the event of a script that never waits for the adversary is that of
  the end of `advance`, whatever the adversary.

**`KeyRecovery`.** After the transcript is sent, the challenger's state is represented by the
adversary's guess (if sent) and the history (`repState`); `jointRoute_step` says that `advRoute`
followed by the public queries simulates `handler` under this representation, and
`ProbOracleComp.runWith_map_state` and `ProbOracleComp.runWith_run_interpret` give
`recovery_adv`.
-/

namespace SigabaNeo.DSL

open Cslib

variable {α β : Type}

/-- A call that uses the submission's oracles runs on the shared history; its output words are
decoded at `β` (a fault if they do not decode). -/
theorem Prog.advance_drawable_ext [Outs β] (f : Ext → StateT (List ExtEntry) PMF (List Bits))
    (k : β → Prog α) (c : Ctx) :
    Prog.advance (Drawable.prog (Call.ext f : Call β) k) c = (f c.ext c.extLog).bind fun r =>
      Prog.advance (match (Outs.decodeOuts r.1 : Option β) with
        | some b => k b | none => .fault) { c with extLog := r.2 } := by
  simp only [Drawable.prog, Prog.advance, Ctx.step, Call.step, PMF.bind_map]
  congr 1
  funext r
  simp only [Function.comp_def, HasBits.fromBits_bits, Option.bind_some]
  rfl

/-- Two words decode as a pair of words. -/
theorem decodeOuts_pair (l : List Bits) (h : l.length = 2) :
    (Outs.decodeOuts l : Option (Bits × Bits)) = some (l.getD 0 [], l.getD 1 []) := by
  match l, h with
  | [a, b], _ =>
    show ((fromBits a : Option Bits).bind fun x => (Outs.decodeOuts [b] : Option Bits).map (x, ·)) = _
    simp [Prog.fromBits_word]

/-- One word decodes as a word. -/
theorem decodeOuts_one (l : List Bits) (h : l.length = 1) :
    (Outs.decodeOuts l : Option Bits) = some (l.getD 0 []) := by
  match l, h with
  | [a], _ => simp [Prog.fromBits_word]

section Ended

variable {ops : ℕ}

/-- A query on a channel other than `0`, when no game oracle is declared, changes only the history
of the submission's oracles. -/
theorem handler_ne_zero_support {q : Fin ops × Bits} (h0 : q.1.val ≠ 0) (p : Prog α) {c : Ctx}
    (hc : c.oracles = []) :
    ∀ y ∈ (handler q (⟨p, c⟩ : GameState α)).support,
      y.2 = ⟨p, { c with extLog := y.2.ctx.extLog }⟩ := by
  intro y hy
  rw [handler_cont h0, PMF.mem_support_map_iff] at hy
  obtain ⟨r, hr, rfl⟩ := hy
  simp only [GameState.mk.injEq, true_and]
  simp only [handler, h0, ite_false] at hr
  split at hr
  · unfold answerExt at hr
    rw [PMF.mem_support_map_iff] at hr
    obtain ⟨r', -, rfl⟩ := hr
    rfl
  · unfold answerOracle at hr
    simp only [hc, List.getElem?_nil] at hr
    rw [PMF.mem_support_pure_iff] at hr
    subst hr
    rfl

/-- After the script has ended (no pending `receive`) and with no game oracle, the adversary's
queries change only the history of the submission's oracles. -/
theorem runWith_ended (p : Prog α) (hp : ∀ k, p ≠ .receive k) {c : Ctx} (hc : c.oracles = [])
    (P : ProbOracleComp (fun _ : Fin ops × Bits => Bits) Bits) :
    ∀ x ∈ (ProbOracleComp.runWith handler P (⟨p, c⟩ : GameState α)).support,
      x.2 = ⟨p, { c with extLog := x.2.ctx.extLog }⟩ := by
  intro x hx
  refine ProbOracleComp.runWith_invariant handler
    (fun t : GameState α => t = ⟨p, { c with extLog := t.ctx.extLog }⟩) ?_ P _ rfl x.1 x.2 hx
  intro q t ht a t' hmem
  rw [ht] at hmem
  by_cases h0 : q.1.val = 0
  · have : handler q (⟨p, { c with extLog := t.ctx.extLog }⟩ : GameState α) =
        PMF.pure ([], ⟨p, { c with extLog := t.ctx.extLog }⟩) := by
      simp only [handler, h0, ite_true]
    rw [this, PMF.mem_support_pure_iff] at hmem
    cases hmem
    rfl
  · exact handler_ne_zero_support h0 p (c := { c with extLog := t.ctx.extLog }) hc _ hmem

/-- The probability of an event is that of `true` in the law of the event. -/
theorem prob_eq_map {γ : Type} (μ : PMF γ) (E : γ → Bool) : prob μ E = prob (μ.map E) id := by
  unfold prob
  rw [PMF.toOuterMeasure_map_apply]
  rfl

/-- A law whose support is mapped to one value is the point mass there. -/
theorem PMF.map_eq_pure_of_support {γ δ : Type} (μ : PMF γ) (f : γ → δ) (v : δ)
    (h : ∀ x ∈ μ.support, f x = v) : μ.map f = PMF.pure v := by
  rw [PMF.map, PMF.bind_congr_support μ (g := fun _ => PMF.pure v) fun x hx => by
    simp only [Function.comp, h x hx], PMF.bind_const]

/-- **A script that never waits for the adversary.** If the script runs to its end before the
adversary starts and declares no game oracle, its event is that of the end of `advance`, whatever
the adversary. -/
theorem eventProb_of_ended (g : Prog Bool) (input : Bits) (A : Machine ops) (E : Ext)
    (h : ∀ r ∈ (Prog.advance g { ext := E }).support,
      (∀ k, r.2.1 ≠ .receive k) ∧ r.2.2.oracles = []) :
    g.eventProb input A E =
      prob ((Prog.advance g { ext := E }).map fun r => Result.event ⟨[], r.2.1, r.2.2⟩) id := by
  unfold Prog.eventProb
  rw [prob_eq_map]
  congr 1
  rw [Prog.run, PMF.map_bind, ← PMF.bind_pure_comp]
  refine PMF.bind_congr_support _ fun r hr => ?_
  obtain ⟨hrecv, hor⟩ := h r hr
  rw [PMF.map_bind, Function.comp_apply]
  rw [PMF.bind_congr_support _ (g := fun _ => PMF.pure (Result.event ⟨[], r.2.1, r.2.2⟩)),
    PMF.bind_const]
  intro o ho
  have ho2 := runWith_ended r.2.1 hrecv hor _ o ho
  rcases o with ⟨out, ⟨cont, ctx⟩⟩
  simp only [GameState.mk.injEq] at ho2
  obtain ⟨hcont, hctx⟩ := ho2
  subst hcont
  have hf : ctx.faulted = r.2.2.faulted := by rw [hctx]
  generalize r.2.1 = p at hrecv ⊢
  cases p <;> first | exact absurd rfl (hrecv _) | simp [PMF.pure_map, Result.event, hf]

end Ended

/-- `decodeTuple n` always gives `n` words. -/
theorem length_decodeTuple (n : ℕ) (w : Bits) : (decodeTuple n w).length = n := by
  unfold decodeTuple
  split
  · exact (Classical.choose_spec ‹∃ xs : List Bits, xs.length = n ∧ encodeTuple xs = w›).1
  · exact List.length_replicate

/-- An algorithm of an implementation with oracle channels runs its machine on the shared history,
with the public algorithms only. -/
theorem Prog.advance_drawable_ofImpl [Outs β] {Alg : Type} {sig : Alg → AlgSig} {n : ℕ}
    (impl : Impl sig (n + 1)) (a : Alg) (pw : Bits) (xs : List Bits) (k : β → Prog α) (c : Ctx) :
    Prog.advance (Drawable.prog (Call.ofImpl impl a pw xs : Call β) k) c =
      (c.ext.runMachine false (impl.machine a) (encodeTuple (pw :: xs)) c.extLog).bind fun r =>
        Prog.advance (match (Outs.decodeOuts (decodeTuple (sig a).outputs.length r.1) : Option β)
          with | some b => k b | none => .fault) { c with extLog := r.2 } := by
  rw [show (Call.ofImpl impl a pw xs : Call β) = .ext fun E log =>
      (E.runMachine false (impl.machine a) (encodeTuple (pw :: xs)) log).map fun r =>
        (decodeTuple (sig a).outputs.length r.1, r.2) from rfl, Prog.advance_drawable_ext,
    PMF.bind_map]
  rfl

end SigabaNeo.DSL

namespace SigabaNeo.MerklePuzzle.Interface

open Cslib SigabaNeo SigabaNeo.DSL SigabaNeo.Foundations

/-- `Prog.advance_drawable_ofImpl` for the implementations of the submission (`O.ops = 2`). -/
theorem advance_alg {α β : Type} [Outs β] (impl : Impl KeyAgreement.sig O.ops)
    (a : KeyAgreement.Alg) (pw : Bits) (xs : List Bits) (k : β → Prog α) (c : Ctx) :
    Prog.advance (Drawable.prog (Call.ofImpl impl a pw xs : Call β) k) c =
      (c.ext.runMachine false (impl.machine a) (encodeTuple (pw :: xs)) c.extLog).bind fun r =>
        Prog.advance (match (Outs.decodeOuts
            (decodeTuple (KeyAgreement.sig a).outputs.length r.1) : Option β)
          with | some b => k b | none => .fault) { c with extLog := r.2 } :=
  Prog.advance_drawable_ofImpl (n := 1) impl a pw xs k c

/-- An algorithm's program, its public queries answered by `E`, is its run on the history. -/
theorem runWith_algProg (E : Ext) (M : Machine O.ops) (x : Bits) (log : List ExtEntry) :
    ProbOracleComp.runWith (pubQuery E) (algProg M x) log = E.runMachine false M x log := rfl

theorem sig_Alice₁ : (KeyAgreement.sig .Alice₁).outputs.length = 2 := rfl
theorem sig_Bob : (KeyAgreement.sig .Bob).outputs.length = 2 := rfl
theorem sig_Alice₂ : (KeyAgreement.sig .Alice₂).outputs.length = 1 := rfl

/-- The run of `KeyMismatch` up to its end. -/
theorem advance_mismatch (impl : ImplFam) (κ : ℕ) (E : Ext) :
    Prog.advance (mismatchGame impl κ) { ext := E } =
      (E.runMachine false ((impl κ).machine .Alice₁) (encodeTuple [pw κ]) []).bind fun r₁ =>
      (E.runMachine false ((impl κ).machine .Bob)
          (encodeTuple [pw κ, (decodeTuple 2 r₁.1).getD 0 []]) r₁.2).bind fun r₂ =>
      (E.runMachine false ((impl κ).machine .Alice₂)
          (encodeTuple [pw κ, (decodeTuple 2 r₁.1).getD 1 [], (decodeTuple 2 r₂.1).getD 0 []])
          r₂.2).bind fun r₃ =>
      PMF.pure ([], Prog.ret ((decodeTuple 1 r₃.1).getD 0 [] ≠ (decodeTuple 2 r₂.1).getD 1 []),
        { ext := E, extLog := r₃.2 }) := by
  unfold mismatchGame
  simp only [advance_alg, sig_Alice₁, sig_Bob, sig_Alice₂,
    decodeOuts_pair _ (length_decodeTuple _ _), decodeOuts_one _ (length_decodeTuple _ _),
    Prog.bits_word]
  rfl

/-- **`KeyMismatch` is its honest run**, whatever the adversary (it runs only after the script has
ended, and its queries change nothing but the history). -/
theorem mismatch_eventProb (impl : ImplFam) (κ : ℕ) (A : Machine (1 + O.ops + 0))
    (J : OracleImpl O.ops) :
    (mismatchGame impl κ).eventProb (pw κ) A (Ext.of O J) =
      progProb (Ext.of O J) (mismatchProg impl κ) := by
  rw [eventProb_of_ended]
  · unfold progProb
    congr 1
    rw [advance_mismatch]
    unfold mismatchProg
    simp only [ProbOracleComp.runWith_bind, ProbOracleComp.runWith_pure, runWith_algProg,
      PMF.map_bind, PMF.pure_map]
    simp [Result.event, Prog.ret]
  · intro r hr
    rw [advance_mismatch] at hr
    simp only [PMF.mem_support_bind_iff, PMF.mem_support_pure_iff] at hr
    obtain ⟨_, -, _, -, _, -, rfl⟩ := hr
    exact ⟨fun _ h => (by cases h), rfl⟩

/-! ### `KeyRecovery` -/

/-- The challenger of `KeyRecovery` after the transcript is sent, from the guess (if sent) and the
history. -/
noncomputable def repState (k : Bits) (c : Ctx) : Option Bits × List ExtEntry → GameState Bool
  | (none, l) => ⟨Prog.recv fun k' : Bits => Prog.ret (k' = k), { c with extLog := l }⟩
  | (some g, l) => ⟨Prog.ret (g = k), { c with extLog := l }⟩

/-- `advRoute` followed by the public queries, as one handler on the joint state. -/
noncomputable def jointRoute (E : Ext) (q : Fin (1 + O.ops + 0) × Bits) :
    StateT (Option Bits × List ExtEntry) PMF Bits := fun st =>
  (ProbOracleComp.runWith (pubQuery E) ((advRoute q).run st.1) st.2).map
    (fun ⟨⟨a, b⟩, c⟩ => (a, b, c))

/-- Every message is a guess: `recvK` ignores none. -/
theorem recvK_ret (k w : Bits) :
    Prog.recvK (fun k' : Bits => Prog.ret (k' = k)) w = Prog.ret (w = k) := by
  simp [Prog.recvK, Prog.fromBits_word]

/-- The submission's oracles have two algorithms. -/
theorem ops_eq : O.ops = 2 := rfl

/-- `jointRoute` simulates the challenger of `KeyRecovery` after the transcript is sent. -/
theorem jointRoute_step (k : Bits) (J : OracleImpl O.ops) (c : Ctx) (hc : c.ext = Ext.of O J)
    (q : Fin (1 + O.ops + 0) × Bits) (st : Option Bits × List ExtEntry) :
    (jointRoute (Ext.of O J) q st).map (fun x => (x.1, repState k c x.2)) =
      handler q (repState k c st) := by
  rcases q with ⟨⟨i, hi⟩, w⟩
  rcases st with ⟨o, l⟩
  by_cases h0 : i = 0
  · subst h0
    cases o with
    | none =>
      simp only [jointRoute, advRoute, StateT.run, ite_true, ProbOracleComp.runWith_pure,
        PMF.pure_map]
      simp only [handler, repState, ite_true, Prog.recv]
      rw [recvK_ret]
      simp only [Prog.ret, Prog.advance, PMF.pure_map]
      rfl
    | some g =>
      simp only [jointRoute, advRoute, StateT.run, ite_true, ProbOracleComp.runWith_pure,
        PMF.pure_map]
      simp only [handler, repState, ite_true, Prog.ret]
  · have hlt : i - 1 < O.ops := by rw [ops_eq] at hi ⊢; omega
    have hle : i ≤ (Ext.of O J).advOps := by show i ≤ O.ops; rw [ops_eq] at hi ⊢; omega
    simp only [jointRoute, advRoute, StateT.run, h0, ite_false, dite_eq_left hlt,
      ProbOracleComp.runWith_map, ProbOracleComp.runWith_query, PMF.map_comp]
    cases o <;>
    · simp only [repState, handler, h0, ite_false]
      have hle' : i ≤ c.ext.advOps := hc ▸ hle
      simp only [hle', ite_true]
      unfold answerExt pubQuery
      rw [hc]
      rfl

/-- The event at the end, from the represented state: the guess if sent, the output otherwise. -/
theorem finResult_repState (k : Bits) (c : Ctx) (hf : c.faulted = false) (a : Bits)
    (st : Option Bits × List ExtEntry) :
    (finResult (a, repState k c st)).map Result.event = PMF.pure (decide (st.1.getD a = k)) := by
  rcases st with ⟨_ | g, l⟩
  · simp only [repState, finResult, Prog.recv, PMF.map_comp]
    rw [recvK_ret]
    simp only [Prog.ret, Prog.drain, PMF.pure_map, Function.comp_def, Result.event, hf,
      Bool.false_or]
    congr
  · simp only [repState, finResult, Prog.ret, PMF.pure_map, Result.event, hf, Bool.false_or,
      Option.getD_some]
    congr

/-- **The adversary of `KeyRecovery`**, once the transcript is sent, is the program run through
`advRoute`. -/
theorem recovery_adv (k : Bits) (J : OracleImpl O.ops) (c : Ctx) (hc : c.ext = Ext.of O J)
    (hf : c.faulted = false) (P : ProbOracleComp (fun _ : Fin (1 + O.ops + 0) × Bits => Bits) Bits) :
    ((ProbOracleComp.runWith handler P
        (⟨Prog.recv fun k' : Bits => Prog.ret (k' = k), c⟩ : GameState Bool)).bind
        finResult).map Result.event =
      (ProbOracleComp.runWith (pubQuery (Ext.of O J)) ((OracleComp.interpret
        (OracleComp.sumHandler (fun n => StateT.lift (ProbOracleComp.sample (ProbComp.unifFin n)))
          advRoute) P).run none) c.extLog).map fun r => decide (r.1.2.getD r.1.1 = k) := by
  rw [ProbOracleComp.runWith_run_interpret]
  have hstart : (⟨Prog.recv fun k' : Bits => Prog.ret (k' = k), c⟩ : GameState Bool) =
      repState k c (none, c.extLog) := rfl
  rw [hstart, ← ProbOracleComp.runWith_map_state (jointRoute (Ext.of O J)) handler
    (repState k c) (jointRoute_step k J c hc) P (none, c.extLog)]
  change _ = ((ProbOracleComp.runWith (jointRoute (Ext.of O J)) P (none, c.extLog)).map _).map _
  rw [PMF.map_comp, PMF.map_bind, PMF.bind_map, ← PMF.bind_pure_comp]
  congr 1
  funext x
  simp only [Function.comp_apply]
  rw [finResult_repState k c hf]

/-- The run of `KeyRecovery` up to its `receive`. -/
theorem advance_recovery (impl : ImplFam) (κ : ℕ) (E : Ext) :
    Prog.advance (recoveryGame impl κ) { ext := E } =
      (E.runMachine false ((impl κ).machine .Alice₁) (encodeTuple [pw κ]) []).bind fun r₁ =>
      (E.runMachine false ((impl κ).machine .Bob)
          (encodeTuple [pw κ, (decodeTuple 2 r₁.1).getD 0 []]) r₁.2).bind fun r₂ =>
      PMF.pure ([bits ((decodeTuple 2 r₁.1).getD 0 [], (decodeTuple 2 r₂.1).getD 0 [])],
        Prog.recv fun k' : Bits => Prog.ret (k' = (decodeTuple 2 r₂.1).getD 1 []),
        { ext := E, extLog := r₂.2 }) := by
  unfold recoveryGame
  simp only [advance_alg, sig_Alice₁, sig_Bob, decodeOuts_pair _ (length_decodeTuple _ _),
    Prog.bits_word, Prog.advance_give, Prog.advance_recv, PMF.pure_map]

/-- **`KeyRecovery` is one oracle program.** -/
theorem recovery_eventProb (impl : ImplFam) (κ : ℕ) (A : Machine (1 + O.ops + 0))
    (J : OracleImpl O.ops) :
    (recoveryGame impl κ).eventProb (pw κ) A (Ext.of O J) =
      progProb (Ext.of O J) (recoveryProg impl A κ) := by
  unfold Prog.eventProb progProb
  rw [prob_eq_map]
  congr 1
  rw [run_eq, advance_recovery]
  unfold recoveryProg
  simp only [ProbOracleComp.runWith_bind, ProbOracleComp.runWith_pure, runWith_algProg,
    PMF.map_bind, PMF.bind_bind, PMF.pure_bind]
  refine congrArg _ (funext fun r₁ => congrArg _ (funext fun r₂ => ?_))
  have h := recovery_adv ((decodeTuple 2 r₂.1).getD 1 []) J { ext := Ext.of O J, extLog := r₂.2 }
    rfl rfl (A.machine.runOracle A.time
      (Prog.instanceWord [pw κ, bits ((decodeTuple 2 r₁.1).getD 0 [], (decodeTuple 2 r₂.1).getD 0 [])]))
  rw [PMF.map_bind] at h
  rw [Machine.runWith, h, ← PMF.bind_pure_comp]
  simp only [PMF.pure_map]
  rfl

end SigabaNeo.MerklePuzzle.Interface
