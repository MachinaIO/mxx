import MxxStd.Foundations.KeyAgreement

/-! # The games of the `MerklePuzzle` submission

This file defines the problem, the oracle, the submission and the games as oracle programs.
The expanded requirements are `correct_iff`, `secure_iff` and `spec_iff`. The proofs in
`BridgeAdmissible`, `BridgeGames` and `BridgeLazy` connect these games with the public view
of the shared table. `Interface` assembles those results.

All the slots (`M₁ M₂ St Key`) are fixed to `Bits`: every output then decodes, so no honest
algorithm faults.
-/

namespace SigabaNeo.MerklePuzzle.Interface

open Cslib SigabaNeo SigabaNeo.DSL SigabaNeo.Foundations

/-! ### The problem, the oracle and the submission -/

/-- The oracle the problem allows. -/
noncomputable abbrev RO : Oracle := RandomOracle quadraticTagLen

/-- The problem with every slot `Bits`. -/
noncomputable abbrev P : Primitive :=
  QuadraticKeyAgreement (fun _ => Bits) (fun _ => Bits) (fun _ => Bits) (fun _ => Bits)

/-- Its registry of assumptions (empty). -/
noncomputable abbrev R : Registry := QuadraticKeyAgreement.registry

/-- The oracles a submission using `RandomOracle` sees: their join. -/
noncomputable abbrev O : Oracle := Oracle.join [RO]

example : O.ops = 2 := rfl

/-- A family of implementations: one oracle machine per algorithm, with two channels (`Hash`,
`Program`). -/
abbrev ImplFam := ℕ → Impl KeyAgreement.sig O.ops

/-- The submission with implementation `impl` and claimed costs `cost`, no premises. The
`sigaba submission` block of §9.6 elaborates to this (`uses := [⟨0, _⟩]`). -/
noncomputable def sub (impl : ImplFam) (cost : KeyAgreement.Alg → CostRate) : Submission P R where
  uses := [⟨0, by decide⟩]
  impl := impl
  deps := fun _ => []
  cost := cost

example (impl : ImplFam) (cost : KeyAgreement.Alg → CostRate) : (sub impl cost).oracle = O := rfl

/-- The `given` word at `κ`. -/
def pw (κ : ℕ) : Bits := bits (unary κ)

/-- The target of `Secure`: `growth(κ ^ 2)`. -/
def kappaSq : Growth := .polynomial 2 (by decide)

/-! ### The unfolded requirements -/

/-- `KeyMismatch` at `κ`, as the primitive expands it. -/
noncomputable def mismatchGame (impl : ImplFam) (κ : ℕ) : Prog Bool :=
  Drawable.prog (Call.ofImpl (impl κ) KeyAgreement.Alg.Alice₁ (pw κ) [] : Call (Bits × Bits))
    fun v => match v with
    | (m₁, st) =>
      Drawable.prog (Call.ofImpl (impl κ) KeyAgreement.Alg.Bob (pw κ) [bits m₁] : Call (Bits × Bits))
        fun v => match v with
        | (m₂, kB) =>
          Drawable.prog (Call.ofImpl (impl κ) KeyAgreement.Alg.Alice₂ (pw κ) [bits st, bits m₂] :
              Call Bits)
            fun kA => Prog.ret (kA ≠ kB)

/-- `KeyRecovery` at `κ`, as the primitive expands it. -/
noncomputable def recoveryGame (impl : ImplFam) (κ : ℕ) : Prog Bool :=
  Drawable.prog (Call.ofImpl (impl κ) KeyAgreement.Alg.Alice₁ (pw κ) [] : Call (Bits × Bits))
    fun v => match v with
    | (m₁, _) =>
      Drawable.prog (Call.ofImpl (impl κ) KeyAgreement.Alg.Bob (pw κ) [bits m₁] : Call (Bits × Bits))
        fun v => match v with
        | (m₂, k) => Prog.give (m₁, m₂) (Prog.recv fun (k' : Bits) => Prog.ret (k' = k))

/-- `Correct` unfolded. -/
theorem correct_iff (impl : ImplFam) (I : ℕ → OracleImpl O.ops) :
    P.prop KeyAgreement.Req.Correct O impl I ↔
      ∀ κ, PrLe (1 + O.ops + 0) (mismatchGame impl κ) (pw κ) (Ext.of O (I κ)) (1 / 2) :=
  Iff.rfl

/-- `Secure` unfolded. -/
theorem secure_iff (impl : ImplFam) (I : ℕ → OracleImpl O.ops) :
    P.prop KeyAgreement.Req.Secure O impl I ↔
      SearchHard (1 + O.ops + 0) (fun κ => Ext.advCost O κ) (recoveryGame impl) pw
        (fun κ => Ext.of O (I κ)) kappaSq :=
  Iff.rfl

/-- `Spec` unfolded: both requirements for every family satisfying the properties, and tight
costs, each algorithm's queries charged `κ + |x|`. -/
theorem spec_iff (impl : ImplFam) (cost : KeyAgreement.Alg → CostRate) :
    Spec P R (sub impl cost) ↔
      (∀ I : ℕ → OracleImpl O.ops, O.Holds I →
        (∀ κ, PrLe (1 + O.ops + 0) (mismatchGame impl κ) (pw κ) (Ext.of O (I κ)) (1 / 2)) ∧
        SearchHard (1 + O.ops + 0) (fun κ => Ext.advCost O κ) (recoveryGame impl) pw
          (fun κ => Ext.of O (I κ)) kappaSq) ∧
      ∀ a, CostRate.Matches (fun κ => ((impl κ).machine a).executionCost (O.queryCost κ)) (cost a) := by
  constructor
  · rintro ⟨hreq, hcost⟩
    refine ⟨fun I hI => ⟨?_, ?_⟩, hcost⟩
    · exact hreq .Correct (by simp [sub]) I hI
    · exact hreq .Secure (by simp [sub]) I hI
  · rintro ⟨hreq, hcost⟩
    refine ⟨fun i _ I hI => ?_, hcost⟩
    cases i
    · exact (hreq I hI).1
    · exact (hreq I hI).2

/-- A query cost of `O`: `κ + |x|` for both algorithms. -/
example (κ : ℕ) (q : Fin O.ops × Bits) : O.queryCost κ q = κ + q.2.length := by
  rcases q with ⟨i, x⟩
  fin_cases i <;> rfl

/-! ### Oracle programs and the oracle's view -/

/-- Programs that query the two algorithms of `RandomOracle` (channel `0`: `Hash`, `1`: `Program`). -/
abbrev OProg (α : Type) := ProbOracleComp (fun _ : Fin O.ops × Bits => Bits) α

/-- A query by a party that may not call private algorithms (the submission's algorithms and the
adversary), on the shared history. -/
noncomputable def pubQuery (E : Ext) {n : ℕ} (q : Fin n × Bits) : StateT (List ExtEntry) PMF Bits :=
  E.query false q.1.val q.2

/-- The probability that a program returns `true`, its public queries answered by `E` from the
empty history. -/
noncomputable def progProb (E : Ext) (p : OProg Bool) : ℝ :=
  prob ((ProbOracleComp.runWith (pubQuery E) p []).map Prod.fst) id

/-- The view of one implementation of `RandomOracle` (two algorithms, the first public). -/
noncomputable def roExt (J : OracleImpl 2) : Ext := Ext.ofImpl 2 ![true, false] J 2

/-- The lazily sampled random oracle as an implementation: `Hash` answers the earlier answer to the
same input, if any, and a fresh uniform `ℓ κ`-bit word otherwise; `Program` answers the empty word
(no party of the games may call it). -/
noncomputable def lazyImpl (ℓ : ℕ → ℕ) (κ : ℕ) : OracleImpl 2 := fun h q =>
  if q.1 = 0 then
    match ((h.filter fun e => e.1 = 0).map fun e => e.2).lookup q.2 with
    | some a => PMF.pure a
    | none => (uniform (BitVec (ℓ κ))).map bits
  else PMF.pure []

/-! ### The games as oracle programs -/

/-- An algorithm's machine as an oracle program on its input word. -/
noncomputable def algProg (M : Machine O.ops) (x : Bits) : OProg Bits :=
  M.machine.runOracle M.time x

/-- The honest run of `KeyMismatch`: the event `kA ≠ kB`. -/
noncomputable def mismatchProg (impl : ImplFam) (κ : ℕ) : OProg Bool := do
  let o₁ := decodeTuple 2 (← algProg ((impl κ).machine .Alice₁) (encodeTuple [pw κ]))
  let o₂ := decodeTuple 2 (← algProg ((impl κ).machine .Bob) (encodeTuple [pw κ, o₁.getD 0 []]))
  let o₃ := decodeTuple 1
    (← algProg ((impl κ).machine .Alice₂) (encodeTuple [pw κ, o₁.getD 1 [], o₂.getD 0 []]))
  pure (decide (o₃.getD 0 [] ≠ o₂.getD 1 []))

/-- How the challenger of `KeyRecovery` answers its adversary once the transcript is sent. The
state is the adversary's guess, if sent: its first message on channel `0` is the guess and is
answered with `instanceWord [] = encodeTuple []`, later ones with the empty word; channels `1`
and `2` are public queries of `Hash` and `Program`. -/
noncomputable def advRoute (q : Fin (1 + O.ops + 0) × Bits) :
    StateT (Option Bits) (OProg) Bits := fun s =>
  if q.1.val = 0 then
    match s with
    | none => pure (encodeTuple [], some q.2)
    | some g => pure ([], some g)
  else if h : q.1.val - 1 < O.ops then
    (fun a => (a, s)) <$> ProbOracleComp.query (spec := fun _ : Fin O.ops × Bits => Bits)
      (⟨q.1.val - 1, h⟩, q.2)
  else pure ([], s)

/-- The run of `KeyRecovery` against `A`: the event `k' = k`, where `k'` is the adversary's first
message, or its output if it sends none. -/
noncomputable def recoveryProg (impl : ImplFam) (A : Machine (1 + O.ops + 0)) (κ : ℕ) :
    OProg Bool := do
  let o₁ := decodeTuple 2 (← algProg ((impl κ).machine .Alice₁) (encodeTuple [pw κ]))
  let o₂ := decodeTuple 2 (← algProg ((impl κ).machine .Bob) (encodeTuple [pw κ, o₁.getD 0 []]))
  let x := Prog.instanceWord [pw κ, bits (o₁.getD 0 [], o₂.getD 0 [])]
  let r ← (OracleComp.interpret
    (OracleComp.sumHandler (fun n => StateT.lift (ProbOracleComp.sample (ProbComp.unifFin n)))
      advRoute) (A.machine.runOracle A.time x)).run none
  pure (decide (r.2.getD r.1 = o₂.getD 1 []))

/-- The law of a program depends on the view only through its public queries. -/
theorem progProb_congr {E E' : Ext} (h : ∀ q : Fin O.ops × Bits, pubQuery E q = pubQuery E' q)
    (p : OProg Bool) : progProb E p = progProb E' p := by
  unfold progProb
  have : (pubQuery E : Fin O.ops × Bits → _) = pubQuery E' := funext h
  rw [this]

end SigabaNeo.MerklePuzzle.Interface
