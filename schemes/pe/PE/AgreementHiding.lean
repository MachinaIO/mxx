import PE.Agreement
import SigabaNeoStd.Machines.Scan
import SigabaNeoStd.Machines.Inline.SupportInv
import CslibFrontier.Languages.Probabilistic.Oracle.Simulation

/-!
# Attribute hiding of the experiment gives the definition's

`attributeHiding_of_indexed`: `IndexedAttributeHiding` (the experiment of `PE.Experiment`, with a
distinguisher `D` of the outputs `(x, μ, α)`) gives the requirement `attributeHiding` of
`PredicateEncryption`, where the adversary's output is its guess. The definition gives the
algorithms `givenWord n`; the experiment's parameter word is assumed to be that word, and the
script is stated for any word (`gameAt`) to move between the two.

**The two games run alike.** Against the same adversary `A`, the definition's script and the
experiment's oracle answer every query alike: both are images of one oracle on `TState` (the
experiment's state with the logs of the two oracles of the script), by `rep` and by `TState.s`
(`runWith_map_state`). At the end, the script's guess is `guessOf` of `A`'s output and the
experiment's state.

**The distinguisher.** `guessOf` reads `x` and `α` only: the guess is `α = [true]`, except that if
no `x` was chosen and `α` encodes no attribute, the game is lost. The finite automaton `viewDFA`
computes it from the view `(x, μ, α)` in one pass (`Scan.machine`), with a clock linear in the
running time of `A`, which bounds the view. Its cost is absorbed by the slack of the growth target.
-/

namespace AdvancedEncryption.PE.Hiding

open SigabaNeo SigabaNeo.DSL

/-! ### The view automaton -/

/-- The state of the automaton: the frame being read (`3` after the third), whether a data bit
is expected, whether the first frame has a bit, and the reading of `α` (`0`: empty, `1`: `[true]`,
`2`: anything else). -/
abbrev VState := Fin 4 × Bool × Bool × Fin 3

/-- The reading of `α`. -/
def stStep (st : Fin 3) (b : Bool) : Fin 3 := if st = 0 ∧ b = true then 1 else 2

/-- One bit of the view. -/
def vStep : VState → Bool → VState
  | (ph, true, an, st), b => (ph, false, an, if ph = 2 then stStep st b else st)
  | (ph, false, an, st), true => (ph, true, if ph = 0 then true else an, st)
  | (ph, false, an, st), false => (if ph < 3 then ph + 1 else 3, false, an, st)

/-- Accept: three frames read, `α = [true]`, and `c` or a first frame with a bit. -/
def vAcc (c : Bool) : VState → Bool
  | (ph, _, an, st) => decide (ph = 3) && decide (st = 1) && (c || an)

theorem foldl_pairs (ph : Fin 4) (an : Bool) (st : Fin 3) (w : List Bool) :
    (w.flatMap fun b => [true, b]).foldl vStep (ph, false, an, st) =
      (ph, false, an || (decide (ph = 0) && !w.isEmpty),
        if ph = 2 then w.foldl stStep st else st) := by
  induction w generalizing an st with
  | nil => simp
  | cons b w ih =>
    simp only [List.flatMap_cons, List.foldl_append, List.foldl_cons, List.foldl_nil, vStep]
    rw [ih]
    by_cases h0 : ph = 0 <;> by_cases h2 : ph = 2 <;> simp_all

theorem foldl_frame (ph : Fin 4) (hph : ph < 3) (an : Bool) (st : Fin 3) (w : List Bool) :
    (Turing.MultiTapeTM.frame w).foldl vStep (ph, false, an, st) =
      (ph + 1, false, an || (decide (ph = 0) && !w.isEmpty),
        if ph = 2 then w.foldl stStep st else st) := by
  unfold Turing.MultiTapeTM.frame
  rw [List.foldl_append, foldl_pairs]
  simp [vStep, hph]

theorem foldl_stStep_one (α : List Bool) : α.foldl stStep 0 = 1 ↔ α = [true] := by
  have h2 : ∀ l : List Bool, l.foldl stStep 2 = 2 := by
    intro l; induction l with
    | nil => rfl
    | cons b l ih => simpa [stStep] using ih
  match α with
  | [] => simp
  | [b] => cases b <;> simp [stStep]
  | b :: c :: l =>
    cases b <;> cases c <;> simp [stStep, h2]

/-- **The automaton on a view.** -/
theorem foldl_view (a m α : List Bool) (c : Bool) :
    vAcc c ((encodeTuple [a, m, α]).foldl vStep (0, false, false, 0)) =
      (decide (α = [true]) && (c || !a.isEmpty)) := by
  rw [show encodeTuple [a, m, α] = Turing.MultiTapeTM.frame a ++
      (Turing.MultiTapeTM.frame m ++ Turing.MultiTapeTM.frame α) by
    show List.flatMap (Turing.MultiTapeTM.frame ∘ ⇑Turing.MultiTapeTM.encBits) [a, m, α] = _
    simp]
  have h1 : (Turing.MultiTapeTM.frame a).foldl vStep (0, false, false, 0) =
      (1, false, !a.isEmpty, 0) := by
    rw [foldl_frame 0 (by decide)]; simp
  have h2 : (Turing.MultiTapeTM.frame m).foldl vStep (1, false, !a.isEmpty, 0) =
      (2, false, !a.isEmpty, 0) := by
    rw [foldl_frame 1 (by decide)]; simp
  have h3 : (Turing.MultiTapeTM.frame α).foldl vStep (2, false, !a.isEmpty, 0) =
      (3, false, !a.isEmpty, α.foldl stStep 0) := by
    rw [foldl_frame 2 (by decide)]; simp
  simp only [List.foldl_append, h1, h2, h3, vAcc]
  by_cases h : α = [true]
  · subst h; simp [stStep]
  · have : ¬ α.foldl stStep 0 = 1 := fun e => h ((foldl_stStep_one α).mp e)
    simp [h, this]

/-- The distinguisher with the clock `T`. -/
noncomputable def distinguisher (c : Bool) (T : ℕ) : Machine :=
  Scan.machine vStep (vAcc c) (0, false, false, 0) T

/-! ### The script of the requirement -/

section Script

variable (U : Universe) (p : Params) (impl : Impl sig) (P : FunctionClass U.Attr Bool)

/-- The key oracle. -/
noncomputable def kg (x : U.Attr) (keys : List Bool × List Bool) : List Bool → Body :=
  Body.args (β := P.Desc) fun C => Body.require (¬ P.eval C x = true)
    (Answerable.answer (AlgCall.ofImpl (β := List Bool) (toImpl impl) .keyGen (paramsWord U p)
      [bits keys.2, bits C]))

/-- The challenge oracle (answered once). -/
noncomputable def ch (real : Bool) (Sim : Machine) (x : U.Attr) (keys : List Bool × List Bool) :
    List Bool → Body :=
  Body.args (β := U.Msg) fun μ => Body.log 1 fun own =>
    if own.isEmpty = true then
      if real = true then
        Answerable.answer (AlgCall.ofImpl (β := List Bool) (toImpl impl) .enc (paramsWord U p)
          [bits keys.1, bits x, bits μ])
      else Answerable.answer (AlgCall.ofMachine (β := List Bool) Sim (paramsWord U p) [bits keys.1])
    else Body.invalid

/-- The script after `x` is received. -/
noncomputable def cont (real : Bool) (Sim : Machine) (x : U.Attr) : Prog Unit :=
  Drawable.prog (AlgCall.ofImpl (β := List Bool × List Bool) (toImpl impl) .setup (paramsWord U p) [])
    fun keys => Prog.give keys.1 (Prog.oracle false (kg U p impl P x keys)
      (Prog.oracle false (ch U p impl real Sim x keys) (Prog.done ())))

/-- The script. -/
noncomputable def game (real : Bool) (Sim : Machine) : Prog Unit :=
  Prog.recv (cont U p impl P real Sim)

/-! The same script with the algorithms given any word `w` (the definition's is `givenWord n`). -/

/-- The key oracle, the algorithms given `w`. -/
noncomputable def kgAt (w : Bits) (x : U.Attr) (keys : List Bool × List Bool) : List Bool → Body :=
  Body.args (β := P.Desc) fun C => Body.require (¬ P.eval C x = true)
    (Answerable.answer (AlgCall.ofImpl (β := List Bool) (toImpl impl) .keyGen w
      [bits keys.2, bits C]))

/-- The challenge oracle, the algorithms given `w`. -/
noncomputable def chAt (w : Bits) (real : Bool) (Sim : Machine) (x : U.Attr)
    (keys : List Bool × List Bool) : List Bool → Body :=
  Body.args (β := U.Msg) fun μ => Body.log 1 fun own =>
    if own.isEmpty = true then
      if real = true then
        Answerable.answer (AlgCall.ofImpl (β := List Bool) (toImpl impl) .enc w
          [bits keys.1, bits x, bits μ])
      else Answerable.answer (AlgCall.ofMachine (β := List Bool) Sim w [bits keys.1])
    else Body.invalid

/-- The script after `x` is received, the algorithms given `w`. -/
noncomputable def contAt (w : Bits) (real : Bool) (Sim : Machine) (x : U.Attr) : Prog Unit :=
  Drawable.prog (AlgCall.ofImpl (β := List Bool × List Bool) (toImpl impl) .setup w [])
    fun keys => Prog.give keys.1 (Prog.oracle false (kgAt U impl P w x keys)
      (Prog.oracle false (chAt U impl w real Sim x keys) (Prog.done ())))

/-- The script, the algorithms given `w`. -/
noncomputable def gameAt (w : Bits) (real : Bool) (Sim : Machine) : Prog Unit :=
  Prog.recv (contAt U impl P w real Sim)

end Script

theorem attributeHiding_iff (U : ℕ → Universe) (P : (n : ℕ) → FunctionClass (U n).Attr Bool)
    (p : ℕ → Params) (tc t : Growth) (I : ℕ → Impl sig)
    (hw : ∀ n, paramsWord (U n) (p n) = givenWord n) (J : ℕ → OracleImpl Oracle.none.ops) :
    (primitiveWith U P tc t).prop .attributeHiding Oracle.none (fun n => toImpl (I n)) J ↔
      ∃ sim : ℕ → Machine, DecisionHard 3 (fun n => Ext.advCost Oracle.none n)
        (fun n real => game (U n) (p n) (I n) (P n) real (sim n))
        (fun n => paramsWord (U n) (p n)) (fun n => Ext.of Oracle.none (J n)) t := by
  have e : givenWord = fun n => paramsWord (U n) (p n) := funext fun n => (hw n).symm
  show (∃ sim : ℕ → Machine, DecisionHard 3 (fun n => Ext.advCost Oracle.none n)
      (fun n real => gameAt (U n) (I n) (P n) (givenWord n) real (sim n))
      givenWord (fun n => Ext.of Oracle.none (J n)) t) ↔ _
  rw [e]
  exact Iff.rfl

/-! ### One oracle for both games -/

/-- The experiment's state with the logs of the script's two oracles. -/
structure TState (U : Universe) where
  s : PE.GameState U
  lk : List (List Bool × List Bool)
  lc : List (List Bool × List Bool)

theorem keyGen_ne_select : keyGenOp ≠ selectOp := by decide
theorem select_ne_keyGen : selectOp ≠ keyGenOp := by decide
theorem challenge_ne_select : challengeOp ≠ selectOp := by decide
theorem select_ne_challenge : selectOp ≠ challengeOp := by decide
theorem challenge_ne_keyGen : challengeOp ≠ keyGenOp := by decide
theorem keyGen_ne_challenge : keyGenOp ≠ challengeOp := by decide

/-- How a class of predicate descriptions `P` fits an implementation: a description `C` is authorized
for `x` exactly when its bits are (`authorized`), and a word that describes nothing gets the empty
key and is authorized for nothing (`invalid`); the definition answers such a key query with the
empty word. -/
structure Fits (U : Universe) (p : Params) (impl : Impl sig) (P : FunctionClass U.Attr Bool) :
    Prop where
  authorized : ∀ (C : P.Desc) (x : U.Attr), P.eval C x = true ↔ Authorized p impl (bits C) x
  invalid : ∀ w : List Bool, (fromBits w : Option P.Desc) = none →
    (∀ msk, PE.keyGen (U := U) p impl msk w = PMF.pure []) ∧ ∀ x : U.Attr, ¬ Authorized p impl w x

section Coupling

variable {U : Universe} {p : Params} {impl : Impl sig} {E : Ext} {P : FunctionClass U.Attr Bool}

/-- The experiment's challenge in world `real`. -/
noncomputable def chall (p : Params) (impl : Impl sig) (real : Bool) (Sim : Machine) :
    List Bool → U.Attr → U.Msg → PMF (List Bool) :=
  if real = true then enc (U := U) p impl else fun mpk _ _ => simulate U p Sim mpk

open Classical in
/-- The experiment's oracle, keeping the logs (of the key queries that are descriptions of `P`). -/
noncomputable def oracleT (p : Params) (impl : Impl sig) (P : FunctionClass U.Attr Bool)
    (real : Bool) (Sim : Machine) :
    Fin 3 × List Bool → StateT (TState U) PMF (List Bool) := fun q t =>
  (oracle p impl (chall p impl real Sim) q t.s).map fun r => (r.1,
    { s := r.2
      lk := if q.1 = keyGenOp ∧ t.s.attr.isSome ∧ (fromBits q.2 : Option P.Desc).isSome then
          t.lk ++ [(q.2, r.1)] else t.lk
      lc := if q.1 = challengeOp ∧ t.s.msg = none ∧ r.2.msg.isSome then t.lc ++ [(q.2, r.1)]
        else t.lc })

variable (U p impl P) in
/-- The script's state. -/
noncomputable def rep (E : Ext) (real : Bool) (Sim : Machine) (t : TState U) :
    DSL.GameState Unit :=
  match t.s.attr with
  | none => ⟨game U p impl P real Sim, { ext := E }⟩
  | some x => ⟨.done (),
      { oracles := [⟨false, kg U p impl P x (t.s.mpk, t.s.msk), true, t.lk⟩,
          ⟨false, ch U p impl real Sim x (t.s.mpk, t.s.msk), true, t.lc⟩]
        violated := t.s.bad
        faulted := false
        ext := E }⟩

/-- What the two games keep alike. -/
def Inv (t : TState U) : Prop :=
  (t.s.attr = none → t.s.bad = false ∧ t.s.msg = none ∧ t.lk = [] ∧ t.lc = []) ∧
    (t.s.msg = none ↔ t.lc = [])

theorem step_s (real : Bool) (Sim : Machine) (q : Fin 3 × List Bool) (t : TState U) :
    (oracleT p impl P real Sim q t).map (fun r => (r.1, r.2.s)) =
      oracle p impl (chall p impl real Sim) q t.s := by
  unfold oracleT
  rw [PMF.map_comp]
  exact PMF.map_id _

theorem step_rep (hF : Fits U p impl P) (hE : E.advOps = 0) (real : Bool) (Sim : Machine) (q : Fin 3 × List Bool)
    (t : TState U) (ht : Inv t) :
    (oracleT p impl P real Sim q t).map (fun r => (r.1, rep U p impl P E real Sim r.2)) =
      handler q (rep U p impl P E real Sim t) := by
  obtain ⟨⟨i, hi⟩, w⟩ := q
  rcases t with ⟨⟨attr, mpk, msk, msg, bad⟩, lk, lc⟩
  interval_cases i
  · -- `x`
    cases attr with
    | none =>
      obtain ⟨hb, hm, hlk, hlc⟩ := ht.1 rfl
      dsimp only at hb hm hlk hlc
      subst hb hm hlk hlc
      show _ = handler ((0 : Fin 3), w)
        (⟨.receive (Prog.recvK (cont U p impl P real Sim)), { ext := E }⟩ : DSL.GameState Unit)
      cases hd : (fromBits w : Option U.Attr) with
      | none =>
        have hk : Prog.recvK (cont U p impl P real Sim) w = .ignore := by simp [hE, Prog.recvK, hd]
        rw [handler_receive_ignore rfl hk]
        simp [hE, oracleT, oracle, selectOp, decode_eq, hd, rep, keyGenOp, challengeOp, game,
          Prog.recv]
      | some x =>
        have hc : Prog.recvK (cont U p impl P real Sim) w = cont U p impl P real Sim x := by
          simp [hE, Prog.recvK, hd]
        have hk : Prog.recvK (cont U p impl P real Sim) w ≠ .ignore := by
          rw [hc]; simp [hE, cont, Drawable.prog]
        rw [handler_receive rfl hk, hc]
        have h0 : (⟨0, hi⟩ : Fin 3) = selectOp := rfl
        have h1 : (⟨0, hi⟩ : Fin 3) ≠ keyGenOp := by simp [hE, keyGenOp]
        have h2 : (⟨0, hi⟩ : Fin 3) ≠ challengeOp := by simp [hE, challengeOp, Fin.ext_iff]
        simp only [oracleT, oracle, h0, decode_eq, hd, ite_true, PE.setup, PMF.map_comp,
          AlgCall.ofImpl, PMF.map_bind, cont, Prog.advance_drawable_call]
        simp only [← h0, h1, h2, false_and, ite_false]
        rw [← PMF.bind_pure_comp]
        apply PMF.bind_congr_support
        intro o ho
        match o, PE.run_len (U := U) (p := p) impl .setup [] o ho with
        | [a, b], _ =>
          simp [hE, Prog.advance, Outs.decodeOuts, Prog.give, rep]
    | some x =>
      simp [hE, oracleT, oracle, rep, handler, selectOp, keyGenOp, challengeOp]
  · -- keys
    have h0 : (⟨1, hi⟩ : Fin 3) ≠ selectOp := by simp [hE, selectOp]
    have h1 : (⟨1, hi⟩ : Fin 3) = keyGenOp := rfl
    have h2 : (⟨1, hi⟩ : Fin 3) ≠ challengeOp := by simp [hE, challengeOp]
    cases attr with
    | none =>
      simp [hE, oracleT, oracle, rep, handler, h1, answerOracle, keyGen_ne_select,
        keyGen_ne_challenge]
    | some x =>
      cases hd : (fromBits w : Option P.Desc) with
      | none =>
        obtain ⟨hk, hA⟩ := hF.invalid w hd
        simp [hE, oracleT, oracle, rep, handler, h1, answerOracle, keyGen_ne_select,
          keyGen_ne_challenge, hk msk, hA x, hd, kg, Body.args, Body.eval, Ctx.ask]
      | some C =>
        have hw : bits C = w := HasBits.fromBits_eq_some.mp hd
        subst hw
        simp only [oracleT, oracle, h1, keyGen_ne_select, keyGen_ne_challenge, ite_false, ite_true,
          rep, handler, answerOracle, PE.keyGen, PMF.map_comp]
        have hA : P.eval C x = true ↔ Authorized p impl (bits C) x := hF.authorized C x
        simp [hE, kg, Body.args, Body.eval, Answerable.answer, Drawable.body, AlgCall.ofImpl,
          PMF.map_bind]
        rw [← PMF.bind_pure_comp]
        apply PMF.bind_congr_support
        intro o ho
        match o, PE.run_len (U := U) (p := p) impl .keyGen _ o ho with
        | [sk], _ =>
          cases hb : P.eval C x
          · have hn : ¬ Authorized p impl (bits C) x := fun h => by simpa [hb] using hA.mpr h
            simp [hE, Body.reply, Body.eval, Ctx.record, Ctx.check, hb, hn]
          · simp [hE, Body.reply, Body.eval, Ctx.record, Ctx.check, hb, hA.mp hb]
  · -- the challenge
    have h2 : (⟨2, hi⟩ : Fin 3) = challengeOp := rfl
    cases attr with
    | none =>
      simp [hE, oracleT, oracle, rep, handler, h2, answerOracle, challenge_ne_select,
        challenge_ne_keyGen]
    | some x =>
      cases hd : (fromBits w : Option U.Msg) with
      | none =>
        simp [hE, oracleT, oracle, rep, handler, h2, answerOracle, challenge_ne_select,
          challenge_ne_keyGen, ch, Body.args, Body.eval, decode_eq, hd]
        cases msg <;> simp
      | some μ =>
        cases msg with
        | some μ₀ =>
          have hlc : lc ≠ [] := fun e => by simpa using ht.2.mpr e
          simp [hE, oracleT, oracle, rep, handler, h2, answerOracle, challenge_ne_select,
            challenge_ne_keyGen, ch, Body.args, Body.eval, hd, Ctx.logOf, hlc]
        | none =>
          have hlc : lc = [] := ht.2.mp rfl
          subst hlc
          simp only [oracleT, oracle, rep, handler, h2, answerOracle, challenge_ne_select,
            challenge_ne_keyGen, ite_false, decode_eq, hd]
          simp [hE, ch, Body.args, Body.eval, Ctx.logOf, hd, PMF.map_comp, Answerable.answer,
            Drawable.body, PMF.map_bind]
          cases real
          · simp [hE, chall, simulate, AlgCall.ofMachine, PMF.map_comp, PMF.bind_map, Body.eval,
              PMF.map_bind]
            apply PMF.bind_congr_support
            intro v _
            obtain ⟨ct, hct⟩ := List.length_eq_one_iff.mp (length_decodeTuple 1 v)
            have har : Outs.arity (List Bool) = 1 := rfl
            simp [hE, har, hct, Body.reply, Body.eval, Ctx.record]
          · simp [hE, chall, PE.enc, AlgCall.ofImpl, PMF.map_comp, PMF.bind_map, Body.eval,
              PMF.map_bind]
            apply PMF.bind_congr_support
            intro o ho
            match o, PE.run_len (U := U) (p := p) impl .enc _ o ho with
            | [ct], _ =>
              simp [hE, Body.reply, Body.eval, Ctx.record]

/-- What the experiment keeps: `Inv`, and the chosen `x` and `μ` were written by the adversary
(so their encodings are at most `T` long). -/
def InvL (T : ℕ) (t : TState U) : Prop :=
  Inv t ∧ (∀ x, t.s.attr = some x → (U.encAttr x).length ≤ T) ∧
    (∀ μ, t.s.msg = some μ → (U.encMsg μ).length ≤ T)

theorem preserve (real : Bool) (Sim : Machine) (T : ℕ) (q : Fin 3 × List Bool) (t : TState U)
    (hq : q.2.length ≤ T) (ht : InvL T t) :
    ∀ r ∈ (oracleT p impl P real Sim q t).support, InvL T r.2 := by
  obtain ⟨⟨i, hi⟩, w⟩ := q
  rcases t with ⟨⟨attr, mpk, msk, msg, bad⟩, lk, lc⟩
  obtain ⟨⟨hI1, hI2⟩, hx, hm⟩ := ht
  simp only at hq hI1 hI2 hx hm
  intro r hr
  simp only [oracleT, PMF.support_map, Set.mem_image] at hr
  obtain ⟨⟨a, s'⟩, hs, rfl⟩ := hr
  interval_cases i
  · have h0 : (⟨0, hi⟩ : Fin 3) = selectOp := rfl
    cases attr with
    | none =>
      obtain ⟨hb, hmn, hlk, hlc⟩ := hI1 rfl
      subst hb hmn hlk hlc
      cases hd : PE.decode U.encAttr w with
      | none =>
        simp [oracle, h0, hd] at hs
        obtain ⟨-, rfl⟩ := hs
        simp [InvL, Inv, h0, select_ne_keyGen, select_ne_challenge]
      | some x =>
        simp [oracle, h0, hd] at hs
        obtain ⟨keys, -, rfl, rfl⟩ := hs
        have hw : U.encAttr x = w := by
          rw [decode_eq] at hd; exact HasBits.fromBits_eq_some.mp hd
        simp [InvL, Inv, h0, select_ne_keyGen, select_ne_challenge, hw, hq]
    | some x =>
      simp [oracle, h0] at hs
      obtain ⟨-, rfl⟩ := hs
      simp [InvL, Inv, h0, select_ne_keyGen, select_ne_challenge] at *
      exact ⟨hI2, hx, hm⟩
  · have h1 : (⟨1, hi⟩ : Fin 3) = keyGenOp := rfl
    cases attr with
    | none =>
      simp [oracle, h1, keyGen_ne_select] at hs
      obtain ⟨-, rfl⟩ := hs
      simp [InvL, Inv, h1, keyGen_ne_challenge] at *
      exact ⟨⟨hI1, hI2⟩, hm⟩
    | some x =>
      simp [oracle, h1, keyGen_ne_select] at hs
      obtain ⟨sk, -, rfl, rfl⟩ := hs
      simp [InvL, Inv, h1, keyGen_ne_challenge] at *
      exact ⟨hI2, hx, hm⟩
  · have h2 : (⟨2, hi⟩ : Fin 3) = challengeOp := rfl
    cases attr with
    | none =>
      simp [oracle, h2, challenge_ne_select, challenge_ne_keyGen] at hs
      obtain ⟨-, rfl⟩ := hs
      simp [InvL, Inv, h2, challenge_ne_keyGen] at *
      cases msg <;> simp_all
    | some x =>
      cases hd : PE.decode U.encMsg w with
      | none =>
        simp [oracle, h2, challenge_ne_select, challenge_ne_keyGen, hd] at hs
        obtain ⟨-, rfl⟩ := hs
        simp [InvL, Inv, h2, challenge_ne_keyGen] at *
        cases msg <;> simp_all
      | some μ =>
        cases msg with
        | some μ₀ =>
          simp [oracle, h2, challenge_ne_select, challenge_ne_keyGen] at hs
          obtain ⟨-, rfl⟩ := hs
          simp [InvL, Inv, h2, challenge_ne_keyGen] at *
          exact ⟨hI2, hx, hm⟩
        | none =>
          simp [oracle, h2, challenge_ne_select, challenge_ne_keyGen, hd] at hs
          obtain ⟨ct, -, rfl, rfl⟩ := hs
          have hw : U.encMsg μ = w := by
            rw [decode_eq] at hd; exact HasBits.fromBits_eq_some.mp hd
          simp [InvL, Inv, h2, challenge_ne_keyGen, hw, hq] at *
          assumption

theorem preserve_inv (real : Bool) (Sim : Machine) (q : Fin 3 × List Bool) (t : TState U)
    (ht : Inv t) : ∀ r ∈ (oracleT p impl P real Sim q t).support, Inv r.2 := by
  intro r hr
  let T := q.2.length + (t.s.attr.map fun x => (U.encAttr x).length).getD 0 +
    (t.s.msg.map fun μ => (U.encMsg μ).length).getD 0
  refine (preserve real Sim T q t (by omega) ⟨ht, ?_, ?_⟩ r hr).1
  · intro x hx; simp only [T, hx, Option.map_some, Option.getD_some]; omega
  · intro μ hμ; simp only [T, hμ, Option.map_some, Option.getD_some]; omega

/-- The start. -/
def t₀ : TState U := ⟨{}, [], []⟩

theorem inv_t₀ (T : ℕ) : InvL T (t₀ : TState U) := by
  simp [InvL, Inv, t₀]

/-- **The experiment is an image of the shared run.** -/
theorem runWith_old (real : Bool) (Sim : Machine) (A : Machine 3) :
    A.runWith (oracle p impl (chall (U := U) p impl real Sim)) (paramsWord U p) {} =
      (A.runWith (oracleT p impl P real Sim) (paramsWord U p) (t₀ : TState U)).map fun r => (r.1, r.2.s) := by
  unfold Machine.runWith
  exact (Cslib.ProbOracleComp.runWith_map_state _ _ TState.s (step_s real Sim) _ t₀).symm

/-- **The script is an image of the shared run.** -/
theorem runWith_dsl (hF : Fits U p impl P) (hE : E.advOps = 0) (real : Bool) (Sim : Machine) (A : Machine 3) :
    A.runWith handler (paramsWord U p) (rep U p impl P E real Sim (t₀ : TState U)) =
      (A.runWith (oracleT p impl P real Sim) (paramsWord U p) (t₀ : TState U)).map
        fun r => (r.1, rep U p impl P E real Sim r.2) := by
  unfold Machine.runWith
  exact (Cslib.ProbOracleComp.runWith_map_state_of_invariant _ _ (rep U p impl P E real Sim) Inv
    (fun q t ht a t' h => preserve_inv real Sim q t ht (a, t') h)
    (fun q t ht => step_rep hF hE real Sim q t ht) _ t₀ (inv_t₀ 0).1).symm

/-! ### The end of a run -/

/-- The script's guess at the end of a shared run. -/
noncomputable def guessOf (r : List Bool × TState U) : Bool :=
  match r.2.s.attr, (fromBits r.1 : Option U.Attr) with
  | none, none => false
  | _, _ => r.1 == [true]

theorem guess_fin (real : Bool) (Sim : Machine) (b : Bool) (r : List Bool × TState U) :
    (finResult (r.1, rep U p impl P E real Sim r.2)).map (Result.guess b) = PMF.pure (guessOf r) := by
  rcases r with ⟨out, t⟩
  cases ha : t.s.attr with
  | some x =>
    simp [finResult, rep, ha, guessOf, Result.guess, PMF.pure_map]
  | none =>
    simp only [finResult, rep, ha, game, Prog.recv]
    cases hd : (fromBits out : Option U.Attr) with
    | none =>
      simp [Prog.recvK, hd, guessOf, ha, Result.guess, PMF.pure_map]
    | some x =>
      simp only [Prog.recvK, hd, cont, Prog.drain_drawable_call, AlgCall.ofImpl, PMF.map_comp,
        PMF.map_bind]
      rw [show PMF.pure (guessOf (out, t)) = (impl.run .setup (paramsWord U p) []).bind
          fun _ => PMF.pure (guessOf (out, t)) from (PMF.bind_const _ _).symm]
      apply PMF.bind_congr_support
      intro o ho
      match o, PE.run_len (U := U) (p := p) impl .setup [] o ho with
      | [a, c], _ =>
        simp [Outs.decodeOuts, Prog.give, Prog.drain, guessOf, ha, hd, Result.guess, PMF.pure_map]

theorem fin_some (real : Bool) (Sim : Machine) (r : List Bool × TState U) (x : U.Attr)
    (ha : r.2.s.attr = some x) :
    ∃ c : Ctx, c.violated = r.2.s.bad ∧
      finResult (r.1, rep U p impl P E real Sim r.2) = PMF.pure ⟨r.1, .done (), c⟩ := by
  rcases r with ⟨out, t⟩
  simp only at ha
  simp only [finResult, rep, ha]
  refine ⟨_, ?_, rfl⟩
  rfl

variable (p impl P) in
/-- The shared run. -/
noncomputable def shared (real : Bool) (Sim : Machine) (A : Machine 3) :
    PMF (List Bool × TState U) :=
  A.runWith (oracleT p impl P real Sim) (paramsWord U p) t₀

theorem run_game (hF : Fits U p impl P) (hE : E.advOps = 0) (real : Bool) (Sim : Machine) (A : Machine 3) :
    (game U p impl P real Sim).run (paramsWord U p) A E =
      (shared p impl P real Sim A).bind fun r => finResult (r.1, rep U p impl P E real Sim r.2) := by
  rw [run_eq]
  simp only [game, Prog.advance_recv, PMF.pure_bind, Prog.instanceWord_singleton]
  rw [show (⟨Prog.recv (cont U p impl P real Sim), { ext := E }⟩ : DSL.GameState Unit) =
      rep U p impl P E real Sim t₀ from rfl, runWith_dsl hF hE, PMF.bind_map]
  rfl

theorem guessProb_eq (hF : Fits U p impl P) (hE : E.advOps = 0) (real : Bool) (Sim : Machine) (A : Machine 3) :
    Prog.guessProb (fun b => game U p impl P b Sim) (paramsWord U p) A real E =
      (((shared (U := U) p impl P real Sim A).map guessOf) true).toReal := by
  unfold Prog.guessProb
  rw [run_game hF hE, prob_eq_map, PMF.map_bind]
  simp only [guess_fin]
  rfl

theorem shared_support (real : Bool) (Sim : Machine) (A : Machine 3) :
    ∀ r ∈ (shared (U := U) p impl P real Sim A).support, r.1.length ≤ A.time ∧ InvL A.time r.2 :=
  A.runWith_support_inv _ (InvL A.time)
    (fun o b t hb ht r hr => preserve real Sim A.time (o, b) t hb ht r hr) _ _ (inv_t₀ _)

theorem length_view (a m α : List Bool) :
    (encodeTuple [a, m, α]).length = 2 * a.length + 2 * m.length + 2 * α.length + 3 := by
  rw [show encodeTuple [a, m, α] = Turing.MultiTapeTM.frame a ++
      (Turing.MultiTapeTM.frame m ++ Turing.MultiTapeTM.frame α) by
    show List.flatMap (Turing.MultiTapeTM.frame ∘ ⇑Turing.MultiTapeTM.encBits) [a, m, α] = _
    simp]
  simp [Turing.MultiTapeTM.frame]
  omega

theorem length_encOpt {α : Type} (e : α ↪ List Bool) (o : Option α) (T : ℕ)
    (h : ∀ a, o = some a → (e a).length ≤ T) : (encOpt e o).length ≤ T + 1 := by
  cases o with
  | none => simp [encOpt]
  | some a => simp only [encOpt, List.length_cons]; have := h a rfl; omega

theorem isEmpty_encOpt {α : Type} (e : α ↪ List Bool) (o : Option α) :
    (encOpt e o).isEmpty = o.isNone := by
  cases o <;> rfl

/-- The distinguisher's bit: whether `[true]` decodes to an attribute. -/
noncomputable def cU (U : Universe) : Bool := (fromBits [true] : Option U.Attr).isSome

theorem guessOf_eq (r : List Bool × TState U) :
    guessOf r = (decide (r.1 = [true]) && (cU U || r.2.s.attr.isSome)) := by
  rcases r with ⟨out, t⟩
  unfold guessOf
  cases ha : t.s.attr with
  | some x => by_cases h : out = [true] <;> simp [h]
  | none =>
    by_cases h : out = [true]
    · subst h; simp only [cU]
      cases (fromBits [true] : Option U.Attr) <;> simp
    · cases (fromBits out : Option U.Attr) <;> simp [h]

theorem accept_eq (real : Bool) (Sim : Machine) (A : Machine 3) :
    (distinguisher (cU U) (6 * A.time + 8)).acceptProb
        ((A.runWith (oracle p impl (chall (U := U) p impl real Sim)) (paramsWord U p) {}).map view) =
      (((shared (U := U) p impl P real Sim A).map guessOf) true).toReal := by
  rw [runWith_old, PMF.map_comp, Machine.acceptProb, PMF.bind_map]
  congr 1
  have hrun : ∀ r ∈ (shared (U := U) p impl P real Sim A).support,
      (distinguisher (cU U) (6 * A.time + 8)).run ((view ∘ fun r : List Bool × TState U =>
        (r.1, r.2.s)) r) = PMF.pure [guessOf r] := by
    intro r hr
    obtain ⟨hl, ⟨-, hx, hm⟩⟩ := shared_support real Sim A r hr
    have h1 := length_encOpt U.encAttr r.2.s.attr A.time hx
    have h2 := length_encOpt U.encMsg r.2.s.msg A.time hm
    simp only [Function.comp, view, distinguisher]
    rw [Scan.run _ _ _ _ (by rw [length_view]; omega), foldl_view, guessOf_eq, isEmpty_encOpt]
    cases r.2.s.attr <;> simp
  have hb : (shared (U := U) p impl P real Sim A).bind (fun r =>
      (distinguisher (cU U) (6 * A.time + 8)).run ((view ∘ fun r : List Bool × TState U =>
        (r.1, r.2.s)) r)) = (shared (U := U) p impl P real Sim A).bind
          (fun r => PMF.pure [guessOf r]) := by
    ext y
    simp only [PMF.bind_apply]
    refine tsum_congr fun r => ?_
    by_cases h : r ∈ (shared (U := U) p impl P real Sim A).support
    · rw [hrun r h]
    · rw [PMF.apply_eq_zero_iff _ _ |>.mpr h]; simp
  rw [show A.runWith (oracleT p impl P real Sim) (paramsWord U p) t₀ = shared p impl P real Sim A
    from rfl, show ((distinguisher (cU U) (6 * A.time + 8)).run ∘ view ∘
      fun r : List Bool × TState U => (r.1, r.2.s)) = fun r =>
      (distinguisher (cU U) (6 * A.time + 8)).run ((view ∘ fun r : List Bool × TState U =>
        (r.1, r.2.s)) r) from rfl, hb, PMF.bind_apply, PMF.map_apply]
  refine tsum_congr fun r => ?_
  simp only [PMF.pure_apply, List.cons.injEq, and_true]
  by_cases h : true = guessOf r <;> simp [h]

theorem bad_of_admissible (hF : Fits U p impl P) (hE : E.advOps = 0) (real : Bool) (Sim : Machine) (A : Machine 3)
    (h : (game U p impl P real Sim).Admissible (paramsWord U p) A E) :
    ∀ r ∈ (A.runWith (oracle p impl (chall (U := U) p impl real Sim)) (paramsWord U p) {}).support,
      r.2.bad = false := by
  rw [runWith_old]
  intro r hr
  rw [PMF.support_map, Set.mem_image] at hr
  obtain ⟨r', hr', rfl⟩ := hr
  obtain ⟨⟨hI, -⟩, -, -⟩ := (shared_support (U := U) real Sim A r' hr').2
  cases ha : r'.2.s.attr with
  | none => exact (hI ha).1
  | some x =>
    obtain ⟨c, hc, hf⟩ := fin_some (p := p) (impl := impl) real Sim r' x ha
    have hmem : (⟨r'.1, .done (), c⟩ : Result Unit) ∈
        ((game U p impl P real Sim).run (paramsWord U p) A E).support := by
      rw [run_game hF hE, PMF.mem_support_bind_iff]
      exact ⟨r', hr', by rw [hf]; simp⟩
    rw [← hc]
    exact h _ hmem

end Coupling

/-! ### The agreement -/

/-- The constant of the distinguisher's description. -/
noncomputable def descK : ℕ := 6 * Nat.card VState * Machine.entryBits 0 (Nat.card VState) 0

theorem cost_distinguisher (c : Bool) (T : ℕ) :
    (distinguisher c T).cost = T + descK := Scan.cost _ _ _ T

theorem eventually_absorb (t : Growth) {ε : ℝ} (hε : 0 < ε) (M : ℝ) (hM : 0 < M) :
    ∀ᶠ n in Filter.atTop, M * t.bound (-ε) n ≤ t.bound (-(ε / 2)) n := by
  have htop := (t.scale_top.const_mul_atTop (show 0 < ε / 2 by linarith))
  filter_upwards [htop.eventually_ge_atTop (Real.logb 2 M)] with n hn
  have h2 : M ≤ (2 : ℝ) ^ (ε / 2 * t.scale n) := by
    calc M = (2 : ℝ) ^ (Real.logb 2 M) := (Real.rpow_logb (by norm_num) (by norm_num) hM).symm
      _ ≤ _ := Real.rpow_le_rpow_of_exponent_le (by norm_num) hn
  unfold Growth.bound
  calc M * (2 : ℝ) ^ (((t.c : ℝ) + -ε) * t.scale n)
      ≤ (2 : ℝ) ^ (ε / 2 * t.scale n) * (2 : ℝ) ^ (((t.c : ℝ) + -ε) * t.scale n) :=
        mul_le_mul_of_nonneg_right h2 (by positivity)
    _ = (2 : ℝ) ^ (((t.c : ℝ) + -(ε / 2)) * t.scale n) := by
        rw [← Real.rpow_add (by norm_num)]; congr 1; ring

/-- **Agreement for attribute hiding**: the old indexed notion gives the requirement. -/
theorem attributeHiding_of_indexed (U : ℕ → Universe) (P : (n : ℕ) → FunctionClass (U n).Attr Bool)
    (p : ℕ → Params) (tc t : Growth) (I : ℕ → Impl sig)
    (hw : ∀ n, paramsWord (U n) (p n) = givenWord n)
    (hF : ∀ᶠ n in Filter.atTop, Fits (U n) (p n) (I n) (P n)) (h : IndexedAttributeHiding U p t I) (J : ℕ → OracleImpl Oracle.none.ops) :
    (primitiveWith U P tc t).prop .attributeHiding Oracle.none (fun n => toImpl (I n)) J := by
  rw [attributeHiding_iff U P p tc t I hw J]
  obtain ⟨sim, hs⟩ := h
  refine ⟨sim, fun ε hε => ?_⟩
  set M : ℝ := 15 + descK
  have hM : 0 < M := by positivity
  filter_upwards [hs (ε / 2) (by linarith), eventually_absorb t hε M hM, hF] with n hn hab hFn A
  have hc : (Ext.advCost Oracle.none n : Fin 3 × List Bool → ℕ) = fun _ => 0 :=
    funext fun q => dif_neg fun h => Nat.not_lt_zero _ h.2
  rw [hc, Machine.costWith_zero]
  have hE : (Ext.of Oracle.none (J n)).advOps = 0 := rfl
  unfold advGain
  split_ifs with hadm
  · obtain ⟨h1, h0⟩ := hadm
    have hadm' : Admissible (U n) (p n) (I n) (sim n) A :=
      ⟨bad_of_admissible hFn hE true (sim n) A h1, bad_of_admissible hFn hE false (sim n) A h0⟩
    set D := distinguisher (cU (U n)) (6 * A.time + 8)
    have hD := hn A hadm' D
    have hgain : advantage (fun real => game (U n) (p n) (I n) (P n) real (sim n))
        (paramsWord (U n) (p n)) A (Ext.of Oracle.none (J n)) ^ 2 =
        (Problem.decision ((real (U n) (p n) (I n) A).map view)
          ((ideal (U n) (p n) (I n) (sim n) A).map view)).gain D := by
      unfold advantage
      rw [guessProb_eq hFn hE, guessProb_eq hFn hE]
      show _ = (D.acceptProb ((A.runWith (oracle (p n) (I n)
          (chall (U := U n) (p n) (I n) true (sim n))) (paramsWord (U n) (p n)) {}).map view) -
        D.acceptProb ((A.runWith (oracle (p n) (I n)
          (chall (U := U n) (p n) (I n) false (sim n))) (paramsWord (U n) (p n)) {}).map view)) ^ 2
      rw [accept_eq, accept_eq]
    rw [hgain]
    have hcost : ((A.cost + D.cost : ℕ) : ℝ) ≤ M * A.cost := by
      have h1 := Machine.one_le_cost A
      have h2 : A.time ≤ A.cost := Nat.le_add_right _ _
      rw [cost_distinguisher]
      have : A.cost + (6 * A.time + 8 + descK) ≤ (15 + descK) * A.cost := by nlinarith
      simp only [M]; exact_mod_cast this
    have hg := Problem.gain_nonneg (Problem.decision ((real (U n) (p n) (I n) A).map view)
          ((ideal (U n) (p n) (I n) (sim n) A).map view)) D
    have hb := mul_le_mul_of_nonneg_right hab hg
    have : M * (t.bound (-ε) n * (Problem.decision ((real (U n) (p n) (I n) A).map view)
          ((ideal (U n) (p n) (I n) (sim n) A).map view)).gain D) ≤ M * A.cost := by
      rw [← mul_assoc]; exact hb.trans (hD.trans hcost)
    exact le_of_mul_le_mul_left this hM
  · simp

end AdvancedEncryption.PE.Hiding
