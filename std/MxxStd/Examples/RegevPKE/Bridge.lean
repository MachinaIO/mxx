import MxxStd.Examples.RegevPKE.Transcript

/-!
# From the DSL's left-or-right game to the interactive experiment

The adversary runs on all five channels. Both the typed script and the
simulator are projections of the same transcript process. This also accounts
for the external oracle call made inside a successful challenge.
-/

namespace SigabaNeo.Examples.RegevPKE
open SigabaNeo.Lattices Cslib Cslib.Probability Matrix
open SigabaNeo.DSL SigabaNeo.Foundations
open ROM
noncomputable section
namespace CPA

variable {κ : ℕ}

def state (I : ROM.Impl) (ρ : Seed κ) (p : Pair κ) (b : Bool) (s : Transcript κ) :
    GameState Unit :=
  ⟨.done (), { ctx I s.log with oracles :=
    [⟨false,readKey (pk ρ p),true,s.keys⟩, ⟨false,challenge κ b (pk ρ p),true,s.calls⟩] }⟩

private theorem eval_enc (I : ROM.Impl) (ρ : Seed κ) (p : Pair κ) (b : Bool)
    (s : Transcript κ) (hs : valid I ρ p s) (μ : Bool) :
    (Answerable.answer (encCall κ (pk ρ p) μ)).eval (state I ρ p b s).ctx =
      (unif (Coins (rows κ))).map fun r ↦ (some (ciphertext (encrypt p μ r)),
        { (state I ρ p b s).ctx with extLog := view (s.log ++ [(List.ofFn ρ,p.1)]) }) := by
  have he := run_challenge hs.1 ρ p.1 p.2 μ hs.2
  rw [HasBits.bits_bits] at he
  simp only [state,ctx,Answerable.answer,encCall,pk,Drawable.body,Call.ofImpl,Call.step,
    Body.eval,Ctx.step, he,PMF.bind_map,PMF.map_comp,Function.comp_def,HasBits.fromBits_bits,
    Option.bind_some,cipher_decoded,Body.reply,HasBits.bits_bits]
  rfl

private theorem challenge_step (I : ROM.Impl) (ρ : Seed κ) (p : Pair κ) (b : Bool)
    (s : Transcript κ) (hs : valid I ρ p s) (x : Bits) :
    (record ρ p b (4,x) s).map (fun (a,t) ↦ (a,state I ρ p b t)) =
      answerOracle 1 x (state I ρ p b s) := by
  have ha : answerOracle 1 x (state I ρ p b s) =
      ((challenge κ b (pk ρ p) x).eval (state I ρ p b s).ctx).map fun r ↦
        match r.1 with
        | none => ([],{state I ρ p b s with ctx := r.2})
        | some a => (a,{state I ρ p b s with ctx := r.2.record 1 (x,a)}) := rfl
  have hlog : (state I ρ p b s).ctx.logOf 1 = s.calls := rfl
  rw [ha]
  change (record ρ p b (⟨4,by decide⟩,x) s).map _ = _
  simp only [record,challenge,Body.args]
  cases (fromBits x : Option (Bool × Bool)) with
  | none => rw [Body.eval,PMF.pure_map,PMF.pure_map]
  | some v =>
    simp only [Body.eval,hlog]
    cases s.calls.isEmpty with
    | false => simp only [Bool.false_eq_true,ite_false,Body.eval,PMF.pure_map]
    | true =>
      rw [ite_eq_left rfl,ite_eq_left rfl,eval_enc I ρ p b s hs,PMF.map_comp,PMF.map_comp]
      rfl

theorem step (I : ROM.Impl) (ρ : Seed κ) (p : Pair κ) (b : Bool)
    (q : Query) (s : Transcript κ) (hs : valid I ρ p s) :
    (record ρ p b q s).map (fun (a,t) ↦ (a,state I ρ p b t)) =
      handler q (state I ρ p b s) := by
  rcases q with ⟨o,x⟩
  fin_cases o
  · exact PMF.pure_map ..
  · change ((draw s.log x).map (fun A ↦ (matrix A,{s with log := s.log ++ [(x,A)]}))).map _ =
      ((ext I).query false 0 x (view s.log)).map (fun r ↦ (r.1,
        {state I ρ p b s with ctx := {(state I ρ p b s).ctx with extLog := r.2}}))
    rw [query hs.1,PMF.map_comp,PMF.map_comp]
    rfl
  · change (PMF.pure (([] : Bits),s)).map _ =
      ((PMF.pure (([] : Bits),view s.log))).map (fun r ↦ (r.1,
        {state I ρ p b s with ctx := {(state I ρ p b s).ctx with extLog := r.2}}))
    rw [PMF.pure_map,PMF.pure_map]
    rfl
  · have hk : readKey (pk ρ p) x = Body.answer (pk ρ p) := by
      simp [readKey,Body.args,Answerable.answer,Body.reply]
    change (PMF.pure (pk ρ p,{s with keys := s.keys ++ [(x,pk ρ p)]})).map _ =
      ((readKey (pk ρ p) x).eval (state I ρ p b s).ctx).map (fun r ↦
        match r.1 with
        | none => ([],{state I ρ p b s with ctx := r.2})
        | some a => (a,{state I ρ p b s with ctx := r.2.record 0 (x,a)}))
    rw [hk, Body.eval,PMF.pure_map,PMF.pure_map]
    rfl
  · exact challenge_step I ρ p b s hs x

/-- Only the output is visible to the test. -/
theorem after_gen {I : ROM.Impl} (hg : Good I ([] : History κ)) (M : Machine 5)
    (b : Bool) (ρ : Seed κ) (p : Pair κ) :
    ((M.runWith handler (input κ) (state I ρ p b (start ρ p))).bind finish).map
      (Result.guess b) = (interaction M b ρ p (masks p)).map accepts := by
  have hrun := ProbOracleComp.runWith_map_state_of_invariant _ _ _ _
    (preserve I ρ p b) (step I ρ p b) (M.machine.runOracle M.time (input κ)) _
    (valid_start hg ρ p)
  rw [← interaction_record M b ρ p hg]
  unfold Machine.runWith
  rw [← hrun, PMF.bind_map,PMF.map_bind,PMF.map_comp]
  simp only [Function.comp_def, state, finish,PMF.pure_map]
  rfl

theorem guesses {I : ROM.Impl} (hg : Good I ([] : History κ)) (M : Machine 5) (b : Bool) :
    ((lrGame κ b).run (input κ) M (ext I)).map (Result.guess b) =
      ((genuine κ).bind (simulate M b)).map accepts := by
  change ((Prog.advance (lrGame κ b) (ctx I ([] : History κ))).bind
    (fun z ↦ (M.runWith handler (Prog.instanceWord (input κ :: z.1))
      (⟨z.2.1,z.2.2⟩ : GameState Unit)).bind finish)).map _ = _
  unfold lrGame
  rw [advance_key hg, PMF.map_bind]
  rw [show (genuine κ).bind (simulate M b) =
    (unif (Seed κ)).bind (fun ρ ↦ (genuine κ).bind fun p ↦ interaction M b ρ p (masks p)) from
      PMF.bind_comm _ _ (fun p ρ ↦ interaction M b ρ p (masks p))]
  simp only [genuine,samples,PMF.bind_bind,PMF.map_bind,PMF.bind_map,Function.comp_def,
    draw,List.lookup,Prog.advance,PMF.pure_bind]
  congr 1
  funext ρ
  congr 1
  funext A
  congr 1
  funext s
  congr 1
  funext e
  have he := after_gen hg M b ρ (A,A *ᵥ s + e)
  rw [PMF.map_bind] at he
  exact he

theorem guess_prob {I : ℕ → ROM.Impl} (hI : oracle.Holds I) (M : Machine 5) (κ : ℕ)
    (b : Bool) : Prog.guessProb (lrGame κ) (input κ) M b (ext (I κ)) =
      prob ((genuine κ).bind (simulate M b)) accepts := by
  unfold Prog.guessProb
  rw [prob_eq_map, guesses (initial hI κ), ← prob_eq_map]

end CPA
end

end SigabaNeo.Examples.RegevPKE
