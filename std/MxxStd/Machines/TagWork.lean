import MxxStd.Machines.TagLoop
import MxxStd.Machines.ExecutionPrefix

/-! # Executing the tag loop on a sequence of empty replies -/

namespace SigabaNeo.Tape.TagLoop
open Cslib Turing MultiTapePTM Prog Trace

variable {O : Type} [DecidableEq O]

private theorem count_frames (us : List (List Bool)) : us.length ≤ (encodeTuple us).length := by
  induction us with
  | nil => simp
  | cons u us ih =>
    rw [encodeTuple_cons, List.length_cons, List.length_append, length_frame]
    omega

private theorem pre_lower (s : Store 24) : (s 18).length^2 ≤ 2 * work 0 preP s := by
  let a := (cp 4 18 : Prog 24).run s
  have h := work_square 0 (p := popBody) (i := 4) (preserves_of_preservesB (by decide)) a
  rw [show a 4 = s 18 from rfl] at h
  rw [preP,work_seq,work_seq]
  exact h.trans (Nat.mul_le_mul_left _ ((Nat.le_add_right ..).trans (Nat.le_add_left ..)))

private theorem round_work (op : O) (x P : List Bool) (L : ℕ) (u : List Bool)
    (us ans : List (List Bool)) :
    ∃ l, (us.length+1)^2 ≤ 2*l ∧ Words (roundM op) x (wsT P L (u::us,ans))
      (wsT P L (us,ans ++ [[]])) l := by
  let a := wsT P L (u::us,ans)
  let w := MultiTapeTM.frame u ++ List.replicate L true
  let b := Function.update (wsT P L (us,ans)) 20 w
  have h₁ := (work_path preP (wf_of_wfB (by decide)) x (wsT P L (u::us,ans))).lift O
  rw [run_preP] at h₁
  have h₂ := Trace.query op false eQ x b u L rfl rfl rfl [] (Nat.zero_le _)
  have h₃ := Words.of_pure (runsWords_closed (O := O) (p := postX)
    ⟨XProg.wf_frameApP (by decide) (by decide),trivial,trivial⟩
    (law_postX P L us ans w []) x [])
  refine ⟨work 0 preP a,?_,h₁.seq (h₂.seq h₃)⟩
  exact (Nat.pow_le_pow_left (count_frames (u::us)) 2).trans (pre_lower a)

/-- Each round traverses the remaining encoded frames quadratically. -/
theorem loop_work (op : O) (x P : List Bool) (L : ℕ) (us ans : List (List Bool))
    (hu : us ≠ []) :
    ∃ l t, us.length^3 ≤ 6*l ∧
      Words (repeatUntilBlank 18 (roundM op)) x (wsT P L (us,ans)) t l := by
  induction us generalizing ans with
  | nil => exact (hu rfl).elim
  | cons u us ih =>
    obtain ⟨n,hn,hp⟩ := round_work op x P L u us ans
    rw [List.length_cons]
    by_cases he : us = []
    · subst us
      refine ⟨_,_,?_,hp.lastRound 18 rfl⟩
      simp only [List.length_nil] at hn ⊢
      omega
    · obtain ⟨m,t,hm,ht⟩ := ih (ans ++ [[]]) he
      have hne : wsT P L (us,ans ++ [[]]) 18 ≠ [] := by
        change encodeTuple us ≠ []
        intro eq
        have := count_frames us
        rw [eq, List.length_nil] at this
        exact he (List.length_eq_zero_iff.mp (Nat.eq_zero_of_le_zero this))
      exact ⟨_,_,by nlinarith, hp.nextRound hne ht⟩

end SigabaNeo.Tape.TagLoop
