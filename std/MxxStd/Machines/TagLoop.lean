import MxxStd.Machines.PointSampler
import MxxStd.Machines.OracleQuery
import MxxStd.Machines.Prog.CompileT
import SigabaNeo.Trusted.Primitive

/-!
# Querying every word of a list, on tapes

A loop of oracle queries over a list of words written as `encodeTuple us` (the concatenation of
their frames) on tape `18` of a 24-tape machine: each round pops the first frame `u`, queries
channel `op` on `u`, and appends the frame of the first `L` bits of the answer to tape `19`. Tape
`0` is carried along unchanged (it holds, for the Merkle puzzle, the encoded points), tape `23`
holds the template `replicate L false`.

## Layout (24 tapes)

`0` carried word, `18` the remaining words, `19` the answers, `20` the request, `21` the answer of
the current query, `22` the flag of the query phase, `23` the template of `L`; scratch: `1` done
flag, `2`, `3` popped bits, `4`, `5` loop counters, `6`, `7` the scratch of `frameApP`.

## Main results

* `run_preP`: the closed pre-query program writes the request `frame u ++ replicate L true`.
* `runsWords_round`: one round realizes `take L <$> query (op, u)` on the abstract state.
* `runsWords_tagLoop`: the whole loop realizes `us.mapM (fun u => take L <$> query (op, u))`.
-/

namespace SigabaNeo.Tape.TagLoop

open Cslib SigabaNeo Prog Turing
open scoped Prog

/-! ### Popping one frame -/

/-- One step of the frame pop on `(remaining, request, done)`. -/
def popStep : List Bool × List Bool × Bool → List Bool × List Bool × Bool
  | (q, w, true) => (q, w, true)
  | ([], w, false) => ([], w, true)
  | (false :: q, w, false) => (q, w ++ [false], true)
  | ([true], w, false) => ([], w ++ [true], false)
  | (true :: b :: q, w, false) => (q, w ++ [true, b], false)

theorem popStep_done : ∀ (n : ℕ) (q w : List Bool), popStep^[n] (q, w, true) = (q, w, true)
  | 0, _, _ => rfl
  | n + 1, q, w => by rw [Function.iterate_succ_apply]; exact popStep_done n q w

theorem popStep_frame : ∀ (u rest w : List Bool) (n : ℕ), u.length + 1 ≤ n →
    popStep^[n] (Turing.MultiTapeTM.frame u ++ rest, w, false) =
      (rest, w ++ Turing.MultiTapeTM.frame u, true)
  | [], rest, w, n, hn => by
    obtain ⟨n, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by simp at hn; omega⟩
    rw [Function.iterate_succ_apply]
    simp only [Turing.MultiTapeTM.frame, List.flatMap_nil, List.nil_append, List.singleton_append]
    exact popStep_done n _ _
  | b :: u, rest, w, n, hn => by
    obtain ⟨n, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by simp at hn; omega⟩
    rw [Function.iterate_succ_apply]
    have e : Turing.MultiTapeTM.frame (b :: u) ++ rest =
        true :: b :: (Turing.MultiTapeTM.frame u ++ rest) := by
      simp [Turing.MultiTapeTM.frame]
    rw [e]
    show popStep^[n] (Turing.MultiTapeTM.frame u ++ rest, w ++ [true, b], false) = _
    rw [popStep_frame u rest _ n (by simp at hn; omega)]
    simp [Turing.MultiTapeTM.frame]

/-- Set the done flag (tape `1`). -/
def setDone : Prog 24 := .prim (.eq 0 0 1)

/-- One round of the frame pop. -/
def popBody : Prog 24 :=
  .ifBlank 1
    (.seq (.prim (.pop 18 2)) (.seq (.prim (.snocHead 20 2))
      (.seq (.ifBit 2 (.seq (.prim (.pop 18 3)) (.seq (.prim (.snocHead 20 3)) (.prim (.clear 3))))
        setDone) (.prim (.clear 2)))))
    (Prog.nop 0)

/-- The pre-query program: pop the first frame of tape `18` onto `20`, then append `L` ones
(`L` from the template on tape `23`). -/
def preP : Prog 24 :=
  .seq (.prim (.copy 4 18)) (.seq (.loop 4 popBody) (.seq (.prim (.clear 1))
    (.seq (.prim (.copy 5 23)) (.loop 5 (.prim (.snoc 20 true))))))

/-- The store of the pop loop. -/
def popG (s₀ : Store 24) (a : List Bool × List Bool × Bool) : Store 24 :=
  Function.update (Function.update (Function.update s₀ 18 a.1) 20 a.2.1) 1 (Reject.flag a.2.2)

theorem run_popBody (s₀ : Store 24) (h2 : s₀ 2 = []) (h3 : s₀ 3 = [])
    (a : List Bool × List Bool × Bool) (c : List Bool) :
    run popBody (Function.update (popG s₀ a) 4 c) = Function.update (popG s₀ (popStep a)) 4 c := by
  obtain ⟨q, w, d⟩ := a
  cases d with
  | true =>
    funext t
    simp (config := {decide := true}) [popBody, run_ifBlank, popG, popStep, Reject.flag,
      Prog.nop, run_prim, Prim.apply, Function.update_apply]
    split_ifs <;> simp_all (config := {decide := true})
  | false =>
    rcases q with _ | ⟨x, q⟩
    · funext t
      simp (config := {decide := true}) [popBody, run_ifBlank, run_ifBit, popG, popStep,
        Reject.flag, setDone, run_prim, Prim.apply, Function.update_apply, h2, h3]
      split_ifs <;> simp_all (config := {decide := true})
    · cases x with
      | false =>
        funext t
        simp (config := {decide := true}) [popBody, run_ifBlank, run_ifBit, popG, popStep,
          Reject.flag, setDone, run_prim, Prim.apply, Function.update_apply, h2, h3]
        split_ifs <;> simp_all (config := {decide := true})
      | true =>
        rcases q with _ | ⟨b, q⟩
        · funext t
          simp (config := {decide := true}) [popBody, run_ifBlank, run_ifBit, popG, popStep,
            Reject.flag, setDone, run_prim, Prim.apply, Function.update_apply, h2, h3]
          split_ifs <;> simp_all (config := {decide := true})
        · funext t
          simp (config := {decide := true}) [popBody, run_ifBlank, run_ifBit, popG, popStep,
            Reject.flag, setDone, run_prim, Prim.apply, Function.update_apply, h2, h3]
          split_ifs <;> simp_all (config := {decide := true})

/-! ### The abstract state of the loop -/

/-- The store of the loop on the state `(remaining words, answers)`, carrying `P0` on tape `0`. -/
def wsT (P0 : List Bool) (L : ℕ) (σ : List (List Bool) × List (List Bool)) : Store 24 :=
  fun t => if t = 0 then P0 else if t = 18 then encodeTuple σ.1 else if t = 19 then encodeTuple σ.2
    else if t = 23 then List.replicate L false else []

theorem encodeTuple_cons (u : List Bool) (us : List (List Bool)) :
    encodeTuple (u :: us) = Turing.MultiTapeTM.frame u ++ encodeTuple us := rfl

theorem encodeTuple_append (us vs : List (List Bool)) :
    encodeTuple (us ++ vs) = encodeTuple us ++ encodeTuple vs := by
  induction us with
  | nil => rfl
  | cons u us ih => rw [List.cons_append, encodeTuple_cons, encodeTuple_cons, ih, List.append_assoc]

theorem length_encodeTuple_cons (u : List Bool) (us : List (List Bool)) :
    u.length + 1 ≤ (encodeTuple (u :: us)).length := by
  rw [encodeTuple_cons]; simp [Turing.MultiTapeTM.frame]; omega

theorem succ_iterate_zero : ∀ L : ℕ, Nat.succ^[L] 0 = L
  | 0 => rfl
  | n + 1 => by rw [Function.iterate_succ_apply', succ_iterate_zero n]

/-- **The pre-query program** pops the first word and writes its request. -/
theorem run_preP (P0 : List Bool) (L : ℕ) (u : List Bool) (rest ans : List (List Bool)) :
    run preP (wsT P0 L (u :: rest, ans)) =
      Function.update (wsT P0 L (rest, ans)) 20
        (Turing.MultiTapeTM.frame u ++ List.replicate L true) := by
  set s₀ := wsT P0 L (rest, ans)
  have h2 : s₀ 2 = [] := rfl
  have h3 : s₀ 3 = [] := rfl
  have hstart : Function.update (wsT P0 L (u :: rest, ans)) 4 (encodeTuple (u :: rest)) =
      Function.update (popG s₀ (Turing.MultiTapeTM.frame u ++ encodeTuple rest, [], false)) 4
        (encodeTuple (u :: rest)) := by
    funext t
    simp (config := {decide := true}) [popG, s₀, wsT, Function.update_apply, Reject.flag,
      encodeTuple_cons]
    split_ifs <;> simp_all (config := {decide := true})
  have hloop := run_loop_iter 4 popBody (popG s₀) popStep (fun _ => True)
    (fun a w _ => run_popBody s₀ h2 h3 a w) (fun _ _ => trivial) (encodeTuple (u :: rest))
    (Turing.MultiTapeTM.frame u ++ encodeTuple rest, [], false) trivial
  rw [popStep_frame u _ [] _ (length_encodeTuple_cons u rest)] at hloop
  let G : ℕ → Store 24 := fun j =>
    Function.update s₀ 20 (Turing.MultiTapeTM.frame u ++ List.replicate j true)
  have hloop2 := run_loop_iter 5 (.prim (.snoc 20 true)) G Nat.succ (fun _ => True)
    (fun j w _ => by
      funext t
      simp (config := {decide := true}) [G, run_prim, Prim.apply, Function.update_apply,
        List.replicate_succ']
      split_ifs <;> simp_all (config := {decide := true}))
    (fun _ _ => trivial) (List.replicate L false) 0 trivial
  rw [succ_iterate_zero] at hloop2
  simp only [preP, run_seq, run_prim, Prim.apply]
  have e1 : Function.update (wsT P0 L (u :: rest, ans)) 4 (wsT P0 L (u :: rest, ans) 18) =
      Function.update (wsT P0 L (u :: rest, ans)) 4 (encodeTuple (u :: rest)) := rfl
  rw [e1, hstart, hloop]
  have e2 : Function.update (Function.update (Function.update (popG s₀ (encodeTuple rest,
      [] ++ Turing.MultiTapeTM.frame u, true)) 4 []) 1 []) 5
      (Function.update (Function.update (popG s₀ (encodeTuple rest,
        [] ++ Turing.MultiTapeTM.frame u, true)) 4 []) 1 [] 23) =
      Function.update (G 0) 5 (List.replicate L false) := by
    funext t
    simp (config := {decide := true}) [G, popG, s₀, wsT, Function.update_apply, Reject.flag]
    split_ifs <;> simp_all (config := {decide := true})
  rw [e2, hloop2]
  funext t
  simp (config := {decide := true}) [G, s₀, wsT, Function.update_apply]
  split_ifs <;> simp_all (config := {decide := true})

/-! ### After the query -/

/-- The post-query program: append the frame of the answer (tape `21`) to tape `19`, clear the
answer and the request. -/
def postX : XProg 24 :=
  .seq (XProg.frameApP 19 21 6 7) (.prog (.seq (.prim (.clear 21)) (.prim (.clear 20))))

theorem law_postX (P0 : List Bool) (L : ℕ) (rest ans : List (List Bool)) (w a : List Bool) :
    postX.law (Function.update (Function.update (wsT P0 L (rest, ans)) 20 w) 21 a) =
      PMF.pure (wsT P0 L (rest, ans ++ [a])) := by
  rw [postX, XProg.law_seq, XProg.law_frameApP (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) _ rfl rfl, PMF.pure_bind, XProg.law_prog,
    law_eq_run_of_coinFree (.seq (.prim (.clear 21)) (.prim (.clear 20))) rfl]
  congr 1
  funext t
  simp (config := {decide := true}) [run_prim, Prim.apply, Function.update_apply, wsT,
    encodeTuple_append, encodeTuple_cons]
  split_ifs <;> simp_all (config := {decide := true})

/-! ### Closed phases with a point-mass law -/

section Closed

variable {O : Type} [DecidableEq O]

open Turing

/-- A closed framed program whose law from `s` is the point mass at `s'`, as a phase of a machine
with channels. -/
theorem runsWords_closed {k : ℕ} {p : XProg k} (hp : p.WF) {s s' : Store k}
    (hlaw : p.law s = PMF.pure s') (x out₀ : List Bool) :
    (liftClosed (O := O) (XProg.compile p)).RunsWords x s out₀
      (XProg.timeBoundT p fun i => (s i).length) (pure s') id (fun _ => []) := by
  have h := RunsWords.ofClosed (O := O)
    (XProg.compile_runsWordsT p hp x (fun i => (s i).length) s out₀ (fun _ => le_rfl))
  refine h.congr fun σ oracle st => ?_
  rw [ProbOracleComp.runWith_sample, ProbOracleComp.runWith_pure]
  have : ProbComp.eval (XProg.denote p s) = PMF.pure s' := hlaw
  rw [this, PMF.pure_map]

/-- Read a mapped program's specification on the unmapped program. -/
theorem runsWords_of_map_inv {k : ℕ} {S : Type} {m : MultiTapePTM k Bool S O} {x : List Bool}
    {ws₀ : Fin k → List Bool} {out₀ : List Bool} {t : ℕ} {α β : Type} (f : α → β)
    {program : ProbOracleComp (fun _ : O × List Bool => List Bool) α}
    {ws : β → Fin k → List Bool} {emit : β → List Bool}
    (h : m.RunsWords x ws₀ out₀ t (f <$> program) ws emit) :
    m.RunsWords x ws₀ out₀ t program (fun a => ws (f a)) (fun a => emit (f a)) := by
  intro OS oracle s cfg ht hb
  obtain ⟨hlaw, hclean⟩ := h OS oracle s cfg ht hb
  refine ⟨?_, hclean⟩
  rw [hlaw, ProbOracleComp.runWith_map, PMF.map_comp]
  rfl

end Closed

/-! ### One round -/

section Round

variable {O : Type} [DecidableEq O]

open Turing

/-- The tapes of the query phase: answer `21`, request `20`, flag `22`. -/
def eQ : Fin 3 ↪ Fin 24 := ⟨![21, 20, 22], by decide⟩

/-- **One round of the loop**: pop and request, query, append the answer. -/
noncomputable def roundM (op : O) :=
  (liftClosed (O := O) (XProg.compile (.prog preP))).seq
    ((queryPhase op false eQ).seq (liftClosed (O := O) (XProg.compile postX)))

/-- One round on the abstract state. -/
noncomputable def stepT (op : O) (L : ℕ) :
    List (List Bool) × List (List Bool) →
      ProbOracleComp (fun _ : O × List Bool => List Bool) (List (List Bool) × List (List Bool))
  | ([], ans) => pure ([], ans)
  | (u :: rest, ans) =>
    (fun a => (rest, ans ++ [a])) <$> (List.take L <$> ProbOracleComp.query (op, u))

/-- The time of one pop round from tapes at most `M`. -/
def popTb (M : ℕ) : ℕ := 10 * (2 * (M + 10) + 5)

/-- The time of the pre-query program from tapes at most `M`. -/
def preT (M : ℕ) : ℕ :=
  (2 * (M + 1) + 3) + ((M * (2 * (M + 10 * M) + 3 + popTb (M + 10 * M) + 1) + 2) +
    ((2 * ((M + 10 * M) + 1) + 3) + ((2 * ((M + 10 * M) + 1) + 3) +
      ((M + 10 * M) * (2 * ((M + 10 * M) + 1 * (M + 10 * M)) + 3 +
        (2 * ((M + 10 * M) + 1 * (M + 10 * M) + 1) + 3) + 1) + 2))))

/-- The time of the post-query program from tapes at most `4 M`. -/
def postT (M : ℕ) : ℕ :=
  XProg.frameApT (4 * M) (12 * M + 1) + ((2 * (12 * M + 1 + 1) + 3) + (2 * (12 * M + 1 + 1) + 3))

/-- The time of one round. -/
def roundT (M L : ℕ) : ℕ := preT M + ((4 * M + 3 * L + 12) + postT M)

theorem ubp_popBody (M : ℕ) : UBP popBody M (popTb M) (M + 10) := fun ℓ hℓ =>
  ⟨(timeBoundT_le_pcount popBody (by simp [popBody, LoopFree, setDone, Prog.nop]) ℓ hℓ).trans
      (le_of_eq rfl),
    fun t => (lenBoundT_le_pcount popBody (by simp [popBody, LoopFree, setDone, Prog.nop]) ℓ hℓ
      t).trans (le_of_eq rfl)⟩

theorem ubp_preP (M : ℕ) : UBP preP M (preT M) ((M + 10 * M) + 1 * (M + 10 * M)) := by
  have h1 := ubp_prim0 (.copy (4 : Fin 24) 18) rfl M
  have h2 := ubp_loop (4 : Fin 24) popBody 10 popTb ubp_popBody M
  have h3 := ubp_prim0 (.clear (1 : Fin 24)) rfl (M + 10 * M)
  have h4 := ubp_prim0 (.copy (5 : Fin 24) 23) rfl (M + 10 * M)
  have h5 := ubp_loop (5 : Fin 24) (.prim (.snoc 20 true)) 1 (fun M' => 2 * (M' + 1) + 3)
    (fun M' => ubp_prim _ M') (M + 10 * M)
  exact h1.seq (h2.seq (h3.seq (h4.seq h5)))

theorem mem_support_pure {σ α : Type} {oracle : O × List Bool → StateT σ PMF (List Bool)}
    {a b : α} {st st' : σ}
    (h : (a, st') ∈ (ProbOracleComp.runWith oracle
      (pure b : ProbOracleComp (fun _ : O × List Bool => List Bool) α) st).support) : a = b := by
  rw [ProbOracleComp.runWith_pure, PMF.support_pure] at h
  exact (Prod.mk.inj h).1

theorem mem_support_query {σ : Type} {oracle : O × List Bool → StateT σ PMF (List Bool)}
    {s₁ : Store 24} {op : O} {u : List Bool} {L : ℕ} {a : Store 24} {st st' : σ}
    (h : (a, st') ∈ (ProbOracleComp.runWith oracle ((fun a => Function.update s₁ 21 a) <$>
      (List.take L <$> ProbOracleComp.query (op, u))) st).support) :
    ∃ a', a = Function.update s₁ 21 a' ∧ a'.length ≤ L := by
  rw [ProbOracleComp.runWith_map, PMF.support_map, ProbOracleComp.runWith_map,
    PMF.support_map] at h
  obtain ⟨⟨b, sb⟩, ⟨⟨c, sc⟩, -, hc⟩, he⟩ := h
  simp only [Prod.map, Prod.mk.injEq, id] at hc he
  refine ⟨b, he.1.symm, ?_⟩
  rw [← hc.1]
  exact List.length_take_le _ _

/-- **One round** realizes `stepT` on a state with a word left, from tapes at most `M`. -/
theorem runsWords_round (op : O) (P0 : List Bool) (L M : ℕ) (u : List Bool)
    (rest ans : List (List Bool)) (hM : ∀ t, (wsT P0 L (u :: rest, ans) t).length ≤ M)
    (hL : L ≤ M) (x out₀ : List Bool) :
    (roundM op).RunsWords x (wsT P0 L (u :: rest, ans)) out₀ (roundT M L)
      (stepT op L (u :: rest, ans)) (wsT P0 L) (fun _ => []) := by
  set s₁ := Function.update (wsT P0 L (rest, ans)) 20 (MultiTapeTM.frame u ++ List.replicate L true)
  have hu : u.length ≤ M := by
    have := hM 18
    have h2 := length_encodeTuple_cons u rest
    simp only [wsT] at this
    simp at this
    omega
  have hu1 : u.length + 1 ≤ M := by
    have := hM 18
    have h2 := length_encodeTuple_cons u rest
    simp only [wsT] at this
    simp at this
    omega
  have hsM : ∀ t, (wsT P0 L (rest, ans) t).length ≤ M := fun t => by
    have := hM t
    simp only [wsT] at this ⊢
    split_ifs at this ⊢ <;> simp_all [encodeTuple_cons] <;> omega
  have hs1 : ∀ a' : List Bool, a'.length ≤ L → ∀ t,
      (Function.update s₁ 21 a' t).length ≤ 4 * M := by
    intro a' ha t
    simp only [s₁, Function.update_apply]
    split_ifs
    · omega
    · simp [MultiTapeTM.frame]; omega
    · have := hsM t; omega
  -- the pre-query phase
  have h1 := runsWords_closed (O := O) (p := .prog preP) (s := wsT P0 L (u :: rest, ans))
    (s' := s₁) (wf_of_wfB (by decide))
    (by rw [XProg.law_prog, law_eq_run_of_coinFree preP rfl, run_preP]) x out₀
  have h1' := h1.mono (time' := preT M) (by
    rw [XProg.timeBoundT_prog]
    exact (ubp_preP M _ hM).1)
  -- the query phase
  have h2 := runsWords_queryPhase op false eQ x s₁ u L rfl (by
    show s₁ 20 = _
    simp [s₁, MultiTapeTM.encPair]) rfl out₀
  -- the post-query phase
  have h3 : ∀ a' : List Bool, a'.length ≤ L →
      (liftClosed (O := O) (XProg.compile postX)).RunsWords x (Function.update s₁ 21 a') out₀
        (postT M) (pure (wsT P0 L (rest, ans ++ [a']))) id (fun _ => []) := by
    intro a' ha'
    have h := runsWords_closed (O := O) (p := postX)
      (s := Function.update s₁ 21 a') (s' := wsT P0 L (rest, ans ++ [a']))
      ⟨XProg.wf_frameApP (by decide) (by decide), trivial, trivial⟩ (law_postX P0 L rest ans _ a')
      x out₀
    refine h.mono ?_
    have hA : ∀ t : Fin 24, (fun _ => 4 * M) t ≤ 12 * M + 1 := fun _ => show 4 * M ≤ 12 * M + 1 by omega
    have v1 := XProg.VB.frameApP (r := (19 : Fin 24)) (a := 21) (S := 6) (c := 7) (by decide)
      (by decide) (by decide) (by decide) (by decide) (by decide) hA (by omega)
    have hB : ∀ t, Function.update (Function.update (fun _ : Fin 24 => 4 * M) 19
        (4 * M + 2 * (4 * M) + 1)) 7 (4 * M) t ≤ 12 * M + 1 := fun t => by
      simp only [Function.update_apply]; split_ifs <;> omega
    have v2 := XProg.VB.clear (21 : Fin 24) hB
    have hB' : ∀ t, Function.update (Function.update (Function.update (fun _ : Fin 24 => 4 * M) 19
        (4 * M + 2 * (4 * M) + 1)) 7 (4 * M)) 21 0 t ≤ 12 * M + 1 := fun t => by
      simp only [Function.update_apply]; split_ifs <;> omega
    have v3 := XProg.VB.clear (20 : Fin 24) hB'
    have v := XProg.VB.seq v1 (XProg.VB.progSeq v2 v3)
    exact (v _ fun t => hs1 a' ha' t).1
  -- the query and the post-query phases
  have h23 := RunsWords.seqStoreO (Q := fun s => pure (wsT P0 L (rest, ans ++ [s 21]))) h2
    (fun a σ oracle st st' ha => by
      obtain ⟨a', rfl, ha'⟩ := mem_support_query ha
      simpa using h3 a' ha')
  have h123 := RunsWords.seqStoreO (Q := fun _ => _) h1' (fun a σ oracle st st' ha => by
    rw [mem_support_pure ha]
    exact h23)
  have hprog : (pure s₁ >>= fun _ => ((fun a => Function.update s₁ (eQ 0) a) <$>
      (List.take L <$> ProbOracleComp.query (op, u))) >>=
        fun s => (pure (wsT P0 L (rest, ans ++ [s 21])) :
          ProbOracleComp (fun _ : O × List Bool => List Bool) (Store 24))) =
      wsT P0 L <$> stepT op L (u :: rest, ans) := by
    have e0 : eQ 0 = 21 := rfl
    simp [stepT, map_eq_bind_pure_comp, bind_assoc, e0]
  have h := (h123.mono (time' := roundT M L) (by simp only [roundT]; omega)).congr
    (program' := wsT P0 L <$> stepT op L (u :: rest, ans)) (fun _ _ _ => by rw [hprog])
  exact runsWords_of_map_inv (wsT P0 L) h

end Round

/-! ### The loop -/

theorem length_encodeTuple_le (L : ℕ) : ∀ (as : List (List Bool)), (∀ a ∈ as, a.length ≤ L) →
    (encodeTuple as).length ≤ as.length * (2 * L + 1)
  | [], _ => by rw [show encodeTuple [] = [] from rfl]; simp
  | a :: as, h => by
    rw [encodeTuple_cons, List.length_append, List.length_cons]
    have h1 := length_encodeTuple_le L as (fun b hb => h b (List.mem_cons_of_mem a hb))
    have h2 := h a List.mem_cons_self
    simp [MultiTapeTM.frame]
    nlinarith

theorem length_encodeTuple_drop : ∀ (n : ℕ) (us : List (List Bool)),
    (encodeTuple (us.drop n)).length ≤ (encodeTuple us).length
  | 0, us => le_rfl
  | n + 1, [] => le_rfl
  | n + 1, u :: us => by
    rw [List.drop_succ_cons, encodeTuple_cons, List.length_append]
    exact (length_encodeTuple_drop n us).trans (Nat.le_add_left _ _)

theorem encodeTuple_ne_nil {us : List (List Bool)} (h : us ≠ []) : encodeTuple us ≠ [] := by
  obtain ⟨u, us, rfl⟩ := List.exists_cons_of_ne_nil h
  rw [encodeTuple_cons]
  simp [MultiTapeTM.frame]

theorem wsT_injective (P0 : List Bool) (L : ℕ) : Function.Injective (wsT P0 L) := by
  intro σ τ h
  have h18 := congrFun h 18
  have h19 := congrFun h 19
  simp only [wsT] at h18 h19
  simp at h18 h19
  exact Prod.ext (encodeTuple_injective h18) (encodeTuple_injective h19)

section Loop

variable {O : Type} [DecidableEq O]

theorem mem_support_stepT {σ : Type} {oracle : O × List Bool → StateT σ PMF (List Bool)}
    {op : O} {L : ℕ} {u : List Bool} {rest ans : List (List Bool)}
    {s' : List (List Bool) × List (List Bool)} {st st' : σ}
    (h : (s', st') ∈ (ProbOracleComp.runWith oracle (stepT op L (u :: rest, ans)) st).support) :
    ∃ a : List Bool, s' = (rest, ans ++ [a]) ∧ a.length ≤ L := by
  simp only [stepT] at h
  rw [ProbOracleComp.runWith_map, PMF.support_map, ProbOracleComp.runWith_map,
    PMF.support_map] at h
  obtain ⟨⟨b, sb⟩, ⟨⟨c, sc⟩, -, hc⟩, he⟩ := h
  simp only [Prod.map, Prod.mk.injEq, id] at hc he
  refine ⟨b, he.1.symm, ?_⟩
  rw [← hc.1]
  exact List.length_take_le _ _

/-- The loop's program is the list of the queries. -/
theorem iterate_stepT (op : O) (L : ℕ) : ∀ (us : List (List Bool)) (ans : List (List Bool)),
    us ≠ [] →
    (OracleComp.iterate (us.length - 1) (stepT op L) (us, ans) >>= stepT op L) =
      (fun bs => ([], ans ++ bs)) <$>
        us.mapM (fun u => List.take L <$> ProbOracleComp.query (op, u))
  | [], _, h => absurd rfl h
  | [u], ans, _ => by
    simp [stepT, map_eq_bind_pure_comp, bind_assoc]
  | u :: v :: us, ans, _ => by
    have ih := fun a => iterate_stepT op L (v :: us) (ans ++ [a]) (List.cons_ne_nil _ _)
    have e : (u :: v :: us).length - 1 = (v :: us).length - 1 + 1 := by simp
    rw [e, OracleComp.iterate_succ_bind, bind_assoc]
    show ((fun a => (v :: us, ans ++ [a])) <$> (List.take L <$> ProbOracleComp.query (op, u))) >>=
      (fun s => OracleComp.iterate ((v :: us).length - 1) (stepT op L) s >>= stepT op L) = _
    rw [bind_map_left]
    simp only [ih]
    simp [List.mapM_cons, map_bind, bind_pure_comp, Functor.map_map, List.append_assoc]

/-- The time of the loop over `n` words, from tapes at most `M`. -/
def loopT (n M L : ℕ) : ℕ := n * (roundT M L + 1)

/-- **The query loop**: from `wsT P0 L (us, [])` (with `us` nonempty and every tape below `M`
throughout), the loop realizes the queries of `us` in order and ends on `wsT P0 L ([], answers)`. -/
theorem runsWords_tagLoop (op : O) (P0 : List Bool) (L M : ℕ) (us : List (List Bool))
    (hus : us ≠ []) (hP0 : P0.length ≤ M) (hus' : (encodeTuple us).length ≤ M)
    (hans : us.length * (2 * L + 1) ≤ M) (hL : L ≤ M) (x out₀ : List Bool) :
    (MultiTapePTM.repeatUntilBlank 18 (roundM op)).RunsWords x (wsT P0 L (us, [])) out₀
      (loopT us.length M L)
      ((fun bs => ([], bs)) <$> us.mapM (fun u => List.take L <$> ProbOracleComp.query (op, u)))
      (wsT P0 L) (fun _ => []) := by
  have hlen : 1 ≤ us.length := List.length_pos_of_ne_nil hus
  let inv : ℕ → List (List Bool) × List (List Bool) → Prop := fun n σ =>
    σ.1 = us.drop n ∧ σ.2.length = n ∧ ∀ a ∈ σ.2, a.length ≤ L
  have hbound : ∀ n σ, n < us.length → inv n σ → ∀ t, (wsT P0 L σ t).length ≤ M := by
    rintro n ⟨rest, ans⟩ hn ⟨h1, h2, h3⟩ t
    simp only at h1 h2 h3
    simp only [wsT]
    split_ifs
    · exact hP0
    · rw [h1]; exact (length_encodeTuple_drop n us).trans hus'
    · refine (length_encodeTuple_le L ans h3).trans (le_trans ?_ hans)
      rw [h2]; exact Nat.mul_le_mul_right _ hn.le
    · simpa using hL
    · simp
  have hround : ∀ n σ, n < us.length → inv n σ →
      (roundM op).RunsWords x (wsT P0 L σ) out₀ (roundT M L) (stepT op L σ) (wsT P0 L)
        (fun _ => []) := by
    rintro n ⟨rest, ans⟩ hn hinv
    have hb := hbound n _ hn hinv
    obtain ⟨h1, -, -⟩ := hinv
    simp only at h1
    obtain ⟨u, rest', hr⟩ : ∃ u rest', rest = u :: rest' := by
      rcases hd : us.drop n with _ | ⟨u, rest'⟩
      · simp at hd; omega
      · exact ⟨u, rest', h1.trans hd⟩
    subst hr
    exact runsWords_round op P0 L M u rest' ans hb hL x out₀
  have h := MultiTapePTM.RunsWords.repeatUntilBlank (x := x) (out₀ := out₀) 18 (wsT_injective P0 L)
    (step := stepT op L) (last := stepT op L) (rounds := us.length - 1) (s₀ := (us, []))
    inv ⟨by simp, rfl, by simp⟩
    (fun n hn σ hσ => hround n σ (by omega) hσ)
    (fun σ hσ => hround _ σ (by omega) hσ)
    (fun n hn ⟨rest, ans⟩ ⟨h1, h2, h3⟩ OS oracle st st' s' hs' => by
      simp only at h1 h2 h3
      obtain ⟨u, rest', hr⟩ : ∃ u rest', rest = u :: rest' := by
        rcases hd : us.drop n with _ | ⟨u, rest'⟩
        · simp at hd; omega
        · exact ⟨u, rest', h1.trans hd⟩
      subst hr
      obtain ⟨a, rfl, ha⟩ := mem_support_stepT hs'
      refine ⟨⟨?_, by simp [h2], ?_⟩, ?_⟩
      · show rest' = us.drop (n + 1)
        rw [← List.drop_drop, ← h1]; rfl
      · intro b hb
        rcases List.mem_append.mp hb with hb | hb
        · exact h3 b hb
        · rw [List.mem_singleton.mp hb]; exact ha
      · simp only [wsT]
        simp
        apply encodeTuple_ne_nil
        intro hnil
        have : (us.drop (n + 1)).length = 0 := by
          rw [← List.drop_drop, ← h1]; simp [hnil]
        simp at this
        omega)
    (fun ⟨rest, ans⟩ ⟨h1, h2, h3⟩ OS oracle st st' s' hs' => by
      simp only at h1 h2 h3
      obtain ⟨u, rest', hr⟩ : ∃ u rest', rest = u :: rest' := by
        rcases hd : us.drop (us.length - 1) with _ | ⟨u, rest'⟩
        · simp at hd; omega
        · exact ⟨u, rest', h1.trans hd⟩
      subst hr
      obtain ⟨a, rfl, -⟩ := mem_support_stepT hs'
      have : rest' = [] := by
        have := congrArg List.length h1
        simp at this
        exact List.eq_nil_of_length_eq_zero (by omega)
      simp only [wsT, this]
      simp
      rfl)
  have e : (us.length - 1 + 1) * (roundT M L + 1) = loopT us.length M L := by
    simp only [loopT]; congr 1; omega
  rw [e] at h
  refine h.congr fun _ _ _ => ?_
  rw [iterate_stepT op L us [] hus]
  simp

end Loop

/-- The answers of the queries of a list: one per word, each at most `L` bits. -/
theorem mem_support_mapM_take {O : Type} {σ : Type}
    {oracle : O × List Bool → StateT σ PMF (List Bool)} (op : O) (L : ℕ) :
    ∀ (us bs : List (List Bool)) (st st' : σ),
      (bs, st') ∈ (ProbOracleComp.runWith oracle
        (us.mapM fun u => List.take L <$> ProbOracleComp.query (op, u)) st).support →
      bs.length = us.length ∧ ∀ b ∈ bs, b.length ≤ L
  | [], bs, st, st', h => by
    simp only [List.mapM_nil, ProbOracleComp.runWith_pure, PMF.support_pure,
      Set.mem_singleton_iff, Prod.mk.injEq] at h
    simp [h.1]
  | u :: us, bs, st, st', h => by
    rw [List.mapM_cons, ProbOracleComp.runWith_bind, PMF.mem_support_bind_iff] at h
    obtain ⟨⟨a, sa⟩, ha, h⟩ := h
    rw [ProbOracleComp.runWith_bind, PMF.mem_support_bind_iff] at h
    obtain ⟨⟨as, sas⟩, has, h⟩ := h
    simp only [ProbOracleComp.runWith_pure, PMF.support_pure, Set.mem_singleton_iff,
      Prod.mk.injEq] at h
    obtain ⟨rfl, -⟩ := h
    obtain ⟨h1, h2⟩ := mem_support_mapM_take op L us as sa sas has
    rw [ProbOracleComp.runWith_map, PMF.support_map] at ha
    obtain ⟨⟨c, sc⟩, -, hc⟩ := ha
    simp only [Prod.map, Prod.mk.injEq, id] at hc
    refine ⟨by simp [h1], ?_⟩
    intro b hb
    rcases List.mem_cons.mp hb with rfl | hb
    · rw [← hc.1]; exact List.length_take_le _ _
    · exact h2 b hb

end SigabaNeo.Tape.TagLoop
