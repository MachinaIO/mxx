import MxxStd.Foundations.MerklePuzzle.AliceOne
import MxxStd.Foundations.MerklePuzzle.BobMatch
import MxxStd.Machines.Prog.FrameWork

/-!
# The machine of Bob in the Merkle-puzzle protocol

From `N₀` on, Bob's machine (`28` tapes) runs five phases:

1. load the input `encodeTuple [pw κ, msg₁ a]` onto tape `0`;
2. sample his points and query their tags: Alice₁'s phases (`prepX`, the tag loop of
   `SigabaNeoStd.Machines.TagLoop`) on `24` tapes, embedded by `eB` (`0 ↦ 3`, `19 ↦ 2`);
3. clear the template tape `25`, which leaves `bobStore a b ys`;
4. Bob's matching phase `Prog.pairP` (`SigabaNeoStd.Foundations.MerklePuzzle.BobMatch`);
5. emit tape `1`.

Below `N₀` it writes `encodeTuple [[], []]` (Alice₁'s trivial machine).

## Main results

* `bobMachine_realizes`: the Bob conjunct of `MachineSpec.HasLaws`.
* `bob_tightCost`: the cost is `Θ̃(κ⁴)` (`TightCost` at degree `4`) when each query costs at most
  `κ` plus its length.
-/

namespace SigabaNeo.MerklePuzzle.MachineSpec

open Cslib SigabaNeo SigabaNeo.Foundations SigabaNeo.Tape SigabaNeo.Encode Filter Turing

/-! ### The embedding of Alice₁'s phases -/

/-- The tapes of Alice₁'s phases among Bob's: `0 ↦ 3` (points), `19 ↦ 2` (tags), the others on
`4, …, 25`. -/
def eBf : Fin 24 → Fin 28 :=
  ![3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 2, 22, 23, 24, 25]

def eB : Fin 24 ↪ Fin 28 := ⟨eBf, by decide⟩

/-- A preimage of every tape other than `0, 1, 26, 27`. -/
def gB : Fin 28 → Fin 24 :=
  ![0, 0, 19, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 21, 22, 23, 0, 0]

theorem eB_cover : ∀ l : Fin 28, l = 0 ∨ l = 1 ∨ l = 26 ∨ l = 27 ∨ eB (gB l) = l := by decide

theorem eB_ne_zero : ∀ j : Fin 24, eB j ≠ 0 := by decide

/-- The store after the embedded phases. -/
theorem extStore_eq (x P0 : List Bool) (L : ℕ) (bs : List (List Bool)) :
    (fun l => (MultiTapeTM.partialInv eB l).elim (inputStore (0 : Fin 28) x l)
      (TagLoop.wsT P0 L ([], bs))) =
      Function.update (Prog.pairStore x (encodeTuple bs) P0) 25 (List.replicate L false) := by
  funext l
  by_cases h : l ∈ Set.range eB
  · obtain ⟨j, rfl⟩ := h
    rw [MultiTapeTM.partialInv_embed]
    simp only [Option.elim_some]
    fin_cases j <;> simp (config := {decide := true}) [TagLoop.wsT, Prog.pairStore, Function.update_apply]
  · rw [MultiTapeTM.partialInv_eq_none _ h]
    simp only [Option.elim_none]
    rcases eB_cover l with rfl | rfl | rfl | rfl | hl
    · simp [inputStore, Prog.pairStore, Function.update_apply]
    · simp [inputStore, Prog.pairStore, Function.update_apply]
    · simp [inputStore, Prog.pairStore, Function.update_apply]
    · simp [inputStore, Prog.pairStore, Function.update_apply]
    · exact absurd ⟨_, hl⟩ h

/-! ### Phase 1: load the input -/

/-- **Phase 1**: copy the first `n + 1` input bits onto tape `0`. -/
noncomputable def loadM (n : ℕ) : MultiTapePTM 28 Bool (Option (Fin (n + 2))) (Fin 2) :=
  MultiTapePTM.ofDeterministic (loadBTM (0 : Fin 28) n)

theorem loadM_runsWords (x : List Bool) (n : ℕ) :
    (loadM n).RunsWords x (fun _ => []) [] (2 * (n + 1) + 2) (pure ())
      (fun _ => inputStore 0 (x.take (n + 1))) (fun _ => []) := by
  have h := (runsWords_of_runFrom (Operation := Fin 2)
    (loadBTM_runFrom (0 : Fin 28) n x (fun _ => []) rfl [])).mono (time' := 2 * (n + 1) + 2)
    (by have := min_le_right x.length (n + 1); omega)
  have h' := h.congr
    (program' := (fun _ => inputStore 0 (x.take (n + 1))) <$> (pure () : Prog2 Unit))
    fun _ _ _ => by simp [inputStore]
  exact TagLoop.runsWords_of_map_inv _ h'

/-! ### Phase 2: Bob's points and tags (Alice₁'s phases) -/

/-- Sample the points and query their tags, on `24` tapes. -/
noncomputable def phase24 (κ : ℕ) :=
  (liftClosed (O := Fin 2) (XProg.compile (prepX κ))).seq
    (MultiTapePTM.repeatUntilBlank 18 (TagLoop.roundM (0 : Fin 2)))

/-- The program of phase 2. -/
noncomputable def progB (κ : ℕ) : Prog2 (Points κ × (Fin κ → List Bool)) :=
  ProbOracleComp.sample (samplePoints κ) >>= fun ys => (fun b => (ys, b)) <$> tags ys

theorem phaseTags_runsWords' (κ : ℕ) (hκ : 1 ≤ κ) (ys : Points κ) (x out₀ : List Bool) :
    (MultiTapePTM.repeatUntilBlank 18 (TagLoop.roundM (0 : Fin 2))).RunsWords x
      (TagLoop.wsT (state ys) (tagL κ) (ptWords ys, [])) out₀ (TagLoop.loopT κ (capM κ) (tagL κ))
      (tags ys) (fun b => TagLoop.wsT (state ys) (tagL κ) ([], List.ofFn b)) (fun _ => []) := by
  have h := phaseTags_runsWords κ hκ ys x out₀
  rw [mapM_ptWords, Functor.map_map] at h
  exact TagLoop.runsWords_of_map_inv (fun b => (([] : List (List Bool)), List.ofFn b)) h

theorem phase24_runsWords (κ : ℕ) (hκ : 1 ≤ κ) (x out₀ : List Bool) :
    (phase24 κ).RunsWords x (fun _ => []) out₀ (prepT κ + TagLoop.loopT κ (capM κ) (tagL κ))
      (progB κ) (fun p => TagLoop.wsT (state p.1) (tagL κ) ([], List.ofFn p.2))
      (fun _ => [] ++ []) := by
  unfold phase24 progB
  exact MultiTapePTM.RunsWords.seq_bind
    (ws₁ := fun ys => TagLoop.wsT (state ys) (tagL κ) (ptWords ys, [])) (emit₁ := fun _ => [])
    (prog₂ := fun ys => tags ys)
    (ws₂ := fun ys b => TagLoop.wsT (state ys) (tagL κ) ([], List.ofFn b))
    (emit₂ := fun _ _ => [])
    (fun xs ys h => state_injective κ (by
      have := congrFun (congrArg Prod.fst h) 0
      simpa [TagLoop.wsT] using this))
    (phasePoints_runsWords κ x out₀) (fun ys _ _ _ _ _ => phaseTags_runsWords' κ hκ ys x _)

/-- The store after phase 2. -/
def midStore {κ : ℕ} (x : List Bool) (p : Points κ × (Fin κ → List Bool)) : Store 28 :=
  Function.update (Prog.pairStore x (msg₁ p.2) (state p.1)) 25 (List.replicate (tagL κ) false)

theorem phase2_runsWords (κ : ℕ) (hκ : 1 ≤ κ) (x w out₀ : List Bool) :
    ((phase24 κ).extendTapes eB).RunsWords x (inputStore 0 w) out₀
      (prepT κ + TagLoop.loopT κ (capM κ) (tagL κ)) (progB κ) (midStore w) (fun _ => [] ++ []) := by
  have hb : (fun j => inputStore (0 : Fin 28) w (eB j)) = fun _ => [] := by
    funext j
    simp [inputStore, Function.update_apply, eB_ne_zero j]
  have h := phase24_runsWords κ hκ x out₀
  rw [← hb] at h
  have h' := MultiTapePTM.RunsWords.extendTapes eB h
  have e : midStore (κ := κ) w = fun p l => (MultiTapeTM.partialInv eB l).elim
      (inputStore 0 w l) (TagLoop.wsT (state p.1) (tagL κ) ([], List.ofFn p.2)) :=
    funext fun p => (extStore_eq w (state p.1) (tagL κ) (List.ofFn p.2)).symm
  rw [e]
  exact h'

/-! ### Phases 3 to 5: clear the template, match, emit -/

/-- **Phase 3**: clear the template tape `25`. -/
def clearX : XProg 28 := .prog (.prim (.clear 25))

theorem clearM_runsWords (x out₀ : List Bool) (S : Store 28) (M : ℕ)
    (hM : ∀ i, (S i).length ≤ M) :
    (liftClosed (O := Fin 2) (XProg.compile clearX)).RunsWords x S out₀ (2 * (M + 1) + 3)
      (pure ()) (fun _ => Function.update S 25 []) (fun _ => []) := by
  have h := TagLoop.runsWords_closed (O := Fin 2) (p := clearX) (s := S)
    (s' := Function.update S 25 []) trivial (XProg.law_prim _ S) x out₀
  have hT := ((XProg.VB.clear (25 : Fin 28) (a := fun i => (S i).length) hM)
    (fun i => (S i).length) (fun _ => le_rfl)).1
  have h' := (h.mono hT).congr
    (program' := (fun _ => Function.update S 25 []) <$> (pure () : Prog2 Unit))
    fun _ _ _ => by simp
  exact TagLoop.runsWords_of_map_inv _ h'

/-- **Phase 4**: Bob's matching phase. -/
noncomputable def pairM : MultiTapePTM 28 Bool Prog.pairP.State (Fin 2) :=
  liftClosed (O := Fin 2) (Prog.compile Prog.pairP)

/-- A closed phase realizing a point mass, in the `pure ()` form. -/
theorem runsWords_pureForm {k : ℕ} {S : Type} {m : MultiTapePTM k Bool S Empty} {x : List Bool}
    {s s' : Store k} {out₀ : List Bool} {t : ℕ}
    (h : m.RunsWords x s out₀ t (ProbOracleComp.sample (pure s')) id (fun _ => [])) :
    (liftClosed (O := Fin 2) m).RunsWords x s out₀ t (pure ()) (fun _ => s') (fun _ => []) := by
  have h' := (RunsWords.ofClosed (O := Fin 2) h).congr
    (program' := (fun _ => s') <$> (pure () : Prog2 Unit)) fun _ _ _ => by simp
  exact TagLoop.runsWords_of_map_inv _ h'

theorem pairM_runsWords (x : List Bool) (S : Store 28) (M : ℕ) (hM : maxLen S ≤ M)
    (out₀ : List Bool) :
    pairM.RunsWords x S out₀ (600000 * (M + 1) ^ 4) (pure ())
      (fun _ => Prog.run Prog.pairP S) (fun _ => []) :=
  runsWords_pureForm (Prog.compile_pairP_runsWords x S M hM out₀)

/-- The words written by `pairP` are at most `288 M + 116` long. -/
theorem length_run_pairP_le (S : Store 28) (M : ℕ) (hM : maxLen S ≤ M) (i : Fin 28) :
    (Prog.run Prog.pairP S i).length ≤ 288 * M + 116 := by
  have h := Prog.lenBoundT_spec Prog.pairP (fun _ => M) S ((fits_const_iff S M).mpr hM)
    (Prog.run Prog.pairP S)
    (by rw [Prog.law_eq_run_of_coinFree _ Prog.pairP_coinFree]; simp) i
  exact h.trans ((Prog.ubp_pairP M (fun _ => M) (fun _ => le_rfl)).2 i)

/-- **Phase 5**: emit tape `1`. -/
noncomputable def emitB : MultiTapePTM 28 Bool Bool (Fin 2) :=
  liftClosed (MultiTapePTM.ofDeterministic (emitTM (1 : Fin 28)) : MultiTapePTM 28 Bool Bool Empty)

theorem emitB_runsWords (x : List Bool) (s : Store 28) (out₀ : List Bool) :
    emitB.RunsWords x s out₀ (2 * (s 1).length + 2) (pure ()) (fun _ => s) (fun _ => s 1) := by
  have h := runsWords_of_runFrom_emit (tm := emitTM (1 : Fin 28)) (e := fun s => s 1)
    (emitTM_runFrom (1 : Fin 28) x s out₀)
  have h' := RunsWords.ofClosed (O := Fin 2) (h.congr (program' := ProbOracleComp.sample (pure s))
    fun _ _ _ => by simp)
  have h'' := h'.congr (program' := (fun _ => s) <$> (pure () : Prog2 Unit))
    fun _ _ _ => by simp
  exact TagLoop.runsWords_of_map_inv _ h''

/-- Phases 3 to 5. -/
noncomputable def finM := (liftClosed (O := Fin 2) (XProg.compile clearX)).seq (pairM.seq emitB)

/-- The bound on the words of Bob's matching store. -/
def bobMB (κ : ℕ) : ℕ :=
  2 * κ + 2 * (κ * (2 * quadraticTagLen κ + 1)) + 2 + κ * (2 * (2 * Nat.size κ) + 1)

theorem pairStore_update_25 (x tB tY : List Bool) :
    Function.update (Prog.pairStore x tB tY) 25 [] = Prog.pairStore x tB tY := by
  funext l
  by_cases h : l = 25
  · subst h; simp [Prog.pairStore, Function.update_apply]
  · simp [Function.update_apply, h]

/-- The time of phases 3 to 5. -/
def finT (κ : ℕ) : ℕ :=
  2 * (bobMB κ + 1 + tagL κ + 1) + 3 +
    (600000 * (bobMB κ + 1 + 1) ^ 4 + (2 * (288 * (bobMB κ + 1) + 116) + 2))

theorem maxLen_pairStore_le {κ : ℕ} (w : List Bool) (hw : w.length ≤ bobMB κ + 1)
    (p : Points κ × (Fin κ → List Bool)) (hb : ∀ i, (p.2 i).length ≤ quadraticTagLen κ) :
    maxLen (Prog.pairStore w (msg₁ p.2) (state p.1)) ≤ bobMB κ + 1 := by
  have hB : (msg₁ p.2).length ≤ κ * (2 * quadraticTagLen κ + 1) := by
    simpa [msg₁] using length_encodeTuple_le_of_forall _ (List.ofFn p.2)
      (fun u hu => by obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hu; exact hb i)
  have hY := length_state_le p.1
  refine maxLen_update_le _ _ _ (maxLen_update_le _ _ _ (maxLen_update_le _ _ _ ?_ hw) ?_) ?_
  · simp [maxLen]
  · simp only [bobMB]; omega
  · simp only [bobMB]; omega

theorem finM_runsWords (κ : ℕ) (x w : List Bool) (hw : w.length ≤ bobMB κ + 1)
    (p : Points κ × (Fin κ → List Bool)) (hb : ∀ i, (p.2 i).length ≤ quadraticTagLen κ)
    (out₀ : List Bool) :
    finM.RunsWords x (midStore w p) out₀ (finT κ)
      (pure ()) (fun _ => Prog.run Prog.pairP (Prog.pairStore w (msg₁ p.2) (state p.1)))
      (fun _ => [] ++ ([] ++ Prog.run Prog.pairP (Prog.pairStore w (msg₁ p.2) (state p.1)) 1)) := by
  have hM := maxLen_pairStore_le w hw p hb
  have hS : ∀ i, (midStore w p i).length ≤ bobMB κ + 1 + tagL κ := by
    intro i
    simp only [midStore, Function.update_apply]
    split_ifs
    · simp
    · have := length_le_maxLen (Prog.pairStore w (msg₁ p.2) (state p.1)) i
      omega
  have h3 := clearM_runsWords x out₀ _ _ hS
  have e3 : Function.update (midStore w p) 25 [] = Prog.pairStore w (msg₁ p.2) (state p.1) := by
    rw [midStore, Function.update_idem, pairStore_update_25]
  rw [e3] at h3
  have h4 := pairM_runsWords x _ _ hM (out₀ ++ [])
  have h5 := (emitB_runsWords x (Prog.run Prog.pairP (Prog.pairStore w (msg₁ p.2) (state p.1)))
    (out₀ ++ [] ++ [])).mono (time' := 2 * (288 * (bobMB κ + 1) + 116) + 2)
    (by have := length_run_pairP_le _ _ hM 1; omega)
  exact MultiTapePTM.RunsWords.seq_pure_left h3 (MultiTapePTM.RunsWords.seq_pure_left h4 h5)

/-! ### The main machine of Bob -/

/-- The five phases. -/
noncomputable def bobMainM (κ : ℕ) :=
  (loadM (bobMB κ)).seq (((phase24 κ).extendTapes eB).seq finM)

/-- The running time of the five phases. -/
def bobT (κ : ℕ) : ℕ :=
  (2 * (bobMB κ + 1) + 2) + ((prepT κ + TagLoop.loopT κ (capM κ) (tagL κ)) + finT κ)

theorem length_bobInput_le (κ : ℕ) (a : Fin κ → List Bool)
    (ha : ∀ i, (a i).length ≤ quadraticTagLen κ) :
    (encodeTuple [pw κ, msg₁ a]).length ≤ bobMB κ := by
  have hA : (msg₁ a).length ≤ κ * (2 * quadraticTagLen κ + 1) := by
    simpa [msg₁] using length_encodeTuple_le_of_forall (quadraticTagLen κ) (List.ofFn a)
      (fun u hu => by obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hu; exact ha i)
  have hx : (encodeTuple [pw κ, msg₁ a]).length = 2 * κ + 1 + (2 * (msg₁ a).length + 1) := by
    simp [pw, encodeTuple]
  rw [hx]
  simp only [bobMB]
  omega

theorem midStore_injective {κ : ℕ} (x : List Bool) :
    Function.Injective (fun p : Points κ × (Fin κ → List Bool) =>
      (midStore x p, ([] : List Bool) ++ [])) := by
  intro p q h
  have h3 := congrFun (congrArg Prod.fst h) 3
  have h2 := congrFun (congrArg Prod.fst h) 2
  simp [midStore, Prog.pairStore, Function.update_apply] at h3 h2
  have e1 := state_injective κ h3
  have e2 : p.2 = q.2 := List.ofFn_injective (encodeTuple_injective h2)
  exact Prod.ext e1 e2

theorem mem_support_progB {κ : ℕ} {σ : Type} (oracle : Fin 2 × List Bool → StateT σ PMF (List Bool))
    (p : Points κ × (Fin κ → List Bool)) (st st' : σ)
    (hp : (p, st') ∈ (ProbOracleComp.runWith oracle (progB κ) st).support) :
    ∀ i, (p.2 i).length ≤ quadraticTagLen κ := by
  rw [progB, ProbOracleComp.runWith_bind, PMF.mem_support_bind_iff] at hp
  obtain ⟨⟨ys, s₁⟩, -, hp⟩ := hp
  rw [ProbOracleComp.runWith_map, PMF.support_map] at hp
  obtain ⟨⟨b, s₂⟩, hb, he⟩ := hp
  simp only [Prod.map, Prod.mk.injEq, id] at he
  obtain ⟨rfl, -⟩ := he
  exact run_tags_short oracle ys s₁ (b, s₂) hb

/-- The input word Bob's main machine works on (at most `bobMB κ + 1` bits). -/
def inB (κ : ℕ) (x : List Bool) : List Bool := x.take (bobMB κ + 1)

/-- **The run of Bob's main machine** on any input. -/
theorem bobMainM_runsWords (κ : ℕ) (hκ : 1 ≤ κ) (x : List Bool) :
    (bobMainM κ).RunsWords x (fun _ => []) [] (bobT κ)
      (progB κ >>= fun p => (fun u => (p, u)) <$> (pure () : Prog2 Unit))
      (fun q => Prog.run Prog.pairP (Prog.pairStore (inB κ x) (msg₁ q.1.2) (state q.1.1)))
      (fun q => [] ++ (([] ++ []) ++ ([] ++ ([] ++
        Prog.run Prog.pairP (Prog.pairStore (inB κ x) (msg₁ q.1.2) (state q.1.1)) 1)))) := by
  have hw : (inB κ x).length ≤ bobMB κ + 1 := by simp [inB]
  have h1 := loadM_runsWords x (bobMB κ)
  have h2 := phase2_runsWords κ hκ x (inB κ x) ([] ++ [])
  have h23 := MultiTapePTM.RunsWords.seq_bind
    (ws₁ := midStore (inB κ x)) (emit₁ := fun _ => [] ++ [])
    (prog₂ := fun _ => (pure () : Prog2 Unit))
    (ws₂ := fun p _ => Prog.run Prog.pairP (Prog.pairStore (inB κ x) (msg₁ p.2) (state p.1)))
    (emit₂ := fun p _ => [] ++ ([] ++
      Prog.run Prog.pairP (Prog.pairStore (inB κ x) (msg₁ p.2) (state p.1)) 1))
    (t₂ := finT κ)
    (midStore_injective _) h2 (fun p _ oracle st st' hp =>
      finM_runsWords κ x (inB κ x) hw p (mem_support_progB oracle p st st' hp) _)
  exact MultiTapePTM.RunsWords.seq_pure_left h1 h23

/-! ### The machine of Bob -/

/-- The clock is the sum of the phase bounds. -/
def clockB (κ : ℕ) : ℕ := bobT κ

/-- The main machine of Bob (used from `N₀` on). -/
noncomputable def bobMainMachine (κ : ℕ) : Machine 2 := ofPTMFin (bobMainM κ) (clockB κ)

/-- The clock of Bob's trivial machine (inputs at most `2 κ + 2` long). -/
def trivBobT (κ : ℕ) : ℕ :=
  XProg.totalTimeT (.prog (Prog.putW 1 trivWord)) (0 : Fin 2) 1 (2 * κ + 2)

/-- The machine of Bob below `N₀`: write `encodeTuple [[], []]`. -/
noncomputable def trivBob (κ : ℕ) : Machine 2 :=
  (FramedKit.machineC (.prog (Prog.putW 1 trivWord)) (0 : Fin 2) 1 (trivBobT κ)).liftOps 2

/-- **The machine of Bob.** -/
noncomputable def bobMachine (κ : ℕ) : Machine 2 :=
  if κ < N₀ then trivBob κ else bobMainMachine κ

theorem trivBob_realizes (κ : ℕ) (hκ : κ < N₀) (a : Fin κ → List Bool) :
    Realizes (trivBob κ) (encodeTuple [pw κ, if κ < N₀ then [] else msg₁ a]) (bob κ a) := by
  intro σ oracle s
  have hlen : (encodeTuple [pw κ, []]).length ≤ 2 * κ + 2 := by
    simp [pw, encodeTuple]
  rw [if_pos hκ, trivBob, Machine.runWith_liftOps, FramedKit.run_machineC _
    (show XProg.WF (.prog (Prog.putW (1 : Fin 2) trivWord)) from Prog.wf_putW _ _) 0 1
    (T := trivBobT κ) le_rfl _ hlen, XProg.law_prog,
    Prog.law_eq_run_of_coinFree _ (Prog.coinFree_putW _ _),
    PMF.pure_map, Prog.run_putW, PMF.pure_map, bob, if_pos hκ, ProbOracleComp.runWith_pure]
  simp [trivWord]

theorem bobMainMachine_realizes (κ : ℕ) (hκ : ¬ κ < N₀) (a : Fin κ → List Bool)
    (ha : ∀ i, (a i).length ≤ quadraticTagLen κ) :
    Realizes (bobMainMachine κ) (encodeTuple [pw κ, if κ < N₀ then [] else msg₁ a]) (bob κ a) := by
  intro σ oracle s
  have h1 : 1 ≤ κ := by simp only [N₀] at hκ; omega
  have h := bobMainM_runsWords κ h1 (encodeTuple [pw κ, msg₁ a])
  have hin : inB κ (encodeTuple [pw κ, msg₁ a]) = encodeTuple [pw κ, msg₁ a] :=
    List.take_of_length_le (by have := length_bobInput_le κ a ha; omega)
  have hst : ∀ b ys, Prog.pairStore (encodeTuple [pw κ, msg₁ a]) (msg₁ b) (state ys) =
      bobStore a b ys := fun _ _ => rfl
  simp only [hin, hst] at h
  rw [if_neg hκ, bobMainMachine, ofPTMFin_runWith h (by simp [clockB]) oracle s, bob, if_neg hκ]
  rw [show (fun r : ((Points κ × (Fin κ → List Bool)) × Unit) × σ =>
      ([] ++ (([] ++ []) ++ ([] ++ ([] ++ Prog.run Prog.pairP (bobStore a r.1.1.2 r.1.1.1) 1))),
        r.2)) =
      Prod.map (fun q : (Points κ × (Fin κ → List Bool)) × Unit =>
        [] ++ (([] ++ []) ++ ([] ++ ([] ++ Prog.run Prog.pairP (bobStore a q.1.2 q.1.1) 1)))) id
      from rfl, ← ProbOracleComp.runWith_map]
  congr 1
  simp only [progB, map_bind, Functor.map_map, map_pure, List.nil_append,
    run_bobMatch (by omega : 0 < κ), bind_pure_comp]
  simp [map_bind, bind_assoc, bind_map_left]

/-- **The law of Bob** (the Bob conjunct of `MachineSpec.HasLaws`). -/
theorem bobMachine_realizes (κ : ℕ) (a : Fin κ → List Bool)
    (ha : ∀ i, (a i).length ≤ quadraticTagLen κ) :
    Realizes (bobMachine κ) (encodeTuple [pw κ, if κ < N₀ then [] else msg₁ a]) (bob κ a) := by
  unfold bobMachine
  by_cases hκ : κ < N₀
  · rw [show (if κ < N₀ then trivBob κ else bobMainMachine κ) = trivBob κ from if_pos hκ]
    exact trivBob_realizes κ hκ a
  · rw [show (if κ < N₀ then trivBob κ else bobMainMachine κ) = bobMainMachine κ from if_neg hκ]
    exact bobMainMachine_realizes κ hκ a ha

/-! ### The cost -/

section Cost

theorem isCostBounded_tags (κ : ℕ) (c : Fin 2 × List Bool → ℕ)
    (hc : ∀ q, c q ≤ κ + q.2.length) (ys : Points κ) :
    OracleComp.IsCostBounded (Sum.elim (fun _ => 0) c) (tags ys) (κ * (κ + width κ)) := by
  refine (OracleComp.isCostBounded_map_iff List.ofFn _ _).1 ?_
  rw [← mapM_ptWords]
  refine OracleComp.IsCostBounded.mono (isCostBounded_mapM (n := κ + width κ) fun u hu => ?_)
    (by rw [show (ptWords ys).length = κ from List.length_ofFn])
  refine (OracleComp.isCostBounded_map_iff _ _ _).2
    (OracleComp.IsCostBounded.mono (ProbOracleComp.isCostBounded_query c ((0 : Fin 2), u)) ?_)
  refine (hc _).trans ?_
  obtain ⟨i, rfl⟩ := List.mem_ofFn.1 hu
  have := length_encodePoint_le_width (ys i)
  simp only
  omega

theorem isCostBounded_bobProg (κ : ℕ) (c : Fin 2 × List Bool → ℕ)
    (hc : ∀ q, c q ≤ κ + q.2.length) :
    OracleComp.IsCostBounded (Sum.elim (fun _ => 0) c)
      (progB κ >>= fun p => (fun u => (p, u)) <$> (pure () : Prog2 Unit)) (κ * (κ + width κ)) := by
  refine OracleComp.IsCostBounded.mono (n := (0 + κ * (κ + width κ)) + 0)
    ((((ProbOracleComp.isCostBounded_sample c (samplePoints κ)).bind fun ys =>
      (OracleComp.isCostBounded_map_iff _ _ _).2 (isCostBounded_tags κ c hc ys))).bind fun p =>
        (OracleComp.isCostBounded_map_iff _ _ _).2 (OracleComp.IsCostBounded.pure () 0))
    (by simp)

/-- The tag loop (independent of `κ`). -/
noncomputable def loopM := MultiTapePTM.repeatUntilBlank 18 (TagLoop.roundM (0 : Fin 2))

theorem states_bobMainMachine (κ : ℕ) :
    (bobMainMachine κ).states =
      (bobMB κ + 3) + (((prepX κ).size + stateCard loopM) + stateCard finM) := by
  show @Fintype.card _ (Fintype.ofFinite _) = _
  rw [Fintype.card_eq_nat_card, Nat.card_sum, Nat.card_sum, Nat.card_sum,
    Nat.card_eq_fintype_card (α := (prepX κ).State), XProg.card_state,
    Nat.card_eq_fintype_card (α := Option (Fin (bobMB κ + 2))), Fintype.card_option,
    Fintype.card_fin]
  rfl

theorem trivBob_costWith (κ : ℕ) (c : Fin 2 × List Bool → ℕ) :
    (trivBob κ).costWith c = trivBobT κ + descTriv := by
  rw [trivBob, Machine.costWith_liftOps]
  rfl

/-- A bound on the clocks of Bob's trivial machine below `N₀`. -/
def trivBB : ℕ := (Finset.range N₀).sup trivBobT

/-- The description length of Bob's main machine. -/
noncomputable def descB (κ : ℕ) : ℕ := (bobMainMachine κ).descLen

theorem bobMainMachine_costWith_le (κ : ℕ) (hκ : 1 ≤ κ) (c : Fin 2 × List Bool → ℕ)
    (hc : ∀ q, c q ≤ κ + q.2.length) :
    (bobMainMachine κ).costWith c ≤ clockB κ + descB κ + κ * (κ + width κ) := by
  have h := ofPTMFin_oracleCost_le (m := bobMainM κ) (T := clockB κ) c (κ * (κ + width κ))
    fun x => ⟨_, _, _, _, _, bobMainM_runsWords κ hκ x, by simp [clockB],
      isCostBounded_bobProg κ c hc⟩
  show clockB κ + descB κ + (bobMainMachine κ).oracleCost c ≤ _
  exact Nat.add_le_add_left h _

theorem bobMB_le (κ : ℕ) : bobMB κ + 2 ≤ 50 * ((κ + 1) * (Nat.size κ + 1)) := by
  have hL := tagL_le κ
  simp only [tagL] at hL
  simp only [bobMB]
  nlinarith

theorem descB_le : ∃ K, ∀ κ, descB κ ≤ K * ((κ + 1) * (Nat.size κ + 1)) ^ 4 := by
  have hR := states_bobMainMachine
  set R := stateCard loopM + stateCard finM
  refine ⟨6 * 3 ^ 28 * 3 ^ 2 * (6300 + R) ^ 2, fun κ => ?_⟩
  have hz := size_prepX_le κ
  have hm := bobMB_le κ
  have hsz : Nat.size (bobMainMachine κ).states ≤ (bobMainMachine κ).states :=
    Nat.size_le.2 (Nat.lt_two_pow_self)
  have h2 : Nat.size 2 = 2 := by decide
  have hP : 1 ≤ (κ + 1) * (Nat.size κ + 1) := Nat.one_le_iff_ne_zero.2 (by positivity)
  generalize (κ + 1) * (Nat.size κ + 1) = P at hz hm hP ⊢
  have hRP : R ≤ R * P := Nat.le_mul_of_pos_right _ hP
  have hst0 : (bobMainMachine κ).states ≤ 6051 * P + R * P + 1 := by
    rw [hR κ]
    simp only [R] at hRP ⊢
    omega
  have hst : (bobMainMachine κ).states ≤ (6300 + R) * P := by
    rw [Nat.add_mul]; omega
  have he : Machine.entryBits 28 (bobMainMachine κ).states 2 ≤ (6300 + R) * P := by
    simp only [Machine.entryBits, h2]
    rw [Nat.add_mul]; omega
  have hP4 : P ^ 2 ≤ P ^ 4 := Nat.pow_le_pow_right hP (by norm_num)
  show 6 * (bobMainMachine κ).states * 3 ^ 28 * 3 ^ 2 *
    Machine.entryBits 28 (bobMainMachine κ).states 2 ≤ _
  generalize (bobMainMachine κ).states = st at hst he
  generalize Machine.entryBits 28 st 2 = E at he
  have hm := Nat.mul_le_mul hst he
  calc 6 * st * 3 ^ 28 * 3 ^ 2 * E = 6 * 3 ^ 28 * 3 ^ 2 * (st * E) := by ring
    _ ≤ 6 * 3 ^ 28 * 3 ^ 2 * ((6300 + R) * P * ((6300 + R) * P)) := Nat.mul_le_mul_left _ hm
    _ = 6 * 3 ^ 28 * 3 ^ 2 * (6300 + R) ^ 2 * P ^ 2 := by ring
    _ ≤ 6 * 3 ^ 28 * 3 ^ 2 * (6300 + R) ^ 2 * P ^ 4 := Nat.mul_le_mul_left _ hP4

theorem bobT_le (κ : ℕ) : bobT κ ≤ 4000000000000 * ((κ + 1) * (Nat.size κ + 1)) ^ 4 := by
  have hm := bobMB_le κ
  have hmain := mainT_le κ
  have hL := tagL_le κ
  have hP : 1 ≤ (κ + 1) * (Nat.size κ + 1) := Nat.one_le_iff_ne_zero.2 (by positivity)
  have hs : Nat.size κ + 1 ≤ (κ + 1) * (Nat.size κ + 1) := Nat.le_mul_of_pos_left _ (by omega)
  have hle : prepT κ + TagLoop.loopT κ (capM κ) (tagL κ) ≤ mainT κ := by
    simp only [mainT]; omega
  simp only [bobT, finT]
  generalize (κ + 1) * (Nat.size κ + 1) = P at hm hmain hP hs ⊢
  generalize prepT κ + TagLoop.loopT κ (capM κ) (tagL κ) = A at hle
  generalize mainT κ = Mn at hle hmain
  generalize bobMB κ = B at hm
  have hL' : tagL κ ≤ 4 * P + 8 := by omega
  generalize tagL κ = L at hL'
  have h4 : (B + 1 + 1) ^ 4 ≤ (50 * P) ^ 4 := Nat.pow_le_pow_left (by omega) 4
  have e4 : (50 * P) ^ 4 = 6250000 * P ^ 4 := by ring
  have hP3 : P ^ 3 ≤ P ^ 4 := Nat.pow_le_pow_right hP (by norm_num)
  have hP1 : P ≤ P ^ 4 := by
    calc P = P ^ 1 := (pow_one P).symm
      _ ≤ P ^ 4 := Nat.pow_le_pow_right hP (by norm_num)
  have hP0 : 1 ≤ P ^ 4 := Nat.one_le_pow _ _ hP
  rw [e4] at h4
  nlinarith

/-- An upper bound on the cost of Bob at every `κ`. -/
noncomputable def costBoundB (κ : ℕ) : ℕ :=
  trivBB + descTriv + (clockB κ + descB κ + κ * (κ + width κ))

theorem bobMachine_costWith_le (κ : ℕ) (c : Fin 2 × List Bool → ℕ)
    (hc : ∀ q, c q ≤ κ + q.2.length) : (bobMachine κ).costWith c ≤ costBoundB κ := by
  unfold bobMachine costBoundB
  split_ifs with hκ
  · rw [trivBob_costWith]
    have : trivBobT κ ≤ trivBB := Finset.le_sup (f := trivBobT) (Finset.mem_range.2 hκ)
    omega
  · have := bobMainMachine_costWith_le κ (by simp only [N₀] at hκ; omega) c hc
    omega

private noncomputable def emptyReply : Fin 2 × List Bool → StateT Unit PMF (List Bool) :=
  fun _ st => PMF.pure ([],st)

private theorem empty_tags {n : ℕ} (q : Fin n → List Bool) (L : ℕ) :
    ProbOracleComp.runWith emptyReply
      (OracleComp.pi fun i => (List.take L <$>
        ProbOracleComp.query ((0 : Fin 2),q i) : Prog2 (List Bool))) () =
      PMF.pure ((fun _ : Fin n => []),()) := by
  induction n with
  | zero =>
    rw [OracleComp.pi_zero, ProbOracleComp.runWith_pure]
    congr 2
    funext i
    exact i.elim0
  | succ n ih =>
    rw [OracleComp.pi_succ, ProbOracleComp.runWith_bind, ProbOracleComp.runWith_map,
      ProbOracleComp.runWith_query, emptyReply, PMF.pure_map,
      PMF.pure_bind, ProbOracleComp.runWith_map, ih (fun i => q i.succ), PMF.pure_map]
    congr 2
    refine Prod.ext ?_ rfl
    funext i
    cases i using Fin.cases <;> simp

private theorem bobT_lower (κ : ℕ) : κ^4 ≤ clockB κ := by
  have h : κ ≤ bobMB κ + 1 + 1 := by unfold bobMB; omega
  have := Nat.pow_le_pow_left h 4
  unfold clockB bobT finT
  omega

/-- A legal transcript with no matches forces every inner and outer iteration.
The input message has one-bit tags and every query receives an empty reply. -/
theorem le_bob_execution (κ : ℕ) (hκ : N₀ ≤ κ) (c : Fin 2 × List Bool → ℕ) :
    κ ^ 4 ≤ 6 * (bobMachine κ).executionCost c := by
  let a := fun _ : Fin κ => [true]
  let b := fun _ : Fin κ => ([] : List Bool)
  let x := encodeTuple [pw κ,msg₁ a]
  have hx : x.length ≤ bobMB κ + 1 := (length_bobInput_le κ a
    (by intro i; simp [a,quadraticTagLen])).trans (Nat.le_succ _)
  have hl := Trace.Words.of_pure (loadM_runsWords x (bobMB κ))
  rw [List.take_of_length_le hx] at hl
  obtain ⟨ys,hys⟩ := (samplePoints κ).eval.support_nonempty
  have ht : ((ys,b),()) ∈ (ProbOracleComp.runWith emptyReply (progB κ) ()).support := by
    rw [progB,ProbOracleComp.runWith_sample_bind,PMF.mem_support_bind_iff]
    refine ⟨_,hys,?_⟩
    simp only [ProbOracleComp.runWith_map, tags, tag]
    rw [empty_tags (fun i => encodePoint (ys i)), PMF.pure_map]
    simp [b]
  have hp := Trace.Words.of_runs (phase2_runsWords κ (by unfold N₀ at hκ; omega) x x []) ht
  have hc := Trace.Words.of_pure (clearM_runsWords x [] (midStore x (ys,b))
    _ (length_le_maxLen _))
  rw [midStore, Function.update_idem, pairStore_update_25] at hc
  let s := Prog.pairStore x (msg₁ b) (state ys)
  have hmat := (Prog.work_path Prog.pairP Prog.pairP_wf x s).lift (Fin 2)
  have hw : Trace.Prefix (bobMainM κ) x (fun _ => []) (0+(0+(0+Prog.work 0 Prog.pairP s))) :=
    hl.continueWith (hp.continueWith (hc.continueWith (hmat.prefix.left emitB)))
  have hpath : min (clockB κ) (Prog.work 0 Prog.pairP s) ≤ (bobMainMachine κ).pathCost c := by
    simp only [zero_add] at hw
    exact hw.pathCost _ _
  have he : κ^4 ≤ 6 * Prog.work 0 Prog.pairP s := by
    unfold s x msg₁ a b state
    rw [List.ofFn_const, List.ofFn_const]
    exact Prog.pair_work κ (pw κ) List.length_replicate _
  have htime := bobT_lower κ
  unfold bobMachine
  rw [ite_eq_right (by omega), Machine.executionCost]
  omega

theorem costBoundB_le : ∃ K D, ∀ κ, costBoundB κ ≤
    K * ((κ + 1) * (Nat.size κ + 1) * ((κ + 1) * (Nat.size κ + 1)) *
      ((κ + 1) * (Nat.size κ + 1)) * ((κ + 1) * (Nat.size κ + 1))) + D := by
  obtain ⟨KD, hKD⟩ := descB_le
  refine ⟨4000000000004 + KD, trivBB + descTriv, fun κ => ?_⟩
  have h1 := bobT_le κ
  have h2 := hKD κ
  have hw := width_le κ
  have hP : 1 ≤ (κ + 1) * (Nat.size κ + 1) := Nat.one_le_iff_ne_zero.2 (by positivity)
  have hk : κ + 1 ≤ (κ + 1) * (Nat.size κ + 1) := Nat.le_mul_of_pos_right _ (by omega)
  have hs : Nat.size κ + 1 ≤ (κ + 1) * (Nat.size κ + 1) := Nat.le_mul_of_pos_left _ (by omega)
  unfold costBoundB clockB
  generalize (κ + 1) * (Nat.size κ + 1) = P at h1 h2 hP hk hs ⊢
  have e : P * P * P * P = P ^ 4 := by ring
  rw [e]
  have h3 : κ ^ 4 ≤ P ^ 4 := Nat.pow_le_pow_left (by omega) 4
  have h4 : κ * (κ + width κ) ≤ 3 * P ^ 4 := by
    have : κ + width κ ≤ 3 * P := by omega
    have h5 : κ * (κ + width κ) ≤ P * (3 * P) := Nat.mul_le_mul (by omega) this
    have h6 : P ^ 2 ≤ P ^ 4 := Nat.pow_le_pow_right hP (by norm_num)
    nlinarith
  nlinarith

theorem leadingDegree_costBoundB : LeadingDegree costBoundB 4 := by
  obtain ⟨K, D, hKD⟩ := costBoundB_le
  have hid : LeadingDegree (fun κ => κ + 1) 1 :=
    LeadingDegree.of_polyCost ⟨1, fun n => by simp⟩
  have hsz : LeadingDegree (fun κ => Nat.size κ + 1) 0 :=
    (LeadingDegree.size.add (LeadingDegree.of_polyCost (PolyCost.const 1))).mono fun _ => le_rfl
  have hb : LeadingDegree (fun κ => (κ + 1) * (Nat.size κ + 1)) (1 + 0) := hid.mul hsz
  have hb4 : LeadingDegree (fun κ => (κ + 1) * (Nat.size κ + 1) *
      ((κ + 1) * (Nat.size κ + 1)) * ((κ + 1) * (Nat.size κ + 1)) *
      ((κ + 1) * (Nat.size κ + 1))) (1 + 0 + (1 + 0) + (1 + 0) + (1 + 0)) :=
    ((hb.mul hb).mul hb).mul hb
  have hc : LeadingDegree (fun _ => K) 0 := LeadingDegree.of_polyCost (PolyCost.const _)
  have hd : LeadingDegree (fun _ => D) 0 := LeadingDegree.of_polyCost (PolyCost.const _)
  have h := (hc.mul hb4).add hd
  have e : max (0 + (1 + 0 + (1 + 0) + (1 + 0) + (1 + 0))) 0 = 4 := rfl
  rw [e] at h
  exact h.mono hKD

/-- **Bob costs `Θ̃(κ⁴)`** when each query costs at most `κ` plus its length (as `O.queryCost`
does). -/
theorem bob_tightCost (c : ℕ → Fin 2 × List Bool → ℕ) (hc : ∀ κ q, c κ q ≤ κ + q.2.length) :
    TightCost (fun κ => (bobMachine κ).executionCost (c κ)) (.polynomial 4 (by norm_num)) := by
  refine TightCost.of_polynomial (a := 4) (by norm_num) ?_ 6 ?_
  · exact_mod_cast (leadingDegree_costBoundB.mono fun κ =>
      ((bobMachine κ).executionCost_le_costWith (c κ)).trans
        (bobMachine_costWith_le κ (c κ) (hc κ))).costLe (by norm_num)
  · refine Filter.eventually_atTop.2 ⟨N₀, fun κ hκ => ?_⟩
    have h := le_bob_execution κ hκ (c κ)
    norm_num only [Rat.cast_ofNat]
    exact_mod_cast h

end Cost

end SigabaNeo.MerklePuzzle.MachineSpec
