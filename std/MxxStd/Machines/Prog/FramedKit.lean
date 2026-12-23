import MxxStd.Machines.Prog.FrameIO
import MxxStd.Machines.Prog.XFlat
import MxxStd.Machines.Prog.DetX
import MxxStd.Machines.Prog.CoinFreeX
import MxxStd.Machines.Prog.FrameSize

/-!
# Framed tape programs as machines with a closed-form clock

Generic lemmas for writing the algorithms of a primitive as framed tape programs
(`SigabaNeo.Tape.XProg`) and reading off their output laws and costs. Nothing here is specific to
a primitive.

* **Pure semantics of coin-free framed programs.** `law_eq_run_flat_of_coinFree`: the law of a
  coin-free framed program is the point mass at `Prog.run (XProg.flat p)` (the library's
  `XProg.law_eq_run_flat` asks for `NoGrow`, which excludes the framing programs `unfrP`/`frP`).
* **Machines with a closed-form clock.** `machineC p i₀ o T` is the machine of `XProg.toMachineT`
  run with any clock `T ≥ totalTimeT p i₀ o n`: `run_machineC` (its output law on inputs at most
  `n` long), `deterministic_machineC`, and `cost_machineC` (`T` plus the description length).
  This is an upper bound on execution cost. Equality requires an execution witness,
  supplied for the whole-word loader by `Trace.full_machineC`.
* **Uniform bounds of framed programs.** `XUBP p M T M'`: from tapes at most `M` long, `p` takes at
  most `T` steps (`timeBoundT`) and leaves every tape at most `M'` long. It composes (`XUBP.seq`),
  lifts the library's `UBP` of plain programs (`xubp_prog`) and frames (`xubp_frame`), and bounds
  `totalTimeT` (`totalTimeT_le`).
* **Reading and writing tuples.** `run_map_unfrP`: the relabelled `unfrP` consumes the first frame
  of its source tape and appends its word to its destination tape; `run_map_frP` frames a tape.
  With `encodeTuple_cons` these parse an input `encodeTuple [x₀, x₁, …]` component by component,
  and write an output `encodeTuple [y] = frame y`.
-/

namespace SigabaNeo.Tape.FramedKit

open SigabaNeo SigabaNeo.Tape Cslib Turing

variable {k : ℕ}

/-! ### Pure semantics of coin-free framed programs -/

/-- A coin-free framed program denotes the point mass at the run of its flattening. -/
theorem denote_eq_run_flat_of_coinFree : ∀ {k : ℕ} (p : XProg k), p.CoinFree →
    ∀ s, p.denote s = pure (Prog.run (XProg.flat p) s)
  | _, .prog p, h, s => Prog.denote_eq_run_of_coinFree p h s
  | _, .frame e p, h, s => by
    have hp : p.CoinFree := h
    rw [XProg.denote, denote_eq_run_flat_of_coinFree p hp, map_pure, XProg.flat,
      Prog.run_map e.injective, XProg.embedF_eq_extend]
    rfl
  | _, .seq p q, h, s => by
    simp only [XProg.CoinFree, XProg.coinFreeB, Bool.and_eq_true] at h
    rw [XProg.denote, denote_eq_run_flat_of_coinFree p h.1, pure_bind,
      denote_eq_run_flat_of_coinFree q h.2]; rfl
  | _, .ifBlank i p q, h, s => by
    simp only [XProg.CoinFree, XProg.coinFreeB, Bool.and_eq_true] at h
    rw [XProg.denote, XProg.flat, Prog.run_ifBlank, denote_eq_run_flat_of_coinFree p h.1,
      denote_eq_run_flat_of_coinFree q h.2]
    split_ifs <;> rfl
  | _, .ifBit i p q, h, s => by
    simp only [XProg.CoinFree, XProg.coinFreeB, Bool.and_eq_true] at h
    rw [XProg.denote, XProg.flat, Prog.run_ifBit, denote_eq_run_flat_of_coinFree p h.1,
      denote_eq_run_flat_of_coinFree q h.2]
    simp only [head?_eq_some_true]
    split_ifs <;> rfl
  | _, .loop i b, h, s => by
    have hb : b.CoinFree := h
    rw [XProg.denote, XProg.flat, Prog.run_loop]
    have : (fun t => XProg.denote b (tailAt i t)) =
        fun t => pure (Prog.run (XProg.flat b) (tailAt i t)) :=
      funext fun t => denote_eq_run_flat_of_coinFree b hb _
    rw [this]
    exact Prog.iterate_pure (fun t => Prog.run (XProg.flat b) (tailAt i t)) _ s

/-- **The law of a coin-free framed program** is the point mass at its flattening's run. -/
theorem law_eq_run_flat_of_coinFree (p : XProg k) (hp : p.CoinFree) (s : Store k) :
    p.law s = PMF.pure (Prog.run (XProg.flat p) s) := by
  rw [XProg.law, denote_eq_run_flat_of_coinFree p hp s, ProbComp.eval_pure]

/-! ### Machines with a closed-form clock -/

/-- The machine of the framed program `p` (load the input onto tape `i₀`, run `p`, emit tape `o`)
with the clock `T`. -/
noncomputable def machineC (p : XProg k) (i₀ o : Fin k) (T : ℕ) : Machine :=
  Machine.ofPTM (p.toPTM i₀ o) T

/-- **The output law of `machineC`**: with a clock at least `totalTimeT p i₀ o n`, on an input at
most `n` long, the law of the word on tape `o` after `p`. -/
theorem run_machineC (p : XProg k) (hp : p.WF) (i₀ o : Fin k) {n T : ℕ}
    (hT : XProg.totalTimeT p i₀ o n ≤ T) (x : List Bool) (hx : x.length ≤ n) :
    (machineC p i₀ o T).run x = (p.law (inputStore i₀ x)).map (fun s => s o) := by
  rw [machineC, Machine.run_ofPTM]
  exact Prog.eval_runClosed_of_runsWords ((XProg.toPTM_runsWordsT p hp i₀ o n x hx).mono hT)

/-- A coin-free framed program gives a deterministic machine. -/
theorem deterministic_machineC (p : XProg k) (hc : p.CoinFree) (i₀ o : Fin k) (T : ℕ) :
    (machineC p i₀ o T).Deterministic :=
  deterministic_ofPTM (((coinIndep_ofDeterministic _).seq (XProg.coinIndep_compile p hc)).seq
    (coinIndep_ofDeterministic _)) _

/-- **The cost of `machineC`**: the clock plus the description length of a machine with `k` tapes
and `p.size + 4` states. -/
theorem cost_machineC (p : XProg k) (i₀ o : Fin k) (T : ℕ) :
    (machineC p i₀ o T).cost =
      T + 6 * (p.size + 4) * 3 ^ k * 3 ^ 0 * Machine.entryBits k (p.size + 4) 0 := by
  have h := XProg.cost_toMachineT p i₀ o 0
  rw [XProg.card_state] at h
  have hd : (machineC p i₀ o T).descLen = (p.toMachineT i₀ o 0).descLen := rfl
  rw [Machine.cost] at h ⊢
  rw [hd]
  have ht : (machineC p i₀ o T).time = T := rfl
  have ht' : (p.toMachineT i₀ o 0).time = XProg.totalTimeT p i₀ o 0 := rfl
  rw [ht]
  rw [ht'] at h
  omega

/-! ### Uniform bounds of framed programs -/

/-- From tapes at most `M` long, `p` takes at most `T` steps and leaves every tape at most `M'`
long. -/
def XUBP (p : XProg k) (M T M' : ℕ) : Prop :=
  ∀ ℓ : Fin k → ℕ, (∀ i, ℓ i ≤ M) → XProg.timeBoundT p ℓ ≤ T ∧ ∀ i, XProg.lenBoundT p ℓ i ≤ M'

theorem XUBP.seq {p q : XProg k} {M T M' U M'' : ℕ} (hp : XUBP p M T M') (hq : XUBP q M' U M'') :
    XUBP (.seq p q) M (T + U) M'' := fun ℓ hℓ =>
  ⟨Nat.add_le_add (hp ℓ hℓ).1 (hq _ (hp ℓ hℓ).2).1, (hq _ (hp ℓ hℓ).2).2⟩

theorem XUBP.mono {p : XProg k} {M T M' T' M'' : ℕ} (h : XUBP p M T M') (hT : T ≤ T')
    (hM : M' ≤ M'') : XUBP p M T' M'' :=
  fun ℓ hℓ => ⟨(h ℓ hℓ).1.trans hT, fun i => ((h ℓ hℓ).2 i).trans hM⟩

/-- A plain program with a uniform bound. -/
theorem xubp_prog {p : Prog k} {M T M' : ℕ} (h : Prog.UBP p M T M') : XUBP (.prog p) M T M' :=
  fun ℓ hℓ => h ℓ hℓ

/-- A frame around a program with a uniform bound (`M ≤ M'`: the other tapes keep their
lengths). -/
theorem xubp_frame {m : ℕ} (e : Fin m ↪ Fin k) {p : XProg m} {M T M' : ℕ} (h : XUBP p M T M')
    (hM : M ≤ M') : XUBP (.frame e p) M T M' := by
  intro ℓ hℓ
  refine ⟨(h (fun j => ℓ (e j)) fun j => hℓ (e j)).1, fun i => ?_⟩
  show embedF e ℓ (XProg.lenBoundT p (fun j => ℓ (e j))) i ≤ M'
  rcases embedF_cases e ℓ (XProg.lenBoundT p (fun j => ℓ (e j))) i with ⟨_, h'⟩ | ⟨j, _, h'⟩
  · rw [h']; exact (hℓ i).trans hM
  · rw [h']; exact (h (fun j => ℓ (e j)) fun j => hℓ (e j)).2 j

/-- The clock of a program with a uniform bound, for inputs at most `n` long. -/
theorem totalTimeT_le {p : XProg k} {n T M' : ℕ} (h : XUBP p n T M') (i₀ o : Fin k) :
    XProg.totalTimeT p i₀ o n ≤ (2 * n + 2) + T + (2 * M' + 2) := by
  have hb : ∀ i, Prog.inputBound i₀ n i ≤ n := by
    intro i
    simp only [Prog.inputBound, Function.update_apply]
    split_ifs <;> omega
  have h1 := (h _ hb).1
  have h2 := (h _ hb).2 o
  unfold XProg.totalTimeT
  omega

/-! ### Reading and writing tuples -/

/-- **Parse one component of a tuple**: the relabelled `unfrP` (source `u 0`, destination `u 1`,
counter `u 2`, flag `u 3`, the flag blank) consumes the first frame `frame w` of the source and
appends `w` to the destination. -/
theorem run_map_unfrP {u : Fin 4 → Fin k} (hu : Function.Injective u) (s : Store k)
    (w r : List Bool) (h0 : s (u 0) = MultiTapeTM.frame w ++ r) (h3 : s (u 3) = []) :
    Prog.run (Prog.map u Prog.unfrP) s =
      Function.update (Function.update (Function.update s (u 0) r) (u 1) (s (u 1) ++ w)) (u 2) [] := by
  rw [Prog.run_map hu, Prog.run_unfrP (s ∘ u) w r h0 h3, extend_update hu, extend_update hu,
    extend_update hu, extend_comp_self]
  rfl

/-- **Frame a word**: the relabelled `frP` (word `u 0`, counter `u 1`, scratch `u 2`, the scratch
blank) replaces the word `w` of tape `u 0` by `frame w = encodeTuple [w]`. -/
theorem run_map_frP {u : Fin 3 → Fin k} (hu : Function.Injective u) (s : Store k)
    (h2 : s (u 2) = []) :
    Prog.run (Prog.map u Prog.frP) s =
      Function.update (Function.update s (u 0) (MultiTapeTM.frame (s (u 0)))) (u 1) [] := by
  rw [Prog.run_map hu, Prog.run_frP (s ∘ u) h2, extend_update hu, extend_update hu,
    extend_comp_self]
  rfl

theorem unfrP_coinFree : Prog.unfrP.CoinFree := Prog.coinFree_unfrP
theorem frP_coinFree : Prog.frP.CoinFree := Prog.coinFree_frP

end SigabaNeo.Tape.FramedKit
