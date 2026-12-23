import LatticeIR.MachineUtil
import CslibFrontier.Computability.Machines.Turing.MultiTape.Complexity.PolyTime.Plain
import CslibFrontier.Computability.Machines.Turing.MultiTape.Complexity.PolyTime.BitString

/-!
# Constant-State Full-Clock Polynomial-Time Machines (`LatticeIR.PolyMachine`)

Lifts `ComputableInPolyTime` certificates (deterministic or fair-coin randomized with
input-dependent coin count `coins : α → ℕ`) directly into a **single constant-state**
`padClock`-wrapped `MultiTapePTM` independent of the security parameter `κ`.

Any clock schedule `T : ℕ → ℕ` dominating the polynomial bound yields:
- exact deterministic or probabilistic `Machine.run` semantics,
- `Trace.FullClock` (exact `executionCost = T κ + const`),
- `CostRate.Matches` via `LatticeIR.tightCost_of_padClock`.
-/

namespace LatticeIR

open SigabaNeo SigabaNeo.Tape.Trace Cslib Cslib.Probability Turing Turing.MultiTapeTM

/-- `ComputesInTimeOn` for `MultiTapePTM.pairSampler` with arbitrary input-dependent padding
`r : List Bool` (replaces `r` with `r.length` independent fair coins). -/
theorem computesInTimeOn_pairSampler_var {α : Type} (enc : α ↪ List Bool) :
    ComputesInTimeOn (encPair enc encBits) (encPair enc encBits)
      (fun p => (encPair enc encBits p).length + 1)
      (fun p => (fun w => (p.1, w)) <$> BitString.sampleList p.2.length) := by
  refine ⟨0, MultiTapePTM.PairSampler.Phase, inferInstance, MultiTapePTM.pairSampler, fun p => ⟨?_, ?_⟩⟩
  · have h := MultiTapePTM.eval_pairSampler (enc p.1) p.2
    change (ProbComp.eval ((fun w => (p.1, w)) <$> BitString.sampleList p.2.length)).map
      (encPair enc encBits) = _
    rw [ProbComp.eval_map, BitString.eval_sampleList, PMF.map_comp]
    exact h.symm
  · exact MultiTapePTM.pairSampler_halted (enc p.1) p.2

/-- **Quantitative deterministic polynomial-time machine**: a single constant-state `padClock`
machine computing `f` on every input `encIn a` whenever `c * ((encIn a).length + 1) ^ e ≤ T`. -/
theorem exists_polyDetMachine {α β : Type} {encIn : α ↪ List Bool} {encOut : β ↪ List Bool}
    {f : α → β} (hf : ComputableInPolyTime f encIn encOut) :
    ∃ (k : ℕ) (S : Type) (_ : Finite S) (m : MultiTapePTM k Bool (Option S)) (c e : ℕ),
      (∀ T, (Machine.ofPTM m T).Deterministic) ∧
      (∀ T, FullClock (Machine.ofPTM m T)) ∧
      (∀ T, (Machine.ofPTM m T).executionCost (fun q => q.1.elim0) =
        T + (Machine.ofPTM m 0).descLen) ∧
      (∀ T a, c * ((encIn a).length + 1) ^ e ≤ T →
        (Machine.ofPTM m T).run (encIn a) = PMF.pure (encOut (f a))) := by
  obtain ⟨t, s, ht, -, hc⟩ := hf.tidy
  obtain ⟨c, e, hbound⟩ := ht.exists_le
  obtain ⟨k, S, hS, tm, htm⟩ := hc.computableInTimeAndSpace
  let ptm : MultiTapePTM k Bool S := MultiTapePTM.ofDeterministic tm
  refine ⟨k, S, hS, padClock ptm, c, e, ?_, ?_, ?_, ?_⟩
  · intro T
    exact deterministic_padClock ptm (fun _ _ _ _ _ _ => rfl) T
  · intro T
    exact fullClock_padClock ptm T
  · intro T
    rw [executionCost_padClock]
    rfl
  · intro T a hT
    rw [run_padClock]
    have hta : t a ≤ T := (hbound a).trans hT
    have hrun := Machine.run_ofTM tm T (encIn a)
    have hsame : (Machine.ofPTM ptm T).run (encIn a) = (Machine.ofTM tm T).run (encIn a) := by
      rw [Machine.run_ofPTM, Machine.run_ofTM]
      unfold MultiTapePTM.runClosed MultiTapePTM.run MultiTapePTM.runFrom
      have hdet := MultiTapePTM.eval_runClosed_ofDeterministic tm T (encIn a)
      exact hdet
    rw [hsame, hrun]
    congr 1
    obtain ⟨⟨u, hu, hout⟩, hrunT, -⟩ := htm a
    have hhalt : (tm.runFrom (tm.initCfg (encIn a)) (t a)).Halted :=
      MultiTapeTM.runsInTime_iff_halted.mp hrunT
    rw [MultiTapeTM.runFrom_eq_of_halt _ _ hta hhalt]
    rcases le_total u (t a) with hut | htu
    · rw [MultiTapeTM.runFrom_eq_of_halt _ _ hut hu]; exact hout
    · rw [← MultiTapeTM.runFrom_eq_of_halt _ _ htu hhalt]; exact hout

/-- **Quantitative randomized polynomial-time machine**: a single constant-state `padClock`
machine that draws `coins a` fair coins `w` and outputs `G (a, w)` on every input `encIn a`
whenever `c * ((encIn a).length + 1) ^ e ≤ T`. -/
theorem exists_polyRandMachine {α β : Type} {encIn : α ↪ List Bool} {encOut : β ↪ List Bool}
    {coins : α → ℕ} {G : α × List Bool → β}
    (hcoins : ComputableInPolyTime coins encIn encUnary)
    (hG : ComputableInPolyTime G (encPair encIn encBits) encOut) :
    ∃ (k : ℕ) (S : Type) (_ : Finite S) (m : MultiTapePTM k Bool (Option S)) (c e : ℕ),
      (∀ T, FullClock (Machine.ofPTM m T)) ∧
      (∀ T, (Machine.ofPTM m T).executionCost (fun q => q.1.elim0) =
        T + (Machine.ofPTM m 0).descLen) ∧
      (∀ T a, c * ((encIn a).length + 1) ^ e ≤ T →
        (Machine.ofPTM m T).run (encIn a) =
          (BitString.uniformList (coins a)).map (fun w => encOut (G (a, w)))) := by
  -- Phase 1: `a ↦ (a, List.replicate (coins a) true)` in polynomial time.
  have hpad : ComputableInPolyTime (fun a : α => (a, List.replicate (coins a) true))
      encIn (encPair encIn encBits) := by
    have hrep : ComputableInPolyTime (fun a : α => List.replicate (coins a) true) encIn encBits :=
      hcoins.of_enc_eq fun _ => rfl
    have hid : ComputableInPolyTime (fun a : α => a) encIn encIn := by fun_prop
    exact hid.prod hrep
  obtain ⟨t₁, s₁, ht₁, -, hc₁⟩ := hpad.tidy
  obtain ⟨c₁, e₁, hb₁⟩ := ht₁.exists_le
  obtain ⟨t₃, s₃, ht₃, -, hc₃⟩ := hG.tidy
  obtain ⟨c₃, e₃, hb₃⟩ := ht₃.exists_le
  obtain ⟨c_c, e_c, hbc⟩ := hcoins.polyBounded_length.exists_le
  -- Bound `t₃ (a, w)` uniformly over all `w` of length `coins a`
  let tf' : α × List Bool → ℕ := fun p =>
    c₃ * (2 * (encIn p.1).length + 1 + p.2.length + 1) ^ e₃
  have hmap := (computesInTimeOn_pairSampler_var encIn).map hc₃.computableInTimeAndSpace
    (tf' := tf') (fun p w hw => by
      rw [ProbComp.eval_map, BitString.eval_sampleList, PMF.mem_support_map_iff] at hw
      obtain ⟨u, hu, rfl⟩ := hw
      have hu' := BitString.length_of_mem_support_uniformList hu
      have h1 := hb₃ (p.1, u)
      have hlen : (encPair encIn encBits (p.1, u)).length =
          2 * (encIn p.1).length + 1 + p.2.length := by
        simp [length_encPair, hu']
      rw [hlen] at h1
      exact h1)
  have hall := hmap.preprocess hc₁.computableInTimeAndSpace
  obtain ⟨k, S, hS, machine, hm⟩ := hall
  -- Combine time bounds into a single `C * ((encIn a).length + 1) ^ E`
  let C_in := 3 + c_c
  let E_in := max 1 e_c
  let E := max (max e₁ E_in) (E_in * e₃)
  let C := 2 * c₁ + 4 * C_in + c₃ * C_in ^ e₃ + 20
  refine ⟨k, S, hS, padClock machine, C, E, ?_, ?_, ?_⟩
  · intro T; exact fullClock_padClock machine T
  · intro T; rw [executionCost_padClock]; rfl
  · intro T a hT
    rw [run_padClock]
    set L := (encIn a).length
    have hL1 : 1 ≤ L + 1 := by omega
    have hcoins_le : coins a ≤ c_c * (L + 1) ^ e_c := by
      have h1 := hbc a
      change (List.replicate (coins a) true).length ≤ c_c * (L + 1) ^ e_c at h1
      simpa using h1
    have hbase : 2 * L + 1 + coins a + 1 ≤ C_in * (L + 1) ^ E_in := by
      have hp1 : L + 1 ≤ (L + 1) ^ E_in := by
        simpa using Nat.pow_le_pow_right hL1 (le_max_left 1 e_c)
      have hpe : (L + 1) ^ e_c ≤ (L + 1) ^ E_in :=
        Nat.pow_le_pow_right hL1 (le_max_right 1 e_c)
      have h1 : 2 * L + 2 ≤ 3 * (L + 1) ^ E_in := by nlinarith
      have h2 : coins a ≤ c_c * (L + 1) ^ E_in :=
        hcoins_le.trans (Nat.mul_le_mul_left _ hpe)
      have : C_in * (L + 1) ^ E_in = 3 * (L + 1) ^ E_in + c_c * (L + 1) ^ E_in := by
        dsimp [C_in]; ring
      omega
    have ht_step : 2 * t₁ a +
        (2 * ((encPair encIn encBits (a, List.replicate (coins a) true)).length + 1) +
          tf' (a, List.replicate (coins a) true) + 4) + 4 ≤ T := by
      have hlenP : (encPair encIn encBits (a, List.replicate (coins a) true)).length =
          2 * L + 1 + coins a := by simp [length_encPair, L]
      rw [hlenP]
      have h1 : t₁ a ≤ c₁ * (L + 1) ^ E :=
        (hb₁ a).trans (Nat.mul_le_mul_left _ (Nat.pow_le_pow_right hL1 (le_trans (le_max_left _ _) (le_max_left _ _))))
      have h2 : 2 * L + 1 + coins a + 1 ≤ C_in * (L + 1) ^ E :=
        hbase.trans (Nat.mul_le_mul_left _ (Nat.pow_le_pow_right hL1 (le_trans (le_max_right _ _) (le_max_left _ _))))
      have h3 : tf' (a, List.replicate (coins a) true) ≤ c₃ * C_in ^ e₃ * (L + 1) ^ E := by
        dsimp only [tf']
        rw [List.length_replicate]
        calc c₃ * (2 * (encIn a).length + 1 + coins a + 1) ^ e₃
            ≤ c₃ * (C_in * (L + 1) ^ E_in) ^ e₃ := Nat.mul_le_mul_left _ (Nat.pow_le_pow_left hbase _)
          _ = c₃ * C_in ^ e₃ * (L + 1) ^ (E_in * e₃) := by rw [Nat.mul_pow, ← pow_mul, mul_assoc]
          _ ≤ c₃ * C_in ^ e₃ * (L + 1) ^ E :=
              Nat.mul_le_mul_left _ (Nat.pow_le_pow_right hL1 (le_max_right _ _))
      have h4 : 1 ≤ (L + 1) ^ E := Nat.one_le_pow _ _ hL1
      have hC_mul : C * (L + 1) ^ E =
          2 * (c₁ * (L + 1) ^ E) + 4 * (C_in * (L + 1) ^ E) + c₃ * C_in ^ e₃ * (L + 1) ^ E +
            20 * (L + 1) ^ E := by
        dsimp [C]; ring
      omega
    -- Monotonicity from actual halting time `t_actual` to `T`:
    obtain ⟨heval, hhalt⟩ := hm a
    set t_act := 2 * t₁ a +
      (2 * ((encPair encIn encBits (a, List.replicate (coins a) true)).length + 1) +
        tf' (a, List.replicate (coins a) true) + 4) + 4
    have hmono : ProbComp.eval (machine.runClosed T (encIn a)) =
        ProbComp.eval (machine.runClosed t_act (encIn a)) := by
      have hT_eq : T = t_act + (T - t_act) := by omega
      rw [hT_eq]
      unfold MultiTapePTM.runClosed MultiTapePTM.run MultiTapePTM.runFrom MultiTapePTM.runConfigFrom
      rw [MultiTapeMachine.runConfigFrom_add, ProbComp.eval_map, ProbComp.eval_map,
        ProbComp.eval_bind, PMF.map_bind]
      have hbind : ∀ final ∈ (ProbComp.eval (MultiTapeMachine.runConfigFrom machine
          (fun choices => choices <$> ProbComp.uniform Bool) (fun oracle => oracle.elim)
          t_act (machine.initialConfig (encIn a)))).support,
          (ProbComp.eval (MultiTapeMachine.runConfigFrom machine
            (fun choices => choices <$> ProbComp.uniform Bool) (fun oracle => oracle.elim)
            (T - t_act) final)).map
            (fun cfg => cfg.tapes.output) = PMF.pure final.tapes.output := by
        intro final hfinal
        rw [MultiTapeMachine.runConfigFrom_halted _ _ _ _ _ (hhalt final hfinal),
          ProbComp.eval_pure, PMF.pure_map]
      exact (Probability.PMF.bind_congr_on_support _ _ _ hbind).trans (PMF.bind_pure_comp _ _)
    rw [Machine.run_ofPTM, hmono, ← heval]
    simp only [ProbComp.eval_map, BitString.eval_sampleList, List.length_replicate, PMF.map_comp]
    rfl

end LatticeIR
