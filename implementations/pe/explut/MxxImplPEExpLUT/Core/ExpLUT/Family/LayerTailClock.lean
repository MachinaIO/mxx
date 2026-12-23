import MxxImplPEExpLUT.Core.ExpLUT.Family.EncTailClock
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerInitCost

/-! The public encryption loader and VM use the same growing attribute counter. -/
namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Tape Tape.Prog Prog EncW

private theorem counter_suffix (D : Dims) (n S : ℕ) : (EncW.Layer.encInitOps D n S).drop 78 =
    [.word (tailSlot 35) (List.replicate n false),
     .word (tailSlot 36) (List.replicate 1 false),
     .word (tailSlot 37) (List.replicate (D.N * D.K) false),
     .word (tailSlot 38) (List.replicate (2 * (D.N * D.K)) false)] := by
  simp only [EncW.Layer.encInitOps, EncW.Layer.publicInitOps, EncW.Layer.coinInitOps,
    EncW.Layer.templateInitOps, finRange8, zeroInit]
  rfl

theorem loader_attribute_count (D : Dims) (n S : ℕ) (l : Fin 326 → ℕ) :
    lenBoundT (EncW.Layer.encInitP D n S) l (coreTape (tailSlot 35)) = n := by
  unfold EncW.Layer.encInitP
  rw [← List.take_append_drop 78 (EncW.Layer.encInitOps D n S), lenBoundT_initProgram_append,
    counter_suffix]
  generalize lenBoundT (initProgram ((EncW.Layer.encInitOps D n S).take 78)) l = a
  simp only [initProgram, InitOp.program, lenBoundT_seq_enc, lenBoundT_putW,
    List.length_replicate, lenBoundT_copy_self]
  norm_num [coreTape, tailSlot, phaseSlot, Function.update]

/-- Tape-length bounds at the point where the compiled core starts its last phase. -/
noncomputable def tailEntry (D : Dims) (n S : ℕ) (l : Fin 326 → ℕ) :=
  let start := lenBoundT (EncW.Layer.encInitP D n S) l
  let row := lenBoundT (map (coreTape ∘ bSlot) mrowP) start
  let helpers := lenBoundT (map (coreTape ∘ helperSlot) (helperPairsP D 0 D.b)) row
  lenBoundT (map (coreTape ∘ autSlot) (autBlocksP D 0 D.b)) helpers

theorem tail_attribute_count (D : Dims) (n S : ℕ) (l : Fin 326 → ℕ) :
    tailEntry D n S l (coreTape (tailSlot 35)) = n := by
  have sep {k} (v : Fin k → Fin 321) (h : ∀ i, v i ≠ tailSlot 35)
      (p : Tape.Prog k) (a : Fin 326 → ℕ) := count_after_map coreTape coreTape_inj v h p a
  unfold tailEntry
  rw [sep autSlot (fun i => phaseSlot_separate (by decide) (by decide) (by decide) i (35 : Fin 104) (by decide)),
    sep helperSlot (fun i => phaseSlot_separate (by decide) (by decide) (by decide) i (35 : Fin 104) (by decide)),
    sep bSlot (fun i => phaseSlot_separate (by decide) (by decide) (by decide) i (35 : Fin 104) (by decide)),
    loader_attribute_count]

theorem tail_clock_at_entry (D : Dims) (n S M : ℕ) (l : Fin 326 → ℕ)
    (h : ∀ i, tailEntry D n S l i ≤ M) :
    timeBoundT (map (coreTape ∘ tailSlot) tailP) (tailEntry D n S l) ≤ Family.tailClock M n :=
  Family.tail_clock _ (coreTape_inj.comp tailSlot_inj) h (tail_attribute_count D n S l).le

private abbrev Space {k : ℕ} (p : Tape.Prog k) (m : ℕ) :=
  ∀ l : Fin k → ℕ, (∀ i, l i ≤ m) → ∀ i, lenBoundT p l i ≤ m

private theorem round_space {k b j M : ℕ} (a c : Fin k) (p : Tape.Prog k) (hp : p.NoGrow)
    (hj : j ≤ b) (hw : 2^b ≤ M) :
    Space (putW a (List.replicate (2^j) false) ⨾ putW c (List.replicate (2^b-2^j) false) ⨾
      p ⨾ clr a ⨾ clr c) M := by
  intro l hl
  have write (i : Fin k) (v : ℕ) (hv : v ≤ M) : Space (putW i (List.replicate v false)) M := by
    intro x hx y
    rw [lenBoundT_putW, List.length_replicate]
    by_cases h : y = i
    · simpa [h] using hv
    · simpa [Function.update_of_ne h] using hx y
  exact Sym.lenBoundT_le_const (clr c) rfl (Sym.lenBoundT_le_const (clr a) rfl
    (Sym.lenBoundT_le_const p hp (write c _ ((Nat.sub_le ..).trans hw) _
      (write a _ ((Nat.pow_le_pow_right (by decide) hj).trans hw) _ hl))))

theorem helper_space {D : Dims} {k M : ℕ} (u : Fin 69 → Fin k)
    (hw : 2^D.b ≤ M) (j n : ℕ) (hj : j+n ≤ D.b) : Space (map u (helperPairsP D j n)) M := by
  induction n generalizing j with
  | zero => exact fun l hl => Sym.lenBoundT_le_const (cp (u 0) (u 0)) rfl hl
  | succ n ih =>
    intro l hl
    apply ih (j+1) (by omega)
    simp only [helperRoundP,map_seq_enc,map_putW_enc]
    exact round_space _ _ _ (noGrow_hBlkP.map u) (by omega : j ≤ D.b) hw l hl

private theorem aut_space {D : Dims} {k M : ℕ} (u : Fin 85 → Fin k)
    (hw : 2^D.b ≤ M) (j n : ℕ) (hj : j+n ≤ D.b) : Space (map u (autBlocksP D j n)) M := by
  induction n generalizing j with
  | zero => exact fun l hl => Sym.lenBoundT_le_const (cp (u 0) (u 0)) rfl hl
  | succ n ih =>
    intro l hl
    apply ih (j+1) (by omega)
    simp only [autRoundP,map_seq_enc,map_putW_enc]
    exact round_space _ _ _ (noGrow_autBlkP.map u) (by omega : j ≤ D.b) hw l hl

theorem tail_entry_space (S : ℕ) (hS : 0 < S) (t : ℕ) :
    ∀ i, tailEntry (dimensions (address S) (t+1)) (t+1) S (loaderEntry S hS t) i ≤
      max (loaderCapacity S t) (2^address S) := by
  let D := dimensions (address S) (t+1)
  have w : 2^D.b ≤ max (loaderCapacity S t) (2^address S) := le_max_right ..
  apply aut_space _ w 0 D.b (by omega)
  apply helper_space _ w 0 D.b (by omega)
  apply Sym.lenBoundT_le_const _ (noGrow_mrowP.map _)
  exact fun i => ((loader_bounds_at_entry S hS t).2.1 i).trans (le_max_left ..)

theorem tail_clock_degree (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => timeBoundT (map (coreTape ∘ tailSlot) tailP)
      (tailEntry (dimensions (address S) (t+1)) (t+1) S (loaderEntry S hS t))) 89 := by
  have space := (loader_capacity_degree S).max (PolyCost.const (2^address S))
  have layers : PolyCost (fun t : ℕ => t+1) 1 := ⟨1, by simp⟩
  exact (Family.tail_clock_degree space layers).mono fun t => tail_clock_at_entry _ _ _ _ _
    (tail_entry_space S hS t)

end AdvancedEncryption.ExpLUT.LayerFamily
