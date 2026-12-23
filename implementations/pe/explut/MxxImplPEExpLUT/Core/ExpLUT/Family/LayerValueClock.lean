import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerAddressTotal
import SigabaNeoStd.Machines.Prog.BoundedDegreeLoop

namespace AdvancedEncryption.ExpLUT.LayerFamily.Address
open SigabaNeo SigabaNeo.Tape Tape.Prog Tape.MVM AdvancedEncryption.PE.TapeBanks
open AdvancedEncryption.ExpLUT.Prog PackedDegree

private def valueGrade : ℕ → ℕ
  | 282 | 283 => 2
  | 284 | 285 => 4
  | 309 | 310 | 311 | 312 | 324 | 326 | 327 => 0
  | 313 => 1
  | _ => 11

private def layout := (List.range 352).foldr (fun j s => (2^(valueGrade j+1)-1)+(s <<< 16)) 0
private abbrev g (j : Fin 352) := grade 11 layout j.val

set_option maxRecDepth 150000
set_option maxHeartbeats 4000000

private noncomputable abbrev D (b t : ℕ) := dimensions b (t+1)
private noncomputable abbrev loader (b t i j : ℕ) := second 247 (coefficientLoader (D b t) b i j)

/-- The literal loader uses O(n⁴) instructions on a physical bank with O(n¹¹) cells per tape. -/
theorem coefficient_load_degree (b : ℕ) (idx j : ℕ → ℕ) (hi : ∀ t, idx t ≤ t)
    (l : ℕ → Fin 352 → ℕ) (cap : PolyCost (fun t => supB (l t)) 11) :
    PolyCost (fun t => (second 247 (coefficientLoader (D b t) b (idx t) (j t))).timeBoundT (l t)) 15 := by
  let size t := coefficientCapacity (D b t) b (idx t)
  have hs : PolyCost size 4 := (coefficient_capacity_degree b).mono fun t => by
    unfold size coefficientCapacity
    gcongr
    exact hi t
  have c := (PolyCost.const 106).mul (hs.add (PolyCost.const 1))
  exact (c.mul (((PolyCost.const 2).mul (cap.add c)).add (PolyCost.const 5))).mono
    fun t => coefficient_loader_clock_by_width _ _ _ _ _

private theorem loaded_grades (b : ℕ) (idx j : ℕ → ℕ) (hi : ∀ t, idx t ≤ t) (l : ℕ → Fin 352 → ℕ)
    (cap : PolyCost (fun t => supB (l t)) 11) (r : Fin 352) :
    PolyCost (fun t => (loader b t (idx t) (j t)).lenBoundT (l t) r) (g r) := by
  have unpack : ∀ u : Fin 352, g u = valueGrade u.val := by decide +kernel
  rw [unpack]
  let M t := supB (l t) + coefficientCapacity (D b t) b t
  have size : PolyCost M 11 := cap.add (coefficient_capacity_degree b)
  have all : PolyCost (fun t => (loader b t (idx t) (j t)).lenBoundT (l t) r) 11 := by
    apply size.mono
    intro t
    have room : coefficientCapacity (D b t) b (idx t) ≤ M t := by
      apply le_trans _ (Nat.le_add_left ..)
      unfold coefficientCapacity
      gcongr
      exact hi t
    have keep : KeepsCapacity (coefficientLoader (D b t) b (idx t) (j t)) (M t) :=
      fun z hz => (coefficient_loader_bounds _ _ _ _ _ room z hz).1
    exact keep.right _ (fun k => (le_supB _ k).trans (Nat.le_add_right ..)) r
  have known (a : Fin 105) (eq : r = Fin.natAdd 247 a) (w : ℕ → ℕ)
      (hw : ∀ t, coefficientWidths (D b t) b (idx t) a.val = some (w t)) :
      (fun t => (loader b t (idx t) (j t)).lenBoundT (l t) r) = w := by
    subst r
    funext t
    let e : Fin 105 ↪ Fin 352 := ⟨Fin.natAdd 247,Fin.natAdd_injective ..⟩
    exact (Tape.Prog.lenBoundT_map_apply e _ _ _).trans (coefficient_loaded_width _ _ _ _ _ _ (hw t))
  have K : PolyCost (fun t => (D b t).K) 2 := ((PolyCost.const 1024).mul
    ((show PolyCost (unitSize b) 1 from ⟨b+16,fun n => by simp [unitSize]⟩).pow 2)).succIndex
  have N := order_upper b
  unfold valueGrade
  split
  all_goals first
    | exact all
    | rw [known 35 (Fin.ext (by assumption)) _ (fun _ => rfl)]; exact K
    | rw [known 36 (Fin.ext (by assumption)) _ (fun _ => rfl)]; exact N
    | rw [known 37 (Fin.ext (by assumption)) _ (fun _ => rfl)]; exact N.mul K
    | rw [known 38 (Fin.ext (by assumption)) _ (fun _ => rfl)]; exact N.mul K
    | rw [known 62 (Fin.ext (by assumption)) _ (fun _ => rfl)]; exact PolyCost.const 1
    | rw [known 63 (Fin.ext (by assumption)) _ (fun _ => rfl)]; exact PolyCost.const (2^b)
    | rw [known 64 (Fin.ext (by assumption)) _ (fun _ => rfl)]; exact PolyCost.const b
    | rw [known 65 (Fin.ext (by assumption)) _ (fun _ => rfl)]; exact PolyCost.const b
    | rw [known 66 (Fin.ext (by assumption)) _ (fun _ => rfl)]; exact (PolyCost.const (b*2^b)).mul (PolyCost.index.mono hi)
    | rw [known 77 (Fin.ext (by assumption)) _ (fun _ => rfl)]; exact PolyCost.const 0
    | rw [known 80 (Fin.ext (by assumption)) _ (fun _ => rfl)]; exact PolyCost.const 0
    | rw [known 79 (Fin.ext (by assumption)) _ (fun _ => rfl)]; exact PolyCost.const 0

private abbrev phys (c : Code) := second 247 (compile c).flat
private abbrev Sized (c : Code) := DegreePhase g 19 (phys c)

private theorem appendCounter : Sized (.app rCnt rCnt) := by
  intro l hl
  let reg : Fin 352 := 326
  let a : Fin 352 := 286
  let b : Fin 352 := 287
  have small : PolyCost (fun t => l t reg) 0 := by
    have eq : g reg = 0 := by decide +kernel
    simpa only [eq] using hl reg
  have peak := hl.peak (d := 11) fun j => min_le_left ..
  let m t := 2*supB (l t)
  have hm : PolyCost m 11 := (PolyCost.const 2).mul peak
  have fits (t : ℕ) := appT_bounds (o := reg) (x := reg) (a := a) (b := b)
    (by decide) (by decide) (by decide) (by decide) (by decide) (l t) (S := m t)
    (fun k => (le_supB _ k).trans (Nat.le_mul_of_pos_left _ (by decide)))
    (by simpa only [m,two_mul] using Nat.add_le_add (le_supB (l t) reg) (le_supB (l t) reg))
  have eq : phys (.app rCnt rCnt) = appT reg reg a b := by
    change map _ (map _ (appT _ _ _ _)) = _
    rw [map_appT,map_appT]; rfl
  rw [eq]
  refine ⟨?_,fun j => ?_⟩
  · have work := (((PolyCost.const 4).mul small).add (PolyCost.const 6)).mul
      (((PolyCost.const 2).mul hm).add (PolyCost.const 5))
    exact (work.weaken (by decide : 11 ≤ 19)).mono fun t => (fits t).1
  · by_cases o : j = reg
    · subst j
      exact ((small.add small).weaken (Nat.zero_le _)).mono fun t => ((fits t).2 reg).trans_eq (if_pos rfl)
    by_cases scratch : j = a
    · subst j
      exact (small.weaken (Nat.zero_le _)).mono fun t => by simpa [o] using (fits t).2 a
    by_cases last : j = b
    · subst j
      exact ((PolyCost.const 0).weaken (Nat.zero_le _)).mono fun t => by simpa [o,scratch] using (fits t).2 b
    exact (hl j).mono fun t => by simpa [o,scratch,last] using (fits t).2 j

private theorem coefficient_phase : Sized (.seq (.drop rCs rTtab) cfA) := by
  have block (c : Code) (ok : closed 11 5 layout 19 (phys c) = true) : Sized c :=
    DegreePhase.of_closed ok
  have seq {c w : Code} (a : Sized c) (b : Sized w) : Sized (.seq c w) := a.seq b
  have loop (i : Fin 64) {c : Code} (small : g (Fin.natAdd 247 (tR i)) = 0)
      (h : Sized c) : Sized (.rep i c) :=
    DegreePhase.loop_const _ small (fun j => (min_le_left ..).trans (by decide : 11 ≤ 19)) h
  have bit : Sized bitBody := by
    change Sized (.seq (.ifb rCp .nop (.op .rho rE rE rCnt)) (.seq (.tl rCp) (.app rCnt rCnt)))
    exact seq (block _ (by decide +kernel)) (seq (block _ (by decide +kernel)) appendCounter)
  have entryBody : Sized uBody := by
    unfold uBody
    exact seq (block _ (by decide +kernel)) (seq (block _ (by decide +kernel))
      (seq (block _ (by decide +kernel)) (seq (loop _ (by decide +kernel) bit) (block _ (by decide +kernel)))))
  unfold cfA coefAC
  exact seq (block _ (by decide +kernel)) (seq (block _ (by decide +kernel))
    (seq (block _ (by decide +kernel)) (seq (loop _ (by decide +kernel) entryBody) (block _ (by decide +kernel)))))

/-- The terminal layer reads the value table on the actual 352-tape machine.
The address may vary with the security parameter. -/
theorem value_coefficient_upper (b : ℕ) (j : ℕ → ℕ) (l : ℕ → Fin 352 → ℕ)
    (cap : PolyCost (fun t => supB (l t)) 11) :
    PolyCost (fun t => (second 247 (coefficientProgram (D b t) b t t (j t))).timeBoundT (l t)) 19 := by
  let p := second 247 (compile (.seq (.drop rCs rTtab) cfV)).flat
  have ok : closed 11 5 layout 19 p = true := by decide +kernel
  obtain ⟨C,pos,fit⟩ := common_input (loaded_grades b id j (fun _ => le_rfl) l cap)
  obtain ⟨f,hf,bound⟩ := closed_bound ok C pos
  apply ((coefficient_load_degree b id j (fun _ => le_rfl) l cap).add hf).mono
  intro t
  simp only [coefficientProgram,lt_self_iff_false,ite_false]
  exact Nat.add_le_add_left ((bound t _ (fit t)).1) _

/-- Either coefficient branch of any layer, including its literal offset and table loader. -/
theorem coefficient_clock_degree (b : ℕ) (idx j : ℕ → ℕ) (hi : ∀ t, idx t ≤ t)
    (l : ℕ → Fin 352 → ℕ) (cap : PolyCost (fun t => supB (l t)) 11) :
    PolyCost (fun t => (second 247 (coefficientProgram (D b t) b t (idx t) (j t))).timeBoundT (l t)) 19 := by
  let input t := (loader b t (idx t) (j t)).lenBoundT (l t)
  have grade : FitsDegrees g input := loaded_grades b idx j hi l cap
  have a := (coefficient_phase input grade).1
  have v : Sized (.seq (.drop rCs rTtab) cfV) := DegreePhase.of_closed (by decide +kernel :
    closed 11 5 layout 19 (phys (.seq (.drop rCs rTtab) cfV)) = true)
  have both := a.max (v input grade).1
  apply ((coefficient_load_degree b idx j hi l cap).add both).mono
  intro t
  let time (p : Code) := (phys (.seq (.drop rCs rTtab) p)).timeBoundT (input t)
  have side : time (if idx t < t then cfA else cfV) ≤ max (time cfA) (time cfV) := by
    split
    · exact le_max_left ..
    · exact le_max_right ..
  exact Nat.add_le_add_left side _

end AdvancedEncryption.ExpLUT.LayerFamily.Address
