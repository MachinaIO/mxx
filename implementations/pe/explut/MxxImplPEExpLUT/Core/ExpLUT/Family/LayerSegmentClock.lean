import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerDecFrontCost
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerCipherMultiply

namespace AdvancedEncryption.ExpLUT.LayerFamily.Address
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.RingVM AdvancedEncryption.PE.TapeBanks

private def physical (c : Code) : Tape.Prog 352 := first 105 (compile c).flat
private theorem seq_physical (p q : Code) : physical (.seq p q) = (physical p).seq (physical q) := rfl
private theorem cons_physical (p : Code) (q : List Code) :
    physical (ofList (p::q)) = (physical p).seq (physical (ofList q)) := rfl

private theorem leaf (c : Code) (M : ℕ) (d : (compile c).flat.tbD ≤ 2) :
    Tape.Prog.UBP (physical c) M ((compile c).flat.tbC*(M+1)^2) M := by
  have ng := noGrow_flat_compile c
  apply (Tape.Prog.ubp_global (physical c) M).mono
  · rw [physical,first,Tape.Prog.timeBound_map]
    exact (Tape.Prog.timeBound_le _ ng _).trans (Nat.mul_le_mul_left _
      (Nat.pow_le_pow_right (by omega) d))
  · rw [physical,first,Tape.Prog.lenBound_map,Tape.Prog.lenBound_eq _ ng]

private theorem cp_depth (d s : Fin 200) : (compile (.cp d s)).flat.tbD ≤ 2 := by
  unfold compile
  split <;> simp only [nopX,XProg.flat,Tape.Prog.tbD_map] <;> decide +kernel

private theorem mv_depth (d s c : Fin 200) : (compile (.mv d s c)).flat.tbD ≤ 2 := by
  unfold compile
  split <;> simp only [nopX,XProg.flat,Tape.Prog.tbD_map] <;> decide +kernel

private theorem drop_depth (s c : Fin 200) : (compile (.drop s c)).flat.tbD ≤ 2 := by
  unfold compile
  split <;> simp only [nopX,XProg.flat,Tape.Prog.tbD_map] <;> decide +kernel

private abbrev weight (c : Code) := (compile c).flat.tbC

private theorem drops_bound (s c : Fin 200) (M : ℕ) : ∀ i,
    Tape.Prog.UBP (physical (dropsC s c i)) M
      ((weight .nop + i*weight (.drop s c))*(M+1)^2) M
  | 0 => by simpa only [dropsC,Nat.zero_mul,Nat.add_zero] using leaf .nop M (by decide +kernel)
  | i+1 => by
    rw [dropsC,seq_physical,Nat.succ_mul,← Nat.add_assoc,Nat.add_mul]
    exact (drops_bound s c M i).seq (leaf _ M (drop_depth s c))

def segmentWeight (src tmpl dst sc : Fin 200) := weight (.cp sc src) + weight .nop +
  weight (.drop sc tmpl) + weight (.cp dst tmpl) + weight (.mv dst sc tmpl) + weight .nop

/-- In a physical multiplication layer, each segment seek has i repeated drops.
Its time is linear in i at fixed tape capacity, and it preserves that capacity. -/
theorem segment_bound (src tmpl dst sc : Fin 200) (i M : ℕ) :
    Tape.Prog.UBP (first 105 (compile (segC src tmpl dst sc i)).flat) M
      (segmentWeight src tmpl dst sc * (i+1)*(M+1)^2) M := by
  change Tape.Prog.UBP (physical (segC src tmpl dst sc i)) _ _ _
  simp only [segC,cons_physical]
  have h := (leaf _ M (cp_depth sc src)).seq ((drops_bound sc tmpl M i).seq
    ((leaf _ M (cp_depth dst tmpl)).seq ((leaf _ M (mv_depth dst sc tmpl)).seq
      (leaf .nop M (by decide +kernel)))))
  refine h.mono ?_ le_rfl
  dsimp only [segmentWeight,weight]
  ring_nf
  omega

/-- Clock allowance for setting up a segment read and copying out its selected word. -/
theorem segment_without_drops (src tmpl dst sc : Fin 200) (i M : ℕ)
    (v : Fin 352 → ℕ) (fit : ∀ j, v j ≤ M) :
    let w := (physical (.cp sc src)).lenBoundT v
    let skips := (physical (dropsC sc tmpl i)).timeBoundT w
    let full := (physical (segC src tmpl dst sc i)).timeBoundT v
    skips ≤ full ∧ full ≤ skips + segmentWeight src tmpl dst sc * (M+1)^2 := by
  let c := (M+1)^2
  obtain ⟨hp,hw⟩ := leaf _ M (cp_depth sc src) v fit
  let w := (physical (.cp sc src)).lenBoundT v
  have hw' : ∀ j, w j ≤ M := hw
  let x := (physical (dropsC sc tmpl i)).lenBoundT w
  have hx : ∀ j, x j ≤ M := (drops_bound sc tmpl M i w hw').2
  have tail := ((leaf _ M (cp_depth dst tmpl)).seq
    ((leaf _ M (mv_depth dst sc tmpl)).seq (leaf .nop M (by decide +kernel)))) x hx
  let tailCode := ofList [.cp dst tmpl,.mv dst sc tmpl]
  have ht : (physical tailCode).timeBoundT x ≤
      weight (.cp dst tmpl)*c + (weight (.mv dst sc tmpl)*c + weight .nop*c) := tail.1
  let skip := (physical (dropsC sc tmpl i)).timeBoundT w
  let copy := (physical (.cp sc src)).timeBoundT v
  let finish := (physical tailCode).timeBoundT x
  change skip ≤ copy + (skip + finish) ∧ copy + (skip + finish) ≤ skip + segmentWeight src tmpl dst sc * c
  change copy ≤ (compile (.cp sc src)).flat.tbC*c at hp
  change finish ≤ _ at ht
  constructor
  · omega
  · simp only [segmentWeight, Nat.add_mul,weight] at ht ⊢
    omega

/-- Even with the degree-eleven tape capacity of the front end, any of the
four segment reads of any layer has clock O(n²³). -/
theorem segment_degree (src tmpl dst sc : Fin 200) (idx : ℕ → ℕ) (hi : ∀ t, idx t ≤ t)
    (l : ℕ → Fin 352 → ℕ) (h : PolyCost (fun t => supB (l t)) 11) :
    PolyCost (fun t => (first 105 (compile (segC src tmpl dst sc (idx t))).flat).timeBoundT (l t)) 23 := by
  have ix := PolyCost.index.mono hi
  have time := ((PolyCost.const (segmentWeight src tmpl dst sc)).mul (ix.add (PolyCost.const 1))).mul
    ((h.add (PolyCost.const 1)).pow 2)
  exact time.mono fun t => (segment_bound src tmpl dst sc (idx t) (supB (l t)) (l t) (le_supB _)).1

/-- The first read in the first multiplication is fed the bounds left by the
actual decryptor prefix and the zero-traversal identity instruction. -/
theorem initial_segment_upper (S : ℕ) (hS : 0 < S) :
    let l t := (front S t).lenBoundT (frontInput S hS t)
    let start t := (traverse (dimensions (address S) (t+1)) (address S) t 0).lenBoundT (l t)
    PolyCost (fun t => (first 105 (compile (segC 62 77 120 121 0)).flat).timeBoundT (start t)) 22 := by
  intro l start
  have same t : start t = l t := by
    change Function.update (l t) 0 (l t 0) = l t
    exact Function.update_eq_self ..
  have space : PolyCost (fun t => supB (l t)) 11 := (front_bounds S hS).2
  apply ((PolyCost.const (segmentWeight 62 77 120 121)).mul
    ((space.add (PolyCost.const 1)).pow 2)).mono
  intro t
  rw [same]
  simpa only [Nat.zero_add,Nat.mul_one] using
    (segment_bound 62 77 120 121 0 _ (l t) (le_supB _)).1

end AdvancedEncryption.ExpLUT.LayerFamily.Address
