import MxxImplPEExpLUT.Core.Utils.Game.CompiledOracle
import MxxImplPEExpLUT.Core.Utils.Game.LayerCodes
import MxxImplPEExpLUT.Core.RingBTVW.Prog.Post
import MxxImplPEExpLUT.Core.RingBTVW.LayerHybridChain
import MxxImplPEExpLUT.Core.RingBTVW.LayerSetupCost
import SigabaNeoStd.Machines.Compose.GuardCost
import SigabaNeoStd.Machines.Compose.LinCost
import SigabaNeoStd.Lattices.RingLWEWord
import SigabaNeoStd.Machines.Prog.FrameParseX

namespace AdvancedEncryption.RingBTVW.LayerProgram.Hybrids
open SigabaNeo SigabaNeo.Tape SigabaNeo.Lattices RingLWEWord Family Fresh

set_option maxHeartbeats 1600000
set_option maxRecDepth 10000

private def neg : Step → Bool
  | .realFive => true
  | _ => false

/-- Decode the registered samples into the two contiguous rows consumed by the
hybrid computation. Hybrid five negates the first row. -/
noncomputable def decoder (S n : ℕ) (j : Step) : Machine :=
  let m := parameterIndex S n
  let K := modulusBits m
  let N := degree m
  let rows := (latticeParameters (S,j.hybrid) n).m
  XProg.decodeMX (neg j) K (2*rows*N*K) (encLen rows N K)

/-- Run law of the compiled decoder on every pair in the registry layout. -/
theorem decoder_run (S n : ℕ) (j : Step) :
    let m := parameterIndex S n
    let K := modulusBits m
    let N := degree m
    let rows := (latticeParameters (S,j.hybrid) n).m
    ∀ v : (Fin rows → Rg N K) × (Fin rows → Rg N K),
      (decoder S n j).run (encodeRing v) =
        PMF.pure (true :: ((List.finRange rows).flatMap (fun i =>
          (SigabaNeo.Encode.ringEnc N K).enc (if neg j then -v.1 i else v.1 i)) ++
          (List.finRange rows).flatMap fun i => (SigabaNeo.Encode.ringEnc N K).enc (v.2 i))) := by
  intro m K N rows v
  exact (XProg.run_decodeMX _ _ _ _ _ (length_encodeRing_le v)).trans
    (congrArg PMF.pure (decodeW_encodeRing v (neg j)))

/-- Every input on which the reduction must agree with its word test is covered
by the parser run law. The witness is a pair of rows over the submitted ring. -/
theorem decoder_on_support (S n : ℕ) (j : Step) (w : List Bool) :
    let par := latticeParameters (S,j.hybrid) n
    let m := parameterIndex S n
    let K := modulusBits m
    let N := degree m
    w ∈ (ModuleLWE.realLaw par.toModule).support ∪ (ModuleLWE.idealLaw par.toModule).support →
      ∃ v : (Fin par.m → Rg N K) × (Fin par.m → Rg N K), encodeRing v = w ∧
        (decoder S n j).run w = PMF.pure (true :: ((List.finRange par.m).flatMap (fun i =>
          (SigabaNeo.Encode.ringEnc N K).enc (if neg j then -v.1 i else v.1 i)) ++
          (List.finRange par.m).flatMap fun i => (SigabaNeo.Encode.ringEnc N K).enc (v.2 i))) := by
  intro par m K N h
  cases j <;> obtain ⟨v,rfl⟩ := AdvancedEncryption.RingBTVW.Prog.mem_range_encodeRing par h <;> exact ⟨v,rfl,decoder_run S n _ v⟩

theorem rowCount_degree (S : ℕ) (j : Step) :
    PolyCost (fun n => (latticeParameters (S,j.hybrid) n).m) 6 := by
  have col := (PolyCost.const 2).mul (digits_upper S)
  have five := (columns_upper S).add (col.add (col.add (PolyCost.const 1)))
  cases j <;> simp only [Step.hybrid,latticeParameters,params3,params5,Idx5,Fresh.Col,
    Fintype.card_sum,Fintype.card_prod,Fintype.card_fin,Fintype.card_unit]
  · exact col.weaken (by decide)
  · exact five
  · exact col.weaken (by decide)

attribute [local irreducible] PolyCost XProg.decodeMX

/-- Includes both the clock for the registry input bound and the 14-tape transition table. -/
theorem decoder_cost (S : ℕ) (j : Step) : PolyCost (fun n => (decoder S n j).cost) 34 := by
  let rows n := (latticeParameters (S,j.hybrid) n).m
  let N n := degree (parameterIndex S n)
  let K n := modulusBits (parameterIndex S n)
  let W n := 2*rows n*N n*K n
  let L n := encLen (rows n) (N n) (K n)
  have r : PolyCost rows 6 := rowCount_degree S j
  have a : PolyCost N 4 := ring_upper S
  have b : PolyCost K 2 := width_upper S
  have w : PolyCost W 12 := (((PolyCost.const 2).mul r).mul a).mul b
  have chunk := ((PolyCost.const 2).mul b).add (PolyCost.const 1)
  have l : PolyCost L 16 := (((PolyCost.const 2).mul ((r.mul a).mul
    (((PolyCost.const 2).mul (a.mul chunk)).add (PolyCost.const 1)))).add (PolyCost.const 1)).add ((r.mul a).mul chunk)
  have z := ((l.add b).add w).add (PolyCost.const 1)
  have step := ((PolyCost.const 4).mul z).add (PolyCost.const 12)
  have last := ((PolyCost.const 2).mul z).add (PolyCost.const 3)
  have time : PolyCost (fun n => (decoder S n j).time) 34 := by
    have clock := ((((PolyCost.const 2).mul l).add (PolyCost.const 2)).add ((chunk.mul step).add
      (((((PolyCost.const 2).mul (w.add (PolyCost.const 1))).add (PolyCost.const 1)).mul step).add
        (((PolyCost.const 14).mul (((PolyCost.const 2).mul (z.add (PolyCost.const 14))).add (PolyCost.const 5))).add
          (last.mul (((PolyCost.const 4).add ((PolyCost.const 25).mul l)).add (((PolyCost.const 4).mul l).mul b))))))).add
      (((PolyCost.const 2).mul z).add (PolyCost.const 2))
    exact clock.mono (fun n => XProg.time_decodeMX_le (neg j) (K n) (W n) (L n))
  let exponent n := K n+W n+1
  have exp := (b.add w).add (PolyCost.const 1)
  have states : PolyCost (fun n => (decoder S n j).states) 12 := by
    apply (((PolyCost.const 2).mul (((PolyCost.const 195).mul exp).add (PolyCost.const 36))).add (PolyCost.const 7000)).mono
    intro n
    apply XProg.states_decodeMX_le (m := exponent n)
    · exact (show K n ≤ exponent n by dsimp [exponent]; omega).trans_lt (Nat.lt_two_pow_self)
    · exact (show W n+1 ≤ exponent n by dsimp [exponent]; omega).trans_lt (Nat.lt_two_pow_self)
  have table : PolyCost (fun n => (decoder S n j).descLen) 24 := by
    have h := ((((PolyCost.const 6).mul states).mul (PolyCost.const (3^14))).mul (PolyCost.const 1)).mul
      ((PolyCost.const 60).add states.size)
    apply h.mono
    intro n
    simp only [Machine.descLen,Machine.entryBits,show (decoder S n j).tapes = 14 from XProg.tapes_decodeMX ..]
    exact Nat.le_refl _
  exact time.add table

abbrev Rows (S n : ℕ) (j : Step) :=
  let m := parameterIndex S n
  Fin (latticeParameters (S,j.hybrid) n).m → Rg (degree m) (modulusBits m)

/-- Input layout of the row test, after the registered instance parser. -/
noncomputable def rowWord (S n : ℕ) (j : Step) (v : Rows S n j × Rows S n j) : List Bool :=
  let m := parameterIndex S n
  let enc := (SigabaNeo.Encode.ringEnc (degree m) (modulusBits m)).enc
  let rows := List.finRange (latticeParameters (S,j.hybrid) n).m
  true :: (rows.flatMap (fun i => enc (if neg j then -v.1 i else v.1 i)) ++
    rows.flatMap fun i => enc (v.2 i))

abbrev rowCodes {S n : ℕ} (hS : 0 < S) {σ : Type} {width : ℕ} (enc : Encode.FixedEnc σ width) :=
  PE.Generic.layerCodes (n := n) hS enc

/-- The eight-tape postprocessor encodes the observation at the growing attribute width. -/
theorem row_post_run {S n : ℕ} (hS : 0 < S) {σ : Type} {width : ℕ} (enc : Encode.FixedEnc σ width)
    (T E : ℕ) (o : List Bool) (st : List Bool × PE.Generic.GState (PE.BranchingProgram.Growing.univ S hS n) σ)
    (ho : o.length ≤ T) (ok : PE.Generic.PostOK (rowCodes hS enc) E st) :
    (PE.Generic.Post T E (8*n) 1).run (Inline.pairOut o ((rowCodes hS enc).encState st)) =
      PMF.pure (PE.Generic.postG (PE.Generic.obs (o,st.2))) :=
  PE.Generic.run_post (rowCodes hS enc) T E o st ho ok

/-- The challenger law before the final distinguisher, for a pair of decoded rows. -/
noncomputable def rowObservations {S : ℕ} (hS : 0 < S) (t : ℕ) (A : Machine 3)
    (j : Step) (v : Rows S (t+1) j × Rows S (t+1) j) :
    PMF (List Bool × Option (PE.BranchingProgram.Growing.univ S hS (t+1)).Attr ×
      Option (PE.BranchingProgram.Growing.univ S hS (t+1)).Msg × Bool) :=
  let m := parameterIndex S (t+1)
  let e := AdvancedEncryption.RingBTVW.Prog.enumFin (Fresh.Col (digits m))
  let f := AdvancedEncryption.RingBTVW.Prog.enumFin (Idx5 (Fin (columns m)) (digits m))
  match j, v with
  | .realThree, z => jointGame hS t A fun x => F3 (S := S) t x (split3 (z.1 ∘ e,z.2 ∘ e))
  | .realFive, z => jointGame hS t A fun x => F5 (S := S) t x (split5 (z.1 ∘ f,z.2 ∘ f))
  | .idealThree, z => jointGame hS t A fun x => FI (S := S) t x (split3 (z.1 ∘ e,z.2 ∘ e))

attribute [local irreducible] jointGame PE.Generic.guardedOutput F3 F5 FI split3 split5

/-- Appending the actual guarded distinguisher implements the Boolean experiment on
each decoded row pair. The challenger machine is independent of the distinguisher. -/
theorem guarded_row_test {S : ℕ} (hS : 0 < S) (t : ℕ) (A : Machine 3) (D M : Machine)
    (j : Step) (v : Rows S (t+1) j × Rows S (t+1) j)
    (law : M.run (rowWord S (t+1) j v) = (rowObservations hS t A j v).map
      (PE.Generic.postG (U := PE.BranchingProgram.Growing.univ S hS (t+1)))) :
    (M.andThenGuard D).run (rowWord S (t+1) j v) [true] =
      wordTest hS t A D j (encodeRing v) true := by
  have exp : wordTest hS t A D j (encodeRing v) =
      (rowObservations hS t A j v).bind (PE.Generic.guardedOutput (U := PE.BranchingProgram.Growing.univ S hS (t+1)) D) := by
    cases j <;> unfold wordTest <;> dsimp only <;> erw [wordDist_encode] <;> rfl
  rw [Machine.run_andThenGuard,law,PMF.bind_map,exp,PMF.bind_apply,PMF.bind_apply]
  exact tsum_congr fun o => congrArg (_ * ·) (PE.Generic.guardedObservation_accept (U := PE.BranchingProgram.Growing.univ S hS (t+1)) D o)

/-- Compose the registered input parser with a test on the two decoded rows. -/
noncomputable def rowReduction (S n : ℕ) (j : Step) (test : Machine) : Machine :=
  (decoder S n j).andThenLin test

/-- On either registered law, the second machine receives the complete row encoding.
The parser contributes no randomness and hybrid five uses the negated first row. -/
theorem rowReduction_on_support (S n : ℕ) (j : Step) (test : Machine) (w : List Bool) :
    let par := latticeParameters (S,j.hybrid) n
    w ∈ (ModuleLWE.realLaw par.toModule).support ∪ (ModuleLWE.idealLaw par.toModule).support →
      ∃ v : Rows S n j × Rows S n j, encodeRing v = w ∧
        (rowReduction S n j test).run w = test.run (rowWord S n j v) := by
  intro par hw
  obtain ⟨v,eq,run⟩ := decoder_on_support S n j w hw
  exact ⟨v,eq,by rw [rowReduction,Machine.run_andThenLin,run,PMF.pure_bind,rowWord]⟩

/-- One polynomial overhead covers all three reductions, independent of the row test. -/
theorem rowReduction_cost (S : ℕ) :
    ∃ C : ℕ → ℕ, PolyCost C 34 ∧ ∀ n j test, (rowReduction S n j test).cost ≤ C n * test.cost := by
  let C n := 500000 * ((decoder S n .realThree).cost +
    (decoder S n .realFive).cost + (decoder S n .idealThree).cost)
  refine ⟨C,(PolyCost.const 500000).mul (((decoder_cost S .realThree).add
    (decoder_cost S .realFive)).add (decoder_cost S .idealThree)),?_⟩
  intro n j test
  apply (Machine.cost_andThenLin_le_mul (decoder S n j) test).trans
  change _ ≤ (500000 * _) * _
  apply Nat.mul_le_mul_right
  apply Nat.mul_le_mul_left
  cases j <;> omega

end AdvancedEncryption.RingBTVW.LayerProgram.Hybrids
