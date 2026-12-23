import MxxImplPEExpLUT.Core.RingBTVW.LayerReductionDecoder
import MxxImplPEExpLUT.Core.RingBTVW.LayerDecryptionCost
import MxxImplPEExpLUT.Core.RingBTVW.Prog.PostSize

namespace AdvancedEncryption.RingBTVW.LayerProgram.Hybrids

open SigabaNeo SigabaNeo.Encode Family PE.BranchingProgram
open PE.Generic

set_option maxHeartbeats 1600000
set_option maxRecDepth 12000

private abbrev index (S n : ℕ) := parameterIndex S n
private noncomputable abbrev cfg (S n : ℕ) := config (index S n) (predicateBound S n)

/-- Before selection the handler stores the two tagged, decoded sample rows. -/
def rowBits (S n : ℕ) (j : Step) : ℕ :=
  let m := index S n
  1 + 2*(latticeParameters (S,j.hybrid) n).m*(degree m*modulusBits m)

theorem rowWord_length (S n : ℕ) (j : Step) (v : Rows S n j × Rows S n j) :
    (rowWord S n j v).length = rowBits S n j := by
  unfold rowWord rowBits
  simp [List.length_flatMap,FixedEnc.length,List.map_const']
  ring

/-- The selected secret in the joint-view game is exactly a public key and a base ciphertext. -/
noncomputable abbrev jointCodec (S n : ℕ) :=
  (publicCodec n (digit_capacity (index S n)) (cfg S n)).prod
    (Encryption.ciphertextCodec (digit_capacity (index S n)) (cfg S n) n)

noncomputable abbrev jointCodes (S n : ℕ) (hS : 0 < S) := rowCodes (n := n) hS (jointCodec S n)

/-- A single bound for either phase of the actual handler layout. -/
noncomputable def rowStateBits (S n : ℕ) (hS : 0 < S) (j : Step) :=
  stateBound (jointCodes S n hS) (rowBits S n j)

attribute [local irreducible] PolyCost

theorem joint_width_degree (S : ℕ) (hS : 0 < S) : PolyCost (fun n => RingBTVW.Prog.fixLen (jointCodec S n)) 17 := by
    apply (Decryption.input_degree S hS).mono
    intro n
    let m := index S n
    let p := RingBTVW.Prog.fixLen (publicCodec n (digit_capacity m) (cfg S n))
    let c := RingBTVW.Prog.fixLen (Encryption.ciphertextCodec (digit_capacity m) (cfg S n) n)
    change p+c ≤ (2*_+1)+((2*(p+_)+1)+((2*_+1)+(2*c+1)))
    omega

theorem row_state_degree (S : ℕ) (hS : 0 < S) (j : Step) :
    PolyCost (fun n => rowStateBits S n hS j) 17 := by
  have rows := rowCount_degree S j
  have r := (PolyCost.const 1).add (((PolyCost.const 2).mul rows).mul ((ring_upper S).mul (width_upper S)))
  have widths := joint_width_degree S hS
  have attr := (PolyCost.const 8).mul PolyCost.index
  exact r.max ((((PolyCost.const 1).add attr).add widths).add (PolyCost.const 3))

/-- The parser output itself initializes every hybrid challenger, with no extra
encoding or padding between the two machines. -/
theorem initial_row_state {S n : ℕ} (hS : 0 < S) (j : Step) (v : Rows S n j × Rows S n j) :
    let st : List Bool × GState (Growing.univ S hS n) _ := (rowWord S n j v,{})
    (jointCodes S n hS).encState st = rowWord S n j v ∧
      InvS (fun w => ∃ u, rowWord S n j u = w) (rowBits S n j) (fun _ => True) st :=
  ⟨rfl,⟨v,rfl⟩,(rowWord_length S n j v).le,by simp [rowWord],Or.inl rfl⟩

/-- The compiled postprocessor needs no separate size hypothesis once the row handlers
maintain their invariant. Its state bound depends only on the scheme parameters. -/
theorem run_joint_post {S n : ℕ} (hS : 0 < S) (j : Step) (T : ℕ) (o : List Bool)
    (st : List Bool × GState (Growing.univ S hS n) _) (ho : o.length ≤ T)
    (inv : InvS (fun w => ∃ v, rowWord S n j v = w) (rowBits S n j) (fun _ => True) st) :
    (Post T (rowStateBits S n hS j) (8*n) 1).run
      (Inline.pairOut o ((jointCodes S n hS).encState st)) =
      PMF.pure (postG (obs (o,st.2))) :=
  row_post_run hS (jointCodec S n) _ _ o st ho
    (postOK_of_invS _ inv (length_encState_le inv))

/-- Public-key component of all three row challengers. Tape zero initially holds
the concatenated public key and ciphertext. The program extracts the first field
and clears its auxiliary tape before returning. -/
def readPublic (width : ℕ) : Tape.Prog 3 :=
  .seq (Tape.Prog.moveFront width 0 1 2) (.seq (.prim (.copy 0 1)) (.prim (.clear 1)))

theorem read_public_word (p c : List Bool) :
    (readPublic p.length).law (Tape.io2 (R := 1) (p++c) [] []) = PMF.pure (Tape.io2 p [] []) := by
  rw [readPublic,Tape.Prog.law_seq_pure (Tape.Prog.law_moveFront _ (by decide) (by decide) (by decide) _ rfl),
    Tape.Prog.law_seq_pure (Tape.Prog.law_prim _ _),Tape.Prog.law_prim]
  congr 1
  funext i
  fin_cases i <;> simp [Tape.Prim.apply,Tape.io2]

theorem read_public_law (S n : ℕ) (v) :
    let pub := publicCodec n (digit_capacity (index S n)) (cfg S n)
    (readPublic (RingBTVW.Prog.fixLen pub)).law (Tape.io2 (R := 1) ((jointCodec S n).enc v) [] []) =
      PMF.pure (Tape.io2 (pub.enc v.1) [] []) := by
  intro pub
  have h := read_public_word (pub.enc v.1)
    ((Encryption.ciphertextCodec (digit_capacity (index S n)) (cfg S n) n).enc v.2)
  rw [pub.length] at h
  exact h

theorem read_public_bounds (width input : ℕ) :
    (readPublic width).lenBoundT (Tape.io2 input 0 0) = Tape.io2 width 0 0 ∧
    (readPublic width).timeBoundT (Tape.io2 input 0 0) ≤
      (3*width+3)*(2*(input+(3*width+3))+5) := by
  constructor
  · have move := Tape.Prog.lenBoundT_moveFront width
        (by decide : (0 : Fin 3) ≠ 1) (by decide : (0 : Fin 3) ≠ 2) (by decide : (1 : Fin 3) ≠ 2)
        (Tape.io2 input 0 0) rfl
    funext i
    fin_cases i <;> simp [readPublic,Tape.Prog.lenBoundT,Tape.Prim.lenT,move,Tape.io2]
  · have h := Tape.Prog.timeBoundT_le_pcount (readPublic width)
        ⟨Tape.Prog.loopFree_moveFront ..,trivial,trivial⟩ (Tape.io2 input 0 0)
        (M := input) (by intro i; fin_cases i <;> simp [Tape.io2])
    simpa [readPublic,Tape.Prog.pcount,Nat.add_assoc] using h

/-- The public-key projection takes polynomial time on the selected joint secret,
including scans of its ciphertext suffix. -/
theorem read_public_clock (S : ℕ) (hS : 0 < S) :
    let width n := RingBTVW.Prog.fixLen (publicCodec n (digit_capacity (index S n)) (cfg S n))
    let input n := RingBTVW.Prog.fixLen (jointCodec S n)
    PolyCost (fun n => (readPublic (width n)).timeBoundT (Tape.io2 (input n) 0 0)) 34 := by
  intro width input
  have wi : PolyCost input 17 := joint_width_degree S hS
  have wp : PolyCost width 17 := wi.mono fun n => Nat.le_add_right ..
  let prim := ((PolyCost.const 3).mul wp).add (PolyCost.const 3)
  exact (prim.mul (((PolyCost.const 2).mul (wi.add prim)).add (PolyCost.const 5))).mono
    fun n => (read_public_bounds (width n) (input n)).2

private theorem post_count (a b : ℕ) : postPc a b = 6*(a+b)+28 := by
  simp [postPc,postRest,caseA,caseB,goodB,badB,appendFR,Tape.Prog.pcount,Tape.Prog.pcount_iter]
  ring

/-- Polynomial majorant for the postprocessing slope, intercept and transition table. -/
theorem post_coefficients {d : ℕ} (hd : 1 ≤ d) {E attr : ℕ → ℕ}
    (cap : PolyCost E d) (a : PolyCost attr 1) :
    PolyCost (fun n => postA (E n) (attr n) 1 + (Post 0 (E n) (attr n) 1).cost) (d+d) := by
  let zero n := Post 0 (E n) (attr n) 1
  have pc : PolyCost (fun n => postPc (attr n) 1) 1 := by
    simp only [post_count]
    exact ((PolyCost.const 6).mul (a.add (PolyCost.const 1))).add (PolyCost.const 28)
  have slope : PolyCost (fun n => postA (E n) (attr n) 1) d :=
    ((((PolyCost.const 19).add ((PolyCost.const 28).mul cap)).add ((PolyCost.const 4).mul pc))).weaken (by omega)
  have intercept : PolyCost (fun n => (zero n).time) (d+d) := by
    change PolyCost (fun n => postClock 0 (E n) (attr n) 1) _
    unfold postClock postProgTime postM
    apply PolyCost.weaken
    · with_reducible
        repeat' first | exact cap | exact pc | exact PolyCost.const _ | apply PolyCost.add | apply PolyCost.mul
    · omega
  have states : PolyCost (fun n => (zero n).states) 1 := by
    simp only [zero,states_post_eq]
    exact (PolyCost.const 1546).add ((PolyCost.const 288).mul (a.add (PolyCost.const 1)))
  have full := Machine.polyCost_bitLength (M := zero) (k := 8) (fun _ => rfl) intercept states
  exact (slope.add full).weaken (by omega)

/-- Clock and description of the postprocessor for any polynomial state capacity and
linearly sized attribute. The coefficient is uniform over adversaries. -/
theorem post_cost_of_capacity {d : ℕ} (hd : 1 ≤ d) {E attr : ℕ → ℕ}
    (cap : PolyCost E d) (a : PolyCost attr 1) :
    ∃ B : ℕ → ℕ, PolyCost B (d+d) ∧ ∀ n (A : Machine 3),
      (Post A.time (E n) (attr n) 1).cost ≤ B n*A.cost := by
  let zero n := Post 0 (E n) (attr n) 1
  refine ⟨_,post_coefficients hd cap a,fun n A => ?_⟩
  have split : (Post A.time (E n) (attr n) 1).cost = postA (E n) (attr n) 1*A.time+(zero n).cost := by
    simp only [zero,Machine.cost,time_post,Nat.mul_zero,Nat.zero_add,Nat.add_assoc]
    rw [descLen_post A.time 0 (E n) (E n)]
  rw [split,Nat.add_mul]
  exact Nat.add_le_add (Nat.mul_le_mul_left _ (Nat.le_add_right ..)) (Nat.le_mul_of_pos_right _ A.one_le_cost)

theorem joint_post_cost (S : ℕ) (hS : 0 < S) (j : Step) :
    ∃ B : ℕ → ℕ, PolyCost B 34 ∧ ∀ n (A : Machine 3),
      (Post A.time (rowStateBits S n hS j) (8*n) 1).cost ≤ B n*A.cost :=
  post_cost_of_capacity (by decide : 1 ≤ 17) (row_state_degree S hS j)
    ((PolyCost.const 8).mul PolyCost.index)

end AdvancedEncryption.RingBTVW.LayerProgram.Hybrids
