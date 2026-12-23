import MxxImplPEExpLUT.Core.RingBTVW.LayerProgram
import MxxImplPEExpLUT.Core.Utils.Gates.Eval
import SigabaNeoStd.Machines.GatesSLP
import SigabaNeoStd.Lattices.Homomorphic.RegProg

/-! The unary destination/operand stream consumed by the register evaluator. Each gate owns
one slot. Two final NANDs place the selected Boolean in the last instruction's destination. -/

namespace AdvancedEncryption.RingBTVW.LayerProgram

open SigabaNeo SigabaNeo.Lattices PE.BranchingProgram

private def src {ι : Type} (W used : ℕ) (fits : used ≤ W) : Wire ι → Src ι W
  | .one => .one
  | .input i => .input i
  | .gate j => if h : j < used then .reg ⟨j,h.trans_le fits⟩ else .one

private def instructions {ι : Type} (W : ℕ) :
    (p : SLP ι) → (k : ℕ) → k+p.length ≤ W → RP ι W
  | [], _, _ => []
  | g::gs, k, h =>
    ⟨⟨k, by simp only [List.length_cons] at h; omega⟩, src W k (by omega) g.a, src W k (by omega) g.b⟩ ::
      instructions W gs (k+1) (by simp only [List.length_cons] at h; omega)

private theorem instructions_length {ι} (W) (p : SLP ι) (k h) :
    (instructions W p k h).length = p.length := by
  induction p generalizing k with
  | nil => rfl
  | cons g gs ih => simp only [instructions, List.length_cons, ih]

private theorem src_value {ι α} (inp : ι → α) (one : α) (W : ℕ)
    (acc : List α) (h : acc.length ≤ W) (w : Wire ι) :
    (src W acc.length h w).val inp one (fun r => acc.getD r.val one) = SLP.wireVal inp one acc w := by
  cases w with
  | one | input => rfl
  | gate j =>
    simp only [src, SLP.wireVal]
    split
    · rfl
    · change one = acc.getD j one
      rw [List.getD_eq_default _ _ (by omega)]

private theorem run_instructions {ι α} (inp : ι → α) (one : α) (op : α → α → α)
    (W : ℕ) (p : SLP ι) (acc : List α) (h : acc.length+p.length ≤ W) :
    RP.run inp one op (instructions W p acc.length h) (fun r => acc.getD r.val one) =
      fun r => (SLP.run inp one op p acc).getD r.val one := by
  induction p generalizing acc with
  | nil => rfl
  | cons g gs ih =>
    let a := op (SLP.wireVal inp one acc g.a) (SLP.wireVal inp one acc g.b)
    have hW : acc.length < W := by simp only [List.length_cons] at h; omega
    have hu : Function.update (fun r : Fin W => acc.getD r.val one) ⟨acc.length,hW⟩ a =
        fun r => (acc++[a]).getD r.val one := by
      funext r
      by_cases he : r.val = acc.length
      · have hr : r = ⟨acc.length,hW⟩ := Fin.ext he
        subst r
        simp
      · rw [Function.update_of_ne (by intro eq; exact he (congrArg Fin.val eq))]
        by_cases hl : r.val < acc.length
        · rw [List.getD_eq_getElem _ _ hl, List.getD_eq_getElem _ _ (by simp; omega),
            List.getElem_append_left hl]
        · rw [List.getD_eq_default _ _ (by omega), List.getD_eq_default _ _ (by simp; omega)]
    simp only [instructions, RP.run_cons, src_value inp one W acc hW.le, SLP.run]
    rw [hu]
    simpa [a, List.length_append] using ih (acc++[a]) (by simp only [List.length_cons] at h; simp; omega)

private def padded {ι} (f : SLP ι × Wire ι) : SLP ι :=
  f.1 ++ [⟨f.2,f.2⟩, ⟨.gate f.1.length,.gate f.1.length⟩]

def registers {S n} (hS : 0 < S) (F : Growing.Program S n) :=
  let p := padded (compile hS n F)
  instructions p.length p 0 (by simp)

def outputReg {S n} (hS : 0 < S) (F : Growing.Program S n) :
    Fin (padded (compile hS n F)).length :=
  ⟨(compile hS n F).1.length+1, by simp [padded]⟩

theorem registers_length {S t} (hS : 0 < S) (F : Growing.Program S (t+1)) :
    (registers hS F).length = 3+(t+1)*(S*1020) := by
  rw [registers, instructions_length]
  simp [padded, compile_length]; omega

theorem registers_bound {S n} (hS : 0 < S) (F : Growing.Program S n) :
    (registers hS F).length ≤ 3+n*(S*1020) := by
  cases n with
  | zero =>
    simp only [registers, instructions_length, padded, List.length_append, List.length_cons,
      List.length_nil, Nat.zero_mul, Nat.add_zero]
    have := empty_length hS F
    omega
  | succ t => exact (registers_length hS F).le

private theorem instructions_last {ι} (W) (p : SLP ι) (k h) (nonempty : p ≠ []) :
    ∃ ins, (instructions W p k h).getLast? = some ins ∧ ins.dst.val+1 = k+p.length := by
  induction p generalizing k with
  | nil => contradiction
  | cons g gs ih =>
    cases gs with
    | nil => exact ⟨_, rfl, rfl⟩
    | cons j js =>
      obtain ⟨ins, hl, hd⟩ := ih (k+1) (by simp at h ⊢; omega) (by simp)
      refine ⟨ins, ?_, ?_⟩
      · simpa only [instructions, List.getLast?_cons_cons] using hl
      · simp only [List.length_cons] at hd ⊢; omega

theorem last_output {S n} (hS : 0 < S) (F : Growing.Program S n) :
    ∃ ins, (registers hS F).getLast? = some ins ∧ ins.dst = outputReg hS F := by
  let p := padded (compile hS n F)
  obtain ⟨ins,hl,hd⟩ := instructions_last p.length p 0 (by simp) (by simp [p,padded])
  refine ⟨ins,hl,Fin.ext ?_⟩
  change ins.dst.val = (compile hS n F).1.length+1
  simp only [p,padded,List.length_append,List.length_cons,List.length_nil,Nat.zero_add] at hd
  omega

theorem registers_eval {S n} (hS : 0 < S) (F : Growing.Program S n) (x : Growing.Attribute n) :
    RP.run (inputBits x) true (fun a b => !(a && b)) (registers hS F)
        (fun _ => true) (outputReg hS F) = Growing.output hS n F x := by
  let f := compile hS n F
  let op := fun a b : Bool => !(a && b)
  have h := congrFun (run_instructions (inputBits x) true op (padded f).length (padded f) []
    (by simp)) (outputReg hS F)
  change _ = _ at h
  rw [← compile_eval hS n F x]
  apply h.trans
  let v := SLP.values (inputBits x) true op f.1
  let bit := SLP.wireVal (inputBits x) true v f.2
  have hv : v.length = f.1.length := SLP.length_values ..
  change (SLP.run _ _ _ (padded f) []).getD (f.1.length+1) true = bit
  rw [padded, SLP.run_append]
  change ((v ++ [op bit bit]) ++ [op ((v++[op bit bit]).getD f.1.length true)
      ((v++[op bit bit]).getD f.1.length true)]).getD (f.1.length+1) true = bit
  rw [← hv]
  simp [op]

/-- Predicate of the output register used by the homomorphic key and ciphertext evaluators. -/
def registerPredicate {S n} (hS : 0 < S) (F : Growing.Program S n) :=
  RP.pred (registers hS F) (outputReg hS F)

theorem registerPredicate_eval {S n} (hS : 0 < S) (F : Growing.Program S n) (x : Growing.Attribute n) :
    SLP.evalBool (inputBits x) (registerPredicate hS F).1 (registerPredicate hS F).2 =
      Growing.output hS n F x :=
  (RP.valueOf_pred _ _ _ _ _).trans (registers_eval hS F x)

theorem registerPredicate_depth {S t} (hS : 0 < S) (F : Growing.Program S (t+1)) :
    SLP.depth (registerPredicate hS F).1 (registerPredicate hS F).2 ≤ 3+(t+1)*(S*1020) := by
  apply (SLP.depth_le_length ..).trans
  exact ((RP.length_pred ..).trans (registers_length hS F)).le

/-- Serialize the selected register for the PE public predicate evaluator. -/
def predicateWord {S n} (hS : 0 < S) (F : Growing.Program S n) :=
  let (p,w) := registerPredicate hS F
  let neg := SLP.notW p w
  SigabaNeo.unparse (SigabaNeo.predGates neg.1 neg.2)

theorem predicateWord_eval {S n} (hS : 0 < S) (F : Growing.Program S n) (x : Growing.Attribute n) :
    SigabaNeo.evalGates (Growing.encAttribute n x, SigabaNeo.parse (predicateWord hS F)) =
      Growing.output hS n F x := by
  rw [← input_encoding, predicateWord, SigabaNeo.parse_unparse, SigabaNeo.evalGates_predGates]
  let p := (registerPredicate hS F).1
  let w := (registerPredicate hS F).2
  have valid : SLP.Valid p w := by
    apply (RP.inv_toSLPAux (inputBits x) true (fun a b => !(a && b))
      (registers hS F) [] (fun _ => .one) (fun _ => true)
      ⟨fun _ => rfl, fun _ => trivial⟩).2 (outputReg hS F)
  have hm := (SLP.notW_spec (inputBits x) p w valid).value
  change (!(SLP.bv (inputBits x) (SLP.notW p w).1 (SLP.notW p w).2)) = _
  rw [hm, Bool.not_not]
  exact registerPredicate_eval hS F x

theorem authorized {S n L} (hS : 0 < S) (F : Growing.Program S n) (x : Growing.Attribute n)
    (p : PE.Params) (impl : SigabaNeo.Impl PE.sig) (h : impl.machine .eval = PE.Gates.evalMachine L)
    (fits : (SigabaNeo.encodeTuple [PE.paramsWord (Growing.univ S hS n) p,
      predicateWord hS F, Growing.encAttribute n x]).length ≤ L) :
    PE.Authorized (U := Growing.univ S hS n) p impl (predicateWord hS F) x ↔
      Growing.output hS n F x = false := by
  apply (PE.Gates.authorized_iff (U := Growing.univ S hS n) p impl h (predicateWord hS F) x).trans
  exact ⟨fun hh => (predicateWord_eval hS F x).symm.trans hh.2,
    fun hh => ⟨fits, (predicateWord_eval hS F x).trans hh⟩⟩

/-- The key evaluator skips the leading format bit and consumes the instruction triples. -/
def blockWord {S n} (hS : 0 < S) (F : Growing.Program S n) (width : ℕ) :=
  false :: RP.rpW width (registers hS F)

theorem blockWord_length {S t width} (hS : 0 < S) (F : Growing.Program S (t+1))
    (hw : (t+1)*8+1+(padded (compile hS (t+1) F)).length ≤ width) :
    (blockWord hS F width).length = 1+3*width*(3+(t+1)*(S*1020)) := by
  simp only [blockWord, List.length_cons, RP.length_rpW hw, registers_length]
  ring

/-- Register triples emitted for consecutive gates, with the first destination at slot d. -/
def gateRecords (W : ℕ) : ℕ → GateList → List Bool
  | _, [] => []
  | d, (a,b)::gs => RP.unary W d ++ RP.unary W a ++ RP.unary W b ++ gateRecords W (d+1) gs

private theorem idx_src {n W used} (fits : used ≤ W) (m : Fin W → Wire (Fin n))
    (hm : ∀ r, r.val < used → m r = .gate r.val) (w : Wire (Fin n)) :
    wireIdx n ((src W used fits w).wire m) = (src W used fits w).slot := by
  cases w with
  | one => rfl
  | input i => simp [src,Src.wire,wireIdx,Src.slot,Nat.add_comm]
  | gate j =>
    simp only [src]
    split
    · rename_i hj
      simp [Src.wire,hm ⟨j,hj.trans_le fits⟩ hj,wireIdx,Src.slot,Nat.add_comm 1 n]
    · rfl

private theorem records_aux {n W} (A : ℕ) (p : SLP (Fin n)) (acc : SLP (Fin n))
    (bound : acc.length+p.length ≤ W) (m : Fin W → Wire (Fin n))
    (hm : ∀ r, r.val < acc.length → m r = .gate r.val) :
    let rp := instructions W p acc.length bound
    ∃ tail, (RP.toSLPAux rp (acc,m)).1 = acc ++ tail ∧
      RP.rpW A rp = gateRecords A (n+1+acc.length) (toGates n tail) := by
  induction p generalizing acc m with
  | nil => exact ⟨[],by simp [instructions,RP.toSLPAux],rfl⟩
  | cons g gs ih =>
    let dst : Fin W := ⟨acc.length,by simp only [List.length_cons] at bound; omega⟩
    let a := src W acc.length (by omega) g.a
    let b := src W acc.length (by omega) g.b
    let gate : Gate (Fin n) := ⟨a.wire m,b.wire m⟩
    let next := acc ++ [gate]
    let regs := Function.update m dst (.gate acc.length)
    have sz : next.length = acc.length+1 := by simp [next]
    have inv (r : Fin W) (hr : r.val < next.length) : regs r = .gate r.val := by
      by_cases eq : r = dst
      · subst r; simp [regs,dst]
      · have ne : r.val ≠ acc.length := fun e => eq (Fin.ext e)
        rw [show regs r = m r from Function.update_of_ne eq _ _]
        exact hm _ (by omega)
    obtain ⟨tail,ht,hw⟩ := ih next (by simp only [List.length_cons] at bound; omega) regs inv
    simp only [sz] at ht hw
    refine ⟨gate::tail,?_,?_⟩
    · change (RP.toSLPAux (instructions W gs (acc.length+1) _) (next,regs)).1 = acc ++ gate::tail
      rw [ht]; simp [next]
    · rw [show instructions W (g::gs) acc.length bound =
          ⟨dst,a,b⟩ :: instructions W gs (acc.length+1) _ from rfl,RP.rpW_cons,hw]
      simp only [toGates,List.map_cons,gateRecords,gate,a,b,idx_src _ m hm]
      simp [RP.regSlot,dst,Nat.add_assoc]

/-- Recover the exact key evaluator stream from the gate list of the public predicate's
underlying SLP. All gate destinations are consecutive, and every operand uses its wire index. -/
theorem records_registers {S n} (hS : 0 < S) (F : Growing.Program S n) (W : ℕ) :
    gateRecords W (n*8+1) (toGates (n*8) (registerPredicate hS F).1) =
      RP.rpW W (registers hS F) := by
  let p := padded (compile hS n F)
  obtain ⟨tail,ht,hw⟩ := records_aux (W := p.length) W p [] (by simp) (fun _ => .one)
    (fun r h => False.elim (Nat.not_lt_zero _ h))
  change gateRecords W _ (toGates _ (RP.toSLPAux (instructions p.length p 0 _) ([],fun _ => .one)).1) = _
  simp only [List.length_nil,List.nil_append,Nat.add_zero] at ht hw
  rw [ht]
  exact hw.symm

/-- Unary register operands have one position per input, the constant, and each gate. -/
def operandWidth (S n : ℕ) := n*8 + 1 + (3+n*(S*1020))

theorem registers_fit {S n} (hS : 0 < S) (F : Growing.Program S n) :
    n*8+(padded (compile hS n F)).length ≤ operandWidth S n := by
  have h := registers_bound hS F
  rw [registers, instructions_length] at h
  unfold operandWidth
  omega

def encodedRegisters {S n} (hS : 0 < S) (F : Growing.Program S n) :=
  blockWord hS F (operandWidth S n)

/-- The serialized stream used for a nonempty predicate has quadratic length at fixed S. -/
theorem encodedRegisters_length {S t} (hS : 0 < S) (F : Growing.Program S (t+1)) :
    (encodedRegisters hS F).length =
      (3*(8+S*1020)*(S*1020))*(t+1)^2 + (72+21*(S*1020))*(t+1) + 37 := by
  have hp : (padded (compile hS (t+1) F)).length = 3+(t+1)*(S*1020) := by
    simp [padded, compile_length]; omega
  unfold encodedRegisters
  rw [blockWord_length hS F (by rw [hp]; rfl)]
  unfold operandWidth
  ring

end AdvancedEncryption.RingBTVW.LayerProgram
