import MxxImplPEExpLUT.Core.RingBTVW.LayerRegisterAgreement

/-! Read the homomorphic predicate from the word passed to the public evaluator. -/
namespace AdvancedEncryption.RingBTVW.LayerProgram

open SigabaNeo SigabaNeo.Lattices PE.BranchingProgram

private theorem decodeWire {k} (w : Wire (Fin k)) : ofIdx k (wireIdx k w) = w := by
  cases w with
  | one => rfl
  | input i =>
    have h := i.isLt
    simp [wireIdx, ofIdx, Nat.add_comm 1 i.val, h]
  | gate i =>
    simp [wireIdx, ofIdx, Nat.add_assoc, Nat.add_comm 1 (k+i)]

private theorem decodeGates {k} (p : SLP (Fin k)) : fromGates k (toGates k p) = p := by
  induction p with
  | nil => rfl
  | cons g gs ih =>
    cases g
    simp only [fromGates, toGates, List.map_cons, decodeWire] at *
    exact congrArg (_ :: ·) ih

/-- A public predicate ends in two negations. The first one's right operand
is the output wire of the homomorphic predicate. -/
def decodePredicate (n : ℕ) (C : List Bool) : Option (SLP (Input n) × Wire (Input n)) :=
  match (fromGates (n*8) (parse C)).reverse with
  | _ :: output :: rev => some (rev.reverse, output.b)
  | _ => none

theorem decode_predicateWord {S n} (hS : 0 < S) (F : Growing.Program S n) :
    decodePredicate n (predicateWord hS F) = some (registerPredicate hS F) := by
  unfold predicateWord
  generalize registerPredicate hS F = result
  rcases result with ⟨p,w⟩
  simp [decodePredicate, parse_unparse, predGates, decodeGates, SLP.notW, SLP.addNand]

/-- At positive depth the circuit and its output are taken from the executable register front end. -/
private def dispatch (S : ℕ) (n : ℕ) (C : List Bool) : Option (SLP (Input n) × Wire (Input n)) :=
  match n with
  | 0 => decodePredicate 0 C
  | t+1 => some (RegisterExecution.decoded S (t+1) C).predicate

private theorem dispatch_compiled {S n} (hS : 0 < S) (F : Growing.Program S n) :
    dispatch S n (predicateWord hS F) = some (registerPredicate hS F) := by
  cases n with
  | zero => exact decode_predicateWord hS F
  | succ t => exact congrArg some (decoded_compiled hS F)

/-- Accept bounded predicate words. The positive-depth circuit and its selected output
come directly from the same register stream used by both honest machines. -/
def readPredicate (S n : ℕ) (C : List Bool) : Option (SLP (Input n) × Wire (Input n)) :=
  if C.length ≤ predicateBound S n then
    (dispatch S n C).filter fun pred => decide (pred.1.length ≤ 3+n*(S*1020))
  else none

theorem read_predicateWord {S n} (hS : 0 < S) (F : Growing.Program S n) :
    readPredicate S n (predicateWord hS F) = some (registerPredicate hS F) := by
  have len : (registerPredicate hS F).1.length ≤ 3+n*(S*1020) := by
    rw [registerPredicate, RP.length_pred]
    exact registers_bound hS F
  simp [readPredicate,predicateWord_bound hS F,dispatch_compiled,len]

theorem read_registers {S t C pred} (ok : readPredicate S (t+1) C = some pred) :
    C.length ≤ predicateBound S (t+1) ∧ (RegisterExecution.decoded S (t+1) C).predicate = pred := by
  unfold readPredicate at ok
  split at ok <;> try contradiction
  rcases Option.filter_eq_some_iff.mp ok with ⟨eq,_⟩
  exact ⟨by assumption,Option.some.inj eq⟩

/-- Interpret the serialized attribute in the decoded register circuit. -/
def circuitBit (S n : ℕ) (C bits : List Bool) : Bool :=
  match readPredicate S n C with
  | none => true
  | some (p,w) => SLP.evalBool (fun i => bits.getD i.val false) p w

theorem read_sound {S n C p w} (accepted : readPredicate S n C = some (p,w)) :
    p.length ≤ 3+n*(S*1020) ∧ ∀ x : Input n → Bool,
      circuitBit S n C (List.ofFn x) = SLP.evalBool x p w := by
  constructor
  · unfold readPredicate at accepted
    split at accepted <;> try contradiction
    exact of_decide_eq_true (Option.filter_eq_some_iff.mp accepted).2
  · intro x
    simp [circuitBit,accepted,List.getD_eq_getElem?_getD]

theorem compiled_bit {S n} (hS : 0 < S) (F : Growing.Program S n) (x : Growing.Attribute n) :
    circuitBit S n (predicateWord hS F) (Growing.encAttribute n x) = Growing.output hS n F x := by
  rw [← input_encoding,(read_sound (read_predicateWord hS F)).2]
  exact registerPredicate_eval hS F x

end AdvancedEncryption.RingBTVW.LayerProgram
