import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyTables
import MxxImplPEExpLUT.Core.Utils.Gates.Eval
import SigabaNeoStd.Encode.Enum
import SigabaNeoStd.Machines.Prog.FrameIO

namespace AdvancedEncryption.ExpLUT.LayerFamily

open SigabaNeo SigabaNeo.Encode PE.BranchingProgram

/-- Public predicate encoding, in the stream order consumed by the matrix evaluator. -/
def predicateWord {S : ℕ} (hS : 0 < S) : (n : ℕ) → Growing.Program S n → List Bool
  | 0, b => [b]
  | _+1, f => matrixTableWord hS f

theorem predicateWord_injective {S : ℕ} (hS : 0 < S) (n : ℕ) : Function.Injective (predicateWord hS n) := by
  cases n with
  | zero => exact fun _ _ => List.singleton_inj.mp
  | succ t => exact matrixTableWord_injective hS

private def fields (S : ℕ) (hS : 0 < S) (n : ℕ) (f : Growing.Program S n) (x : Growing.Attribute n) :=
  [PE.paramsWord (Growing.univ S hS n) (linearUseParams n), predicateWord hS n f, Growing.encAttribute n x]

private noncomputable def evalBit (S : ℕ) (hS : 0 < S) (n : ℕ) (xs : List (List Bool)) : Bool := by
  classical
  exact decide (∃ f x, xs = fields S hS n f x ∧ Growing.output hS n f x = false)

private theorem evalBit_true (S : ℕ) (hS : 0 < S) (n : ℕ) (xs : List (List Bool)) :
    evalBit S hS n xs = true ↔ ∃ f x, xs = fields S hS n f x ∧ Growing.output hS n f x = false := by
  classical
  exact decide_eq_true_iff

private theorem eval_finite (S : ℕ) (hS : 0 < S) (n : ℕ) :
    ∃ b, {xs | [[evalBit S hS n xs]] ≠ b}.Finite := by
  let bound := match n with | 0 => 1 | t+1 => t*2^address S*address S + 2^address S
  let header := PE.paramsWord (Growing.univ S hS n) (linearUseParams n)
  refine ⟨[[false]], Set.Finite.subset ((List.finite_length_le Bool
    (2*(header.length + bound + 8*n)+3)).preimage encodeTuple_injective.injOn) ?_⟩
  intro xs hx
  have hb : evalBit S hS n xs = true := by
    cases e : evalBit S hS n xs <;> simp_all
  obtain ⟨f,x,rfl,_⟩ := (evalBit_true S hS n xs).mp hb
  have len : (predicateWord hS n f).length = bound := by
    cases n with
    | zero => rfl
    | succ t => exact matrixTableWord_length hS f
  change (encodeTuple [header, predicateWord hS n f, Growing.encAttribute n x]).length ≤ _
  simp only [Tape.Prog.encodeTuple_cons,Tape.Prog.encodeTuple_nil,List.length_append,Tape.Prog.length_frame,
    List.length_nil,Growing.attribute_length,len]
  omega

/-- The public evaluator accepts exactly the encoded table predicates which output false. -/
noncomputable def publicEval (S : ℕ) (hS : 0 < S) (n : ℕ) : Machine :=
  Classical.choose (Machine.exists_of_almostConst (encIn := PE.Gates.encTuple)
    (encOut := PE.Gates.encTuple) (eval_finite S hS n))

theorem publicEval_deterministic (S : ℕ) (hS : 0 < S) (n : ℕ) :
    (publicEval S hS n).Deterministic :=
  (Classical.choose_spec (Machine.exists_of_almostConst (encIn := PE.Gates.encTuple)
    (encOut := PE.Gates.encTuple) (eval_finite S hS n))).1

theorem authorized_iff {S n : ℕ} (hS : 0 < S) (impl : Impl PE.sig)
    (he : impl.machine .eval = publicEval S hS n) (C : List Bool) (x : Growing.Attribute n) :
    PE.Authorized (U := Growing.univ S hS n) (linearUseParams n) impl C x ↔
      ∃ f, C = predicateWord hS n f ∧ Growing.output hS n f x = false := by
  let xs := [PE.paramsWord (Growing.univ S hS n) (linearUseParams n), C, Growing.encAttribute n x]
  have law : (publicEval S hS n).run (encodeTuple xs) = PMF.pure (encodeTuple [[evalBit S hS n xs]]) :=
    (Classical.choose_spec (Machine.exists_of_almostConst (encIn := PE.Gates.encTuple)
      (encOut := PE.Gates.encTuple) (eval_finite S hS n))).2 xs
  unfold PE.Authorized PE.eval Impl.run
  rw [he]
  change (((publicEval S hS n).run (encodeTuple xs)).map (decodeTuple 1) |>.map (fun z => z.getD 0 [])) [true] = 1 ↔ _
  rw [law, PMF.pure_map, PMF.pure_map, show 1 = ([[evalBit S hS n xs]] : List (List Bool)).length from rfl,
    decodeTuple_encodeTuple]
  change PMF.pure [evalBit S hS n xs] [true] = 1 ↔ _
  have gate : PMF.pure [evalBit S hS n xs] [true] = 1 ↔ evalBit S hS n xs = true := by
    cases evalBit S hS n xs <;> simp
  rw [gate,evalBit_true]
  constructor
  · rintro ⟨f,y,e,h⟩
    have q : C = predicateWord hS n f ∧ Growing.encAttribute n x = Growing.encAttribute n y := by
      simpa [xs, fields] using e
    have eq := (Growing.encAttribute n).injective q.2
    exact ⟨f,q.1,eq.symm ▸ h⟩
  · rintro ⟨f,rfl,h⟩
    exact ⟨f,x,rfl,h⟩

theorem expressive {S n : ℕ} (hS : 0 < S) (impl : Impl PE.sig)
    (he : impl.machine .eval = publicEval S hS n) :
    PE.Expressive (Growing.univ S hS n) (linearUseParams n) impl := by
  change ∀ f : Growing.Program S n, ∃ C, ∀ x : Growing.Attribute n,
    PE.Authorized (U := Growing.univ S hS n) (linearUseParams n) impl C x ↔ Growing.output hS n f x = false
  intro f
  refine ⟨predicateWord hS n f, fun x => ?_⟩
  rw [authorized_iff hS impl he (predicateWord hS n f) x]
  constructor
  · rintro ⟨g,e,h⟩
    have eq := predicateWord_injective hS n e
    exact eq.symm ▸ h
  · exact fun h => ⟨f,rfl,h⟩

end AdvancedEncryption.ExpLUT.LayerFamily
