import MxxImplPEExpLUT.Core.RingBTVW.LayerDecode

/-! The public evaluator checks the predicate format accepted by KeyGen. -/
namespace AdvancedEncryption.RingBTVW.LayerProgram

open SigabaNeo PE.BranchingProgram

private def evalFields (S n L : ℕ) (xs : List (List Bool)) : List (List Bool) :=
  [[(readPredicate S n (xs.getD 1 [])).isSome && decide ((encodeTuple xs).length ≤ L) &&
    !circuitBit S n (xs.getD 1 []) (xs.getD 2 [])]]

private theorem finite_eval (S n L : ℕ) : ∃ b, {xs | evalFields S n L xs ≠ b}.Finite := by
  refine ⟨[[false]], Set.Finite.subset ((List.finite_length_le Bool L).preimage
    encodeTuple_injective.injOn) ?_⟩
  intro xs hx
  by_contra outside
  exact hx (by simp [evalFields, show ¬ (encodeTuple xs).length ≤ L from outside])

noncomputable def publicEval (S n L : ℕ) : Machine :=
  Classical.choose (Machine.exists_of_almostConst (encIn := PE.Gates.encTuple)
    (encOut := PE.Gates.encTuple) (finite_eval S n L))

theorem publicEval_deterministic (S n L : ℕ) : (publicEval S n L).Deterministic :=
  (Classical.choose_spec (Machine.exists_of_almostConst (encIn := PE.Gates.encTuple)
    (encOut := PE.Gates.encTuple) (finite_eval S n L))).1

theorem public_authorized {S n L} (hS : 0 < S) (impl : Impl PE.sig)
    (eval : impl.machine .eval = publicEval S n L) (C : List Bool) (x : Growing.Attribute n) :
    PE.Authorized (U := Growing.univ S hS n) (linearUseParams n) impl C x ↔
      (readPredicate S n C).isSome = true ∧
      (encodeTuple [PE.paramsWord (Growing.univ S hS n) (linearUseParams n), C, Growing.encAttribute n x]).length ≤ L ∧
      circuitBit S n C (Growing.encAttribute n x) = false := by
  let xs := [PE.paramsWord (Growing.univ S hS n) (linearUseParams n), C, Growing.encAttribute n x]
  have law : (publicEval S n L).run (encodeTuple xs) = PMF.pure (encodeTuple (evalFields S n L xs)) :=
    (Classical.choose_spec (Machine.exists_of_almostConst (encIn := PE.Gates.encTuple)
      (encOut := PE.Gates.encTuple) (finite_eval S n L))).2 xs
  let bit := (readPredicate S n C).isSome && decide ((encodeTuple xs).length ≤ L) &&
    !circuitBit S n C (Growing.encAttribute n x)
  have fields : evalFields S n L xs = [[bit]] := by
    cases h : (readPredicate S n C).isSome <;> simp [evalFields, xs, bit, h]
  rw [fields] at law
  unfold PE.Authorized PE.eval Impl.run
  rw [eval]
  change ((publicEval S n L).run (encodeTuple xs) |>.map (decodeTuple 1) |>.map (fun z => z.getD 0 [])) [true] = 1 ↔ _
  rw [law, PMF.pure_map, PMF.pure_map, show 1 = ([[bit]] : List (List Bool)).length by rfl,
    decodeTuple_encodeTuple]
  change PMF.pure [bit] [true] = 1 ↔ _
  simp only [PMF.pure_apply, List.singleton_inj]
  split_ifs with h
  · have hb := h.symm
    simpa [bit, and_assoc, xs] using hb
  · simp only [zero_ne_one, false_iff]
    simpa [eq_comm (a := true), bit, and_assoc, xs] using h

theorem expressive {S n} (hS : 0 < S) (impl : Impl PE.sig)
    (eval : impl.machine .eval = publicEval S n (evalBound S hS n)) :
    PE.Expressive (Growing.univ S hS n) (linearUseParams n) impl := by
  intro F
  refine ⟨predicateWord hS F, fun x => ?_⟩
  rw [public_authorized hS impl eval (predicateWord hS F) x, read_predicateWord hS F, compiled_bit hS F x]
  exact ⟨fun h => h.2.2, fun h => ⟨rfl, eval_input_fits hS F x, h⟩⟩

end AdvancedEncryption.RingBTVW.LayerProgram
