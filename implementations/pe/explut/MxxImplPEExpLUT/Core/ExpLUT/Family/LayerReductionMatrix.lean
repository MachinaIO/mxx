import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionHash

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
open SigabaNeo SigabaNeo.Encode SigabaNeo.Tape PE.TapeBanks AdvancedEncryption.ExpLUT.Prog

/-- Tape zero accumulates matrix entries while the remaining bank computes the
next ring word from the raw secret. Draining the result reinitializes that bank. -/
def collect {ι : Type} (width : ℕ) (entry : ι → Tape.Prog (3+247)) :
    List ι → Tape.Prog (1+(3+247))
  | [] => .prim (.copy 0 0)
  | j::js => (second 1 (entry j)).seq
    ((Tape.Prog.appendP 0 (Fin.natAdd 1 (Fin.castAdd 247 (1 : Fin 3))) width).seq (collect width entry js))

def state (raw acc value : List Bool) :=
  banks (fun _ : Fin 1 => acc) (banks (![raw,value,[]] : Store 3) (fun _ : Fin 247 => []))

private theorem drain (raw acc v : List Bool) :
    (Tape.Prog.appendP 0 (Fin.natAdd 1 (Fin.castAdd 247 (1 : Fin 3))) v.length).run (state raw acc v) =
      state raw (acc++v) [] := by
  rw [Tape.Prog.run_appendP (by decide)]
  change Function.update (Function.update (state raw acc v) 0 (acc ++ v.take v.length))
    (Fin.natAdd 1 (Fin.castAdd 247 (1 : Fin 3))) (v.drop v.length) = _
  rw [List.take_length,List.drop_length]
  funext j
  refine Fin.addCases (fun i => ?_) (fun i => ?_) j
  · fin_cases i; rfl
  · refine Fin.addCases (fun k => ?_) (fun k => ?_) i
    · fin_cases k <;> rfl
    · have a : Fin.natAdd 1 (Fin.natAdd 3 k) ≠ (0 : Fin (1+(3+247))) := by
        intro eq; have := congrArg Fin.val eq; simp at this
      have b : Fin.natAdd 1 (Fin.natAdd 3 k) ≠ Fin.natAdd 1 (Fin.castAdd 247 (1 : Fin 3)) := by
        intro eq; have e := congrArg Fin.val eq; simp at e; omega
      rw [Function.update_of_ne b,Function.update_of_ne a]
      simp [state,banks,Fin.addCases_right]

theorem collect_run {ι : Type} (w : ℕ) (entry : ι → Tape.Prog (3+247)) (word : ι → List Bool)
    (raw : List Bool) (width : ∀ j, (word j).length = w)
    (law : ∀ j, (entry j).run (banks (![raw,[],[]] : Store 3) (fun _ : Fin 247 => [])) =
      banks (![raw,word j,[]] : Store 3) (fun _ : Fin 247 => [])) :
    ∀ js acc, (collect w entry js).run (state raw acc []) = state raw (acc ++ js.flatMap word) []
  | [],acc => by rw [collect,Tape.Prog.run_copy,Function.update_eq_self]; simp
  | j::js,acc => by
    simp only [collect,Tape.Prog.run_seq]
    rw [state,second_run,law]
    change (collect w entry js).run ((Tape.Prog.appendP _ _ w).run (state raw acc (word j))) = _
    rw [← width j,drain,width j,collect_run w entry word raw width law js]
    simp [List.append_assoc]

/-- Serialize both rows and all gadget columns of the initial public matrix. -/
noncomputable def initialMatrix (D : Dims) (n : ℕ) :=
  collect (D.N*D.K) (fun j : Fin 2 × Col D.K => initialEntry D n j.1 j.2) Enum.list

theorem initialMatrix_run (S t : ℕ) (s : Raw (dimensions (address S) (t+1)) (t+1)) (acc : List Bool) :
    let D := dimensions (address S) (t+1)
    let raw := (wordEnc D (t+1)).enc s
    (initialMatrix D (t+1)).run (state raw acc []) =
      state raw (acc ++ (matE D (Fin 2) (Col D.K)).enc (programmedKey S t s).A0) [] := by
  intro D raw
  let word (j : Fin 2 × Col D.K) := (rEnc D).enc ((programmedKey S t s).A0 j.1 j.2)
  have h := collect_run (D.N*D.K) (fun j : Fin 2 × Col D.K => initialEntry D (t+1) j.1 j.2) word raw
    (fun j => (rEnc D).length _) (fun j => initialEntry_run S t s j.1 j.2 _) Enum.list acc
  apply h.trans
  simp [word,matE,Enum.list,FixedEnc.fun,FixedEnc.encList,List.product,List.flatMap_assoc,List.flatMap_map]

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
