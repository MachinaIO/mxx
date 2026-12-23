import SigabaNeoStd.Machines.Pack.MapBound

namespace AdvancedEncryption.PE.TapeBanks

open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.Prog

def banks {a b : ℕ} (l : Store a) (r : Store b) : Store (a+b) :=
  Fin.addCases l r

def first {a : ℕ} (b : ℕ) (p : Tape.Prog a) := p.map (Fin.castAdd b)
def second (a : ℕ) {b : ℕ} (p : Tape.Prog b) := p.map (Fin.natAdd a)

theorem first_run {a b : ℕ} (p : Tape.Prog a) (s : Store a) (t : Store b) :
    (first b p).run (banks s t) = banks (p.run s) t := by
  have inj := Fin.castAdd_injective a b
  rw [first,run_map inj]
  have init : banks s t ∘ Fin.castAdd b = s := by funext i; simp [banks]
  rw [init]
  funext i
  refine Fin.addCases (fun j => ?_) (fun j => ?_) i
  · rw [inj.extend_apply]; simp [banks]
  · rw [extend_apply_of_not_mem _ _ (fun m e => by have := congrArg Fin.val e; simp at this; omega)]
    simp [banks,Fin.addCases_right]

theorem second_run {a b : ℕ} (p : Tape.Prog b) (s : Store a) (t : Store b) :
    (second a p).run (banks s t) = banks s (p.run t) := by
  have inj : Function.Injective (@Fin.natAdd b a) := by
    intro x y e; apply Fin.ext; have := congrArg Fin.val e; simpa using this
  rw [second,run_map inj]
  have init : banks s t ∘ Fin.natAdd a = t := by funext i; simp [banks,Fin.addCases_right]
  rw [init]
  funext i
  refine Fin.addCases (fun j => ?_) (fun j => ?_) i
  · rw [extend_apply_of_not_mem _ _ (fun m e => by have := congrArg Fin.val e; simp at this; omega)]
    simp [banks]
  · rw [inj.extend_apply]; simp [banks,Fin.addCases_right]

theorem copy_to_second {a b : ℕ} (i : Fin a) (j : Fin b) (s : Store a) (t : Store b) :
    (cp (Fin.natAdd a j) (Fin.castAdd b i)).run (banks s t) = banks s (Function.update t j (s i)) := by
  rw [run_copy]
  funext k
  refine Fin.addCases (fun x => ?_) (fun x => ?_) k
  · have ne : Fin.castAdd b x ≠ Fin.natAdd a j := by
      intro eq; have := congrArg Fin.val eq; simp at this; omega
    simp [banks,Function.update_of_ne ne]
  · by_cases eq : x = j
    · subst x; simp [banks,Fin.addCases_right]
    · have ne : Fin.natAdd a x ≠ Fin.natAdd a j := by
        intro h; apply eq; apply Fin.ext; have := congrArg Fin.val h; simpa using this
      simp [banks,Fin.addCases_right,Function.update_of_ne ne,Function.update_of_ne eq]

theorem copy_to_first {a b : ℕ} (i : Fin a) (j : Fin b) (s : Store a) (t : Store b) :
    (cp (Fin.castAdd b i) (Fin.natAdd a j)).run (banks s t) = banks (Function.update s i (t j)) t := by
  rw [run_copy]
  funext k
  refine Fin.addCases (fun x => ?_) (fun x => ?_) k
  · by_cases eq : x = i
    · subst x; simp [banks,Fin.addCases_right]
    · have ne := (Fin.castAdd_injective a b).ne eq
      simp [banks,Function.update_of_ne ne,Function.update_of_ne eq]
  · have ne : Fin.natAdd a x ≠ Fin.castAdd b i := by
      intro eq; have := congrArg Fin.val eq; simp at this; omega
    simp [banks,Fin.addCases_right,Function.update_of_ne ne]

end AdvancedEncryption.PE.TapeBanks
