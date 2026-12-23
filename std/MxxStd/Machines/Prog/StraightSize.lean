import MxxStd.Machines.Prog.MacroSize
import MxxStd.Machines.Prog.Compile
import MxxStd.Machines.Prog.FamilyCost

namespace SigabaNeo.Tape.Prog

/-- Each instruction of a loop-free program contributes at most sixty compiled states. -/
theorem size_le_pcount {k : ℕ} (p : Prog k) (free : p.LoopFree) : p.size ≤ 60*p.pcount := by
  induction p with
  | prim p => cases p <;> simp [size,pcount,Prim.pad]
  | coin => simp [size,pcount]
  | loop => exact False.elim free
  | seq p q a b | ifBit _ p q a b | ifBlank _ p q a b =>
    have l := a free.1
    have r := b free.2
    simp only [size,pcount]; omega

theorem polySize_of_pcount {k d : ℕ} (p : ℕ → Prog k) (hf : ∀ n, (p n).LoopFree)
    (h : PolyCost (fun n => (p n).pcount) d) : PolyCost (fun n => (p n).size) d :=
  ((PolyCost.const 60).mul h).weaken (by omega) |>.mono (fun n => size_le_pcount _ (hf n))

end SigabaNeo.Tape.Prog
