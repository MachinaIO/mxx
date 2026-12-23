import MxxStd.Machines.Prog.AbsBound
import MxxStd.Machines.Prog.FamilyCost

/-! Weighted polynomial degrees for the symbolic tape-cost certificates. -/
namespace SigabaNeo.Tape.Sym

def mDegree (v : List ℕ) : Mono → ℕ
 | [] => 0
 | a :: m => v.headD 0 * a + mDegree v.tail m
def pDegree (v : List ℕ) : Poly → ℕ
 | [] => 0
 | (a,_) :: p => max (mDegree v a) (pDegree v p)
/-- Polynomial upper degrees of the entries of a parameter environment. -/
inductive Degrees : (ℕ → List ℕ) → List ℕ → Prop
  | nil : Degrees (fun _ => []) []
  | cons {f ρ d w} : PolyCost f d → Degrees ρ w → Degrees (fun n => f n :: ρ n) (d :: w)

theorem Degrees.head {ρ w} (h : Degrees ρ w) :
    PolyCost (fun n => (ρ n).headD 0) (w.headD 0) := by
  cases h with
  | nil => exact PolyCost.const 0
  | cons hf _ => exact hf

theorem Degrees.tail {ρ w} (h : Degrees ρ w) :
    Degrees (fun n => (ρ n).tail) w.tail := by
  cases h with
  | nil => exact .nil
  | cons _ hr => exact hr

theorem Degrees.monoCost {ρ w} (h : Degrees ρ w) (m : Mono) :
    PolyCost (fun n => mEval (ρ n) m) (mDegree w m) := by
  induction m generalizing ρ w with
  | nil => exact PolyCost.const 1
  | cons a m ih => exact (h.head.pow a).mul (ih h.tail)

theorem Degrees.polyCost {ρ w} (h : Degrees ρ w) (p : Poly) :
    PolyCost (fun n => pEval (ρ n) p) (pDegree w p) := by
  induction p with
  | nil => exact PolyCost.const 0
  | cons a _ ih =>
    cases a with
    | mk m c =>
      simpa only [pEval, pDegree, Nat.zero_add] using ((PolyCost.const c).mul (h.monoCost m)).add ih

end SigabaNeo.Tape.Sym
