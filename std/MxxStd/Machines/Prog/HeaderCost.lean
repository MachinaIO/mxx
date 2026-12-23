import MxxStd.Machines.Prog.FamilyCost
import MxxStd.Machines.Compose.FixedTapeCost

namespace SigabaNeo.Machine

/-- A fixed replacement and a linear header contribute at most a quadratic cost.
For degrees at least two the wrapper preserves the callee's polynomial upper degree. -/
theorem polyCost_linearHeader {M : ℕ → Machine} {s : ℕ → ℕ} {k a : ℕ}
    (tapes : ∀ n, (M n).tapes = k) (w : List Bool) (hs : PolyCost s 1)
    (hm : PolyCost (fun n => (M n).cost) a) :
    PolyCost (fun n => ((M n).replacePrefix w (s n)).cost) (max 2 a) := by
  have hx : PolyCost (fun n => w.length + s n + 1) 1 :=
    ((PolyCost.const w.length).add hs).add (PolyCost.const 1)
  have hb := hx.mul ((PolyCost.const 10).add
    ((PolyCost.const 6).mul ((PolyCost.const 4).add hx.size)))
  have h := (PolyCost.const (100000*3^(k+3)*(k+5))).mul
    (hb.add ((PolyCost.const 2).mul hm))
  apply PolyCost.mono (by simpa using h)
  intro n
  simpa only [tapes n] using cost_replacePrefix_fixedTapes (M n) w (s n)

end SigabaNeo.Machine
