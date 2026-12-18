import Mathlib.Data.Fintype.Card
import Mathlib.Data.Fintype.Prod
import Mathlib.Data.Rat.Defs

namespace Dio2Performance

/-- Scalar outputs by role, for either a declared workload or a counted execution. -/
structure Counts where
  fresh : Nat
  cbd : Nat
  smudge : Nat
  output : Nat
  deriving DecidableEq, Repr

/-- The finite universe of distinct keys evaluated on the selected input path. -/
abbrev RefreshSites (steps keys : Nat) := Fin (steps - 1) × Fin keys

/-- Counting the finite universe does not enumerate or execute its members. -/
theorem refresh_sites_card (steps keys : Nat) :
    Fintype.card (RefreshSites steps keys) = (steps - 1) * keys := by
  simp [RefreshSites]

/-- Column counts follow the CRT gadget representation used by DIO2. -/
def columns (depth crtBits baseBits : Nat) : Nat :=
  depth * ((crtBits + baseBits - 1) / baseBits)

/-- Payload components refreshed by one non-final step: the private and public ones, the
state, the `nu` labels and the `chainBits` chain bits of the label hash, the helpers and the
anchor blocks. -/
def parts (nu chainBits helperCount w : Nat) : Nat :=
  2 * (3 + nu + chainBits + helperCount +
    (2 * (w + 2) + 2 * w - 1) / (2 * w))

/-- The closed formula mirrored by predict_evaluation.py. -/
def modelCounts (steps n r w depth digits : Nat) : Counts :=
  { fresh := (steps - 1) * n
    cbd := (steps - 1) * r * w * n
    smudge := (steps - 1) * r * depth * w * digits * n
    output := digits * n }

/-- The cardinality of a native protocol table's index type, not its values. -/
def tableCells {n : Nat} (_table : Fin n → Int) : Nat := n

/-- Reading the type's bound agrees with cardinality without enumerating its elements. -/
theorem table_cells_card {n : Nat} (table : Fin n → Int) :
    tableCells table = Fintype.card (Fin n) := by
  simp [tableCells]

/-- Throughput normalization uses the raw PRF output width before sampling. -/
def totalBits (c : Counts) (bits : Nat) : Nat :=
  (c.fresh + c.cbd + c.smudge + c.output) * bits

/-- Exact rational raw-output bits/hour; positivity is required by the calibration contract. -/
structure Rates where
  fresh : ℚ
  cbd : ℚ
  smudge : ℚ
  output : ℚ

/-- A workload prediction, not a theorem about physical elapsed time. -/
def hours (c : Counts) (bits : Nat) (rho : Rates) : ℚ :=
  (c.fresh * bits : Nat) / rho.fresh + (c.cbd * bits : Nat) / rho.cbd +
    (c.smudge * bits : Nat) / rho.smudge + (c.output * bits : Nat) / rho.output

/-- Equal workloads give equal predictions for every choice of rates. -/
theorem hours_congr {a b : Counts} (h : a = b) (bits : Nat) (rho : Rates) :
    hours a bits rho = hours b bits rho := by
  rw [h]

end Dio2Performance
