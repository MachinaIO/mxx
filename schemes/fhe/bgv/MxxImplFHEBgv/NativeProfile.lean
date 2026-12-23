import MxxImplFHEBgv.Algebra

/-! Coefficient arithmetic for the native `bgv-54` GPU profile (`N = 8192`, 3×54-bit `Q`,
56-bit `P`, `t = 1032193`). These identities certify the odd CRT prime arithmetic
independently of the power-of-two submission TM family. When invoking
`LatticeIR.AbiV1.bgvDecryptPhase`, the caller is responsible for passing `fInv = q2 % t`
to cancel the level-drop factor `nextFactor` proved in `drop_phase`. -/
namespace MxxImplFHEBgv.NativeProfile

abbrev q0 : ℤ := 18014398507892737
abbrev q1 : ℤ := 18014398508138497
abbrev q2 : ℤ := 18014398508400641
abbrev P : ℤ := 72057594037616641
abbrev t : ℤ := 1032193
abbrev Q : ℤ := q0 * q1 * q2

/-- CRT reconstruction of the canonical representative before basis extension. -/
def reconstruct (a b c : ℤ) : ℤ :=
  (a * 4538438178617744959565367685647459734370817905674 +
   b * 3994893051978795727586042133033970484189833590074 +
   c * 3158681865445397734042139758285412104739023746751) % Q

theorem modUp (x : ℤ) :
    reconstruct (x % q0) (x % q1) (x % q2) % P = (x % Q) % P := by
  unfold reconstruct Q q0 q1 q2 P
  congr 1
  apply Int.ModEq.eq
  simp only [Int.ModEq]
  omega

/-- Center the correction before exact division. -/
def correction (x : ℤ) := (x * 2683154823599652 + P / 2) % P - P / 2

def modDown (x : ℤ) := (x - t * correction x) / P

theorem modDown_exact (x : ℤ) : P * modDown x + t * correction x = x := by
  unfold modDown correction P t
  omega

theorem modDown_residue (x : ℤ) : (P * modDown x) % t = x % t := by
  have := modDown_exact x
  unfold t at *
  omega

/-- Per-limb ModDown multiplies the corrected residue by the inverse of P. -/
theorem modDown_limb (x m inv : ℤ) (h : (inv * P) % m = 1) :
    ((x - t * correction x) * inv) % m = modDown x % m := by
  have he : x - t * correction x = P * modDown x := by
    exact sub_eq_of_eq_add (modDown_exact x).symm
  rw [he, mul_comm, ← mul_assoc, Int.mul_emod, h, one_mul, Int.emod_emod]

theorem modDown_crt (x : ℤ) :
    ((x - t * correction x) * 17889846722410094) % q0 = modDown x % q0 ∧
    ((x - t * correction x) * 11137703559451747) % q1 = modDown x % q1 ∧
    ((x - t * correction x) * 9033558382248709) % q2 = modDown x % q2 := by
  exact ⟨modDown_limb _ _ _ (by decide), modDown_limb _ _ _ (by decide),
    modDown_limb _ _ _ (by decide)⟩

def nextFactor (f : ℤ) := f * 460024 % t

theorem correction_factor (f : ℤ) : (q2 * nextFactor f) % t = f % t := by
  unfold nextFactor q2 t
  omega

theorem drop_phase (x y f m : ℤ) (h : (q2 * y) % t = x % t)
    (hx : x % t = (f * m) % t) : y % t = (nextFactor f * m) % t := by
  have hmul : (q2 * (nextFactor f * m)) % t = (f * m) % t := by
    rw [← mul_assoc, Int.mul_emod, correction_factor, ← Int.mul_emod]
  have cancel (z : ℤ) : (460024 * (q2 * z)) % t = z % t := by
    rw [← mul_assoc, Int.mul_emod]
    rw [show (460024 * q2) % t = 1 by decide, one_mul, Int.emod_emod]
  rw [← cancel y, Int.mul_emod, h, hx, ← hmul, ← Int.mul_emod, cancel]

end MxxImplFHEBgv.NativeProfile
