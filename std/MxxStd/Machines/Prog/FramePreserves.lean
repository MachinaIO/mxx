import MxxStd.Machines.Prog.Frame
import MxxStd.Machines.Prog.Det

/-! A computable tape-preservation check for framed programs. -/
namespace SigabaNeo.Tape.XProg
def keeps : {k : ℕ} → XProg k → Fin k → Bool
  | _, .prog p, i => p.preservesB i
  | _, .frame e p, i => (Turing.MultiTapeTM.partialInv e i).elim true (keeps p)
  | _, .seq p q, i | _, .ifBit _ p q, i | _, .ifBlank _ p q, i => keeps p i && keeps q i
  | _, .loop c p, i => c != i && keeps p i
theorem keeps_spec {k} (p : XProg k) (i : Fin k) (h : keeps p i = true) : p.Preserves i := by
  induction p with
  | prog p => exact Prog.preserves_of_preservesB h
  | frame e p ih =>
    intro j he
    subst i
    apply ih
    simpa [keeps,partialInv_self] using h
  | seq p q ip iq | ifBit _ p q ip iq | ifBlank _ p q ip iq =>
    have hs := Bool.and_eq_true_iff.mp h
    exact ⟨ip _ hs.1,iq _ hs.2⟩
  | loop c p ih =>
    have hs := Bool.and_eq_true_iff.mp h
    exact ⟨bne_iff_ne.mp hs.1,ih _ hs.2⟩
end SigabaNeo.Tape.XProg
