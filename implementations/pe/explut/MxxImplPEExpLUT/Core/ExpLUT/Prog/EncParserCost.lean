import MxxImplPEExpLUT.Core.ExpLUT.Prog.EncFront

namespace AdvancedEncryption.ExpLUT.Prog.EncW
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.Prog

/-- The frame parser's coarse bounds are independent of its tape placement. -/
theorem ubp_unfrBody_mapped {k : ℕ} (u : Fin 4 → Fin k) (M : ℕ) :
    UBP (map u unfrBody) M (4 * (2 * (M + 2) + 3) + 2) (M + 1) := by
  have h1 := (ubp_prim0 (.tail (u 0)) rfl M).seq ((ubp_prim (.snocHead (u 1) (u 0)) M).seq
    (ubp_prim0 (.tail (u 0)) rfl (M + 1)))
  have h2 := (ubp_prim0 (.tail (u 0)) rfl M).seq (ubp_prim (.snoc (u 3) true) M)
  have h3 := ubp_prim0 (.copy (u 3) (u 3)) rfl M
  refine (ubp_ifBlank (i := u 3) (ubp_ifBit (i := u 0) h1 h2) h3).mono ?_ ?_
  · simp only [max_def]; split_ifs <;> omega
  · simp only [max_def]; split_ifs <;> omega

theorem ubp_unfr_mapped {k : ℕ} (u : Fin 4 → Fin k) (M : ℕ) :
    UBP (map u unfrP) M (unfrT M) (2 * M) := by
  have h := (ubp_prim0 (.copy (u 2) (u 0)) rfl M).seq
    ((ubp_loop (u 2) (map u unfrBody) 1 _ (ubp_unfrBody_mapped u) M).seq
      (ubp_prim0 (.clear (u 3)) rfl _))
  refine h.mono (le_of_eq ?_) (by omega)
  simp only [unfrT, Nat.add_assoc]

theorem parser_bounds (M : ℕ) :
    UBP EncIO.parse M (4096*(M+1)^2) (16*M) := by
  have h1 := ubp_unfr_mapped (EncIO.parseMap 4) M
  have h2 := ubp_unfr_mapped (EncIO.parseMap 1) (2*M)
  have h3 := ubp_unfr_mapped (EncIO.parseMap 1) (2*(2*M))
  have h4 := ubp_unfr_mapped (EncIO.parseMap 1) (2*(2*(2*M)))
  have h5 := ubp_prim0 (.clear (4 : Fin 105)) rfl (2*(2*(2*(2*M))))
  apply (h1.seq (h2.seq (h3.seq (h4.seq h5)))).mono
  · unfold unfrT
    nlinarith
  · omega

end AdvancedEncryption.ExpLUT.Prog.EncW
