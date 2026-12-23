import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerCipherTraversal
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerCipherFinal

namespace AdvancedEncryption.ExpLUT.LayerFamily.Address

open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.RingVM SigabaNeo.Lattices SigabaNeo.Lattices.Algo
  SigabaNeo.Encode AdvancedEncryption.ExpLUT.Prog AdvancedEncryption.PE.BranchingProgram Matrix
open AdvancedEncryption.PE.TapeBanks

/-- Restore the generator selector for the last two conjugate sums. -/
noncomputable def finish (D : Dims) : Tape.Prog 247 :=
  .seq (Tape.Prog.putW (tWd 20) (List.replicate (EncW.gD D) false)) (compile finC).flat

noncomputable def decryptFields (D : Dims) (bits t : ℕ) : Tape.Prog 352 :=
  .seq (traverse D bits t (t+1)) (first 105 (finish D))

variable {D : Dims} {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1))
  (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1))) (k : Keyt D)
  (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin (t+1)))

private theorem cidx_getElem {e : ℕ} (he : e < (Enum.list (α := Col D.K)).length) :
    cidx D.K (Enum.list (α := Col D.K))[e] = e := by
  let c := (Enum.list (α := Col D.K))[e]
  have hc : cidx D.K c < (Enum.list (α := Col D.K)).length := by
    rw [dlen_col]; exact cidx_lt c
  exact (List.Nodup.getElem_inj_iff Enum.nodup).mp (getElem_enum_col D.K c hc)

private theorem finish_run {w z : St} {ys xs₀ xs₁ : List (List Bool)}
    (layout : Final.FinalLayout D w mpk k ct ys xs₀ xs₁)
    (low : ∀ j : Fin 200, j ≠ 20 → j.val < 80 → z j = w j)
    (pair : PairAt D z 177 176
      (keyPK (helperMap D) mpk (GrowingBP.program hS F),evalCiphertext (helperMap D) mpk (GrowingBP.program hS F) ct)) :
    (finish D).run (enc D.N D.K z) (tWd 179) =
      [Prog.decodeBit D (decryptRaw (helperMap D) mpk (GrowingBP.program hS F) k ct)] := by
  let v := Function.update z 20 (List.replicate (EncW.gD D) false)
  have keep (j : Fin 200) (ne : j ≠ 20) (hj : j.val < 80) : v j = w j :=
    (Function.update_of_ne ne ..).trans (low j ne hj)
  obtain ⟨ms,rm,hm⟩ := pair.matrix
  obtain ⟨vs,rv,hv⟩ := pair.vector
  have r0 := hm.row₀
  have r1 := hm.row₁
  have f : Final.FinD D v mpk (GrowingBP.program hS F) k ct vs (ms.take (2*D.K)) (ms.drop (2*D.K)) :=
    { all :=
        { fin :=
            { c := consts_of_agree layout.all.fin.c fun j hj => keep j (by intro eq; subst j; norm_num at hj) (by omega)
              r16 := by rw [keep 16 (by decide) (by decide), keep 17 (by decide) (by decide)]; exact layout.all.fin.r16
              b := by rw [keep 66 (by decide) (by decide)]; exact layout.all.fin.b
              B2 := by rw [keep 58 (by decide) (by decide)]; exact layout.all.fin.B2
              key := by rw [keep 65 (by decide) (by decide)]; exact layout.all.fin.key
              bsl := by rw [keep 17 (by decide) (by decide)]; exact layout.all.fin.bsl
              B2l := by rw [keep 17 (by decide) (by decide)]; exact layout.all.fin.B2l
              ksl := by rw [keep 12 (by decide) (by decide), keep 17 (by decide) (by decide)]; exact layout.all.fin.ksl
              bsw := layout.all.fin.bsw
              B2w := layout.all.fin.B2w
              ksw := layout.all.fin.ksw }
          r3 := by rw [keep 3 (by decide) (by decide)]; exact layout.all.r3
          r5 := by rw [keep 5 (by decide) (by decide)]; exact layout.all.r5
          r6 := by rw [keep 6 (by decide) (by decide)]; exact layout.all.r6
          r8 := by rw [keep 8 (by decide) (by decide)]; exact layout.all.r8
          r15 := by rw [keep 15 (by decide) (by decide)]; exact layout.all.r15
          r18 := by rw [keep 18 (by decide) (by decide), keep 74 (by decide) (by decide)]; exact layout.all.r18
          r19 := by rw [keep 19 (by decide) (by decide), keep 18 (by decide) (by decide)]; exact layout.all.r19
          r75 := by rw [keep 75 (by decide) (by decide)]; exact layout.all.r75
          H := by rw [keep 59 (by decide) (by decide)]; exact layout.all.H
          Hl := by rw [keep 74 (by decide) (by decide)]; exact layout.all.Hl
          Hw := layout.all.Hw
          h := by rw [keep 67 (by decide) (by decide)]; exact layout.all.h
          hl := by rw [keep 18 (by decide) (by decide)]; exact layout.all.hl
          hw := layout.all.hw
          ksl := by rw [keep 12 (by decide) (by decide), keep 17 (by decide) (by decide), keep 18 (by decide) (by decide)]; exact layout.all.ksl
          d := by rw [keep 64 (by decide) (by decide)]; exact layout.all.d
          d0l := layout.all.d0l
          d1l := layout.all.d1l
          cm := by rw [keep 72 (by decide) (by decide)]; exact layout.all.cm
          cF := by simpa [v] using rv
          AF := by simpa [v,← List.flatten_append] using rm
          cFl := hv.len
          A0l := r0.len
          A1l := r1.len
          cFw := hv.wid
          A0w := r0.wid
          A1w := r1.wid }
      r3 := by rw [keep 3 (by decide) (by decide)]; exact layout.r3
      r12 := by rw [keep 12 (by decide) (by decide)]; exact layout.r12
      r17 := by rw [keep 17 (by decide) (by decide)]; exact layout.r17
      r18 := by rw [keep 18 (by decide) (by decide)]; exact layout.r18
      r72 := by rw [keep 72 (by decide) (by decide)]; exact layout.r72
      r20 := by simp [v]
      cF := fun e he => by
        have eq := hv.val (Enum.list (α := Col D.K))[e]
        rw [cidx_getElem he] at eq
        exact eq
      AF1 := fun e he => by
        have eq := r1.val (Enum.list (α := Col D.K))[e]
        rw [cidx_getElem he] at eq
        exact eq }
  have run : (finish D).run (enc D.N D.K z) = enc D.N D.K (exec D.N D.K finC v) := by
    rw [finish,Tape.Prog.run_seq,Tape.Prog.run_putW,update_tWd,run_flat_compile D.N_pos D.K_pos]
  rw [run]
  exact (encO_tWd (N := D.N) (K := D.K) 179).trans (Final.exec_finC_D D f)

/-- From the decoded field layout the same tape program evaluates the growing
predicate, performs the decryption sums, and returns the scheme's bit. -/
theorem decryptFields_run (hb : D.b = address S) (hK : D.b ≤ D.K) (w : St) (s : Store 105)
    (fields : LayerInputs hS F mpk ct w) (start : PairAt D w 177 176 (mpk.A0,ct.c0))
    {ys xs₀ xs₁ : List (List Bool)} (layout : Final.FinalLayout D w mpk k ct ys xs₀ xs₁) :
    (decryptFields D (address S) t).run (banks (enc D.N D.K w) s) (Fin.castAdd 105 (tWd 179)) =
      [Prog.decodeBit D (decryptRaw (helperMap D) mpk (GrowingBP.program hS F) k ct)] := by
  obtain ⟨z,q,run,term,fr⟩ := traverse_run hS F mpk ct hK w s fields start (t+1) le_rfl
  rw [cipherPrefix_result D hS F hb] at term
  rw [decryptFields,Tape.Prog.run_seq,run,first_run]
  simpa [banks] using finish_run hS F mpk k ct layout (fun j ne hj => fr j ne (Or.inl hj)) term

end AdvancedEncryption.ExpLUT.LayerFamily.Address
