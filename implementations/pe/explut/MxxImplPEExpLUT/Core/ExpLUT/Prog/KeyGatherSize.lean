import MxxImplPEExpLUT.Core.ExpLUT.Prog.KeySizeBasic
import MxxImplPEExpLUT.Core.ExpLUT.Prog.KeyCandidate
import MxxImplPEExpLUT.Core.ExpLUT.Prog.KeyEvalRead
import MxxImplPEExpLUT.Core.ExpLUT.Prog.SetupConf

namespace AdvancedEncryption.ExpLUT.Prog
open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices SigabaNeo.Lattices.Algo
  SigabaNeo.Tape SigabaNeo.Tape.MVM Cslib
set_option backward.isDefEq.respectTransparency false
set_option backward.isDefEq.respectTransparency.types false

theorem weight_natC (r u n) : codeWeight (natC r u n) ≤ 3*n+1 :=
  weight_natC_bits r u n n Nat.lt_two_pow_self

def TemplateWord.weightBound : TemplateWord → ℕ
  | .zeros n => 3 * n + 1
  | .bits bs => bs.length + 2

theorem weight_templateWord (dst : Fin 64) (a : TemplateWord) :
    codeWeight (a.code dst) ≤ a.weightBound := by
  cases a with
  | zeros n => exact weight_natC dst rB1 n
  | bits bs => simp [TemplateWord.code, codeWeight, weight_emitBitsC, TemplateWord.weightBound]; omega

theorem weight_templateOpsC : ∀ ops,
    codeWeight (templateOpsC ops) ≤ 1 + (ops.map (fun op ↦ op.2.weightBound)).sum
  | [] => by simp [templateOpsC, codeWeight]
  | (dst, a) :: ops => by
    have ha := weight_templateWord dst a
    have ih := weight_templateOpsC ops
    simp only [templateOpsC, codeWeight, List.map_cons, List.sum_cons]
    omega

theorem weight_readFieldC (src dst : Fin 64) (off len : ℕ) :
    codeWeight (readFieldC src dst off len) ≤ 3 * off + 3 * len + 6 := by
  have ho := weight_natC 30 rB1 off
  have hl := weight_natC 30 rB1 len
  simp only [readFieldC, takeC, codeWeight]
  omega

/-- Fetch cost includes constructing the bit offset, copying, dropping, and moving one ring word. -/
theorem weight_fetchRingC (N K j : ℕ) :
    codeWeight (fetchRingC N K j) ≤ 3 * j * (N * K) + 5 := by
  have h := weight_natC 2 rB1 (j * (N * K))
  simp only [fetchRingC, codeWeight]
  nlinarith

theorem weight_gatherAppendC (N K J : ℕ) : ∀ js,
    (∀ j ∈ js, j ≤ J) →
    codeWeight (gatherAppendC N K js) ≤ js.length * (3 * J * (N * K) + 6) + 1
  | [], _ => by simp [gatherAppendC, codeWeight]
  | j :: js, h => by
    have hj := h j (by simp)
    have ih := weight_gatherAppendC N K J js (by intro i hi; exact h i (by simp [hi]))
    have hf := (weight_fetchRingC N K j).trans
      (Nat.add_le_add_right (Nat.mul_le_mul_right (N * K) (Nat.mul_le_mul_left 3 hj)) 5)
    simp only [gatherAppendC, codeWeight, List.length_cons]
    nlinarith

theorem weight_gatherC (N K J : ℕ) (js : List ℕ) (h : ∀ j ∈ js, j ≤ J) :
    codeWeight (gatherC N K js) ≤ js.length * (3 * J * (N * K) + 6) + 2 := by
  have hh := weight_gatherAppendC N K J js h
  simp only [gatherC, codeWeight]
  omega

/-- A selected finite family never indexes beyond the enumerated source family. -/
theorem weight_gatherC_family {α : Type} [Enum α] [DecidableEq α]
    (N K : ℕ) (is : List α) :
    codeWeight (gatherC N K (is.map Enum.index)) ≤
      is.length * (3 * (Enum.list (α := α)).length * (N * K) + 6) + 2 := by
  have h := weight_gatherC N K (Enum.list (α := α)).length (is.map Enum.index) (by
    intro j hj
    obtain ⟨a, _, rfl⟩ := List.mem_map.mp hj
    exact (Enum.index_lt a).le)
  simpa only [List.length_map] using h

theorem weight_loadFamilyC (N K : ℕ) (src dst : Fin 64) {α : Type} [Enum α]
    [DecidableEq α] (is : List α) :
    codeWeight (loadFamilyC N K src dst (is.map Enum.index)) ≤
      is.length * (3 * (Enum.list (α := α)).length * (N * K) + 6) + 4 := by
  have h := weight_gatherC_family N K is
  simp only [loadFamilyC, saveQueueC, codeWeight]
  omega

/-- Assembly's state count is bounded using the source and output family cardinalities. -/
theorem weight_assembleC (D : Dims) :
    codeWeight (assembleC D) ≤ (Enum.list (α := KCol (Wb D) (Jh D) (setting D).τ (setting D).E.W)).length *
      (3 * (Enum.list (α := AssemblySource D)).length * (D.N * D.K) + 6) + 5 := by
  let : DecidableEq (PIdx (Wb D) (Jh D) (setting D).τ (setting D).E.W) := Classical.decEq _
  simp only [assembleC, saveQueueC, codeWeight]
  apply le_trans (Nat.add_le_add_left (Nat.add_le_add_left (Nat.add_le_add_right
    (weight_gatherC D.N D.K (Enum.list (α := AssemblySource D)).length _ ?_) 1) 1) 1)
  · simp only [List.length_map]
    omega
  · intro j hj
    obtain ⟨a, _, rfl⟩ := List.mem_map.mp hj
    apply Nat.le_of_lt
    exact @Enum.index_lt _ _ _ _

theorem size_assembleC (D : Dims) :
    (compile (assembleC D)).size ≤ 100000 * ((Enum.list (α := KCol (Wb D) (Jh D) (setting D).τ (setting D).E.W)).length *
      (3 * (Enum.list (α := AssemblySource D)).length * (D.N * D.K) + 6) + 5) :=
  (size_compile_weight _).trans (Nat.mul_le_mul_left _ (weight_assembleC D))

end AdvancedEncryption.ExpLUT.Prog
