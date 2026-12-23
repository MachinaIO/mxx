import SigabaNeoStd.Lattices.ProgAlgo.Mersenne.VMUtil
import MxxImplPEExpLUT.Core.ExpLUT.Prog.KeyLiteral
import SigabaNeoStd.Machines.Prog.FrameSize
/-! Syntax-size certificates for the actual Mersenne VM KeyGen implementation. -/
namespace AdvancedEncryption.ExpLUT.Prog
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.MVM

/-- Count instructions and control nodes; sequences contribute the sum of their children. -/
def codeWeight : Code → ℕ
  | .seq p q => codeWeight p + codeWeight q
  | .rep _ p => codeWeight p + 1
  | .ifb _ p q => codeWeight p + codeWeight q + 1
  | _ => 1

theorem size_compile_op_le (o : Op) (d a b : Fin 64) :
    (compile (.op o d a b)).size ≤ 100000 := by
  cases o <;> simp only [compile, XProg.size_seq, XProg.size_frame, XProg.size_prog]
  all_goals decide +kernel

/-- A uniform leaf-size bound, including actual arithmetic operation code and compiler framing. -/
theorem size_compile_weight : ∀ c : Code, (compile c).size ≤ 100000 * codeWeight c
  | .op o d a b => size_compile_op_le o d a b
  | .mv d s c => by
    simp only [compile, codeWeight, Nat.mul_one]
    split_ifs <;> simp only [nopX, XProg.size_frame, XProg.size_prog] <;> decide +kernel
  | .mvR d s => by
    simp only [compile, codeWeight, Nat.mul_one]
    split_ifs <;> simp only [nopX, XProg.size_frame, XProg.size_prog] <;> decide +kernel
  | .cp d s => by
    simp only [compile, codeWeight, Nat.mul_one]
    split_ifs <;> simp only [nopX, XProg.size_frame, XProg.size_prog] <;> decide +kernel
  | .drop t c => by
    simp only [compile, codeWeight, Nat.mul_one]
    split_ifs <;> simp only [nopX, XProg.size_frame, XProg.size_prog] <;> decide +kernel
  | .clr t => by simp only [compile, codeWeight, XProg.size_frame, XProg.size_prog]; decide
  | .tl t => by simp only [compile, codeWeight, XProg.size_frame, XProg.size_prog]; decide
  | .app d s => by
    simp only [compile, codeWeight, Nat.mul_one]
    split_ifs <;> simp only [XProg.size_frame, XProg.size_prog] <;> decide +kernel
  | .eqb f a b => by
    simp only [compile, codeWeight, Nat.mul_one]
    split_ifs <;> simp only [nopX, XProg.size_frame, XProg.size_prog] <;> decide +kernel
  | .nop => by simp only [compile, codeWeight, nopX, XProg.size_frame, XProg.size_prog]; decide
  | .seq p q => by
    have hp := size_compile_weight p
    have hq := size_compile_weight q
    simp only [compile, XProg.size_seq, codeWeight]
    omega
  | .rep r p => by
    have hp := size_compile_weight p
    simp only [compile, XProg.size, codeWeight]
    omega
  | .ifb r p q => by
    have hp := size_compile_weight p
    have hq := size_compile_weight q
    simp only [compile, XProg.size, codeWeight]
    omega

/-- The static instruction count for a unary value doubles its previous value once
per binary digit. Its running time may depend on the full unary length. -/
theorem weight_natC_bits (r u : Fin 64) (e n : ℕ) (h : n < 2^e) :
    codeWeight (natC r u n) ≤ 3*e+1 := by
  induction e generalizing n with
  | zero =>
    have : n = 0 := by simpa using h
    subst n; simp [natC,codeWeight]
  | succ e ih =>
    cases n with
    | zero => simp [natC,codeWeight]
    | succ n =>
      rw [pow_succ] at h
      have half : (n+1)/2 < 2^e := by omega
      have smaller := ih _ half
      rw [natC]; split_ifs <;> simp only [codeWeight] <;> omega

theorem weight_emitBitsC (dst : Fin 64) : ∀ bs,
    codeWeight (emitBitsC dst bs) = bs.length + 1
  | [] => rfl
  | b :: bs => by simp [emitBitsC, codeWeight, weight_emitBitsC dst bs]; omega

end AdvancedEncryption.ExpLUT.Prog
