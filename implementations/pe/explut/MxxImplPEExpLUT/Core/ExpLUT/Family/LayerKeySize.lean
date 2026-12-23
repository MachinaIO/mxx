import MxxImplPEExpLUT.Core.ExpLUT.Prog.EncInit
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerSetup
import SigabaNeoStd.Machines.Prog.FamilyCost
import SigabaNeoStd.Machines.Compose.AndThen
import SigabaNeoStd.Machines.Prog.FrameIO

namespace AdvancedEncryption.ExpLUT.LayerFamily

open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices Prog

/-- Bit count of a serialized public key, including all layer-specific input matrices. -/
def publicBits (D : Dims) (n : ℕ) :=
  (2*(D.mb + D.K) + D.b*2*(4*D.K) + n*(2*D.K) + 4*D.K +
    n*(4*D.K^2)*(4*D.K) + D.b*(4*D.K^2)*(4*D.K) + 2)*(D.N*D.K)

theorem public_size (D : Dims) (n : ℕ) :
    EncW.fixedSize (mpkEncAt D n) = publicBits D n := by
  have sum (α β : Type) [Enum α] [Enum β] :
      (Enum.list (α := α ⊕ β)).length = (Enum.list (α := α)).length + (Enum.list (α := β)).length := by
    change ((Enum.list (α := α)).map Sum.inl ++ (Enum.list (α := β)).map Sum.inr).length = _
    simp
  unfold EncW.fixedSize
  simp only [BCol, Wb, Jh, Col, Dig, sum, Enum.length_prod, len_fin, publicBits]
  ring

theorem public_length (D : Dims) (n : ℕ) (pk : MPK (setting D) (Wb D) (Jh D) (Fin n)) :
    ((mpkEncAt D n).enc pk).length = publicBits D n := by
  exact (FixedEnc.length _ pk).trans (public_size D n)

theorem ring_size_upper (b n : ℕ) : (dimensions b n).N ≤ 2^(b+1)*(n+1)^2 := by
  have h := Nat.pow_log_le_self 2 (x := n+1) (by omega)
  rw [← Nat.log2_eq_log_two] at h
  change 2^(b+1+2*(n+1).log2) ≤ _
  rw [pow_add, Nat.mul_comm 2, pow_mul]
  gcongr

theorem public_degree (b : ℕ) : PolyCost (fun n => publicBits (dimensions b n) n) 11 := by
  have hN : PolyCost (fun n => (dimensions b n).N) 2 := ⟨_,ring_size_upper b⟩
  have hK : PolyCost (fun n => (dimensions b n).K) 2 :=
    ⟨1024*(b+16)^2, fun n => by change 1024*((b+16)*(n+1))^2 ≤ _; rw [mul_pow, ← mul_assoc]⟩
  have hi : PolyCost (fun n : ℕ => n) 1 := PolyCost.index
  have hu : PolyCost (unitSize b) 1 := ⟨b+16,fun n => by simp [unitSize]⟩
  have hm : PolyCost (fun n => (dimensions b n).mb) 4 :=
    ((PolyCost.const 3).mul (hN.mul hK)).add ((PolyCost.const 408).mul hu)
  simp only [publicBits, show ∀ n, (dimensions b n).b = b from fun _ => rfl]
  let k2 := (PolyCost.const 2).mul hK
  let k4 := (PolyCost.const 4).mul hK
  let digits := (PolyCost.const 4).mul (hK.pow 2)
  exact ((((((((PolyCost.const 2).mul (hm.add hK)).add ((PolyCost.const (b*2)).mul k4)).add
    (hi.mul k2)).add k4).add ((hi.mul digits).mul k4)).add
    (((PolyCost.const b).mul digits).mul k4)).add (PolyCost.const 2)).mul (hN.mul hK)

/-- Size floor supplied by the growing ring dimension, modulus and layer count. -/
theorem layer_matrix_floor (b n : ℕ) : n^11 ≤ n*(4*(dimensions b n).N*(dimensions b n).K^4) := by
  let D := dimensions b n
  have h := Nat.lt_pow_succ_log_self (b := 2) (by decide) (n+1)
  rw [← Nat.log2_eq_log_two, pow_succ] at h
  have hr : n^2 ≤ 4*D.N := by
    change _ ≤ 4*2^(b+1+2*(n+1).log2)
    rw [pow_add, Nat.mul_comm 2, pow_mul]
    have hm := Nat.le_mul_of_pos_left ((2^(n+1).log2)^2) (Nat.two_pow_pos (b+1))
    nlinarith [Nat.pow_le_pow_left (show n ≤ 2^(n+1).log2*2 by omega) 2]
  have hk : n^2 ≤ D.K := by
    change _ ≤ 1024*((b+16)*(n+1))^2
    have h1 := Nat.le_mul_of_pos_left (n+1) (by omega : 0 < b+16)
    nlinarith [Nat.pow_le_pow_left (show n ≤ (b+16)*(n+1) by omega) 2]
  have hp := Nat.mul_le_mul hr (Nat.pow_le_pow_left hk 4)
  have hpn := Nat.mul_le_mul_left n hp
  convert hpn using 1; ring

/-- The input matrices alone give a matching lower bound, including their actual encoding. -/
theorem public_lower (b n : ℕ) : n^11 ≤ publicBits (dimensions b n) n := by
  apply (layer_matrix_floor b n).trans
  unfold publicBits; ring_nf; omega

private theorem output_length_le_time (M : Machine) (input out : List Bool)
    (hout : out ∈ (M.run input).support) : out.length ≤ M.time := by
  rw [Machine.run_eq_law, PMF.mem_support_map_iff] at hout
  obtain ⟨c, hc, rfl⟩ := hout
  simpa [Turing.MultiTapeMachine.initialConfig] using
    Compose.length_output_of_mem_law M.machine M.time (M.machine.initialConfig input) c hc

private theorem clock_of_key_law (D : Dims) (n : ℕ) (M : Machine) (input : List Bool)
    (law : M.run input = (setupLawAt D n (χbin D)).map fun v =>
      encodeTuple [(mpkEncAt D n).enc v.1, (mskEncAt D n).enc v.2]) :
    publicBits D n ≤ M.time := by
  obtain ⟨v, hv⟩ := (setupLawAt D n (χbin D)).support_nonempty
  let pk := (mpkEncAt D n).enc v.1
  let sk := (mskEncAt D n).enc v.2
  have out : encodeTuple [pk, sk] ∈ (M.run input).support := by
    rw [law, PMF.mem_support_map_iff]
    exact ⟨v, hv, rfl⟩
  rw [← public_length D n v.1]
  apply le_trans _ (output_length_le_time _ _ _ out)
  change pk.length ≤ (encodeTuple [pk, sk]).length
  simp only [SigabaNeo.Tape.Prog.encodeTuple_cons, SigabaNeo.Tape.Prog.encodeTuple_nil,
    List.length_append, SigabaNeo.Tape.Prog.length_frame, List.length_nil]
  omega

/-- A lower bound on the charged Setup clock, witnessed by any supported key pair. -/
theorem setup_time_lower (S : ℕ) (hS : 0 < S) (n : ℕ) :
    n^11 ≤ (setupMachine S hS n).time :=
  (public_lower (address S) n).trans (clock_of_key_law _ n _ _ (setup_run S hS n))

end AdvancedEncryption.ExpLUT.LayerFamily
