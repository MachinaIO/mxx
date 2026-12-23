import MxxImplPEExpLUT.Core.ExpLUT.Prog.SetupConf
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionSetup
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeySize
import SigabaNeoStd.Machines.Compose.LinCost

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
open SigabaNeo SigabaNeo.Tape SigabaNeo.Lattices SigabaNeo.Lattices.RingLWEWord AdvancedEncryption.ExpLUT.Prog

private abbrev dims (S n : ℕ) := dimensions (address S) n

/-- The registry uses expanded matrices. The test consumes a marked pair of ring rows. -/
noncomputable def decoder (S n : ℕ) : Machine :=
  let d := dims S n
  decR d (encLen (rowsD d) d.N d.K)

theorem decoder_run (S n : ℕ) (i : CInst (dims S n)) :
    (decoder S n).run (enc (dims S n) i) = PMF.pure (dwR (dims S n) (enc (dims S n) i)) :=
  run_decR _ _ le_rfl i

set_option maxHeartbeats 1600000
attribute [local irreducible] PolyCost XProg.decodeMX

/-- Includes the time and transition table for decoding every valid registered instance. -/
theorem decoder_cost (S : ℕ) : PolyCost (fun n => (decoder S n).cost) 22 := by
  let d := dims S
  let N n := (d n).N
  let K n := (d n).K
  let rows n := rowsD (d n)
  let W n := 2*rows n*N n*K n
  let L n := encLen (rows n) (N n) (K n)
  have a : PolyCost N 2 := by unfold PolyCost; exact ⟨_,ring_size_upper (address S)⟩
  have units : PolyCost (unitSize (address S)) 1 := by unfold PolyCost; exact ⟨address S+16,fun _ => by simp [unitSize]⟩
  have b : PolyCost K 2 := (PolyCost.const 1024).mul (units.pow 2)
  have mb := ((PolyCost.const 3).mul (a.mul b)).add ((PolyCost.const 408).mul units)
  have extra := b.mul (PolyCost.const (address S * 2))
  have r : PolyCost rows 4 := by
    apply (((((mb.add b).add (PolyCost.const 1)).add extra).add extra)).mono
    intro n
    exact (rowsD_eq (d n)).le
  have w : PolyCost W 8 := (((PolyCost.const 2).mul r).mul a).mul b
  have chunk := ((PolyCost.const 2).mul b).add (PolyCost.const 1)
  have l : PolyCost L 10 := (((PolyCost.const 2).mul ((r.mul a).mul
    (((PolyCost.const 2).mul (a.mul chunk)).add (PolyCost.const 1)))).add (PolyCost.const 1)).add ((r.mul a).mul chunk)
  have z := ((l.add b).add w).add (PolyCost.const 1)
  have step := ((PolyCost.const 4).mul z).add (PolyCost.const 12)
  have last := ((PolyCost.const 2).mul z).add (PolyCost.const 3)
  have time : PolyCost (fun n => (decoder S n).time) 22 := by
    have clock := ((((PolyCost.const 2).mul l).add (PolyCost.const 2)).add ((chunk.mul step).add
      (((((PolyCost.const 2).mul (w.add (PolyCost.const 1))).add (PolyCost.const 1)).mul step).add
        (((PolyCost.const 14).mul (((PolyCost.const 2).mul (z.add (PolyCost.const 14))).add (PolyCost.const 5))).add
          (last.mul (((PolyCost.const 4).add ((PolyCost.const 25).mul l)).add (((PolyCost.const 4).mul l).mul b))))))).add
      (((PolyCost.const 2).mul z).add (PolyCost.const 2))
    exact clock.mono (fun n => XProg.time_decodeMX_le false (K n) (W n) (L n))
  let exponent n := K n+W n+1
  have exp := (b.add w).add (PolyCost.const 1)
  have states : PolyCost (fun n => (decoder S n).states) 8 := by
    apply (((PolyCost.const 2).mul (((PolyCost.const 195).mul exp).add (PolyCost.const 36))).add (PolyCost.const 7000)).mono
    intro n
    apply XProg.states_decodeMX_le (m := exponent n)
    · exact (show K n ≤ exponent n by dsimp [exponent]; omega).trans_lt (Nat.lt_two_pow_self)
    · exact (show W n+1 ≤ exponent n by dsimp [exponent]; omega).trans_lt (Nat.lt_two_pow_self)
  have table : PolyCost (fun n => (decoder S n).descLen) 16 := by
    have h := ((((PolyCost.const 6).mul states).mul (PolyCost.const (3^14))).mul (PolyCost.const 1)).mul
      ((PolyCost.const 60).add states.size)
    apply h.mono
    intro n
    simp only [Machine.descLen,Machine.entryBits,show (decoder S n).tapes = 14 from XProg.tapes_decodeMX ..]
    exact Nat.le_refl _
  exact time.add table


/-- Bit length used in the handler state bound, including the selected attribute,
both registry rows, all public and flooding samples, and the retained programming. -/
theorem secret_width (D : Dims) (n : ℕ) :
    EncW.fixedSize (wordEnc D n) = 8*n + 2*rowsD D*(D.N*D.K) +
      (nU D + EncW.Layer.nFl D n)*(D.N*D.K) + programBits D n := by
  unfold EncW.fixedSize nU EncW.Layer.nFl programBits rowsD
  simp only [BCol,Wb,Jh,Col,Dig,PrI,show (setting D).τ = D.K from rfl,
    show (setting D).b = D.b from rfl,Prog.len_sum,SigabaNeo.Encode.Enum.length_prod,Prog.len_fin]
  ring

theorem secret_width_upper (S : ℕ) :
    PolyCost (fun n => EncW.fixedSize (wordEnc (dims S n) n)) 11 := by
  let b := address S
  let d := dimensions b
  have hN : PolyCost (fun n => (d n).N) 2 := by unfold PolyCost; exact ⟨_,ring_size_upper b⟩
  have hu : PolyCost (unitSize b) 1 := by unfold PolyCost; exact ⟨b+16,fun n => by simp [unitSize]⟩
  have hK : PolyCost (fun n => (d n).K) 2 := (PolyCost.const 1024).mul (hu.pow 2)
  have hm : PolyCost (fun n => (d n).mb) 4 :=
    ((PolyCost.const 3).mul (hN.mul hK)).add ((PolyCost.const 408).mul hu)
  have hi : PolyCost (fun n : ℕ => n) 1 := PolyCost.index
  change PolyCost (fun n => EncW.fixedSize (wordEnc (d n) n)) 11
  simp only [secret_width,rowsD_eq,mCirc,nU,EncW.Layer.nFl,programBits,PrI,
    show ∀ n, (setting (d n)).τ = (d n).K from fun _ => rfl,
    show ∀ n, (setting (d n)).b = b from fun _ => rfl,
    BCol,Wb,Jh,Col,Dig,Prog.len_sum,SigabaNeo.Encode.Enum.length_prod,Prog.len_fin,
    show ∀ n, (d n).b = b from fun _ => rfl]
  apply PolyCost.weaken
  · with_reducible repeat' first | assumption | exact PolyCost.const _ | apply PolyCost.add | apply PolyCost.mul
  · decide

noncomputable def decoderFactor (S n : ℕ) := 500000 * (decoder S n).cost

theorem decoder_factor_upper (S : ℕ) : PolyCost (decoderFactor S) 22 :=
  (PolyCost.const 500000).mul (decoder_cost S)

theorem compose_run (S n : ℕ) (test : Machine) (i : CInst (dims S n)) :
    ((decoder S n).andThenLin test).run (enc (dims S n) i) =
      test.run (dwR (dims S n) (enc (dims S n) i)) := by
  rw [Machine.run_andThenLin,decoder_run,PMF.pure_bind]

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
