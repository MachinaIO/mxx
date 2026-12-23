import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerTailBound
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerEncStates

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Tape Tape.Prog Prog EncW

set_option maxHeartbeats 6000000 in
attribute [local irreducible] PolyCost in
/-- A full arithmetic execution consists of four sequential phases on the actual loader output. -/
theorem arithmetic_clock_upper (S : ℕ) (hS : 0 < S) : PolyCost (arithmeticClock S hS) 26 := by
  apply ((first_row_clock_degree S hS).add ((helper_clock_degree S hS).add
    ((aut_clock_degree S hS).add (final_clock_degree S hS)))).mono
  intro t
  unfold arithmeticClock
  simp only [encCoreP,map_seq_enc,map_map_enc,timeBoundT_seq]
  exact le_rfl

private theorem enc_tapes (S : ℕ) (hS : 0 < S) (t : ℕ) :
    (encMachine S hS t).tapes = 326 := rfl

attribute [local irreducible] encMachine PolyCost

/-- Upper bound for the complete machine, including its transition table. -/
theorem encryption_machine_upper (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => (encMachine S hS t).cost) 26 :=
  Machine.polyCost_bitLength (M := fun t => encMachine S hS t) (a := 26) (b := 11) (k := 326) (enc_tapes S hS)
    (encryption_clock_of_arithmetic (S := S) (d := 26) hS (arithmetic_clock_upper S hS)) (encryption_states_degree S hS)

/-- The n-call term used by the PE primitive includes the transition table once. -/
theorem encryption_charged_upper (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => (t+1)*(encMachine S hS t).time + (encMachine S hS t).descLen) 27 := by
  have hn : PolyCost (fun t : ℕ => t+1) 1 := by simpa only [id_eq,Nat.max_zero] using PolyCost.index.add (PolyCost.const 1)
  have ht := encryption_clock_of_arithmetic hS (arithmetic_clock_upper S hS)
  exact ((hn.mul ht).add (encryption_machine_upper S hS)).mono fun _ =>
    Nat.add_le_add_left (Nat.le_add_left ..) _

end AdvancedEncryption.ExpLUT.LayerFamily
