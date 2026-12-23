import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerInitCost
import MxxImplPEExpLUT.Core.ExpLUT.Prog.EncSize
import SigabaNeoStd.Machines.Prog.TableCost

/-! State count of the complete public encryption machine for positive layer counts. -/
namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.XProg Prog EncW
open AdvancedEncryption.RingBTVW.Prog

private theorem literal_degree {k d} (i j : Fin k) {f : ℕ → ℕ} (h : PolyCost f d) :
    PolyCost (fun t => (natP i j (f t)).size) d := by
  simpa only [Nat.zero_add,Nat.max_zero] using
    (((PolyCost.const 195).mul h).add (.const 36)).mono
      (f := fun t => (natP i j (f t)).size) (fun _ => size_natP_le _ _ _ _ Nat.lt_two_pow_self)

private theorem prepare_size (D : Dims) (t e : ℕ) :
    (EncW.Layer.widePrepare D t 16 6 e).size ≤
      2*(cbdPM 16 6 D.K).size + (entF D.K e).size + 585*coinsAllowance D (t+1)+10441 := by
  have cnt := coinsAllowance_counts D (t+1)
  have h := Nat.lt_two_pow_self (n := coinsAllowance D (t+1))
  have a := size_repF_le (cbdPM 16 6 D.K) (n := nEncSmall D*D.N) (lt_of_le_of_lt (by omega) h)
  have b := size_repF_le (entF D.K e) (n := EncW.Layer.nFl D (t+1)*D.N) (lt_of_le_of_lt (by omega) h)
  have c := size_repF_le (cbdPM 16 6 D.K) (n := D.N) (lt_of_le_of_lt (by omega) h)
  have p := size_parse_le
  simp only [EncW.Layer.widePrepare,EncW.Layer.prepare,EncW.Layer.encCoinsP,cbdManyP,floodManyP,cbdRP,
    size_frame,XProg.size_seq,size_prog]
  omega

local macro "states_degree" : tactic => `(tactic| repeat' first
  | with_reducible assumption
  | with_reducible exact PolyCost.const _
  | with_reducible apply literal_degree
  | with_reducible apply PolyCost.add
  | with_reducible apply PolyCost.mul
  | with_reducible apply PolyCost.sub)

private theorem chain_degree (K : ℕ → ℕ) (hk : PolyCost K 2) (f j : ℕ) :
    PolyCost (fun n => (chainPM (K n) 6 16 f j).size) 2 := by
  have leaf (v : ℤ) : PolyCost (fun n => (leafP (K n) 6 v).size) 2 := by
    simp only [leafP,withCount,XProg.size_seq]
    apply PolyCost.weaken
    · states_degree
    · decide
  induction f generalizing j with
  | zero => exact leaf _
  | succ f ih =>
    have a := leaf (mv ((j:ℤ)-(↑(16:ℕ):ℤ)))
    have c := ih (j+1)
    simp only [chainPM,XProg.size_ifBlank,XProg.size_seq]
    apply PolyCost.weaken
    · states_degree
    · decide

private theorem prepare_degree (S : ℕ) : PolyCost (fun t => (preparation S t).size) 11 := by
  let b := address S
  let K t := (dimensions b (t+1)).K
  let e t := floodBits b (t+1)
  have hk0 : PolyCost (fun n => (dimensions b n).K) 2 :=
    ⟨1024*(b+16)^2, fun n => by change 1024*((b+16)*(n+1))^2 ≤ _; rw [mul_pow,←mul_assoc]⟩
  have hk : PolyCost K 2 := hk0.succIndex
  have c := chain_degree K hk 32 0
  have cbd : PolyCost (fun t => (cbdPM 16 6 (K t)).size) 2 := by
    simp only [cbdPM,XProg.size_seq]
    apply PolyCost.weaken
    · states_degree
    · decide
  have mn : PolyCost (fun t => min (e t) (K t)) 2 := hk.mono fun _ => min_le_right ..
  have flood : PolyCost (fun t => (entF (K t) (e t)).size) 2 := by
    simp only [entF,coinsF,zerosF,withCount,XProg.size_seq]
    apply PolyCost.weaken
    · states_degree
    · decide
  have u := (allowance_degree b).succIndex
  exact (((((PolyCost.const 2).mul cbd).add flood).add ((PolyCost.const 585).mul u)).add
    (.const 10441)).mono (fun t => prepare_size _ t _)

private theorem normalized_size (S : ℕ) :
    PolyCost (fun t => (EncW.Layer.normalizeInputsP (dimensions (address S) (t+1)) t).size) 11 := by
  apply ((PolyCost.const 20000).add ((PolyCost.const 120).mul (loader_capacity_degree S))).mono
  intro t
  let D := dimensions (address S) (t+1)
  have a : EncW.Layer.publicLength D t ≤ loaderCapacity S t := Nat.le_add_left ..
  have b := (coinLength_le_public D t).trans ((public_size D (t+1)).ge.trans
    (show fixedSize (mpkEncAt D (t+1)) ≤ EncW.Layer.publicLength D t from Nat.le_add_right ..))
  have hl : inputScratch.length ≤ 326 := (List.length_filter_le _ _).trans (by simp)
  change (EncW.Layer.normalizeInputsP D t).size ≤ _
  simp only [EncW.Layer.normalizeInputsP,Tape.Prog.size,size_trimP,size_eraseP]
  omega

theorem encryption_states_degree (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => (encMachine S hS t).states) 11 := by
  let D t := dimensions (address S) (t+1)
  have core : PolyCost (fun t => (encCoreP (D t)).size) 0 := by
    simp only [EncW.size_encCoreP,show ∀ t, (D t).b = address S from fun _ => rfl]
    exact PolyCost.const _
  have front := prepare_degree S
  have init := (loader_program_degree S).succIndex
  have norm := normalized_size S
  simp only [encMachine,EncW.Layer.encryptionMachine,XProg.states_toMachineT,XProg.card_state,EncW.Layer.encProgram,EncW.Layer.encryptionP,
    EncW.Layer.cleanCoreP,EncW.Layer.initializedCoreP,XProg.size_seq,size_prog,Tape.Prog.size_seq,Tape.Prog.size_map]
  dsimp only [D, preparation] at core front
  apply PolyCost.weaken
  · states_degree
  · decide

/-- The public-key trim alone supplies at least one state per key bit. -/
theorem encryption_states_lower (S : ℕ) (hS : 0 < S) (t : ℕ) :
    (t+1)^11 ≤ (encMachine S hS t).states := by
  let D := dimensions (address S) (t+1)
  have hk : (t+1)^11 ≤ EncW.Layer.publicLength D t :=
    (public_lower (address S) (t+1)).trans ((public_size D (t+1)).ge.trans (Nat.le_add_right ..))
  apply hk.trans
  simp only [encMachine, EncW.Layer.encryptionMachine, XProg.states_toMachineT, XProg.card_state,
    EncW.Layer.encProgram, EncW.Layer.encryptionP, XProg.size_seq, size_prog, Tape.Prog.size_seq,
    EncW.Layer.normalizeInputsP, size_trimP]
  dsimp only [D]
  omega

/-- Under the harness Growth comparison the complete encryption transition table has degree 11. -/
theorem encryption_description_tight (S : ℕ) (hS : 0 < S) :
    TightCost (fun t => (encMachine S hS t).descLen) (.polynomial 11 (by decide)) := by
  let M (t : ℕ) : Machine := { encMachine S hS t with time := 0 }
  have hu := Machine.costLe_of_time_states (M := M) (d := 11) (by decide)
    (k := (encMachine S hS 0).tapes) (fun _ => rfl)
    ((PolyCost.const 0).weaken (by decide)) (encryption_states_degree S hS)
  have ub : CostLe (fun t => (encMachine S hS t).descLen) (.polynomial 11 (by decide)) := by
    simpa only [M, Machine.cost, Machine.descLen, Nat.zero_add, Nat.cast_ofNat] using hu
  apply TightCost.of_polynomial _ ub 1
  exact Filter.Eventually.of_forall fun t => by
    have h := encryption_states_lower S hS t
    have hs : t^11 ≤ (encMachine S hS t).states := (Nat.pow_le_pow_left (by omega : t ≤ t+1) 11).trans h
    have bound : t^11 ≤ (encMachine S hS t).descLen := by
      apply hs.trans
      unfold Machine.descLen Machine.entryBits
      exact le_trans (Nat.le_mul_of_pos_left _ (by decide : 0 < 6))
        ((Nat.le_mul_of_pos_right _ (pow_pos (by decide) _)).trans
          ((Nat.le_mul_of_pos_right _ (pow_pos (by decide) _)).trans
            (Nat.le_mul_of_pos_right _ (by omega))))
    simpa using (show (t : ℝ)^11 ≤ ((encMachine S hS t).descLen : ℝ) by exact_mod_cast bound)

end AdvancedEncryption.ExpLUT.LayerFamily
