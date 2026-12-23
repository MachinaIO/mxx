import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerLoaderLower
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerBlockCost
import SigabaNeoStd.Machines.Prog.FirstRoundLower

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Tape Tape.Prog Prog EncW EncTight SigabaNeo.Encode

/-- Degree codes of the tail inputs needed by the first-round clock lower bound.
A zero permits an empty register and code d+1 requires at least n^d cells. -/
private def initialCode (i : Fin 104) : ℕ :=
  match i.val with
  | 9 | 10 => 12
  | 25 | 26 | 28 | 29 | 34 => 3
  | 27 | 37 | 38 => 5
  | 30 | 31 | 32 => 7
  | 35 => 2
  | 15 | 33 | 36 => 1
  | _ => 0

private theorem ring_floor {S n : ℕ} (hS : 0 < S) : n^2 ≤ (dimensions (address S) n).N := by
  have b : 1 ≤ address S := by
    unfold address
    by_contra! h
    have hz : Nat.clog 2 (S*256) = 0 := by omega
    have := Nat.le_pow_clog (by decide : 1 < 2) (S*256)
    rw [hz,pow_zero] at this
    omega
  have h := Nat.lt_pow_succ_log_self (b := 2) (by decide) (n+1)
  rw [←Nat.log2_eq_log_two,pow_succ] at h
  change n^2 ≤ 2^(address S+1+2*(n+1).log2)
  rw [pow_add, Nat.mul_comm 2, pow_mul]
  calc n^2 ≤ (2^(n+1).log2*2)^2 := Nat.pow_le_pow_left (by omega) _
       _ = 4*(2^(n+1).log2)^2 := by ring
       _ ≤ _ := Nat.mul_le_mul_right _ (Nat.pow_le_pow_right (by decide : 0 < 2) (by omega : 2 ≤ address S+1))

private theorem digits_floor (b n : ℕ) : n^2+1 ≤ (dimensions b n).K := by
  change _ ≤ 1024*((b+16)*(n+1))^2
  have h := Nat.le_mul_of_pos_left (n+1) (by omega : 0 < b+16)
  nlinarith [Nat.pow_le_pow_left h 2]

theorem dimension_floors (S : ℕ) (hS : 0 < S) (n : ℕ) :
    n^2 ≤ (dimensions (address S) n).N ∧ n^2+1 ≤ (dimensions (address S) n).K :=
  ⟨ring_floor hS,digits_floor _ _⟩

private theorem code_mono {n : ℕ} (hn : 1 ≤ n) : Monotone (FirstRound.value n) := by
  intro a b h
  cases a with
  | zero => exact Nat.zero_le _
  | succ a =>
    cases b with
    | zero => omega
    | succ b => exact Nat.pow_le_pow_right hn (Nat.le_of_succ_le_succ h)

set_option maxRecDepth 12000 in
set_option maxHeartbeats 6000000 in
private theorem registers_floor (D : Dims) (n S : ℕ) (hn : n^2 ≤ D.N) (hk : n^2+1 ≤ D.K)
    (i : Fin 104) (hi : i ≠ 0) :
    FirstRound.value n (initialCode i) ≤
      initB (EncW.Layer.encInitOps D n S) (fun _ => 0) (tailSlot i) := by
  have nk : n^4 ≤ D.N*D.K := by
    rw [show 4 = 2+2 by decide,pow_add]
    exact Nat.mul_le_mul hn (by omega)
  have row : n^6 ≤ D.K*(D.N*D.K) := by
    rw [show 6 = 2+4 by decide,pow_add]
    exact Nat.mul_le_mul (by omega) nk
  have field : n^11 ≤ n*D.K^2*(D.K*(D.N*D.K)) := by
    have a := Nat.mul_le_mul (Nat.pow_le_pow_left (show n^2 ≤ D.K by omega) 2) row
    have b := Nat.mul_le_mul_left n a
    convert b using 1 <;> ring
  by_cases hz : initialCode i = 0
  · rw [hz]; exact Nat.zero_le _
  have bound : i.val < 39 := by
    contrapose! hz
    unfold initialCode
    split <;> omega
  obtain ⟨i,h⟩ := i
  change i < 39 at bound
  interval_cases i <;> try (exfalso; apply hz; rfl)
  all_goals simp only [EncW.Layer.encInitOps,EncW.Layer.publicInitOps,EncW.Layer.coinInitOps,
    EncW.Layer.templateInitOps,finRange8,zeroInit,List.map_cons,List.map_nil,List.cons_append,
    List.nil_append,initB]
  all_goals norm_num [initialCode, FirstRound.value,Function.update_apply, bSlot,helperSlot,autSlot,
    tailSlot,phaseSlot,Fin.ext_iff, fixedSize, Enum.length_prod, len_fin, Col, Dig]
  all_goals first | assumption | omega | (ring_nf at field row nk ⊢; omega)

private def tailEmb : Fin 104 ↪ Fin 326 := ⟨coreTape ∘ tailSlot,coreTape_inj.comp tailSlot_inj⟩

private theorem tail_floor (S : ℕ) (hS : 0 < S) (t : ℕ) :
    let D := dimensions (address S) (t+1)
    let l := tailEntry D (t+1) S (loaderEntry S hS t)
    ∀ i, FirstRound.value (t+1) (initialCode i) ≤ l (tailEmb i) := by
  intro D l i
  by_cases h0 : i = 0
  · subst i; exact Nat.zero_le _
  · have a : ∀ j, autSlot j ≠ tailSlot i := fun j =>
      phaseSlot_separate (by decide) (by decide) (by decide) j i h0
    change _ ≤ lenBoundT (map (coreTape ∘ autSlot) (autBlocksP D 0 D.b)) (afterHelpers S hS t) (coreTape (tailSlot i))
    rw [lenBoundT_map_off (coreTape ∘ autSlot) _ (fun j e => a j (coreTape_inj e)),
      after_helpers_off tailSlot i (fun j => phaseSlot_separate (by decide) (by decide) (by decide) j i h0)
        (fun j => phaseSlot_separate (by decide) (by decide) (by decide) j i h0)]
    exact (registers_floor D (t+1) S (ring_floor hS) (digits_floor ..) i h0).trans (arithmetic_register_floor S hS t _)

set_option maxRecDepth 200000 in
set_option maxHeartbeats 30000000 in
private theorem tail_code : 27 ≤ (FirstRound.analyzeAt 9 tailP initialCode).1 := by decide +kernel

theorem encryption_arithmetic_lower (S : ℕ) (hS : 0 < S) (t : ℕ) :
    (t+1)^26 ≤ arithmeticClock S hS t := by
  let D := dimensions (address S) (t+1)
  let l := tailEntry D (t+1) S (loaderEntry S hS t)
  have h := (FirstRound.soundAt 9 (Nat.succ_pos t) tailP initialCode (l ∘ tailEmb) (tail_floor S hS t)).1
  have hb := ((code_mono (Nat.succ_pos t) tail_code).trans h).trans (timeBoundT_le_map tailEmb tailP l)
  unfold arithmeticClock
  simp only [encCoreP,map_seq_enc,map_map_enc,timeBoundT_seq]
  exact hb.trans ((Nat.le_add_left ..).trans ((Nat.le_add_left ..).trans (Nat.le_add_left ..)))

end AdvancedEncryption.ExpLUT.LayerFamily
