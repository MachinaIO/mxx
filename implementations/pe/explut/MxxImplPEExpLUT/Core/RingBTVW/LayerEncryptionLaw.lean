import MxxImplPEExpLUT.Core.RingBTVW.LayerEncryptionCoins

/-! Exact output distribution of the indexed randomized encryption machine. -/
namespace AdvancedEncryption.RingBTVW.LayerProgram.Encryption
open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices SigabaNeo.Lattices.Algo SigabaNeo.Tape SigabaNeo.Tape.XProg
  Matrix Fresh Cslib Cslib.Probability
open AdvancedEncryption.RingBTVW.Prog PE.BranchingProgram
section
variable {N K k n : ℕ} (hk : 2^K < 2^k) (c : Conf N K k)
local instance : Enum (paramsAt (N := N) n hk).Attr := inferInstanceAs (Enum (Input n))
local instance : Enum (paramsAt (N := N) n hk).ctBits.Index :=
  inferInstanceAs (Enum (Fin 2 × Fresh.Col k × Fin k × Fin N))
local instance : DecidableEq (paramsAt (N := N) n hk).ctBits.Index :=
  inferInstanceAs (DecidableEq (Fin 2 × Fresh.Col k × Fin k × Fin N))
theorem tmpl_lt : ∀ p ∈ templates n hk c, ∀ t : Fin 124, 39 ≤ t.val → p.1 ≠ t := by
  intro p hp t ht
  simp only [templates, List.mem_cons, List.not_mem_nil, or_false] at hp
  rcases hp with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
    (intro h; rw [← h] at ht; simp at ht)

set_option maxHeartbeats 16000000 in
set_option maxRecDepth 100000 in
/-- **The tail of `Enc`**: from the words of the fields and the coins on the tapes `1 … 12` (the
other tapes below `124` blank but `120`), the output tape receives the tuple of the ciphertext. -/
theorem law_coreAndOutput (hN : 0 < N) (hK : 0 < K) (mpk : MPK (paramsAt (N := N) n hk) (Fin c.d) (TrapCol k)) (x : Growing.Attribute n) (b : Bool)
    (r : EncCoins (paramsAt (N := N) n hk) (Fin c.d) (TrapCol k))
    (rr : (paramsAt (N := N) n hk).Attr × RingBTVW.Fresh.Col k → (Fin c.d → Bool)) (hRm : r.Rm = rMat (S := paramsAt (N := N) n hk) rr)
    (s : Store 124) (hS : ∀ i : Fin 124, (i.val = 0 ∨ 13 ≤ i.val) → i.val ≠ 120 → s i = [])
    (h1 : s 1 = (matEnc (N := N) (K := K) (Fin 1) (Fin c.d)).enc mpk.B₀)
    (h2 : s 2 = (matEnc (N := N) (K := K) (Fin 1) (TrapCol k)).enc mpk.B₁)
    (h3 : s 3 = (FixedEnc.fun (α := (paramsAt (N := N) n hk).Attr × (paramsAt (N := N) n hk).ctBits.Index)
      (matEnc (N := N) (K := K) (Fin 1) (RingBTVW.Fresh.Col k))).enc mpk.Bj)
    (h4 : s 4 = (ringEnc N K).enc mpk.p) (h5 : s 5 = Growing.encAttribute n x) (h6 : s 6 = [b])
    (h7 : s 7 = (ringEnc N K).enc r.s)
    (h8 : s 8 = (matEnc (N := N) (K := K) (Fin 1) (Fin c.d)).enc r.e₀)
    (h9 : s 9 = (matEnc (N := N) (K := K) (Fin 1) (TrapCol k)).enc r.e₁)
    (h10 : s 10 = (randomMatrixCodec c n).enc (rMat (S := paramsAt (N := N) n hk) rr))
    (h11 : s 11 = (errorCodec (N := N) hk n).enc r.ej) (h12 : s 12 = (ringEnc N K).enc r.e') :
    ((coreAndOutput n hk c).law s).map (fun s => s 122) =
      PMF.pure (encodeTuple [(ciphertextCodec hk c n).enc (encrypt mpk (inputBits x) b r)]) := by
  rw [coreAndOutput, law_seq, law_natL _ s (templates_ne n hk c) (hS 123 (by simp) (by simp)),
    PMF.pure_bind, law_seq, law_frame, law_prog_run _ noGrow_encCoreP, PMF.pure_map, PMF.pure_bind,
    law_frameApP (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) _ ?q1 ?q2,
    PMF.pure_map]
  · set S1 := (templates n hk c).foldl (fun (t : Store 124) (q : Fin 124 × ℕ) =>
      Function.update t q.1 (List.replicate q.2 false)) s with hS1
    have h0 : embedF e120 S1 (encCoreP.run fun j => S1 (e120 j)) 0 =
        encCoreP.run (fun j => S1 (e120 j)) 0 := embedF_apply_self e120 S1 _ 0
    have h122 : embedF e120 S1 (encCoreP.run fun j => S1 (e120 j)) 122 = [] := by
      rcases embedF_cases e120 S1 (encCoreP.run fun j => S1 (e120 j)) 122 with ⟨-, h⟩ | ⟨j, hj, -⟩
      · rw [h, hS1]; simp [templates, hS]
      · exact absurd (congrArg Fin.val hj) (by simp; omega)
    have cell0 : S1 (e120 0) = List.replicate (ciphertextBits n hk c) false := rfl
    have cell1 : S1 (e120 1) = s 1 := rfl
    have cell2 : S1 (e120 2) = s 2 := rfl
    have cell3 : S1 (e120 3) = s 3 := rfl
    have cell4 : S1 (e120 4) = s 4 := rfl
    have cell5 : S1 (e120 5) = s 5 := rfl
    have cell6 : S1 (e120 6) = s 6 := rfl
    have cell7 : S1 (e120 7) = s 7 := rfl
    have cell8 : S1 (e120 8) = s 8 := rfl
    have cell9 : S1 (e120 9) = s 9 := rfl
    have cell10 : S1 (e120 10) = s 10 := rfl
    have cell11 : S1 (e120 11) = s 11 := rfl
    have cell12 : S1 (e120 12) = s 12 := rfl
    have cell13 : S1 (e120 13) = List.replicate (K) false := rfl
    have cell14 : S1 (e120 14) = List.replicate (N) false := rfl
    have cell15 : S1 (e120 15) = List.replicate (N * K) false := rfl
    have cell16 : S1 (e120 16) = List.replicate (1) false := rfl
    have cell17 : S1 (e120 17) = List.replicate (1) false := rfl
    have cell18 : S1 (e120 18) = List.replicate (k) false := rfl
    have cell19 : S1 (e120 19) = List.replicate (c.d) false := rfl
    have cell20 : S1 (e120 20) = List.replicate (nTrap k) false := rfl
    have cell21 : S1 (e120 21) = List.replicate (2 * k) false := rfl
    have cell22 : S1 (e120 22) = List.replicate ((8*n)) false := rfl
    have cell23 : S1 (e120 23) = List.replicate (2 * k * (N * K)) false := rfl
    have cell24 : S1 (e120 24) = List.replicate (2 * (2 * k) * (N * K)) false := rfl
    have cell25 : S1 (e120 25) = List.replicate (2 * (2 * k) * N) false := rfl
    have cell26 : S1 (e120 26) = List.replicate (2 * k * N) false := rfl
    have cell27 : S1 (e120 27) = List.replicate ((8*n) * (2 * (2 * k))) false := rfl
    have cell28 : S1 (e120 28) = List.replicate ((k - K) * N) false := rfl
    have cell29 : S1 (e120 29) = List.replicate (rowCount (N := N) n hk) false := rfl
    have cell30 : S1 (e120 30) = List.replicate (1 * c.d * (N * K)) false := rfl
    have cell31 : S1 (e120 31) = List.replicate (c.d * N) false := rfl
    have cell32 : S1 (e120 32) = List.replicate (1 * nTrap k * (N * K)) false := rfl
    have cell33 : S1 (e120 33) = List.replicate (nTrap k * N) false := rfl
    have cell34 : S1 (e120 34) = List.replicate ((8*n) * (2 * (2 * k) * (N * K))) false := rfl
    have cell35 : S1 (e120 35) = List.replicate ((8*n) * (2 * (2 * k)) * (k * N)) false := rfl
    have cell36 : S1 (e120 36) = List.replicate (rowCount (N := N) n hk * (1 * (2 * k) * (N * K))) false := rfl
    have cell37 : S1 (e120 37) = List.replicate (N * K - K) false := rfl
    have cell38 : S1 (e120 38) = List.replicate (k * (N * K)) false := rfl
    simp only [Function.update_self, h122, List.nil_append, h0]
    rw [encCore_out (n := n) hk c hN hK mpk x b r rr hRm]
    · rw [show encodeTuple [(ciphertextCodec hk c n).enc (encrypt mpk (inputBits x) b r)] =
        Turing.MultiTapeTM.frame ((ciphertextCodec hk c n).enc (encrypt mpk (inputBits x) b r)) ++ []
        from rfl, List.append_nil]
    · intro i hi
      show S1 (e120 i) = []
      rw [hS1, foldl_upd_not_mem _ _ _ (fun p hp => tmpl_lt (n := n) hk c p hp (e120 i) (by simp; omega))]
      exact hS _ (Or.inr (by simp; omega)) (by simp; omega)
    · simpa only [List.length_replicate, Nat.mul_comm 8 n] using congrArg List.length cell0
    · exact cell1.trans h1
    · exact cell2.trans h2
    · exact cell3.trans h3
    · exact cell4.trans h4
    · exact cell5.trans h5
    · exact cell6.trans h6
    · exact cell7.trans h7
    · exact cell8.trans h8
    · exact cell9.trans h9
    · exact cell10.trans h10
    · exact cell11.trans h11
    · exact cell12.trans h12
    · simpa only [List.length_replicate, Nat.mul_comm 8 n] using congrArg List.length cell13
    · simpa only [List.length_replicate, Nat.mul_comm 8 n] using congrArg List.length cell14
    · simpa only [Nat.mul_comm 8 n] using cell15
    · simpa only [List.length_replicate, Nat.mul_comm 8 n] using congrArg List.length cell16
    · simpa only [List.length_replicate, Nat.mul_comm 8 n] using congrArg List.length cell17
    · simpa only [List.length_replicate, Nat.mul_comm 8 n] using congrArg List.length cell18
    · simpa only [List.length_replicate, Nat.mul_comm 8 n] using congrArg List.length cell19
    · simpa only [List.length_replicate, Nat.mul_comm 8 n] using congrArg List.length cell20
    · simpa only [List.length_replicate, Nat.mul_comm 8 n] using congrArg List.length cell21
    · simpa only [List.length_replicate, Nat.mul_comm 8 n] using congrArg List.length cell22
    · simpa only [Nat.mul_comm 8 n] using cell23
    · simpa only [Nat.mul_comm 8 n] using cell24
    · simpa only [List.length_replicate, Nat.mul_comm 8 n] using congrArg List.length cell25
    · simpa only [List.length_replicate, Nat.mul_comm 8 n] using congrArg List.length cell26
    · simpa only [List.length_replicate, Nat.mul_comm 8 n] using congrArg List.length cell27
    · simpa only [List.length_replicate, Nat.mul_comm 8 n] using congrArg List.length cell28
    · simpa only [List.length_replicate, Nat.mul_comm 8 n] using congrArg List.length cell29
    · simpa only [List.length_replicate, Nat.mul_comm 8 n] using congrArg List.length cell30
    · simpa only [List.length_replicate, Nat.mul_comm 8 n] using congrArg List.length cell31
    · simpa only [List.length_replicate, Nat.mul_comm 8 n] using congrArg List.length cell32
    · simpa only [List.length_replicate, Nat.mul_comm 8 n] using congrArg List.length cell33
    · simpa only [Nat.mul_comm 8 n] using cell34
    · simpa only [Nat.mul_comm 8 n] using cell35
    · simpa only [Nat.mul_comm 8 n] using cell36
    · simpa only [List.length_replicate, Nat.mul_comm 8 n] using congrArg List.length cell37
    · simpa only [List.length_replicate, Nat.mul_comm 8 n] using congrArg List.length cell38
  all_goals
    rcases embedF_cases e120 _ _ _ with ⟨-, h⟩ | ⟨j, hj, -⟩
    · rw [h, foldl_upd_not_mem _ _ _ (fun p hp => tmpl_lt (n := n) hk c p hp _ (by decide))]
      exact hS _ (Or.inr (by decide)) (by decide)
    · exact absurd (congrArg Fin.val hj) (by simp; omega)

variable (header : List Bool)
set_option maxHeartbeats 16000000 in
/-- **The law of `Enc`**: on the input `encodeTuple [header, mpk, x, [M]]`, the output tape has the
law of the encoded `ct ← encM mpk x M`. -/
theorem law_program [NeZero c.d] (hN : 0 < N) (hK : 0 < K) (X : ChiSampler c) (mpk : MPK (paramsAt (N := N) n hk) (Fin c.d) (TrapCol k))
    (x : Growing.Attribute n) (b : Bool) :
    ((program n hk c header X).law (inputStore 120 (encodeTuple [header, (publicCodec n hk c).enc mpk, Growing.encAttribute n x, [b]]))).map
      (fun s => s 122) =
      ((coins hk c n).map (encrypt mpk (inputBits x) b)).map fun ct => encodeTuple [(ciphertextCodec hk c n).enc ct] := by
  have hχT : catPow (μχ c) N = (χR c).map (ringEnc N K).enc := (χR_enc c).symm
  have hχE : ∀ (ι : Type) [Fintype ι] [DecidableEq ι] [Enum ι],
      catPow (μχ c) ((Enum.list (α := ι)).length * N) =
      (rowLaw (χR c) ι).map (matEnc (N := N) (K := K) (Fin 1) ι).enc := by
    intro ι _ _ _
    rw [rowLaw_enc, χR_enc, catPow_mul]
  have hRm : catPow (μB N K) (((8*n)*(2*k)*c.d)) =
      (Cslib.Probability.PMF.pi fun _ : (paramsAt (N := N) n hk).Attr × RingBTVW.Fresh.Col k =>
        PMF.uniformOfFintype (Fin c.d → Bool)).map fun rr => (randomMatrixCodec c n).enc (rMat (S := paramsAt (N := N) n hk) rr) := by
    have len : (Enum.list (α := (paramsAt (N := N) n hk).Attr × Fresh.Col k)).length * (List.finRange c.d).length = (8*n)*(2*k)*c.d := by
      change (Enum.list (α := Fin (n*8) × Fresh.Col k)).length * _ = _
      simp only [Enum.length_prod, Algo.len_fin, List.length_finRange]; ring
    rw [← len]
    refine (rmLaw_eq (n := n) hk c hN hK).symm.trans ?_
    exact PMF.map_comp _ _ _
  rw [program, law_seq, law_parseProgram n hk c header mpk x b _ (by simp [inputStore])
    (fun i h1 h2 => by
      rw [inputStore, Function.update_of_ne (fun h => by subst h; simp at h2)]) (by simp [inputStore]) (by simp [inputStore]),
    PMF.pure_bind]
  rw [PMF.map_comp, lawCoinsC_eq (n := n), lawRmBin]
  simp only [PMF.map_bind, PMF.pure_map, PMF.bind_map]
  rw [law_seq_smp124 (law_coinsF5 _) _ _ (unif_ring N K).symm _ _ (by smp_tac), PMF.map_bind]
  refine congrArg _ (funext fun sv => ?_)
  rw [law_seq_smp124 (law_repF X.law _) _ _ (hχE (Fin c.d)) _ _ (by smp_tac), PMF.map_bind]
  refine congrArg _ (funext fun e₀ => ?_)
  rw [law_seq_smp124 (law_repF X.law _) _ _ hχT _ _ (by smp_tac), PMF.map_bind]
  refine congrArg _ (funext fun σ => ?_)
  rw [law_seq_smp124 (law_repF X.law _) _ _ (hχE (RingBTVW.Fresh.Col k)) _ _ (by smp_tac), PMF.map_bind]
  refine congrArg _ (funext fun ea => ?_)
  rw [law_seq_smp124 (law_repF X.law _) _ _ (hχE (RingBTVW.Fresh.Col k)) _ _ (by smp_tac), PMF.map_bind]
  refine congrArg _ (funext fun ez => ?_)
  rw [law_seq_smp124 (law_repF law_entB _) _ _ hRm _ _ (by smp_tac), PMF.map_bind]
  refine congrArg _ (funext fun rr => ?_)
  simp only [Function.comp_apply, PMF.map_bind]
  rw [law_seq_smp124 (law_repF (law_entF c.w) ((rowCount (N := N) n hk * (2*k)*N))) _ _
    (by
      have len : (Enum.list (α := JC (paramsAt (N := N) n hk) × Fin N)).length =
          rowCount (N := N) n hk * (2*k)*N := by
        change (Enum.list (α := (((paramsAt (N := N) n hk).Attr × (paramsAt (N := N) n hk).ctBits.Index) × Fresh.Col k) × Fin N)).length = _
        rw [Enum.length_prod, Enum.length_prod, Algo.len_col, Algo.len_fin]; rfl
      exact len ▸ (eLaw_eq (n := n) hk c).symm) _ _ (by smp_tac),
    PMF.map_bind]
  refine congrArg _ (funext fun ej => ?_)
  rw [law_seq_smp124 (law_repF X.law _) _ _ hχT _ _ (by smp_tac), PMF.map_bind]
  refine congrArg _ (funext fun e' => ?_)
  rw [PMF.pure_map, law_coreAndOutput (n := n) hk c hN hK mpk x b ⟨sv, e₀, trapRowU' σ ea ez, rMat rr, ej, e'⟩ rr rfl]
  · rfl
  · intro i h1 h2
    repeat (rw [Function.update_of_ne (by intro h; subst h; simp [eSm_apply] at h1 h2)])
    rw [inputStore, Function.update_of_ne (fun h => h2 (by subst h; rfl))]
  all_goals simp only [Function.update_apply, eSm_apply, Matrix.cons_val_zero, inputStore]
  all_goals (simp (config := { decide := true }) only [ite_true, ite_false, List.nil_append]
             try rfl)
  all_goals rw [trapRow_enc, List.append_assoc]

end

open Family

theorem enc_run (S : ℕ) (hS : 0 < S) (n : ℕ) :
    let m := parameterIndex S n
    let L := predicateBound S n
    let c := config m L
    let header := PE.paramsWord (Growing.univ S hS n) (linearUseParams n)
    ∀ pk (x : Growing.Attribute n) (b : Bool),
      (machine S hS n).run (encodeTuple [header,(publicCodec n (digit_capacity m) c).enc pk,
        Growing.encAttribute n x,[b]]) =
        (encryptionCoins m n L).map (fun r => encodeTuple [(ciphertextCodec (digit_capacity m) c n).enc
          (encrypt pk (inputBits x) b r)]) := by
  intro m L c header pk x b
  haveI : NeZero c.d := ⟨(Nat.two_pow_pos _).ne'⟩
  rw [run_program S hS n pk x b]
  exact (law_program (n := n) (digit_capacity m) c header (Nat.two_pow_pos _) (Nat.two_pow_pos _)
    (sampler m L) pk x b).trans (PMF.map_comp ..)

end AdvancedEncryption.RingBTVW.LayerProgram.Encryption
