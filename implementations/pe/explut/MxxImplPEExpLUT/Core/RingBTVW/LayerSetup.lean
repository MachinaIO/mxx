import MxxImplPEExpLUT.Core.RingBTVW.LayerSampling
import MxxImplPEExpLUT.Core.RingBTVW.Prog.SetupEncCost

/-! The honest setup tape program for a byte-layer predicate. -/
namespace AdvancedEncryption.RingBTVW.LayerProgram

open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices SigabaNeo.Lattices.Algo SigabaNeo.Tape
  SigabaNeo.Tape.XProg Matrix Fresh Cslib Cslib.Probability Prog
open PE.BranchingProgram

section

variable {N K k : ℕ} (n : ℕ) (hk : 2^K < 2^k) (c : Conf N K k)

noncomputable abbrev paramsAt := ringSetting N (2^K) k hk (Input n)
local instance : Enum (paramsAt (N := N) n hk).Attr := inferInstanceAs (Enum (Fin (n*8)))
local instance : Enum (paramsAt (N := N) n hk).ctBits.Index :=
  inferInstanceAs (Enum (Fin 2 × Fresh.Col k × Fin k × Fin N))
local instance : DecidableEq (paramsAt (N := N) n hk).ctBits.Index :=
  inferInstanceAs (DecidableEq (Fin 2 × Fresh.Col k × Fin k × Fin N))

noncomputable def publicCodec :=
  ((matEnc (N := N) (K := K) (Fin 1) (Fin c.d)).prod ((matEnc (Fin 1) (TrapCol k)).prod
    ((FixedEnc.fun (α := (paramsAt (N := N) n hk).Attr × (paramsAt (N := N) n hk).ctBits.Index)
      (matEnc (Fin 1) (Fresh.Col k))).prod (ringEnc N K)))).comap
    (fun m : MPK (paramsAt (N := N) n hk) (Fin c.d) (TrapCol k) => (m.B₀, m.B₁, m.Bj, m.p)) (fun a b h => by
      cases a; cases b; simp only [Prod.mk.injEq] at h; obtain ⟨h1, h2, h3, h4⟩ := h; subst h1 h2 h3 h4; rfl)

noncomputable def masterCodec :=
  (publicCodec n hk c).prod ((matEnc (N := N) (K := K) (Fin 1) (Fresh.Col k)).prod (ringEnc N K))

abbrev arrayBits : ℕ :=
  (Enum.list (α := (paramsAt (N := N) n hk).Attr × (paramsAt (N := N) n hk).ctBits.Index)).length * nRowC N K k

def setupProgram (X : ChiSampler c) : XProg 96 :=
  seq (frame eB0 (coinsF (nRowD N K c.d))) <| seq (frame eAa (coinsF (nRowC N K k))) <|
  seq (frame eTt (repF N X.P)) <|
  seq (frame eEe (repF ((Enum.list (α := RingBTVW.Fresh.Col k)).length * N) X.P)) <|
  seq (frame eBj (coinsF (arrayBits (N := N) n hk))) <| seq (frame ePp (coinsF (N * K))) <| setupDet (N := N) (K := K) (k := k)


variable {n hk c} in
/-- **The deterministic part of `Setup`**: from the words of `B₀, a, t, e, B_j, p` on the tapes
`82 … 87` (the tapes `0 … 81`, `88 … 92` blank), the output tape `91` ends with the tuple of the
words of `mpk = (B₀, trapRow a e t, B_j, p)` and `msk = (mpk, e, t)`. -/
theorem law_fields (hN : 0 < N) (hK : 0 < K) (B₀ : Matrix (Fin 1) (Fin c.d) (Rg N K))
    (a : Matrix (Fin 1) (RingBTVW.Fresh.Col k) (Rg N K)) (t : Rg N K)
    (e : Matrix (Fin 1) (RingBTVW.Fresh.Col k) (Rg N K))
    (Bj : (paramsAt (N := N) n hk).Attr × (paramsAt (N := N) n hk).ctBits.Index →
      Matrix (Fin 1) (RingBTVW.Fresh.Col k) (Rg N K)) (p : Rg N K) (s : Store 96)
    (h82 : s 82 = (matEnc (N := N) (K := K) (Fin 1) (Fin c.d)).enc B₀)
    (h83 : s 83 = (matEnc (N := N) (K := K) (Fin 1) (RingBTVW.Fresh.Col k)).enc a)
    (h84 : s 84 = (ringEnc N K).enc t)
    (h85 : s 85 = (matEnc (N := N) (K := K) (Fin 1) (RingBTVW.Fresh.Col k)).enc e)
    (h86 : s 86 = (FixedEnc.fun (α := (paramsAt (N := N) n hk).Attr × (paramsAt (N := N) n hk).ctBits.Index)
      (matEnc (N := N) (K := K) (Fin 1) (RingBTVW.Fresh.Col k))).enc Bj)
    (h87 : s 87 = (ringEnc N K).enc p)
    (hlow : ∀ j : Fin 96, j.val < 82 → s j = []) (h88 : s 88 = []) (h89 : s 89 = [])
    (h90 : s 90 = []) (h91 : s 91 = []) :
    ∃ s', (setupDet (N := N) (K := K) (k := k)).law s = PMF.pure s' ∧
      s' 91 = encodeTuple [(publicCodec n hk c).enc ⟨B₀, trapRow (paramsAt (N := N) n hk) a e t, Bj, p⟩,
        (masterCodec n hk c).enc (⟨B₀, trapRow (paramsAt (N := N) n hk) a e t, Bj, p⟩, e, t)] := by
  set aw := (matEnc (N := N) (K := K) (Fin 1) (RingBTVW.Fresh.Col k)).enc a
  set tw := (ringEnc N K).enc t
  set ew := (matEnc (N := N) (K := K) (Fin 1) (RingBTVW.Fresh.Col k)).enc e
  set bw := (matEnc (N := N) (K := K) (Fin 1) (RingBTVW.Fresh.Col k)).enc (scalar t * a + e)
  have hs0 : s 0 = [] := hlow 0 (by decide)
  unfold setupDet
  -- `a ++ t ++ e`
  rw [law_seq_pure' (law_prim _ _)]
  simp only [Prim.apply]
  rw [law_seq_pure' (law_appC (by decide) (by decide) (by decide) _ (by simp [h88])
    (by simp [h89]) (by simp [h90]))]
  rw [law_seq_pure' (law_appC (by decide) (by decide) (by decide) _ (by simp [h88])
    (by simp [h89]) (by simp [h90]))]
  -- `b = t a + e`
  have hc0 := law_c0P_words (oB := 0) (oS := 2 * k * (N * K)) (d := 2 * k) (N := N) (K := K)
    (aw ++ tw ++ ew) [] aw (tw ++ ew) aw tw ew [] (by simp) rfl (length_rowC a) (by simp)
    (length_rowC a) ((ringEnc N K).length t) (length_rowC e) (by
      rw [show tw = matW N K 1 1 (scalar t) by rw [matW_one_one]; rfl,
        show aw = colsW N K k 1 a from matEnc_cols a, colsW, matMulW_enc, length_matW]; ring)
  have hcw : matAddW N K (1 * (2 * k)) (matMulW N K 1 1 (2 * k) tw aw) ew = bw := c0_wordS a e t
  rw [hcw] at hc0
  rw [law_seq_pure' (law_lift82 hc0 _ (by simp [h83, h84, h85]) (by blank_tac hlow))]
  -- `a ++ b`, then `B₁`
  rw [law_seq_pure' (law_prim _ _), law_seq_pure' (law_prim _ _)]
  simp only [Prim.apply]
  rw [law_seq_pure' (law_appC (by decide) (by decide) (by decide) _ (by simp [h88])
    (by simp [h89]) (by simp [h90]))]
  have hb1 := law_b1P hk hN hK (a, scalar t * a + e)
  rw [← trapRow_eq_toB₁] at hb1
  rw [law_seq_pure' (law_lift82 hb1 _ (by simp [h83]; rfl) (by blank_tac hlow))]
  -- `mpk`
  rw [law_seq_pure' (law_prim _ _), law_seq_pure' (law_prim _ _)]
  simp only [Prim.apply]
  rw [law_seq_pure' (law_appC (by decide) (by decide) (by decide) _ (by simp [h88])
    (by simp [h89]) (by simp [h90]))]
  rw [law_seq_pure' (law_appC (by decide) (by decide) (by decide) _ (by simp [h88])
    (by simp [h89]) (by simp [h90]))]
  rw [law_seq_pure' (law_appC (by decide) (by decide) (by decide) _ (by simp [h88])
    (by simp [h89]) (by simp [h90]))]
  rw [law_seq_pure' (law_frameApP (by decide) (by decide) (by decide) (by decide) (by decide)
    (by decide) _ (by simp [h89]) (by simp [h90]))]
  -- `msk`
  rw [law_seq_pure' (law_appC (by decide) (by decide) (by decide) _ (by simp [h88])
    (by simp [h89]) (by simp [h90]))]
  rw [law_seq_pure' (law_appC (by decide) (by decide) (by decide) _ (by simp [h88])
    (by simp [h89]) (by simp [h90]))]
  rw [law_frameApP (by decide) (by decide) (by decide) (by decide) (by decide)
    (by decide) _ (by simp [h89]) (by simp [h90])]
  refine ⟨_, rfl, ?_⟩
  simp only [Function.update_self, Function.update_apply]
  simp [h82, h84, h85, h86, h87, h91, encodeTuple, publicCodec, masterCodec, FixedEnc.comap,
    FixedEnc.prod, List.append_assoc]
  rfl


variable {n hk c} in
theorem law_output (hN : 0 < N) (hK : 0 < K) (B₀ : Matrix (Fin 1) (Fin c.d) (Rg N K))
    (a : Matrix (Fin 1) (RingBTVW.Fresh.Col k) (Rg N K)) (t : Rg N K)
    (e : Matrix (Fin 1) (RingBTVW.Fresh.Col k) (Rg N K))
    (Bj : (paramsAt (N := N) n hk).Attr × (paramsAt (N := N) n hk).ctBits.Index →
      Matrix (Fin 1) (RingBTVW.Fresh.Col k) (Rg N K)) (p : Rg N K) {s : Store 96}
    (h82 : s 82 = (matEnc (N := N) (K := K) (Fin 1) (Fin c.d)).enc B₀)
    (h83 : s 83 = (matEnc (N := N) (K := K) (Fin 1) (RingBTVW.Fresh.Col k)).enc a)
    (h84 : s 84 = (ringEnc N K).enc t)
    (h85 : s 85 = (matEnc (N := N) (K := K) (Fin 1) (RingBTVW.Fresh.Col k)).enc e)
    (h86 : s 86 = (FixedEnc.fun (α := (paramsAt (N := N) n hk).Attr × (paramsAt (N := N) n hk).ctBits.Index)
      (matEnc (N := N) (K := K) (Fin 1) (RingBTVW.Fresh.Col k))).enc Bj)
    (h87 : s 87 = (ringEnc N K).enc p)
    (hlow : ∀ j : Fin 96, j.val < 82 → s j = []) (h88 : s 88 = []) (h89 : s 89 = [])
    (h90 : s 90 = []) (h91 : s 91 = []) :
    ((setupDet (N := N) (K := K) (k := k)).law s).map (fun s => s 91) =
      PMF.pure (encodeTuple [(publicCodec n hk c).enc ⟨B₀, trapRow (paramsAt (N := N) n hk) a e t, Bj, p⟩,
        (masterCodec n hk c).enc (⟨B₀, trapRow (paramsAt (N := N) n hk) a e t, Bj, p⟩, e, t)]) := by
  obtain ⟨s', hs', h⟩ := law_fields hN hK B₀ a t e Bj p s h82 h83 h84 h85 h86 h87 hlow h88 h89
    h90 h91
  rw [hs', PMF.pure_map, h]

set_option maxHeartbeats 2000000 in
theorem law_setupProgram (hN : 0 < N) (hK : 0 < K) (X : ChiSampler c) (x : List Bool) :
    ((setupProgram n hk c X).law (inputStore 94 x)).map (fun s => s 91) =
      (setupLaw (S := paramsAt (N := N) n hk) (Wd := Fin c.d) (polyOf c.χc)).map fun v => encodeTuple [(publicCodec n hk c).enc v.1, (masterCodec n hk c).enc v.2] := by
  have hχT : catPow (μχ c) N = (χR c).map (ringEnc N K).enc := (χR_enc c).symm
  have hχE : catPow (μχ c) ((Enum.list (α := RingBTVW.Fresh.Col k)).length * N) =
      (rowLaw (χR c) (RingBTVW.Fresh.Col k)).map (matEnc (N := N) (K := K) (Fin 1) (RingBTVW.Fresh.Col k)).enc := by
    rw [rowLaw_enc, χR_enc, catPow_mul]
  unfold setupProgram setupLaw
  simp only [Cslib.Probability.PMF.monad_bind_eq_bind, Cslib.Probability.PMF.monad_pure_eq_pure,
    PMF.map_bind, PMF.pure_map]
  rw [law_seq_smp (e := eB0) (fun j hj => by fin_cases j <;> simp_all [eB0]) (law_coinsF5 _) _ _
    (unif_row (Fin c.d)).symm _ _ (by mid_tac), PMF.map_bind]
  refine congrArg _ (funext fun B₀ => ?_)
  rw [law_seq_smp (e := eAa) (fun j hj => by fin_cases j <;> simp_all [eAa]) (law_coinsF5 _) _ _
    (unif_row (RingBTVW.Fresh.Col k)).symm _ _ (by mid_tac), PMF.map_bind]
  refine congrArg _ (funext fun a => ?_)
  rw [law_seq_smp (e := eTt) (fun j hj => by fin_cases j <;> simp_all [eTt]) (law_repF X.law _) _ _
    hχT _ _ (by mid_tac), PMF.map_bind]
  refine congrArg _ (funext fun t => ?_)
  rw [law_seq_smp (e := eEe) (fun j hj => by fin_cases j <;> simp_all [eEe]) (law_repF X.law _) _ _
    hχE _ _ (by mid_tac), PMF.map_bind]
  refine congrArg _ (funext fun e => ?_)
  rw [law_seq_smp (e := eBj) (fun j hj => by fin_cases j <;> simp_all [eBj]) (law_coinsF5 _) _ _
    (unif_fun _ (unif_row (RingBTVW.Fresh.Col k))).symm _ _ (by mid_tac), PMF.map_bind]
  refine congrArg _ (funext fun Bj => ?_)
  rw [law_seq_smp (e := ePp) (fun j hj => by fin_cases j <;> simp_all [ePp]) (law_coinsF5 _) _ _
    (unif_ring N K).symm _ _ (by mid_tac), PMF.map_bind]
  refine congrArg _ (funext fun p => ?_)
  rw [law_output hN hK B₀ a t e Bj p]
  · rfl
  all_goals first
    | (intro j hj
       simp only [eB0, ePp, eBj, eEe, eTt, eAa, Function.Embedding.coeFn_mk, Function.update_apply,
         inputStore, Matrix.cons_val_zero]
       split_ifs <;> (try subst_vars) <;> first | (simp at hj; done) | (simp at *; omega) | rfl)
    | simp [eB0, ePp, eBj, eEe, eTt, eAa, inputStore]

theorem wf_setupProgram (X : ChiSampler c) : (setupProgram n hk c X).WF :=
  ⟨wf_coinsF _, wf_coinsF _, wf_repF X.wf X.pres6 _, wf_repF X.wf X.pres6 _, wf_coinsF _,
    wf_coinsF _, wf_setupDet⟩

end

open Family

def sampler (m L : ℕ) : ChiSampler (config m L) where
  P := cbdP 16 6 (modulusBits m)
  law := law_cbdP 16 6 _ (by decide)
    ((by decide : 6 ≤ 2^27).trans (Nat.pow_le_pow_right (by decide) (by omega))) (by decide)
  wf := wf_cbdP ..
  pres6 := preserves_cbdP _ _ _ ⟨by decide, by decide, by decide, by decide⟩
  B := bCbd 16 6 (modulusBits m)
  atb := atbb_cbdP _ _ _

noncomputable def setupMachine (S : ℕ) (hS : 0 < S) (n : ℕ) : Machine :=
  let m := parameterIndex S n
  let L := predicateBound S n
  let input := encodeTuple [PE.paramsWord (Growing.univ S hS n) (linearUseParams n)]
  (setupProgram n (digit_capacity m) (config m L) (sampler m L)).toMachineT 94 91 input.length

theorem setup_run (S : ℕ) (hS : 0 < S) (n : ℕ) :
    let m := parameterIndex S n
    let L := predicateBound S n
    (setupMachine S hS n).run (encodeTuple [PE.paramsWord (Growing.univ S hS n) (linearUseParams n)]) =
      (setupKeys m n L).map fun v => encodeTuple [(publicCodec n (digit_capacity m) (config m L)).enc v.1,
        (masterCodec n (digit_capacity m) (config m L)).enc v.2] := by
  dsimp only
  rw [setupMachine, XProg.run_toMachineT _ (wf_setupProgram ..) 94 91 _ _ le_rfl]
  exact law_setupProgram n _ _ (Nat.two_pow_pos _) (Nat.two_pow_pos _) _ _

end AdvancedEncryption.RingBTVW.LayerProgram
