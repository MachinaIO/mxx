import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerCipherAddressSum

namespace AdvancedEncryption.ExpLUT.LayerFamily.Address

open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.RingVM SigabaNeo.Lattices SigabaNeo.Lattices.Algo
  SigabaNeo.Encode AdvancedEncryption.ExpLUT.Prog AdvancedEncryption.PE.BranchingProgram Matrix
open AdvancedEncryption.PE.TapeBanks

variable {D : Dims} {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1))
  (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1)))
  (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin (t+1)))

structure LayerInputs (w : St) extends Fields hS F mpk ct w where
  pa : w 62 = (FixedEnc.fun (FixedEnc.fun (α := Dig D.K) (matE D (Fin 2) (Col D.K)))).enc mpk.Ain
  caIn : w 70 = (FixedEnc.fun (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))).enc ct.cin
  va : w 60 = (FixedEnc.fun (vecE D (Col D.K))).enc mpk.a
  vb : w 69 = (FixedEnc.fun (vecE D (Col D.K))).enc ct.cinBot

theorem LayerInputs.transfer {w v : St} (h : LayerInputs hS F mpk ct w)
    (f : ∀ k : Fin 200, k ≠ 20 → k.val < 80 → v k = w k) : LayerInputs hS F mpk ct v :=
  ⟨h.toFields.transfer hS F mpk ct f,(f 62 (by decide) (by decide)).trans h.pa,
    (f 70 (by decide) (by decide)).trans h.caIn,(f 60 (by decide) (by decide)).trans h.va,
    (f 69 (by decide) (by decide)).trans h.vb⟩

def zeroSum : Code := ofList [.cp 162 7,.cp 163 6]
def finishLayer : Code := ofList [.cp 177 162,.cp 176 163]

private theorem zero_state (w : St) :
    exec D.N D.K zeroSum w = Function.update (Function.update w 162 (w 7)) 163 (w 6) := rfl
private theorem finish_state (w : St) :
    exec D.N D.K finishLayer w = Function.update (Function.update w 177 (w 162)) 176 (w 163) := rfl

noncomputable def layer (D : Dims) (bits t i : ℕ) : Tape.Prog 352 :=
  .seq (first 105 (compile (.seq (mulC i) zeroSum)).flat)
    (.seq (addressSum D bits t i (2^D.b)) (first 105 (compile finishLayer).flat))

theorem layer_run (i : ℕ) (hi : i ≤ t) (hb : D.b ≤ D.K) (w : St) (s : Store 105)
    (fields : LayerInputs hS F mpk ct w)
    (current : PairAt D w 177 176 (cipherPrefix D hS F mpk ct i)) :
    ∃ (v : St) (r : Store 105),
      (layer D (address S) t i).run (banks (enc D.N D.K w) s) = banks (enc D.N D.K v) r ∧
      PairAt D v 177 176 (cipherPrefix D hS F mpk ct (i+1)) ∧
      (∀ k : Fin 200, k ≠ 20 → (k.val < 80 ∨ 178 ≤ k.val) → v k = w k) := by
  let pos : Fin (t+1) := ⟨i,by omega⟩
  let prev := cipherPrefix D hS F mpk ct i
  let data := evalData (helperMap D) mpk ct
  let prod : Pair D := (mulPK (setting D) prev.1 (mpk.Ain pos),
    mulCT (setting D) prev.1 (data.Cin pos) (ct.cin pos) prev.2)
  have inp := encoded_mul_input pos mpk ct prev.1 prev.2 w fields.ec fields.family current.matrix current.vector
    fields.pa fields.caIn fields.va fields.vb
  obtain ⟨⟨ms,rm,hm⟩,⟨vs,rv,hv⟩,mf⟩ := exec_mulC i w inp
  let u := exec D.N D.K (mulC i) w
  let z := exec D.N D.K zeroSum u
  have zframe (k : Fin 200) (h1 : k ≠ 162) (h2 : k ≠ 163) : z k = u k := by
    rw [show z = _ from zero_state u,Function.update_of_ne h2,Function.update_of_ne h1]
  have fr (k : Fin 200) (hk : k.val < 80 ∨ 178 ≤ k.val) : z k = w k :=
    (zframe k (by intro e; subst k; norm_num at hk) (by intro e; subst k; norm_num at hk)).trans
      (mf k (by omega))
  have fz := fields.transfer hS F mpk ct (v := z) fun k _ hk => fr k (Or.inl hk)
  have pp : PairAt D z 160 161 prod :=
    ⟨⟨ms,(zframe 160 (by decide) (by decide)).trans rm,
      hm.congr fun a c => (mulPK_eq (S := setting D) prev.1 (mpk.Ain pos) a c).symm⟩,
     ⟨vs,(zframe 161 (by decide) (by decide)).trans rv,
      hv.congr fun c => (mulCT_eq (S := setting D) prev.1 (data.Cin pos) (ct.cin pos) prev.2 c).symm⟩⟩
  have zero : PairAt D z 162 163 0 := by
    refine ⟨⟨_,?_,repM_zero⟩,⟨_,?_,repV_zero⟩⟩
    · change exec D.N D.K zeroSum u 162 = _
      simp only [zero_state,Function.update_of_ne (by decide : (162:Fin 200) ≠ 163),Function.update_self]
      exact (mf 7 (by decide)).trans (fields.ec.mat.trans (flatten_replicate_replicate ..).symm)
    · change exec D.N D.K zeroSum u 163 = _
      simp only [zero_state,Function.update_self]
      exact (mf 6 (by decide)).trans (fields.ec.r6.trans (flatten_replicate_replicate ..).symm)
  obtain ⟨a,r,run,acc,af⟩ := addressSum_run hS F mpk ct i hi hb z s prod fz.toFields pp zero (2^D.b)
  let last := exec D.N D.K finishLayer a
  have val : cipherPrefix D hS F mpk ct (i+1) = ∑ j ∈ Finset.range (2^D.b), term hS F mpk ct i j prod := by
    have he : (⟨i%(t+1),Nat.mod_lt _ (by omega)⟩ : Fin (t+1)) = pos :=
      Fin.ext (Nat.mod_eq_of_lt (by omega))
    simp only [cipherPrefix,he]
    rfl
  refine ⟨last,r,?_,?_,?_⟩
  · rw [layer,Tape.Prog.run_seq,first_run,run_flat_compile D.N_pos D.K_pos]
    change ((addressSum D (address S) t i (2^D.b)).seq _).run (banks (enc D.N D.K z) s) = _
    rw [Tape.Prog.run_seq,run,first_run,run_flat_compile D.N_pos D.K_pos]
  · rw [val]
    exact ⟨by simpa [last,finish_state] using acc.matrix,by simpa [last,finish_state] using acc.vector⟩
  · intro k ne hk
    have n1 : k ≠ 177 := by intro e; subst k; norm_num at hk
    have n2 : k ≠ 176 := by intro e; subst k; norm_num at hk
    exact (show last k = a k by rw [show last = _ from finish_state a,
      Function.update_of_ne n2,Function.update_of_ne n1]).trans ((af k ne (by omega)).trans (fr k hk))

noncomputable def traverse (D : Dims) (bits t : ℕ) : ℕ → Tape.Prog 352
  | 0 => .prim (.copy 0 0)
  | i+1 => .seq (traverse D bits t i) (layer D bits t i)

/-- The physical layer loop evaluates both cryptographic accumulators through the
entire branching program using the public-key, ciphertext and predicate fields. -/
theorem traverse_run (hb : D.b ≤ D.K) (w : St) (s : Store 105)
    (fields : LayerInputs hS F mpk ct w)
    (start : PairAt D w 177 176 (mpk.A0,ct.c0)) :
    ∀ n ≤ t+1, ∃ (v : St) (r : Store 105),
      (traverse D (address S) t n).run (banks (enc D.N D.K w) s) = banks (enc D.N D.K v) r ∧
      PairAt D v 177 176 (cipherPrefix D hS F mpk ct n) ∧
      (∀ k : Fin 200, k ≠ 20 → (k.val < 80 ∨ 178 ≤ k.val) → v k = w k)
  | 0,_ => ⟨w,s,by simp [traverse],start,fun _ _ _ => rfl⟩
  | n+1,hn => by
    obtain ⟨u,q,run,cur,fr⟩ := traverse_run hb w s fields start n (by omega)
    obtain ⟨v,r,run',cur',fr'⟩ := layer_run hS F mpk ct n (by omega) hb u q
      (fields.transfer hS F mpk ct fun k ne hk => fr k ne (Or.inl hk)) cur
    exact ⟨v,r,by rw [traverse,Tape.Prog.run_seq,run,run'],cur',
      fun k ne hk => (fr' k ne hk).trans (fr k ne hk)⟩

end AdvancedEncryption.ExpLUT.LayerFamily.Address
