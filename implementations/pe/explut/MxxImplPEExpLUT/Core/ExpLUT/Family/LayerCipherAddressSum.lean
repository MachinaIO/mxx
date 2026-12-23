import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerCipherContribution
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerCipherMultiply

namespace AdvancedEncryption.ExpLUT.LayerFamily.Address

open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.RingVM SigabaNeo.Lattices SigabaNeo.Lattices.Algo
  SigabaNeo.Encode AdvancedEncryption.ExpLUT.Prog AdvancedEncryption.PE.BranchingProgram Matrix
open AdvancedEncryption.PE.TapeBanks

abbrev Pair (D : Dims) := Matrix (Fin 2) (Col D.K) (Rg D) × (Col D.K → Rg D)

structure PairAt (D : Dims) (w : St) (m v : Fin 200) (x : Pair D) : Prop where
  matrix : ∃ ms, w m = ms.flatten ∧ RepM D ms x.1
  vector : ∃ vs, w v = vs.flatten ∧ RepV D vs x.2

theorem PairAt.transfer {D m v x} {u w : St} (h : PairAt D u m v x)
    (hm : w m = u m) (hv : w v = u v) : PairAt D w m v x := by
  exact ⟨hm ▸ h.matrix,hv ▸ h.vector⟩

variable {D : Dims} {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1))
  (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1)))
  (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin (t+1)))

structure Fields (w : St) : Prop where
  ec : EC D w
  shift : w 5 = List.replicate (D.K-1) false
  family : w 77 = List.replicate (famMLen D) false
  predicate : w 73 = matrixTableWord hS F
  H : w 59 = (FixedEnc.fun (α := Jh D) (matE D (Fin 2) (Col D.K))).enc mpk.H
  h : w 67 = (FixedEnc.fun (α := Jh D) (vecE D (Col D.K))).enc ct.h
  Aa : w 63 = (FixedEnc.fun (α := Fin D.b)
    (FixedEnc.fun (α := Dig D.K) (matE D (Fin 2) (Col D.K)))).enc mpk.Aaut
  ca : w 68 = (FixedEnc.fun (α := Fin D.b)
    (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))).enc ct.caut

theorem Fields.transfer {u w : St} (h : Fields hS F mpk ct u)
    (f : ∀ k : Fin 200, k ≠ 20 → k.val < 80 → w k = u k) : Fields hS F mpk ct w where
  ec :=
    ⟨consts_of_agree h.ec.c (fun k hk => f k (by intro e; subst k; norm_num at hk) (by omega)),
      (f 7 (by decide) (by decide)).trans h.ec.mat, (f 56 (by decide) (by decide)).trans h.ec.vk,
      (f 6 (by decide) (by decide)).trans h.ec.r6, (f 8 (by decide) (by decide)).trans h.ec.r8,
      (f 9 (by decide) (by decide)).trans h.ec.r9, (f 10 (by decide) (by decide)).trans h.ec.r10,
      (f 76 (by decide) (by decide)).trans h.ec.r76⟩
  shift := (f 5 (by decide) (by decide)).trans h.shift
  family := (f 77 (by decide) (by decide)).trans h.family
  predicate := (f 73 (by decide) (by decide)).trans h.predicate
  H := (f 59 (by decide) (by decide)).trans h.H
  h := (f 67 (by decide) (by decide)).trans h.h
  Aa := (f 63 (by decide) (by decide)).trans h.Aa
  ca := (f 68 (by decide) (by decide)).trans h.ca

noncomputable def term (i j : ℕ) (x : Pair D) : Pair D :=
  let r := bitRounds (evalPub (helperMap D) mpk).aut (evalData (helperMap D) mpk ct).aut x j D.b
  let α := coefficients D hS F i (basis D j)
  (smulPK (setting D) α r.1, smulCT (setting D) α r.2)

noncomputable def addAddress (D : Dims) (bits t i j : ℕ) : Tape.Prog 352 :=
  .seq (first 105 (productAddress D j)) (contribution D bits t i j)

theorem addAddress_run (i j : ℕ) (hi : i ≤ t) (hb : D.b ≤ D.K) (w : St) (s : Store 105)
    (x acc : Pair D) (fields : Fields hS F mpk ct w) (prod : PairAt D w 160 161 x)
    (sum : PairAt D w 162 163 acc) :
    ∃ (w' : St) (s' : Store 105),
      (addAddress D (address S) t i j).run (banks (enc D.N D.K w) s) = banks (enc D.N D.K w') s' ∧
      PairAt D w' 162 163 (acc + term hS F mpk ct i j x) ∧
      (∀ k : Fin 200, k ≠ 20 → (k.val < 80 ∨ k.val = 160 ∨ k.val = 161 ∨ 174 ≤ k.val) → w' k = w k) := by
  let u := exec D.N D.K seedAddress w
  have frame (k : Fin 200) (ha : k ≠ 120) (hb : k ≠ 121) : u k = w k :=
    seed_unchanged D.N D.K w k ha hb
  have fu := fields.transfer hS F mpk ct (w := u) fun k _ hk => frame k
    (by intro e; subst k; norm_num at hk) (by intro e; subst k; norm_num at hk)
  obtain ⟨m,wm,hm⟩ := prod.matrix
  obtain ⟨v,wv,hv⟩ := prod.vector
  obtain ⟨r,run,am,av,rf⟩ := evalAddress_run mpk ct j x.1 x.2 u fu.ec fu.family fu.H fu.h fu.Aa fu.ca
    ⟨m,(seed_matrix D.N D.K w).trans wm,hm⟩ ⟨v,(seed_cipher D.N D.K w).trans wv,hv⟩
  have fr (k : Fin 200) (ne : k ≠ 20) (hk : k.val < 80 ∨ (140 ≤ k.val ∧ (k.val < 164 ∨ 168 ≤ k.val))) :
      r k = w k := (rf k ne hk).trans (frame k (by intro e; subst k; norm_num at hk)
        (by intro e; subst k; norm_num at hk))
  have hr := fields.transfer hS F mpk ct (w := r) fun k ne hk => fr k ne (Or.inl hk)
  obtain ⟨ps,pm,pA⟩ := am
  obtain ⟨cs,cm,pc⟩ := av
  obtain ⟨ms,bm,mb⟩ := sum.matrix
  obtain ⟨vs,vm,vc⟩ := sum.vector
  obtain ⟨z,q,rq,mm,vv,ff⟩ := contribution_run D hS F i j hi hb r s hr.predicate hr.ec hr.shift
    pA pc mb vc pm cm ((fr 162 (by decide) (by decide)).trans bm) ((fr 163 (by decide) (by decide)).trans vm)
  refine ⟨z,q,?_,⟨mm,vv⟩,fun k ne hk => (ff k hk).trans (fr k ne (by omega))⟩
  have rp : (productAddress D j).run (enc D.N D.K w) = enc D.N D.K r := by
    rw [productAddress,Tape.Prog.run_seq,run_flat_compile D.N_pos D.K_pos]; exact run
  rw [addAddress,Tape.Prog.run_seq,first_run,rp,rq]

/-- The sum of the first `count` entries. Both accumulators remain on their
designated tapes; the operand and serialized fields are reused at each address. -/
noncomputable def addressSum (D : Dims) (bits t i : ℕ) : ℕ → Tape.Prog 352
  | 0 => .prim (.copy 0 0)
  | j+1 => .seq (addressSum D bits t i j) (addAddress D bits t i j)

theorem addressSum_run (i : ℕ) (hi : i ≤ t) (hb : D.b ≤ D.K) (w : St) (s : Store 105)
    (x : Pair D) (fields : Fields hS F mpk ct w) (prod : PairAt D w 160 161 x)
    (zero : PairAt D w 162 163 0) : ∀ count, ∃ (w' : St) (s' : Store 105),
      (addressSum D (address S) t i count).run (banks (enc D.N D.K w) s) = banks (enc D.N D.K w') s' ∧
      PairAt D w' 162 163 (∑ j ∈ Finset.range count, term hS F mpk ct i j x) ∧
      (∀ k : Fin 200, k ≠ 20 → (k.val < 80 ∨ k.val = 160 ∨ k.val = 161 ∨ 174 ≤ k.val) → w' k = w k)
  | 0 => ⟨w,s,by simp [addressSum],by simpa using zero,fun _ _ _ => rfl⟩
  | j+1 => by
    obtain ⟨u,q,run,sum,fr⟩ := addressSum_run i hi hb w s x fields prod zero j
    have fu := fields.transfer hS F mpk ct fun k ne hk => fr k ne (Or.inl hk)
    have pu := prod.transfer (fr 160 (by decide) (by decide)) (fr 161 (by decide) (by decide))
    obtain ⟨v,r,run',sum',fr'⟩ := addAddress_run hS F mpk ct i j hi hb u q x _ fu pu sum
    exact ⟨v,r,by rw [addressSum,Tape.Prog.run_seq,run,run'],by simpa [Finset.sum_range_succ] using sum',
      fun k ne hk => (fr' k ne hk).trans (fr k ne hk)⟩

end AdvancedEncryption.ExpLUT.LayerFamily.Address
