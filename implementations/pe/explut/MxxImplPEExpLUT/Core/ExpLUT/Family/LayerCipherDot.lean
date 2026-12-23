import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerCipherEvaluator
import MxxImplPEExpLUT.Core.ExpLUT.Prog.DecFinal

/-! The last decryption dot product on the register machine for growing predicates. -/

namespace AdvancedEncryption.ExpLUT.LayerFamily

open SigabaNeo SigabaNeo.Encode SigabaNeo.Tape.RingVM SigabaNeo.Lattices
  SigabaNeo.Lattices.Algo SigabaNeo.Lattices.Algo.NegaG PE.BranchingProgram Prog

def rowWords {N K : ℕ} (f : Col K → RM N K) :=
  (Enum.list (α := Col K)).map fun c => encRM N K (f c)

private theorem row_count (K : ℕ) : (Enum.list (α := Col K)).length = 2*K := by
  simp [Col,Enum.length_prod,len_fin]

private theorem row_len {N K : ℕ} (f : Col K → RM N K) : (rowWords f).length = 2*K := by
  rw [rowWords,List.length_map,row_count]

private theorem row_width {N K : ℕ} (f : Col K → RM N K) (x : List Bool) (hx : x ∈ rowWords f) :
    x.length = N*K := by
  obtain ⟨i,_,rfl⟩ := List.mem_map.mp hx
  exact length_encRM ..

private theorem difference_dot {N K : ℕ} [NeZero (2^K-1)] (hK : 0 < K) (a b k : Col K → RM N K) :
    dotL (List.zipWith (subRMW N K) (rowWords a) (rowWords b)) (rowWords k) (2*K) =
      ∑ c, (a c-b c)*k c := by
  let cols := Enum.list (α := Col K)
  let term := fun c => (a c-b c)*k c
  have enumSum : (cols.map term).sum = ∑ c, term c := by
    rw [← List.sum_toFinset _ Enum.nodup]
    have full : cols.toFinset = Finset.univ := by ext c; simp [cols,Enum.complete c]
    rw [full]
  refine Eq.trans ?_ enumSum
  rw [← List.ofFn_getElem_eq_map, List.sum_ofFn, dotL, ← row_count K, Finset.sum_range]
  apply Finset.sum_congr rfl
  intro i _
  have h1 : i.val < (List.zipWith (subRMW N K) (rowWords a) (rowWords b)).length := by
    simp [rowWords]
  have h2 : i.val < (rowWords k).length := by simp [rowWords]
  rw [List.getD_eq_getElem _ _ h1,List.getD_eq_getElem _ _ h2]
  simp only [rowWords,List.getElem_zipWith,List.getElem_map]
  rw [decRM_subRMW (length_encRM ..) (length_encRM ..)]
  simp only [decRM_encRM hK,term,cols]

/-- Given the evaluated ciphertext row and public matrix, the final register loop
adds exactly the last secret-key term in the scheme's decryption equation. -/
theorem final_cipher_dot (D : Dims) {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1))
    (hb : D.b = address S) (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1)))
    (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin (t+1))) (k : Col D.K → Rg D) (w : St)
    (consts : Consts D.N D.K w) (template : w 6 = List.replicate (2*D.K*(D.N*D.K)) false)
    (count : (w 8).length = 2*D.K) (acc : (w 180).length = D.N*D.K) :
    let state := cipherPrefix D hS F mpk ct (t+1)
    w 176 = (rowWords state.2).flatten →
    w 177 = (rowWords (state.1 0)).flatten ++ (rowWords (state.1 1)).flatten →
    w 182 = (rowWords k).flatten →
    decRM D.N D.K ((exec D.N D.K finFC w) 180) = decRM D.N D.K (w 180) +
      ∑ c, (evalCiphertext (helperMap D) mpk (GrowingBP.program hS F) ct c -
        keyPK (helperMap D) mpk (GrowingBP.program hS F) 1 c)*k c := by
  intro state hc hA hk
  have h := exec_finFC w consts template count hc hA (row_len _) (row_len _) (row_len _)
    (row_width _) (row_width _) (row_width _) hk (row_len _).ge (row_width _) acc
  rw [h.2.1,difference_dot D.K_pos]
  simp only [state,cipherPrefix_result D hS F hb]
  rfl

/-- The last two instructions of the decryption program consume the two completed
conjugate sums, the layer accumulator, and the remaining secret-key row. -/
theorem final_cipher_bit (D : Dims) {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1))
    (hb : D.b = address S) (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1)))
    (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin (t+1)))
    (k : KCol (Wb D) (Jh D) D.K (setting D).E.W → Rg D) (w : St)
    (consts : Consts D.N D.K w) (template : w 6 = List.replicate (2*D.K*(D.N*D.K)) false)
    (count : (w 8).length = 2*D.K) (acc : (w 180).length = D.N*D.K)
    (shift : (w 15).length = D.K-2) (one : w 75 = [true])
    (pub : w 64 = encRM D.N D.K (mpk.d 0) ++ encRM D.N D.K (mpk.d 1))
    (msg : w 72 = encRM D.N D.K ct.cm) :
    let s := setting D
    let state := cipherPrefix D hS F mpk ct (t+1)
    w 176 = (rowWords state.2).flatten →
    w 177 = (rowWords (state.1 0)).flatten ++ (rowWords (state.1 1)).flatten →
    w 182 = (rowWords fun c => k (.inr (.inr c))).flatten →
    decRM D.N D.K (w 180) =
      (∑ i : Fin s.E.W, ∑ c : BCol (Wb D) D.K,
        s.E.σ (s.idx i) (ct.b c - mpk.B 1 c) * k (.inl (i,c))) +
      (∑ i : Fin s.E.W, ∑ jc : Jh D × Col D.K,
        s.E.σ (s.idx i) (ct.h jc.1 jc.2 - mpk.H jc.1 1 jc.2 + s.G 1 jc.2) *
          k (.inr (.inl (i,jc)))) →
    (exec D.N D.K (ofList [finFC,outC]) w) 179 =
      [decrypt (Prog.decodeBit D) (helperMap D) mpk (GrowingBP.program hS F) k ct] := by
  intro s state cipher matrix key prior
  let u := exec D.N D.K finFC w
  have core := exec_finFC w consts template count cipher matrix (row_len _) (row_len _) (row_len _)
    (row_width _) (row_width _) (row_width _) key (row_len _).ge (row_width _) acc
  have dot := final_cipher_dot D hS F hb mpk ct _ w consts template count acc cipher matrix key
  have lo : ∀ j : Fin 200, j.val < 180 → u j = w j := core.2.2
  change (exec D.N D.K outC u) 179 = _
  rw [exec_outC D.N_pos D.hK u (consts_of_agree consts fun j hj => lo j (by omega))
    (by rw [lo 15 (by decide),shift]) (by rw [lo 75 (by decide),one])
    (length_encRM D.N D.K (mpk.d 0)) (length_encRM D.N D.K (mpk.d 1)) ((lo 64 (by decide)).trans pub)
    (by rw [lo 72 (by decide),msg,length_encRM]) core.1]
  have value : decRM D.N D.K (u 72) - decRM D.N D.K (encRM D.N D.K (mpk.d 1)) -
      decRM D.N D.K (u 180) = decryptRaw (helperMap D) mpk (GrowingBP.program hS F) k ct := by
    rw [lo 72 (by decide),msg,decRM_encRM D.K_pos,decRM_encRM D.K_pos]
    rw [show decRM D.N D.K (u 180) = _ from dot,prior,add_assoc]
    exact (decryptRaw_eq (helperMap D) mpk (GrowingBP.program hS F) k ct).symm
  simp only [value,decrypt,Prog.decodeBit,coefG_of_lt _ D.N_pos]

end AdvancedEncryption.ExpLUT.LayerFamily
