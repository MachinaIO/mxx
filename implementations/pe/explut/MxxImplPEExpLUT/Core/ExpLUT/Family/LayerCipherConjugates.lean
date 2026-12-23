import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerCipherDot
import MxxImplPEExpLUT.Core.ExpLUT.Prog.EncWordMath
import SigabaNeoStd.Lattices.Encoding

namespace AdvancedEncryption.ExpLUT.LayerFamily

open SigabaNeo SigabaNeo.Encode SigabaNeo.Tape SigabaNeo.Tape.RingVM SigabaNeo.Lattices
  SigabaNeo.Lattices.Algo SigabaNeo.Lattices.Algo.NegaG Prog

/-- The two conjugate loops stream one secret-key row for each ring automorphism. -/
noncomputable def conjugateKeyWords (D : Dims) {α : Type} [Enum α] (k : Fin (setting D).E.W → α → Rg D) :=
  (List.finRange (setting D).E.W).flatMap fun i =>
    Enum.list.map fun j => encRM D.N D.K (k i j)

/-- The register machine reads exactly the selected key row, leaving all following
key blocks available to subsequent dot products. -/
theorem conjugate_sum (D : Dims) {α : Type} [Enum α] [Fintype α] [DecidableEq α]
    (word : α → List Bool) (width : ∀ j, (word j).length = D.N*D.K)
    (k : Fin (setting D).E.W → α → Rg D) (rest : List (List Bool)) :
    conjL (autMW D.N D.K (EncW.gD D)) (Enum.list.map word) (conjugateKeyWords D k ++ rest)
      (Enum.list (α := α)).length (setting D).E.W =
    ∑ i : Fin (setting D).E.W, ∑ j : α,
      (setting D).E.σ ((setting D).idx i) (decRM D.N D.K (word j)) * k i j := by
  let cols := Enum.list (α := α)
  let W := (setting D).E.W
  let row := fun (i : Fin W) => cols.map fun j => encRM D.N D.K (k i j)
  have hrow (i) : (row i).length = cols.length := List.length_map _
  have lengthKeys : (conjugateKeyWords D k).length = W*cols.length := by
    simp [conjugateKeyWords,List.length_flatMap,cols,W]
  unfold conjL
  rw [Finset.sum_range]
  apply Finset.sum_congr rfl
  intro i _
  let term := fun j => (setting D).E.σ ((setting D).idx i) (decRM D.N D.K (word j)) * k i j
  have eq : (cols.map term).sum = ∑ j, term j := by
    rw [← List.sum_toFinset _ Enum.nodup]
    have full : cols.toFinset = Finset.univ := by ext j; simp [cols,Enum.complete j]
    rw [full]
  refine Eq.trans ?_ eq
  rw [← List.ofFn_getElem_eq_map cols term,List.sum_ofFn,dotL,Finset.sum_range]
  apply Finset.sum_congr rfl
  intro j _
  have hj : j.val < cols.length := j.isLt
  have ij : i.val*cols.length+j.val < (conjugateKeyWords D k).length := by
    rw [lengthKeys]
    have := Nat.mul_le_mul_right cols.length (show i.val+1 ≤ W from i.isLt)
    rw [Nat.add_mul,one_mul] at this
    omega
  have keyWord : ((conjugateKeyWords D k ++ rest).drop (i.val*cols.length)).getD j.val [] =
      encRM D.N D.K (k i cols[j.val]) := by
    rw [List.getD_eq_getElem?_getD,List.getElem?_drop,List.getElem?_append_left ij,
      ← List.getD_eq_getElem?_getD]
    change ((List.finRange W).flatMap row).getD _ [] = _
    rw [getD_flatMap_rows row cols.length hrow [] _ (by rw [List.length_finRange]; exact i.isLt) j.isLt]
    simp only [List.getElem_finRange]
    rw [List.getD_eq_getElem _ _ (by rw [hrow]; exact hj)]
    simp [row]
  rw [keyWord,decRM_encRM D.K_pos]
  rw [List.getD_eq_getElem _ _ (by simp)]
  simp only [List.getElem_map,EncW.decRM_autIt D (width _),term,cols]

/-- Executing the first decryption key sum on the encoded base rows of a real ciphertext. -/
theorem base_cipher_sum (D : Dims) {n : ℕ} (mpk : MPK (setting D) (Wb D) (Jh D) (Fin n))
    (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin n))
    (k : Fin (setting D).E.W → BCol (Wb D) D.K → Rg D) (rest : List (List Bool)) (w : St)
    (iterations : (w 12).length = (setting D).E.W) (automorphism : (w 20).length = EncW.gD D)
    (ready : FinIn D.N D.K w (Enum.list.map fun c => encRM D.N D.K (ct.b c))
      (Enum.list.map fun c => encRM D.N D.K (mpk.B 1 c)) (conjugateKeyWords D k ++ rest)) :
    (exec D.N D.K finBC w) 182 = rest.flatten ∧
    decRM D.N D.K ((exec D.N D.K finBC w) 180) =
      ∑ i : Fin (setting D).E.W, ∑ c : BCol (Wb D) D.K,
        (setting D).E.σ ((setting D).idx i) (ct.b c - mpk.B 1 c) * k i c := by
  let cols := Enum.list (α := BCol (Wb D) D.K)
  have count : (w 17).length = cols.length := (ready.bsl.symm.trans (List.length_map _))
  have lengthKeys : (conjugateKeyWords D k).length = (setting D).E.W*cols.length := by
    simp [conjugateKeyWords,List.length_flatMap,cols]
  have run := exec_finBC D.N_pos w ready
  constructor
  · rw [run.1,iterations,count,List.drop_left' lengthKeys]
  · let diff := fun c => subRMW D.N D.K (encRM D.N D.K (ct.b c)) (encRM D.N D.K (mpk.B 1 c))
    have zip : List.zipWith (subRMW D.N D.K) (cols.map fun c => encRM D.N D.K (ct.b c))
        (cols.map fun c => encRM D.N D.K (mpk.B 1 c)) = cols.map diff := by
      apply List.ext_getElem <;> simp [diff]
    dsimp only [cols] at zip count
    rw [run.2.2.1,automorphism,iterations,count]
    refine (congrArg (fun xs => conjL (autMW D.N D.K (EncW.gD D)) xs
      (conjugateKeyWords D k ++ rest) cols.length (setting D).E.W) zip).trans ?_
    refine (conjugate_sum D diff (fun c => length_subRMW _ _ (length_encRM ..) _) k rest).trans ?_
    simp only [diff,decRM_subRMW (length_encRM ..) (length_encRM ..),decRM_encRM D.K_pos]
    rfl

end AdvancedEncryption.ExpLUT.LayerFamily
