import MxxImplPEExpLUT.Core.ExpLUT.Prog.KeyAlgebra
/-! Public-key field codecs in the exact stream order consumed by EvalPK. -/
set_option backward.isDefEq.respectTransparency false

namespace AdvancedEncryption.ExpLUT.Prog
open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices SigabaNeo.Lattices.Algo.NegaG
open SigabaNeo.Tape SigabaNeo.Tape.MVM Cslib
open SigabaNeo.Lattices.Algo (encRM)

/-- A bounded natural-index stream agrees with its finite-index enumeration. -/
theorem range_map_enum {α : Type} (n : ℕ) (f : ℕ → α) (g : Fin n → α)
    (h : ∀ i : Fin n, f i.val = g i) : (List.range n).map f = Enum.list.map g := by
  change (List.range n).map f = (List.finRange n).map g
  apply List.ext_getElem
  · simp
  · intro j hj hj'
    simpa using h ⟨j, by simpa using hj⟩

theorem HfK_fin (D : Dims) {ι : Type} (mpk : MPK (setting D) (Wb D) (Jh D) ι) (t : Fin D.b) :
    HfK D mpk t.val = mpk.H (t, 0) := by
  have h : finExt (S := setting D) (fun u ↦ mpk.H ((helperMap D).fwd u)) t.val =
      mpk.H (t, 0) := dite_eq_left t.isLt
  exact congrArg (fun M ↦ fun a c ↦ M a c) h

theorem HiK_fin (D : Dims) {ι : Type} (mpk : MPK (setting D) (Wb D) (Jh D) ι) (t : Fin D.b) :
    HiK D mpk t.val = mpk.H (t, 1) := by
  have h : finExt (S := setting D) (fun u ↦ mpk.H ((helperMap D).inv u)) t.val =
      mpk.H (t, 1) := dite_eq_left t.isLt
  exact congrArg (fun M ↦ fun a c ↦ M a c) h

theorem AaK_fin (D : Dims) {ι : Type} (mpk : MPK (setting D) (Wb D) (Jh D) ι) (t : Fin D.b) :
    AaK D mpk t.val = mpk.Aaut t := by
  have h : finExt (S := setting D) mpk.Aaut t.val = mpk.Aaut t := dite_eq_left t.isLt
  exact congrArg (fun M ↦ fun d a c ↦ M d a c) h

/-- A family codec is a flat map of the element codec. -/
theorem family_codec_flatMap {α β : Type} [Enum α] {n : ℕ}
    (e : FixedEnc β n) (f : α → β) :
    (FixedEnc.fun e).enc f = Enum.list.flatMap (fun i ↦ e.enc (f i)) := by
  simp only [FixedEnc.fun, FixedEnc.encList, List.flatMap_map]


/-- The helper codec lists the forward and inverse matrix for each bit position. -/
theorem helper_codec_hL (D : Dims) {ι : Type} (mpk : MPK (setting D) (Wb D) (Jh D) ι) :
    (FixedEnc.fun (α := Jh D) (matE D (Fin 2) (Col D.K))).enc mpk.H =
      encL D.N D.K (hL (HfK D mpk) (HiK D mpk) (List.range D.b)) := by
  have he := range_map_enum D.b
    (fun t ↦ matL (HfK D mpk t) ++ matL (HiK D mpk t))
    (fun t ↦ matL (mpk.H (t, 0)) ++ matL (mpk.H (t, 1)))
    (by intro t; exact congrArg₂ (· ++ ·) (congrArg matL (HfK_fin D mpk t)) (congrArg matL (HiK_fin D mpk t)))
  simp only [hL, List.flatMap_def, he]
  rw [family_codec_flatMap]
  change ((Enum.list (α := Fin D.b)).product (Enum.list (α := Fin 2))).flatMap
    (fun t ↦ (matE D (Fin 2) (Col D.K)).enc (mpk.H t)) = _
  simp only [List.product, List.flatMap_assoc, List.flatMap_map, enum_fin2,
    List.flatMap_cons, List.flatMap_nil, List.append_nil, matE_enc,
    encL, List.flatMap_append, ← List.flatMap_def, List.flatMap_assoc, List.flatMap_map]

/-- The automorphism digit-matrix codec follows the evaluator's round stream. -/
theorem aaut_codec_aautL (D : Dims) {ι : Type} (mpk : MPK (setting D) (Wb D) (Jh D) ι) :
    (FixedEnc.fun (α := Fin D.b) (FixedEnc.fun (α := Dig D.K)
      (matE D (Fin 2) (Col D.K)))).enc mpk.Aaut =
      encL D.N D.K (aautL (AaK D mpk) (List.range D.b)) := by
  have he := range_map_enum D.b (fun t ↦ adL (AaK D mpk t))
    (fun t ↦ adL (mpk.Aaut t)) (by intro t; exact congrArg adL (AaK_fin D mpk t))
  simp only [aautL, List.flatMap_def, he]
  rw [family_codec_flatMap]
  change (Enum.list (α := Fin D.b)).flatMap (fun t ↦
    (FixedEnc.fun (α := Dig D.K) (matE D (Fin 2) (Col D.K))).enc (mpk.Aaut t)) = _
  simp only [digE_enc, encL, ← List.flatMap_def, List.flatMap_assoc]
  rfl

end AdvancedEncryption.ExpLUT.Prog
