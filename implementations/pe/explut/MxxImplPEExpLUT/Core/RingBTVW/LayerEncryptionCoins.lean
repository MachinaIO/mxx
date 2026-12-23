import MxxImplPEExpLUT.Core.RingBTVW.LayerEncryptionCore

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
noncomputable def flood (n : ℕ) :=
  haveI : NeZero (2^c.w) := ⟨by positivity⟩
  floodRows (S := paramsAt (N := N) n hk) (2^c.w)
noncomputable def rest (n : ℕ) := lawRestNF (S := paramsAt (N := N) n hk)
  (Wd := Fin c.d) lawRmBin (χR c)
noncomputable def coins (n : ℕ) := lawCoins (rest hk c n) (flood hk c n)
theorem rmTEnc_rMat (r : (paramsAt (N := N) n hk).Attr × Fresh.Col k → (Fin c.d → Bool)) :
    (randomMatrixCodec c n).enc (rMat (S := paramsAt (N := N) n hk) r) =
      ((Enum.list (α := (paramsAt (N := N) n hk).Attr × Fresh.Col k)).map r).flatMap
        (fun f => ((List.finRange c.d).map f).flatMap
          (fun b => (ringEnc N K).enc (bitVal (R := Rg N K) b))) := by
  refine Eq.trans ?_ (flatMap_map_product (List.finRange (n*8)) (Enum.list (α := Fresh.Col k)) r _).symm
  refine Eq.trans (List.flatMap_map (f := rMat (S := paramsAt (N := N) n hk) r)
    (g := (matTEnc (N := N) (K := K) (Fin c.d) (Fresh.Col k)).enc) (l := List.finRange (n*8))) ?_
  refine List.flatMap_congr fun i _ => ?_
  refine (matTEnc_enc _).trans ?_
  simp only [List.flatMap_map]
  rfl

/-- **The `Rᵢ`** (column-major): independent binary ring elements. -/
theorem rmLaw_eq (hN : 0 < N) (hK : 0 < K) :
    (lawRmBin (S := paramsAt (N := N) n hk) (Wd := Fin c.d) (k := k)).map (randomMatrixCodec c n).enc =
      catPow (μB N K) ((Enum.list (α := (paramsAt (N := N) n hk).Attr × Fresh.Col k)).length *
        (List.finRange c.d).length) := by
  refine (PMF.map_comp _ _ _).trans ?_
  refine (congrArg (fun f => PMF.map f (Cslib.Probability.PMF.pi fun _ :
    (paramsAt (N := N) n hk).Attr × Fresh.Col k => PMF.uniformOfFintype (Fin c.d → Bool)))
    (funext (rmTEnc_rMat (n := n) hk c))).trans ?_
  rw [pi_map_flatMap, ← catPow_mul, ← coefB_eq hN hK]
  congr 1
  rw [← Cslib.Probability.PMF.pi_uniformOfFintype]
  exact pi_map_flatMap (α := Fin c.d) (PMF.uniformOfFintype Bool)
    (fun b => (ringEnc N K).enc (bitVal (R := Rg N K) b))

/-- The word of the flooding errors from their coefficients `T`. -/
theorem eEnc_flood (T : JC (paramsAt (N := N) n hk) × Fin N → Fin (2 ^ c.w)) :
    (errorCodec (N := N) hk n).enc (fun j => Matrix.of fun _ col =>
      Negacyclic.ofCoeffs (fun n => ((T ((j, col), n) : ℕ) : ZMod (2 ^ K)))) =
      ((Enum.list (α := JC (paramsAt (N := N) n hk) × Fin N)).map T).flatMap (gF K c.w) := by
  refine Eq.trans ?_ (flatMap_map_product _ _ T _).symm
  refine Eq.trans ?_ (Algo.flatMap_product _ _ _).symm
  refine Eq.trans (List.flatMap_map (l := Enum.list) (f := fun j => Matrix.of fun _ col =>
      Negacyclic.ofCoeffs (fun n => ((T ((j, col), n) : ℕ) : ZMod (2 ^ K))))
    (g := (matEnc (N := N) (K := K) (Fin 1) (Fresh.Col k)).enc)) ?_
  refine List.flatMap_congr fun j _ => ?_
  show (FixedEnc.fun (α := Fresh.Col k) (ringEnc N K)).enc (fun col =>
      Negacyclic.ofCoeffs (fun n => ((T ((j, col), n) : ℕ) : ZMod (2 ^ K)))) ++ [] = _
  rw [List.append_nil]
  refine Eq.trans (List.flatMap_map _ _ _) ?_
  refine List.flatMap_congr fun col _ => ?_
  refine (ringEnc_flatMap' N K _).trans ?_
  rw [List.flatMap_map]
  rfl

/-- **The flooding errors**: independent flooding coefficients. -/
theorem eLaw_eq [NeZero c.d] :
    (flood hk c n).map (errorCodec (N := N) hk n).enc =
      catPow (μF K c.w) (Enum.list (α := JC (paramsAt (N := N) n hk) × Fin N)).length := by
  have : NeZero (2 ^ c.w) := ⟨by positivity⟩
  have h1 : flood hk c n = (PMF.uniformOfFintype (JC (paramsAt (N := N) n hk) × Fin N → Fin (2 ^ c.w))).map
      (fun T j => Matrix.of fun _ col =>
        Negacyclic.ofCoeffs (fun n => ((T ((j, col), n) : ℕ) : ZMod (2 ^ K)))) := by
    unfold flood floodRows floodLaw
    rw [PMF.map_comp]
    rfl
  rw [h1, PMF.map_comp]
  refine (congrArg (fun f => PMF.map f (PMF.uniformOfFintype
    (JC (paramsAt (N := N) n hk) × Fin N → Fin (2 ^ c.w)))) (funext (eEnc_flood (n := n) hk c))).trans ?_
  rw [← Cslib.Probability.PMF.pi_uniformOfFintype, pi_map_flatMap, coefF_eq]

theorem lawRestC_eq [NeZero c.d] : rest hk c n =
    (PMF.uniformOfFintype (Rg N K)).bind fun s => (rowLaw (χR c) (Fin c.d)).bind fun e₀ =>
      (χR c).bind fun σ => (rowLaw (χR c) (RingBTVW.Fresh.Col k)).bind fun ea =>
        (rowLaw (χR c) (RingBTVW.Fresh.Col k)).bind fun ez =>
          (lawRmBin (S := paramsAt (N := N) n hk) (Wd := Fin c.d) (k := k)).bind fun Rm =>
            (χR c).bind fun e' => PMF.pure (s, e₀, trapRowU' σ ea ez, Rm, e') := by
  unfold rest lawRestNF
  simp only [Cslib.Probability.PMF.monad_bind_eq_bind, Cslib.Probability.PMF.monad_pure_eq_pure]
  have h1 : ∀ σ : Rg N K, ((PMF.uniformOfFintype (Rg N K)).bind fun u₀ =>
      (rowLaw (χR c) (Fin c.d)).bind fun e₀ => (rowLaw (χR c) (RingBTVW.Fresh.Col k)).bind fun ea =>
        (rowLaw (χR c) (RingBTVW.Fresh.Col k)).bind fun ez =>
          (lawRmBin (S := paramsAt (N := N) n hk) (Wd := Fin c.d) (k := k)).bind fun Rm =>
            (χR c).bind fun e' => PMF.pure (u₀ - σ, e₀, trapRowU' σ ea ez, Rm, e')) =
      (PMF.uniformOfFintype (Rg N K)).bind fun s =>
      (rowLaw (χR c) (Fin c.d)).bind fun e₀ => (rowLaw (χR c) (RingBTVW.Fresh.Col k)).bind fun ea =>
        (rowLaw (χR c) (RingBTVW.Fresh.Col k)).bind fun ez =>
          (lawRmBin (S := paramsAt (N := N) n hk) (Wd := Fin c.d) (k := k)).bind fun Rm =>
            (χR c).bind fun e' => PMF.pure (s, e₀, trapRowU' σ ea ez, Rm, e') := fun σ =>
    bind_uniform_equiv (Equiv.subRight σ) (fun s =>
      (rowLaw (χR c) (Fin c.d)).bind fun e₀ => (rowLaw (χR c) (RingBTVW.Fresh.Col k)).bind fun ea =>
        (rowLaw (χR c) (RingBTVW.Fresh.Col k)).bind fun ez =>
          (lawRmBin (S := paramsAt (N := N) n hk) (Wd := Fin c.d) (k := k)).bind fun Rm =>
            (χR c).bind fun e' => PMF.pure (s, e₀, trapRowU' σ ea ez, Rm, e'))
  simp only [h1]
  rw [PMF.bind_comm]
  refine congrArg (PMF.bind _) (funext fun s => ?_)
  rw [PMF.bind_comm]

theorem lawCoinsC_eq [NeZero c.d] : coins hk c n =
    (PMF.uniformOfFintype (Rg N K)).bind fun s => (rowLaw (χR c) (Fin c.d)).bind fun e₀ =>
      (χR c).bind fun σ => (rowLaw (χR c) (RingBTVW.Fresh.Col k)).bind fun ea =>
        (rowLaw (χR c) (RingBTVW.Fresh.Col k)).bind fun ez =>
          (lawRmBin (S := paramsAt (N := N) n hk) (Wd := Fin c.d) (k := k)).bind fun Rm =>
            (flood hk c n).bind fun ej => (χR c).bind fun e' =>
              PMF.pure (⟨s, e₀, trapRowU' σ ea ez, Rm, ej, e'⟩ :
                EncCoins (paramsAt (N := N) n hk) (Fin c.d) (TrapCol k)) := by
  unfold coins lawCoins
  rw [lawRestC_eq]
  simp only [PMF.bind_bind, PMF.pure_bind]
  refine congrArg (PMF.bind _) (funext fun s => ?_)
  refine congrArg (PMF.bind _) (funext fun e₀ => ?_)
  refine congrArg (PMF.bind _) (funext fun σ => ?_)
  refine congrArg (PMF.bind _) (funext fun ea => ?_)
  refine congrArg (PMF.bind _) (funext fun ez => ?_)
  refine congrArg (PMF.bind _) (funext fun Rm => ?_)
  rw [PMF.bind_comm]
  refine congrArg (PMF.bind _) (funext fun ej => ?_)
  rw [← bind_pure_eq_map]
  rfl

end
end AdvancedEncryption.RingBTVW.LayerProgram.Encryption
