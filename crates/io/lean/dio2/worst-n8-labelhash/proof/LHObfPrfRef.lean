import LHObfPrf

/-!
# The obfuscation's PRF selector ciphertexts of the refresh step

Each refreshing instance `x` (lane of `parallel_generatedRoot_100`) publishes, per bucket slot `i`
of each PRF stage, a selector ciphertext: the top row sampled from the RHS hash key (domain
`(x / 2, x % 2)`, the step and chunk), the bottom row `sel (t, 1) G - t top` for the slot's selector
bit `sel = table[K x + i]` (`prf_ref_<N>` for the stage loops `N`).
-/

set_option maxHeartbeats 4000000
set_option autoImplicit false

namespace Stage_obfuscate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof

/-- The top row `k` of a refresh PRF selector ciphertext of slot `member` of instance `(d₀, d₁)`,
with RHS tag `tag`, sampled from the hash key `seed`. -/
noncomputable def prfTopR (tag : Blob) (hashModel : HashModel) (seed : ByteArray) (d0 d1 member k : Int) :
    ExactMatrix modulus_0 8 1 25 :=
  hashModel.sample modulus_0 8 1 25 seed (MxxRuntime.completeHashTag tag ([.bytes [112, 97, 114, 97, 109, 101, 116, 101, 114, 115], .decimal (113107624228963781594181033493101362863303517002274961336238933002853352749086), .bytes [112, 114, 111, 103, 114, 97, 109], .decimal (863935873156883483801380117968366215126379110035682292552423746066406578471), .bytes [109, 101, 109, 98, 101, 114], .integer member, .bytes [100, 111, 109, 97, 105, 110], .u64Le d0, .u64Le d1, .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le k]))

/-- `rns-bgg/rhs/RhsId(1)/0/1` -/
def tagRefRhs1 : Blob := [114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 49, 41, 47, 48, 47, 49]

/-- **The refresh selector ciphertexts of stage loop `24`** of instance `x`: slot `i` publishes the
bottom rows `w_24_2 i`, `w_24_3 i` with `t top + bot = table[16 x + i] (t, 1) G`. -/
theorem prf_ref_24 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {x : Fin 2} (c : parallel_generatedRoot_100.Ctx backend hashModel params x)
    {outs : parallel_generatedRoot_100.OutputType}
    (hc : parallel_generatedRoot_100.body backend hashModel params x c.inputs outs c.witness)
    (i : Fin 16) : ∃ G : ExactMatrix modulus_0 8 1 25, gadgetMatrixRuns backend 4096 25 G ∧
      ∀ j : Fin 2, parallel_generatedRoot_100.w_1_0 c 0 0 •
          ![prfTopR tagRefRhs1 hashModel (parallel_generatedRoot_100.w_0_0 c) (Int.fdiv (x : Nat) 2)
              (Int.fmod (x : Nat) 2) (i : Nat) 0,
            prfTopR tagRefRhs1 hashModel (parallel_generatedRoot_100.w_0_0 c) (Int.fdiv (x : Nat) 2)
              (Int.fmod (x : Nat) 2) (i : Nat) 1] j +
        ![parallel_generatedRoot_100.w_24_2 c i, parallel_generatedRoot_100.w_24_3 c i] j =
        (((familyAtInt (parallel_generatedRoot_100.w_19_0 c) (16 * (x : Nat) + (i : Nat)) : Int) :
          ExactPoly modulus_0 8) * unitPair (parallel_generatedRoot_100.w_1_0 c 0 0) j) • G := by
  have h := (parallel_generatedRoot_100.facts c hc).c0.h24_3 i
  obtain ⟨w1, w2, w4, w5, v, -, -, h1, -, -, h2, hG, hreb, -, -, hv, hout⟩ := h
  simp only [Prod.mk.injEq] at hout
  obtain ⟨o1, o2, o3, o4, -⟩ := hout
  refine ⟨w4, hG, ?_⟩
  have e1 : prfTopR tagRefRhs1 hashModel (parallel_generatedRoot_100.w_0_0 c) (Int.fdiv (x : Nat) 2)
      (Int.fmod (x : Nat) 2) (i : Nat) 0 = w1 := by
    rw [LHProof.hashSample_eq h1]
    rfl
  have e2 : prfTopR tagRefRhs1 hashModel (parallel_generatedRoot_100.w_0_0 c) (Int.fdiv (x : Nat) 2)
      (Int.fmod (x : Nat) 2) (i : Nat) 1 = w2 := by
    rw [LHProof.hashSample_eq h2]
    rfl
  have ev : (16 * (x : Nat) + (i : Nat) : Int) = parallel_generatedRoot_100.w_23_0 c + Int.ofNat i := by
    show _ = ((Int.ofNat x) % 2) * 16 + _
    have hx := x.isLt
    simp only [Int.ofNat_eq_natCast]
    omega
  rw [e1, e2, o3, o4, ev, ← familyGetDynamic_at hv]
  exact prf_rhs_core hreb rfl rfl

/-- `rns-bgg/rhs/RhsId(2)/1/2` -/
def tagRefRhs2 : Blob := [114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 50, 41, 47, 49, 47, 50]

/-- **The refresh selector ciphertexts of stage loop `28`** of instance `x`: slot `i` publishes the
bottom rows `w_28_2 i`, `w_28_3 i` with `t top + bot = table[16 x + i] (t, 1) G`. -/
theorem prf_ref_28 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {x : Fin 2} (c : parallel_generatedRoot_100.Ctx backend hashModel params x)
    {outs : parallel_generatedRoot_100.OutputType}
    (hc : parallel_generatedRoot_100.body backend hashModel params x c.inputs outs c.witness)
    (i : Fin 16) : ∃ G : ExactMatrix modulus_0 8 1 25, gadgetMatrixRuns backend 4096 25 G ∧
      ∀ j : Fin 2, parallel_generatedRoot_100.w_1_0 c 0 0 •
          ![prfTopR tagRefRhs2 hashModel (parallel_generatedRoot_100.w_0_0 c) (Int.fdiv (x : Nat) 2)
              (Int.fmod (x : Nat) 2) (i : Nat) 0,
            prfTopR tagRefRhs2 hashModel (parallel_generatedRoot_100.w_0_0 c) (Int.fdiv (x : Nat) 2)
              (Int.fmod (x : Nat) 2) (i : Nat) 1] j +
        ![parallel_generatedRoot_100.w_28_2 c i, parallel_generatedRoot_100.w_28_3 c i] j =
        (((familyAtInt (parallel_generatedRoot_100.w_25_0 c) (16 * (x : Nat) + (i : Nat)) : Int) :
          ExactPoly modulus_0 8) * unitPair (parallel_generatedRoot_100.w_1_0 c 0 0) j) • G := by
  have h := (parallel_generatedRoot_100.facts c hc).c0.h28_3 i
  obtain ⟨w1, w2, w4, w5, v, -, -, h1, -, -, h2, hG, hreb, -, -, hv, hout⟩ := h
  simp only [Prod.mk.injEq] at hout
  obtain ⟨o1, o2, o3, o4, -⟩ := hout
  refine ⟨w4, hG, ?_⟩
  have e1 : prfTopR tagRefRhs2 hashModel (parallel_generatedRoot_100.w_0_0 c) (Int.fdiv (x : Nat) 2)
      (Int.fmod (x : Nat) 2) (i : Nat) 0 = w1 := by
    rw [LHProof.hashSample_eq h1]
    rfl
  have e2 : prfTopR tagRefRhs2 hashModel (parallel_generatedRoot_100.w_0_0 c) (Int.fdiv (x : Nat) 2)
      (Int.fmod (x : Nat) 2) (i : Nat) 1 = w2 := by
    rw [LHProof.hashSample_eq h2]
    rfl
  have ev : (16 * (x : Nat) + (i : Nat) : Int) = parallel_generatedRoot_100.w_27_0 c + Int.ofNat i := by
    show _ = ((Int.ofNat x) % 2) * 16 + _
    have hx := x.isLt
    simp only [Int.ofNat_eq_natCast]
    omega
  rw [e1, e2, o3, o4, ev, ← familyGetDynamic_at hv]
  exact prf_rhs_core hreb rfl rfl

/-- `rns-bgg/rhs/RhsId(3)/0/1` -/
def tagRefRhs3 : Blob := [114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 51, 41, 47, 48, 47, 49]

/-- **The refresh selector ciphertexts of stage loop `32`** of instance `x`: slot `i` publishes the
bottom rows `w_32_2 i`, `w_32_3 i` with `t top + bot = table[17600 x + i] (t, 1) G`. -/
theorem prf_ref_32 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {x : Fin 2} (c : parallel_generatedRoot_100.Ctx backend hashModel params x)
    {outs : parallel_generatedRoot_100.OutputType}
    (hc : parallel_generatedRoot_100.body backend hashModel params x c.inputs outs c.witness)
    (i : Fin 17600) : ∃ G : ExactMatrix modulus_0 8 1 25, gadgetMatrixRuns backend 4096 25 G ∧
      ∀ j : Fin 2, parallel_generatedRoot_100.w_1_0 c 0 0 •
          ![prfTopR tagRefRhs3 hashModel (parallel_generatedRoot_100.w_0_0 c) (Int.fdiv (x : Nat) 2)
              (Int.fmod (x : Nat) 2) (i : Nat) 0,
            prfTopR tagRefRhs3 hashModel (parallel_generatedRoot_100.w_0_0 c) (Int.fdiv (x : Nat) 2)
              (Int.fmod (x : Nat) 2) (i : Nat) 1] j +
        ![parallel_generatedRoot_100.w_32_2 c i, parallel_generatedRoot_100.w_32_3 c i] j =
        (((familyAtInt (parallel_generatedRoot_100.w_29_0 c) (17600 * (x : Nat) + (i : Nat)) : Int) :
          ExactPoly modulus_0 8) * unitPair (parallel_generatedRoot_100.w_1_0 c 0 0) j) • G := by
  have h := (parallel_generatedRoot_100.facts c hc).c0.h32_3 i
  obtain ⟨w1, w2, w4, w5, v, -, -, h1, -, -, h2, hG, hreb, -, -, hv, hout⟩ := h
  simp only [Prod.mk.injEq] at hout
  obtain ⟨o1, o2, o3, o4, -⟩ := hout
  refine ⟨w4, hG, ?_⟩
  have e1 : prfTopR tagRefRhs3 hashModel (parallel_generatedRoot_100.w_0_0 c) (Int.fdiv (x : Nat) 2)
      (Int.fmod (x : Nat) 2) (i : Nat) 0 = w1 := by
    rw [LHProof.hashSample_eq h1]
    rfl
  have e2 : prfTopR tagRefRhs3 hashModel (parallel_generatedRoot_100.w_0_0 c) (Int.fdiv (x : Nat) 2)
      (Int.fmod (x : Nat) 2) (i : Nat) 1 = w2 := by
    rw [LHProof.hashSample_eq h2]
    rfl
  have ev : (17600 * (x : Nat) + (i : Nat) : Int) = parallel_generatedRoot_100.w_31_0 c + Int.ofNat i := by
    show _ = ((Int.ofNat x) % 2) * 17600 + _
    have hx := x.isLt
    simp only [Int.ofNat_eq_natCast]
    omega
  rw [e1, e2, o3, o4, ev, ← familyGetDynamic_at hv]
  exact prf_rhs_core hreb rfl rfl

/-- `rns-bgg/rhs/RhsId(4)/1/2` -/
def tagRefRhs4 : Blob := [114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 52, 41, 47, 49, 47, 50]

/-- **The refresh selector ciphertexts of stage loop `36`** of instance `x`: slot `i` publishes the
bottom rows `w_36_2 i`, `w_36_3 i` with `t top + bot = table[17600 x + i] (t, 1) G`. -/
theorem prf_ref_36 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {x : Fin 2} (c : parallel_generatedRoot_100.Ctx backend hashModel params x)
    {outs : parallel_generatedRoot_100.OutputType}
    (hc : parallel_generatedRoot_100.body backend hashModel params x c.inputs outs c.witness)
    (i : Fin 17600) : ∃ G : ExactMatrix modulus_0 8 1 25, gadgetMatrixRuns backend 4096 25 G ∧
      ∀ j : Fin 2, parallel_generatedRoot_100.w_1_0 c 0 0 •
          ![prfTopR tagRefRhs4 hashModel (parallel_generatedRoot_100.w_0_0 c) (Int.fdiv (x : Nat) 2)
              (Int.fmod (x : Nat) 2) (i : Nat) 0,
            prfTopR tagRefRhs4 hashModel (parallel_generatedRoot_100.w_0_0 c) (Int.fdiv (x : Nat) 2)
              (Int.fmod (x : Nat) 2) (i : Nat) 1] j +
        ![parallel_generatedRoot_100.w_36_2 c i, parallel_generatedRoot_100.w_36_3 c i] j =
        (((familyAtInt (parallel_generatedRoot_100.w_33_0 c) (17600 * (x : Nat) + (i : Nat)) : Int) :
          ExactPoly modulus_0 8) * unitPair (parallel_generatedRoot_100.w_1_0 c 0 0) j) • G := by
  have h := (parallel_generatedRoot_100.facts c hc).c0.h36_3 i
  obtain ⟨w1, w2, w4, w5, v, -, -, h1, -, -, h2, hG, hreb, -, -, hv, hout⟩ := h
  simp only [Prod.mk.injEq] at hout
  obtain ⟨o1, o2, o3, o4, -⟩ := hout
  refine ⟨w4, hG, ?_⟩
  have e1 : prfTopR tagRefRhs4 hashModel (parallel_generatedRoot_100.w_0_0 c) (Int.fdiv (x : Nat) 2)
      (Int.fmod (x : Nat) 2) (i : Nat) 0 = w1 := by
    rw [LHProof.hashSample_eq h1]
    rfl
  have e2 : prfTopR tagRefRhs4 hashModel (parallel_generatedRoot_100.w_0_0 c) (Int.fdiv (x : Nat) 2)
      (Int.fmod (x : Nat) 2) (i : Nat) 1 = w2 := by
    rw [LHProof.hashSample_eq h2]
    rfl
  have ev : (17600 * (x : Nat) + (i : Nat) : Int) = parallel_generatedRoot_100.w_35_0 c + Int.ofNat i := by
    show _ = ((Int.ofNat x) % 2) * 17600 + _
    have hx := x.isLt
    simp only [Int.ofNat_eq_natCast]
    omega
  rw [e1, e2, o3, o4, ev, ← familyGetDynamic_at hv]
  exact prf_rhs_core hreb rfl rfl

/-- `rns-bgg/rhs/RhsId(5)/0/1` -/
def tagRefRhs5 : Blob := [114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 53, 41, 47, 48, 47, 49]

/-- **The refresh selector ciphertexts of stage loop `40`** of instance `x`: slot `i` publishes the
bottom rows `w_40_2 i`, `w_40_3 i` with `t top + bot = table[88000 x + i] (t, 1) G`. -/
theorem prf_ref_40 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {x : Fin 2} (c : parallel_generatedRoot_100.Ctx backend hashModel params x)
    {outs : parallel_generatedRoot_100.OutputType}
    (hc : parallel_generatedRoot_100.body backend hashModel params x c.inputs outs c.witness)
    (i : Fin 88000) : ∃ G : ExactMatrix modulus_0 8 1 25, gadgetMatrixRuns backend 4096 25 G ∧
      ∀ j : Fin 2, parallel_generatedRoot_100.w_1_0 c 0 0 •
          ![prfTopR tagRefRhs5 hashModel (parallel_generatedRoot_100.w_0_0 c) (Int.fdiv (x : Nat) 2)
              (Int.fmod (x : Nat) 2) (i : Nat) 0,
            prfTopR tagRefRhs5 hashModel (parallel_generatedRoot_100.w_0_0 c) (Int.fdiv (x : Nat) 2)
              (Int.fmod (x : Nat) 2) (i : Nat) 1] j +
        ![parallel_generatedRoot_100.w_40_2 c i, parallel_generatedRoot_100.w_40_3 c i] j =
        (((familyAtInt (parallel_generatedRoot_100.w_37_0 c) (88000 * (x : Nat) + (i : Nat)) : Int) :
          ExactPoly modulus_0 8) * unitPair (parallel_generatedRoot_100.w_1_0 c 0 0) j) • G := by
  have h := (parallel_generatedRoot_100.facts c hc).c0.h40_3 i
  obtain ⟨w1, w2, w4, w5, v, -, -, h1, -, -, h2, hG, hreb, -, -, hv, hout⟩ := h
  simp only [Prod.mk.injEq] at hout
  obtain ⟨o1, o2, o3, o4, -⟩ := hout
  refine ⟨w4, hG, ?_⟩
  have e1 : prfTopR tagRefRhs5 hashModel (parallel_generatedRoot_100.w_0_0 c) (Int.fdiv (x : Nat) 2)
      (Int.fmod (x : Nat) 2) (i : Nat) 0 = w1 := by
    rw [LHProof.hashSample_eq h1]
    rfl
  have e2 : prfTopR tagRefRhs5 hashModel (parallel_generatedRoot_100.w_0_0 c) (Int.fdiv (x : Nat) 2)
      (Int.fmod (x : Nat) 2) (i : Nat) 1 = w2 := by
    rw [LHProof.hashSample_eq h2]
    rfl
  have ev : (88000 * (x : Nat) + (i : Nat) : Int) = parallel_generatedRoot_100.w_39_0 c + Int.ofNat i := by
    show _ = ((Int.ofNat x) % 2) * 88000 + _
    have hx := x.isLt
    simp only [Int.ofNat_eq_natCast]
    omega
  rw [e1, e2, o3, o4, ev, ← familyGetDynamic_at hv]
  exact prf_rhs_core hreb rfl rfl

/-- `rns-bgg/rhs/RhsId(6)/1/2` -/
def tagRefRhs6 : Blob := [114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 54, 41, 47, 49, 47, 50]

/-- **The refresh selector ciphertexts of stage loop `44`** of instance `x`: slot `i` publishes the
bottom rows `w_44_2 i`, `w_44_3 i` with `t top + bot = table[88000 x + i] (t, 1) G`. -/
theorem prf_ref_44 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {x : Fin 2} (c : parallel_generatedRoot_100.Ctx backend hashModel params x)
    {outs : parallel_generatedRoot_100.OutputType}
    (hc : parallel_generatedRoot_100.body backend hashModel params x c.inputs outs c.witness)
    (i : Fin 88000) : ∃ G : ExactMatrix modulus_0 8 1 25, gadgetMatrixRuns backend 4096 25 G ∧
      ∀ j : Fin 2, parallel_generatedRoot_100.w_1_0 c 0 0 •
          ![prfTopR tagRefRhs6 hashModel (parallel_generatedRoot_100.w_0_0 c) (Int.fdiv (x : Nat) 2)
              (Int.fmod (x : Nat) 2) (i : Nat) 0,
            prfTopR tagRefRhs6 hashModel (parallel_generatedRoot_100.w_0_0 c) (Int.fdiv (x : Nat) 2)
              (Int.fmod (x : Nat) 2) (i : Nat) 1] j +
        ![parallel_generatedRoot_100.w_44_2 c i, parallel_generatedRoot_100.w_44_3 c i] j =
        (((familyAtInt (parallel_generatedRoot_100.w_41_0 c) (88000 * (x : Nat) + (i : Nat)) : Int) :
          ExactPoly modulus_0 8) * unitPair (parallel_generatedRoot_100.w_1_0 c 0 0) j) • G := by
  have h := (parallel_generatedRoot_100.facts c hc).c1.h44_3 i
  obtain ⟨w1, w2, w4, w5, v, -, -, h1, -, -, h2, hG, hreb, -, -, hv, hout⟩ := h
  simp only [Prod.mk.injEq] at hout
  obtain ⟨o1, o2, o3, o4, -⟩ := hout
  refine ⟨w4, hG, ?_⟩
  have e1 : prfTopR tagRefRhs6 hashModel (parallel_generatedRoot_100.w_0_0 c) (Int.fdiv (x : Nat) 2)
      (Int.fmod (x : Nat) 2) (i : Nat) 0 = w1 := by
    rw [LHProof.hashSample_eq h1]
    rfl
  have e2 : prfTopR tagRefRhs6 hashModel (parallel_generatedRoot_100.w_0_0 c) (Int.fdiv (x : Nat) 2)
      (Int.fmod (x : Nat) 2) (i : Nat) 1 = w2 := by
    rw [LHProof.hashSample_eq h2]
    rfl
  have ev : (88000 * (x : Nat) + (i : Nat) : Int) = parallel_generatedRoot_100.w_43_0 c + Int.ofNat i := by
    show _ = ((Int.ofNat x) % 2) * 88000 + _
    have hx := x.isLt
    simp only [Int.ofNat_eq_natCast]
    omega
  rw [e1, e2, o3, o4, ev, ← familyGetDynamic_at hv]
  exact prf_rhs_core hreb rfl rfl

/-- Member `n` of a packing of `f` (`K` members per instance) is `f (n / K) (n % K)`. -/
theorem pack_member {α : Type} {M K : Nat} {f : Fin M → Fin K → α} {n : Nat} {w : Fin K → α} {o : α}
    {x : Fin M} {s : Fin K} (hx : (n : Int) / K = x) (hs : (n : Int) % K = s)
    (hdiv : familyGetDynamic f ((n : Int) / K) w) (hmod : familyGetDynamic w ((n : Int) % K) o) :
    o = f x s := by
  obtain ⟨p, hp, rfl⟩ := hdiv
  obtain ⟨r, hr, rfl⟩ := hmod
  have e1 : p = x := Fin.ext (by omega)
  have e2 : r = s := Fin.ext (by omega)
  rw [e1, e2]

/-- **The published refresh selector ciphertexts of stage loop `40`**: member `88000 x + s` of the
packed families `w_192`, `w_194` with the RHS hash key `w_87`, secret `w_38` and table `w_92`. -/
theorem refresh_prf_40 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params)
    {outputs : generatedRoot.OutputType}
    (hbody : generatedRoot.body backend hashModel params ctx.inputs outputs ctx.witness)
    (x : Fin 2) {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    (s : Int) (hs0 : 0 ≤ s) (hs1 : s < 88000) (j : Fin 2) :
    generatedRoot.w_38_0 ctx 0 0 •
        ![prfTopR tagRefRhs5 hashModel (generatedRoot.w_87_0 ctx) (Int.fdiv (x : Nat) 2)
            (Int.fmod (x : Nat) 2) s 0,
          prfTopR tagRefRhs5 hashModel (generatedRoot.w_87_0 ctx) (Int.fdiv (x : Nat) 2)
            (Int.fmod (x : Nat) 2) s 1] j +
      ![familyAtInt (generatedRoot.w_192_0 ctx) (88000 * ((x : Nat) : Int) + s),
        familyAtInt (generatedRoot.w_194_0 ctx) (88000 * ((x : Nat) : Int) + s)] j =
      (((familyAtInt (generatedRoot.w_92_0 ctx) (88000 * ((x : Nat) : Int) + s) : Int) :
        ExactPoly modulus_0 8) * unitPair (generatedRoot.w_38_0 ctx 0 0) j) • G := by
  have F2 := (generatedRoot.facts ctx hbody).c2
  have F5 := (generatedRoot.facts ctx hbody).c5
  obtain ⟨w, hb⟩ := F2.h100_48 x
  have hout := ((parallel_generatedRoot_100.facts (⟨_, w⟩ : parallel_generatedRoot_100.Ctx backend
    hashModel params x) hb).c9).hout
  simp only [parallel_generatedRoot_100.outs, Prod.mk.injEq] at hout
  set sn : Fin 88000 := ⟨s.toNat, by omega⟩ with hsn
  obtain ⟨G', hG', hrel⟩ := prf_ref_40 (⟨_, w⟩ : parallel_generatedRoot_100.Ctx backend hashModel params x) hb sn
  rw [MxxExponentLut.gadgetMatrixRuns_unique hG' hG] at hrel
  have hn : (88000 * ((x : Nat) : Int) + s) = (((88000 * (x : Nat) + sn.val : Nat)) : Int) := by
    simp only [hsn]
    push_cast
    omega
  have hpos192 : ∀ {f : Fin 176000 → ExactMatrix modulus_0 8 1 25} {g : Fin 2 → Fin 88000 → ExactMatrix modulus_0 8 1 25},
      (∀ i : Fin 176000, parallel_generatedRoot_192 backend hashModel params i (g, ((88000 : Int), ())) (f i)) →
      familyAtInt f (88000 * ((x : Nat) : Int) + s) = g x sn := by
    intro f g hf
    have hx := x.isLt
    have hlt : 88000 * (x : Nat) + sn.val < 176000 := by omega
    rw [hn, familyAtInt, dif_pos ⟨by omega, by simp; omega⟩]
    obtain ⟨w4, w6, -, -, -, h1, -, -, -, h2, he⟩ := hf ⟨88000 * (x : Nat) + sn.val, hlt⟩
    rw [show ((⟨(((88000 * (x : Nat) + sn.val : Nat) : Int)).toNat, by simp; omega⟩ : Fin 176000)) =
      ⟨88000 * (x : Nat) + sn.val, hlt⟩ from Fin.ext (by simp only []; omega), he]
    exact pack_member (by push_cast; omega) (by push_cast; omega) h1 h2
  have hpos194 : ∀ {f : Fin 176000 → ExactMatrix modulus_0 8 1 25} {g : Fin 2 → Fin 88000 → ExactMatrix modulus_0 8 1 25},
      (∀ i : Fin 176000, parallel_generatedRoot_194 backend hashModel params i (g, ((88000 : Int), ())) (f i)) →
      familyAtInt f (88000 * ((x : Nat) : Int) + s) = g x sn := by
    intro f g hf
    have hx := x.isLt
    have hlt : 88000 * (x : Nat) + sn.val < 176000 := by omega
    rw [hn, familyAtInt, dif_pos ⟨by omega, by simp; omega⟩]
    obtain ⟨w4, w6, -, -, -, h1, -, -, -, h2, he⟩ := hf ⟨88000 * (x : Nat) + sn.val, hlt⟩
    rw [show ((⟨(((88000 * (x : Nat) + sn.val : Nat) : Int)).toNat, by simp; omega⟩ : Fin 176000)) =
      ⟨88000 * (x : Nat) + sn.val, hlt⟩ from Fin.ext (by simp only []; omega), he]
    exact pack_member (by push_cast; omega) (by push_cast; omega) h1 h2
  have hsn' : ((sn : Nat) : Int) = s := by simp only [hsn]; omega
  rw [hpos192 F5.h192_0, hpos194 F5.h194_0, hout.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hout.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1]
  have hr := hrel j
  rw [hsn'] at hr
  exact hr
/-- **The published refresh selector ciphertexts of stage loop `24`**: member `16 x + s` of the
packed families `w_176`, `w_178` with the RHS hash key `w_87`, secret `w_38` and table `w_92`. -/
theorem refresh_prf_24 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params)
    {outputs : generatedRoot.OutputType}
    (hbody : generatedRoot.body backend hashModel params ctx.inputs outputs ctx.witness)
    (x : Fin 2) {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    (s : Int) (hs0 : 0 ≤ s) (hs1 : s < 16) (j : Fin 2) :
    generatedRoot.w_38_0 ctx 0 0 •
        ![prfTopR tagRefRhs1 hashModel (generatedRoot.w_87_0 ctx) (Int.fdiv (x : Nat) 2)
            (Int.fmod (x : Nat) 2) s 0,
          prfTopR tagRefRhs1 hashModel (generatedRoot.w_87_0 ctx) (Int.fdiv (x : Nat) 2)
            (Int.fmod (x : Nat) 2) s 1] j +
      ![familyAtInt (generatedRoot.w_176_0 ctx) (16 * ((x : Nat) : Int) + s),
        familyAtInt (generatedRoot.w_178_0 ctx) (16 * ((x : Nat) : Int) + s)] j =
      (((familyAtInt (generatedRoot.w_88_0 ctx) (16 * ((x : Nat) : Int) + s) : Int) :
        ExactPoly modulus_0 8) * unitPair (generatedRoot.w_38_0 ctx 0 0) j) • G := by
  have F2 := (generatedRoot.facts ctx hbody).c2
  have F5 := (generatedRoot.facts ctx hbody).c5
  obtain ⟨w, hb⟩ := F2.h100_48 x
  have hout := ((parallel_generatedRoot_100.facts (⟨_, w⟩ : parallel_generatedRoot_100.Ctx backend
    hashModel params x) hb).c9).hout
  simp only [parallel_generatedRoot_100.outs, Prod.mk.injEq] at hout
  set sn : Fin 16 := ⟨s.toNat, by omega⟩ with hsn
  obtain ⟨G', hG', hrel⟩ := prf_ref_24 (⟨_, w⟩ : parallel_generatedRoot_100.Ctx backend hashModel params x) hb sn
  rw [MxxExponentLut.gadgetMatrixRuns_unique hG' hG] at hrel
  have hn : (16 * ((x : Nat) : Int) + s) = (((16 * (x : Nat) + sn.val : Nat)) : Int) := by
    simp only [hsn]
    push_cast
    omega
  have hpos176 : ∀ {f : Fin 32 → ExactMatrix modulus_0 8 1 25} {g : Fin 2 → Fin 16 → ExactMatrix modulus_0 8 1 25},
      (∀ i : Fin 32, parallel_generatedRoot_176 backend hashModel params i (g, ((16 : Int), ())) (f i)) →
      familyAtInt f (16 * ((x : Nat) : Int) + s) = g x sn := by
    intro f g hf
    have hx := x.isLt
    have hlt : 16 * (x : Nat) + sn.val < 32 := by omega
    rw [hn, familyAtInt, dif_pos ⟨by omega, by simp; omega⟩]
    obtain ⟨w4, w6, -, -, -, h1, -, -, -, h2, he⟩ := hf ⟨16 * (x : Nat) + sn.val, hlt⟩
    rw [show ((⟨(((16 * (x : Nat) + sn.val : Nat) : Int)).toNat, by simp; omega⟩ : Fin 32)) =
      ⟨16 * (x : Nat) + sn.val, hlt⟩ from Fin.ext (by simp only []; omega), he]
    exact pack_member (by push_cast; omega) (by push_cast; omega) h1 h2
  have hpos178 : ∀ {f : Fin 32 → ExactMatrix modulus_0 8 1 25} {g : Fin 2 → Fin 16 → ExactMatrix modulus_0 8 1 25},
      (∀ i : Fin 32, parallel_generatedRoot_178 backend hashModel params i (g, ((16 : Int), ())) (f i)) →
      familyAtInt f (16 * ((x : Nat) : Int) + s) = g x sn := by
    intro f g hf
    have hx := x.isLt
    have hlt : 16 * (x : Nat) + sn.val < 32 := by omega
    rw [hn, familyAtInt, dif_pos ⟨by omega, by simp; omega⟩]
    obtain ⟨w4, w6, -, -, -, h1, -, -, -, h2, he⟩ := hf ⟨16 * (x : Nat) + sn.val, hlt⟩
    rw [show ((⟨(((16 * (x : Nat) + sn.val : Nat) : Int)).toNat, by simp; omega⟩ : Fin 32)) =
      ⟨16 * (x : Nat) + sn.val, hlt⟩ from Fin.ext (by simp only []; omega), he]
    exact pack_member (by push_cast; omega) (by push_cast; omega) h1 h2
  have hsn' : ((sn : Nat) : Int) = s := by simp only [hsn]; omega
  rw [hpos176 F5.h176_0, hpos178 F5.h178_0, hout.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hout.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1]
  have hr := hrel j
  rw [hsn'] at hr
  exact hr
/-- **The published refresh selector ciphertexts of stage loop `28`**: member `16 x + s` of the
packed families `w_180`, `w_182` with the RHS hash key `w_87`, secret `w_38` and table `w_92`. -/
theorem refresh_prf_28 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params)
    {outputs : generatedRoot.OutputType}
    (hbody : generatedRoot.body backend hashModel params ctx.inputs outputs ctx.witness)
    (x : Fin 2) {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    (s : Int) (hs0 : 0 ≤ s) (hs1 : s < 16) (j : Fin 2) :
    generatedRoot.w_38_0 ctx 0 0 •
        ![prfTopR tagRefRhs2 hashModel (generatedRoot.w_87_0 ctx) (Int.fdiv (x : Nat) 2)
            (Int.fmod (x : Nat) 2) s 0,
          prfTopR tagRefRhs2 hashModel (generatedRoot.w_87_0 ctx) (Int.fdiv (x : Nat) 2)
            (Int.fmod (x : Nat) 2) s 1] j +
      ![familyAtInt (generatedRoot.w_180_0 ctx) (16 * ((x : Nat) : Int) + s),
        familyAtInt (generatedRoot.w_182_0 ctx) (16 * ((x : Nat) : Int) + s)] j =
      (((familyAtInt (generatedRoot.w_89_0 ctx) (16 * ((x : Nat) : Int) + s) : Int) :
        ExactPoly modulus_0 8) * unitPair (generatedRoot.w_38_0 ctx 0 0) j) • G := by
  have F2 := (generatedRoot.facts ctx hbody).c2
  have F5 := (generatedRoot.facts ctx hbody).c5
  obtain ⟨w, hb⟩ := F2.h100_48 x
  have hout := ((parallel_generatedRoot_100.facts (⟨_, w⟩ : parallel_generatedRoot_100.Ctx backend
    hashModel params x) hb).c9).hout
  simp only [parallel_generatedRoot_100.outs, Prod.mk.injEq] at hout
  set sn : Fin 16 := ⟨s.toNat, by omega⟩ with hsn
  obtain ⟨G', hG', hrel⟩ := prf_ref_28 (⟨_, w⟩ : parallel_generatedRoot_100.Ctx backend hashModel params x) hb sn
  rw [MxxExponentLut.gadgetMatrixRuns_unique hG' hG] at hrel
  have hn : (16 * ((x : Nat) : Int) + s) = (((16 * (x : Nat) + sn.val : Nat)) : Int) := by
    simp only [hsn]
    push_cast
    omega
  have hpos180 : ∀ {f : Fin 32 → ExactMatrix modulus_0 8 1 25} {g : Fin 2 → Fin 16 → ExactMatrix modulus_0 8 1 25},
      (∀ i : Fin 32, parallel_generatedRoot_180 backend hashModel params i (g, ((16 : Int), ())) (f i)) →
      familyAtInt f (16 * ((x : Nat) : Int) + s) = g x sn := by
    intro f g hf
    have hx := x.isLt
    have hlt : 16 * (x : Nat) + sn.val < 32 := by omega
    rw [hn, familyAtInt, dif_pos ⟨by omega, by simp; omega⟩]
    obtain ⟨w4, w6, -, -, -, h1, -, -, -, h2, he⟩ := hf ⟨16 * (x : Nat) + sn.val, hlt⟩
    rw [show ((⟨(((16 * (x : Nat) + sn.val : Nat) : Int)).toNat, by simp; omega⟩ : Fin 32)) =
      ⟨16 * (x : Nat) + sn.val, hlt⟩ from Fin.ext (by simp only []; omega), he]
    exact pack_member (by push_cast; omega) (by push_cast; omega) h1 h2
  have hpos182 : ∀ {f : Fin 32 → ExactMatrix modulus_0 8 1 25} {g : Fin 2 → Fin 16 → ExactMatrix modulus_0 8 1 25},
      (∀ i : Fin 32, parallel_generatedRoot_182 backend hashModel params i (g, ((16 : Int), ())) (f i)) →
      familyAtInt f (16 * ((x : Nat) : Int) + s) = g x sn := by
    intro f g hf
    have hx := x.isLt
    have hlt : 16 * (x : Nat) + sn.val < 32 := by omega
    rw [hn, familyAtInt, dif_pos ⟨by omega, by simp; omega⟩]
    obtain ⟨w4, w6, -, -, -, h1, -, -, -, h2, he⟩ := hf ⟨16 * (x : Nat) + sn.val, hlt⟩
    rw [show ((⟨(((16 * (x : Nat) + sn.val : Nat) : Int)).toNat, by simp; omega⟩ : Fin 32)) =
      ⟨16 * (x : Nat) + sn.val, hlt⟩ from Fin.ext (by simp only []; omega), he]
    exact pack_member (by push_cast; omega) (by push_cast; omega) h1 h2
  have hsn' : ((sn : Nat) : Int) = s := by simp only [hsn]; omega
  rw [hpos180 F5.h180_0, hpos182 F5.h182_0, hout.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hout.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1]
  have hr := hrel j
  rw [hsn'] at hr
  exact hr
/-- **The published refresh selector ciphertexts of stage loop `32`**: member `17600 x + s` of the
packed families `w_184`, `w_186` with the RHS hash key `w_87`, secret `w_38` and table `w_92`. -/
theorem refresh_prf_32 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params)
    {outputs : generatedRoot.OutputType}
    (hbody : generatedRoot.body backend hashModel params ctx.inputs outputs ctx.witness)
    (x : Fin 2) {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    (s : Int) (hs0 : 0 ≤ s) (hs1 : s < 17600) (j : Fin 2) :
    generatedRoot.w_38_0 ctx 0 0 •
        ![prfTopR tagRefRhs3 hashModel (generatedRoot.w_87_0 ctx) (Int.fdiv (x : Nat) 2)
            (Int.fmod (x : Nat) 2) s 0,
          prfTopR tagRefRhs3 hashModel (generatedRoot.w_87_0 ctx) (Int.fdiv (x : Nat) 2)
            (Int.fmod (x : Nat) 2) s 1] j +
      ![familyAtInt (generatedRoot.w_184_0 ctx) (17600 * ((x : Nat) : Int) + s),
        familyAtInt (generatedRoot.w_186_0 ctx) (17600 * ((x : Nat) : Int) + s)] j =
      (((familyAtInt (generatedRoot.w_90_0 ctx) (17600 * ((x : Nat) : Int) + s) : Int) :
        ExactPoly modulus_0 8) * unitPair (generatedRoot.w_38_0 ctx 0 0) j) • G := by
  have F2 := (generatedRoot.facts ctx hbody).c2
  have F5 := (generatedRoot.facts ctx hbody).c5
  obtain ⟨w, hb⟩ := F2.h100_48 x
  have hout := ((parallel_generatedRoot_100.facts (⟨_, w⟩ : parallel_generatedRoot_100.Ctx backend
    hashModel params x) hb).c9).hout
  simp only [parallel_generatedRoot_100.outs, Prod.mk.injEq] at hout
  set sn : Fin 17600 := ⟨s.toNat, by omega⟩ with hsn
  obtain ⟨G', hG', hrel⟩ := prf_ref_32 (⟨_, w⟩ : parallel_generatedRoot_100.Ctx backend hashModel params x) hb sn
  rw [MxxExponentLut.gadgetMatrixRuns_unique hG' hG] at hrel
  have hn : (17600 * ((x : Nat) : Int) + s) = (((17600 * (x : Nat) + sn.val : Nat)) : Int) := by
    simp only [hsn]
    push_cast
    omega
  have hpos184 : ∀ {f : Fin 35200 → ExactMatrix modulus_0 8 1 25} {g : Fin 2 → Fin 17600 → ExactMatrix modulus_0 8 1 25},
      (∀ i : Fin 35200, parallel_generatedRoot_184 backend hashModel params i (g, ((17600 : Int), ())) (f i)) →
      familyAtInt f (17600 * ((x : Nat) : Int) + s) = g x sn := by
    intro f g hf
    have hx := x.isLt
    have hlt : 17600 * (x : Nat) + sn.val < 35200 := by omega
    rw [hn, familyAtInt, dif_pos ⟨by omega, by simp; omega⟩]
    obtain ⟨w4, w6, -, -, -, h1, -, -, -, h2, he⟩ := hf ⟨17600 * (x : Nat) + sn.val, hlt⟩
    rw [show ((⟨(((17600 * (x : Nat) + sn.val : Nat) : Int)).toNat, by simp; omega⟩ : Fin 35200)) =
      ⟨17600 * (x : Nat) + sn.val, hlt⟩ from Fin.ext (by simp only []; omega), he]
    exact pack_member (by push_cast; omega) (by push_cast; omega) h1 h2
  have hpos186 : ∀ {f : Fin 35200 → ExactMatrix modulus_0 8 1 25} {g : Fin 2 → Fin 17600 → ExactMatrix modulus_0 8 1 25},
      (∀ i : Fin 35200, parallel_generatedRoot_186 backend hashModel params i (g, ((17600 : Int), ())) (f i)) →
      familyAtInt f (17600 * ((x : Nat) : Int) + s) = g x sn := by
    intro f g hf
    have hx := x.isLt
    have hlt : 17600 * (x : Nat) + sn.val < 35200 := by omega
    rw [hn, familyAtInt, dif_pos ⟨by omega, by simp; omega⟩]
    obtain ⟨w4, w6, -, -, -, h1, -, -, -, h2, he⟩ := hf ⟨17600 * (x : Nat) + sn.val, hlt⟩
    rw [show ((⟨(((17600 * (x : Nat) + sn.val : Nat) : Int)).toNat, by simp; omega⟩ : Fin 35200)) =
      ⟨17600 * (x : Nat) + sn.val, hlt⟩ from Fin.ext (by simp only []; omega), he]
    exact pack_member (by push_cast; omega) (by push_cast; omega) h1 h2
  have hsn' : ((sn : Nat) : Int) = s := by simp only [hsn]; omega
  rw [hpos184 F5.h184_0, hpos186 F5.h186_0, hout.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hout.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1]
  have hr := hrel j
  rw [hsn'] at hr
  exact hr
/-- **The published refresh selector ciphertexts of stage loop `36`**: member `17600 x + s` of the
packed families `w_188`, `w_190` with the RHS hash key `w_87`, secret `w_38` and table `w_92`. -/
theorem refresh_prf_36 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params)
    {outputs : generatedRoot.OutputType}
    (hbody : generatedRoot.body backend hashModel params ctx.inputs outputs ctx.witness)
    (x : Fin 2) {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    (s : Int) (hs0 : 0 ≤ s) (hs1 : s < 17600) (j : Fin 2) :
    generatedRoot.w_38_0 ctx 0 0 •
        ![prfTopR tagRefRhs4 hashModel (generatedRoot.w_87_0 ctx) (Int.fdiv (x : Nat) 2)
            (Int.fmod (x : Nat) 2) s 0,
          prfTopR tagRefRhs4 hashModel (generatedRoot.w_87_0 ctx) (Int.fdiv (x : Nat) 2)
            (Int.fmod (x : Nat) 2) s 1] j +
      ![familyAtInt (generatedRoot.w_188_0 ctx) (17600 * ((x : Nat) : Int) + s),
        familyAtInt (generatedRoot.w_190_0 ctx) (17600 * ((x : Nat) : Int) + s)] j =
      (((familyAtInt (generatedRoot.w_91_0 ctx) (17600 * ((x : Nat) : Int) + s) : Int) :
        ExactPoly modulus_0 8) * unitPair (generatedRoot.w_38_0 ctx 0 0) j) • G := by
  have F2 := (generatedRoot.facts ctx hbody).c2
  have F5 := (generatedRoot.facts ctx hbody).c5
  obtain ⟨w, hb⟩ := F2.h100_48 x
  have hout := ((parallel_generatedRoot_100.facts (⟨_, w⟩ : parallel_generatedRoot_100.Ctx backend
    hashModel params x) hb).c9).hout
  simp only [parallel_generatedRoot_100.outs, Prod.mk.injEq] at hout
  set sn : Fin 17600 := ⟨s.toNat, by omega⟩ with hsn
  obtain ⟨G', hG', hrel⟩ := prf_ref_36 (⟨_, w⟩ : parallel_generatedRoot_100.Ctx backend hashModel params x) hb sn
  rw [MxxExponentLut.gadgetMatrixRuns_unique hG' hG] at hrel
  have hn : (17600 * ((x : Nat) : Int) + s) = (((17600 * (x : Nat) + sn.val : Nat)) : Int) := by
    simp only [hsn]
    push_cast
    omega
  have hpos188 : ∀ {f : Fin 35200 → ExactMatrix modulus_0 8 1 25} {g : Fin 2 → Fin 17600 → ExactMatrix modulus_0 8 1 25},
      (∀ i : Fin 35200, parallel_generatedRoot_188 backend hashModel params i (g, ((17600 : Int), ())) (f i)) →
      familyAtInt f (17600 * ((x : Nat) : Int) + s) = g x sn := by
    intro f g hf
    have hx := x.isLt
    have hlt : 17600 * (x : Nat) + sn.val < 35200 := by omega
    rw [hn, familyAtInt, dif_pos ⟨by omega, by simp; omega⟩]
    obtain ⟨w4, w6, -, -, -, h1, -, -, -, h2, he⟩ := hf ⟨17600 * (x : Nat) + sn.val, hlt⟩
    rw [show ((⟨(((17600 * (x : Nat) + sn.val : Nat) : Int)).toNat, by simp; omega⟩ : Fin 35200)) =
      ⟨17600 * (x : Nat) + sn.val, hlt⟩ from Fin.ext (by simp only []; omega), he]
    exact pack_member (by push_cast; omega) (by push_cast; omega) h1 h2
  have hpos190 : ∀ {f : Fin 35200 → ExactMatrix modulus_0 8 1 25} {g : Fin 2 → Fin 17600 → ExactMatrix modulus_0 8 1 25},
      (∀ i : Fin 35200, parallel_generatedRoot_190 backend hashModel params i (g, ((17600 : Int), ())) (f i)) →
      familyAtInt f (17600 * ((x : Nat) : Int) + s) = g x sn := by
    intro f g hf
    have hx := x.isLt
    have hlt : 17600 * (x : Nat) + sn.val < 35200 := by omega
    rw [hn, familyAtInt, dif_pos ⟨by omega, by simp; omega⟩]
    obtain ⟨w4, w6, -, -, -, h1, -, -, -, h2, he⟩ := hf ⟨17600 * (x : Nat) + sn.val, hlt⟩
    rw [show ((⟨(((17600 * (x : Nat) + sn.val : Nat) : Int)).toNat, by simp; omega⟩ : Fin 35200)) =
      ⟨17600 * (x : Nat) + sn.val, hlt⟩ from Fin.ext (by simp only []; omega), he]
    exact pack_member (by push_cast; omega) (by push_cast; omega) h1 h2
  have hsn' : ((sn : Nat) : Int) = s := by simp only [hsn]; omega
  rw [hpos188 F5.h188_0, hpos190 F5.h190_0, hout.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hout.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1]
  have hr := hrel j
  rw [hsn'] at hr
  exact hr
/-- **The published refresh selector ciphertexts of stage loop `44`**: member `88000 x + s` of the
packed families `w_196`, `w_198` with the RHS hash key `w_87`, secret `w_38` and table `w_92`. -/
theorem refresh_prf_44 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params)
    {outputs : generatedRoot.OutputType}
    (hbody : generatedRoot.body backend hashModel params ctx.inputs outputs ctx.witness)
    (x : Fin 2) {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    (s : Int) (hs0 : 0 ≤ s) (hs1 : s < 88000) (j : Fin 2) :
    generatedRoot.w_38_0 ctx 0 0 •
        ![prfTopR tagRefRhs6 hashModel (generatedRoot.w_87_0 ctx) (Int.fdiv (x : Nat) 2)
            (Int.fmod (x : Nat) 2) s 0,
          prfTopR tagRefRhs6 hashModel (generatedRoot.w_87_0 ctx) (Int.fdiv (x : Nat) 2)
            (Int.fmod (x : Nat) 2) s 1] j +
      ![familyAtInt (generatedRoot.w_196_0 ctx) (88000 * ((x : Nat) : Int) + s),
        familyAtInt (generatedRoot.w_198_0 ctx) (88000 * ((x : Nat) : Int) + s)] j =
      (((familyAtInt (generatedRoot.w_93_0 ctx) (88000 * ((x : Nat) : Int) + s) : Int) :
        ExactPoly modulus_0 8) * unitPair (generatedRoot.w_38_0 ctx 0 0) j) • G := by
  have F2 := (generatedRoot.facts ctx hbody).c2
  have F5 := (generatedRoot.facts ctx hbody).c5
  obtain ⟨w, hb⟩ := F2.h100_48 x
  have hout := ((parallel_generatedRoot_100.facts (⟨_, w⟩ : parallel_generatedRoot_100.Ctx backend
    hashModel params x) hb).c9).hout
  simp only [parallel_generatedRoot_100.outs, Prod.mk.injEq] at hout
  set sn : Fin 88000 := ⟨s.toNat, by omega⟩ with hsn
  obtain ⟨G', hG', hrel⟩ := prf_ref_44 (⟨_, w⟩ : parallel_generatedRoot_100.Ctx backend hashModel params x) hb sn
  rw [MxxExponentLut.gadgetMatrixRuns_unique hG' hG] at hrel
  have hn : (88000 * ((x : Nat) : Int) + s) = (((88000 * (x : Nat) + sn.val : Nat)) : Int) := by
    simp only [hsn]
    push_cast
    omega
  have hpos196 : ∀ {f : Fin 176000 → ExactMatrix modulus_0 8 1 25} {g : Fin 2 → Fin 88000 → ExactMatrix modulus_0 8 1 25},
      (∀ i : Fin 176000, parallel_generatedRoot_196 backend hashModel params i (g, ((88000 : Int), ())) (f i)) →
      familyAtInt f (88000 * ((x : Nat) : Int) + s) = g x sn := by
    intro f g hf
    have hx := x.isLt
    have hlt : 88000 * (x : Nat) + sn.val < 176000 := by omega
    rw [hn, familyAtInt, dif_pos ⟨by omega, by simp; omega⟩]
    obtain ⟨w4, w6, -, -, -, h1, -, -, -, h2, he⟩ := hf ⟨88000 * (x : Nat) + sn.val, hlt⟩
    rw [show ((⟨(((88000 * (x : Nat) + sn.val : Nat) : Int)).toNat, by simp; omega⟩ : Fin 176000)) =
      ⟨88000 * (x : Nat) + sn.val, hlt⟩ from Fin.ext (by simp only []; omega), he]
    exact pack_member (by push_cast; omega) (by push_cast; omega) h1 h2
  have hpos198 : ∀ {f : Fin 176000 → ExactMatrix modulus_0 8 1 25} {g : Fin 2 → Fin 88000 → ExactMatrix modulus_0 8 1 25},
      (∀ i : Fin 176000, parallel_generatedRoot_198 backend hashModel params i (g, ((88000 : Int), ())) (f i)) →
      familyAtInt f (88000 * ((x : Nat) : Int) + s) = g x sn := by
    intro f g hf
    have hx := x.isLt
    have hlt : 88000 * (x : Nat) + sn.val < 176000 := by omega
    rw [hn, familyAtInt, dif_pos ⟨by omega, by simp; omega⟩]
    obtain ⟨w4, w6, -, -, -, h1, -, -, -, h2, he⟩ := hf ⟨88000 * (x : Nat) + sn.val, hlt⟩
    rw [show ((⟨(((88000 * (x : Nat) + sn.val : Nat) : Int)).toNat, by simp; omega⟩ : Fin 176000)) =
      ⟨88000 * (x : Nat) + sn.val, hlt⟩ from Fin.ext (by simp only []; omega), he]
    exact pack_member (by push_cast; omega) (by push_cast; omega) h1 h2
  have hsn' : ((sn : Nat) : Int) = s := by simp only [hsn]; omega
  rw [hpos196 F5.h196_0, hpos198 F5.h198_0, hout.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hout.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1]
  have hr := hrel j
  rw [hsn'] at hr
  exact hr

end Stage_obfuscate
