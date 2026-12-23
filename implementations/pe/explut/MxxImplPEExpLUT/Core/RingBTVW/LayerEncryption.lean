import MxxImplPEExpLUT.Core.RingBTVW.LayerSetup
import MxxImplPEExpLUT.Core.RingBTVW.Prog.EncP

/-! Public encryption on the indexed attribute and public-key encodings. -/
namespace AdvancedEncryption.RingBTVW.LayerProgram.Encryption

open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices SigabaNeo.Lattices.Algo SigabaNeo.Tape
  SigabaNeo.Tape.XProg Matrix Fresh Cslib Cslib.Probability
open AdvancedEncryption.RingBTVW.Prog PE.BranchingProgram

section
variable {N K k : ℕ} (n : ℕ) (hk : 2^K < 2^k) (c : Conf N K k) (header : List Bool)

local instance : Enum (paramsAt (N := N) n hk).Attr := inferInstanceAs (Enum (Fin (n*8)))
local instance : Enum (paramsAt (N := N) n hk).ctBits.Index :=
  inferInstanceAs (Enum (Fin 2 × Fresh.Col k × Fin k × Fin N))

def parseProgram : XProg 124 :=
  seq (dropChunk (2 * header.length + 1)) <|
  seq (ufChunk 1 ((Enum.list (α := Fin 1)).length * ((Enum.list (α := Fin c.d)).length * (N * K)))) <|
  seq (ufChunk 2 ((Enum.list (α := Fin 1)).length * ((Enum.list (α := TrapCol k)).length * (N * K)))) <|
  seq (ufChunk 3 ((Enum.list (α := (paramsAt (N := N) n hk).Attr × (paramsAt (N := N) n hk).ctBits.Index)).length *
    ((Enum.list (α := Fin 1)).length * ((Enum.list (α := RingBTVW.Fresh.Col k)).length * (N * K))))) <|
  seq (ufChunk 4 (N * K)) <| seq (prog (.prim (.tail 120))) <| seq (ufChunk 5 (8*n)) <|
  seq (prog (.prim (.tail 120))) <| ufChunk 6 1

set_option maxHeartbeats 4000000 in
/-- **The law of the parser.** -/
theorem law_parseProgram (mpk : MPK (paramsAt (N := N) n hk) (Fin c.d) (TrapCol k)) (x : Growing.Attribute n) (b : Bool) (s : Store 124)
    (hin : s 120 = encodeTuple [header, (publicCodec n hk c).enc mpk, Growing.encAttribute n x, [b]])
    (hD : ∀ i : Fin 124, 1 ≤ i.val → i.val ≤ 6 → s i = []) (h121 : s 121 = []) (h123 : s 123 = []) :
    (parseProgram n hk c header).law s = PMF.pure
      (Function.update (Function.update (Function.update (Function.update (Function.update
        (Function.update (Function.update s 1 ((matEnc (N := N) (K := K) (Fin 1) (Fin c.d)).enc mpk.B₀))
          2 ((matEnc (N := N) (K := K) (Fin 1) (TrapCol k)).enc mpk.B₁))
          3 ((FixedEnc.fun (α := (paramsAt (N := N) n hk).Attr × (paramsAt (N := N) n hk).ctBits.Index)
            (matEnc (N := N) (K := K) (Fin 1) (RingBTVW.Fresh.Col k))).enc mpk.Bj))
          4 ((ringEnc N K).enc mpk.p)) 5 (Growing.encAttribute n x)) 6 [b]) 120 [false]) := by
  have e : encodeTuple [header, (publicCodec n hk c).enc mpk, Growing.encAttribute n x, [b]] =
      Turing.MultiTapeTM.frame header ++ (Turing.MultiTapeTM.frame ((publicCodec n hk c).enc mpk) ++
        (Turing.MultiTapeTM.frame (Growing.encAttribute n x) ++ (Turing.MultiTapeTM.frame [b] ++ []))) := rfl
  rw [parseProgram, law_seq, law_dropChunk _ s h121 h123, PMF.pure_bind]
  rw [hin, e, ← length_frameE, List.drop_left' rfl]
  set wB0 := (matEnc (N := N) (K := K) (Fin 1) (Fin c.d)).enc mpk.B₀
  set wB1 := (matEnc (N := N) (K := K) (Fin 1) (TrapCol k)).enc mpk.B₁
  set wBj := (FixedEnc.fun (α := (paramsAt (N := N) n hk).Attr × (paramsAt (N := N) n hk).ctBits.Index)
    (matEnc (N := N) (K := K) (Fin 1) (RingBTVW.Fresh.Col k))).enc mpk.Bj
  set wp := (ringEnc N K).enc mpk.p
  set P : List Bool → List Bool := fun u => u.flatMap (fun b => [true, b])
  have hpk : Turing.MultiTapeTM.frame ((publicCodec n hk c).enc mpk) =
      P wB0 ++ (P wB1 ++ (P wBj ++ (P wp ++ [false]))) := by
    show (wB0 ++ (wB1 ++ (wBj ++ wp))).flatMap _ ++ [false] = _
    simp only [List.flatMap_append, List.append_assoc, P]
  have hfx : ∀ w : List Bool, Turing.MultiTapeTM.frame w = P w ++ [false] := fun w => rfl
  rw [hpk, hfx (Growing.encAttribute n x), hfx [b]]
  simp only [List.append_assoc, List.append_nil]
  have hs : ∀ i : Fin 124, i ≠ 120 → Function.update s 120 (P wB0 ++ (P wB1 ++ (P wBj ++ (P wp ++
      ([false] ++ (P (Growing.encAttribute n x) ++ ([false] ++ (P [b] ++ [false])))))))) i = s i :=
    fun i hi => Function.update_of_ne hi _ _
  rw [law_seq, law_ufChunk 1 (by decide) _ _ (by simp [h121]) (by simp [h123]) wB0 _ (by simp only [Function.update_self]; rfl)
    ((matEnc (N := N) (K := K) (Fin 1) (Fin c.d)).length _), PMF.pure_bind]
  rw [law_seq, law_ufChunk 2 (by decide) _ _ (by simp [h121]) (by simp [h123]) wB1 _ (by simp only [Function.update_self]; rfl)
    ((matEnc (N := N) (K := K) (Fin 1) (TrapCol k)).length _), PMF.pure_bind]
  rw [law_seq, law_ufChunk 3 (by decide) _ _ (by simp [h121]) (by simp [h123]) wBj _ (by simp only [Function.update_self]; rfl)
    ((FixedEnc.fun (α := (paramsAt (N := N) n hk).Attr × (paramsAt (N := N) n hk).ctBits.Index)
      (matEnc (N := N) (K := K) (Fin 1) (RingBTVW.Fresh.Col k))).length _), PMF.pure_bind]
  rw [law_seq, law_ufChunk 4 (by decide) _ _ (by simp [h121]) (by simp [h123]) wp _ (by simp only [Function.update_self]; rfl)
    ((ringEnc N K).length _), PMF.pure_bind]
  rw [law_seq, law_prim, PMF.pure_bind]
  rw [law_seq, law_ufChunk 5 (by decide) _ _ (by simp [Prim.apply, h121]) (by simp [Prim.apply, h123])
    (Growing.encAttribute n x) _ (by simp only [Prim.apply, Function.update_self, List.tail_cons]; rfl) (Growing.attribute_length x), PMF.pure_bind]
  rw [law_seq, law_prim, PMF.pure_bind]
  rw [law_ufChunk 6 (by decide) 1 _ ?q1 ?q2 [b] [false] ?q3 rfl]
  · congr 1
    funext t
    fin_cases t <;> simp [Prim.apply, hD]
  · simp [Prim.apply, h121]
  · simp [Prim.apply, h123]
  · simp only [Prim.apply, Function.update_self, List.tail_cons]; rfl

abbrev rowCount := (Enum.list (α := (paramsAt (N := N) n hk).Attr × (paramsAt (N := N) n hk).ctBits.Index)).length

def ciphertextBits := 8*n * (2 * (2*k) * (N*K)) + c.d*(N*K) + nTrap k*(N*K) +
  rowCount (N := N) n hk * (1*(2*k)*(N*K)) + N*K

def templates : List (Fin 124 × ℕ) :=
  [(0, ciphertextBits n hk c), (13, K), (14, N), (15, N * K), (16, 1), (17, 1), (18, k), (19, c.d),
    (20, nTrap k), (21, 2 * k), (22, (8*n)), (23, 2 * k * (N * K)), (24, 2 * (2 * k) * (N * K)),
    (25, 2 * (2 * k) * N), (26, 2 * k * N), (27, (8*n) * (2 * (2 * k))), (28, (k - K) * N),
    (29, rowCount (N := N) n hk), (30, 1 * c.d * (N * K)), (31, c.d * N), (32, 1 * nTrap k * (N * K)),
    (33, nTrap k * N), (34, (8*n) * (2 * (2 * k) * (N * K))), (35, (8*n) * (2 * (2 * k)) * (k * N)),
    (36, rowCount (N := N) n hk * (1 * (2 * k) * (N * K))), (37, N * K - K), (38, k * (N * K))]

theorem templates_ne : ∀ p ∈ templates n hk c, p.1 ≠ 123 := by
  intro p hp
  simp only [templates, List.mem_cons, List.not_mem_nil, or_false] at hp
  rcases hp with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> dsimp only <;>
    decide

def coreAndOutput : XProg 124 :=
  seq (natL (templates n hk c)) (seq (frame e120 (prog encCoreP)) (frameApP 122 0 123 121))

def program (X : ChiSampler c) : XProg 124 :=
  seq (parseProgram n hk c header) <| seq (frame e7 (coinsF (N * K))) <|
  seq (frame e8 (repF ((Enum.list (α := Fin c.d)).length * N) X.P)) <|
  seq (frame e9 (repF N X.P)) <|
  seq (frame e9 (repF ((Enum.list (α := RingBTVW.Fresh.Col k)).length * N) X.P)) <|
  seq (frame e9 (repF ((Enum.list (α := RingBTVW.Fresh.Col k)).length * N) X.P)) <|
  seq (frame e10 (repF (((8*n)*(2*k)*c.d)) (entB N K))) <| seq (frame e11 (repF ((rowCount (N := N) n hk * (2*k)*N)) (entF K c.w))) <|
  seq (frame e12 (repF N X.P)) <| coreAndOutput n hk c

theorem wf_parseProgram : (parseProgram n hk c header).WF :=
  ⟨wf_dropChunk _, wf_ufChunk _ (by decide) _, wf_ufChunk _ (by decide) _, wf_ufChunk _ (by decide) _,
    wf_ufChunk _ (by decide) _, trivial, wf_ufChunk _ (by decide) _, trivial,
    wf_ufChunk _ (by decide) _⟩

theorem wf_coreAndOutput : (coreAndOutput n hk c).WF :=
  ⟨wf_natL _ (templates_ne n hk c), wf_encCoreP, XProg.wf_frameApP (by decide) (by decide)⟩

theorem wf_program (X : ChiSampler c) : (program n hk c header X).WF :=
  ⟨wf_parseProgram n hk c header, wf_coinsF _, wf_repF X.wf X.pres6 _, wf_repF X.wf X.pres6 _,
    wf_repF X.wf X.pres6 _, wf_repF X.wf X.pres6 _,
    wf_repF (body := entB N K) ⟨wf_coinAp _ _, wf_zerosF _⟩
      ⟨preserves_coinAp (by decide) (by decide), preserves_zerosF _ (by decide)⟩ _,
    wf_repF (body := entF K c.w) ⟨wf_coinsF _, wf_zerosF _⟩
      ⟨preserves_coinsF _ (by decide), preserves_zerosF _ (by decide)⟩ _,
    wf_repF X.wf X.pres6 _, wf_coreAndOutput n hk c⟩

/-- The length of the input word of `Enc`. -/
def inputLength : ℕ :=
  (2 * header.length + 1) + ((2 * ((Enum.list (α := Fin 1)).length * ((Enum.list (α := Fin c.d)).length *
    (N * K)) + ((Enum.list (α := Fin 1)).length * ((Enum.list (α := TrapCol k)).length * (N * K)) +
    ((Enum.list (α := (paramsAt (N := N) n hk).Attr × (paramsAt (N := N) n hk).ctBits.Index)).length *
      ((Enum.list (α := Fin 1)).length * ((Enum.list (α := RingBTVW.Fresh.Col k)).length * (N * K))) +
      N * K))) + 1) + ((2 * (8*n) + 1) + ((2 * 1 + 1) + 0)))

theorem length_encIn (mpk : MPK (paramsAt (N := N) n hk) (Fin c.d) (TrapCol k)) (x : Growing.Attribute n) (b : Bool) :
    (encodeTuple [header, (publicCodec n hk c).enc mpk, Growing.encAttribute n x, [b]]).length = inputLength n hk c header := by
  show (Turing.MultiTapeTM.frame header ++ (Turing.MultiTapeTM.frame ((publicCodec n hk c).enc mpk) ++
    (Turing.MultiTapeTM.frame (Growing.encAttribute n x) ++ (Turing.MultiTapeTM.frame [b] ++ [])))).length = _
  simp only [List.length_append, length_frameE, Growing.attribute_length, List.length_nil,
    List.length_singleton]
  rw [(publicCodec n hk c).length]
  rfl

end

open Family

noncomputable def machine (S : ℕ) (hS : 0 < S) (n : ℕ) : Machine :=
  let m := parameterIndex S n
  let c := config m (predicateBound S n)
  let header := PE.paramsWord (Growing.univ S hS n) (linearUseParams n)
  (program n (digit_capacity m) c header (sampler m (predicateBound S n))).toMachineT 120 122
    (inputLength n (digit_capacity m) c header)

/-- The machine clock suffices for every well-formed encryption input. -/
theorem run_program (S : ℕ) (hS : 0 < S) (n : ℕ) :
    let m := parameterIndex S n
    let c := config m (predicateBound S n)
    let header := PE.paramsWord (Growing.univ S hS n) (linearUseParams n)
    ∀ pk (x : Growing.Attribute n) (b : Bool),
      let input := encodeTuple [header,(publicCodec n (digit_capacity m) c).enc pk,Growing.encAttribute n x,[b]]
      (machine S hS n).run input =
        ((program n (digit_capacity m) c header (sampler m (predicateBound S n))).law
          (inputStore 120 input)).map (fun store => store 122) := by
  intro m c header pk x b input
  apply XProg.run_toMachineT
  · apply wf_program
  · exact (length_encIn n (digit_capacity m) c header pk x b).le

end AdvancedEncryption.RingBTVW.LayerProgram.Encryption
