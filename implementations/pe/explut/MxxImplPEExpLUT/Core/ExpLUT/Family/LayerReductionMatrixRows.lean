import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionSlab
import MxxImplPEExpLUT.Core.ExpLUT.Prog.RedKeySimEL
import MxxImplPEExpLUT.Core.ExpLUT.Prog.RedKeySimEP
import MxxImplPEExpLUT.Core.ExpLUT.Prog.RedKeySimTD

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices SigabaNeo.Tape SigabaNeo.Tape.MVM
  AdvancedEncryption.ExpLUT.Prog PE.BranchingProgram Matrix Cslib
open SigabaNeo.Lattices.Algo.NegaG
open SigabaNeo.Lattices.Algo (encRM)

private theorem cvA_suffix {N K} (e W b : ℕ) (xc μ : Rq N K) (C u : List Bool)
    (room : e*W ≤ C.length) : cvA e W b xc (C++u) μ = cvA e W b xc C μ := by
  unfold cvA sumA
  congr 2
  apply Finset.sum_congr rfl
  intro j hj
  have fit := (Nat.mul_le_mul_left e (Finset.mem_range.mp hj)).trans room
  rw [Nat.mul_succ] at fit
  rw [List.drop_append_of_le_length (by omega)]
  have h : cmpl (C.drop (e*j) ++ u) e = cmpl (C.drop (e*j)) e := by
    unfold cmpl
    apply Finset.sum_congr rfl
    intro k hk
    rw [List.getD_append _ _ _ _ (by simp only [List.length_drop]; have := Finset.mem_range.mp hk; omega)]
  rw [h]

private theorem coefficient_suffix (D : Dims) {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1))
    (hb : D.b = address S) (u : List Bool) :
    seCvs t (address S) (2^D.b) D.b (address S*2^address S) (monoX D.N ^ (2^address S-1))
      (matrixTableWord hS F ++ u) = coefficients D hS F := by
  let C := matrixTableWord hS F
  let e := address S
  let W := 2^e
  have len : C.length = e*W*t + W := (matrixTableWord_length hS F).trans (by dsimp only [e,W]; ring)
  have full : e*W*t ≤ C.length := len.symm ▸ Nat.le_add_right _ _
  funext i μ
  simp only [seCvs,coefficients,hb]
  by_cases hi : i < t
  · rw [ite_eq_left hi,ite_eq_left hi]
    have room := Nat.mul_le_mul_left (e*W) hi
    rw [Nat.mul_succ] at room
    have fit := room.trans full
    change cvA e W e _ ((C++u).drop (e*W*i)) μ = cvA e W e _ (C.drop (e*W*i)) μ
    rw [List.drop_append_of_le_length (by omega)]
    exact cvA_suffix _ _ _ _ _ _ _ (by rw [List.length_drop]; exact Nat.le_sub_of_add_le (Nat.add_comm _ _ ▸ fit))
  · rw [ite_eq_right hi,ite_eq_right hi]
    change cvV W e ((C++u).drop (e*W*t)) μ = cvV W e (C.drop (e*W*t)) μ
    rw [List.drop_append_of_le_length (full)]
    unfold cvV sumV
    congr 1
    apply Finset.sum_congr rfl
    intro j hj
    rw [List.getD_append _ _ _ _ (by simp only [List.length_drop, len]; have := Finset.mem_range.mp hj; omega)]

variable (D : Dims) {S t : ℕ}

/-! ### The slabs and their packets -/

/-- **The slabs, in order**: the `Ā` slabs `inl w`, then the `η` slabs `inr ρ` (`Enum` order). -/
def seRestL : List (Rest (Wb D) (Jh D) (setting D).τ) :=
  (List.finRange D.mb).map Sum.inl ++ (Enum.list (α := Jh D × (Fin 2 × Fin D.K))).map Sum.inr

theorem length_enumB : (Enum.list (α := Jh D × (Fin 2 × Fin D.K))).length = D.b * (2 * (2 * D.K)) := by
  rw [Enum.length_prod, Enum.length_prod, len_fin, len_fin, length_enum_col]
  ring

theorem length_seRestL : (seRestL D).length = D.mb + D.b * (2 * (2 * D.K)) := by
  simp [seRestL, length_enumB]

/-- The ring words consumed for one slab across all query layers. -/
noncomputable def sePkOf (hS : 0 < S) (F : Growing.Program S (t+1)) (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1))) (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin (t+1))) (x : (Fin (t+1)) → ℕ)
    (P : Prog (setting D) (Wb D) (Jh D) (Fin (t+1))) (r : Rest (Wb D) (Jh D) (setting D).τ) : List (Rg D) :=
  sePacket t (seBitsOf D (evalPub (helperMap D) mpk).aut (evalData (helperMap D) mpk ct).aut
      (seHrOf D P r) (seCrOf D P r) (seRhoOf D P r)) D.b (seSlabL D (slabβ (setting D).row0 P.R0 r))
    (fun a c => mpk.A0 a c) (fun i d a c => mpk.Ain ((GrowingBP.program hS F).read i) d a c)
    (fun i a c => (evalData (helperMap D) mpk ct).Cin ((GrowingBP.program hS F).read i) a c)
    (fun i => (setting D).E.X ^ (GrowingBP.program hS F).state x i)
    (fun i => (setting D).E.X ^ ((GrowingBP.program hS F).state x i +
      (GrowingBP.program hS F).w * x ((GrowingBP.program hS F).read i)))
    (fun i c => seZvOf D P r ((GrowingBP.program hS F).read i) c)
    (fun i d _ c => seRvOf D P r ((GrowingBP.program hS F).read i) d c)

/-- **The input contract of `simKeyC`.** -/
structure SimKeyIn (hS : 0 < S) (F : Growing.Program S (t+1)) (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1))) (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin (t+1))) (x : (Fin (t+1)) → ℕ)
    (P : Prog (setting D) (Wb D) (Jh D) (Fin (t+1))) (Cf : List Bool) (w : St) : Prop where
  cst : SeConst w (gD D) D.b (2 ^ D.b) (address S * 2^address S) (address S) (xInvG (ZMod (2 ^ D.K - 1)) D.N) (monoX D.N ^ (2^address S-1))
  packets : w rAinS = encL D.N D.K ((seRestL D).flatMap (sePkOf D hS F mpk ct x P))
  Cs : w rCs = Cf
  blocks : ∀ k < (seRestL D).length, ∃ u, Cf.drop ((address S * 2^address S) * (t+1) * k) = matrixTableWord hS F ++ u
  loop : (w seLoopC).length = (seRestL D).length

/-- **`R̂_F` into `rxRh`.** -/
def simKeyC (t : ℕ) : Code := .seq (seLoopKC t) (sePostMC D.mb)

/-- The zero per-bit data (for the indices past the slabs). -/
def seBits0 : SeBits D.N D.K := ⟨0, 0, 0, 0, 0, 0⟩

theorem flatMap_range_congr {α : Type*} {f g : ℕ → List α} :
    ∀ {n : ℕ}, (∀ k < n, f k = g k) → (List.range n).flatMap f = (List.range n).flatMap g
  | 0, _ => rfl
  | n + 1, h => by
    rw [List.range_succ, List.flatMap_append, List.flatMap_append,
      flatMap_range_congr (fun k hk => h k (by omega))]
    simp [h n (by omega)]

theorem seRows_seSlabL (s : Slab (setting D)) :
    seRows (seSlabL D s) = (List.range (2 ^ D.b)).flatMap fun i =>
      if h : i < 2 ^ D.b then vecL (s ⟨i, h⟩) else vecL 0 := by
  rw [seRows, seSlabL, List.flatMap_map]
  refine (flatMap_range_getElem (List.finRange (setting D).E.W) _
    (fun i => if h : i < 2 ^ D.b then vecL (s ⟨i, h⟩) else vecL 0) (fun m hm => ?_)).trans ?_
  · have hm' : m < 2 ^ D.b := by simpa using hm
    simp only [hm', ↓reduceDIte, List.getElem_finRange]
    rfl
  · rw [List.length_finRange]; rfl

/-- **`simKeyC` computes `R̂_F = simKey …` into `rxRh`** (row-major, module 5's input). -/
theorem exec_simKeyC (hb : D.b = address S) (hbK : D.b < D.K) (hS : 0 < S) (F : Growing.Program S (t+1)) (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1))) (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin (t+1)))
    (x : (Fin (t+1)) → ℕ) (P : Prog (setting D) (Wb D) (Jh D) (Fin (t+1))) (Cf : List Bool) (w : St)
    (hin : SimKeyIn D hS F mpk ct x P Cf w) :
    exec D.N D.K (simKeyC D t) w rxRh = encL D.N D.K (rowsWord (α := LColS D) (β := Fin 2 × Fin D.K)
      (fun ℓ c => simKey (helperMap D) mpk (GrowingBP.program hS F) ct x P ℓ c)) := by
  set Lr := seRestL D with hLr'
  have hK : 0 < D.K := by omega
  have hn : 2 ^ D.b ≤ 2 ^ D.K - 1 := by
    have : 2 ^ D.b < 2 ^ D.K := Nat.pow_lt_pow_right (by norm_num) hbK
    omega
  -- the per-slab data, by index
  let rk : ℕ → Option (Rest (Wb D) (Jh D) (setting D).τ) := fun k => Lr[k]?
  let Dk : ℕ → SeBits D.N D.K := fun k => (rk k).elim (seBits0 D) fun r =>
    seBitsOf D (evalPub (helperMap D) mpk).aut (evalData (helperMap D) mpk ct).aut
      (seHrOf D P r) (seCrOf D P r) (seRhoOf D P r)
  let L0k : ℕ → List (Fin 2 × Fin D.K → Rq D.N D.K) := fun k =>
    (rk k).elim (List.replicate (2 ^ D.b) 0) fun r => seSlabL D (slabβ (setting D).row0 P.R0 r)
  let zk : ℕ → ℕ → Fin 2 × Fin D.K → Rq D.N D.K := fun k => (rk k).elim 0 fun r =>
    fun i c => seZvOf D P r ((GrowingBP.program hS F).read i) c
  let rdk : ℕ → ℕ → DigI D.K → Fin 2 → Fin 2 × Fin D.K → Rq D.N D.K := fun k => (rk k).elim 0
    fun r => fun i d _ c => seRvOf D P r ((GrowingBP.program hS F).read i) d c
  have hsome : ∀ k (h : k < Lr.length), rk k = some Lr[k] := fun k h => List.getElem?_eq_getElem h
  have packets : w rAinS = encL D.N D.K ((List.range Lr.length).flatMap fun k =>
      sePacket t (Dk k) D.b (L0k k) (fun a c => mpk.A0 a c) (fun i d a c => mpk.Ain ((GrowingBP.program hS F).read i) d a c)
        (fun i a c => (evalData (helperMap D) mpk ct).Cin ((GrowingBP.program hS F).read i) a c)
        (fun i => (setting D).E.X ^ (GrowingBP.program hS F).state x i)
        (fun i => (setting D).E.X ^ ((GrowingBP.program hS F).state x i +
          (GrowingBP.program hS F).w * x ((GrowingBP.program hS F).read i))) (zk k) (rdk k)) := by
    rw [hin.packets, flatMap_range_getElem Lr _ _ (fun m hm => ?_)]
    simp only [Dk, L0k, zk, rdk, hsome m hm, Option.elim_some]
    rfl
  have hL0 : ∀ k, (L0k k).length = 2 ^ D.b := by
    intro k
    simp only [L0k]
    cases rk k with
    | none => simp
    | some r => simp only [Option.elim_some]; exact length_seSlabL D _
  obtain ⟨l1, l2, l3⟩ := exec_seLoopKC t (address S) D.N_pos hK w (gD D) D.b (2 ^ D.b) (address S * 2^address S) (odd_gD D).pos
    (by omega) hn _ _ hin.cst Lr.length Dk L0k (fun a c => mpk.A0 a c) (fun i d a c => mpk.Ain ((GrowingBP.program hS F).read i) d a c)
    (fun _ i a c => (evalData (helperMap D) mpk ct).Cin ((GrowingBP.program hS F).read i) a c)
    (fun _ i => (setting D).E.X ^ (GrowingBP.program hS F).state x i)
    (fun _ i => (setting D).E.X ^ ((GrowingBP.program hS F).state x i +
      (GrowingBP.program hS F).w * x ((GrowingBP.program hS F).read i))) zk rdk Cf hL0 le_rfl
    (by positivity) packets hin.Cs hin.loop
  -- every output slab is a slab of `R̂_F`
  have hout : ∀ k (h : k < Lr.length),
      seRows (seEvalVM (seCvs t (address S) (2 ^ D.b) D.b (address S * 2^address S) (monoX D.N ^ (2^address S-1)) (Cf.drop ((address S * 2^address S) * (t+1) * k))) (gD D) (Dk k) D.b
        (xInvG (ZMod (2 ^ D.K - 1)) D.N) (2 ^ D.b) (fun i d a c => mpk.Ain ((GrowingBP.program hS F).read i) d a c) (fun a c => mpk.A0 a c)
        (fun i a c => (evalData (helperMap D) mpk ct).Cin ((GrowingBP.program hS F).read i) a c)
        (fun i => (setting D).E.X ^ (GrowingBP.program hS F).state x i)
        (fun i => (setting D).E.X ^ ((GrowingBP.program hS F).state x i +
          (GrowingBP.program hS F).w * x ((GrowingBP.program hS F).read i))) (zk k) (rdk k) (L0k k) (t+1)) =
      seRows (seSlabL D (slab (simKey (helperMap D) mpk (GrowingBP.program hS F) ct x P) Lr[k])) := by
    intro k h
    obtain ⟨u, hu⟩ := hin.blocks k h
    rw [seSlabL_simKey D P Lr[k] hS F hb mpk ct x, hu, coefficient_suffix D hS F hb u]
    simp only [Dk, L0k, zk, rdk, hsome k h, Option.elim_some]
  have hLr : Lr.length = D.mb + D.b * (2 * (2 * D.K)) := length_seRestL D
  have hS2 : exec D.N D.K (seLoopKC t) w rAinS = encL D.N D.K
      (((List.range D.mb).flatMap fun k => (List.range (2 ^ D.b)).flatMap
        (rowsInl D (fun ℓ c => simKey (helperMap D) mpk (GrowingBP.program hS F) ct x P ℓ c) k)) ++
      ((List.range (D.b * (2 * (2 * D.K)))).flatMap fun k => (List.range (2 ^ D.b)).flatMap
        (rowsInr D (fun ℓ c => simKey (helperMap D) mpk (GrowingBP.program hS F) ct x P ℓ c) k))) := by
    rw [l1, hLr, List.range_add, List.flatMap_append, List.flatMap_map]
    congr 2
    · refine flatMap_range_congr fun k hk => ?_
      have hk' : k < Lr.length := by omega
      rw [hout k hk']
      have e : Lr[k] = Sum.inl ⟨k, hk⟩ := by
        simp [hLr', seRestL, hk]
      rw [e, seRows_seSlabL]
      refine flatMap_range_congr fun i hi => ?_
      rw [rowsInl_slab D _ hi hk]
      simp [hi]
    · refine flatMap_range_congr fun k hk => ?_
      have hk2 : k < (Enum.list (α := Jh D × (Fin 2 × Fin D.K))).length := by
        rw [length_enumB]; exact hk
      rw [hout (D.mb + k) (by omega)]
      have e : Lr[D.mb + k] = Sum.inr (Enum.list (α := Jh D × (Fin 2 × Fin D.K)))[k] := by
        simp [hLr', seRestL]
      rw [e, seRows_seSlabL]
      refine flatMap_range_congr fun i hi => ?_
      rw [rowsInr_slab D _ hi hk2]
      simp [hi]
  have hP := exec_sePostMC (exec D.N D.K (seLoopKC t) w) (2 ^ D.b) D.mb D.b _ _
    (length_rowsInl D _) (length_rowsInr D _) hS2
    (by rw [l3 _ (by decide)]; exact hin.cst.tw)
    (by rw [l3 _ (by decide)]; exact hin.cst.bit1)
    (by rw [l3 _ (by decide), hin.cst.tb, List.length_replicate])
    (hin.cst.tm.of_writes fun q hq => l3 q (by simp [seConstR]; omega))
  unfold simKeyC
  rw [exec_seq, hP, rowsWord_trans, length_enumB]
  rfl

/-! ### Composition with module 5 -/

/-- **The contract of the set-up code between `simKeyC` and `simXC`** (on the state `w1` after
`simKeyC`): it establishes module 5's inputs (`XIn`: the helper queue `rxH`, the templates; `rxTs`,
`rxOne`) and keeps `rxRh`. (After `simKeyC` only the constants `SeConst`, `rxRh` and the tail of
`rCs` survive; module 8 provides `setX`, e.g. by carrying the helper queue in the tail of `rCs`.) -/
structure SetXOk (setX : Code) (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1))) (w1 : St) : Prop where
  xin : XIn (gD D) D.b (xHs D mpk) (xHi D mpk) (exec D.N D.K setX w1)
  rh : exec D.N D.K setX w1 rxRh = w1 rxRh
  ts : (exec D.N D.K setX w1 rxTs).length = 2 ^ D.b * D.mb
  one : exec D.N D.K setX w1 rxOne = encRM D.N D.K 1

/-- **`R̂_F`, then `X`**: `simKeyC ; setX ; simXC` leaves the rows of
`X = simX (helperMap D) (h1Of mpk) A_F R̂_F` (`R̂_F = simKey (helperMap D) mpk (GrowingBP.program hS F) ct x
P`) in register `16` — exactly `SimTryReady.rows` of module 4. -/
theorem exec_simKeyXC (hb : D.b = address S) (hbK : D.b < D.K) (hS : 0 < S) (F : Growing.Program S (t+1)) (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1))) (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin (t+1)))
    (x : (Fin (t+1)) → ℕ) (P : Prog (setting D) (Wb D) (Jh D) (Fin (t+1))) (Cf : List Bool) (w : St)
    (hin : SimKeyIn D hS F mpk ct x P Cf w) (setX : Code)
    (hX : SetXOk D setX mpk (exec D.N D.K (simKeyC D t) w))
    (AF : Matrix (Fin 2) (Col (setting D).τ) (Rg D)) :
    exec D.N D.K (.seq (simKeyC D t) (.seq setX simXC)) w 16 = encL D.N D.K
      (rowsWord (α := PIdxS D) (β := ZIdxS D) (simX (helperMap D) (h1Of mpk) AF
        (simKey (helperMap D) mpk (GrowingBP.program hS F) ct x P))) := by
  simp only [exec_seq]
  exact (exec_simXC D mpk AF _ _ hX.xin
    (by rw [hX.rh]; exact exec_simKeyC D hb hbK hS F mpk ct x P Cf w hin) hX.ts hX.one).1

/-- `simKeyC` is well formed (every `rep` body leaves its counter alone). -/
theorem wf_sePostC : sePostC.WFc := by
  unfold sePostC seSplitC sePopsC sePopC seRtC seNBC transC
  repeat constructor

theorem wf_seLoopKC (t : ℕ) : (seLoopKC t).WFc := by
  refine ⟨seSlabC_writes_loop t, ?_⟩
  unfold seSlabC seLoadC seEvalC sePopsC sePopC
  repeat' first | apply natC_wfc | constructor

theorem wf_simKeyC (t : ℕ) : (simKeyC D t).WFc := ⟨wf_seLoopKC t, wf_sePostMC _ wf_sePostC⟩

end AdvancedEncryption.ExpLUT.LayerFamily
