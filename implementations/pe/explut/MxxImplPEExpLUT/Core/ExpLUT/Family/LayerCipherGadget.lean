import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerAddressRound
import SigabaNeoStd.Lattices.ProgAlgo.Mersenne.GadRow

namespace AdvancedEncryption.ExpLUT.LayerFamily.Address

open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.RingVM SigabaNeo.Lattices SigabaNeo.Lattices.Algo
  SigabaNeo.Lattices.Algo.NegaG AdvancedEncryption.ExpLUT.Prog Matrix

variable {N K : ℕ} [NeZero (2 ^ K - 1)] {D : Dims}

def gadBody : RingVM.Code := ofList [.cp 154 153, .mv 151 154 2, .rotB 153 153 5]

/-- **The word of `α G`** (`α` on `142`, into `143`). -/
def gadC : RingVM.Code :=
  ofList [.cp 153 142, .cp 151 56, .cp 152 4, .rep 152 gadBody, .cp 143 7,
    .cp 154 151, .mv 143 154 56, .cp 154 56, .mv 143 154 56, .cp 154 56, .mv 143 154 56,
    .cp 154 151, .mv 143 154 56]

/-- The words `2^i α`, `i < K`. -/
def gadWords (N K : ℕ) (a : List Bool) : List (List Bool) :=
  (List.range K).map fun i => (rotBW N K (K - 1))^[i] a

theorem length_rotBW_iter {x : List Bool} (hx : x.length = N * K) :
    ∀ i, ((rotBW N K (K - 1))^[i] x).length = N * K
  | 0 => hx
  | i + 1 => by rw [Function.iterate_succ_apply', length_rotBW N K _ (length_rotBW_iter hx i)]

theorem decRM_rotBW_iter (hK : 0 < K) {x : List Bool} (hx : x.length = N * K) :
    ∀ i, decRM N K ((rotBW N K (K - 1))^[i] x) = (2 : ZMod (2 ^ K - 1)) ^ i • decRM N K x
  | 0 => by simp
  | i + 1 => by
    rw [Function.iterate_succ_apply', decRM_rotBW (length_rotBW_iter hx i) (by omega : 1 ≤ K),
      decRM_rotBW_iter hK hx i, smul_smul, pow_one, ← pow_succ']

theorem gadWords_succ (a : List Bool) (i : ℕ) :
    (List.range (i + 1)).map (fun i => (rotBW N K (K - 1))^[i] a) =
      (List.range i).map (fun i => (rotBW N K (K - 1))^[i] a) ++ [(rotBW N K (K - 1))^[i] a] := by
  rw [List.range_succ, List.map_append]; rfl

theorem push4 {r a b c d : List Bool} {n : ℕ} (hr : r.length = 4 * n) (ha : a.length = n)
    (hb : b.length = n) (hc : c.length = n) (hd : d.length = n) :
    ((((r ++ a).drop n ++ b).drop n ++ c).drop n ++ d).drop n = a ++ b ++ c ++ d := by
  have e1 := drop_append_drop r a b
  rw [ha, hb] at e1
  rw [e1]
  have e2 := drop_append_drop r (a ++ b) c
  rw [List.length_append, ha, hb, hc] at e2
  rw [e2]
  have e3 := drop_append_drop r (a ++ b ++ c) d
  rw [List.length_append, List.length_append, ha, hb, hc, hd] at e3
  rw [e3, List.drop_left' (by rw [hr]; ring)]

theorem exec_cp_mv {d t c src : Fin 200} (h : ¬(d = t ∨ d = c ∨ t = c)) (hdt : d ≠ t) (S : St)
    (hl : (S src).length = (S c).length) :
    exec N K (.mv d t c) (exec N K (.cp t src) S) = Function.update (Function.update
      (Function.update S t (S src)) t []) d ((S d ++ S src).drop (S c).length) := by
  have htc : t ≠ c := fun e => h (Or.inr (Or.inr e))
  show exec N K (.mv d t c) (Function.update S t (S src)) = _
  rw [exec_mv_push h (by rw [Function.update_self, Function.update_of_ne htc.symm]; exact hl)]
  rw [Function.update_of_ne htc.symm, Function.update_of_ne hdt, Function.update_self]

/-- **The word of `α G`**: `(2^i α)_i ++ 0 ++ 0 ++ (2^i α)_i`. -/
theorem exec_gadC (hK : 0 < K) (w : St) (hc : Consts N K w) (hm : w 7 = List.replicate (4*K*(N*K)) false)
    (hv : w 56 = List.replicate (K*(N*K)) false) (hk : w 5 = List.replicate (K-1) false)
    (h142 : (w 142).length = N * K) :
    (exec N K gadC w) 143 = (gadWords N K (w 142)).flatten ++ List.replicate (K * (N * K)) false ++
      List.replicate (K * (N * K)) false ++ (gadWords N K (w 142)).flatten ∧
      ∀ j : Fin 200, j.val < 143 → (exec N K gadC w) j = w j := by
  set a := w 142 with ha
  set w1 := Function.update (Function.update (Function.update w 153 a) 151
    (List.replicate (K * (N * K)) false)) 152 (List.replicate K false) with hw1
  have hl2 : (w 2).length = N * K := by rw [hc.zero]; simp
  let P : ℕ → St → Prop := fun i w' =>
    w' 153 = (rotBW N K (K - 1))^[i] a ∧
      w' 151 = (List.replicate (K * (N * K)) false ++
        ((List.range i).map fun i => (rotBW N K (K - 1))^[i] a).flatten).drop
          (((List.range i).map fun i => (rotBW N K (K - 1))^[i] a).length * (N * K)) ∧
      ∀ j : Fin 200, j.val < 151 → w' j = w j
  have hP := exec_rep_inv (N := N) (K := K) 152 gadBody (by decide) P w1
    ⟨by simp [hw1], by simp [hw1, ha], fun j hj => by
      simp only [hw1]
      rw [Function.update_of_ne (by intro e; subst e; simp at hj),
        Function.update_of_ne (by intro e; subst e; simp at hj),
        Function.update_of_ne (by intro e; subst e; simp at hj)]⟩
    (fun i _ w' hw' _ => by
      obtain ⟨p153, p151, pf⟩ := hw'
      set w'' := Function.update w' 152 (w' 152).tail with hw''
      have hpl : ((rotBW N K (K - 1))^[i] a).length = N * K := length_rotBW_iter h142 i
      have e : exec N K gadBody w'' = Function.update (Function.update (Function.update w'' 154 [])
          151 ((w'' 151 ++ (rotBW N K (K - 1))^[i] a).drop (N * K))) 153
          (rotBW N K (K - 1) ((rotBW N K (K - 1))^[i] a)) := by
        simp only [gadBody, exec_ofList_cons, exec_ofList_nil]
        rw [show exec N K (.cp 154 153) w'' = Function.update w'' 154 (w'' 153) from rfl,
          exec_mv_push (by decide) (by simp [hw'', p153, hpl, pf 2 (by decide), hl2])]
        simp only [exec, Function.update_apply, Fin.reduceEq, ↓reduceIte, hw'', p153,
          pf 2 (by decide), hl2, pf 5 (by decide), hk, List.length_replicate, opd_eq hpl,
          Function.update_idem]
      have h5 : w'' 151 = w' 151 := by rw [hw'', Function.update_of_ne (by decide)]
      refine ⟨by rw [e]; simp [Function.iterate_succ_apply'], ?_, fun j hj => ?_⟩
      · rw [e]; simp only [Function.update_apply, Fin.reduceEq, ↓reduceIte, h5, p151]
        rw [drop_append_flatten_succ hpl (fun y hy => by
          simp only [List.mem_map, List.mem_range] at hy
          obtain ⟨k, _, rfl⟩ := hy; exact length_rotBW_iter h142 k), gadWords_succ]
      · rw [e, Function.update_of_ne (by intro e; subst e; simp at hj),
          Function.update_of_ne (by intro e; subst e; simp at hj),
          Function.update_of_ne (by intro e; subst e; simp at hj), hw'',
          Function.update_of_ne (by intro e; subst e; simp at hj)]
        exact pf j hj)
  have h152 : (w1 152).length = K := by simp [hw1]
  rw [h152] at hP
  obtain ⟨_, q151, qf⟩ := hP
  set w2 := exec N K (.rep 152 gadBody) w1 with hw2
  have hG : ∀ x ∈ gadWords N K a, x.length = N * K := fun x hx => by
    simp only [gadWords, List.mem_map, List.mem_range] at hx
    obtain ⟨k, _, rfl⟩ := hx; exact length_rotBW_iter h142 k
  have hGl : (gadWords N K a).length = K := by simp [gadWords]
  have hPw : w2 151 = (gadWords N K a).flatten := by
    rw [q151]
    exact drop_append_flatten (b := List.replicate (K * (N * K)) false) (vs := gadWords N K a)
      (n := N * K) (by simp [hGl])
  have hPl : (gadWords N K a).flatten.length = K * (N * K) := by
    rw [length_flatten_of hG, hGl]
  have e0 : exec N K (.cp 152 4) (exec N K (.cp 151 56) (exec N K (.cp 153 142) w)) = w1 := by
    simp only [exec, Function.update_apply, Fin.reduceEq, ↓reduceIte, hw1, hv, hc.k, ← ha]
  have e1 : exec N K gadC w = exec N K (ofList [.cp 143 7, .cp 154 151, .mv 143 154 56, .cp 154 56,
      .mv 143 154 56, .cp 154 56, .mv 143 154 56, .cp 154 151, .mv 143 154 56]) w2 := by
    simp only [gadC, exec_ofList_cons]
    rw [e0]
  have h56 : w2 56 = List.replicate (K * (N * K)) false := by rw [qf 56 (by decide)]; exact hv
  have h7 : w2 7 = List.replicate (4 * K * (N * K)) false := by rw [qf 7 (by decide)]; exact hm
  rw [e1]
  simp only [exec_ofList_cons, exec_ofList_nil]
  rw [show exec N K (.cp 143 7) w2 = Function.update w2 143 (w2 7) from rfl]
  simp (disch := first | decide | simp [Function.update_apply, hPw, hPl, h56]) only [exec_cp_mv]
  · refine ⟨?_, fun j hj => ?_⟩
    · simp only [Function.update_apply, Fin.reduceEq, ↓reduceIte, h56, h7, hPw,
        List.length_replicate]
      rw [push4 (n := K * (N * K)) (by simp; ring) hPl (by simp) (by simp) hPl]
    · have n3 : j ≠ 143 := by intro e; subst e; simp at hj
      have n4 : j ≠ 154 := by intro e; subst e; simp at hj
      simp only [Function.update_apply, n3, n4, ↓reduceIte]
      rw [qf j (by omega)]

theorem smul_G_apply (α : Rg D) (a : Fin 2) (c : Col D.K) :
    (α • (setting D).G) a c = if a = c.1 then (2 : ZMod (2 ^ D.K - 1)) ^ (c.2 : ℕ) • α else 0 := by
  have hG := G_apply (S := setting D) a c
  calc (α • (setting D).G) a c = α * (setting D).G a c := rfl
    _ = _ := by
      rw [hG]
      split_ifs
      · rw [Algebra.smul_def, mul_comm]; rfl
      · exact mul_zero α

def gadMatWords (N K : ℕ) [NeZero (2 ^ K - 1)] (x : List Bool) : List (List Bool) :=
  gadWords N K x ++ List.replicate K (List.replicate (N * K) false) ++
    List.replicate K (List.replicate (N * K) false) ++ gadWords N K x

theorem flatten_replicate_replicate (K m : ℕ) :
    (List.replicate K (List.replicate m false)).flatten = List.replicate (K * m) false := by
  induction K with
  | zero => simp
  | succ K ih => rw [List.replicate_succ, List.flatten_cons, ih, Nat.succ_mul, Nat.add_comm,
      List.replicate_add]

theorem flatten_gadMatWords (N K : ℕ) [NeZero (2 ^ K - 1)] (x : List Bool) :
    (gadMatWords N K x).flatten = (gadWords N K x).flatten ++ List.replicate (K * (N * K)) false ++
      List.replicate (K * (N * K)) false ++ (gadWords N K x).flatten := by
  rw [gadMatWords, List.flatten_append, List.flatten_append, List.flatten_append,
    flatten_replicate_replicate]

theorem length_gadMatWords (N K : ℕ) [NeZero (2 ^ K - 1)] (x : List Bool) : (gadMatWords N K x).length = 4 * K := by
  simp [gadMatWords, gadWords]; ring

theorem mem_gadMatWords {N K : ℕ} [NeZero (2 ^ K - 1)] {x : List Bool} (hx : x.length = N * K) {y : List Bool}
    (hy : y ∈ gadMatWords N K x) : y.length = N * K := by
  simp only [gadMatWords, gadWords, List.mem_append, List.mem_map, List.mem_range,
    List.mem_replicate] at hy
  rcases hy with ((⟨k, _, rfl⟩ | ⟨_, rfl⟩) | ⟨_, rfl⟩) | ⟨k, _, rfl⟩
  · exact length_rotBW_iter hx k
  · simp
  · simp
  · exact length_rotBW_iter hx k

/-- **The entries of the word of `α G`.** -/
theorem decRM_gadMatWords {x : List Bool} (hx : x.length = D.N * D.K) (a : Fin 2) (c : Col D.K) :
    decRM D.N D.K ((gadMatWords D.N D.K x).getD (2 * D.K * a.val + D.K * c.1.val + c.2.val) []) =
      (decRM D.N D.K x • (setting D).G) a c := by
  rw [smul_G_apply]
  obtain ⟨r, i⟩ := c
  have hi := i.isLt
  have hg : ∀ k, k < D.K → decRM D.N D.K ((gadWords D.N D.K x).getD k []) =
      (2 : ZMod (2 ^ D.K - 1)) ^ k • decRM D.N D.K x := fun k hk => by
    rw [gadWords, List.getD_eq_getElem _ _ (by simp; omega), List.getElem_map, List.getElem_range,
      decRM_rotBW_iter D.K_pos hx]
  have lg : (gadWords D.N D.K x).length = D.K := by simp [gadWords]
  have lz : (List.replicate D.K (List.replicate (D.N * D.K) false)).length = D.K := by simp
  have hz : decRM D.N D.K ((List.replicate D.K (List.replicate (D.N * D.K) false)).getD i []) = 0 := by
    rw [List.getD_eq_getElem _ _ (by simp), List.getElem_replicate]; exact decRM_replicate _ _
  simp only [gadMatWords]
  fin_cases a <;> fin_cases r
  · show decRM D.N D.K (List.getD (_ ++ _ ++ _ ++ _ : List (List Bool)) (2 * D.K * 0 + D.K * 0 + i) []) = _
    rw [if_pos rfl, show 2 * D.K * 0 + D.K * 0 + (i : ℕ) = i by ring, List.append_assoc,
      List.append_assoc, List.getD_append _ _ _ _ (by omega), hg _ hi]
  · show decRM D.N D.K (List.getD (_ ++ _ ++ _ ++ _ : List (List Bool)) (2 * D.K * 0 + D.K * 1 + i) []) = _
    rw [if_neg (by decide), show 2 * D.K * 0 + D.K * 1 + (i : ℕ) = D.K + i by ring,
      List.append_assoc, List.append_assoc, List.getD_append_right _ _ _ _ (by omega), lg,
      show D.K + (i : ℕ) - D.K = i by omega, List.getD_append _ _ _ _ (by omega), hz]
  · show decRM D.N D.K (List.getD (_ ++ _ ++ _ ++ _ : List (List Bool)) (2 * D.K * 1 + D.K * 0 + i) []) = _
    rw [if_neg (by decide), show 2 * D.K * 1 + D.K * 0 + (i : ℕ) = (D.K + D.K) + i by ring,
      List.getD_append _ _ _ _ (by simp only [List.length_append, lg, lz]; omega),
      List.getD_append_right _ _ _ _ (by simp only [List.length_append, lg, lz]; omega),
      List.length_append, lg, lz, show D.K + D.K + (i : ℕ) - (D.K + D.K) = i by omega, hz]
  · show decRM D.N D.K (List.getD (_ ++ _ ++ _ ++ _ : List (List Bool)) (2 * D.K * 1 + D.K * 1 + i) []) = _
    rw [if_pos rfl, show 2 * D.K * 1 + D.K * 1 + (i : ℕ) = (D.K + D.K + D.K) + i by ring,
      List.getD_append_right _ _ _ _ (by simp only [List.length_append, lg, lz]; omega),
      List.length_append, List.length_append,
      lg, lz, show D.K + D.K + D.K + (i : ℕ) - (D.K + D.K + D.K) = i by omega, hg _ hi]

/-- **The block of `α G`**: register `143` holds the words `gadMatWords` of `α` (register `142`). -/
theorem exec_gadC_words {N K : ℕ} [NeZero (2 ^ K - 1)] (hK : 0 < K)
    (w : St) (hc : Consts N K w) (hm : w 7 = List.replicate (4*K*(N*K)) false)
    (hv : w 56 = List.replicate (K*(N*K)) false) (hk : w 5 = List.replicate (K-1) false) (h142 : (w 142).length = N * K) :
    (exec N K gadC w) 143 = (gadMatWords N K (w 142)).flatten ∧
      ∀ j : Fin 200, j.val < 143 → (exec N K gadC w) j = w j := by
  obtain ⟨h1, h2⟩ := exec_gadC hK w hc hm hv hk h142
  exact ⟨by rw [h1, flatten_gadMatWords], h2⟩

def addMCall (a b dst : Fin 200) : Code := ofList [.cp 110 a, .cp 111 b, vecAddC 76 7, .cp dst 112]

theorem exec_addMCall (w : St) (hw : EC D w) (a b dst : Fin 200) (ha : b ≠ 110)
    {us vs : List (List Bool)} {U V : Matrix (Fin 2) (Col D.K) (Rg D)} (hu : RepM D us U)
    (hv : RepM D vs V) (h1 : w a = us.flatten) (h2 : w b = vs.flatten) :
    (exec D.N D.K (addMCall a b dst) w) dst = (List.zipWith (addRMW D.N D.K) us vs).flatten ∧
      RepM D (List.zipWith (addRMW D.N D.K) us vs) (U + V) ∧
      Fr dst w (exec D.N D.K (addMCall a b dst) w) := by
  set w1 := Function.update (Function.update w 110 (w a)) 111 (w b) with hw1
  have hc1 : Consts D.N D.K w1 := consts_update (consts_update hw.c 110 (by decide) _) 111
    (by decide) _
  obtain ⟨a112, af⟩ := exec_vecAddC w1 hc1 76 7 (by decide) hu.wid hv.wid (by rw [hu.len, hv.len])
    (by rw [hw1, Function.update_of_ne (by decide), Function.update_self, h1])
    (by rw [hw1, Function.update_self, h2])
    (by rw [hw1, Function.update_of_ne (by decide), Function.update_of_ne (by decide), hw.r76,
      List.length_replicate, hu.len])
    (by rw [hw1, Function.update_of_ne (by decide), Function.update_of_ne (by decide), hw.mat,
      List.length_replicate, hu.len])
  have e : exec D.N D.K (addMCall a b dst) w =
      Function.update (exec D.N D.K (vecAddC 76 7) w1) dst ((exec D.N D.K (vecAddC 76 7) w1) 112) := by
    simp only [addMCall, exec_ofList_cons, exec_ofList_nil, exec, hw1]
    rw [Function.update_of_ne ha]
  refine ⟨by rw [e, Function.update_self, a112], hu.zip_add hv, fun j hj hd => ?_⟩
  rw [e, Function.update_of_ne hd, af j (not_mem_mid rfl hj), hw1,
    Function.update_of_ne (mid_ne hj (by decide)), Function.update_of_ne (mid_ne hj (by decide))]

theorem idxM_lt (a : Fin 2) (c : Col D.K) : 2 * D.K * a.val + cidx D.K c < 4 * D.K := by
  have := cidx_lt c; have := a.isLt
  rcases (show a.val = 0 ∨ a.val = 1 by omega) with e | e <;> rw [e] <;> omega

/-- The zero matrix. -/
theorem repM_zero : RepM D (List.replicate (4 * D.K) (List.replicate (D.N * D.K) false)) 0 where
  len := List.length_replicate
  wid x hx := by rw [List.eq_of_mem_replicate hx, List.length_replicate]
  val a c := by
    rw [List.getD_eq_getElem _ _ (by simpa using idxM_lt a c), List.getElem_replicate,
      decRM_replicate]; rfl

/-- The zero vector. -/
theorem repV_zero : RepV D (List.replicate (2 * D.K) (List.replicate (D.N * D.K) false)) 0 where
  len := List.length_replicate
  wid x hx := by rw [List.eq_of_mem_replicate hx, List.length_replicate]
  val c := by
    rw [List.getD_eq_getElem _ _ (by simpa using cidx_lt c), List.getElem_replicate,
      decRM_replicate]; rfl

/-- The words of `α G`. -/
theorem repM_gad {x : List Bool} (hx : x.length = D.N * D.K) :
    RepM D (gadMatWords D.N D.K x) (decRM D.N D.K x • (setting D).G) where
  len := length_gadMatWords _ _ _
  wid _ hy := mem_gadMatWords hx hy
  val a c := by
    have := decRM_gadMatWords (D := D) hx a c
    rw [cidx, show c.1.val * D.K + c.2.val = D.K * c.1.val + c.2.val by ring, ← add_assoc]
    exact this

/-- Add one address contribution to the two LUT accumulators. -/
def accumulate : Code := ofList [gadC, matCall 120 143 171, addMCall 162 171 162,
  ginvCall 121 143 172, addCall 163 172 163]

theorem accumulate_run (w : St) (ec : EC D w) (shift : w 5 = List.replicate (D.K-1) false)
    (width : (w 142).length = D.N*D.K) {A B : Matrix (Fin 2) (Col D.K) (Rg D)}
    {c d : Col D.K → Rg D} {ms vs bs ds : List (List Bool)}
    (pA : RepM D ms A) (pc : RepV D vs c) (hacA : RepM D bs B) (hacC : RepV D ds d)
    (p120 : w 120 = ms.flatten) (p121 : w 121 = vs.flatten)
    (hacA0 : w 162 = bs.flatten) (hacC0 : w 163 = ds.flatten) :
    let out := exec D.N D.K accumulate w
    let α := decRM D.N D.K (w 142)
    (∃ xs, out 162 = xs.flatten ∧ RepM D xs (fun a j => B a j + smulPK (setting D) α A a j)) ∧
    (∃ ys, out 163 = ys.flatten ∧ RepV D ys (fun j => d j + smulCT (setting D) α c j)) ∧
    (∀ k : Fin 200, (k.val < 80 ∨ k.val = 160 ∨ k.val = 161 ∨ 174 ≤ k.val) → out k = w k) := by
  intro out α
  obtain ⟨g1,_⟩ := exec_gadC_words D.K_pos w ec.c ec.mat ec.vk shift width
  let u4 := exec D.N D.K gadC w
  have u4v (k : Fin 200) (hk : k.val < 143 ∨ 154 < k.val) : u4 k = w k := by
    apply exec_not_mem
    have range : (wr gadC).all (fun a => decide (143 ≤ a.val ∧ a.val ≤ 154)) = true := rfl
    intro h
    have := List.all_eq_true.mp range _ h
    simp at this; omega
  have ec4 := ec.of_agree fun k hk => u4v k (by omega)
  have rg := repM_gad (D := D) width
  obtain ⟨sm, m171, rm, f5⟩ := exec_matCall u4 ec4 120 143 171 (by decide) pA rg
    ((u4v 120 (by decide)).trans p120) g1
  let u5 := exec D.N D.K (matCall 120 143 171) u4
  have ec5 := EC.of_fr ec4 f5 (by decide)
  have rm' : RepM D sm (smulPK (setting D) α A) :=
    rm.congr fun r j => congrFun (mul_ginv_row (S := setting D) A (α • (setting D).G) r).symm j
  obtain ⟨n162,rn,f6⟩ := exec_addMCall u5 ec5 162 171 162 (by decide) hacA rm'
    ((frs f5 (by decide)).trans ((u4v 162 (by decide)).trans hacA0)) m171
  let u6 := exec D.N D.K (addMCall 162 171 162) u5
  have ec6 := EC.of_fr ec5 f6 (by decide)
  obtain ⟨xs,m172,rc,f7⟩ := exec_ginvCall u6 ec6 121 143 172 (by decide) pc rg
    ((frs f6 (by decide)).trans ((frs f5 (by decide)).trans ((u4v 121 (by decide)).trans p121)))
    ((frs f6 (by decide)).trans ((frs f5 (by decide)).trans g1))
  let u7 := exec D.N D.K (ginvCall 121 143 172) u6
  have ec7 := EC.of_fr ec6 f7 (by decide)
  obtain ⟨n163,rn',f8⟩ := exec_addCall u7 ec7 163 172 163 (by decide) hacC rc
    ((frs f7 (by decide)).trans ((frs f6 (by decide)).trans
      ((frs f5 (by decide)).trans ((u4v 163 (by decide)).trans hacC0)))) m172
  refine ⟨⟨_,(frs f8 (by decide)).trans ((frs f7 (by decide)).trans n162),rn⟩,
    ⟨_,n163,rn'⟩,?_⟩
  intro k hk
  exact (f8 k (by omega) (by intro e; subst k; norm_num at hk)).trans
    ((f7 k (by omega) (by intro e; subst k; norm_num at hk)).trans
    ((f6 k (by omega) (by intro e; subst k; norm_num at hk)).trans
    ((f5 k (by omega) (by intro e; subst k; norm_num at hk)).trans (u4v k (by omega)))))

end AdvancedEncryption.ExpLUT.LayerFamily.Address
