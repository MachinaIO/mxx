import LatticeIR.FixedBits
import CslibFrontier.Foundations.Algebra.Negacyclic
import CslibFrontier.Computability.Machines.Turing.MultiTape.Complexity.PolyTime.Fold
import CslibFrontier.Computability.Machines.Turing.MultiTape.Complexity.PolyTime.Nat.BinaryDiv

/-!
# Shared Polynomial-Time Negacyclic Ring & LWE Arithmetic (`LatticeIR.PolyRing`)

Provides scheme-agnostic list-level modular arithmetic shared by BGV and TFHE, with both
`ComputableInPolyTime` certificates and exact algebraic correspondence to `Negacyclic (ZMod q) N`:

- `polyAddList`, `polySubList`, `polyScaleList`, `polyMulList`, `polySumList`
- `dotModList` (LWE inner product modulo `q`)
-/

namespace LatticeIR

open Cslib Turing Turing.MultiTapeTM

/-! ## 1. Definitions -/

/-- Entrywise addition modulo `q` on length-`N` coefficient lists. -/
def polyAddList (N q : ℕ) (a b : List ℕ) : List ℕ :=
  (List.range N).map fun i => (a.getD i 0 + b.getD i 0) % q

/-- Entrywise subtraction modulo `q` on length-`N` coefficient lists. -/
def polySubList (N q : ℕ) (a b : List ℕ) : List ℕ :=
  (List.range N).map fun i => (a.getD i 0 + q - b.getD i 0 % q) % q

/-- Scalar multiplication modulo `q` on length-`N` coefficient lists. -/
def polyScaleList (N q c : ℕ) (a : List ℕ) : List ℕ :=
  (List.range N).map fun i => (c * a.getD i 0) % q

/-- Single step of the negacyclic convolution fold for coefficient `k`. -/
def polyMulStep (N q k : ℕ) (a b : List ℕ) (acc j : ℕ) : ℕ :=
  let term := (a.getD (if j ≤ k then k - j else N + k - j) 0 * b.getD j 0) % q
  if j ≤ k then (acc + term) % q else (acc + q - term) % q

/-- Negacyclic polynomial multiplication in `ℤ_q[X]/(X^N + 1)` on coefficient lists. -/
def polyMulList (N q : ℕ) (a b : List ℕ) : List ℕ :=
  (List.range N).map fun k => (List.range N).foldl (polyMulStep N q k a b) 0

/-- Modular inner product `∑_{i < n} a_i · b_i (mod q)`. -/
def dotModList (n q : ℕ) (a b : List ℕ) : ℕ :=
  (List.range n).foldl (fun acc i => (acc + (a.getD i 0 * b.getD i 0) % q) % q) 0

/-- Sum of a list of length-`N` polynomials modulo `q`. -/
def polySumList (N q : ℕ) (ps : List (List ℕ)) : List ℕ :=
  ps.foldl (polyAddList N q) (List.replicate N 0)

/-! ## 2. Length and range invariants -/

@[simp] theorem length_polyAddList (N q : ℕ) (a b : List ℕ) :
    (polyAddList N q a b).length = N := by simp [polyAddList]

@[simp] theorem length_polySubList (N q : ℕ) (a b : List ℕ) :
    (polySubList N q a b).length = N := by simp [polySubList]

@[simp] theorem length_polyScaleList (N q c : ℕ) (a : List ℕ) :
    (polyScaleList N q c a).length = N := by simp [polyScaleList]

@[simp] theorem length_polyMulList (N q : ℕ) (a b : List ℕ) :
    (polyMulList N q a b).length = N := by simp [polyMulList]

theorem length_polySumList (N q : ℕ) (ps : List (List ℕ)) :
    (polySumList N q ps).length = N := by
  unfold polySumList
  suffices ∀ (acc : List ℕ), acc.length = N → (ps.foldl (polyAddList N q) acc).length = N by
    exact this (List.replicate N 0) (by simp)
  induction ps with
  | nil => intro acc h; exact h
  | cons p ps ih =>
    intro acc _
    exact ih (polyAddList N q acc p) (length_polyAddList N q acc p)

theorem mem_polyAddList_lt {N q : ℕ} (hq : 0 < q) (a b : List ℕ) {x : ℕ}
    (hx : x ∈ polyAddList N q a b) : x < q := by
  obtain ⟨_, _, rfl⟩ := List.mem_map.mp hx
  exact Nat.mod_lt _ hq

theorem mem_polySubList_lt {N q : ℕ} (hq : 0 < q) (a b : List ℕ) {x : ℕ}
    (hx : x ∈ polySubList N q a b) : x < q := by
  obtain ⟨_, _, rfl⟩ := List.mem_map.mp hx
  exact Nat.mod_lt _ hq

theorem mem_polyScaleList_lt {N q c : ℕ} (hq : 0 < q) (a : List ℕ) {x : ℕ}
    (hx : x ∈ polyScaleList N q c a) : x < q := by
  obtain ⟨_, _, rfl⟩ := List.mem_map.mp hx
  exact Nat.mod_lt _ hq

theorem polyMulStep_lt {N q k : ℕ} (hq : 0 < q) (a b : List ℕ) (acc j : ℕ) :
    polyMulStep N q k a b acc j < q := by
  unfold polyMulStep
  split_ifs <;> exact Nat.mod_lt _ hq

theorem mem_polyMulList_lt {N q : ℕ} (hq : 0 < q) (a b : List ℕ) {x : ℕ}
    (hx : x ∈ polyMulList N q a b) : x < q := by
  obtain ⟨k, _, rfl⟩ := List.mem_map.mp hx
  suffices ∀ (l : List ℕ) (acc : ℕ), acc < q → l.foldl (polyMulStep N q k a b) acc < q from
    this (List.range N) 0 hq
  intro l
  induction l with
  | nil => intro acc h; exact h
  | cons j js ih =>
    intro acc _
    exact ih _ (polyMulStep_lt hq a b acc j)

theorem mem_polySumList_lt {N q : ℕ} (hq : 0 < q) (ps : List (List ℕ)) {x : ℕ}
    (hx : x ∈ polySumList N q ps) : x < q := by
  unfold polySumList at hx
  suffices h : ∀ (acc : List ℕ), (∀ y ∈ acc, y < q) → ∀ y ∈ ps.foldl (polyAddList N q) acc, y < q from
    h (List.replicate N 0) (fun y hy => by rw [List.mem_replicate] at hy; omega) x hx
  clear hx x
  induction ps with
  | nil => intro acc h y hy; exact h y hy
  | cons p ps ih =>
    intro acc _
    exact ih (polyAddList N q acc p) (fun y hy => mem_polyAddList_lt hq acc p hy)

theorem dotModList_lt {n q : ℕ} (hq : 0 < q) (a b : List ℕ) : dotModList n q a b < q := by
  unfold dotModList
  suffices ∀ (l : List ℕ) (acc : ℕ), acc < q →
      l.foldl (fun acc i => (acc + (a.getD i 0 * b.getD i 0) % q) % q) acc < q from
    this (List.range n) 0 hq
  intro l
  induction l with
  | nil => intro acc h; exact h
  | cons i is ih =>
    intro acc _
    exact ih _ (Nat.mod_lt _ hq)

/-! ## 3. Exact algebraic correspondence with `Negacyclic (ZMod q) N` -/

/-- Interpret a coefficient list as an element of `Negacyclic (ZMod q) N`. -/
def polyOfList (N q : ℕ) [NeZero q] (xs : List ℕ) : Negacyclic (ZMod q) N :=
  Negacyclic.ofCoeffs fun i => (xs.getD i.val 0 : ZMod q)

/-- Extract the canonical `[0, q)` coefficient list of a polynomial. -/
def listOfPoly {N q : ℕ} [NeZero q] (p : Negacyclic (ZMod q) N) : List ℕ :=
  List.ofFn fun i : Fin N => (p.coeffs i).val

@[simp] theorem length_listOfPoly {N q : ℕ} [NeZero q] (p : Negacyclic (ZMod q) N) :
    (listOfPoly p).length = N := by simp [listOfPoly]

theorem getD_listOfPoly {N q : ℕ} [NeZero q] (p : Negacyclic (ZMod q) N) (i : Fin N) :
    (listOfPoly p).getD i.val 0 = (p.coeffs i).val := by
  simp [listOfPoly]

theorem mem_listOfPoly_lt {N q : ℕ} [NeZero q] (p : Negacyclic (ZMod q) N) {x : ℕ}
    (hx : x ∈ listOfPoly p) : x < q := by
  obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hx
  exact (p.coeffs i).val_lt

@[simp] theorem polyOfList_listOfPoly {N q : ℕ} [NeZero q] (p : Negacyclic (ZMod q) N) :
    polyOfList N q (listOfPoly p) = p := by
  ext i
  simp [polyOfList, listOfPoly]

theorem listOfPoly_polyOfList {N q : ℕ} [NeZero q] (xs : List ℕ)
    (hlen : xs.length = N) (hlt : ∀ x ∈ xs, x < q) :
    listOfPoly (polyOfList N q xs) = xs := by
  apply List.ext_getElem (by simp [hlen])
  intro i h1 h2
  simp only [listOfPoly, polyOfList, List.getElem_ofFn, Negacyclic.coeffs_ofCoeffs,
    List.getD_eq_getElem _ _ h2, ZMod.val_natCast]
  exact Nat.mod_eq_of_lt (hlt xs[i] (List.getElem_mem h2))

theorem polyOfList_polyAddList {N q : ℕ} [NeZero q] (a b : List ℕ) :
    polyOfList N q (polyAddList N q a b) = polyOfList N q a + polyOfList N q b := by
  ext i
  simp only [polyOfList, polyAddList, Negacyclic.coeffs_add, Negacyclic.coeffs_ofCoeffs]
  have hi : i.val < ((List.range N).map fun i => (a.getD i 0 + b.getD i 0) % q).length := by
    simp [i.isLt]
  rw [List.getD_eq_getElem _ _ hi]
  simp [ZMod.natCast_mod]

theorem polyOfList_polySubList {N q : ℕ} [NeZero q] (a b : List ℕ) :
    polyOfList N q (polySubList N q a b) = polyOfList N q a - polyOfList N q b := by
  ext i
  simp only [polyOfList, polySubList, Negacyclic.coeffs_sub, Negacyclic.coeffs_ofCoeffs]
  have hi : i.val < ((List.range N).map fun i => (a.getD i 0 + q - b.getD i 0 % q) % q).length := by
    simp [i.isLt]
  rw [List.getD_eq_getElem _ _ hi]
  simp only [List.getElem_map, List.getElem_range, ZMod.natCast_mod]
  have hle : b.getD i.val 0 % q ≤ a.getD i.val 0 + q := by
    have := Nat.mod_lt (b.getD i.val 0) (NeZero.pos q); omega
  rw [Nat.cast_sub hle, Nat.cast_add, ZMod.natCast_self, add_zero, ZMod.natCast_mod]
  rfl

theorem polyOfList_polyScaleList {N q : ℕ} [NeZero q] (c : ℕ) (a : List ℕ) :
    polyOfList N q (polyScaleList N q c a) = ((c : ZMod q) • polyOfList N q a) := by
  ext i
  simp only [polyOfList, polyScaleList, Negacyclic.coeffs_smul, Pi.smul_apply, smul_eq_mul,
    Negacyclic.coeffs_ofCoeffs]
  have hi : i.val < ((List.range N).map fun i => (c * a.getD i 0) % q).length := by
    simp [i.isLt]
  rw [List.getD_eq_getElem _ _ hi]
  simp [ZMod.natCast_mod]

private theorem foldl_polyMulStep_cast {N q : ℕ} [NeZero q] (k : ℕ) (a b : List ℕ) :
    ∀ (m : ℕ) (_hm : m ≤ N) (acc : ℕ),
      (((List.range m).foldl (polyMulStep N q k a b) acc : ℕ) : ZMod q) =
        (acc : ZMod q) +
          (Finset.range m).sum fun j =>
            if j ≤ k then (a.getD (k - j) 0 : ZMod q) * (b.getD j 0 : ZMod q)
            else -((a.getD (N + k - j) 0 : ZMod q) * (b.getD j 0 : ZMod q)) := by
  intro m
  induction m with
  | zero => intro _ acc; simp
  | succ m ih =>
    intro hm acc
    rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil,
      Finset.sum_range_succ]
    have hstep : ((polyMulStep N q k a b ((List.range m).foldl (polyMulStep N q k a b) acc) m : ℕ) : ZMod q) =
        (((List.range m).foldl (polyMulStep N q k a b) acc : ℕ) : ZMod q) +
          (if m ≤ k then (a.getD (k - m) 0 : ZMod q) * (b.getD m 0 : ZMod q)
           else -((a.getD (N + k - m) 0 : ZMod q) * (b.getD m 0 : ZMod q))) := by
      set prev := (List.range m).foldl (polyMulStep N q k a b) acc
      unfold polyMulStep
      split_ifs with hmk
      · simp [ZMod.natCast_mod, Nat.cast_add, Nat.cast_mul]
      · simp only [ZMod.natCast_mod]
        have hlt : (a.getD (N + k - m) 0 * b.getD m 0) % q ≤ prev + q := by
          have := Nat.mod_lt (a.getD (N + k - m) 0 * b.getD m 0) (NeZero.pos q); omega
        rw [Nat.cast_sub hlt, Nat.cast_add, ZMod.natCast_self, add_zero, ZMod.natCast_mod,
          Nat.cast_mul, sub_eq_add_neg]
    rw [hstep, ih (by omega) acc, add_assoc]

theorem polyOfList_polyMulList {N q : ℕ} [NeZero q] (a b : List ℕ) :
    polyOfList N q (polyMulList N q a b) = polyOfList N q a * polyOfList N q b := by
  ext k
  simp only [polyOfList, polyMulList, Negacyclic.coeffs_mul, Cslib.negacyclicMul,
    Matrix.mulVec, dotProduct, Negacyclic.coeffs_ofCoeffs]
  have hk : k.val < ((List.range N).map fun k => (List.range N).foldl (polyMulStep N q k a b) 0).length := by
    simp [k.isLt]
  rw [List.getD_eq_getElem _ _ hk]
  simp only [List.getElem_map, List.getElem_range]
  rw [foldl_polyMulStep_cast k.val a b N le_rfl 0, Nat.cast_zero, zero_add]
  rw [← Fin.sum_univ_eq_sum_range]
  refine Finset.sum_congr rfl fun j _ => ?_
  simp only [Cslib.rotMatrix, Matrix.of_apply]
  split_ifs <;> ring

theorem polyOfList_polySumList {N q : ℕ} [NeZero q] (ps : List (List ℕ)) :
    polyOfList N q (polySumList N q ps) = (ps.map (polyOfList N q)).sum := by
  unfold polySumList
  suffices ∀ (acc : List ℕ),
      polyOfList N q (ps.foldl (polyAddList N q) acc) =
        polyOfList N q acc + (ps.map (polyOfList N q)).sum by
    rw [this (List.replicate N 0)]
    have hz : polyOfList N q (List.replicate N 0) = 0 := by
      ext i; simp [polyOfList]
    rw [hz, zero_add]
  induction ps with
  | nil => intro acc; simp
  | cons p ps ih =>
    intro acc
    simp only [List.foldl_cons, List.map_cons, List.sum_cons]
    rw [ih (polyAddList N q acc p), polyOfList_polyAddList, add_assoc]

theorem dotModList_cast {n q : ℕ} [NeZero q] (a b : List ℕ) :
    ((dotModList n q a b : ℕ) : ZMod q) =
      Finset.univ.sum fun i : Fin n => (a.getD i.val 0 : ZMod q) * (b.getD i.val 0 : ZMod q) := by
  unfold dotModList
  suffices ∀ (m : ℕ) (acc : ℕ),
      (((List.range m).foldl (fun acc i => (acc + (a.getD i 0 * b.getD i 0) % q) % q) acc : ℕ) : ZMod q) =
        (acc : ZMod q) + (Finset.range m).sum fun i => (a.getD i 0 : ZMod q) * (b.getD i 0 : ZMod q) by
    rw [this n 0, Nat.cast_zero, zero_add, ← Fin.sum_univ_eq_sum_range]
  intro m
  induction m with
  | zero => intro acc; simp
  | succ m ih =>
    intro acc
    rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil,
      Finset.sum_range_succ, ZMod.natCast_mod, Nat.cast_add, ZMod.natCast_mod, Nat.cast_mul,
      ih acc, add_assoc]

/-! ## 4. Polynomial-time certificates -/

private theorem length_encNat_le_of_lt {x q : ℕ} (hx : x < q) :
    (encNat x).length ≤ (encNat q).length := by
  change x.bits.length ≤ q.bits.length
  rw [Nat.size_eq_bits_len, Nat.size_eq_bits_len]
  exact Nat.size_le_size (le_of_lt hx)

private theorem binMod {α : Type} {enc : α ↪ List Bool} {l r : α → ℕ}
    (hl : ComputableInPolyTime l enc encNat) (hr : ComputableInPolyTime r enc encNat) :
    ComputableInPolyTime (fun x => l x % r x) enc encNat :=
  .of_tidy (ComputableTidilyInPolyTime.binary_mod' hl.tidy hr.tidy)

@[fun_prop] theorem computableInPolyTime_polyAddList {α : Type} {enc : α ↪ List Bool}
    {N q : α → ℕ} {a b : α → List ℕ}
    (hN : ComputableInPolyTime N enc encUnary)
    (hq : ComputableInPolyTime q enc encNat)
    (ha : ComputableInPolyTime a enc (encList encNat))
    (hb : ComputableInPolyTime b enc (encList encNat)) :
    ComputableInPolyTime (fun x => polyAddList (N x) (q x) (a x) (b x)) enc (encList encNat) := by
  unfold polyAddList
  have hrange : ComputableInPolyTime (fun x => List.range (N x)) enc (encList encUnary) := by fun_prop
  refine ComputableInPolyTime.mapWithInput hrange ?_
  have h1 : ComputableInPolyTime (fun p : α × ℕ => (a p.1).getD p.2 0) (encPair enc encUnary) encNat := by
    fun_prop
  have h2 : ComputableInPolyTime (fun p : α × ℕ => (b p.1).getD p.2 0) (encPair enc encUnary) encNat := by
    fun_prop
  have hq' : ComputableInPolyTime (fun p : α × ℕ => q p.1) (encPair enc encUnary) encNat := by fun_prop
  exact binMod (ComputableInPolyTime.binary_add' h1 h2) hq'

@[fun_prop] theorem computableInPolyTime_polySubList {α : Type} {enc : α ↪ List Bool}
    {N q : α → ℕ} {a b : α → List ℕ}
    (hN : ComputableInPolyTime N enc encUnary)
    (hq : ComputableInPolyTime q enc encNat)
    (ha : ComputableInPolyTime a enc (encList encNat))
    (hb : ComputableInPolyTime b enc (encList encNat)) :
    ComputableInPolyTime (fun x => polySubList (N x) (q x) (a x) (b x)) enc (encList encNat) := by
  unfold polySubList
  have hrange : ComputableInPolyTime (fun x => List.range (N x)) enc (encList encUnary) := by fun_prop
  refine ComputableInPolyTime.mapWithInput hrange ?_
  have h1 : ComputableInPolyTime (fun p : α × ℕ => (a p.1).getD p.2 0) (encPair enc encUnary) encNat := by
    fun_prop
  have h2 : ComputableInPolyTime (fun p : α × ℕ => (b p.1).getD p.2 0) (encPair enc encUnary) encNat := by
    fun_prop
  have hq' : ComputableInPolyTime (fun p : α × ℕ => q p.1) (encPair enc encUnary) encNat := by fun_prop
  have hadd := ComputableInPolyTime.binary_add' h1 hq'
  have hbm := binMod h2 hq'
  have hsub := ComputableInPolyTime.binary_sub' hadd hbm
  exact binMod hsub hq'

@[fun_prop] theorem computableInPolyTime_polyScaleList {α : Type} {enc : α ↪ List Bool}
    {N q c : α → ℕ} {a : α → List ℕ}
    (hN : ComputableInPolyTime N enc encUnary)
    (hq : ComputableInPolyTime q enc encNat)
    (hc : ComputableInPolyTime c enc encNat)
    (ha : ComputableInPolyTime a enc (encList encNat)) :
    ComputableInPolyTime (fun x => polyScaleList (N x) (q x) (c x) (a x)) enc (encList encNat) := by
  unfold polyScaleList
  have hrange : ComputableInPolyTime (fun x => List.range (N x)) enc (encList encUnary) := by fun_prop
  refine ComputableInPolyTime.mapWithInput hrange ?_
  have h1 : ComputableInPolyTime (fun p : α × ℕ => (a p.1).getD p.2 0) (encPair enc encUnary) encNat := by
    fun_prop
  have hc' : ComputableInPolyTime (fun p : α × ℕ => c p.1) (encPair enc encUnary) encNat := by fun_prop
  have hq' : ComputableInPolyTime (fun p : α × ℕ => q p.1) (encPair enc encUnary) encNat := by fun_prop
  exact binMod (ComputableInPolyTime.binary_mul' hc' h1) hq'

private theorem computableInPolyTime_polyMulCoeff {α : Type} {enc : α ↪ List Bool}
    {N q : α → ℕ} {a b : α → List ℕ}
    (hN : ComputableInPolyTime N enc encUnary)
    (hq : ComputableInPolyTime q enc encNat)
    (hq_pos : ∀ x, 0 < q x)
    (ha : ComputableInPolyTime a enc (encList encNat))
    (hb : ComputableInPolyTime b enc (encList encNat)) :
    ComputableInPolyTime (fun p : α × ℕ => (List.range (N p.1)).foldl (polyMulStep (N p.1) (q p.1) p.2 (a p.1) (b p.1)) 0)
      (encPair enc encUnary) encNat := by
  let encIn := encPair enc encUnary
  have hlist : ComputableInPolyTime (fun p : α × ℕ => List.range (N p.1)) encIn (encList encUnary) := by
    fun_prop
  have hinit : ComputableInPolyTime (fun _ : α × ℕ => (0 : ℕ)) encIn encNat :=
    ComputableInPolyTime.const 0
  have hstep : ComputableInPolyTime
      (fun r : ((α × ℕ) × ℕ) × ℕ => polyMulStep (N r.1.1.1) (q r.1.1.1) r.1.1.2 (a r.1.1.1) (b r.1.1.1) r.1.2 r.2)
      (encFoldStep encIn encNat encUnary) encNat := by
    unfold polyMulStep
    have hNx : ComputableInPolyTime (fun r : ((α × ℕ) × ℕ) × ℕ => N r.1.1.1)
        (encFoldStep encIn encNat encUnary) encUnary := by fun_prop
    have hqx : ComputableInPolyTime (fun r : ((α × ℕ) × ℕ) × ℕ => q r.1.1.1)
        (encFoldStep encIn encNat encUnary) encNat := by fun_prop
    have hkx : ComputableInPolyTime (fun r : ((α × ℕ) × ℕ) × ℕ => r.1.1.2)
        (encFoldStep encIn encNat encUnary) encUnary := by fun_prop
    have hax : ComputableInPolyTime (fun r : ((α × ℕ) × ℕ) × ℕ => a r.1.1.1)
        (encFoldStep encIn encNat encUnary) (encList encNat) := by fun_prop
    have hbx : ComputableInPolyTime (fun r : ((α × ℕ) × ℕ) × ℕ => b r.1.1.1)
        (encFoldStep encIn encNat encUnary) (encList encNat) := by fun_prop
    have hacc : ComputableInPolyTime (fun r : ((α × ℕ) × ℕ) × ℕ => r.1.2)
        (encFoldStep encIn encNat encUnary) encNat := by fun_prop
    have hjx : ComputableInPolyTime (fun r : ((α × ℕ) × ℕ) × ℕ => r.2)
        (encFoldStep encIn encNat encUnary) encUnary := by fun_prop
    have hle : ComputableInPolyTime (fun r : ((α × ℕ) × ℕ) × ℕ => decide (r.2 ≤ r.1.1.2))
        (encFoldStep encIn encNat encUnary) encBool := by fun_prop
    have hidx : ComputableInPolyTime
        (fun r : ((α × ℕ) × ℕ) × ℕ => if r.2 ≤ r.1.1.2 then r.1.1.2 - r.2 else N r.1.1.1 + r.1.1.2 - r.2)
        (encFoldStep encIn encNat encUnary) encUnary := by
      have h1 : ComputableInPolyTime (fun r : ((α × ℕ) × ℕ) × ℕ => r.1.1.2 - r.2)
          (encFoldStep encIn encNat encUnary) encUnary := by fun_prop
      have h2 : ComputableInPolyTime (fun r : ((α × ℕ) × ℕ) × ℕ => N r.1.1.1 + r.1.1.2 - r.2)
          (encFoldStep encIn encNat encUnary) encUnary := by fun_prop
      simpa only [decide_eq_true_eq] using ComputableInPolyTime.ite' hle h1 h2
    have hterm : ComputableInPolyTime
        (fun r : ((α × ℕ) × ℕ) × ℕ =>
          ((a r.1.1.1).getD (if r.2 ≤ r.1.1.2 then r.1.1.2 - r.2 else N r.1.1.1 + r.1.1.2 - r.2) 0 *
            (b r.1.1.1).getD r.2 0) % q r.1.1.1)
        (encFoldStep encIn encNat encUnary) encNat := by
      have hae : ComputableInPolyTime
          (fun r : ((α × ℕ) × ℕ) × ℕ =>
            (a r.1.1.1).getD (if r.2 ≤ r.1.1.2 then r.1.1.2 - r.2 else N r.1.1.1 + r.1.1.2 - r.2) 0)
          (encFoldStep encIn encNat encUnary) encNat := by fun_prop
      have hbe : ComputableInPolyTime (fun r : ((α × ℕ) × ℕ) × ℕ => (b r.1.1.1).getD r.2 0)
          (encFoldStep encIn encNat encUnary) encNat := by fun_prop
      exact binMod (ComputableInPolyTime.binary_mul' hae hbe) hqx
    have hpos := binMod (ComputableInPolyTime.binary_add' hacc hterm) hqx
    have hneg := binMod
      (ComputableInPolyTime.binary_sub' (ComputableInPolyTime.binary_add' hacc hqx) hterm) hqx
    simpa only [decide_eq_true_eq] using ComputableInPolyTime.ite' hle hpos hneg
  have hsize : PolyBounded (fun p : α × ℕ => (encIn p).length) (fun p => (encNat (q p.1)).length) :=
    (hq.comp (ComputableInPolyTime.fst enc encUnary)).tidy.polyBounded_length
  exact (ComputableTidilyInPolyTime.foldlWith_spec
    ComputableTidilyInPolyTime.id' hlist.tidy hinit.tidy hstep.tidy
    (fun p _ acc => acc < q p.1)
    (fun p => hq_pos p.1)
    (fun p _ _ j _ _ => polyMulStep_lt (hq_pos p.1) (a p.1) (b p.1) _ j)
    hsize
    (fun _ _ _ _ hacc => length_encNat_le_of_lt hacc)).1.computableInPolyTime

theorem computableInPolyTime_polyMulList {α : Type} {enc : α ↪ List Bool}
    {N q : α → ℕ} {a b : α → List ℕ}
    (hN : ComputableInPolyTime N enc encUnary)
    (hq : ComputableInPolyTime q enc encNat)
    (hq_pos : ∀ x, 0 < q x)
    (ha : ComputableInPolyTime a enc (encList encNat))
    (hb : ComputableInPolyTime b enc (encList encNat)) :
    ComputableInPolyTime (fun x => polyMulList (N x) (q x) (a x) (b x)) enc (encList encNat) := by
  unfold polyMulList
  have hrange : ComputableInPolyTime (fun x => List.range (N x)) enc (encList encUnary) := by fun_prop
  exact ComputableInPolyTime.mapWithInput hrange
    (computableInPolyTime_polyMulCoeff hN hq hq_pos ha hb)

theorem computableInPolyTime_dotModList {α : Type} {enc : α ↪ List Bool}
    {n q : α → ℕ} {a b : α → List ℕ}
    (hn : ComputableInPolyTime n enc encUnary)
    (hq : ComputableInPolyTime q enc encNat)
    (hq_pos : ∀ x, 0 < q x)
    (ha : ComputableInPolyTime a enc (encList encNat))
    (hb : ComputableInPolyTime b enc (encList encNat)) :
    ComputableInPolyTime (fun x => dotModList (n x) (q x) (a x) (b x)) enc encNat := by
  unfold dotModList
  have hlist : ComputableInPolyTime (fun x => List.range (n x)) enc (encList encUnary) := by fun_prop
  have hinit : ComputableInPolyTime (fun _ : α => (0 : ℕ)) enc encNat :=
    ComputableInPolyTime.const 0
  have hstep : ComputableInPolyTime
      (fun r : (α × ℕ) × ℕ => (r.1.2 + ((a r.1.1).getD r.2 0 * (b r.1.1).getD r.2 0) % q r.1.1) % q r.1.1)
      (encFoldStep enc encNat encUnary) encNat := by
    have hqx : ComputableInPolyTime (fun r : (α × ℕ) × ℕ => q r.1.1)
        (encFoldStep enc encNat encUnary) encNat := by fun_prop
    have hacc : ComputableInPolyTime (fun r : (α × ℕ) × ℕ => r.1.2)
        (encFoldStep enc encNat encUnary) encNat := by fun_prop
    have hae : ComputableInPolyTime (fun r : (α × ℕ) × ℕ => (a r.1.1).getD r.2 0)
        (encFoldStep enc encNat encUnary) encNat := by fun_prop
    have hbe : ComputableInPolyTime (fun r : (α × ℕ) × ℕ => (b r.1.1).getD r.2 0)
        (encFoldStep enc encNat encUnary) encNat := by fun_prop
    have hprod := binMod (ComputableInPolyTime.binary_mul' hae hbe) hqx
    exact binMod (ComputableInPolyTime.binary_add' hacc hprod) hqx
  have hsize : PolyBounded (fun x => (enc x).length) (fun x => (encNat (q x)).length) :=
    hq.tidy.polyBounded_length
  exact (ComputableTidilyInPolyTime.foldlWith_spec
    ComputableTidilyInPolyTime.id' hlist.tidy hinit.tidy hstep.tidy
    (fun x _ acc => acc < q x)
    (fun x => hq_pos x)
    (fun x _ _ _ _ _ => Nat.mod_lt _ (hq_pos x))
    hsize
    (fun _ _ _ _ hacc => length_encNat_le_of_lt hacc)).1.computableInPolyTime

private theorem length_encList_nat_le {xs : List ℕ} {N q : ℕ}
    (hlen : xs.length = N) (hlt : ∀ y ∈ xs, y < q) :
    (encList encNat xs).length ≤ N * (2 * (encNat q).length + 1) := by
  have hbound : ∀ (l : List ℕ), (∀ y ∈ l, y < q) →
      (encList encNat l).length ≤ l.length * (2 * (encNat q).length + 1) := by
    intro l
    induction l with
    | nil => intro _; exact Nat.zero_le _
    | cons y ys ih =>
      intro hy
      have hy0 : (encNat y).length ≤ (encNat q).length := length_encNat_le_of_lt (hy y (by simp))
      have hys := ih (fun z hz => hy z (by simp [hz]))
      have hframe : (frame (encNat y)).length = 2 * (encNat y).length + 1 := by
        simp [frame]; omega
      have hstep : (encList encNat (y :: ys)).length =
          (frame (encNat y)).length + (encList encNat ys).length := by
        show (frame (encNat y) ++ encList encNat ys).length = _
        exact List.length_append
      simp only [List.length_cons]
      have : (ys.length + 1) * (2 * (encNat q).length + 1) =
          (2 * (encNat q).length + 1) + ys.length * (2 * (encNat q).length + 1) := by ring
      omega
  simpa [hlen] using hbound xs hlt

theorem computableInPolyTime_polySumList {α : Type} {enc : α ↪ List Bool}
    {N q : α → ℕ} {ps : α → List (List ℕ)}
    (hN : ComputableInPolyTime N enc encUnary)
    (hq : ComputableInPolyTime q enc encNat)
    (hq_pos : ∀ x, 0 < q x)
    (hps : ComputableInPolyTime ps enc (encList (encList encNat))) :
    ComputableInPolyTime (fun x => polySumList (N x) (q x) (ps x)) enc (encList encNat) := by
  unfold polySumList
  have hinit : ComputableInPolyTime (fun x => List.replicate (N x) 0) enc (encList encNat) := by
    fun_prop
  have hstep : ComputableInPolyTime
      (fun r : (α × List ℕ) × List ℕ => polyAddList (N r.1.1) (q r.1.1) r.1.2 r.2)
      (encFoldStep enc (encList encNat) (encList encNat)) (encList encNat) := by
    have hNx : ComputableInPolyTime (fun r : (α × List ℕ) × List ℕ => N r.1.1)
        (encFoldStep enc (encList encNat) (encList encNat)) encUnary := by fun_prop
    have hqx : ComputableInPolyTime (fun r : (α × List ℕ) × List ℕ => q r.1.1)
        (encFoldStep enc (encList encNat) (encList encNat)) encNat := by fun_prop
    have hacc : ComputableInPolyTime (fun r : (α × List ℕ) × List ℕ => r.1.2)
        (encFoldStep enc (encList encNat) (encList encNat)) (encList encNat) := by fun_prop
    have hpx : ComputableInPolyTime (fun r : (α × List ℕ) × List ℕ => r.2)
        (encFoldStep enc (encList encNat) (encList encNat)) (encList encNat) := by fun_prop
    exact computableInPolyTime_polyAddList hNx hqx hacc hpx
  have hNpoly : PolyBounded (fun x => (enc x).length) N := by
    have hlen : (fun a => (encUnary (N a)).length) = N := by
      funext a; change (List.replicate (N a) true).length = N a; simp
    rw [← hlen]
    exact hN.tidy.polyBounded_length
  have hqpoly : PolyBounded (fun x => (enc x).length) (fun x => (encNat (q x)).length) :=
    hq.tidy.polyBounded_length
  have hsize : PolyBounded (fun x => (enc x).length)
      (fun x => N x * (2 * (encNat (q x)).length + 1)) :=
    hNpoly.mul (((PolyBounded.const 2).mul hqpoly).add (PolyBounded.const 1))
  exact (ComputableTidilyInPolyTime.foldlWith_spec
    ComputableTidilyInPolyTime.id' hps.tidy hinit.tidy hstep.tidy
    (fun x _ acc => acc.length = N x ∧ ∀ y ∈ acc, y < q x)
    (fun x => ⟨by simp, fun y hy => by rw [List.mem_replicate] at hy; exact hy.2 ▸ hq_pos x⟩)
    (fun x _ _ p _ _ => ⟨length_polyAddList _ _ _ _, fun y hy => mem_polyAddList_lt (hq_pos x) _ _ hy⟩)
    hsize
    (fun _ _ _ _ hacc => length_encList_nat_le hacc.1 hacc.2)).1.computableInPolyTime

end LatticeIR
