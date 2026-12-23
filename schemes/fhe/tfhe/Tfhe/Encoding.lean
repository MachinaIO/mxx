import LatticeIR.PolyRing
import Tfhe.Algebra

/-!
# TFHE Key and Ciphertext Encodings (`Tfhe.Encoding`)

Defines the concrete `SK`, `Evk`, and `CT` types for `Tfhe.TfheFHE` with injective
fixed-width binary `HasBits` encodings, plus polynomial-time list-level operations for TFHE
parameters, LWE inner products, modulus switching, binary gadget decomposition, monomial
rotation, constant-term sample extraction, and threshold sign decoding.
-/

namespace Tfhe

open FHE SigabaNeo SigabaNeo.DSL LatticeIR Cslib Turing Turing.MultiTapeTM

/-! ## 1. Concrete TFHE key and ciphertext types -/

/-- TFHE public key: `tfhePkRows κ` fresh LWE encryptions of `0` under `sk`,
`(pkA_r, pkB_r) ∈ ℤ_Q^n × ℤ_Q` with `pkB_r = ⟨pkA_r, s⟩ + e_r`. -/
structure TfhePK (κ : ℕ) where
  a : Fin (tfhePkRows κ) → Fin (tfheN κ) → ZMod (tfheQ κ)
  b : Fin (tfhePkRows κ) → ZMod (tfheQ κ)
  deriving DecidableEq

/-- TFHE secret key: binary LWE secret `s ∈ {0, 1}^n`. -/
structure TfheSK (κ : ℕ) where
  s : Fin (tfheN κ) → Bool
  deriving DecidableEq

/-- TFHE evaluation key `(BK, KSK)`:
- `bkA, bkB`: `bkRows = n · 2 · W` RLWE ciphertexts over `R_Q` forming `RGSW_S(s_i)`
  (row `i · 2W + side · W + k`),
- `kskA, kskB`: `N · W` LWE ciphertexts over `ℤ_q^n × ℤ_q` encrypting `2^k · S_j`
  (row `j · W + k`). -/
structure TfheEvk (κ : ℕ) where
  bkA  : Fin (tfheN κ * (2 * tfheW κ)) → Negacyclic (ZMod (tfheQ κ)) (tfheRingN κ)
  bkB  : Fin (tfheN κ * (2 * tfheW κ)) → Negacyclic (ZMod (tfheQ κ)) (tfheRingN κ)
  kskA : Fin (tfheRingN κ * tfheW κ) → Fin (tfheN κ) → ZMod (tfheQ κ)
  kskB : Fin (tfheRingN κ * tfheW κ) → ZMod (tfheQ κ)
  deriving DecidableEq

/-- TFHE LWE ciphertext `(a, b) ∈ ℤ_q^n × ℤ_q`. -/
structure TfheCT (κ : ℕ) where
  a : Fin (tfheN κ) → ZMod (tfheQ κ)
  b : ZMod (tfheQ κ)
  deriving DecidableEq

/-! ## 2. Injective fixed-width `HasBits` instances -/

private theorem neZero_pow2 (k : ℕ) : NeZero (2 ^ k) := ⟨by positivity⟩
local instance (κ : ℕ) : NeZero (tfheQ κ) := neZero_pow2 (tfheW κ)

private theorem listOfPoly_injective {N q : ℕ} [NeZero q] {p r : Negacyclic (ZMod q) N}
    (h : listOfPoly p = listOfPoly r) : p = r := by
  have := congrArg (polyOfList N q) h
  simpa using this

private theorem length_flatMap_poly {m N q : ℕ} [NeZero q]
    (f : Fin m → Negacyclic (ZMod q) N) :
    ((List.finRange m).flatMap fun j => listOfPoly (f j)).length = m * N := by
  rw [List.length_flatMap]
  have hmap : ((List.finRange m).map fun j => (listOfPoly (f j)).length) = List.replicate m N := by
    apply List.ext_getElem (by simp)
    intro i h1 _; simp
  rw [hmap, List.sum_replicate, smul_eq_mul]

private theorem flatMap_listOfPoly_inj {m N q : ℕ} [NeZero q]
    {f g : Fin m → Negacyclic (ZMod q) N}
    (h : ((List.finRange m).flatMap fun j => listOfPoly (f j)) =
         ((List.finRange m).flatMap fun j => listOfPoly (g j))) : f = g := by
  funext j
  apply listOfPoly_injective
  have h1 : ∀ (F : Fin m → Negacyclic (ZMod q) N),
      (((List.finRange m).flatMap fun k => listOfPoly (F k)).drop (j.val * N)).take N = listOfPoly (F j) := by
    intro F
    have hsplit : ∀ (l : List (Fin m)) (idx : ℕ) (hidx : idx < l.length),
        ((l.flatMap fun k => listOfPoly (F k)).drop (idx * N)).take N = listOfPoly (F l[idx]) := by
      intro l
      induction l with
      | nil => intro _ hidx; simp at hidx
      | cons a as ih =>
        intro idx hidx
        cases idx with
        | zero =>
          simp only [List.flatMap_cons, Nat.zero_mul, List.drop_zero, List.getElem_cons_zero]
          exact List.take_left' (length_listOfPoly (F a))
        | succ idx =>
          simp only [List.flatMap_cons, Nat.succ_mul, Nat.add_comm (idx * N) N, List.getElem_cons_succ]
          rw [← List.drop_drop, List.drop_left' (length_listOfPoly (F a))]
          exact ih idx (by simpa using hidx)
    have hj : j.val < (List.finRange m).length := by simp [j.isLt]
    simpa [List.getElem_finRange] using hsplit (List.finRange m) j.val hj
  rw [← h1 f, ← h1 g, h]

private theorem length_flatMap_vec {m n q : ℕ} [NeZero q]
    (f : Fin m → Fin n → ZMod q) :
    ((List.finRange m).flatMap fun r => List.ofFn fun c => (f r c).val).length = m * n := by
  rw [List.length_flatMap]
  have hmap : ((List.finRange m).map fun r => (List.ofFn fun c => (f r c).val).length) =
      List.replicate m n := by
    apply List.ext_getElem (by simp)
    intro i h1 _; simp
  rw [hmap, List.sum_replicate, smul_eq_mul]

private theorem flatMap_vec_inj {m n q : ℕ} [NeZero q]
    {f g : Fin m → Fin n → ZMod q}
    (h : ((List.finRange m).flatMap fun r => List.ofFn fun c => (f r c).val) =
         ((List.finRange m).flatMap fun r => List.ofFn fun c => (g r c).val)) : f = g := by
  funext r
  have h1 : ∀ (F : Fin m → Fin n → ZMod q),
      (((List.finRange m).flatMap fun k => List.ofFn fun c => (F k c).val).drop (r.val * n)).take n =
        List.ofFn fun c => (F r c).val := by
    intro F
    have hsplit : ∀ (l : List (Fin m)) (idx : ℕ) (hidx : idx < l.length),
        ((l.flatMap fun k => List.ofFn fun c => (F k c).val).drop (idx * n)).take n =
          List.ofFn fun c => (F l[idx] c).val := by
      intro l
      induction l with
      | nil => intro _ hidx; simp at hidx
      | cons a as ih =>
        intro idx hidx
        cases idx with
        | zero =>
          simp only [List.flatMap_cons, Nat.zero_mul, List.drop_zero, List.getElem_cons_zero]
          exact List.take_left' (by simp)
        | succ idx =>
          simp only [List.flatMap_cons, Nat.succ_mul, Nat.add_comm (idx * n) n, List.getElem_cons_succ]
          rw [← List.drop_drop, List.drop_left' (by simp)]
          exact ih idx (by simpa using hidx)
    have hr : r.val < (List.finRange m).length := by simp [r.isLt]
    simpa [List.getElem_finRange] using hsplit (List.finRange m) r.val hr
  have hrow : (List.ofFn fun c => (f r c).val) = (List.ofFn fun c => (g r c).val) := by
    rw [← h1 f, ← h1 g, h]
  funext c
  exact ZMod.val_injective q (congrFun (List.ofFn_injective hrow) c)

/-- Flattened natural-number coefficient stream for `TfhePK`. -/
def pkCoeffs {κ : ℕ} (pk : TfhePK κ) : List ℕ :=
  ((List.finRange (tfhePkRows κ)).flatMap fun r => List.ofFn fun c => (pk.a r c).val) ++
  List.ofFn fun r => (pk.b r).val

theorem pkCoeffs_length {κ : ℕ} (pk : TfhePK κ) :
    (pkCoeffs pk).length = tfhePkRows κ * (tfheN κ + 1) := by
  simp only [pkCoeffs, List.length_append, length_flatMap_vec, List.length_ofFn]
  ring

theorem pkCoeffs_lt {κ : ℕ} (pk : TfhePK κ) {x : ℕ} (hx : x ∈ pkCoeffs pk) :
    x < 2 ^ tfheW κ := by
  simp only [pkCoeffs, List.mem_append, List.mem_flatMap, List.mem_ofFn] at hx
  rcases hx with ⟨r, _, c, rfl⟩ | ⟨r, rfl⟩
  · exact (pk.a r c).val_lt
  · exact (pk.b r).val_lt

private theorem pkCoeffs_injective {κ : ℕ} : Function.Injective (@pkCoeffs κ) := by
  intro p q hlist
  unfold pkCoeffs at hlist
  have hlen : ((List.finRange (tfhePkRows κ)).flatMap fun r => List.ofFn fun c => (p.a r c).val).length =
      ((List.finRange (tfhePkRows κ)).flatMap fun r => List.ofFn fun c => (q.a r c).val).length := by
    rw [length_flatMap_vec, length_flatMap_vec]
  have hsplit := List.append_inj hlist hlen
  cases p; cases q
  congr 1
  · exact flatMap_vec_inj hsplit.1
  · funext r; exact ZMod.val_injective (tfheQ κ) (congrFun (List.ofFn_injective hsplit.2) r)

instance {κ : ℕ} : HasBits (TfhePK κ) where
  enc :=
    ⟨fun pk => fixedNatList (tfheW κ) (pkCoeffs pk), by
      intro p q h
      have hlist := fixedNatList_injective (xs := pkCoeffs p) (ys := pkCoeffs q)
        ((pkCoeffs_length p).trans (pkCoeffs_length q).symm)
        (fun x hx => pkCoeffs_lt p hx) (fun x hx => pkCoeffs_lt q hx) h
      exact pkCoeffs_injective hlist⟩

/-- Flattened natural-number coefficient stream for `TfheEvk`. -/
def evkCoeffs {κ : ℕ} (evk : TfheEvk κ) : List ℕ :=
  ((List.finRange (tfheN κ * (2 * tfheW κ))).flatMap fun r => listOfPoly (evk.bkA r)) ++
  ((List.finRange (tfheN κ * (2 * tfheW κ))).flatMap fun r => listOfPoly (evk.bkB r)) ++
  ((List.finRange (tfheRingN κ * tfheW κ)).flatMap fun r => List.ofFn fun c => (evk.kskA r c).val) ++
  List.ofFn fun r => (evk.kskB r).val

theorem evkCoeffs_length {κ : ℕ} (evk : TfheEvk κ) :
    (evkCoeffs evk).length =
      2 * (tfheN κ * (2 * tfheW κ)) * tfheRingN κ +
      tfheRingN κ * tfheW κ * (tfheN κ + 1) := by
  simp only [evkCoeffs, List.length_append, length_flatMap_poly, length_flatMap_vec,
    List.length_ofFn]
  ring

theorem evkCoeffs_lt {κ : ℕ} (evk : TfheEvk κ) {x : ℕ} (hx : x ∈ evkCoeffs evk) :
    x < 2 ^ tfheW κ := by
  simp only [evkCoeffs, List.mem_append, List.mem_flatMap, List.mem_ofFn] at hx
  rcases hx with (((⟨r, _, hx⟩ | ⟨r, _, hx⟩) | ⟨r, _, c, rfl⟩) | ⟨r, rfl⟩)
  · exact mem_listOfPoly_lt (evk.bkA r) hx
  · exact mem_listOfPoly_lt (evk.bkB r) hx
  · exact (evk.kskA r c).val_lt
  · exact (evk.kskB r).val_lt

instance {κ : ℕ} : HasBits (TfheSK κ) where
  enc :=
    ⟨fun sk => List.ofFn sk.s, by
      intro p q h
      cases p; cases q
      congr 1; exact List.ofFn_injective h⟩

private theorem evkCoeffs_injective {κ : ℕ} : Function.Injective (@evkCoeffs κ) := by
  intro p q hlist
  unfold evkCoeffs at hlist
  have hlen1 : ((List.finRange (tfheN κ * (2 * tfheW κ))).flatMap fun r => listOfPoly (p.bkA r)).length =
      ((List.finRange (tfheN κ * (2 * tfheW κ))).flatMap fun r => listOfPoly (q.bkA r)).length := by
    rw [length_flatMap_poly, length_flatMap_poly]
  have hlen2 : ((List.finRange (tfheN κ * (2 * tfheW κ))).flatMap fun r => listOfPoly (p.bkB r)).length =
      ((List.finRange (tfheN κ * (2 * tfheW κ))).flatMap fun r => listOfPoly (q.bkB r)).length := by
    rw [length_flatMap_poly, length_flatMap_poly]
  have hlen3 : ((List.finRange (tfheRingN κ * tfheW κ)).flatMap fun r => List.ofFn fun c => (p.kskA r c).val).length =
      ((List.finRange (tfheRingN κ * tfheW κ)).flatMap fun r => List.ofFn fun c => (q.kskA r c).val).length := by
    rw [length_flatMap_vec, length_flatMap_vec]
  have h3 := List.append_inj hlist (by rw [List.length_append, List.length_append,
    List.length_append, List.length_append, hlen1, hlen2, hlen3])
  have h2 := List.append_inj h3.1 (by rw [List.length_append, List.length_append, hlen1, hlen2])
  have h1 := List.append_inj h2.1 hlen1
  cases p; cases q
  congr 1
  · exact flatMap_listOfPoly_inj h1.1
  · exact flatMap_listOfPoly_inj h1.2
  · exact flatMap_vec_inj h2.2
  · funext r; exact ZMod.val_injective (tfheQ κ) (congrFun (List.ofFn_injective h3.2) r)

instance {κ : ℕ} : HasBits (TfheEvk κ) where
  enc :=
    ⟨fun evk => fixedNatList (tfheW κ) (evkCoeffs evk), by
      intro p q h
      have hlist := fixedNatList_injective (xs := evkCoeffs p) (ys := evkCoeffs q)
        ((evkCoeffs_length p).trans (evkCoeffs_length q).symm)
        (fun x hx => evkCoeffs_lt p hx) (fun x hx => evkCoeffs_lt q hx) h
      exact evkCoeffs_injective hlist⟩

instance {κ : ℕ} : HasBits (TfheCT κ) where
  enc :=
    ⟨fun ct => fixedNatList (tfheW κ) ((List.ofFn fun i => (ct.a i).val) ++ [ct.b.val]), by
      intro p q h
      have hlist := fixedNatList_injective (by simp)
        (fun x hx => by
          rcases List.mem_append.mp hx with hx | hx
          · obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hx; exact (p.a i).val_lt
          · simp only [List.mem_singleton] at hx; subst hx; exact p.b.val_lt)
        (fun x hx => by
          rcases List.mem_append.mp hx with hx | hx
          · obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hx; exact (q.a i).val_lt
          · simp only [List.mem_singleton] at hx; subst hx; exact q.b.val_lt) h
      have hpair := List.append_inj hlist (by simp)
      cases p; cases q
      congr 1
      · funext i; exact ZMod.val_injective _ (congrFun (List.ofFn_injective hpair.1) i)
      · exact ZMod.val_injective _ (List.cons.inj hpair.2).1⟩

/-! ## 3. Polynomial-time TFHE parameter functions -/

@[fun_prop] theorem computableInPolyTime_size_succ {α : Type} {enc : α ↪ List Bool} {f : α → ℕ}
    (hf : ComputableInPolyTime f enc encUnary) :
    ComputableInPolyTime (fun x => Nat.size (f x + 1)) enc encUnary := by
  have hbin : ComputableInPolyTime (fun x => f x + 1) enc encNat :=
    (ComputableInPolyTime.of_tidy ComputableTidilyInPolyTime.unary_to_binary).comp (by fun_prop)
  exact ComputableInPolyTime.binary_size.comp hbin

@[fun_prop] theorem computableInPolyTime_tfheN {α : Type} {enc : α ↪ List Bool} {f : α → ℕ}
    (hf : ComputableInPolyTime f enc encUnary) :
    ComputableInPolyTime (fun x => tfheN (f x)) enc encUnary := by
  unfold tfheN; fun_prop

@[fun_prop] theorem computableInPolyTime_tfheEta {α : Type} {enc : α ↪ List Bool} {f : α → ℕ}
    (hf : ComputableInPolyTime f enc encUnary) :
    ComputableInPolyTime (fun x => tfheEta (f x)) enc encUnary := by
  unfold tfheEta; fun_prop

@[fun_prop] theorem computableInPolyTime_tfheRingN {α : Type} {enc : α ↪ List Bool} {f : α → ℕ}
    (hf : ComputableInPolyTime f enc encUnary) :
    ComputableInPolyTime (fun x => tfheRingN (f x)) enc encUnary := by
  unfold tfheRingN
  have harg : ComputableInPolyTime (fun x => 4 * (f x + 2)) enc encNat :=
    (ComputableInPolyTime.of_tidy ComputableTidilyInPolyTime.unary_to_binary).comp (by fun_prop)
  have hsz : ComputableInPolyTime (fun x => Nat.size (4 * (f x + 2))) enc encUnary :=
    ComputableInPolyTime.binary_size.comp harg
  have hval : ComputableInPolyTime (fun x => 2 ^ Nat.size (4 * (f x + 2))) enc encNat :=
    ComputableInPolyTime.binary_two_pow.comp hsz
  have hbd : ComputableInPolyTime (fun x => 8 * (f x + 2)) enc encUnary := by fun_prop
  exact ComputableInPolyTime.binary_to_unary_bounded hval hbd (fun x => tfheRingN_le (f x))

@[fun_prop] theorem computableInPolyTime_tfheW {α : Type} {enc : α ↪ List Bool} {f : α → ℕ}
    (hf : ComputableInPolyTime f enc encUnary) :
    ComputableInPolyTime (fun x => tfheW (f x)) enc encUnary := by
  unfold tfheW; fun_prop

@[fun_prop] theorem computableInPolyTime_tfhePkRows {α : Type} {enc : α ↪ List Bool} {f : α → ℕ}
    (hf : ComputableInPolyTime f enc encUnary) :
    ComputableInPolyTime (fun x => tfhePkRows (f x)) enc encUnary := by
  unfold tfhePkRows; fun_prop

@[fun_prop] theorem computableInPolyTime_tfheQ {α : Type} {enc : α ↪ List Bool} {f : α → ℕ}
    (hf : ComputableInPolyTime f enc encUnary) :
    ComputableInPolyTime (fun x => tfheQ (f x)) enc encNat := by
  unfold tfheQ; exact ComputableInPolyTime.binary_two_pow.comp (by fun_prop)

@[fun_prop] theorem computableInPolyTime_tfheDelta {α : Type} {enc : α ↪ List Bool} {f : α → ℕ}
    (hf : ComputableInPolyTime f enc encUnary) :
    ComputableInPolyTime (fun x => tfheDelta (f x)) enc encNat := by
  unfold tfheDelta; exact ComputableInPolyTime.binary_two_pow.comp (by fun_prop)

/-! ## 4. List-level LWE & RLWE operations for TFHE -/

/-- Inner product `∑_{i < n} a[i] · s[i] mod q` where `s` is a binary bit list. -/
def lweDotList (n q : ℕ) (a : List ℕ) (s : List Bool) : ℕ :=
  dotModList n q a (s.map fun b => if b then 1 else 0)

/-- Bit-shift modulus switching `x ↦ x / (q / (2N)) % (2N)` (exact power-of-2 shift). -/
def modSwitchNat (q ringN x : ℕ) : ℕ :=
  let step := q / (2 * ringN)
  if step = 0 then 0 else (x / step) % (2 * ringN)

/-- Multiply polynomial `p` (length `N`, coeffs in `[0, q)`) by monomial `X^e` in `R_q`. -/
def polyRotateList (N q e : ℕ) (p : List ℕ) : List ℕ :=
  let r := e % (2 * N)
  (List.range N).map fun j =>
    if r < N then
      if r ≤ j then p.getD (j - r) 0 % q
      else (q - p.getD (j + N - r) 0 % q) % q
    else
      let r' := r - N
      if r' ≤ j then (q - p.getD (j - r') 0 % q) % q
      else p.getD (j + N - r') 0 % q

/-- Binary bit-decomposition of a polynomial: `k`-th digit polynomial `d_k(p)[j] = (p[j] >>> k) % 2`. -/
def bitDecompPoly (N W : ℕ) (p : List ℕ) : List (List ℕ) :=
  (List.range W).map fun k =>
    (List.range N).map fun j => (p.getD j 0 / 2 ^ k) % 2

/-- Constant-term LWE sample extraction on list polynomials `(a, b)` of length `N`. -/
def sampleExtractList (N q : ℕ) (a b : List ℕ) : List ℕ × ℕ :=
  ((List.range N).map fun j =>
    if j = 0 then a.getD 0 0 % q
    else (q - a.getD (N - j) 0 % q) % q,
   b.getD 0 0 % q)

/-- External product of one RGSW bootstrapping key entry (`2W` RLWE pairs `(bkA_r, bkB_r)`)
with an RLWE ciphertext `(da, db)` over `R_q`. -/
def externalProdList (N q W : ℕ) (bkA bkB : List (List ℕ)) (da db : List ℕ) :
    List ℕ × List ℕ :=
  let decA := bitDecompPoly N W da
  let decB := bitDecompPoly N W db
  let zeroP := List.replicate N 0
  let stepA := (List.range W).foldl (fun (acc : List ℕ × List ℕ) k =>
    let dk := decA.getD k zeroP
    let rA := bkA.getD (W + k) zeroP
    let rB := bkB.getD (W + k) zeroP
    (polyAddList N q acc.1 (polyMulList N q dk rA),
     polyAddList N q acc.2 (polyMulList N q dk rB))) (zeroP, zeroP)
  (List.range W).foldl (fun (acc : List ℕ × List ℕ) k =>
    let dk := decB.getD k zeroP
    let rA := bkA.getD k zeroP
    let rB := bkB.getD k zeroP
    (polyAddList N q acc.1 (polyMulList N q dk rA),
     polyAddList N q acc.2 (polyMulList N q dk rB))) stepA

/-- Single CMux step `acc + externalProduct(BK_i, (X^{ã_i} - 1) · acc)`. -/
def cmuxStepList (N q W : ℕ) (bkA bkB : List (List ℕ)) (aTilde : ℕ)
    (acc : List ℕ × List ℕ) : List ℕ × List ℕ :=
  let rotA := polyRotateList N q aTilde acc.1
  let rotB := polyRotateList N q aTilde acc.2
  let diffA := polySubList N q rotA acc.1
  let diffB := polySubList N q rotB acc.2
  let ext := externalProdList N q W bkA bkB diffA diffB
  (polyAddList N q acc.1 ext.1, polyAddList N q acc.2 ext.2)

/-- Full `n`-step TFHE blind rotation (`tfhe.blind_rotation` opcode semantics). -/
def blindRotateList (n N q W : ℕ) (bkA bkB : List (List ℕ))
    (aTildes : List ℕ) (initAcc : List ℕ × List ℕ) : List ℕ × List ℕ :=
  (List.range n).foldl (fun acc i =>
    let off := i * (2 * W)
    let bkAi := (bkA.drop off).take (2 * W)
    let bkBi := (bkB.drop off).take (2 * W)
    cmuxStepList N q W bkAi bkBi (aTildes.getD i 0) acc) initAcc

/-- LWE key switching from `S ∈ {0,1}^N` back to `s ∈ {0,1}^n` via `KSK`. -/
def lweKeySwitchList (n N q W : ℕ) (kskA : List (List ℕ)) (kskB : List ℕ)
    (aExt : List ℕ) (bExt : ℕ) : List ℕ × ℕ :=
  let zeroA := List.replicate n 0
  (List.range N).foldl (fun (acc : List ℕ × ℕ) j =>
    let aj := aExt.getD j 0
    (List.range W).foldl (fun (acc' : List ℕ × ℕ) k =>
      if (aj / 2 ^ k) % 2 = 1 then
        let idx := j * W + k
        let ka := kskA.getD idx zeroA
        let kb := kskB.getD idx 0
        ((List.range n).map fun i => (acc'.1.getD i 0 + q - ka.getD i 0 % q) % q,
         (acc'.2 + q - kb % q) % q)
      else acc') acc) (zeroA, bExt % q)

/-- Length & range lemmas for list operations. -/
@[simp] theorem length_polyRotateList (N q e : ℕ) (p : List ℕ) :
    (polyRotateList N q e p).length = N := by
  simp [polyRotateList]

theorem mem_polyRotateList_lt {N q e : ℕ} (hq : 0 < q) (p : List ℕ)
    {x : ℕ} (hx : x ∈ polyRotateList N q e p) : x < q := by
  simp only [polyRotateList, List.mem_map, List.mem_range] at hx
  obtain ⟨j, _, rfl⟩ := hx
  split_ifs <;> exact Nat.mod_lt _ hq

@[simp] theorem length_bitDecompPoly (N W : ℕ) (p : List ℕ) :
    (bitDecompPoly N W p).length = W := by
  simp [bitDecompPoly]

@[simp] theorem length_sampleExtractList_fst (N q : ℕ) (a b : List ℕ) :
    (sampleExtractList N q a b).1.length = N := by
  simp [sampleExtractList]

theorem lweDotList_lt {n q : ℕ} (hq : 0 < q) (a : List ℕ) (s : List Bool) :
    lweDotList n q a s < q :=
  dotModList_lt hq a _

/-! ## 5. Algebraic bridge lemmas for `polyRotateList`, `lweDotList`, `sampleExtractList` -/

theorem polyOfList_polyRotateList {N q : ℕ} [NeZero q] (e : ℕ) (p : List ℕ) :
    polyOfList N q (polyRotateList N q e p) =
      monomialPoly (N := N) e * polyOfList N q p := by
  have hq : 0 < q := NeZero.pos q
  ext j
  rw [mul_comm, Negacyclic.coeffs_mul]
  simp only [polyOfList, polyRotateList, Negacyclic.coeffs_ofCoeffs,
    Cslib.negacyclicMul, Matrix.mulVec, dotProduct, Cslib.rotMatrix, Matrix.of_apply, monomialPoly]
  have hj : j.val < (polyRotateList N q e p).length := by simp [j.isLt]
  unfold polyRotateList at hj
  rw [List.getD_eq_getElem _ _ hj, List.getElem_map, List.getElem_range]
  set r := e % (2 * N)
  by_cases hr : r < N
  · simp only [hr, ↓reduceIte, Negacyclic.coeffs_ofCoeffs]
    let k₀ : Fin N := ⟨r, hr⟩
    rw [Finset.sum_eq_single k₀]
    · simp only [k₀, ↓reduceIte, mul_one, Fin.le_def]
      by_cases hle : r ≤ j.val
      · simp [hle, ZMod.natCast_mod]
      · simp only [hle, ↓reduceIte, ZMod.natCast_mod]
        have hlt : p.getD (j.val + N - r) 0 % q ≤ q := le_of_lt (Nat.mod_lt _ hq)
        rw [Nat.cast_sub hlt, ZMod.natCast_self, zero_sub, ZMod.natCast_mod]
        have hsub : N + j.val - r = j.val + N - r := by omega
        simp [hsub]
    · intro k _ hk
      have hne : k.val ≠ r := fun h => hk (Fin.ext h)
      simp [hne]
    · intro h; exact absurd (Finset.mem_univ _) h
  · have hNpos : 0 < N := Nat.pos_of_ne_zero (by intro h; have := j.isLt; omega)
    have hrlt : r < 2 * N := Nat.mod_lt e (by omega)
    simp only [hr, ↓reduceIte, Negacyclic.coeffs_ofCoeffs]
    let k₀ : Fin N := ⟨r - N, by omega⟩
    rw [Finset.sum_eq_single k₀]
    · simp only [k₀, ↓reduceIte, mul_neg, mul_one, Fin.le_def]
      by_cases hle : r - N ≤ j.val
      · simp only [hle, ↓reduceIte, ↓reduceDIte, ZMod.natCast_mod]
        have hlt : p.getD (j.val - (r - N)) 0 % q ≤ q := le_of_lt (Nat.mod_lt _ hq)
        rw [Nat.cast_sub hlt, ZMod.natCast_self, zero_sub, ZMod.natCast_mod]
      · simp only [hle, ↓reduceIte, neg_neg, ZMod.natCast_mod]
        have hsub : N + j.val - (r - N) = j.val + N - (r - N) := by omega
        simp [hsub]
    · intro k _ hk
      have hne : k.val ≠ r - N := fun h => hk (Fin.ext h)
      simp [hne]
    · intro h; exact absurd (Finset.mem_univ _) h

theorem lweDotList_eq_sum {n q : ℕ} [NeZero q] (a : List ℕ) (s : Fin n → Bool) :
    ((lweDotList n q a (List.ofFn s) : ℕ) : ZMod q) =
      Finset.univ.sum fun i : Fin n =>
        ((a.getD i.val 0 : ℕ) : ZMod q) * (if s i then 1 else 0) := by
  unfold lweDotList
  rw [dotModList_cast]
  refine Finset.sum_congr rfl fun i _ => ?_
  have hi : i.val < ((List.ofFn s).map fun b => if b then 1 else 0).length := by simp [i.isLt]
  rw [List.getD_eq_getElem _ _ hi, List.getElem_map, List.getElem_ofFn]
  cases s i <;> simp

theorem sampleExtractList_eq {N q : ℕ} [NeZero q] (hN : 0 < N) (a b : List ℕ) :
    let ext := sampleExtract hN (polyOfList N q a) (polyOfList N q b)
    (∀ j : Fin N, (((sampleExtractList N q a b).1.getD j.val 0 : ℕ) : ZMod q) = ext.1 j) ∧
    (((sampleExtractList N q a b).2 : ℕ) : ZMod q) = ext.2 := by
  have hq : 0 < q := NeZero.pos q
  constructor
  · intro j
    simp only [sampleExtractList, sampleExtract, polyOfList, Negacyclic.coeffs_ofCoeffs]
    rw [List.getD_eq_getElem _ _ (by simp [j.isLt]), List.getElem_map, List.getElem_range]
    by_cases hj : j.val = 0
    · simp [hj, ZMod.natCast_mod]
    · simp only [hj, ↓reduceIte, ↓reduceDIte, ZMod.natCast_mod]
      have hle : a.getD (N - j.val) 0 % q ≤ q := le_of_lt (Nat.mod_lt _ hq)
      rw [Nat.cast_sub hle, ZMod.natCast_self, zero_sub, ZMod.natCast_mod]
  · simp [sampleExtractList, sampleExtract, polyOfList, ZMod.natCast_mod]

/-! ## 6. Polynomial-time proofs for list-level TFHE operations -/

theorem computableInPolyTime_lweDotList {α : Type} {enc : α ↪ List Bool}
    {n q : α → ℕ} {a : α → List ℕ} {s : α → List Bool}
    (hn : ComputableInPolyTime n enc encUnary)
    (hq : ComputableInPolyTime q enc encNat)
    (hq_pos : ∀ x, 0 < q x)
    (ha : ComputableInPolyTime a enc (encList encNat))
    (hs : ComputableInPolyTime s enc encBits) :
    ComputableInPolyTime (fun x => lweDotList (n x) (q x) (a x) (s x)) enc encNat := by
  unfold lweDotList
  have hsL : ComputableInPolyTime s enc (encList encBool) :=
    .of_tidy (ComputableTidilyInPolyTime.bitsToList.comp hs.tidy)
  have hsNat : ComputableInPolyTime (fun x => (s x).map fun b => if b then 1 else 0)
      enc (encList encNat) := by
    refine ComputableInPolyTime.mapWithInput hsL ?_
    exact ComputableInPolyTime.ite' (ComputableInPolyTime.snd enc encBool)
      (ComputableInPolyTime.const 1) (ComputableInPolyTime.const 0)
  exact computableInPolyTime_dotModList hn hq hq_pos ha hsNat

@[fun_prop] theorem computableInPolyTime_modSwitchNat {α : Type} {enc : α ↪ List Bool}
    {q ringN x : α → ℕ}
    (hq : ComputableInPolyTime q enc encNat)
    (hN : ComputableInPolyTime ringN enc encUnary)
    (hx : ComputableInPolyTime x enc encNat) :
    ComputableInPolyTime (fun a => modSwitchNat (q a) (ringN a) (x a)) enc encUnary := by
  unfold modSwitchNat
  have h2N_u : ComputableInPolyTime (fun a => 2 * ringN a) enc encUnary := by fun_prop
  have h2N : ComputableInPolyTime (fun a => 2 * ringN a) enc encNat :=
    (ComputableInPolyTime.of_tidy ComputableTidilyInPolyTime.unary_to_binary).comp h2N_u
  have hstep : ComputableInPolyTime (fun a => q a / (2 * ringN a)) enc encNat :=
    ComputableInPolyTime.binary_div' hq h2N
  have hzero : ComputableInPolyTime (fun a => decide (q a / (2 * ringN a) = 0)) enc encBool := by
    have hle0 : ComputableInPolyTime (fun a => decide (q a / (2 * ringN a) ≤ 0)) enc encBool := by
      have : (fun a => decide (q a / (2 * ringN a) ≤ 0)) =
          fun a => decide ((q a / (2 * ringN a)) ≤ (fun _ => 0) a) := rfl
      exact ComputableInPolyTime.binary_le' hstep (ComputableInPolyTime.const 0)
    have heq : (fun a => decide (q a / (2 * ringN a) = 0)) =
        fun a => decide (q a / (2 * ringN a) ≤ 0) := by
      funext a; simp [Nat.le_zero]
    rw [heq]; exact hle0
  have hres_bin : ComputableInPolyTime
      (fun a => if q a / (2 * ringN a) = 0 then 0 else (x a / (q a / (2 * ringN a))) % (2 * ringN a))
      enc encNat := by
    have hmod : ComputableInPolyTime (fun a => (x a / (q a / (2 * ringN a))) % (2 * ringN a)) enc encNat :=
      .of_tidy (ComputableTidilyInPolyTime.binary_mod'
        (ComputableInPolyTime.binary_div' hx hstep).tidy h2N.tidy)
    simpa only [decide_eq_true_eq] using ComputableInPolyTime.ite' hzero (ComputableInPolyTime.const 0) hmod
  refine ComputableInPolyTime.binary_to_unary_bounded hres_bin h2N_u fun a => ?_
  dsimp only
  split_ifs with h
  · exact Nat.zero_le _
  · by_cases h2 : 2 * ringN a = 0
    · simp [h2] at h
    · exact le_of_lt (Nat.mod_lt _ (Nat.pos_of_ne_zero h2))

@[fun_prop] theorem computableInPolyTime_polyRotateList {α : Type} {enc : α ↪ List Bool}
    {N q e : α → ℕ} {p : α → List ℕ}
    (hN : ComputableInPolyTime N enc encUnary)
    (hq : ComputableInPolyTime q enc encNat)
    (he : ComputableInPolyTime e enc encUnary)
    (hp : ComputableInPolyTime p enc (encList encNat)) :
    ComputableInPolyTime (fun a => polyRotateList (N a) (q a) (e a) (p a)) enc (encList encNat) := by
  unfold polyRotateList
  have hrg : ComputableInPolyTime (fun a => List.range (N a)) enc (encList encUnary) := by fun_prop
  refine ComputableInPolyTime.mapWithInput hrg ?_
  let encIn := encPair enc encUnary
  have hN1 : ComputableInPolyTime (fun x : α × ℕ => N x.1) encIn encUnary :=
    hN.comp (ComputableInPolyTime.fst enc encUnary)
  have hq1 : ComputableInPolyTime (fun x : α × ℕ => q x.1) encIn encNat :=
    hq.comp (ComputableInPolyTime.fst enc encUnary)
  have he1 : ComputableInPolyTime (fun x : α × ℕ => e x.1) encIn encUnary :=
    he.comp (ComputableInPolyTime.fst enc encUnary)
  have hp1 : ComputableInPolyTime (fun x : α × ℕ => p x.1) encIn (encList encNat) :=
    hp.comp (ComputableInPolyTime.fst enc encUnary)
  have hj : ComputableInPolyTime (fun x : α × ℕ => x.2) encIn encUnary :=
    ComputableInPolyTime.snd enc encUnary
  have hr : ComputableInPolyTime (fun x : α × ℕ => e x.1 % (2 * N x.1)) encIn encUnary := by
    have h1 : ComputableInPolyTime (fun x : α × ℕ => e x.1) encIn encNat :=
      (ComputableInPolyTime.of_tidy ComputableTidilyInPolyTime.unary_to_binary).comp he1
    have h2 : ComputableInPolyTime (fun x : α × ℕ => 2 * N x.1) encIn encNat :=
      (ComputableInPolyTime.of_tidy ComputableTidilyInPolyTime.unary_to_binary).comp (by fun_prop)
    have hmod : ComputableInPolyTime (fun x : α × ℕ => e x.1 % (2 * N x.1)) encIn encNat :=
      .of_tidy (ComputableTidilyInPolyTime.binary_mod' h1.tidy h2.tidy)
    exact ComputableInPolyTime.binary_to_unary_bounded hmod (by fun_prop : ComputableInPolyTime (fun x : α × ℕ => e x.1) encIn encUnary)
      (fun x => Nat.mod_le _ _)
  have hr' : ComputableInPolyTime (fun x : α × ℕ => e x.1 % (2 * N x.1) - N x.1) encIn encUnary := by
    fun_prop
  have hlt : ComputableInPolyTime (fun x : α × ℕ => decide (e x.1 % (2 * N x.1) < N x.1)) encIn encBool := by
    fun_prop
  have hle1 : ComputableInPolyTime (fun x : α × ℕ => decide (e x.1 % (2 * N x.1) ≤ x.2)) encIn encBool := by
    fun_prop
  have hle2 : ComputableInPolyTime (fun x : α × ℕ => decide (e x.1 % (2 * N x.1) - N x.1 ≤ x.2)) encIn encBool := by
    fun_prop
  have getMod : ∀ {idx : α × ℕ → ℕ}, ComputableInPolyTime idx encIn encUnary →
      ComputableInPolyTime (fun x : α × ℕ => (p x.1).getD (idx x) 0 % q x.1) encIn encNat := by
    intro idx hidx
    have hg : ComputableInPolyTime (fun x : α × ℕ => (p x.1).getD (idx x) 0) encIn encNat := by fun_prop
    exact .of_tidy (ComputableTidilyInPolyTime.binary_mod' hg.tidy hq1.tidy)
  have negMod : ∀ {idx : α × ℕ → ℕ}, ComputableInPolyTime idx encIn encUnary →
      ComputableInPolyTime (fun x : α × ℕ => (q x.1 - (p x.1).getD (idx x) 0 % q x.1) % q x.1) encIn encNat := by
    intro idx hidx
    exact .of_tidy (ComputableTidilyInPolyTime.binary_mod'
      (ComputableInPolyTime.binary_sub' hq1 (getMod hidx)).tidy hq1.tidy)
  simpa only [decide_eq_true_eq] using ComputableInPolyTime.ite' hlt
    (ComputableInPolyTime.ite' hle1
      (getMod (by fun_prop))
      (negMod (by fun_prop)))
    (ComputableInPolyTime.ite' hle2
      (negMod (by fun_prop))
      (getMod (by fun_prop)))

@[fun_prop] theorem computableInPolyTime_sampleExtractList {α : Type} {enc : α ↪ List Bool}
    {N q : α → ℕ} {a b : α → List ℕ}
    (hN : ComputableInPolyTime N enc encUnary)
    (hq : ComputableInPolyTime q enc encNat)
    (ha : ComputableInPolyTime a enc (encList encNat))
    (hb : ComputableInPolyTime b enc (encList encNat)) :
    ComputableInPolyTime (fun x => sampleExtractList (N x) (q x) (a x) (b x))
      enc (encPair (encList encNat) encNat) := by
  unfold sampleExtractList
  refine ComputableInPolyTime.pair (enc₁ := encList encNat) (enc₂ := encNat) ?_ ?_
  · have hrg : ComputableInPolyTime (fun x => List.range (N x)) enc (encList encUnary) := by fun_prop
    refine ComputableInPolyTime.mapWithInput hrg ?_
    let encIn := encPair enc encUnary
    have hN1 : ComputableInPolyTime (fun x : α × ℕ => N x.1) encIn encUnary :=
      hN.comp (ComputableInPolyTime.fst enc encUnary)
    have hq1 : ComputableInPolyTime (fun x : α × ℕ => q x.1) encIn encNat :=
      hq.comp (ComputableInPolyTime.fst enc encUnary)
    have ha1 : ComputableInPolyTime (fun x : α × ℕ => a x.1) encIn (encList encNat) :=
      ha.comp (ComputableInPolyTime.fst enc encUnary)
    have h0 : ComputableInPolyTime (fun x : α × ℕ => decide (x.2 = 0)) encIn encBool := by fun_prop
    have hg0 : ComputableInPolyTime (fun x : α × ℕ => (a x.1).getD 0 0 % q x.1) encIn encNat := by
      have : ComputableInPolyTime (fun x : α × ℕ => (a x.1).getD 0 0) encIn encNat := by fun_prop
      exact .of_tidy (ComputableTidilyInPolyTime.binary_mod' this.tidy hq1.tidy)
    have hgN : ComputableInPolyTime (fun x : α × ℕ => (q x.1 - (a x.1).getD (N x.1 - x.2) 0 % q x.1) % q x.1) encIn encNat := by
      have hg : ComputableInPolyTime (fun x : α × ℕ => (a x.1).getD (N x.1 - x.2) 0) encIn encNat := by fun_prop
      have hm : ComputableInPolyTime (fun x : α × ℕ => (a x.1).getD (N x.1 - x.2) 0 % q x.1) encIn encNat :=
        .of_tidy (ComputableTidilyInPolyTime.binary_mod' hg.tidy hq1.tidy)
      exact .of_tidy (ComputableTidilyInPolyTime.binary_mod' (ComputableInPolyTime.binary_sub' hq1 hm).tidy hq1.tidy)
    simpa only [decide_eq_true_eq] using ComputableInPolyTime.ite' h0 hg0 hgN
  · have hb0 : ComputableInPolyTime (fun x => (b x).getD 0 0) enc encNat := by fun_prop
    exact .of_tidy (ComputableTidilyInPolyTime.binary_mod' hb0.tidy hq.tidy)

end Tfhe
