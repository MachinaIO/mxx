import AlgoIR.Proofs.KeySwitch

/-!
# `KeySwitch` as one pass over 32-bit words

`Words.keySwitch` is the computation of the PTX entry `mxx_tfhe_key_switch` in
`irs/lattice-ir/cuda/lattice_ir_abi_v1.cu`: round with 64-bit words, extract digits with shifts
and masks, skip zero digits and accumulate with wrapping 32-bit words. The two sums over `i` and
`k` become one loop over the rows `r = i ℓ + k`. `kernel` registers the computation for the whole
function `KeySwitch`, replacing its calls of `Decompose`.

The statement concerns this Lean computation. That the PTX bytes perform it is not proved here;
`tests/test_gpu_key_switch.py` only compares the two on random inputs.
-/

namespace AlgoIR.Algorithms.KeySwitch

open AlgoIR.Comp

namespace Words

/-- `c / 2^dropped` rounded to the nearest integer, halves up. -/
def round (dropped : ℕ) (c : UInt32) : UInt32 :=
  if 0 < dropped then
    ((c.toUInt64 + (1 <<< (dropped - 1).toUInt64)) >>> dropped.toUInt64).toUInt32
  else c

/-- Digit `r % digits` of coefficient `r / digits`. -/
def digit (bits digits : ℕ) (c : ℕ → UInt32) (r : ℕ) : UInt32 :=
  (round (32 - bits * digits) (c (r / digits)) >>> (r % digits * bits).toUInt32) &&&
    ((1 <<< bits.toUInt32) - 1)

/-- `∑ r < m, d r * x r` with wrapping words, skipping zero digits. -/
def accumulate (m : ℕ) (d x : ℕ → UInt32) : UInt32 :=
  (List.range m).foldl (fun acc r => if d r = 0 then acc else acc + d r * x r) 0

/-- Mask coefficient `j`. -/
def mask (N bits digits : ℕ) (c : ℕ → UInt32) (A : ℕ → ℕ → UInt32) (j : ℕ) : UInt32 :=
  0 - accumulate (N * digits) (digit bits digits c) fun r => A r j

def body (N bits digits : ℕ) (c b : ℕ → UInt32) : UInt32 :=
  c N - accumulate (N * digits) (digit bits digits c) b

/-- Digit `r % l` of coefficient `r / l`. -/
def flatDigit (B l D : ℕ) (c : ℕ → ℤ) (r : ℕ) : ℤ := KeySwitch.digit B D (c (r / l)) (r % l)

theorem sum_rows (N l : ℕ) (f : ℕ → ℕ → ℤ) :
    ∑ r ∈ Finset.range (N * l), f (r / l) (r % l) =
      ∑ i ∈ Finset.range N, ∑ k ∈ Finset.range l, f i k := by
  induction N with
  | zero => simp
  | succ N ih =>
    rw [Nat.succ_mul, Finset.sum_range_add, ih, Finset.sum_range_succ]
    congr 1
    refine Finset.sum_congr rfl fun k hk => ?_
    have hk := Finset.mem_range.mp hk
    rw [Nat.mul_comm N l, Nat.mul_add_div (by omega), Nat.div_eq_of_lt hk, Nat.mul_add_mod,
      Nat.mod_eq_of_lt hk, Nat.add_zero]

theorem round_toNat {dropped : ℕ} (h : dropped < 32) (c : UInt32) :
    (round dropped c).toNat = (c.toNat + 2 ^ dropped / 2) / 2 ^ dropped := by
  have hc := c.toNat_lt
  unfold round
  split
  · rename_i h0
    obtain ⟨e, rfl⟩ : ∃ e, dropped = e + 1 := ⟨dropped - 1, by omega⟩
    have he : (2 : ℕ) ^ e < 2 ^ 31 := Nat.pow_lt_pow_right (by omega) (by omega)
    have half : (2 : ℕ) ^ (e + 1) / 2 = 2 ^ e := by rw [pow_succ]; omega
    have small : (c.toNat + 2 ^ e) / 2 ^ (e + 1) < 2 ^ 32 := by
      rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _), pow_succ]
      have := Nat.two_pow_pos e
      omega
    have one : ((1 : UInt64) <<< (e + 1 - 1).toUInt64).toNat = 2 ^ e := by
      rw [UInt64.toNat_shiftLeft, Nat.add_sub_cancel, Nat.toUInt64, UInt64.toNat_ofNat',
        Nat.mod_eq_of_lt (a := e) (by omega), Nat.mod_eq_of_lt (a := e) (by omega)]
      simp only [UInt64.toNat_one, Nat.one_shiftLeft]
      exact Nat.mod_eq_of_lt (by omega)
    rw [UInt64.toNat_toUInt32, UInt64.toNat_shiftRight, UInt64.toNat_add, one,
      UInt32.toNat_toUInt64, Nat.toUInt64, UInt64.toNat_ofNat',
      Nat.mod_eq_of_lt (a := e + 1) (by omega), Nat.mod_eq_of_lt (a := e + 1) (by omega),
      Nat.mod_eq_of_lt (a := c.toNat + 2 ^ e) (by omega), Nat.shiftRight_eq_div_pow, half,
      Nat.mod_eq_of_lt small]
  · obtain rfl : dropped = 0 := by omega
    simp

theorem digit_toNat {bits digits : ℕ} (hb : 0 < bits) (hb' : bits < 32) (hd : 0 < digits)
    (h : bits * digits ≤ 32) (c : ℕ → UInt32) (r : ℕ) :
    ((digit bits digits c r).toNat : ℤ) =
      flatDigit (2 ^ bits) digits (2 ^ (32 - bits * digits)) (fun i => (c i).toNat) r := by
  have hpos : 0 < bits * digits := Nat.mul_pos hb hd
  have hr : r % digits * bits < 32 := by
    have : r % digits + 1 ≤ digits := Nat.mod_lt _ hd
    nlinarith [Nat.mul_le_mul_right bits this]
  have hm : ((1 : UInt32) <<< bits.toUInt32 - 1).toNat = 2 ^ bits - 1 := by
    have : 2 ^ bits < 2 ^ 32 := Nat.pow_lt_pow_right (by omega) hb'
    have one : ((1 : UInt32) <<< bits.toUInt32).toNat = 2 ^ bits := by
      rw [UInt32.toNat_shiftLeft, Nat.toUInt32, UInt32.toNat_ofNat',
        Nat.mod_eq_of_lt (a := bits) (by omega), Nat.mod_eq_of_lt (a := bits) hb']
      simp only [UInt32.toNat_one, Nat.one_shiftLeft]
      exact Nat.mod_eq_of_lt this
    have := Nat.two_pow_pos bits
    rw [UInt32.toNat_sub, one, UInt32.toNat_one]
    omega
  have hs : (digit bits digits c r).toNat =
      (round (32 - bits * digits) (c (r / digits))).toNat / 2 ^ (r % digits * bits) % 2 ^ bits := by
    rw [digit, UInt32.toNat_and, hm, Nat.and_two_pow_sub_one_eq_mod, UInt32.toNat_shiftRight,
      Nat.toUInt32, UInt32.toNat_ofNat', Nat.mod_eq_of_lt (a := _ * bits) (by omega),
      Nat.mod_eq_of_lt (a := _ * bits) hr, Nat.shiftRight_eq_div_pow]
  rw [hs, round_toNat (by omega)]
  unfold flatDigit KeySwitch.digit
  push_cast
  rw [mul_comm (r % digits), pow_mul]

theorem accumulate_toNat (m : ℕ) (d x : ℕ → UInt32) :
    ((accumulate m d x).toNat : ℤ) =
      (∑ r ∈ Finset.range m, ((d r).toNat : ℤ) * (x r).toNat) % 2 ^ 32 := by
  unfold accumulate
  induction m with
  | zero => simp
  | succ m ih =>
    rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil,
      Finset.sum_range_succ, ← Int.emod_add_emod, ← ih]
    split
    · rename_i h
      have := UInt32.toNat_lt (List.foldl (fun acc r => if d r = 0 then acc else acc + d r * x r) 0
        (List.range m))
      simp only [h, UInt32.toNat_zero]
      omega
    · rw [UInt32.toNat_add, UInt32.toNat_mul]
      push_cast
      simp

/-- The loop over rows computes the double sum of the algorithm. -/
theorem accumulate_digits {N bits digits : ℕ} (hb : 0 < bits) (hb' : bits < 32)
    (hd : 0 < digits) (h : bits * digits ≤ 32) (c : ℕ → UInt32) (x : ℕ → ℕ → UInt32) :
    ((accumulate (N * digits) (digit bits digits c)
        fun r => x (r / digits) (r % digits)).toNat : ℤ) =
      digitSum (2 ^ bits) digits (2 ^ (32 - bits * digits)) N (fun i => (c i).toNat)
        (fun i k => (x i k).toNat) % 2 ^ 32 := by
  rw [accumulate_toNat, digitSum, ← sum_rows]
  simp only [digit_toNat hb hb' hd h, flatDigit]

theorem mask_toNat {N bits digits q : ℕ} (hb : 0 < bits) (hb' : bits < 32) (hd : 0 < digits)
    (h : bits * digits ≤ 32) (hq : q = 2 ^ 32) (c : ℕ → UInt32) (A : ℕ → ℕ → ℕ → UInt32) (j : ℕ) :
    ((mask N bits digits c (fun r => A (r / digits) (r % digits)) j).toNat : ℤ) =
      (0 - digitSum (2 ^ bits) digits (2 ^ (32 - bits * digits)) N (fun i => (c i).toNat)
        fun i k => (A i k j).toNat) % q := by
  have ha := accumulate_digits (N := N) hb hb' hd h c fun i k => A i k j
  unfold mask
  rw [UInt32.toNat_sub, hq]
  push_cast
  have := UInt32.toNat_lt (accumulate (N * digits) (digit bits digits c)
    fun r => A (r / digits) (r % digits) j)
  omega

theorem body_toNat {N bits digits q : ℕ} (hb : 0 < bits) (hb' : bits < 32) (hd : 0 < digits)
    (h : bits * digits ≤ 32) (hq : q = 2 ^ 32) (c : ℕ → UInt32) (b : ℕ → ℕ → UInt32) :
    ((body N bits digits c fun r => b (r / digits) (r % digits)).toNat : ℤ) =
      ((c N).toNat - digitSum (2 ^ bits) digits (2 ^ (32 - bits * digits)) N
        (fun i => (c i).toNat) (fun i k => (b i k).toNat)) % q := by
  have ha := accumulate_digits (N := N) hb hb' hd h c b
  unfold body
  rw [UInt32.toNat_sub, hq]
  push_cast
  have := UInt32.toNat_lt (accumulate (N * digits) (digit bits digits c)
    fun r => b (r / digits) (r % digits))
  omega

end Words

/-! ### Reading words from values -/

def isWord : Val → Bool
  | .int z => 0 ≤ z ∧ z < 2 ^ 32
  | _ => false

/-- Member `i` of a family. -/
def member (v : Val) (i : ℕ) : Val := match v with
  | .fam xs => xs[i]!
  | _ => .int 0

def toWord : Val → UInt32
  | .int z => .ofNat z.toNat
  | _ => 0

/-- A family of `n` members that satisfy `p`. -/
def isTab (n : ℕ) (p : Val → Bool) : Val → Bool
  | .fam xs => xs.size = n ∧ xs.all p
  | _ => false

theorem eq_word {v : Val} (h : isWord v = true) : v = .int (toWord v).toNat := by
  unfold isWord at h
  split at h
  · rename_i z
    simp only [Bool.decide_and, Bool.and_eq_true, decide_eq_true_eq] at h
    simp only [toWord, UInt32.toNat_ofNat', Val.int.injEq]
    omega
  · simp at h

theorem eq_tab {n : ℕ} {p : Val → Bool} {v : Val} (h : isTab n p v = true) :
    v = .tab n (member v) ∧ ∀ i < n, p (member v i) = true := by
  unfold isTab at h
  split at h
  · rename_i xs
    simp only [Bool.decide_and, Bool.decide_eq_true, Bool.and_eq_true, decide_eq_true_eq] at h
    obtain ⟨rfl, hp⟩ := h
    refine ⟨?_, fun i hi => ?_⟩
    · unfold Val.tab member
      congr 1
      apply Array.ext
      · simp
      · intro i h1 h2
        simp [h1]
    · simp only [member, getElem!_pos xs i hi]
      exact Array.all_eq_true.mp hp i hi
  · simp at h

theorem eq_words {n : ℕ} {v : Val} (h : isTab n isWord v = true) :
    v = .tab n fun i => .int (toWord (member v i)).toNat :=
  (eq_tab h).1.trans (Val.tab_congr fun i hi => eq_word ((eq_tab h).2 i hi))

/-- The parameters of a call that 32-bit words can represent. -/
def supported : List Val → Bool
  | [.int (.ofNat N), .int (.ofNat n), .int (.ofNat B), .int (.ofNat l), .int (.ofNat D),
      .int (.ofNat q), c, A, b] =>
    let bits := Nat.log2 B
    0 < bits && bits < 32 && B == 2 ^ bits && 0 < l && bits * l ≤ 32 &&
      D == 2 ^ (32 - bits * l) && q == 2 ^ 32 &&
      isTab (N + 1) isWord c && isTab N (isTab l (isTab n isWord)) A &&
      isTab N (isTab l isWord) b
  | _ => false

def runWords : List Val → Comp Val
  | [.int (.ofNat N), .int (.ofNat n), .int (.ofNat B), .int (.ofNat l), _, _, c, A, b] =>
    let bits := Nat.log2 B
    let c := fun i => toWord (member c i)
    let A := fun r j => toWord (member (member (member A (r / l)) (r % l)) j)
    let b := fun r => toWord (member (member b (r / l)) (r % l))
    .ret (.pair (.tab n fun j => .int (Words.mask N bits l c A j).toNat)
      (.int (Words.body N bits l c b).toNat))
  | _ => .abort

/-- One implementation for `KeySwitch` with everything it calls. -/
def kernel : Kernel program where
  name := "KeySwitch"
  accepts := supported
  run := runWords
  sound := by
    intro args h
    unfold supported at h
    split at h
    · rename_i N n B l D q c A b
      simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
      obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨hb, hb'⟩, hB⟩, hl⟩, hbl⟩, hD⟩, hq⟩, hc⟩, hA⟩, hbv⟩ := h
      have hA' : A = .tab N fun i => .tab l fun k => .tab n fun j =>
          .int (toWord (member (member (member A i) k) j)).toNat :=
        (eq_tab hA).1.trans <| Val.tab_congr fun i hi =>
          (eq_tab ((eq_tab hA).2 i hi)).1.trans <| Val.tab_congr fun k hk =>
            eq_words ((eq_tab ((eq_tab hA).2 i hi)).2 k hk)
      have hb'' : b = .tab N fun i => .tab l fun k =>
          .int (toWord (member (member b i) k)).toNat :=
        (eq_tab hbv).1.trans <| Val.tab_congr fun i hi => eq_words ((eq_tab hbv).2 i hi)
      have word (w : UInt32) : 0 ≤ (w.toNat : ℤ) ∧ (w.toNat : ℤ) < q := by
        have := w.toNat_lt
        omega
      have pow : 2 ^ (32 - B.log2 * l) * (2 ^ B.log2) ^ l = 2 ^ 32 := by
        rw [← pow_mul, ← pow_add]
        congr 1
        omega
      have spec := keySwitch_eval (N := N) (n := n) (B := 2 ^ B.log2) (l := l)
        (D := 2 ^ (32 - B.log2 * l)) (q := q)
        (c := fun i => (toWord (member c i)).toNat)
        (A := fun i k j => (toWord (member (member (member A i) k) j)).toNat)
        (b := fun i k => (toWord (member (member b i) k)).toNat)
        (Nat.two_pow_pos _) (Nat.two_pow_pos _) (hq.trans pow.symm)
        (fun _ _ => word _) (fun _ _ _ _ _ _ => word _) (fun _ _ _ _ => word _)
      rw [← eq_words hc, ← hA', ← hb'', ← hB, ← hD] at spec
      refine Eq.trans ?_ (congrArg Comp.dist spec.symm)
      simp only [runWords,
        Words.mask_toNat hb hb' hl hbl hq _ fun i k j => toWord (member (member (member A i) k) j),
        Words.body_toNat hb hb' hl hbl hq _ fun i k => toWord (member (member b i) k), ← hB, ← hD]
    · simp at h

/-- Running the program with this kernel never changes a result. -/
theorem linked : (program.link [kernel]).Equiv program.eval :=
  program.link_equiv [kernel] program_names

end AlgoIR.Algorithms.KeySwitch
