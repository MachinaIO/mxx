import SigabaNeo.Trusted.Assumption
import Mathlib.NumberTheory.LucasPrimality

/-!
# Prime-order subgroups of `Z_p^*` and the discrete-log problem

Curated from the DAG nodes `Def_Foundations_DLog_Group` and `Def_Foundations_DLog`
(Boneh–Shoup, *A Graduate Course in Applied Cryptography* v0.6, Section 10.5: Attack Game 10.4 /
Definition 10.6, p. 409; group families, Definition 10.9, p. 413). Only the `Z_p^*` part and the
discrete-log problem are brought in; the curve groups, CDH, DDH and the security functions stay in
the DAG.

* `bitsLE w n`: the `w` low bits of `n`, least significant first.
* `powMod b e m`: square-and-multiply with fuel, `powMod_eq : powMod b e m = b ^ e % m` (it reduces
  in the kernel, so `decide +kernel` evaluates it at small sizes).
* **Pratt certificates** (`PrattEntry`, `prattCheck`, `certifies`): `certifies_prime` proves them
  sound by Lucas's test (`lucas_primality`).
* `GroupDesc`: what the problems read, the order `q` and the encoding `α ↦ enc(g^α)`; exponents
  are encoded on `⌊log₂ q⌋ + 1` bits (`encScalar`).
* `ZpParams (p, q, g)` with a certificate list: `Valid` (`p`, `q` prime, `q ∣ p − 1`, `g` of
  order `q`), its computable check `check` (`check_valid`), the element width `⌊log₂ p⌋ + 1` and
  the encoding `elt α = bitsLE width (g^α mod p)`.
* `GroupDesc.expLaw`, `GroupDesc.dlLaw`: Attack Game 10.4, a uniform `α ∈ Z_q`, the instance
  `g^α` and the encodings of all its discrete logarithms; `ZpParams.dlProblem P` is the search
  problem `.search P.desc.dlLaw`, which is `Foundations.DLog.dl.problem P` in the DAG (the same
  definitions).
-/

namespace SigabaNeo.DLog

/-! ### Bits and modular exponentiation -/

/-- The `w` low bits of `n`, least significant first. -/
def bitsLE (w n : ℕ) : List Bool := List.ofFn fun i : Fin w => n.testBit i

@[simp] theorem length_bitsLE (w n : ℕ) : (bitsLE w n).length = w := by simp [bitsLE]

/-- Square-and-multiply with fuel: `acc · b^e mod m` when `e < 2^fuel`. -/
def powModAux (m : ℕ) : ℕ → ℕ → ℕ → ℕ → ℕ
  | 0, _, _, acc => acc % m
  | fuel + 1, b, e, acc =>
    if e = 0 then acc % m
    else powModAux m fuel (b * b % m) (e / 2) (if e % 2 = 1 then acc * b % m else acc)

/-- `b^e mod m`, by square-and-multiply (`powMod_eq`). -/
def powMod (b e m : ℕ) : ℕ := powModAux m (Nat.log2 e + 1) (b % m) e 1

theorem powModAux_eq (m : ℕ) : ∀ (fuel b e acc : ℕ), e < 2 ^ fuel →
    powModAux m fuel b e acc = acc * b ^ e % m := by
  intro fuel
  induction fuel with
  | zero =>
    intro b e acc he
    have : e = 0 := by simpa using he
    subst this
    simp [powModAux]
  | succ f ih =>
    intro b e acc he
    by_cases h0 : e = 0
    · subst h0; simp [powModAux]
    · have hlt : e / 2 < 2 ^ f := by
        rw [Nat.div_lt_iff_lt_mul (by norm_num)]
        rw [pow_succ] at he; exact he
      have hpow : b ^ e = (b * b) ^ (e / 2) * b ^ (e % 2) := by
        rw [← sq, ← pow_mul, ← pow_add, Nat.div_add_mod]
      simp only [powModAux, h0, ite_false]
      rw [ih _ _ _ hlt]
      by_cases h1 : e % 2 = 1
      · simp only [h1, ite_true]
        rw [hpow, h1, pow_one]
        have := ((Nat.mod_modEq (acc * b) m).mul ((Nat.mod_modEq (b * b) m).pow (e / 2)))
        rw [Nat.ModEq] at this
        rw [this]; congr 1; ring
      · have h2 : e % 2 = 0 := by omega
        simp only [h1, ite_false]
        rw [hpow, h2, pow_zero, mul_one]
        have := ((Nat.ModEq.refl acc).mul ((Nat.mod_modEq (b * b) m).pow (e / 2)))
        rw [Nat.ModEq] at this
        exact this

theorem powMod_eq (b e m : ℕ) : powMod b e m = b ^ e % m := by
  unfold powMod
  rw [powModAux_eq _ _ _ _ _ Nat.lt_log2_self, one_mul, ← Nat.pow_mod]

/-! ### Pratt certificates -/

/-- A Pratt certificate entry `(n, a, fs)`: `n` is prime with witness `a`, and `fs` lists the
prime factors of `n − 1` with multiplicity. -/
abbrev PrattEntry : Type := ℕ × ℕ × List ℕ

/-- Check a list of Pratt entries: every factor of an entry is `2` or the number of a later
entry, `fs` multiplies to `n − 1`, `a^(n−1) ≡ 1` and `a^((n−1)/f) ≢ 1` for each `f ∈ fs`. -/
def prattCheck : List PrattEntry → Bool
  | [] => true
  | (n, a, fs) :: rest =>
    prattCheck rest && decide (2 ≤ n) && decide (fs.prod = n - 1) &&
      fs.all (fun f => f == 2 || rest.any (fun e => e.1 == f)) &&
      powMod a (n - 1) n == 1 && fs.all (fun f => powMod a ((n - 1) / f) n != 1)

/-- A certificate list proves `n` prime: `n = 2`, or the list checks and has an entry for `n`. -/
def certifies (c : List PrattEntry) (n : ℕ) : Bool :=
  n == 2 || (prattCheck c && c.any (fun e => e.1 == n))

theorem prattCheck_sound : ∀ c : List PrattEntry, prattCheck c = true → ∀ e ∈ c, e.1.Prime := by
  intro c
  induction c with
  | nil => intro _ e he; cases he
  | cons hd rest ih =>
    obtain ⟨n, a, fs⟩ := hd
    intro h
    simp only [prattCheck, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true,
      Bool.or_eq_true, beq_iff_eq, List.any_eq_true, bne_iff_ne, ne_eq] at h
    obtain ⟨⟨⟨⟨⟨hrest, hn⟩, hprod⟩, hfac⟩, hfermat⟩, hlucas⟩ := h
    have hrestP := ih hrest
    have hfsP : ∀ f ∈ fs, f.Prime := by
      intro f hf
      rcases hfac f hf with h2 | ⟨e, he, hef⟩
      · rw [h2]; exact Nat.prime_two
      · rw [← hef]; exact hrestP e he
    have hmod1 : 1 % n = 1 := Nat.mod_eq_of_lt (by omega)
    have key : ∀ k, (a : ZMod n) ^ k = 1 ↔ powMod a k n = 1 := by
      intro k
      rw [powMod_eq, ← Nat.cast_pow]
      conv_lhs => rw [← Nat.cast_one]
      rw [ZMod.natCast_eq_natCast_iff', hmod1]
    have hnP : n.Prime := by
      refine lucas_primality n (a : ZMod n) ((key _).mpr hfermat) ?_
      · intro q hq hqd
        rw [← hprod] at hqd
        obtain ⟨f, hf, hqf⟩ := (Nat.prime_iff.mp hq).dvd_prod_iff.mp hqd
        have hqf' : q = f := (Nat.prime_dvd_prime_iff_eq hq (hfsP f hf)).mp hqf
        subst hqf'
        rw [Ne, key]
        exact hlucas q hf
    intro e he
    rcases List.mem_cons.mp he with h | h
    · rw [h]; exact hnP
    · exact hrestP e h

theorem certifies_prime {c : List PrattEntry} {n : ℕ} (h : certifies c n = true) : n.Prime := by
  simp only [certifies, Bool.or_eq_true, beq_iff_eq, Bool.and_eq_true, List.any_eq_true] at h
  rcases h with h | ⟨hc, e, he, hen⟩
  · rw [h]; exact Nat.prime_two
  · rw [← hen]; exact prattCheck_sound c hc e he

/-! ### The abstract view read by the problems -/

/-- A cyclic group of order `q` with a fixed generator `g`, seen through the encodings: `elt α`
is the encoding of `g^α`. -/
structure GroupDesc where
  /-- The group order. -/
  q : ℕ
  /-- The encoding of `g^α`. -/
  elt : ℕ → List Bool

namespace GroupDesc

/-- The encoding of an exponent `α ∈ Z_q`: `⌊log₂ q⌋ + 1` bits, least significant first. -/
def encScalar (G : GroupDesc) (α : ℕ) : List Bool := bitsLE (Nat.log2 G.q + 1) α

/-- The exponent space `Z_q`, as `Fin (q − 1 + 1)` (`Fin q` when `q ≥ 1`). -/
abbrev Exp (G : GroupDesc) : Type := Fin (G.q - 1 + 1)

/-- A uniform exponent `α ←R Z_q`. -/
noncomputable def expLaw (G : GroupDesc) : PMF ℕ :=
  (Cslib.Probability.PMF.uniformOfFintype G.Exp).map fun i => i.val

/-- The encodings of the discrete logarithms of `g^α`: the exponents `β ∈ Z_q` with
`g^β = g^α`. -/
def dlogs (G : GroupDesc) (α : ℕ) : Set (List Bool) :=
  {w | ∃ β : G.Exp, G.elt β.val = G.elt α ∧ w = G.encScalar β.val}

/-- Attack Game 10.4: the instance `g^α` and the encodings of its discrete logarithms. -/
noncomputable def dlLaw (G : GroupDesc) : PMF (List Bool × Set (List Bool)) :=
  G.expLaw.map fun α => (G.elt α, G.dlogs α)

end GroupDesc

/-! ### Prime-order subgroups of `Z_p^*` -/

/-- Parameters `(p, q, g)` of the order-`q` subgroup `⟨g⟩` of `Z_p^*`, with a Pratt certificate
list for `p` and `q`. -/
structure ZpParams where
  /-- The prime modulus. -/
  p : ℕ
  /-- The prime group order, `q ∣ p − 1`. -/
  q : ℕ
  /-- The generator, an element of order `q` in `Z_p^*`. -/
  g : ℕ
  /-- Pratt certificates for `p` and `q`. -/
  cert : List PrattEntry := []

namespace ZpParams

/-- The group description is valid: `p`, `q` prime, `q ∣ p − 1`, `g` of order `q` mod `p`. -/
def Valid (P : ZpParams) : Prop :=
  P.p.Prime ∧ P.q.Prime ∧ P.q ∣ P.p - 1 ∧ P.g ^ P.q % P.p = 1 ∧ P.g % P.p ≠ 1

/-- The computable check of validity, primality by the certificates. -/
def check (P : ZpParams) : Bool :=
  certifies P.cert P.p && certifies P.cert P.q && (P.p - 1) % P.q == 0 &&
    powMod P.g P.q P.p == 1 && P.g % P.p != 1

theorem check_valid {P : ZpParams} (h : P.check = true) : P.Valid := by
  simp only [check, Bool.and_eq_true, beq_iff_eq, bne_iff_ne, ne_eq] at h
  obtain ⟨⟨⟨⟨hp, hq⟩, hd⟩, hg⟩, hg1⟩ := h
  exact ⟨certifies_prime hp, certifies_prime hq, Nat.dvd_of_mod_eq_zero hd,
    by rw [← powMod_eq]; exact hg, hg1⟩

/-- Bits per element: `⌊log₂ p⌋ + 1`. -/
def width (P : ZpParams) : ℕ := Nat.log2 P.p + 1

/-- The encoding of `g^α mod p`. -/
def elt (P : ZpParams) (α : ℕ) : List Bool := bitsLE P.width (powMod P.g α P.p)

/-- The group as the problems see it. -/
def desc (P : ZpParams) : GroupDesc := { q := P.q, elt := P.elt }

/-- **The discrete-log problem in `⟨g⟩ ⊆ Z_p^*`** (Attack Game 10.4): the problem of the DAG's
assumption `Foundations.DLog.dl` at `P`. -/
noncomputable def dlProblem (P : ZpParams) : Problem := .search P.desc.dlLaw

end ZpParams

end SigabaNeo.DLog
