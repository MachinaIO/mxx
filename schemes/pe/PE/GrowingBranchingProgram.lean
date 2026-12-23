import PE.BranchingProgram
import PE.GrowingBranchingEncoding
import PE.AgreementHiding
import SigabaNeoStd.Machines.Prog.FamilyCost
import SigabaNeoStd.Machines.Prog.FrameIO

/-! Read-once branching programs with one fresh byte at each security-indexed layer. -/

namespace AdvancedEncryption.PE.BranchingProgram.Growing

abbrev Attribute (n : ℕ) := Fin n → Symbol w8

def encAttribute (n : ℕ) : Attribute n ↪ List Bool where
  toFun x := (List.ofFn x).flatMap (symbolBits w8)
  inj' _ _ h := List.ofFn_injective (flatMap_symbolBits_injective w8 h)

theorem attribute_length {n : ℕ} (x : Attribute n) : (encAttribute n x).length = 8*n := by
  change ((List.ofFn x).flatMap (symbolBits w8)).length = 8*n
  rw [List.length_flatMap]
  simp only [Function.comp_def, List.map_ofFn, length_symbolBits,
    List.sum_ofFn, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  exact Nat.mul_comm _ _

/-- At the empty index the output is constant. Every positive index has one output
layer preceded by exactly the transitions needed to read the other bytes. -/
def Program (states : ℕ) : ℕ → Type
  | 0 => Bool
  | t+1 => LayeredProgram (Symbol w8) states t

def output {S : ℕ} (positive : 0 < S) : (n : ℕ) → Program S n → Attribute n → Bool
  | 0, bit, _ => bit
  | t+1, F, x => F.output ⟨0, positive⟩ (fun i => x i.castSucc) (x (Fin.last t))

def univ (n : ℕ) : Universe where
  Attr := Attribute n
  Msg := Bool
  encAttr := encAttribute n
  encMsg := BranchingProgram.encMsg
  desc := []

open SigabaNeo SigabaNeo.DSL

/-- Only the two unary parameters and the empty universe description enter the header. -/
theorem paramsWord_length (n : ℕ) :
    (PE.paramsWord (univ n) (linearUseParams n)).length = 4*n+3 := by
  simp only [PE.paramsWord, Tape.Prog.encodeTuple_cons, Tape.Prog.encodeTuple_nil,
    List.length_append, Tape.Prog.length_frame, List.length_nil, List.length_replicate]
  change 2*n+1+(2*n+1+(2*0+1+0)) = _
  omega

/-- The canonical word of a program: its constant bit at index `0`, its tables above. -/
def tableWord {S : ℕ} (hS : 0 < S) : (n : ℕ) → Program S n → List Bool
  | 0, b => [b]
  | _ + 1, F => layerTableWord hS F

theorem tableWord_injective {S : ℕ} (hS : 0 < S) (n : ℕ) : Function.Injective (tableWord hS n) := by
  cases n with
  | zero => exact fun _ _ => List.singleton_inj.mp
  | succ t =>
    intro F G e
    have e' : layerTableWord hS F = layerTableWord hS G := e
    rw [← decodeLayerTable_encode hS F, ← decodeLayerTable_encode hS G, e']

/-- Branching programs with canonical table words. A program authorizes `x` when it returns false. -/
def BranchingPrograms (S : ℕ) (positive : 0 < S) (n : ℕ) : FunctionClass (Attribute n) Bool where
  Desc := Program S n
  hasBits := ⟨⟨tableWord positive n, tableWord_injective positive n⟩⟩
  eval F x := !output positive n F x

@[simp] theorem bits_branchingPrograms (S : ℕ) (positive : 0 < S) (n : ℕ)
    (F : (BranchingPrograms S positive n).Desc) : bits F = tableWord positive n F := rfl

/-! ### The width of the programs

The closed problem uses the same opaque positive width at every index. The
machine bounds are proved for arbitrary positive widths before specialization. -/

/-- A positive width whose value is opaque to the submission proofs. -/
opaque positiveWidth : ℕ+

/-- The number of states of the programs, the same at every index. -/
abbrev width : ℕ := positiveWidth

theorem width_pos : 0 < width := positiveWidth.pos

/-- A cost rate is matched by any function eventually equal to a matching one. -/
theorem matches_congr {f g : ℕ → ℕ} {r : CostRate} (hfg : ∀ᶠ n in Filter.atTop, f n = g n)
    (h : CostRate.Matches f r) : CostRate.Matches g r := by
  cases r with
  | none =>
    obtain ⟨K, hK⟩ := h
    exact ⟨K, by filter_upwards [hK, hfg] with n hn he; rwa [← he]⟩
  | some t =>
    refine ⟨fun ε hε => ?_, fun ε hε => ?_⟩
    · filter_upwards [h.upper ε hε, hfg] with n hn he; rwa [← he]
    · filter_upwards [h.lower ε hε, hfg] with n hn he; rwa [← he]

/-- A cost at most polynomial of degree `d`, and at least `n^d` on all large `n`, is tight of
degree `d`. -/
theorem tight_of_bounds {f : ℕ → ℕ} {d : ℕ} (hd : 0 < d) (up : PolyCost f d)
    (low : ∀ᶠ n in Filter.atTop, n^d ≤ f n) :
    TightCost f (.polynomial d (by exact_mod_cast hd)) := by
  apply TightCost.of_polynomial _ (up.costLe hd) 1
  filter_upwards [low] with n h
  rw [one_mul]
  convert (show (n:ℝ)^d ≤ (f n : ℝ) by exact_mod_cast h) using 1
  norm_num

/-- The same for a family built from index `1` on: `g (t+1) = f t`. -/
theorem tight_of_shifted_bounds {f g : ℕ → ℕ} {d : ℕ} (hd : 0 < d) (hg : ∀ t, g (t+1) = f t)
    (up : PolyCost f d) (low : ∀ t, (t+1)^d ≤ f t) :
    TightCost g (.polynomial d (by exact_mod_cast hd)) := by
  have up' : PolyCost (fun n => f (n-1)) d := by
    obtain ⟨C, hC⟩ := up
    exact ⟨C, fun n => (hC (n-1)).trans (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left (by omega) _))⟩
  have h := tight_of_bounds hd up' (by
    filter_upwards [Filter.eventually_gt_atTop 0] with n hn
    obtain ⟨t, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hn.ne'
    simpa using low t)
  refine matches_congr (r := some _) ?_ h
  filter_upwards [Filter.eventually_gt_atTop 0] with n hn
  obtain ⟨t, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hn.ne'
  simp [hg]

/-- The programs fit an implementation whose `eval` authorizes the table word of `F` for `x`
exactly when `F` outputs `false` on `x`, and which answers a key query on any other word with the
empty key and authorizes it for nothing. -/
theorem fits_of_table {S : ℕ} {hS : 0 < S} {n : ℕ} (impl : Impl sig)
    (hA : ∀ (F : Program S n) (x : Attribute n),
      Authorized (U := univ n) (linearUseParams n) impl (tableWord hS n F) x ↔
        output hS n F x = false)
    (hk : ∀ w : List Bool, (¬ ∃ F : Program S n, tableWord hS n F = w) →
      (∀ msk, PE.keyGen (U := univ n) (linearUseParams n) impl msk w = PMF.pure []) ∧
        ∀ x : Attribute n, ¬ Authorized (U := univ n) (linearUseParams n) impl w x) :
    Hiding.Fits (univ n) (linearUseParams n) impl (BranchingPrograms S hS n) where
  authorized F x := by
    show (!output hS n F x) = true ↔ Authorized _ impl (tableWord hS n F) x
    rw [hA F x]
    cases output hS n F x <;> simp
  invalid w h := hk w fun ⟨F, e⟩ => by
    have : (fromBits w : Option (BranchingPrograms S hS n).Desc) = some F :=
      HasBits.fromBits_eq_some.mpr e
    rw [h] at this
    cases this

end AdvancedEncryption.PE.BranchingProgram.Growing
