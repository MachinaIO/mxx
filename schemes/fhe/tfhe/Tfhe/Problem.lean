import FHE
import Lattices.GeneralCircularRLWE

/-!
# Public-Key Bootstrapped CGGI TFHE Problem (`Tfhe.Problem`)

Concrete lattice parameters, universal Boolean `NAND` gate class, and closed SigabaNeo problem
`Tfhe.TfheFHE : FHE.PublicKeyFHE` backed by `GeneralCircularRLWE`.

Public-key encryption follows standard Regev-style subset-sum encryption over `tfhePkRows κ`
LWE encryptions of `0` published in `pk`, proven IND-CPA secure by combining:
1. `GeneralCircularRLWE.Game (tfheCircParams κ)` (replacing `(BK, KSK, pk)` with uniform), and
2. The Leftover Hash Lemma (`Lattices.LeftoverHash.closeTo_binaryHash`) over `ℤ_Q^{n+1}`.
-/

namespace Tfhe

open FHE SigabaNeo SigabaNeo.DSL SigabaNeo.Lattices

/-- LWE secret dimension `n(κ) = κ + 1`. -/
def tfheN (κ : ℕ) : ℕ := κ + 1

/-- Power-of-two RLWE ring dimension `N(κ) = 2^{⌈log₂(4(κ+2)+1)⌉}`, satisfying `4(n+1) < N`. -/
def tfheRingN (κ : ℕ) : ℕ := 2 ^ Nat.size (4 * (κ + 2))

/-- Modulus bit-width `K(κ) = 16 + 6 · ⌈log₂(κ+2)⌉` (`q = Q = 2^K`). -/
def tfheW (κ : ℕ) : ℕ := 16 + 6 * Nat.size (κ + 1)

def tfheQ (κ : ℕ) : ℕ := 2 ^ tfheW κ
def tfheDelta (κ : ℕ) : ℕ := 2 ^ (tfheW κ - 3)
def tfheEta (κ : ℕ) : ℕ := κ + 1

/-- Number of public-key LWE encryptions of `0`: `(n + 1) · W + 2κ + 2`,
satisfying `Q^{n+1} / 2^{m_pk} = 2^{-(2κ + 2)}` for the Leftover Hash Lemma. -/
def tfhePkRows (κ : ℕ) : ℕ := (tfheN κ + 1) * tfheW κ + 2 * κ + 2

/-- Base-2 gadget powers `[1, 2, ..., 2^{K-1}]` for bootstrapping and key switching. -/
def tfheGadget (κ : ℕ) : List ℕ :=
  (List.range (tfheW κ)).map (fun k => 2 ^ k)

/-- Number of RLWE rows in TFHE's first `GeneralCircularRLWE` component (`2 * n * |gadget|`). -/
def tfheBkRows (κ : ℕ) : ℕ := tfheN κ * (2 * (tfheGadget κ).length)

/-- Number of LWE rows in TFHE's second `GeneralCircularRLWE` component (`N * |gadget| + m_pk`). -/
def tfheLweTotalRows (κ : ℕ) : ℕ := tfheRingN κ * (tfheGadget κ).length + tfhePkRows κ

/-- Module-LWE shape for TFHE's RLWE component (`rank = 1`, degree `N`, modulus `Q`). -/
def tfheBkMod (κ : ℕ) : ModuleLWE.Params where
  N := tfheRingN κ
  rank := 1
  m := tfheBkRows κ
  q := tfheQ κ
  error := .cbd (tfheEta κ)
  secret := .bounded 1
  q_pos := by unfold tfheQ; positivity

/-- Module-LWE shape for TFHE's LWE component (`N = 1`, rank `n`, modulus `Q`). -/
def tfheLweMod (κ : ℕ) : ModuleLWE.Params where
  N := 1
  rank := tfheN κ
  m := tfheLweTotalRows κ
  q := tfheQ κ
  error := .cbd (tfheEta κ)
  secret := .bounded 1
  q_pos := by unfold tfheQ; positivity

/-- First `GeneralCircularRLWE` component for TFHE (RLWE with binary secret `S ∈ {0,1}^N`). -/
noncomputable abbrev tfheBkComp (κ : ℕ) : GeneralCircularRLWE.Component :=
  { mod := tfheBkMod κ, secret := GeneralCircularRLWE.binarySecretLaw (tfheBkMod κ) }

/-- Second `GeneralCircularRLWE` component for TFHE (LWE with binary secret `s ∈ {0,1}^n`). -/
noncomputable abbrev tfheLweComp (κ : ℕ) : GeneralCircularRLWE.Component :=
  { mod := tfheLweMod κ, secret := GeneralCircularRLWE.binarySecretLaw (tfheLweMod κ) }

/-- Constant polynomial `c` in `ℤ_Q[X]/(X^N + 1)` (coefficient 0 is `c`, others `0`). -/
def tfheConstPoly {N Q : ℕ} [NeZero Q] (c : ZMod Q) : Fin N → ZMod Q :=
  fun j => if j.val = 0 then c else 0

/-- Public shift function on TFHE's RLWE component:
for `i < n`, `side ∈ Fin 2`, `k < |gadget|`:
- `side = 0`: `+ 2^k · s_i` (as a constant polynomial in `R_Q`);
- `side = 1`: `- 2^k · s_i · S`. -/
def tfheBkShift (κ : ℕ)
    (S : Fin 1 → Fin (tfheRingN κ) → ZMod (tfheQ κ))
    (s : Fin (tfheN κ) → Fin 1 → ZMod (tfheQ κ)) :
    Fin (tfheBkRows κ) → Fin (tfheRingN κ) → ZMod (tfheQ κ) :=
  letI : NeZero (tfheQ κ) := ⟨by unfold tfheQ; positivity⟩
  fun row =>
    let pair := finProdFinEquiv.symm row
    let si : ℕ := (s pair.1 0).val
    let sideIdx := finProdFinEquiv.symm pair.2
    let g : ℕ := (tfheGadget κ).get sideIdx.2
    let sc : ZMod (tfheQ κ) := (g * si : ℕ)
    if sideIdx.1.val = 0 then tfheConstPoly sc else -(sc • S 0)

/-- Public shift function on TFHE's LWE component:
- First `N * |gadget|` rows: `2^k · S_j` (key-switching key);
- Last `tfhePkRows κ` rows: `0` (public key encryptions of `0`). -/
def tfheLweShift (κ : ℕ)
    (S : Fin 1 → Fin (tfheRingN κ) → ZMod (tfheQ κ))
    (_ : Fin (tfheN κ) → Fin 1 → ZMod (tfheQ κ)) :
    Fin (tfheLweTotalRows κ) → Fin 1 → ZMod (tfheQ κ) :=
  Fin.addCases
    (fun r =>
      let jk := finProdFinEquiv.symm r
      let Sj : ℕ := (S 0 jk.1).val
      let h : ℕ := (tfheGadget κ).get jk.2
      fun _ => (h * Sj : ℕ))
    (fun _ => 0)

/-- General Circular RLWE parameters for public-key bootstrapped TFHE (2-component RLWE + LWE). -/
noncomputable def tfheCircParams (κ : ℕ) : GeneralCircularRLWE.Params :=
  GeneralCircularRLWE.Params.pair (tfheBkComp κ) (tfheLweComp κ) (tfheBkShift κ) (tfheLweShift κ)

/-- Universal Boolean `NAND` gate class for bootstrapped TFHE. -/
def tfheNandCirc : FunctionClass (Bool × Bool) Bool where
  Desc := Unit
  eval _ p := !(p.1 && p.2)

/-- **Closed SigabaNeo problem for public-key bootstrapped CGGI TFHE**: exact `NAND` evaluation
(`Pr[EvalError] ≤ 0`) and exponential IND-CPA security from `GeneralCircularRLWE`. -/
sigaba problem TfheFHE : PublicKeyFHE where
  Msg := Bool
  Circ := tfheNandCirc
  PK SK Evk CT := ?
  implementation := ?
  Correct.δ := 0
  IndCPASecure.t := growth(2 ^ κ)
  cost KeyGen Enc Eval Dec := ?
  assumptions
    CircTFHE := GeneralCircularRLWE.Game
      p := tfheCircParams κ
      strength growth(2 ^ (32 * κ))

end Tfhe
