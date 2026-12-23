import MxxStd.Examples.RegevPKE.Arithmetic
import MxxStd.Lattices.ProgAlgo.SpecT
import MxxStd.Machines.Prog.SweepBound

/-!
# Sweep counts of Regev's matrix instructions

The operand and scratch tapes may contain arbitrary strings, even after a malformed
input or oracle answer. Only the unary templates freshly written by `load` are used
for the loop counts. The symbolic checker runs on the physical 84-tape programs.
-/

namespace SigabaNeo.Examples.RegevPKE.Code
open SigabaNeo.Tape SigabaNeo.Tape.Prog SigabaNeo.Tape.Sym SigabaNeo.Tape.Prog.SpecT

def productSweeps (m n l K : ℕ) : ℕ :=
  m*n*l*(22*K^2 + 97*K + 61 + 105*K + 117 + 23*K + 73) +
    m*n*l^2*(3*K+4) + m*n*(3*K+4) + m*l*(9*K+15) + 8*m+5
def zipSweeps (n K : ℕ) : ℕ := 29*(n*K)+28*n+7

private def bank : Asg := List.ofFn fun i : TapeId =>
  if i = 27 then pK else if i = 28 then pN else if i = 29 then pNK
  else if i = 30 then pm else if i = 31 then pn else if i = 32 then pl
  else if i = 33 then pmlNK else pTop

private def ringBank : Asg := List.ofFn fun i : TapeId =>
  if i = 27 then pK else if i = 28 then pN else pTop

set_option maxHeartbeats 2000000 in
set_option maxRecDepth 4096 in
private theorem matCert :
    check 8 (Prog.map (port (by decide : 59 ≤ 60)) matMulP) bank [] wMat = true := by
  decide +kernel

set_option maxHeartbeats 800000 in
set_option maxRecDepth 4096 in
private theorem zipCert (sub : Bool) :
    check 8 (Prog.map (port (by decide : 28 ≤ 60)) (if sub then subRWP else addRWP))
      ringBank [] wAdd = true := by
  cases sub <;> decide +kernel

variable {o x y : TapeId} {m n l K : ℕ}

private theorem load_straight {a : Shape} : (load x y a).Checked 0 := by
  unfold load
  repeat' first | apply Checked.seq | apply Checked.prim | apply Checked.putW

private theorem finish_straight : (finish o).Checked 0 :=
  .seq (.prim _) ⟨XProg.wf_clearsP ..,by trivial⟩

private theorem bank_val (i : TapeId) (M : ℕ) :
    bnd (vars M 1 K m n l 0) bank i =
      if i = 27 then K else if i = 28 then 1 else if i = 29 then K
      else if i = 30 then m else if i = 31 then n else if i = 32 then l
      else if i = 33 then m*l*K else M := by
  simp only [bnd, aGet, bank, List.getD_eq_getElem?_getD, List.getElem?_ofFn, i.isLt,
    ↓reduceDIte, Fin.eta, Option.getD_some]
  split_ifs <;> simp [pTop, pK, pN, pNK, pm, pn, pl, pmlNK, mo, vars, pEval, mEval]
  ring

private theorem ringBank_val (i : TapeId) (M : ℕ) :
    bnd (vars M n K 0 0 0 0) ringBank i =
      if i = 27 then K else if i = 28 then n else M := by
  simp only [bnd, aGet, ringBank, List.getD_eq_getElem?_getD, List.getElem?_ofFn, i.isLt,
    ↓reduceDIte, Fin.eta, Option.getD_some]
  split_ifs <;> simp [pTop, pK, pN, mo, vars, pEval, mEval]

theorem sweep_mulP : (mulP o x y m n l K).SweepBound (productSweeps m n l K) := by
  apply SweepBound.block load_straight finish_straight
  intro M ℓ hℓ
  let C := M + (load x y (product m n l K)).size
  have ht := (SweepBound.straight (load_straight (x := x) (y := y)
    (a := product m n l K)) M ℓ hℓ).2
  have hb : (load x y (product m n l K)).lenBoundT ℓ ≤ bnd (vars C 1 K m n l 0) bank := by
    intro i
    rw [bank_val]
    split_ifs
    all_goals first
      | exact ht i
      | subst i
        simp [load, lenBoundT, lenBoundT_putW, product]
  have h := (bounds_of_check matCert (vars C 1 K m n l 0) hb ht).2
  have he : pEval (vars C 1 K m n l 0) wMat = productSweeps m n l K := by
    simp [productSweeps, wMat, pEval, mEval, vars]
    ring
  rw [he] at h
  exact h

theorem sweep_zipP (sub : Bool) : (zipP sub o x y n K).SweepBound (zipSweeps n K) := by
  apply SweepBound.block load_straight finish_straight
  intro M ℓ hℓ
  let C := M + (load x y (entries n K)).size
  have ht := (SweepBound.straight (load_straight (x := x) (y := y)
    (a := entries n K)) M ℓ hℓ).2
  have hb : (load x y (entries n K)).lenBoundT ℓ ≤ bnd (vars C n K 0 0 0 0) ringBank := by
    intro i
    rw [ringBank_val]
    split_ifs
    all_goals first
      | exact ht i
      | subst i
        simp [load, lenBoundT, lenBoundT_putW, entries]
  have h := (bounds_of_check (zipCert sub) (vars C n K 0 0 0 0) hb ht).2
  have he : pEval (vars C n K 0 0 0 0) wAdd = zipSweeps n K := by
    simp [zipSweeps, wAdd, pEval, mEval, vars]
    ring
  rw [he] at h
  exact h

end SigabaNeo.Examples.RegevPKE.Code
