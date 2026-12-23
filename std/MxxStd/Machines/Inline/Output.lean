import MxxStd.Machines.Inline.InitDefs
import MxxStd.Machines.Prog.FixedBlocks

/-!
# Projecting the output of an inlined machine

Reverse the word and skip equal pairs of bits. The first unequal pair is
the reversed separator. The remaining bits are exactly the original output
in reverse order, even when the output itself contains a separator.
-/

namespace SigabaNeo.Inline

open Cslib SigabaNeo.Tape SigabaNeo.Tape.Prog
open scoped SigabaNeo.Tape.Prog

theorem length_dbl (u : List Bool) : (dbl u).length = 2*u.length := by
  induction u <;> simp [*,Nat.mul_succ]

theorem length_pairOut (o u : List Bool) : (pairOut o u).length = o.length + 2 + 2*u.length := by
  simp [pairOut,length_dbl]
  omega

def skipPair : Prog 4 :=
  prim (.copy 3 1) ⨾ prim (.tail 3) ⨾
    ifBit 1 (ifBit 3 (dropN 2 1) (nop 1)) (dropN 2 1)

def outputP (n : ℕ) : Prog 4 :=
  moveRev n 0 1 2 ⨾ iter 1 skipPair n ⨾ dropN 2 1 ⨾
  prim (.clear 0) ⨾ prim (.clear 2) ⨾ moveRev n 1 0 2

theorem checked_output (n : ℕ) : (outputP n).Checked 0 := by
  have h : skipPair.Checked 0 := .seq (.prim _) (.seq (.prim _)
    (.ifBit _ (.ifBit _ (.dropN ..) (.prim _)) (.dropN ..)))
  exact .seq (.straight (wf_moveRev ..) (loopFree_moveRev ..))
    (.seq (.iter _ h _) (.seq (.dropN ..) (.seq (.prim _) (.seq (.prim _)
      (.straight (wf_moveRev ..) (loopFree_moveRev ..))))))

private theorem run_skip (n : ℕ) (s : Store 4) (u v : List Bool) (hn : u.length ≤ n)
    (hs : s 1 = dbl u ++ true :: false :: v) :
    (iter 1 skipPair n).run s 1 = true :: false :: v := by
  induction n generalizing s u with
  | zero =>
    obtain rfl : u = [] := by simpa using hn
    simpa [iter,run_prim,Prim.apply] using hs
  | succ n ih =>
    rw [iter,run_seq]
    cases u with
    | nil =>
      apply ih _ [] (Nat.zero_le _)
      simp [skipPair,run_ifBit,run_prim,Prim.apply,hs,hd]
    | cons b u =>
      apply ih _ u (by simpa using hn)
      cases b <;> simp [skipPair,run_ifBit,run_prim,Prim.apply,hs,hd,dropN,iter]

theorem law_output (n : ℕ) (o u : List Bool) (h : (pairOut o u).length ≤ n) :
    ((outputP n).law (inputStore 0 (pairOut o u))).map (fun s ↦ s 0) = PMF.pure o := by
  have hf : skipPair.CoinFree := rfl
  have hw : (pairOut o u).reverse = dbl u.reverse ++ true :: false :: o.reverse := by
    simp [pairOut,reverse_dbl]
  have ho : o.length ≤ n := by rw [length_pairOut] at h; omega
  have hu : u.reverse.length ≤ n := by rw [length_pairOut] at h; rw [List.length_reverse]; omega
  rw [outputP,law_seq_pure (law_moveRev _ (by decide) (by decide) (by decide) _ rfl),
    law_seq_pure (law_eq_run_of_coinFree _ (coinFree_iter 1 skipPair hf n) _),
    law_seq_pure (law_dropN ..),law_seq_pure (law_prim ..),law_seq_pure (law_prim ..),
    law_moveRev _ (by decide) (by decide) (by decide) _ (by simp [Prim.apply]),PMF.pure_map]
  have h1 : (inputStore (0 : Fin 4) (pairOut o u)) 1 = [] := rfl
  have h0 : (inputStore (0 : Fin 4) (pairOut o u)) 0 = pairOut o u := rfl
  simp only [h0,h1,List.take_of_length_le h,List.append_nil,hw,Prim.apply]
  rw [Function.update_self]
  simp
  rw [run_skip n _ _ o.reverse hu (Function.update_self ..)]
  simp [List.take_of_length_le (show o.reverse.length ≤ n by simpa using ho)]

noncomputable def outputMachine (n : ℕ) : Machine :=
  (XProg.prog (outputP n)).toMachineT 0 0 n

theorem run_outputMachine {n : ℕ} (o u : List Bool) (h : (pairOut o u).length ≤ n) :
    (outputMachine n).run (pairOut o u) = PMF.pure o := by
  rw [outputMachine,XProg.run_toMachineT (.prog (outputP n)) (checked_output n).wf 0 0 n _ h,
    XProg.law_prog,law_output n o u h]

end SigabaNeo.Inline
