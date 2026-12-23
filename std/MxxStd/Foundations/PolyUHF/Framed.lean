import MxxStd.Foundations.PolyUHF.Program

/-!
# Framing and step bounds for the two polynomial hashes

The literal on tape 4 supplies both the field feedback and the loop bound.
We track its width separately from the longest tape in the symbolic check.
-/

namespace SigabaNeo.Foundations.PolyUHF.Binary

open SigabaNeo.Tape SigabaNeo.Tape.Prog SigabaNeo.Tape.Sym
open scoped Prog

def eK : Fin 4 ↪ Fin 9 := ⟨![0, 1, 4, 5], by decide⟩
def eKey : Fin 4 ↪ Fin 9 := ⟨![0, 2, 4, 5], by decide⟩
def eMsg : Fin 4 ↪ Fin 9 := ⟨![0, 3, 4, 5], by decide⟩
def eF : Fin 3 ↪ Fin 9 := ⟨![1, 4, 5], by decide⟩

/-- Read and discard the parameters, read the key and message, hash, and frame the digest. -/
def program (puf : Bool) (mask : List Bool) : XProg 9 :=
  .seq (.frame eK (.prog Prog.unfrP)) <|
  .seq (.prog (.prim (.clear 1))) <|
  .seq (.frame eKey (.prog Prog.unfrP)) <|
  .seq (.frame eMsg (.prog Prog.unfrP)) <|
  .seq (.seq (.prog (putW 4 mask)) (.prog (core puf))) <|
  .frame eF (.prog Prog.frP)

private theorem read_run (pw k m : List Bool) :
    run (Prog.map eMsg Prog.unfrP)
      (run (Prog.map eKey Prog.unfrP)
        (run (.prim (.clear 1)) (run (Prog.map eK Prog.unfrP)
          (inputStore 0 (encodeTuple [pw, k, m]))))) = regs [] k m [] [] := by
  rw [FramedKit.run_map_unfrP eK.injective _ pw (encodeTuple [k, m])
    (by simp [eK, inputStore, encodeTuple_cons]) (by simp [eK, inputStore]), run_prim]
  rw [FramedKit.run_map_unfrP eKey.injective _ k (encodeTuple [m])
    (by simp [eK, eKey, Prim.apply, inputStore, encodeTuple_cons])
    (by simp [eK, eKey, Prim.apply, inputStore])]
  rw [FramedKit.run_map_unfrP eMsg.injective _ m []
    (by simp [eK, eKey, eMsg, Prim.apply, inputStore, encodeTuple_single])
    (by simp [eK, eKey, eMsg, Prim.apply, inputStore])]
  funext i
  fin_cases i <;> simp [eK, eKey, eMsg, inputStore, Prim.apply, regs]

private theorem frame_run (s : Store 9) (hs : s 5 = []) :
    run (Prog.map eF Prog.frP) s 1 = encodeTuple [s 1] := by
  rw [FramedKit.run_map_frP eF.injective s hs, show eF 0 = 1 from rfl,
    show eF 1 = 4 from rfl, Prog.encodeTuple_single]
  simp

theorem run_program (puf : Bool) (mask pw k m : List Bool) (hk : mask.length ≤ k.length) :
    run (program puf mask).flat (inputStore 0 (encodeTuple [pw, k, m])) 1 =
      encodeTuple [digest puf mask k m] := by
  have hput : Function.update (regs [] k m [] []) 4 mask = regs [] k m mask [] := by
    funext i
    fin_cases i <;> simp [regs]
  obtain ⟨ho, hs⟩ := run_core puf k m mask hk
  simp only [program, XProg.flat, run_seq]
  rw [read_run, run_putW, hput, frame_run _ hs, ho]

theorem wf_program (puf : Bool) (mask : List Bool) : (program puf mask).WF :=
  ⟨Prog.wf_unfrP, trivial, Prog.wf_unfrP, Prog.wf_unfrP,
    ⟨wf_putW 4 mask, wf_of_wfB (by cases puf <;> decide +kernel)⟩, Prog.wf_frP⟩

theorem coinFree_program (puf : Bool) (mask : List Bool) : (program puf mask).CoinFree := by
  unfold program
  exact XProg.coinFree_seq rfl (XProg.coinFree_seq rfl (XProg.coinFree_seq rfl
    (XProg.coinFree_seq rfl (XProg.coinFree_seq (XProg.coinFree_seq
      (XProg.coinFree_prog (coinFree_putW 4 mask)) (by cases puf <;> rfl)) rfl))))

/-- Two symbolic variables, the longest tape and the width of the feedback word. -/
private def frameSizes : Asg :=
  [pTop, pTop, pTop, pTop, [([0, 1], 1)], pTop, pTop, pTop, pTop]

private def sweeps (puf : Bool) : Poly :=
  if puf then [([], 16), ([0, 1], 25), ([0, 2], 11)]
  else [([], 6), ([0, 1], 14), ([0, 2], 11)]

private theorem core_checked (puf : Bool) : check 6 (core puf) frameSizes [] (sweeps puf) = true := by
  cases puf <;> decide +kernel

def workload (puf : Bool) (n : ℕ) : ℕ :=
  if puf then 16 + 25 * n + 11 * n ^ 2 else 6 + 14 * n + 11 * n ^ 2

private theorem eval_sweeps (puf : Bool) (M n : ℕ) :
    pEval [M, n] (sweeps puf) = workload puf n := by
  cases puf <;> simp [sweeps, workload, pEval, mEval] <;> ring

def hashT (puf : Bool) (n M : ℕ) : ℕ :=
  (n + 1) * (2 * (M + (n + 1)) + 5) + (2 * M + 3) * workload puf n

private theorem hash_xubp (puf : Bool) (mask : List Bool) (M : ℕ) (hn : mask.length ≤ M) :
    FramedKit.XUBP (.seq (.prog (putW 4 mask)) (.prog (core puf))) M
      (hashT puf mask.length M) M := by
  intro ℓ hℓ
  have ht := timeBoundT_le_pcount _ (loopFree_putW 4 mask) ℓ hℓ
  rw [pcount_putW] at ht
  have hb : Function.update ℓ 4 mask.length ≤ bnd [M, mask.length] frameSizes := by
    intro i
    have hi := hℓ i
    fin_cases i <;> simp [bnd, frameSizes, aGet, pTop, pEval, mEval] <;> exact hi
  have hM : ∀ i, Function.update ℓ 4 mask.length i ≤ top [M, mask.length] := by
    intro i
    by_cases h : i = 4
    · simpa [h, top] using hn
    · simpa [h, top] using hℓ i
  obtain ⟨-, hl, hc⟩ := bounds_of_check (core_checked puf) [M, mask.length] hb hM
  rw [eval_sweeps] at hc
  change timeBoundT (putW 4 mask) ℓ + timeBoundT (core puf) (lenBoundT (putW 4 mask) ℓ) ≤
      hashT puf mask.length M ∧ ∀ i, lenBoundT (core puf) (lenBoundT (putW 4 mask) ℓ) i ≤ M
  rw [lenBoundT_putW]
  exact ⟨Nat.add_le_add ht hc, hl⟩

def bodyT (puf : Bool) (n L : ℕ) : ℕ :=
  Prog.unfrT L + (2 * (2 * L + 1) + 3) + Prog.unfrT (2 * L) + Prog.unfrT (4 * L) +
    hashT puf n (8 * L) + Prog.frT (8 * L)

/-- Clock for an n-bit feedback word and at most L bits of framed input. -/
def clock (puf : Bool) (n L : ℕ) : ℕ :=
  (2 * L + 2) + bodyT puf n L + (2 * (3 * (8 * L) + 1) + 2)

theorem time_le_clock (puf : Bool) (mask : List Bool) (L : ℕ) (hn : mask.length ≤ L) :
    XProg.totalTimeT (program puf mask) 0 1 L ≤ clock puf mask.length L := by
  apply FramedKit.totalTimeT_le (p := program puf mask) (T := bodyT puf mask.length L)
    (M' := 3 * (8 * L) + 1)
  have h₁ := FramedKit.xubp_frame eK (FramedKit.xubp_prog (Prog.ubp_unfrP L)) (by omega)
  have h₂ := FramedKit.xubp_prog (k := 9) (Prog.ubp_prim0 (.clear 1) rfl (2 * L))
  have h₃ := FramedKit.xubp_frame eKey (FramedKit.xubp_prog (Prog.ubp_unfrP (2 * L))) (by omega)
  have h₄ := FramedKit.xubp_frame eMsg (FramedKit.xubp_prog (Prog.ubp_unfrP (2 * (2 * L))))
    (by omega)
  have h₅ := hash_xubp puf mask (2 * (2 * (2 * L))) (by omega)
  have h₆ := FramedKit.xubp_frame eF (FramedKit.xubp_prog (Prog.ubp_frP (2 * (2 * (2 * L)))))
    (by omega)
  have h := h₁.seq (h₂.seq (h₃.seq (h₄.seq (h₅.seq h₆))))
  refine h.mono (le_of_eq ?_) (le_of_eq (by ring))
  simp only [bodyT]
  ring_nf

/-- State count before adding the loader and output states. Each literal bit costs 60 states. -/
theorem program_size (puf : Bool) (mask : List Bool) :
    (program puf mask).size = 60 * mask.length + (if puf then 3098 else 2478) := by
  simp only [program, XProg.size_seq, XProg.size_frame, XProg.size_prog, size_putW]
  have hc : (core puf).size = if puf then 1532 else 912 := by cases puf <;> decide +kernel
  rw [hc, show Prog.unfrP.size = 377 by decide +kernel, show Prog.frP.size = 363 by decide +kernel,
    show (Prog.prim (.clear (1 : Fin 9))).size = 36 from rfl]
  split <;> omega

theorem clock_eq (puf : Bool) (n L : ℕ) :
    clock puf n L = 1956 * L ^ 2 + 694 * L + 75 + hashT puf n (8 * L) := by
  unfold clock bodyT Prog.unfrT Prog.frT
  ring

end SigabaNeo.Foundations.PolyUHF.Binary
