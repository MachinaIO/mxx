import MxxStd.Machines.Prog.BoundedLoops
import MxxStd.Machines.Prog.Lookup
import MxxStd.Machines.Prog.FrameIO
import MxxStd.Machines.Prog.Sample

/-!
# Fixed-width blocks in tape programs

The same straight-line macros are useful in algorithm machines and in
inlined oracle routines. State counts are exact. Bounds on loops are carried
along with well-formedness so that `BoundedLoops.resources` applies directly.
-/

namespace SigabaNeo.Tape.Prog

open Cslib Cslib.Probability SigabaNeo.Encode
variable {k j d : ℕ} {p q : Prog k}

/-- A well-formed program in the fragment with bounded loop degree. -/
structure Checked (p : Prog k) (d : ℕ) : Prop where
  wf : p.WF
  loops : p.BoundedLoops d

theorem Checked.straight (wf : p.WF) (h : p.LoopFree) : p.Checked d :=
  ⟨wf, .straight h⟩

theorem Checked.prim (a : Prim k) : (Prog.prim a).Checked d := ⟨trivial, trivial⟩
theorem Checked.coin (i : Fin k) : (Prog.coin i).Checked d := ⟨trivial, trivial⟩
theorem Checked.seq (a : p.Checked d) (b : q.Checked d) : (Prog.seq p q).Checked d :=
  ⟨⟨a.wf,b.wf⟩, ⟨a.loops,b.loops⟩⟩
theorem Checked.ifBit (i : Fin k) (a : p.Checked d) (b : q.Checked d) :
    (Prog.ifBit i p q).Checked d := ⟨⟨a.wf,b.wf⟩, ⟨a.loops,b.loops⟩⟩
theorem Checked.ifBlank (i : Fin k) (a : p.Checked d) (b : q.Checked d) :
    (Prog.ifBlank i p q).Checked d := ⟨⟨a.wf,b.wf⟩, ⟨a.loops,b.loops⟩⟩
theorem Checked.map {f : Fin k → Fin j} (h : p.Checked d) (hf : Function.Injective f) :
    (Prog.map f p).Checked d := ⟨h.wf.map hf, h.loops.map f p⟩

theorem Checked.iter (z : Fin k) (hp : p.Checked d) : ∀ n, (Prog.iter z p n).Checked d
  | 0 => .prim _
  | n+1 => hp.seq (Checked.iter z hp n)

theorem Checked.putW (i : Fin k) (w : List Bool) : (Prog.putW i w).Checked d :=
  .straight (wf_putW i w) (loopFree_putW i w)

theorem Checked.appendP (i j : Fin k) (n : ℕ) : (Prog.appendP i j n).Checked d :=
  .straight (wf_appendP i j n) (loopFree_appendP i j n)

theorem Checked.dropN (n : ℕ) (i : Fin k) : (Prog.dropN n i).Checked d :=
  .straight (wf_dropN n i) (loopFree_dropN n i)

theorem CoinFree.seq (hp : p.CoinFree) (hq : q.CoinFree) : (seq p q).CoinFree :=
  Bool.and_eq_true_iff.mpr ⟨hp,hq⟩

theorem CoinFree.ifBit (i : Fin k) (hp : p.CoinFree) (hq : q.CoinFree) :
    (ifBit i p q).CoinFree := Bool.and_eq_true_iff.mpr ⟨hp,hq⟩

theorem coinFree_dropN (n : ℕ) (i : Fin k) : (dropN n i).CoinFree :=
  coinFree_iter i (prim (.tail i)) rfl n

theorem size_putW (i : Fin k) (w : List Bool) : (putW i w).size = 60*w.length + 36 := by
  induction w <;> simp [putW, Prim.pad, *]
  omega

theorem size_appendP (i j : Fin k) (n : ℕ) : (appendP i j n).size = 96*n + 36 := by
  induction n <;> simp [appendP, Prim.pad, *]
  omega

theorem law_putW (i : Fin k) (w : List Bool) (s : Store k) :
    (putW i w).law s = PMF.pure (Function.update s i w) := by
  rw [law_eq_run_of_coinFree _ (coinFree_putW i w), run_putW]

theorem law_appendP {i j : Fin k} (h : i ≠ j) (n : ℕ) (s : Store k) :
    (appendP i j n).law s =
      PMF.pure (Function.update (Function.update s i (s i ++ (s j).take n)) j ((s j).drop n)) := by
  rw [law_eq_run_of_coinFree _ (coinFree_appendP i j n), run_appendP h]

/-- Append a constant without first clearing the destination. -/
def writeTail (i : Fin k) : List Bool → Prog k
  | [] => prim (.copy i i)
  | b :: w => seq (prim (.snoc i b)) (writeTail i w)

theorem Checked.writeTail (i : Fin k) : ∀ w, (Prog.writeTail i w).Checked d
  | [] => .prim _
  | _ :: w => .seq (.prim _) (Checked.writeTail i w)

theorem size_writeTail (i : Fin k) (w : List Bool) :
    (writeTail i w).size = 60*w.length + 36 := by
  induction w <;> simp [writeTail, Prim.pad, *]
  omega

theorem law_writeTail (i : Fin k) (w : List Bool) (s : Store k) :
    (writeTail i w).law s = PMF.pure (Function.update s i (s i ++ w)) := by
  induction w generalizing s with
  | nil => simp [writeTail, law_prim, Prim.apply]
  | cons b w ih => simp [writeTail, law_seq, law_prim, Prim.apply, ih]

/-- Append one of two literal words with equal probability. Tape `c` is scratch. -/
def drawWord (o c : Fin k) (f : Bool → List Bool) : Prog k :=
  coin c ⨾ ifBit c (writeTail o (f true)) (writeTail o (f false)) ⨾ prim (.clear c)

theorem Checked.drawWord (o c : Fin k) (f : Bool → List Bool) :
    (Prog.drawWord o c f).Checked d :=
  .seq (.coin _) (.seq (.ifBit _ (.writeTail ..) (.writeTail ..)) (.prim _))

theorem law_drawWord {o c : Fin k} (h : o ≠ c) (f : Bool → List Bool)
    (s : Store k) (hs : s c = []) :
    (drawWord o c f).law s = (PMF.uniformOfFintype Bool).map
      (fun b ↦ Function.update s o (s o ++ f b)) := by
  have coinLaw : (coin c).law s = (PMF.uniformOfFintype Bool).map
      (fun b ↦ Function.update s c [b]) := XProg.law_coin c s
  rw [drawWord, law_seq, coinLaw, PMF.bind_map]
  change _ = (PMF.uniformOfFintype Bool).bind _
  congr 1
  funext b
  cases b <;> simp [law_seq, law_ifBit, law_prim, Prim.apply, law_writeTail, h,
    Function.update_comm h, ← hs]

/-- Execute independent draws, concatenating their outputs. -/
theorem law_repeat_append {o c : Fin k} (h : o ≠ c) {μ : PMF (List Bool)}
    (hp : ∀ s : Store k, s c = [] →
      p.law s = μ.map (fun w ↦ Function.update s o (s o ++ w))) (n : ℕ)
    (s : Store k) (hs : s c = []) :
    (iter o p n).law s = (catPow μ n).map (fun w ↦ Function.update s o (s o ++ w)) := by
  induction n generalizing s with
  | zero => simp [iter, law_prim, Prim.apply]
  | succ n ih =>
    rw [iter, law_seq, hp s hs, PMF.bind_map, catPow_succ', PMF.map_bind]
    congr 1
    funext w
    rw [Function.comp_apply, ih _ (by simp [Ne.symm h, hs]), PMF.map_comp]
    simp [Function.comp_def]

/-- A binary draw repeated `n` times. -/
def drawMany (o c : Fin k) (f : Bool → List Bool) (n : ℕ) :=
  iter o (drawWord o c f) n

theorem Checked.drawMany (o c : Fin k) (f : Bool → List Bool) (n : ℕ) :
    (Prog.drawMany o c f n).Checked d := .iter _ (.drawWord ..) _

theorem law_drawMany {o c : Fin k} (h : o ≠ c) (f : Bool → List Bool) (n : ℕ)
    (s : Store k) (hs : s c = []) :
    (drawMany o c f n).law s = (catPow ((PMF.uniformOfFintype Bool).map f) n).map
      (fun w ↦ Function.update s o (s o ++ w)) := by
  apply law_repeat_append h _ n s hs
  intro t ht
  rw [law_drawWord h f t ht, PMF.map_comp]
  rfl

theorem law_fairBits {o c : Fin k} (h : o ≠ c) (n : ℕ) (s : Store k) (hs : s c = []) :
    (drawMany o c (fun b ↦ [b]) n).law s = (BitString.uniformList n).map
      (fun w ↦ Function.update s o (s o ++ w)) := by
  rw [law_drawMany h _ n s hs, ← XProg.uniformList_one, catPow_uniformList, mul_one]

end SigabaNeo.Tape.Prog
