import MxxStd.Examples.RegevPKE.Noise
import MxxStd.Lattices.ProgAlgo.Spec
import MxxStd.Machines.Prog.FixedFrames
import MxxStd.Machines.Prog.CapBound

/-!
# Matrix instructions for the Regev machines

Tapes 0 through 23 are registers. A single block of scratch tapes can be
reused across instructions, even when the destination aliases an operand.
All widths are built into the program as unary templates.
-/

namespace SigabaNeo.Examples.RegevPKE.Code
open SigabaNeo.Tape SigabaNeo.Tape.Prog SigabaNeo.Lattices SigabaNeo.Lattices.Algo
open Cslib Cslib.Probability Matrix
open scoped SigabaNeo.Tape.Prog

abbrev TapeId := Fin 84
abbrev Mem := Store 84
abbrev Program := Tape.Prog 84

def Clean (s : Mem) := ∀ j : TapeId, 24 ≤ j.val → s j = []
theorem Clean.update {s : Mem} (h : Clean s) {i : TapeId} (hi : i.val < 24)
    (w : List Bool) : Clean (Function.update s i w) := by
  intro j hj
  rw [Function.update_of_ne (by intro e; subst j; omega), h j hj]

structure Shape where
  k : ℕ
  count : ℕ
  block : ℕ
  r : ℕ
  s : ℕ
  t : ℕ
  out : ℕ

def product (m n l K : ℕ) : Shape := ⟨K,1,K,m,n,l,m*l*K⟩
def entries (n K : ℕ) : Shape := ⟨K,n,0,0,0,0,0⟩

def load (x y : TapeId) (a : Shape) : Program :=
  prim (.copy 25 x) ⨾ prim (.copy 26 y) ⨾
  putW 27 (List.replicate a.k true) ⨾ putW 28 (List.replicate a.count true) ⨾
  putW 29 (List.replicate a.block true) ⨾ putW 30 (List.replicate a.r true) ⨾
  putW 31 (List.replicate a.s true) ⨾ putW 32 (List.replicate a.t true) ⨾
  putW 33 (List.replicate a.out true)

def initialized (s : Mem) (x y : TapeId) (a : Shape) : Mem :=
  let w := Function.update (Function.update s 25 (s x)) 26 (s y)
  let w := Function.update (Function.update w 27 (List.replicate a.k true)) 28 (List.replicate a.count true)
  let w := Function.update (Function.update w 29 (List.replicate a.block true)) 30 (List.replicate a.r true)
  let w := Function.update (Function.update w 31 (List.replicate a.s true)) 32 (List.replicate a.t true)
  Function.update w 33 (List.replicate a.out true)

def finish (o : TapeId) : Program :=
  prim (.copy o 24) ⨾ XProg.clearsP 24 ((List.finRange 84).filter fun i ↦ 24 ≤ i.val)

def port {j : ℕ} (h : j ≤ 60) (i : Fin j) : TapeId := ⟨24 + i.val, by omega⟩
theorem port_inj {j : ℕ} (h : j ≤ 60) : Function.Injective (port h) :=
  fun _ _ e ↦ Fin.ext (Nat.add_left_cancel (congrArg Fin.val e))

def instruction {j : ℕ} (h : j ≤ 60) (p : Tape.Prog j)
    (o x y : TapeId) (a : Shape) : Program :=
  load x y a ⨾ Prog.map (port h) p ⨾ finish o

def mulP (o x y : TapeId) (m n l K : ℕ) : Program :=
  instruction (by decide : 59 ≤ 60) matMulP o x y (product m n l K)

def zipP (sub : Bool) (o x y : TapeId) (n K : ℕ) : Program :=
  instruction (by decide : 28 ≤ 60) (if sub then subRWP else addRWP) o x y (entries n K)

variable {o x y : TapeId} {s : Mem} {m n l K : ℕ}

private theorem law_instruction {j : ℕ} (h : j ≤ 60) (p : Tape.Prog j)
    (hs : Clean s) (ho : o.val < 24) (hy : y.val < 24) (a : Shape) (v : List Bool)
    (hop : (p.map (port h)).law (initialized s x y a) =
      PMF.pure (Function.update (initialized s x y a) 24 v)) :
    (instruction h p o x y a).law s = PMF.pure (Function.update s o v) := by
  have hload : (load x y a).law s = PMF.pure (initialized s x y a) := by
    have hy' : y ≠ 25 := by intro e; subst y; exact absurd hy (by decide)
    simp [load, law_seq, law_prim, Prim.apply, law_putW, initialized, hy']
  rw [instruction, law_seq_pure hload, law_seq_pure hop, finish, law_seq_pure (law_prim ..),
    law_eq_run_of_coinFree _ (XProg.coinFree_clearsP ..), XProg.run_clearsP]
  congr 1
  funext i
  by_cases hi : 24 ≤ i.val
  · have hio : i ≠ o := by intro e; subst i; omega
    simp [hi, hio, hs i hi]
  · have hne : i ≠ 24 := by omega
    simp only [Prim.apply, Function.update_self, List.mem_filter, List.mem_finRange,
      decide_eq_true_eq, hi, hne, and_false, or_self, ↓reduceIte]
    simp only [initialized, Function.update_apply]
    split_ifs <;> first | rfl | omega

theorem law_mulP (hs : Clean s) (ho : o.val < 24) (hyl : y.val < 24)
    (hx : (s x).length = m*n*K) (hy : (s y).length = n*l*K) :
    (mulP o x y m n l K).law s =
      PMF.pure (Function.update s o (matMulW 1 K m n l (s x) (s y))) := by
  apply law_instruction _ _ hs ho hyl
  let a := initialized s x y (product m n l K)
  let u := port (by decide : 59 ≤ 60)
  have blank (i : Fin 59) (hi : 10 ≤ i.val) : a (u i) = [] := by
    have h : s (u i) = [] := hs _ (by simp [u,port])
    simp [a, initialized, Function.update_apply, u, port, Fin.ext_iff]
    split_ifs <;> first | exact h | omega
  have e := law_matMulP_map (N := 1) (K := K) (m := m) (n := n) (l := l)
    (port_inj (by decide)) a blank
    (by simp [a,initialized,port,product,Fin.ext_iff])
    (by simp [a,initialized,port,product,Fin.ext_iff])
    (by simp [a,initialized,port,product,Fin.ext_iff])
    (by simp [a,initialized,port,product,Fin.ext_iff])
    (by simp [a,initialized,port,product,Fin.ext_iff])
    (by simp [a,initialized,port,product,Fin.ext_iff])
    (by simp [a,initialized,port,product])
    (by simpa [a,u,initialized,port,product,Fin.ext_iff] using hx)
    (by simpa [a,u,initialized,port,product,Fin.ext_iff] using hy)
  have hx' : a (u 1) = s x := by simp [a,u,initialized,port,Fin.ext_iff]
  have hy' : a (u 2) = s y := by simp [a,u,initialized,port,Fin.ext_iff]
  rw [hx',hy'] at e
  exact e

theorem law_zipP (sub : Bool) (hs : Clean s) (ho : o.val < 24) (hyl : y.val < 24)
    (hx : (s x).length = n*K) (hy : (s y).length = n*K) :
    (zipP sub o x y n K).law s =
      PMF.pure (Function.update s o
        (if sub then matSubW 1 K n (s x) (s y) else matAddW 1 K n (s x) (s y))) := by
  apply law_instruction _ _ hs ho hyl
  let a := initialized s x y (entries n K)
  let u := port (by decide : 28 ≤ 60)
  have blank (i : Fin 28) (hi : 5 ≤ i.val) : a (u i) = [] := by
    have h : s (u i) = [] := hs _ (by simp [u,port])
    simp only [a, initialized, entries, Function.update_apply, u, port, Fin.ext_iff,
      List.replicate_zero]
    split_ifs <;> first | rfl | exact h | omega
  have hx' : a (u 1) = s x := by simp [a,u,initialized,port,Fin.ext_iff]
  have hy' : a (u 2) = s y := by simp [a,u,initialized,port,Fin.ext_iff]
  have h3 : (a (u 3)).length = K := by simp [a,u,initialized,port,entries,Fin.ext_iff]
  have h4 : (a (u 4)).length = n*1 := by simp [a,u,initialized,port,entries,Fin.ext_iff]
  have h1 : (a (u 1)).length = n*1*K := by simp [hx',hx]
  have h2 : (a (u 2)).length = n*1*K := by simp [hy',hy]
  cases sub
  · have e := law_matAddP_map (N := 1) (L := n) (port_inj (by decide)) a blank h3 h4 h1 h2
    rw [hx',hy'] at e
    exact e
  · have e := law_matSubP_map (N := 1) (L := n) (port_inj (by decide)) a blank h3 h4 h1 h2
    rw [hx',hy'] at e
    exact e

private theorem checked_instruction {j : ℕ} (h : j ≤ 60) {p : Tape.Prog j}
    (hc : p.Checked 7) (a : Shape) : (instruction h p o x y a).Checked 7 := by
  refine .seq ?_ (.seq (hc.map (port_inj _)) (.seq (.prim _) ?_))
  · unfold load
    repeat' first | apply Checked.seq | apply Checked.prim | apply Checked.putW
  · exact ⟨XProg.wf_clearsP .., by trivial⟩

theorem checked_mulP : (mulP o x y m n l K).Checked 7 :=
  checked_instruction _ ⟨wf_matMulP, .of_noGrow _ noGrow_matMulP (le_of_eq rfl)⟩ _

theorem checked_zipP (sub : Bool) : (zipP sub o x y n K).Checked 7 := by
  apply checked_instruction
  cases sub
  · exact ⟨wf_addRWP, .of_noGrow _ noGrow_addRWP (by decide)⟩
  · exact ⟨wf_subRWP, .of_noGrow _ noGrow_subRWP (by decide)⟩

private theorem det_instruction {j : ℕ} (h : j ≤ 60) {p : Tape.Prog j}
    (hc : p.CoinFree) (a : Shape) : (instruction h p o x y a).CoinFree := by
  refine .seq ?_ (.seq (coinFree_mapP _ hc) (.seq rfl (XProg.coinFree_clearsP ..)))
  unfold load
  repeat' first | apply CoinFree.seq | apply coinFree_putW | rfl

theorem det_mulP : (mulP o x y m n l K).CoinFree :=
  det_instruction _ (p := matMulP) rfl _

theorem det_zipP (sub : Bool) : (zipP sub o x y n K).CoinFree := by
  apply det_instruction
  cases sub <;> rfl

private theorem size_instruction {j : ℕ} (h : j ≤ 60) (p : Tape.Prog j) (a : Shape) :
    (instruction h p o x y a).size =
      60*(a.k+a.count+a.block+a.r+a.s+a.t+a.out)+p.size+2556 := by
  have hf : (finish o).size = 36 + 61*36 := rfl
  simp only [instruction, size_seq, size_map, hf, load, size_putW, List.length_replicate,
    size_prim, Prim.pad]
  ring

theorem size_mulP : (mulP o x y m n l K).size =
    60*(K+1+K+m+n+l+m*l*K)+19366+2556 := by
  rw [mulP, size_instruction, (bounds_matMulP 0).2.2]
  rfl

theorem size_zipP (sub : Bool) : (zipP sub o x y n K).size = 60*(K+n)+2365+2556 := by
  rw [zipP, size_instruction]
  cases sub <;> simp [entries, (bounds_subRWP 0).2.2, (bounds_addRWP 0).2.2]

end SigabaNeo.Examples.RegevPKE.Code
