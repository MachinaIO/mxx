import MxxStd.Examples.RegevPKE.Storage

/-!
# A bounded lookup on tape

The scan consumes a copy of the table on tape 18 and compares each stored
key with tape 17. The result on tape 1 is empty on a miss. The continuation
for the next slot occurs only in the unequal branch, so unrolling the scan
adds one copy of the slot instructions per slot.
-/

namespace SigabaNeo.Examples.RegevPKE.Handler
open SigabaNeo.Tape SigabaNeo.Tape.Prog SigabaNeo.Inline SigabaNeo.DSL
open Cslib Cslib.Probability Code ROM CPA
open scoped SigabaNeo.Tape.Prog

variable {κ : ℕ}

def scan (κ : ℕ) : ℕ → Code.Program
  | 0 => prim (.copy 1 1)
  | n+1 => ifBlank 18 (prim (.copy 1 1))
    (prim (.clear 19) ⨾ appendP 19 18 (budget κ+1) ⨾ prim (.eq 19 17 20) ⨾
     ifBit 20 (appendP 1 18 (matrixBits κ)) (dropN (matrixBits κ) 18 ⨾ scan κ n))

theorem checked_scan (n : ℕ) {d : ℕ} : (scan κ n).Checked d := by
  induction n with
  | zero => exact .prim _
  | succ n ih => exact .ifBlank _ (.prim _) (.seq (.prim _) (.seq (.appendP ..)
      (.seq (.prim _) (.ifBit _ (.appendP ..) (.seq (.dropN ..) ih)))))

def lookupWord (l : History κ) (x : Bits) :=
  ((l.lookup x).map matrix).getD []

structure Found (s t : Mem) (w : Bits) : Prop where
  q : t 0 = s 0
  a : t 1 = w
  state : t 2 = s 2
  cache : t 6 = s 6
  coin : t 7 = s 7
  key : t 17 = s 17

private theorem empty_scan {n : ℕ} {s : Mem} (h : s 18 = []) :
    (scan κ n).law s = PMF.pure s := by
  cases n <;> simp [scan,law_ifBlank,h,law_prim,Prim.apply]

private theorem slots_ne_nil {x : Bits} {A : ArrayA κ} {l : History κ} :
    slots ((x,A)::l) ≠ [] := by
  have h : matrix A ≠ [] := matrix_nonempty A
  simp [slots,h]

set_option maxHeartbeats 600000 in
theorem scan_spec (n : ℕ) (l : History κ) (x : Bits) (s : Mem)
    (hn : l.length ≤ n) (hw : ∀ e ∈ l, e.1.length ≤ budget κ)
    (hx : x.length ≤ budget κ) (h1 : s 1 = [])
    (h17 : s 17 = keyBlock (budget κ) x) (h18 : s 18 = slots l)
    (t : Mem) (ht : t ∈ ((scan κ n).law s).support) : Found s t (lookupWord l x) := by
  induction l generalizing n s with
  | nil =>
    rw [empty_scan h18,PMF.mem_support_pure_iff] at ht
    subst t
    exact ⟨rfl,h1,rfl,rfl,rfl,rfl⟩
  | cons e l ih =>
    obtain ⟨y,A⟩ := e
    cases n with
    | zero => simp at hn
    | succ n =>
      have hy := hw (y,A) (List.mem_cons_self ..)
      have hm : (matrix A).length = matrixBits κ := matrix_length _
      have hk := keyBlock_length (budget κ) y
      rw [scan,law_ifBlank,ite_eq_right (by rw [h18]; exact slots_ne_nil),
        law_seq_pure (law_prim ..),law_seq_pure (law_appendP (by decide) ..),
        law_seq_pure (law_prim ..),law_ifBit] at ht
      rw [slots] at h18
      simp [Prim.apply,h18,h17,List.take_left' hk,List.drop_left' hk,
        keyBlock_inj hy hx] at ht
      by_cases he : y = x
      · subst y
        simp [law_appendP (show (1:TapeId) ≠ 18 by decide),PMF.pure_apply,h1,
          List.take_left' hm] at ht
        subst t
        constructor <;> simp [lookupWord,List.lookup]
      · rw [ite_eq_right he,law_seq_pure (law_dropN ..)] at ht
        have hr := ih n _ (by simpa using hn)
          (fun e h ↦ hw e (List.mem_cons_of_mem _ h)) (by simp [h1]) (by simp [h17])
          (by simp [List.drop_left' hm]) ht
        have hne : (x == y) = false := by simpa using Ne.symm he
        rcases hr with ⟨hq,ha,hs,hc,hf,hk'⟩
        exact ⟨by simpa using hq,by simpa [lookupWord,List.lookup,hne] using ha,
          by simpa using hs,by simpa using hc,by simpa using hf,by simpa using hk'⟩

theorem size_scan (n : ℕ) :
    (scan κ n).size = n * (96*(budget κ+1)+132*matrixBits κ+218) + 36 := by
  induction n with
  | zero => simp [scan,Prim.pad]
  | succ n ih =>
    simp only [scan,size_ifBlank,size_prim,Prim.pad,size_seq,size_appendP,size_ifBit,
      size_dropN,ih,Nat.succ_mul]
    omega

end SigabaNeo.Examples.RegevPKE.Handler
