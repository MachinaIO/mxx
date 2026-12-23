import MxxStd.Examples.RegevPKE.Bounded
import MxxStd.Machines.Inline.ProgRoutine
import MxxStd.Machines.Inline.InitCost

/-!
# The state tape and its fixed-width records

The header is the challenge flag, the public key and the expanded matrix.
A cache record is a padded raw query followed by a matrix. A final one bit
before zero padding distinguishes variable-length keys, including the
empty word and words ending in zero. Only occupied slots are stored.
-/

namespace SigabaNeo.Examples.RegevPKE.Handler
open SigabaNeo.Tape SigabaNeo.Tape.Prog SigabaNeo.Inline SigabaNeo.DSL
open Cslib Cslib.Probability Code ROM CPA
open scoped SigabaNeo.Tape.Prog

variable {κ : ℕ}

def keyBlock (t : ℕ) (w : Bits) := (w ++ [true] ++ List.replicate t false).take (t+1)

theorem keyBlock_length (t : ℕ) (w : Bits) : (keyBlock t w).length = t+1 := by
  simp only [keyBlock,List.length_take,List.length_append,List.length_cons,List.length_nil,
    List.length_replicate]
  omega

private theorem unpad (n : ℕ) (w : Bits) :
    (List.replicate n false ++ true :: w).dropWhile (!·) = true :: w := by
  induction n with
  | zero => simp
  | succ n ih => simp [List.replicate_succ,ih]

theorem keyBlock_inj {x y : Bits} {t : ℕ} (hx : x.length ≤ t) (hy : y.length ≤ t) :
    keyBlock t x = keyBlock t y ↔ x = y := by
  have h (w : Bits) (hw : w.length ≤ t) :
      (keyBlock t w).reverse.dropWhile (!·) = true :: w.reverse := by
    rw [keyBlock,List.take_append,List.take_of_length_le (by simp; omega),List.take_replicate,
      List.reverse_append,List.reverse_replicate,List.reverse_append]
    exact unpad _ _
  exact ⟨fun he ↦ List.reverse_injective (List.cons.inj
    ((h x hx).symm.trans ((congrArg (fun u : Bits ↦ u.reverse.dropWhile (!·)) he).trans
      (h y hy)))).2,by rintro rfl; rfl⟩

def slotSize (κ : ℕ) := budget κ + 1 + matrixBits κ
def slots : History κ → Bits
  | [] => []
  | (x,A)::t => keyBlock (budget κ) x ++ (matrix A ++ slots t)

def keySize (κ : ℕ) := κ + rows κ * width κ
def headerSize (κ : ℕ) := 1 + keySize κ + matrixBits κ
def header (ρ : Seed κ) (p : Pair κ) (spent : Bool) : Bits := spent :: (pk ρ p ++ matrix p.1)
def encode (ρ : Seed κ) (p : Pair κ) (s : Session κ) := header ρ p s.spent ++ slots s.cache

def stateBound (κ : ℕ) := headerSize κ + budget κ * slotSize κ
def workspace (κ : ℕ) := budget κ + stateBound κ

theorem matrix_pos (κ : ℕ) : 0 < matrixBits κ :=
  Nat.mul_pos (Nat.mul_pos (rows_pos _) (dim_pos _)) (by have := width_ge κ; omega)

theorem matrix_nonempty (A : ArrayA κ) : matrix A ≠ [] := by
  have h : (matrix A).length = matrixBits κ := matrix_length A
  exact List.ne_nil_of_length_pos (h.symm ▸ matrix_pos κ)

theorem length_pk (ρ : Seed κ) (p : Pair κ) : (pk ρ p).length = keySize κ := by
  simp [pk,publicKey,keySize]

theorem length_header (ρ : Seed κ) (p : Pair κ) (v : Bool) :
    (header ρ p v).length = headerSize κ := by
  simp only [header,List.length_cons,List.length_append,length_pk,matrix_length,headerSize,
    matrixBits]
  omega

theorem length_slots (l : History κ) : (slots l).length = l.length * slotSize κ := by
  induction l with
  | nil => simp [slots]
  | cons e l ih =>
    obtain ⟨x,A⟩ := e
    simp only [slots, List.length_append,keyBlock_length,matrix_length,ih,List.length_cons,
      Nat.succ_mul,slotSize,matrixBits]
    omega

theorem take_slots (l : History κ) (n : ℕ) :
    (slots l).take (n*slotSize κ) = slots (l.take n) := by
  induction n generalizing l with
  | zero => simp [slots]
  | succ n ih =>
    cases l with
    | nil => simp [slots]
    | cons e l =>
      obtain ⟨x,A⟩ := e
      have he : (keyBlock (budget κ) x ++ matrix A).length = slotSize κ := by
        rw [List.length_append,keyBlock_length,matrix_length]
        rfl
      rw [slots,← List.append_assoc,List.take_append,he,Nat.succ_mul,
        List.take_of_length_le (he.le.trans (Nat.le_add_left ..)),Nat.add_sub_cancel,ih]
      simp [slots]

theorem encode_length (ρ : Seed κ) (p : Pair κ) {s : Session κ} (hs : CPA.Fits s) :
    (encode ρ p s).length ≤ stateBound κ := by
  rw [encode,List.length_append,length_header,length_slots]
  exact Nat.add_le_add_left (Nat.mul_le_mul_right _ hs.1) _

theorem encode_fields (ρ : Seed κ) (p : Pair κ) (s : Session κ) :
    encode ρ p s = s.spent :: (List.ofFn ρ ++ (vector p.2 ++ (matrix p.1 ++ slots s.cache))) := by
  simp [encode,header,pk,publicKey]

theorem encode_initial (ρ : Seed κ) (p : Pair κ) :
    encode ρ p {} = false :: (List.ofFn ρ ++ (vector p.2 ++ matrix p.1)) := by
  simp [encode_fields,slots]

/-- The inline ABI preserves the request and clears all workspace tapes. -/
def frame (x a v : Bits) : Mem := layout (m := 81) x a v

def wipe : Code.Program := XProg.clearsP 3 ((List.finRange 84).filter fun i ↦ 3 < i.val)

theorem checked_wipe {d : ℕ} : wipe.Checked d := by
  have h (t : TapeId) (ts : List TapeId) : (XProg.clearsP t ts).Checked d := by
    induction ts generalizing t with
    | nil => exact .prim _
    | cons i ts ih => exact .seq (.prim _) (ih i)
  exact h _ _

theorem law_wipe (s : Mem) : wipe.law s = PMF.pure (frame (s 0) (s 1) (s 2)) := by
  unfold wipe
  rw [law_eq_run_of_coinFree _ (XProg.coinFree_clearsP ..),XProg.run_clearsP]
  congr 1
  funext i
  simp only [List.mem_filter,List.mem_finRange,true_and,decide_eq_true_eq,frame,layout]
  split_ifs <;> first | rfl | omega | (congr 1; omega)

end SigabaNeo.Examples.RegevPKE.Handler
