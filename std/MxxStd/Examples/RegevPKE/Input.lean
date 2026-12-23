import MxxStd.Examples.RegevPKE.Registry
import MxxStd.Examples.RegevPKE.Words
import MxxStd.Lattices.RingLWEWord

/-!
# From the registered instance to rows of variable-length bit strings

At ring degree one the expansion of a module matrix has a single scalar per
block. We retain the nested frames of the registry until the parsing step.
-/

namespace SigabaNeo.Examples.RegevPKE.Loader
open SigabaNeo.Tape SigabaNeo.Tape.Prog SigabaNeo.Lattices SigabaNeo.Lattices.RingLWEWord
open Cslib Cslib.Probability
open Turing.MultiTapeTM (frame)
open scoped SigabaNeo.Tape.Prog

variable {m n K : ℕ}

abbrev Field := List Bool
def entries (v : Vec n K) : List Field := List.ofFn fun i ↦ (v i).val.bits
def records (A : Mat m n K) : List (List Field) := (List.ofFn (fun i ↦ (A i : Vec n K))).map entries

private theorem singleton_axis {α : Type} (f : Fin (m*1) → α) :
    List.ofFn f = List.ofFn (fun i : Fin m ↦ f (finProdFinEquiv (i,(0 : Fin 1)))) := by
  apply List.ext_getElem (by simp)
  intro i hi hj
  rw [List.getElem_ofFn,List.getElem_ofFn]
  exact congrArg f (Fin.ext (by simp [finProdFinEquiv_apply_val]))

theorem input_eq (p : Public m n K) :
    instanceWord p = frame ((records p.1).flatMap FPS.rowW) ++ (entries p.2).flatMap frame := by
  let M := Crypto.expandModuleMatrix (embedMatrix m n K p.1)
  let b := Crypto.flattenPolyVec (embedVector m K p.2)
  let rs := List.ofFn fun i : Fin (m*1) ↦ List.ofFn fun j : Fin (n*1) ↦ (M i j).val
  let vs := List.ofFn fun i : Fin (m*1) ↦ (b i).val
  have he : instanceWord p = frame ((rs.map (List.map Nat.bits)).flatMap FPS.rowW) ++
      (vs.map Nat.bits).flatMap frame := by
    simp only [instanceWord,Crypto.ModuleLWE.encodeSample,Turing.MultiTapeTM.encPair_apply,
      Crypto.ModuleSIS.encodeMatrix,Crypto.SIS.encodeMatrix,List.flatMap_map,FPS.rowW]
    rfl
  have hm : rs.map (List.map Nat.bits) = records p.1 := by
    unfold rs records
    rw [singleton_axis,List.map_ofFn,List.map_ofFn]
    congr 1
    funext i
    simp only [Function.comp_apply,M,singleton_axis,List.map_ofFn,entries]
    congr 1
    funext j
    rw [Function.comp_apply,Crypto.expandModuleMatrix_apply]
    rfl
  have hv : vs.map Nat.bits = entries p.2 := by
    unfold vs entries
    rw [singleton_axis,List.map_ofFn]
    congr 1
    funext i
    simp [b,Crypto.flattenPolyVec,embedVector]
  rw [he,hm,hv]

theorem short_fields (v : Vec n K) : ∀ u ∈ entries v, u.length ≤ K := by
  intro u hu
  obtain ⟨i,rfl⟩ := List.mem_ofFn.mp hu
  exact length_bits_le (v i).val_lt

theorem short_rows (A : Mat m n K) : ∀ r ∈ records A, ∀ u ∈ r, u.length ≤ K := by
  intro r hr
  obtain ⟨v,_,rfl⟩ := List.mem_map.mp hr
  exact short_fields v

def emit (K : ℕ) (us : List Field) := us.flatMap (encE false K)

theorem length_emit (us : List Field) (hs : ∀ u ∈ us, u.length ≤ K) :
    (emit K us).length = us.length * K := by
  induction us with
  | nil => simp [emit]
  | cons u us ih =>
    change (encE false K u ++ emit K us).length = _
    rw [List.length_append,length_encE _ (hs u List.mem_cons_self),
      ih (fun w hw ↦ hs w (List.mem_cons_of_mem _ hw)),List.length_cons,Nat.succ_mul,add_comm]

theorem emit_entries (v : Vec n K) : emit K (entries v) = vector v := by
  rw [emit,entries,vector_flat,List.ofFn_eq_map,List.ofFn_eq_map,List.flatMap_map,List.flatMap_map]
  congr 1
  funext i
  exact encE_false_bits (v i)

theorem emit_records (A : Mat m n K) : (records A).flatMap (emit K) = matrix A := by
  rw [records,List.flatMap_map,matrix_flat]
  exact congrArg (fun f ↦ (List.ofFn A).flatMap f) (funext emit_entries)

def maxInput (m n K : ℕ) := 2*(m*(2*(n*(2*K+1))+1))+1 + m*(2*K+1)

theorem length_input (p : Public m n K) : (instanceWord p).length ≤ maxInput m n K := by
  have fs (n : ℕ) (v : Vec n K) : ((entries v).flatMap frame).length ≤ n*(2*K+1) := by
    have h := length_flatMap_le frame (2*K+1) (entries v) fun u hu ↦ by
      rw [RingLWEWord.length_frame]
      exact Nat.add_le_add_right (Nat.mul_le_mul_left _ (short_fields v u hu)) _
    simpa [entries] using h
  have rs := length_flatMap_le FPS.rowW (2*(n*(2*K+1))+1) (records p.1) fun r hr ↦ by
    obtain ⟨v,_,rfl⟩ := List.mem_map.mp hr
    rw [FPS.rowW,RingLWEWord.length_frame]
    exact Nat.add_le_add_right (Nat.mul_le_mul_left _ (fs n v)) _
  rw [show (records p.1).length = m by simp [records]] at rs
  rw [input_eq,List.length_append,RingLWEWord.length_frame,maxInput]
  exact Nat.add_le_add (Nat.add_le_add_right (Nat.mul_le_mul_left _ rs) _) (fs _ p.2)

end SigabaNeo.Examples.RegevPKE.Loader
