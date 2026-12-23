import MxxStd.Examples.RegevPKE.Input
import MxxStd.Machines.Prog.FixedBlocks

/-!
# Reading every coefficient of a decision instance

The standard frame parser already knows how to advance between its three
frame levels. Starting it in emit-all mode also emits the noninitial entries
of a matrix row. This is necessary here since the public matrix has many
columns even though the ring degree is one.
-/

namespace SigabaNeo.Examples.RegevPKE.Loader
open SigabaNeo.Tape SigabaNeo.Tape.Prog SigabaNeo.Lattices SigabaNeo.Lattices.RingLWEWord
open Cslib Cslib.Probability
open Turing.MultiTapeTM (frame)
open scoped SigabaNeo.Tape.Prog

variable {m n K : ℕ}

private def allFields (t O : Field) : FPS := { FPS.init t O with all := true }

private def push (O w : Field) := (O ++ w).drop w.length

private theorem push_push (O w v : Field) : push (push O w) v = push O (w ++ v) := by
  unfold push
  rw [drop_shift _ _ _ (le_refl _),List.length_append,List.append_assoc]

private theorem parse_row (t O : Field) (r : List Field)
    (hr : ∀ u ∈ r, u.length ≤ t.length) :
    (FPS.rowW r).foldl (FPS.l2 false t) (allFields t O) =
      allFields t (push O (emit t.length r)) := by
  rw [FPS.rowW,FPS.foldl_l2_frame _ _ _ _ rfl,FPS.foldl_l3_all _ _ _ hr _ rfl rfl rfl rfl,
    push,length_emit _ hr]
  rfl

private theorem parse_rows (t O : Field) (rs : List (List Field))
    (hr : ∀ r ∈ rs, ∀ u ∈ r, u.length ≤ t.length) :
    (rs.flatMap FPS.rowW).foldl (FPS.l2 false t) (allFields t O) =
      allFields t (push O (rs.flatMap (emit t.length))) := by
  induction rs generalizing O with
  | nil => simp [push]
  | cons r rs ih =>
    rw [List.flatMap_cons,List.foldl_append,parse_row t O r (hr _ List.mem_cons_self),
      ih _ (fun u hu ↦ hr u (List.mem_cons_of_mem _ hu)),List.flatMap_cons,push_push]

private theorem parse_tail (t w : Field) (a : FPS) (ha : a.dn = true) :
    w.foldl (FPS.step false t) a = w.foldl (FPS.l3 false t) a := by
  induction w generalizing a with
  | nil => rfl
  | cons b w ih =>
    rw [List.foldl_cons,List.foldl_cons,FPS.step,ite_eq_left ha]
    exact ih _ (by simpa using ha)

private theorem parse_word (t O : Field) (rs : List (List Field)) (us : List Field)
    (hr : ∀ r ∈ rs, ∀ u ∈ r, u.length ≤ t.length) (hu : ∀ u ∈ us, u.length ≤ t.length) :
    ((frame (rs.flatMap FPS.rowW) ++ us.flatMap frame).foldl
      (FPS.step false t) (allFields t O)).O =
        push O (rs.flatMap (emit t.length) ++ emit t.length us) := by
  rw [List.foldl_append,FPS.foldl_step_frame _ _ _ _ rfl rfl,parse_rows t O rs hr,
    parse_tail _ _ _ rfl,FPS.foldl_l3_all _ _ _ hu _ rfl rfl rfl rfl,←push_push]
  conv => rhs; rw [push,length_emit _ hu]
  rfl

def parseP (K L : ℕ) : Prog 13 := setupP K L ⨾ setConst 10 [true] ⨾ coreP false

def parsed (K L : ℕ) (w : Field) : Store 13 :=
  let t := List.replicate K false
  fpSt t [] [] [] (w.foldl (FPS.step false t) (allFields t (List.replicate L false ++ [true])))

private theorem run_all (t w O : Field) :
    (coreP false).run (fpSt t w [] [] ⟨false,false,false,false,true,true,false,[],O⟩) =
      fpSt t [] [] [] (w.foldl (FPS.step false t) (allFields t ((O ++ [true]).tail))) := by
  have h := run_loop_iter 1 (fpBody false) (fun p : Field × FPS ↦ fpSt t p.1 [] [] p.2)
    (fun p ↦ (p.1.tail,FPS.step false t p.2 (hd p.1))) (fun _ ↦ True)
    (fun p w _ ↦ by simp [run_fpBody]) (fun _ _ ↦ trivial)
    w (w,allFields t ((O ++ [true]).tail)) trivial
  simp only [fpSt_upd1,iter_fp] at h
  simp only [coreP,run_seq,run_copy,run_sin,fpSt_4,fpSt_2,fpSt_upd3,fpSt_upd2,fpSt_0,fpSt_upd1]
  exact h

theorem law_parse (K L : ℕ) (w : Field) :
    (parseP K L).law (inputStore 0 w) = PMF.pure (parsed K L w) := by
  rw [law,parseP,denote,setup_store,pure_bind,denote,denote_setConst,pure_bind,
    denote_eq_run _ (noGrow_coreP _),ProbComp.eval_pure,fpSt_upd10]
  rw [run_all,parsed,List.replicate_succ (n := L)]
  rfl

theorem parsed_input (p : Public m n K) :
    parsed K (m*n*K+m*K) (instanceWord p) 2 = true :: (matrix p.1 ++ vector p.2) := by
  unfold parsed
  rw [fpSt_2,input_eq,parse_word _ _ _ _ (by simpa using short_rows p.1)
    (by simpa using short_fields p.2),List.length_replicate,emit_records,emit_entries,push,
    List.length_append,matrix_length,vector_length,List.append_assoc,
    List.drop_left' (List.length_replicate ..)]
  rfl

private theorem checked_const (i : Fin 13) (w : Field) : (setConst i w).Checked 2 := by
  induction w with
  | nil => exact .prim _
  | cons b w ih => exact .seq ih (.prim _)

theorem checked_parse (K L : ℕ) : (parseP K L).Checked 2 := by
  have st : (setupP K L).Checked 2 := .seq (checked_const ..) (.seq (checked_const ..)
    (.seq (checked_const ..) (.seq (checked_const ..) (.seq (checked_const ..)
      (.seq (checked_const ..) (.seq (checked_const ..)
        (.seq (checked_const ..) (checked_const ..))))))))
  exact .seq st (.seq (checked_const ..) ⟨(wf_decodeP false K L).2,
    BoundedLoops.of_noGrow _ (noGrow_coreP _) (by rw [tbD_coreP])⟩)

end SigabaNeo.Examples.RegevPKE.Loader
