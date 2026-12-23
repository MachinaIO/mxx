import MxxStd.Examples.RegevPKE.Machines
import MxxStd.Lattices.ProgAlgo.MatWork
import MxxStd.Machines.SingleQueryWork

/-! # Lower witnesses on the inputs of the three algorithms -/

namespace SigabaNeo.Examples.RegevPKE
open SigabaNeo.Tape SigabaNeo.Tape.Prog Code
open scoped SigabaNeo.Tape.Prog

namespace Code

/-- Writing the unary reply cap by successive appends costs a quadratic
number of traversed columns. -/
theorem request_work (κ L : ℕ) (s : Mem) : L^2 ≤ 2 * work 0 (request κ L) s := by
  have h (a : Mem) : L^2 ≤ 2 * work 0 (writeTail 1 (List.replicate L true)) a := by
    have ht := work_writeTail 1 (List.replicate L true) a
    rw [List.length_replicate] at ht
    exact (Nat.le_add_right ..).trans ((Nat.le_add_right ..).trans ht)
  rw [request, work_seq, work_seq]
  exact (h _).trans (Nat.mul_le_mul_left _ ((Nat.le_add_left ..).trans (Nat.le_add_left ..)))

/-- The input matrix on tape 0 is outside the scratch bank and remains in
place while the column stream is scanned. -/
theorem multiply_work (m n K : ℕ) (s : Mem) :
    n * (m * (n * (s 0).length)) ≤ work 0 (mulP 11 10 0 1 m n K) s := by
  let u := port (by decide : 59 ≤ 60)
  let a := (load 10 0 (product 1 m n K)).run s
  have ha : a 0 = s 0 := by
    simp [a,load,run_putW,run_prim,Prim.apply]
  have h6 : ((a ∘ u) 6).length = 1 := by
    change (a 30).length = 1
    simp [a,load,run_putW,product]
  have h7 : ((a ∘ u) 7).length = m := by
    change (a 31).length = m
    simp [a,load,run_putW,product]
  have h8 : ((a ∘ u) 8).length = n := by
    change (a 32).length = n
    simp [a,load,run_putW,product]
  have hp := work_matMulP (s 0).length (a ∘ u)
  rw [h6,h7,h8,one_mul] at hp
  have hm := work_map (port_inj (by decide : 59 ≤ 60)) matMulP a
    (z := (s 0).length) (.inr ⟨0,fun i e => by have h : 24 + i.val = 0 := congrArg Fin.val e; omega,by rw [ha]⟩)
  rw [mulP,instruction,work_seq,work_seq]
  exact (hp.trans hm).trans ((Nat.le_add_right ..).trans (Nat.le_add_left ..))

private theorem preserved_write (w : List Bool) : (writeTail (10 : TapeId) w).Preserves 0 := by
  induction w with
  | nil => exact preserves_of_preservesB (by decide)
  | cons b w ih =>
    rw [writeTail]
    exact ⟨by simp [Preserves,Prim.writes],ih⟩

theorem enc_work (m n K : ℕ) (s : Mem) :
    n * (m * (n * (s 0).length)) ≤ work 0 (encPost m n K) s := by
  let read : Program := readFixed 4 8 (m*K) ⨾ prim (.tail 4) ⨾ readFixed 4 9 1
  let draw : Program := drawMany 10 7 (bitWord K) m
  have hr : read.Preserves 0 :=
    ⟨preserves_iter _ _ (by decide) (preserves_of_preservesB (by decide)) _,
      preserves_of_preservesB (by decide)⟩
  have hd : draw.Preserves 0 :=
    preserves_iter 10 (drawWord 10 7 (bitWord K)) (i := (0 : TapeId)) (by decide)
      ⟨preserves_of_preservesB (by decide), ⟨preserved_write _,preserved_write _⟩,
        preserves_of_preservesB (by decide)⟩ m
  have h := multiply_work m n K (draw.run (read.run s))
  rw [run_preserved hd, run_preserved hr] at h
  rw [encPost, work_seq, work_seq, encryptP, work_seq, combine, work_seq]
  exact h.trans ((Nat.le_add_right ..).trans ((Nat.le_add_left ..).trans
    ((Nat.le_add_right ..).trans (Nat.le_add_left ..))))

end Code

theorem key_path (κ : ℕ) (c : Fin 2 × List Bool → ℕ) (h : κ^12 ≤ (keyPlan κ).clock)
    (hM : κ^6 ≤ matrixBits κ) : κ^12 ≤ 2 * (keyPlan κ).machine.pathCost c := by
  let r := List.replicate (matrixBits κ) false
  have hp := SingleQuery.work_le _ (valid_key κ) c (encodeTuple [input κ]) r List.length_replicate.le
  refine le_trans ?_ (Nat.mul_le_mul_left 2 hp)
  rw [min_def]
  split
  · omega
  apply le_trans _ (Nat.mul_le_mul_left _ (Nat.le_add_right ..))
  change κ^12 ≤ 2 * work 0 (keyPre κ (matrixBits κ)) _
  rw [keyPre, work_seq, show 12 = 6*2 by decide, pow_mul]
  exact (Nat.pow_le_pow_left hM 2).trans ((request_work _ _ _).trans
    (Nat.mul_le_mul_left _ (Nat.le_add_left ..)))

theorem enc_path (κ : ℕ) (c : Fin 2 × List Bool → ℕ) (h : κ^15 ≤ (encPlan κ).clock)
    (hM : κ^6 ≤ matrixBits κ) (hd : κ^3 ≤ dim κ) (hr : κ^3 ≤ rows κ) :
    κ^15 ≤ (encPlan κ).machine.pathCost c := by
  let r := List.replicate (matrixBits κ) false
  let x := encInput κ (List.replicate κ false) (0 : Product κ) false
  have hp := SingleQuery.work_le _ (valid_enc κ) c x r (List.length_replicate.le)
  refine le_trans (le_min h ?_) hp
  apply le_trans _ (Nat.le_add_left ..)
  let s := Function.update ((encPlan κ).before.run ((encPlan κ).start x)) 0 r
  have hs : (s 0).length = matrixBits κ := by simp [s,r]
  have ht := enc_work (rows κ) (dim κ) (width κ) s
  rw [hs] at ht
  have hb := Nat.mul_le_mul hd (Nat.mul_le_mul hr (Nat.mul_le_mul hd hM))
  rw [← pow_add, ← pow_add, ← pow_add] at hb
  exact hb.trans ht

/-- Even on a correctly framed input, the secret-key field alone requires
quadratic work in its bit length. The witness does not use a loader timeout. -/
theorem dec_path (κ : ℕ) (c : Fin 2 × List Bool → ℕ)
    (h : κ^6 ≤ decClock κ) (hd : κ^3 ≤ dim κ * width κ) :
    κ^6 ≤ 2 * ((decoder κ).liftOps 2).pathCost c := by
  let x := decInput κ (0 : Secret κ) (0,0)
  have hp := Trace.work_machineC (decCode κ) checked_decP.wf 4 6 (decClock κ) c x
  refine le_trans ?_ (Nat.mul_le_mul_left 2 hp)
  rw [min_def]
  split
  · omega
  rw [decCode, decP, work_seq, unpack, work_seq, work_seq]
  rw [show 6 = 3*2 by decide, pow_mul]
  exact (Nat.pow_le_pow_left hd 2).trans
    ((work_readFixed (i := (4 : TapeId)) (o := 9) (by decide) _ _).trans
      (Nat.mul_le_mul_left _ ((Nat.le_add_right ..).trans
        ((Nat.le_add_left ..).trans (Nat.le_add_right ..)))))

end SigabaNeo.Examples.RegevPKE
