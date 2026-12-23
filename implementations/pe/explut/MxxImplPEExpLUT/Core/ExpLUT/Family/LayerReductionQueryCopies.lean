import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionMatrixRows

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog PE.BranchingProgram

/-- Every slab consumes the same transition tables followed by the final value table.
Pad the final one-bit entries to the stride of a transition table. -/
def queryCopies (b slabs : ℕ) : Code :=
  .seq (.cp 0 rCs) <| .seq (natC 1 rBit1 (b*2^b-2^b)) <| .seq (.app 0 1) <|
  .seq (.clr rCs) <| .seq (natC 1 rBit1 slabs) (repAppC 1 rCs 0)

theorem queryCopies_wf (b slabs : ℕ) : (queryCopies b slabs).WFc :=
  ⟨trivial, natC_wfc .., trivial, trivial, natC_wfc .., by decide, trivial⟩

private theorem drop_copies (q : List Bool) (n k : ℕ) (h : k < n) :
    ∃ u, ((List.replicate n q).flatten).drop (q.length*k) = q ++ u := by
  induction k generalizing n with
  | zero =>
    cases n with
    | zero => omega
    | succ n => exact ⟨(List.replicate n q).flatten,by simp [List.replicate_succ]⟩
  | succ k ih =>
    cases n with
    | zero => omega
    | succ n =>
      simpa only [List.replicate_succ, List.flatten_cons, Nat.mul_succ,
        Nat.add_comm (q.length*k) q.length,List.drop_length_add_append] using ih n (by omega)

theorem queryCopies_blocks (D : Dims) {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1))
    (slabs : ℕ) (w : St) (hbit : w rBit1 = [false]) (hword : w rCs = matrixTableWord hS F)
    (k : ℕ) (hk : k < slabs) :
    ∃ u, (exec D.N D.K (queryCopies (address S) slabs) w rCs).drop
      ((address S*2^address S)*(t+1)*k) = matrixTableWord hS F ++ u := by
  let b := address S
  let width := 2^b
  let pad := List.replicate (b*width-width) false
  let q := matrixTableWord hS F ++ pad
  have bpos : 1 ≤ b := by
    by_contra! h
    have hz : Nat.clog 2 (S*256) = 0 := by change b = 0; omega
    have := Nat.le_pow_clog (by decide : 1 < 2) (S*256)
    rw [hz,pow_zero] at this
    omega
  have fit : width ≤ b*width := Nat.le_mul_of_pos_left _ bpos
  have stride : q.length = b*width*(t+1) := by
    simp only [q,pad,List.length_append,List.length_replicate,matrixTableWord_length]
    change t*width*b + width + (b*width-width) = _
    rw [Nat.add_assoc, Nat.add_sub_of_le fit]; ring
  let s := exec D.N D.K (.cp 0 rCs) w
  let p := Function.update s 1 pad
  let z := exec D.N D.K (.clr rCs) (exec D.N D.K (.app 0 1) p)
  have hp : exec D.N D.K (natC 1 rBit1 (b*width-width)) s = p :=
    exec_natC _ _ (by decide) _ _ (by simpa [s] using hbit)
  have hc := @exec_natC D.N D.K 1 rBit1 (by decide) slabs z
    (by simpa [z,p,s] using hbit)
  have run : exec D.N D.K (queryCopies b slabs) w rCs = (List.replicate slabs q).flatten := by
    simp only [queryCopies, exec_seq]
    rw [hp,hc,exec_repAppC _ _ _ (by decide) (by decide) (by decide)]
    simp [z,p,s,pad,q,hword]
  obtain ⟨tail,htail⟩ := drop_copies q slabs k hk
  refine ⟨pad ++ tail, ?_⟩
  rw [run,←stride,htail,List.append_assoc]

end AdvancedEncryption.ExpLUT.LayerFamily
