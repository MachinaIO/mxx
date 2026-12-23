import MxxImplPEExpLUT.Core.RingBTVW.LayerGateStore
import MxxImplPEExpLUT.Core.RingBTVW.Algo.KeyMatrix
import MxxImplPEExpLUT.Core.RingBTVW.Prog.KeyP
import SigabaNeoStd.Machines.Prog.Moves

namespace AdvancedEncryption.RingBTVW.LayerProgram

open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices SigabaNeo.Lattices.Algo
open SigabaNeo.Tape SigabaNeo.Tape.XProg Matrix Fresh Cslib

private abbrev bits {α : Type} {l : ℕ} (_ : FixedEnc α l) := l

/-- Offset of the public array past the first two matrix fields in the master key. -/
def arrayOffset (N K k d : ℕ) :=
  bits (matEnc (N := N) (K := K) (Fin 1) (Fin d)) +
    bits (matEnc (N := N) (K := K) (Fin 1) (TrapCol k))

def arrayWord {N K n : ℕ}
    (Bj : Input n × BI N (K+1) → Matrix (Fin 1) (Fresh.Col (K+1)) (Rq N K)) :=
  (List.finRange (n*8)).flatMap fun i =>
    SigabaNeo.Tape.ValVM.bw (fun b => rowW N K (K+1) (Bj (i,b)))

private theorem array_codec {N K n : ℕ}
    (Bj : Input n × BI N (K+1) → Matrix (Fin 1) (Fresh.Col (K+1)) (Rq N K)) :
    (FixedEnc.fun (matEnc (N := N) (K := K) (Fin 1) (Fresh.Col (K+1)))).enc Bj = arrayWord Bj := by
  change (((Enum.list (α := Input n)).product (Enum.list (α := BI N (K+1)))).map Bj).flatMap (matEnc (N := N) (K := K) (Fin 1) (Fresh.Col (K+1))).enc = _
  rw [List.flatMap_map]
  rw [RingBTVW.Algo.flatMap_product]
  simp only [RingBTVW.Algo.matEnc_row, arrayWord, ValVM.bw, ← List.flatMap_def]
  rfl

/-- Extract the exact row bundle payload consumed by the word-register initializer. -/
theorem master_rows {N K n : ℕ} (hk : 2^K < 2^(K+1)) (c : Conf N K (K+1))
    (pk : MPK (paramsAt (N := N) n hk) (Fin c.d) (TrapCol (K+1)))
    (e : Matrix (Fin 1) (Fresh.Col (K+1)) (Rq N K)) (t : Rq N K) :
    ((((masterCodec n hk c).enc (pk,e,t)).drop (arrayOffset N K (K+1) c.d)).take
      (arrayBits (N := N) n hk)) = arrayWord pk.Bj := by
  let first := (matEnc (N := N) (K := K) (Fin 1) (Fin c.d)).enc pk.B₀
  let second := (matEnc (N := N) (K := K) (Fin 1) (TrapCol (K+1))).enc pk.B₁
  let array := (FixedEnc.fun (α := Input n × BI N (K+1)) (matEnc (N := N) (K := K) (Fin 1) (Fresh.Col (K+1)))).enc pk.Bj
  have off : arrayOffset N K (K+1) c.d = first.length + second.length := by
    simp [first,second,FixedEnc.length,arrayOffset,bits]
  have size : array.length = arrayBits (N := N) n hk := FixedEnc.length _ _
  change List.take _ (List.drop _ ((first ++ (second ++ (array ++ _))) ++ _)) = _
  rw [off, ← List.drop_drop, List.append_assoc first, List.drop_left,
    List.append_assoc second, List.drop_left, List.append_assoc array, ← size, List.take_left]
  exact array_codec _

/-- Copy out the public array, preserving the master on tape zero. Tape two may
already contain the constant register slot. The two counts are built in binary. -/
def loadRows (offset count : ℕ) : XProg 7 :=
  .seq (.prog (.prim (.copy 2 1))) <| .seq (natP 3 4 offset) <|
    .seq (XProg.dropP 2 4 3) <| .seq (natP 3 4 count) (moveP 0 2 4 3)

theorem loadRows_wf (offset count : ℕ) : (loadRows offset count).WF :=
  ⟨trivial, wf_natP (by decide) _, wf_dropP (by decide), wf_natP (by decide) _, wf_moveP (by decide) (by decide)⟩

theorem law_loadRows (offset count : ℕ) (s : Store 7) (blank : s 4 = []) :
    (loadRows offset count).law s = PMF.pure
      (Function.update (Function.update (Function.update s 0 (s 0 ++ ((s 1).drop offset).take count))
        2 (((s 1).drop offset).drop count)) 3 (List.replicate count false)) := by
  simp only [loadRows, law_seq, law_prim, PMF.pure_bind, Prim.apply]
  rw [law_natP (by decide) _ _ (by simpa using blank),PMF.pure_bind,
    law_seq, law_dropP (by decide) (by decide) _ (by simpa using blank),PMF.pure_bind,
    law_seq, law_natP (by decide) _ _ (by simpa using blank),PMF.pure_bind,
    law_moveP (by decide) (by decide) (by decide) (by decide) _ (by simpa using blank)]
  congr 1
  funext i
  fin_cases i <;> simp

open RingBTVW.Prog in
/-- One constant slot, all rows from the master key on tape one, then the padding slots.
Only the public constant slot is embedded in the tape program. -/
noncomputable def bundleLoader (S n N K : ℕ) (hk : 2^K < 2^(K+1)) (d : ℕ) : XProg 7 :=
  .seq (putW 0 (constBundle N K)) <|
  .seq (loadRows (arrayOffset N K (K+1) d) (arrayBits (N := N) n hk)) <|
  .seq (.prog (.prim (.clear 2))) <| .seq (.prog (.prim (.clear 3))) <|
    repF (operandWidth S n - n*8) (putW 0 (constBundle N K))

private theorem replicateLaw (w : List Bool) (n : ℕ) :
    catPow (PMF.pure w) n = PMF.pure (List.replicate n w).flatten := by
  induction n with
  | zero => rfl
  | succ n ih => rw [catPow_succ,ih,PMF.pure_bind,PMF.pure_map,List.replicate_succ',List.flatten_append]; simp

open RingBTVW.Prog in
theorem bundleLoader_wf (S n N K : ℕ) (hk : 2^K < 2^(K+1)) (d : ℕ) :
    (bundleLoader S n N K hk d).WF := by
  refine ⟨wf_putW ..,loadRows_wf ..,trivial,trivial,wf_repF (wf_putW ..) ?_ _⟩
  induction constBundle N K with
  | nil => change (6 : Fin 7) ∉ [0]; decide
  | cons b w ih => exact ⟨by change (6 : Fin 7) ∉ [0]; decide,ih⟩

open RingBTVW.Prog in
theorem bundleLoader_law {S n N K : ℕ} (hk : 2^K < 2^(K+1)) (c : Conf N K (K+1))
    (pk : MPK (paramsAt (N := N) n hk) (Fin c.d) (TrapCol (K+1)))
    (e : Matrix (Fin 1) (Fresh.Col (K+1)) (Rq N K)) (t : Rq N K) (s : Store 7)
    (master : s 1 = (masterCodec n hk c).enc (pk,e,t)) (blank : s 0 = []) (work : P5 s) :
    (bundleLoader S n N K hk c.d).law s =
      PMF.pure (Function.update s 0 (publicBundles S pk.Bj).flatten) := by
  have oneCopy : AppendLaw (putW (0 : Fin 7) (constBundle N K)) 0 P3 (PMF.pure (constBundle N K)) := by
    intro u _
    rw [law_putW,PMF.pure_map]
  have bz := work.1.1
  have bt := work.1.2.1
  have bc := work.1.2.2
  rw [bundleLoader,law_seq,law_putW,PMF.pure_bind,law_seq,
    law_loadRows _ _ _ (by simpa using bc),PMF.pure_bind,law_seq,law_prim,PMF.pure_bind,
    law_seq,law_prim,PMF.pure_bind]
  rw [law_repF oneCopy _ _ (by
    change P3 _ ∧ _ ∧ _
    simp [P3,Prim.apply,work.2.1,work.2.2,bc]),replicateLaw,PMF.pure_map]
  congr 1
  funext i
  fin_cases i <;> simp [Prim.apply,blank,bz,bt,master,master_rows, publicBundles,arrayWord,
    List.flatten_append, List.flatMap_def]

end AdvancedEncryption.RingBTVW.LayerProgram