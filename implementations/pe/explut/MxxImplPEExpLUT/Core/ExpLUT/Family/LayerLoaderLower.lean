import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerOutputCost
import SigabaNeoStd.Machines.Pack.MapBound

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Tape Tape.Prog Prog EncW EncTight

private theorem read_floor (src : Fin 2) (dst : Fin 321) (n : ℕ) (l : Fin 326 → ℕ) (i : Fin 321) :
    Function.update (fun j => l (coreTape j)) dst n i ≤ lenBoundT (readFieldP src dst n) l (coreTape i) := by
  let pre := Function.update (Function.update l 323 n) (coreTape dst) n
  have e : lenBoundT (readFieldP src dst n) l =
      Function.update (lenBoundT (map (readMap src dst) mvP) pre) 323 0 := by
    change Function.update (lenBoundT _ (Function.update (lenBoundT (putW 323 (List.replicate n false)) l)
      (coreTape dst) (lenBoundT (putW 323 (List.replicate n false)) l 323))) 323 0 = _
    rw [lenBoundT_putW,List.length_replicate,Function.update_self]
  rw [e,Function.update_of_ne (coreTape_ne_323 i)]
  by_cases hi : i = dst
  · subst i
    rw [Function.update_self]
    let u := readMap src dst
    change n ≤ lenBoundT (map u mvP) pre (u 1)
    let emb : Fin 5 ↪ Fin 326 := ⟨u,readMap_inj ..⟩
    rw [show lenBoundT (map u mvP) pre (u 1) = lenBoundT mvP (pre ∘ u) 1 from
      lenBoundT_map_apply emb mvP pre 1]
    let a := lenBoundT (cp (3 : Fin 5) 4) (pre ∘ u)
    have lower := le_iterSupT (loopStepT 3 (pp 0 2 ⨾ push 1 2 ⨾ clr 2))
      (j := 0) (Nat.zero_le (a 3)) a (1 : Fin 5)
    apply le_trans _ lower
    change n ≤ Function.update (pre ∘ u) 3 ((pre ∘ u) 4) 1
    rw [Function.update_of_ne (by decide : (1 : Fin 5) ≠ 3)]
    change n ≤ pre (coreTape dst)
    simp [pre]
  · rw [lenBoundT_map_off _ _ (readMap_ne_core src dst i hi),Function.update_of_ne hi]
    simp [pre,Function.update_of_ne (fun h => hi (coreTape_inj h)),Function.update_of_ne (coreTape_ne_323 i)]

theorem loader_register_lower (ops : List InitOp) (l : Fin 326 → ℕ) (b : Fin 321 → ℕ)
    (fit : ∀ i, b i ≤ l (coreTape i)) (i : Fin 321) :
    initB ops b i ≤ lenBoundT (initProgram ops) l (coreTape i) := by
  induction ops generalizing b l with
  | nil =>
    simpa only [initB, initProgram,lenBoundT_copy_self] using fit i
  | cons op ops ih =>
    cases op with
    | read src dst n =>
      apply ih (lenBoundT (readFieldP src dst n) l) (Function.update b dst n) _
      intro j
      exact (show Function.update b dst n j ≤ Function.update (fun j => l (coreTape j)) dst n j by
        by_cases e : j=dst <;> simp [e,fit]).trans (read_floor src dst n l j)
    | copy dst src =>
      apply ih (lenBoundT (cp (coreTape dst) (coreTape src)) l) (Function.update b dst (b src)) _
      intro j
      change Function.update b dst (b src) j ≤ Function.update l (coreTape dst) (l (coreTape src)) (coreTape j)
      by_cases e : j=dst
      · subst j; simpa using fit src
      · simpa [Function.update_of_ne e,Function.update_of_ne (fun a => e (coreTape_inj a))] using fit j
    | word dst w =>
      apply ih (lenBoundT (putW (coreTape dst) w) l) (Function.update b dst w.length) _
      intro j
      rw [lenBoundT_putW]
      by_cases e : j=dst
      · subst j; simp
      · simpa [Function.update_of_ne e,Function.update_of_ne (fun a => e (coreTape_inj a))] using fit j

theorem arithmetic_register_floor (S : ℕ) (hS : 0 < S) (t : ℕ) (i : Fin 321) :
    initB (EncW.Layer.encInitOps (dimensions (address S) (t+1)) (t+1) S) (fun _ => 0) i ≤
      arithmeticEntry S hS t (coreTape i) :=
  loader_register_lower _ _ _ (fun _ => Nat.zero_le _) i

end AdvancedEncryption.ExpLUT.LayerFamily
