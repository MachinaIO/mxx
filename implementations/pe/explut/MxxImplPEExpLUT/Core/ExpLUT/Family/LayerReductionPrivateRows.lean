import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionPacketFields

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog Cslib

/-- The six binary fields interleaved with public entries by the slab evaluator. -/
inductive PrivateRows (D : Dims) (n : ℕ) where
  | initial
  | input (i : Fin n)
  | inputDigits (i : Fin n)
  | autoDigits (i : Fin D.b)
  | forward (i : Fin D.b)
  | inverse (i : Fin D.b)

namespace PrivateRows
set_option backward.isDefEq.respectTransparency false
variable {D : Dims} {t : ℕ}
private abbrev Bit := PacketBit D (t+1)
private abbrev SlabIndex (D : Dims) := Rest (Wb D) (Jh D) D.K

private def programmed (r : SlabIndex D) (i : PrI (setting D) (Fin (t+1))) : Bit (D := D) (t := t) :=
  match r with
  | .inl w => .column i w
  | .inr _ => .literal false

private def unitEntry (r : SlabIndex D) (j : Jh D) (c : Col D.K) : Bit (D := D) (t := t) :=
  match r with
  | .inl _ => .literal false
  | .inr v => .literal (decide (v = (j,c)))

private def row {K : ℕ} {α : Type} (f : Col K → α) := Enum.list.map f
private def digits {K : ℕ} {α : Type} (f : Dig K → Col K → α) :=
  Enum.list.flatMap fun d => (Enum.list (α := Fin 2)).flatMap fun _ => row (f d)

noncomputable def entries (r : SlabIndex D) : PrivateRows D (t+1) → List (PacketBit D (t+1))
  | .initial => (List.finRange (setting D).E.W).flatMap fun i =>
      row fun c => if i = (setting D).row0 then programmed r (.inr (.inl c)) else .literal false
  | .input i => row fun c => programmed r (.inl (i,c))
  | .inputDigits i => digits fun d c => programmed r (.inr (.inr (.inl (i,d,c))))
  | .autoDigits i => digits fun d c => programmed r (.inr (.inr (.inr (i,d,c))))
  | .forward i => row (unitEntry r ((helperMap D).fwd i))
  | .inverse i => row (unitEntry r ((helperMap D).inv i))

/-- A binary packet part is an initial matrix, one row, or a digit matrix. -/
theorem entries_length (r : SlabIndex D) (p : PrivateRows D (t+1)) :
    (entries r p).length ≤ (2^D.b+1)*(2*D.K) + (2*((2*D.K)*D.K))*(2*(2*D.K)) := by
  have row_len {α : Type} (f : Col D.K → α) : (row f).length = 2*D.K := by
    simp [row,Col,Enum.length_prod,len_fin]
  have dig_len {α : Type} (f : Dig D.K → Col D.K → α) :
      (digits f).length = (2*((2*D.K)*D.K))*(2*(2*D.K)) := by
    simp [digits,List.length_flatMap,row_len,List.map_const',List.sum_replicate,Dig,Col,Enum.length_prod,len_fin]; omega
  cases p <;> simp only [entries,List.length_flatMap,row_len,dig_len,List.map_const',List.sum_replicate,
    List.length_finRange,nsmul_eq_mul,Nat.cast_id,show (setting D).E.W = 2^D.b from rfl,Nat.add_mul,Nat.one_mul] <;> omega

noncomputable def words (s : Raw D (t+1)) (r : SlabIndex D) (p : PrivateRows D (t+1)) : List (Rg D) :=
  let P : AdvancedEncryption.ExpLUT.Prog (setting D) (Wb D) (Jh D) (Fin (t+1)) :=
    AdvancedEncryption.ExpLUT.progOf s.2.2.2.2.2.2
  match p with
  | .initial => seRows (seSlabL D (slabβ (setting D).row0 P.R0 r))
  | .input i => vecL (seZvOf D P r i)
  | .inputDigits i => adL fun d _ => seRvOf D P r i d
  | .autoDigits i => adL fun d _ => seRhoOf D P r i d
  | .forward i => vecL (seHrOf D P r i)
  | .inverse i => vecL (seCrOf D P r i)

private theorem mapped_row {K N : ℕ} {α} (f : Col K → α) (g : α → Rq N K) :
    ((Enum.list.map f).map g) = vecL (fun c => g (f c)) := by simp [vecL,Function.comp_def]

private theorem mapped_digits {K N : ℕ} {α} (f : Dig K → Col K → α) (g : α → Rq N K) :
    (digits f).map g = adL (fun d _ c => g (f d c)) := by
  simp [digits,adL,matL,row,List.map_flatMap,Function.comp_def]

theorem entries_words (s : Raw D (t+1)) (r : SlabIndex D) (p : PrivateRows D (t+1)) :
    (entries r p).map (fun a => bitVal (a.value s)) = words s r p := by
  cases p with
  | initial =>
    simp only [entries,words,seSlabL,seRows,List.flatMap_map,List.map_flatMap]
    apply List.flatMap_congr
    intro i _
    rw [row,mapped_row]
    apply congrArg vecL
    funext c
    cases r <;> by_cases h : i = (setting D).row0 <;>
      simp [h,programmed,PacketBit.value,slabβ,AdvancedEncryption.ExpLUT.progOf,bitVal]
  | input i =>
    rw [words,entries,row,mapped_row]
    apply congrArg vecL
    funext c
    cases r <;> simp [programmed,PacketBit.value,seZvOf,slabFreshOf,slabβ,AdvancedEncryption.ExpLUT.progOf,bitVal]
  | inputDigits i =>
    rw [words,entries,mapped_digits]
    apply congrArg adL
    funext d a c
    cases r <;> simp [programmed,PacketBit.value,seRvOf,slabFreshOf,slabβ,AdvancedEncryption.ExpLUT.progOf,bitVal]
  | autoDigits i =>
    rw [words,entries,mapped_digits]
    apply congrArg adL
    funext d a c
    cases r <;> simp [programmed,PacketBit.value,seRhoOf,slabFreshOf,finExt,i.isLt,slabβ,AdvancedEncryption.ExpLUT.progOf,bitVal]
  | forward i | inverse i =>
    rw [words,entries,row,mapped_row]
    apply congrArg vecL
    funext c
    rcases r with w | ⟨j,c'⟩ <;>
      simp [unitEntry,PacketBit.value,seHrOf,seCrOf,slabFreshOf,finExt,i.isLt,slabη,bitVal,Prod.mk.injEq]

theorem run (s : Raw D (t+1)) (r : SlabIndex D) (p : PrivateRows D (t+1)) (acc : List Bool) :
    (PacketBit.writeList (entries r p)).run ![(wordEnc D (t+1)).enc s,acc,[]] =
      ![(wordEnc D (t+1)).enc s,acc ++ encL D.N D.K (words s r p),[]] := by
  rw [PacketBit.writeList_run,entries_words]

end PrivateRows
end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
