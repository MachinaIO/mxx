import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionPrivateRows
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionPublic

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices SigabaNeo.Tape PE.TapeBanks AdvancedEncryption.ExpLUT.Prog
set_option backward.isDefEq.respectTransparency false

inductive PublicEntry (D : Dims) (n : ℕ) where
  | gadget (k : Fin D.b)
  | auto (k : Fin D.b) (digit : Dig D.K)
  | helper (k : Fin D.b)
  | initial
  | input (i : Fin n) (digit : Dig D.K)
  | cipher (i : Fin n)

namespace PublicEntry
variable {D : Dims} {n : ℕ}

noncomputable def value (pk : MPK (setting D) (Wb D) (Jh D) (Fin n))
    (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin n)) (row : Fin 2) (c : Col D.K) :
    PublicEntry D n → Rg D
  | .gadget k => autGC (helperMap D) pk.H ct.h k row c
  | .auto k d => pk.Aaut k d row c
  | .helper k => pk.H ((helperMap D).fwd k) row c
  | .initial => pk.A0 row c
  | .input i d => pk.Ain i d row c
  | .cipher i => cinMat (pk.a i) (ct.cinBot i) row c

noncomputable def program (w : ℕ) (row : Fin 2) (c : Col D.K) : PublicEntry D n → Tape.Prog 355
  | .gadget k => helperEntry D n k row c
  | .auto k d => autoEntry D n k d row c
  | .helper k => first 105 (first 247 (Field.append (publicHEntry D n ((helperMap D).fwd k) row c).offset (D.N*D.K)))
  | .initial => first 105 (initialEntry D n row c)
  | .input i d => inputEntry D n w i d row c
  | .cipher i => first 105 (if row = 0 then attributeEntry D n w i c else bottomEntry D n w i c)

theorem program_ok (w : ℕ) (row : Fin 2) (c : Col D.K) (p : PublicEntry D n) :
    Deterministic (program w row c p) := by
  cases p with
  | gadget k => exact helperEntry_cert ..
  | auto k d => exact autoEntry_cert ..
  | helper k => exact ((field_cert ..).left _).left _
  | initial => exact (initialEntry_cert ..).left _
  | input i d => exact inputEntry_cert ..
  | cipher i =>
    by_cases h : row = 0
    · simpa only [program,ite_eq_left h] using (attributeEntry_cert D n w i c).left 105
    · simpa only [program,ite_eq_right h] using (bottomEntry_cert D n w i c).left 105

abbrev store (raw v : List Bool) : Store 355 :=
  banks (banks (![raw,v,[]] : Store 3) (fun _ : Fin 247 => [])) (fun _ : Fin 105 => [])

noncomputable abbrev sampledView (S t : ℕ) (s : Raw (dimensions (address S) (t+1)) (t+1)) :=
  let sec := toSecret S t s
  view2 (helperMap (dimensions (address S) (t+1))) S sec.publicData
    (fun j => (sec.attributeValue j).val) sec.programming sec.core sec.flood

attribute [local irreducible] helperEntry inputEntry autoEntry initialEntry bottomEntry attributeEntry

set_option maxRecDepth 10000 in
theorem program_run (S t : ℕ) (s : Raw (dimensions (address S) (t+1)) (t+1))
    (row : Fin 2) (c : Col (dimensions (address S) (t+1)).K) (p : PublicEntry (dimensions (address S) (t+1)) (t+1)) :
    let D := dimensions (address S) (t+1)
    let v := sampledView S t s
    let raw := (wordEnc D (t+1)).enc s
    (program S row c p).run (store raw []) = store raw ((rEnc D).enc (value v.1 v.2 row c p)) := by
  intro D v raw
  have lift {q : Tape.Prog 250} {a : List Bool}
      (hq : q.run (banks (![raw,[],[]] : Store 3) (fun _ : Fin 247 => [])) =
        banks (![raw,a,[]] : Store 3) (fun _ : Fin 247 => [])) :
      (first 105 q).run (store raw []) = store raw a :=
    (first_run ..).trans (congrArg (fun u => banks u (fun _ : Fin 105 => [])) hq)
  cases p with
  | gadget k =>
    simp only [program,value]
    rw [helperEntry_run D (t+1) s k row c]
    have hpk : v.1.H = (publicData D (t+1) s).H := rfl
    have hct : v.2.h = (redCore (S := setting D) s.2.1 s.2.2.1 s.2.2.2.1 s.2.2.2.2.1).2.1 := by dsimp only [v,sampledView,view2,ct2,toSecret]
    rw [hpk,hct]
  | auto k d => exact autoEntry_run S t s k d row c _
  | initial => exact lift (initialEntry_run S t s row c _)
  | input i d => exact inputEntry_run S t s i d row c _ _
  | helper k =>
    let f := publicHEntry D (t+1) ((helperMap D).fwd k) row c
    have h := Field.append_run f s []
    rw [List.nil_append] at h
    exact lift ((first_run ..).trans (congrArg (fun u => banks u (fun _ : Fin 247 => [])) h))
  | cipher i =>
    fin_cases row
    · exact lift (attributeEntry_run S t s i c _)
    · exact lift (bottomEntry_run S t s i c _)

/-- Each public entry uses one uniformly bounded producer, including both ciphertext rows. -/
theorem program_size (w : ℕ) (row : Fin 2) (c : Col D.K) (p : PublicEntry D n) :
    (p.program w row c).size ≤ matrixSize D n := by
  cases p with
  | gadget k => exact helperEntry_size ..
  | auto k digit => exact autoEntry_size ..
  | input i digit => exact inputEntry_size ..
  | cipher i =>
    simp only [program,first,Tape.Prog.size_map]
    split_ifs
    · apply (attributeEntry_size ..).trans; unfold matrixSize; omega
    · apply (bottomEntry_size ..).trans; unfold matrixSize; omega
  | initial =>
    simp only [program,first,Tape.Prog.size_map,initialEntry,Tape.Prog.size_seq]
    have h := hashSource_size D n (.publicRow row) (.inr (.inl c))
    have a := (addConstant_size D n ((setting D).G row c)).trans (arithmetic_le_rowSize D n)
    unfold hashBlock matrixSize
    omega
  | helper k =>
    have f := field_resources (m := EncW.fixedSize (wordEnc D n)) (publicHEntry D n ((helperMap D).fwd k) row c) (zeroState D n)
    have bound := (Tape.Prog.size_le_pcount _ f.1).trans (Nat.mul_le_mul_left 60 f.2)
    simp only [program,first,Tape.Prog.size_map]
    apply bound.trans
    unfold matrixSize
    omega

theorem program_loops (w : ℕ) (r : Fin 2) (c : Col D.K) (p : PublicEntry D n) :
    (p.program w r c).BoundedLoops matrixDepth := by
  cases p with
  | gadget _ => exact helperEntry_loops ..
  | auto _ _ => exact autoEntry_loops ..
  | input _ _ => exact inputEntry_loops ..
  | initial => exact .map _ _ (.weaken _ (initialEntry_loops ..) row_le_matrixDepth)
  | helper k => exact .map _ _ (.map _ _ (.straight
      (field_resources (publicHEntry D n ((helperMap D).fwd k) r c) (zeroState D n)).1))
  | cipher i =>
    unfold program
    split_ifs
    · exact .map _ _ (.weaken _ (attributeEntry_loops ..) row_le_matrixDepth)
    · exact .map _ _ (.weaken _ (bottomEntry_loops ..) row_le_matrixDepth)

end PublicEntry
end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
