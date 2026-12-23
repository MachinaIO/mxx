import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionCipher

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
open SigabaNeo SigabaNeo.Encode SigabaNeo.Tape PE.TapeBanks AdvancedEncryption.ExpLUT.Prog

private inductive Slot (D : Dims) (n : ℕ)
  | b (c : BCol (Wb D) D.K)
  | h (c : Jh D × Col D.K)
  | caut (c : Fin D.b × Dig D.K × Col D.K)
  | bottom (c : Fin n × Col D.K)
  | cin (c : Fin n × Dig D.K × Col D.K)
  | c0 (c : Col D.K)
  | cm

private noncomputable def layout (D : Dims) (n : ℕ) : List (Slot D n) :=
  Enum.list.map .b ++ Enum.list.map .h ++ Enum.list.map .caut ++ Enum.list.map .bottom ++
    Enum.list.map .cin ++ Enum.list.map .c0 ++ [.cm]

private def entry (D : Dims) (n : ℕ) (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin n)) :
    Slot D n → Rg D
  | .b c => ct.b c
  | .h (j,c) => ct.h j c
  | .caut (k,d,c) => ct.caut k d c
  | .bottom (j,c) => ct.cinBot j c
  | .cin (j,d,c) => ct.cin j d c
  | .c0 c => ct.c0 c
  | .cm => ct.cm

private theorem encode_layout (D : Dims) (n : ℕ) (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin n)) :
    (layout D n).flatMap (fun i => (rEnc D).enc (entry D n ct i)) = (ctEncAt D n).enc ct := by
  simp [layout,entry,ctEncAt,vecE,FixedEnc.prod_enc,FixedEnc.comap,Enum.list,FixedEnc.fun,FixedEnc.encList,
    List.product,List.flatMap_assoc,List.flatMap_map,List.append_assoc]

/-- Number of ring words emitted by the compiled challenge handler. -/
noncomputable def challengeWords (D : Dims) (n : ℕ) := (layout D n).length

theorem challengeWords_bits (D : Dims) (n : ℕ) :
    challengeWords D n * (D.N*D.K) = codecSize (ctEncAt D n) := by
  let ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin n) := ⟨0,0,0,0,0,0,0⟩
  have lengths (xs : List (Slot D n)) :
      (xs.flatMap (fun i => (rEnc D).enc (entry D n ct i))).length = xs.length*(D.N*D.K) := by
    induction xs with
    | nil => simp
    | cons i xs ih =>
      simp only [List.flatMap_cons,List.length_append,List.length_cons,ih,(rEnc D).length,Nat.succ_mul xs.length]
      omega
  exact (lengths _).symm.trans ((congrArg List.length (encode_layout D n ct)).trans ((ctEncAt D n).length ct))

private noncomputable def wordProgram (D : Dims) (n w : ℕ) (μ : Bool) : Slot D n → Tape.Prog 355
  | .b c => first 105 (coreEntry D n (.inl c) (sampledB D n c) 0)
  | .h (j,c) => first 105 (coreEntry D n (.inr (.inr (j,c))) (sampledH D n j c) (-(setting D).G 1 c))
  | .caut (k,d,c) => cipherHashEntry D n (some k.val) (.inr (.inr (.inr (k,d,c)))) (autoFlood D n k d c)
  | .bottom (j,c) => first 105 (bottomEntry D n w j c)
  | .cin (j,d,c) => cipherHashEntry D n none (.inr (.inr (.inl (j,d,c)))) (inputFlood D n j d c)
  | .c0 c => cipherHashEntry D n none (.inr (.inl c)) (initialFlood D n c)
  | .cm => first 105 (coreEntry D n (.inr (.inl ())) (sampledD D n) (half D * msgR D μ))

private noncomputable def shiftedCipher (D : Dims) (n w : ℕ) (s : Raw D n) (μ : Bool) :=
  let v := view2 (helperMap D) w (publicData D n s) (fun i => (s.1 i).val) s.2.2.2.2.2.2
    (redCore s.2.1 s.2.2.1 s.2.2.2.1 s.2.2.2.2.1) s.2.2.2.2.2.1
  shiftCT (half D) (msgR D μ) v.2

private abbrev stateOf (raw v : List Bool) :=
  banks (banks (![raw,v,[]] : Store 3) (fun _ : Fin 247 => [])) (fun _ : Fin 105 => [])

set_option maxRecDepth 12000 in
private theorem word_run (D : Dims) (n w : ℕ) (s : Raw D n) (μ : Bool)
    (bot : ∀ j c, (bottomEntry D n w j c).run (banks (![(wordEnc D n).enc s,[],[]] : Store 3) (fun _ : Fin 247 => [])) =
      banks (![(wordEnc D n).enc s,(rEnc D).enc ((shiftedCipher D n w s μ).cinBot j c),[]] : Store 3) (fun _ : Fin 247 => []))
    (slot : Slot D n) :
    let raw := (wordEnc D n).enc s
    (wordProgram D n w μ slot).run (stateOf raw []) =
      stateOf raw ((rEnc D).enc (entry D n (shiftedCipher D n w s μ) slot)) := by
  intro raw
  have lift {p : Tape.Prog 250} {v : List Bool}
      (h : p.run (banks (![raw,[],[]] : Store 3) (fun _ : Fin 247 => [])) =
        banks (![raw,v,[]] : Store 3) (fun _ : Fin 247 => [])) :
      (first 105 p).run (stateOf raw []) = stateOf raw v :=
    (first_run ..).trans (congrArg (fun a => banks a (fun _ : Fin 105 => [])) h)
  cases slot with
  | b c =>
    have h := coreEntry_run D n (.inl c) (sampledB D n c) 0 s
    simp only [add_zero] at h
    exact lift h
  | h jc =>
    rcases jc with ⟨j,c⟩
    have h := coreEntry_run D n (.inr (.inr (j,c))) (sampledH D n j c) (-(setting D).G 1 c) s
    have eq (a b g : Rg D) : a+b+ -g = a-g+b := by abel
    rw [eq] at h
    exact lift h
  | bottom jc =>
    rcases jc with ⟨j,c⟩
    exact lift (bot j c)
  | caut kdc =>
    rcases kdc with ⟨k,d,c⟩
    exact cipherHashEntry_run D n (some k.val) _ (autoFlood D n k d c) s
  | cin jdc =>
    rcases jdc with ⟨j,d,c⟩
    exact cipherHashEntry_run D n none _ (inputFlood D n j d c) s
  | c0 c => exact cipherHashEntry_run D n none _ (initialFlood D n c) s
  | cm => exact lift (coreEntry_run D n _ (sampledD D n) _ s)

/-- Reconstruct the challenge response from the retained raw state and the requested message. -/
noncomputable def challengeProgram (D : Dims) (n w : ℕ) (μ : Bool) :=
  serializeWords (D.N*D.K) (wordProgram D n w μ) (layout D n)

set_option maxRecDepth 12000 in
theorem challengeProgram_run (S t : ℕ) (s : Raw (dimensions (address S) (t+1)) (t+1)) (μ : Bool) :
    let D := dimensions (address S) (t+1)
    (challengeProgram D (t+1) S μ).run (banks ![(wordEnc D (t+1)).enc s,[],[]] (fun _ => [])) =
      banks ![(ctEncAt D (t+1)).enc (shiftedCipher D (t+1) S s μ),[],[]] (fun _ : Fin 355 => []) := by
  intro D
  have h := serializeWords_run (D.N*D.K) (wordProgram D (t+1) S μ) (layout D (t+1))
    (fun i => (rEnc D).enc (entry D (t+1) (shiftedCipher D (t+1) S s μ) i)) ((wordEnc D (t+1)).enc s)
    (fun _ => (rEnc D).length _) (word_run D (t+1) S s μ (fun j c => by
      have result := bottomEntry_run S t s j c (fun _ => [])
      dsimp only [shiftedCipher,shiftCT,publicData,toSecret,view2,ct2] at result ⊢
      exact result))
  rw [encode_layout] at h
  exact h

theorem challengeProgram_cert (D : Dims) (n w : ℕ) (μ : Bool) :
    Deterministic (challengeProgram D n w μ) := by
  apply serializeWords_cert
  intro slot
  cases slot with
  | b c => exact Deterministic.left _ (coreEntry_cert ..)
  | h jc => rcases jc with ⟨j,c⟩; exact Deterministic.left _ (coreEntry_cert ..)
  | caut kdc => rcases kdc with ⟨k,d,c⟩; exact cipherHashEntry_cert ..
  | bottom jc => rcases jc with ⟨j,c⟩; exact Deterministic.left _ (bottomEntry_cert ..)
  | cin jdc => rcases jdc with ⟨j,d,c⟩; exact cipherHashEntry_cert ..
  | c0 c => exact cipherHashEntry_cert ..
  | cm => exact Deterministic.left _ (coreEntry_cert ..)

set_option maxRecDepth 12000 in
theorem challengeProgram_law (S t : ℕ) (hS : 0 < S)
    (s : Raw (dimensions (address S) (t+1)) (t+1)) (μ : Bool)
    (i : CInst (dimensions (address S) (t+1))) :
    let D := dimensions (address S) (t+1)
    (challengeProgram D (t+1) S μ).law (banks ![(wordEnc D (t+1)).enc s,[],[]] (fun _ => [])) =
      ((rawSpec S t hS i).chal s μ).map (fun w => banks ![w,[],[]] (fun _ : Fin 355 => [])) := by
  intro D
  rw [Tape.Prog.law_eq_run_of_coinFree _ (challengeProgram_cert D (t+1) S μ).2,challengeProgram_run]
  change _ = (PMF.pure _).map _
  rw [PMF.pure_map]
  apply congrArg (fun ct => PMF.pure (banks (![(ctEncAt D (t+1)).enc ct,[],[]] : Store 3) (fun _ : Fin 355 => [])))
  unfold shiftedCipher
  apply congrArg (shiftCT (half D) (msgR D μ))
  let sec := toSecret S t s
  change _ = (view2 (helperMap D) S sec.publicData (fun i => (sec.attributeValue i).val)
    sec.programming sec.core sec.flood).2
  dsimp only [sec,toSecret,publicData]

theorem challengeProgram_size (D : Dims) (n w : ℕ) (μ : Bool) :
    (challengeProgram D n w μ).size ≤ serializerOverhead + challengeWords D n *
      (cipherEntrySize D n + 60*(2*(D.N*D.K)+1)) := by
  apply serializeWords_size
  intro slot
  cases slot with
  | b _ | h _ | cm =>
    simp only [wordProgram,first,Tape.Prog.size_map]
    exact coreEntry_size ..
  | cin i | caut i | c0 i => exact cipherHashEntry_size ..
  | bottom jc =>
    simp only [wordProgram,first,Tape.Prog.size_map]
    apply (bottomEntry_size ..).trans
    unfold cipherEntrySize matrixSize
    omega

theorem challengeProgram_loops (D : Dims) (n w : ℕ) (μ : Bool) :
    (challengeProgram D n w μ).BoundedLoops cipherDepth := by
  apply serializeWords_loops
  intro slot
  cases slot with
  | b _ | h _ | cm => exact .map _ _ (.weaken _ (coreEntry_loops ..) row_le_cipherDepth)
  | cin _ | caut _ | c0 _ => exact cipherHashEntry_loops ..
  | bottom _ => exact .map _ _ (.weaken _ (bottomEntry_loops ..) row_le_cipherDepth)

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
