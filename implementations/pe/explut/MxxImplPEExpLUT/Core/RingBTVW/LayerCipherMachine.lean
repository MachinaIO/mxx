import MxxImplPEExpLUT.Core.Utils.TapeBanks
import MxxImplPEExpLUT.Core.RingBTVW.LayerCipherRows

namespace AdvancedEncryption.RingBTVW.LayerProgram

open SigabaNeo SigabaNeo.Lattices SigabaNeo.Lattices.Algo SigabaNeo.Tape
open SigabaNeo.Tape.ValVM SigabaNeo.Tape.Prog PE.BranchingProgram

open PE.TapeBanks

private def addTemplates (N K : ℕ) : Store 28 := fun i =>
  List.replicate (if i = 3 then K else if i = 4 then 2*(K+1)*N else 0) false

def cipherMachineStore (N K : ℕ) (bgg gsw : Store 256) : Store 540 :=
  banks (addTemplates N K) (banks bgg gsw)

/-- Execute the BGG and GSW circuits, copy their rows and add the two encoded matrices. -/
def addRegisterRows (N K : ℕ) (g : Tape.Prog 256) : Tape.Prog 540 :=
  .seq (second 28 (.seq (first 256 (bggProgram N K)) (second 256 g)))
    (.seq (cp 1 28) (.seq (cp 2 284) (first 512 addRWP)))

set_option maxHeartbeats 1200000 in
theorem addRegisterRows_run (N K : ℕ) (g : Tape.Prog 256) (bgg gsw : Store 256)
    (hb : ((bggProgram N K).run bgg 0).length = 2*(K+1)*N*K)
    (hg : (g.run gsw 0).length = 2*(K+1)*N*K) :
    (addRegisterRows N K g).run (cipherMachineStore N K bgg gsw) 0 =
      matAddW N K (1*(2*(K+1))) ((bggProgram N K).run bgg 0) (g.run gsw 0) := by
  let B := (bggProgram N K).run bgg
  let G := g.run gsw
  simp only [addRegisterRows,cipherMachineStore,run_seq,first_run,second_run,run_copy]
  let src := banks (addTemplates N K) (banks B G)
  let inputs := Function.update (Function.update src 1 (B 0)) 2 (G 0)
  change (first 512 addRWP).run inputs 0 = _
  let localStore := inputs ∘ Fin.castAdd 512
  have input_eq : localStore = Function.update (Function.update (addTemplates N K) 1 (B 0)) 2 (G 0) := by
    funext i
    change inputs (Fin.castAdd 512 i) = _
    simp only [inputs,Function.update_apply]
    by_cases h : i = 1 <;> by_cases j : i = 2 <;> simp_all [src,banks,Fin.ext_iff]
  rw [first,run_map (Fin.castAdd_injective 28 512)]
  change Function.extend _ (addRWP.run localStore) inputs (Fin.castAdd 512 0) = _
  rw [(Fin.castAdd_injective 28 512).extend_apply,input_eq,run_addRWP_mat (N := N) (K := K)
    (L := 1*(2*(K+1))) _]
  · simp only [Function.update_self,Function.update_of_ne (by decide : (1:Fin 28) ≠ 2)]
    rfl
  · intro i hi
    simp [addTemplates,Fin.ext_iff,show i.val ≠ 1 by omega,
      show i.val ≠ 2 by omega,show i.val ≠ 3 by omega,show i.val ≠ 4 by omega]
  · simp [addTemplates]
  · simp [addTemplates]
  · simpa [Function.update_apply] using hb
  · simpa [Function.update_apply] using hg

def cipherRowProgram (N K : ℕ) := addRegisterRows N K (gswRowProgram N K)

set_option backward.isDefEq.respectTransparency false in
/-- The compiled row evaluator on the two initialized register banks. -/
theorem cipherRowProgram_enc {S n N K : ℕ} (exec : RegisterExecution S n)
    (hN : 0 < N) (hk : 2^K < 2^(K+1)) (c : Conf N K (K+1))
    (pk : MPK (paramsAt (N := N) n hk) (Fin c.d) (TrapCol (K+1)))
    (ct : Ciphertext (paramsAt (N := N) n hk) (Fin c.d) (TrapCol (K+1))) :
    let x := Fresh.bitsOf (paramsAt (N := N) n hk) ct.Ψ
    (cipherRowProgram N K).run (cipherMachineStore N K
      (bggStore exec pk.Bj ct.cj x) (gswStore exec ct.Ψ)) 0 =
      rowW N K (K+1) (RingBTVW.evalCiphertext pk exec.predicate ct) := by
  dsimp only
  apply (addRegisterRows_run N K (gswRowProgram N K) _ _ ?_ ?_).trans (evaluatedRow_enc exec hN hk c pk ct)
  · rw [bggStore_eval exec hN hk pk.Bj ct.cj (Fresh.bitsOf (paramsAt n hk) ct.Ψ)]
    simp [rowW,length_matW,Nat.mul_assoc]
  · rw [gswRowProgram_run,gswStore_eval exec hk ct.Ψ,readBottom_enc]
    simp [rowW,length_matW,Nat.mul_assoc]

/-- The final decryption workspace holds the serialized key and ciphertext on tape zero. -/
def decryptionStore (data : List Bool) (rows : Store 540) : Store 796 :=
  banks (io2 (R := 254) data [] []) rows

/-- Send the evaluated row to tape two of the decryption dot-product program. -/
def finishRowProgram (N K : ℕ) (finish : Tape.Prog 256) : Tape.Prog 796 :=
  .seq (second 256 (cipherRowProgram N K)) (.seq (cp 2 256) (first 540 finish))

theorem finishRowProgram_run (N K : ℕ) (finish : Tape.Prog 256) (data : List Bool) (rows : Store 540) :
    (finishRowProgram N K finish).run (decryptionStore data rows) 0 =
      finish.run (Function.update (io2 (R := 254) data [] []) 2 ((cipherRowProgram N K).run rows 0)) 0 := by
  let out := (cipherRowProgram N K).run rows
  let inputs := Function.update (banks (io2 (R := 254) data [] []) out) 2 (out 0)
  simp only [finishRowProgram,decryptionStore,run_seq,second_run,run_copy]
  change (first 540 finish).run inputs 0 = _
  have update : inputs ∘ Fin.castAdd 540 = Function.update (io2 (R := 254) data [] []) 2 (out 0) := by
    funext j
    by_cases e : j = 2
    · subst j; rfl
    · have ej : Fin.castAdd 540 j ≠ 2 := fun h => e (Fin.ext (congrArg (fun i : Fin 796 => i.val) h))
      simp [inputs,Function.update_of_ne ej,Function.update_of_ne e,banks]
  rw [first,run_map (Fin.castAdd_injective 256 540),update]
  exact (Fin.castAdd_injective 256 540).extend_apply _ _ 0

/-- Build the GSW register bank from its serialized input before running both circuits. -/
def decryptWithGswLoader (S n N K : ℕ) (finish : Tape.Prog 256) : Tape.Prog 796 :=
  .seq (second 256 (second 28 (second 256 (gswLoader S n N K)))) (finishRowProgram N K finish)

theorem decryptWithGswLoader_run (S n N K : ℕ) (finish : Tape.Prog 256) (data : List Bool)
    (bgg gsw : Store 256) :
    (decryptWithGswLoader S n N K finish).run (decryptionStore data (cipherMachineStore N K bgg gsw)) =
      (finishRowProgram N K finish).run (decryptionStore data
        (cipherMachineStore N K bgg ((gswLoader S n N K).run gsw))) := by
  simp only [decryptWithGswLoader,decryptionStore,cipherMachineStore,run_seq,second_run]

/-- Initialize both register interpreters, evaluate the circuits, and finish decryption. -/
def decryptProgram (S n N K d : ℕ) (finish : Tape.Prog 256) : Tape.Prog 796 :=
  .seq (second 256 (second 28 (first 256 (bggLoader S n N K d))))
    (decryptWithGswLoader S n N K finish)

/-- Distribute serialized fields to the two interpreters. Both use the same register stream. -/
def decryptFields (N K : ℕ) (pub key cipher stream : List Bool) : Store 796 :=
  let bgg := Function.update (evaluatorInput pub stream) tX1 cipher
  decryptionStore (pub ++ key ++ cipher) (cipherMachineStore N K bgg (evaluatorInput cipher stream))

theorem decryptProgram_run (S n N K d : ℕ) (finish : Tape.Prog 256) (pub key cipher stream : List Bool) :
    (decryptProgram S n N K d finish).run (decryptFields N K pub key cipher stream) =
      (decryptWithGswLoader S n N K finish).run (decryptionStore (pub ++ key ++ cipher)
        (cipherMachineStore N K ((bggLoader S n N K d).run (Function.update (evaluatorInput pub stream) tX1 cipher))
          (evaluatorInput cipher stream))) := by
  simp only [decryptProgram,decryptFields,decryptionStore,cipherMachineStore,run_seq,first_run,second_run]

theorem first_cert {a b : ℕ} (p : Tape.Prog a) (h : p.WF ∧ p.CoinFree) :
    (first b p).WF ∧ (first b p).CoinFree := wf_coinFree_map _ (Fin.castAdd_injective a b) h

theorem second_cert {a b : ℕ} (p : Tape.Prog b) (h : p.WF ∧ p.CoinFree) :
    (second a p).WF ∧ (second a p).CoinFree := by
  apply wf_coinFree_map _ _ h
  intro x y e; apply Fin.ext; have := congrArg Fin.val e; simpa using this

theorem addRegisterRows_cert (N K : ℕ) (g : Tape.Prog 256) (hg : g.WF ∧ g.CoinFree) :
    (addRegisterRows N K g).WF ∧ (addRegisterRows N K g).CoinFree :=
  wf_coinFree_seq (second_cert _ (wf_coinFree_seq (first_cert _ (bggProgram_cert ..)) (second_cert _ hg)))
    (wf_coinFree_seq ⟨trivial,rfl⟩ (wf_coinFree_seq ⟨trivial,rfl⟩ (first_cert _ ⟨wf_addRWP,rfl⟩)))

private theorem row_cert (N K : ℕ) : (cipherRowProgram N K).WF ∧ (cipherRowProgram N K).CoinFree :=
  addRegisterRows_cert N K _ (gswRowProgram_cert ..)

theorem decryptProgram_cert (S n N K d : ℕ) (finish : Tape.Prog 256) (h : finish.WF ∧ finish.CoinFree) :
    (decryptProgram S n N K d finish).WF ∧ (decryptProgram S n N K d finish).CoinFree :=
  wf_coinFree_seq (second_cert _ (second_cert _ (first_cert _ (bggLoader_cert ..))))
    (wf_coinFree_seq (second_cert _ (second_cert _ (second_cert _ (gswLoader_cert ..))))
      (wf_coinFree_seq (second_cert _ (row_cert ..)) (wf_coinFree_seq ⟨trivial,rfl⟩ (first_cert _ h))))

namespace DecLayout

def bggPort (i : Fin 256) : Fin 796 := Fin.natAdd 256 (Fin.natAdd 28 (Fin.castAdd 256 i))

theorem bgg_clock_le (S n N K d : ℕ) (finish : Tape.Prog 256) (l : Fin 796 → ℕ) :
    (Tape.Prog.map bggPort (bggLoader S n N K d)).timeBoundT l ≤
      (decryptProgram S n N K d finish).timeBoundT l := by
  simp only [decryptProgram,second,first,Tape.Prog.map_map,timeBoundT_seq]
  exact Nat.le_add_right ..

/-- The physical clock includes every scan by the first register loop. -/
theorem bgg_loop_clock_le (N K : ℕ) (finish : Tape.Prog 256) (l : Fin 796 → ℕ) :
    (map bggPort (compileA cipherTopCert (rloopC nandC)).toX.flat).timeBoundT l ≤
      (finishRowProgram N K finish).timeBoundT l := by
  simp only [finishRowProgram,cipherRowProgram,addRegisterRows,first,second,bggProgram,map,map_map,timeBoundT_seq]
  exact (((Nat.le_add_right ..).trans (Nat.le_add_right ..)).trans (Nat.le_add_right ..)).trans (Nat.le_add_right ..)

private def bggEmbedding : Fin 256 ↪ Fin 796 where
  toFun := bggPort
  inj' := by
    intro i j eq
    apply Fin.ext
    simpa [bggPort] using congrArg Fin.val eq

def gswPort (i : Fin 256) : Fin 796 := Fin.natAdd 256 (Fin.natAdd 28 (Fin.natAdd 256 i))

private def gswEmbedding : Fin 256 ↪ Fin 796 where
  toFun := gswPort
  inj' := by
    intro i j eq
    apply Fin.ext
    simpa [gswPort] using congrArg Fin.val eq

/-- Each interpreter starts with its own initial bank, even though GSW runs after BGG. -/
theorem evaluator_clocks_le (N K : ℕ) (finish : Tape.Prog 256) (l : Fin 796 → ℕ) :
    (compileA cipherTopCert (rloopC nandC)).toX.timeBoundT (l ∘ bggPort) +
      (compileA cipherGswCert (rloopC (.gate RES IA IB))).toX.timeBoundT (l ∘ gswPort) ≤
      (finishRowProgram N K finish).timeBoundT l := by
  let b := map bggEmbedding (bggProgram N K)
  let g := map gswEmbedding (gswRowProgram N K)
  let after := b.lenBoundT l
  have unchanged : after ∘ gswEmbedding = l ∘ gswEmbedding := by
    funext i
    apply lenBoundT_of_preserves
    apply preserves_map_of_not_mem
    intro j eq
    have h := congrArg Fin.val eq
    change 256+(28+j.val) = 256+(28+(256+i.val)) at h
    omega
  have left := timeBoundT_le_map bggEmbedding (bggProgram N K) l
  have right := timeBoundT_le_map gswEmbedding (gswRowProgram N K) after
  change (gswRowProgram N K).timeBoundT (after ∘ gswEmbedding) ≤ _ at right
  rw [unchanged] at right
  have pair : b.timeBoundT l + g.timeBoundT after ≤ (finishRowProgram N K finish).timeBoundT l := by
    simp only [finishRowProgram,cipherRowProgram,addRegisterRows,first,second,map,Tape.Prog.map_map,timeBoundT_seq]
    exact (Nat.le_add_right ..).trans (Nat.le_add_right ..)
  apply (Nat.add_le_add _ _).trans pair
  · exact ((XProg.timeBoundT_le_flat _ _).trans (Nat.le_add_right ..)).trans left
  · exact ((XProg.timeBoundT_le_flat _ _).trans (Nat.le_add_right ..)).trans right

def loaders (S n N K d : ℕ) : Tape.Prog 796 :=
  (Tape.Prog.map bggPort (bggLoader S n N K d)).seq (Tape.Prog.map gswPort (gswLoader S n N K))

theorem loaders_clock_le (S n N K d : ℕ) (finish : Tape.Prog 256) (l : Fin 796 → ℕ) :
    (loaders S n N K d).timeBoundT l ≤ (decryptProgram S n N K d finish).timeBoundT l := by
  simp only [loaders,decryptProgram,decryptWithGswLoader,second,first,Tape.Prog.map_map,timeBoundT_seq]
  exact Nat.add_le_add_left (Nat.le_add_right ..) _

set_option maxRecDepth 16000 in
theorem decryptProgram_clock (S n N K d : ℕ) (finish : Tape.Prog 256) (l : Fin 796 → ℕ) :
    (decryptProgram S n N K d finish).timeBoundT l = (loaders S n N K d).timeBoundT l +
      (finishRowProgram N K finish).timeBoundT ((loaders S n N K d).lenBoundT l) := by
  simp only [decryptProgram,decryptWithGswLoader,loaders,second,first,Tape.Prog.map_map,timeBoundT_seq,Nat.add_assoc]
  rfl

theorem finish_output (N K : ℕ) (finish : Tape.Prog 256) (bits : ℕ)
    (h : ∀ l, finish.lenBoundT l 0 = bits) (l : Fin 796 → ℕ) :
    (finishRowProgram N K finish).lenBoundT l 0 = bits := by
  let ports : Fin 256 ↪ Fin 796 := ⟨Fin.castAdd 540,Fin.castAdd_injective ..⟩
  change (Tape.Prog.map ports finish).lenBoundT _ (ports 0) = _
  rw [lenBoundT_map_apply ports,h]

def initial (N K : ℕ) : Store 796 :=
  decryptionStore [] (cipherMachineStore N K (fun _ => []) (fun _ => []))

private theorem banks_nil {a b : ℕ} :
    banks (fun _ : Fin a => []) (fun _ : Fin b => []) = fun _ => [] := by
  funext i
  exact Fin.addCases (motive := fun j => banks _ _ j = []) (fun j => by simp [banks])
    (fun j => by simp [banks,Fin.addCases_right]) i

theorem initial_width (N K : ℕ) (i : Fin 796) : (initial N K i).length ≤ K+2*(K+1)*N := by
  unfold initial decryptionStore
  refine Fin.addCases (m := 256) (n := 540) (fun j => ?_) (fun j => ?_) i
  · simp [banks,io2]
  · simp only [banks,Fin.addCases_right]
    change (banks (addTemplates N K) (banks (fun _ : Fin 256 => []) (fun _ : Fin 256 => [])) j).length ≤ _
    rw [banks_nil]
    refine Fin.addCases (m := 28) (n := 512) (fun a => ?_) (fun a => ?_) j
    · simp [banks,addTemplates]
      split_ifs <;> omega
    · simp [banks,Fin.addCases_right]

private theorem changeLeft {a b : ℕ} (l : Store a) (r : Store b) (i : Fin a) (w : List Bool) :
    banks (Function.update l i w) r = Function.update (banks l r) (Fin.castAdd b i) w := by
  funext j
  refine Fin.addCases (fun y => ?_) (fun y => ?_) j
  · simp [banks,Function.update_apply]
  · have h : Fin.natAdd a y ≠ Fin.castAdd b i := by intro eq; have := congrArg Fin.val eq; simp at this; omega
    simp [banks,Function.update_of_ne h,Fin.addCases_right]

private theorem changeRight {a b : ℕ} (l : Store a) (r : Store b) (i : Fin b) (w : List Bool) :
    banks l (Function.update r i w) = Function.update (banks l r) (Fin.natAdd a i) w := by
  funext j
  refine Fin.addCases (fun y => ?_) (fun y => ?_) j
  · have h : Fin.castAdd b y ≠ Fin.natAdd a i := by intro eq; have := congrArg Fin.val eq; simp at this; omega
    simp [banks,Function.update_of_ne h]
  · simp [banks,Function.update_apply,Fin.addCases_right]

theorem fields_layout (N K : ℕ) (pub key ct stream : List Bool) :
    decryptFields N K pub key ct stream =
      Function.update (Function.update (Function.update (Function.update (Function.update
        (Function.update (initial N K) 0 (pub ++ key ++ ct)) (bggPort tX0) pub)
        (bggPort (tWd GS)) stream) (bggPort tX1) ct) (gswPort tX0) ct) (gswPort (tWd GS)) stream := by
  have data (w : List Bool) : io2 (R := 254) w [] [] =
      Function.update (io2 (R := 254) [] [] []) 0 w := by
    funext i
    by_cases e : i = 0
    · subst i; rfl
    · rw [Function.update_of_ne e]; simp [io2,show i.val ≠ 0 from fun h => e (Fin.ext h)]
  dsimp only [decryptFields,initial,decryptionStore,cipherMachineStore,evaluatorInput,bggPort,gswPort]
  rw [data (pub ++ key ++ ct)]
  simp only [changeLeft,changeRight]
  rfl

end DecLayout

end AdvancedEncryption.RingBTVW.LayerProgram
