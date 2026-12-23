import MxxImplPEExpLUT.Core.ExpLUT.Prog.LayerCoins
import MxxImplPEExpLUT.Core.ExpLUT.Prog.EncInitSpec
import MxxPrimitives.PECore.GrowingBranchingProgram

namespace AdvancedEncryption.ExpLUT.Prog.EncW.Layer

open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices SigabaNeo.Lattices.Algo
  SigabaNeo.Lattices.Algo.NegaG SigabaNeo.Tape Matrix Cslib Cslib.Probability
open PE.BranchingProgram

open SigabaNeo.Tape.Prog

variable (D : Dims) (layers states : ℕ)

/-- Public fields and the two trailing plaintext fields, in their wire order. -/
def publicInitOps : List InitOp :=
  [.read 1 (bSlot 4) (fixedSize (matE D (Fin 2) (BCol (Wb D) D.K))),
   .read 1 (helperSlot 2) (fixedSize (FixedEnc.fun (α := Jh D) (matE D (Fin 2) (Col D.K)))),
   .copy (autSlot 2) (helperSlot 2),
   .read 1 (tailSlot 4) (fixedSize (FixedEnc.fun (α := (Fin layers)) (vecE D (Col D.K)))),
   .copy (tailSlot 5) (tailSlot 4), .copy (tailSlot 6) (tailSlot 4),
   .read 1 (tailSlot 11) (fixedSize (matE D (Fin 2) (Col D.K))),
   .read 1 (tailSlot 9) (fixedSize (FixedEnc.fun (α := (Fin layers))
     (FixedEnc.fun (α := Dig D.K) (matE D (Fin 2) (Col D.K))))),
   .read 1 (autSlot 4) (fixedSize (FixedEnc.fun (α := Fin D.b)
     (FixedEnc.fun (α := Dig D.K) (matE D (Fin 2) (Col D.K))))),
   .read 1 (tailSlot 13) (fixedSize (vecE D (Fin 2))),
   .read 1 (tailSlot 2) (8*layers), .copy (tailSlot 3) (tailSlot 2), .read 1 (tailSlot 15) 1]

/-- Coin fields in sampler order, with the copies needed to recompute helper and input rows. -/
def coinInitOps : List InitOp :=
  [.read 0 (bSlot 1) (D.N * D.K),
   .copy (helperSlot 1) (bSlot 1), .copy (autSlot 1) (bSlot 1), .copy (tailSlot 1) (bSlot 1),
   .read 0 (bSlot 5) (fixedSize (vecE D (BCol (Wb D) D.K))),
   .read 0 (helperSlot 3) (fixedSize (FixedEnc.fun (α := Jh D) (vecE D (Col D.K)))),
   .copy (autSlot 3) (helperSlot 3),
   .read 0 (autSlot 5) (fixedSize (FixedEnc.fun (α := Fin D.b)
     (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K))))),
   .read 0 (tailSlot 7) (fixedSize (FixedEnc.fun (α := (Fin layers)) (vecE D (Col D.K)))),
   .copy (tailSlot 8) (tailSlot 7),
   .read 0 (tailSlot 10) (fixedSize (FixedEnc.fun (α := (Fin layers))
     (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K))))),
   .read 0 (tailSlot 12) (fixedSize (vecE D (Col D.K))), .read 0 (tailSlot 14) (D.N * D.K)]

/-- Keep the large subtraction symbolic while installing rotation templates. -/
def rotationLength (i : Fin 8) : ℕ :=
  if states * 2 ^ (7 - i.val) ≤ 2 * D.N then 2 * D.N - states * 2 ^ (7 - i.val) else 0

theorem rotationLength_eq (i : Fin 8) : rotationLength D states i =
    2 * D.N - states * 2 ^ (7 - i.val) := by
  unfold rotationLength
  split_ifs with h
  · rfl
  · omega

/-- All lengths, ring constants, and output capacity used by the four phases. -/
noncomputable def templateInitOps : List InitOp :=
  let nk := D.N * D.K
  let row := (D.K + D.K) * nk
  let cols := (Enum.list (α := BCol (Wb D) D.K)).length
  [zeroInit 0 (fixedSize (ctEncAt D layers)),
   zeroInit (bSlot 2) nk, zeroInit (bSlot 3) nk,
   zeroInit (bSlot 6) D.K, zeroInit (bSlot 7) D.N, zeroInit (bSlot 8) nk,
   zeroInit (bSlot 9) cols, zeroInit (bSlot 10) (D.K - 1),
   zeroInit (bSlot 11) row, zeroInit (bSlot 12) (cols * nk), zeroInit (bSlot 13) ((cols + cols) * nk),
   zeroInit (helperSlot 4) (gD D), .word (helperSlot 7) (wd D 1),
   zeroInit (helperSlot 8) D.K, zeroInit (helperSlot 9) D.N, zeroInit (helperSlot 10) nk,
   zeroInit (helperSlot 11) (D.K + D.K), zeroInit (helperSlot 12) (D.K - 1),
   zeroInit (helperSlot 13) row, zeroInit (helperSlot 14) row,
   zeroInit (helperSlot 15) ((D.K + D.K + (D.K + D.K)) * nk),
   zeroInit (autSlot 6) (gD D), .word (autSlot 9) (wd D 1),
   zeroInit (autSlot 10) D.K, zeroInit (autSlot 11) D.N, zeroInit (autSlot 12) nk,
   zeroInit (autSlot 13) (D.K + D.K), zeroInit (autSlot 14) (D.K - 1),
   zeroInit (autSlot 15) row, zeroInit (autSlot 16) row,
   zeroInit (autSlot 17) ((D.K + D.K + (D.K + D.K)) * nk),
   zeroInit (autSlot 18) 1, zeroInit (autSlot 19) (D.K + D.K + (D.K + D.K)),
   .word (tailSlot 16) (wd D 1)] ++
  (List.finRange 8).map (fun i ↦ zeroInit (tailSlot ⟨17 + i.val, by omega⟩)
    (rotationLength D states i)) ++
  [zeroInit (tailSlot 25) D.K, zeroInit (tailSlot 26) D.N, zeroInit (tailSlot 27) nk,
   zeroInit (tailSlot 28) (D.K + D.K), zeroInit (tailSlot 29) (D.K - 1),
   zeroInit (tailSlot 30) row, zeroInit (tailSlot 31) row,
   zeroInit (tailSlot 32) ((D.K + D.K + (D.K + D.K)) * nk), zeroInit (tailSlot 33) 1,
   zeroInit (tailSlot 34) (D.K + D.K + (D.K + D.K)), zeroInit (tailSlot 35) layers,
   zeroInit (tailSlot 36) 1, zeroInit (tailSlot 37) nk, zeroInit (tailSlot 38) (2 * nk)]

noncomputable def encInitOps : List InitOp :=
  publicInitOps D layers ++ coinInitOps D layers ++ templateInitOps D layers states

noncomputable def encInitP : SigabaNeo.Tape.Prog 326 := initProgram (encInitOps D layers states)

theorem run_encInitP (S : Store 326) (h : InitClean S) :
    (encInitP D layers states).run S = initEval (encInitOps D layers states) S := run_initProgram _ _ h

theorem wf_encInitP : (encInitP D layers states).WF := wf_initProgram _
theorem coinFree_encInitP : (encInitP D layers states).CoinFree := coinFree_initProgram _

/-- The intended public-data tape writes, independent of the loading algorithm. -/
noncomputable def publicWrites (mpk : MPK (setting D) (Wb D) (Jh D) (Fin layers)) (x : Growing.Attribute layers) (μ : Bool) : List InitOp :=
  [.word (bSlot 4) ((matE D (Fin 2) (BCol (Wb D) D.K)).enc mpk.B),
   .word (helperSlot 2) ((FixedEnc.fun (α := Jh D) (matE D (Fin 2) (Col D.K))).enc mpk.H),
   .word (autSlot 2) ((FixedEnc.fun (α := Jh D) (matE D (Fin 2) (Col D.K))).enc mpk.H),
   .word (tailSlot 4) ((FixedEnc.fun (α := (Fin layers)) (vecE D (Col D.K))).enc mpk.a),
   .word (tailSlot 5) ((FixedEnc.fun (α := (Fin layers)) (vecE D (Col D.K))).enc mpk.a),
   .word (tailSlot 6) ((FixedEnc.fun (α := (Fin layers)) (vecE D (Col D.K))).enc mpk.a),
   .word (tailSlot 11) ((matE D (Fin 2) (Col D.K)).enc mpk.A0),
   .word (tailSlot 9) ((FixedEnc.fun (α := (Fin layers))
     (FixedEnc.fun (α := Dig D.K) (matE D (Fin 2) (Col D.K)))).enc mpk.Ain),
   .word (autSlot 4) ((FixedEnc.fun (α := Fin D.b)
     (FixedEnc.fun (α := Dig D.K) (matE D (Fin 2) (Col D.K)))).enc mpk.Aaut),
   .word (tailSlot 13) ((vecE D (Fin 2)).enc mpk.d),
   .word (tailSlot 2) (Growing.encAttribute layers x), .word (tailSlot 3) (Growing.encAttribute layers x),
   .word (tailSlot 15) [μ]]

set_option maxRecDepth 100000 in
set_option maxHeartbeats 4000000 in
/-- Loading an actual public key and plaintext sets exactly the specified tapes. -/
theorem eval_publicInitOps (S : Store 326) (mpk : MPK (setting D) (Wb D) (Jh D) (Fin layers)) (x : Growing.Attribute layers) (μ : Bool)
    (hs : S (sourceTape 1) = (mpkEncAt D layers).enc mpk ++ (Growing.encAttribute layers x ++ [μ])) :
    initEval (publicInitOps D layers) S =
      initEval (publicWrites D layers mpk x μ) (Function.update S (sourceTape 1) []) := by
  have hm : (mpkEncAt D layers).enc mpk =
      (matE D (Fin 2) (BCol (Wb D) D.K)).enc mpk.B ++
      (FixedEnc.fun (α := Jh D) (matE D (Fin 2) (Col D.K))).enc mpk.H ++
      (FixedEnc.fun (α := (Fin layers)) (vecE D (Col D.K))).enc mpk.a ++
      (matE D (Fin 2) (Col D.K)).enc mpk.A0 ++
      (FixedEnc.fun (α := (Fin layers)) (FixedEnc.fun (α := Dig D.K)
        (matE D (Fin 2) (Col D.K)))).enc mpk.Ain ++
      (FixedEnc.fun (α := Fin D.b) (FixedEnc.fun (α := Dig D.K)
        (matE D (Fin 2) (Col D.K)))).enc mpk.Aaut ++
      (vecE D (Fin 2)).enc mpk.d := by
    simp only [mpkEncAt, FixedEnc.comap, FixedEnc.prod, List.append_assoc]
  have hx : takeD (8*layers) (Growing.encAttribute layers x ++ [μ]) = Growing.encAttribute layers x := by
    rw [takeD_eq_take (by simp [Growing.attribute_length])]
    simpa only [Growing.attribute_length] using (@List.take_left Bool (Growing.encAttribute layers x) [μ])
  have hxd : (Growing.encAttribute layers x ++ [μ]).drop (8*layers) = [μ] := by
    simpa only [Growing.attribute_length] using (@List.drop_left Bool (Growing.encAttribute layers x) [μ])
  simp only [hm, List.append_assoc] at hs
  simp [sourceTape] at hs
  funext i
  by_cases hi : i = 322
  all_goals simp [initEval, publicInitOps, publicWrites, InitOp.eval, fixedSize,
    bSlot, helperSlot, autSlot, tailSlot, phaseSlot, coreTape, sourceTape,
    hs, hi, hx, hxd, (show takeD 1 [μ] = [μ] from rfl), -List.drop_drop, takeD_encoded_append (matE D (Fin 2) (BCol (Wb D) D.K)) mpk.B,
    drop_encoded_append (matE D (Fin 2) (BCol (Wb D) D.K)) mpk.B,
    takeD_encoded_append (FixedEnc.fun (α := Jh D) (matE D (Fin 2) (Col D.K))) mpk.H,
    drop_encoded_append (FixedEnc.fun (α := Jh D) (matE D (Fin 2) (Col D.K))) mpk.H,
    takeD_encoded_append (FixedEnc.fun (α := (Fin layers)) (vecE D (Col D.K))) mpk.a,
    drop_encoded_append (FixedEnc.fun (α := (Fin layers)) (vecE D (Col D.K))) mpk.a,
    takeD_encoded_append (matE D (Fin 2) (Col D.K)) mpk.A0,
    drop_encoded_append (matE D (Fin 2) (Col D.K)) mpk.A0,
    takeD_encoded_append (FixedEnc.fun (α := (Fin layers)) (FixedEnc.fun (α := Dig D.K) (matE D (Fin 2) (Col D.K)))) mpk.Ain,
    drop_encoded_append (FixedEnc.fun (α := (Fin layers)) (FixedEnc.fun (α := Dig D.K) (matE D (Fin 2) (Col D.K)))) mpk.Ain,
    takeD_encoded_append (FixedEnc.fun (α := Fin D.b) (FixedEnc.fun (α := Dig D.K) (matE D (Fin 2) (Col D.K)))) mpk.Aaut,
    drop_encoded_append (FixedEnc.fun (α := Fin D.b) (FixedEnc.fun (α := Dig D.K) (matE D (Fin 2) (Col D.K)))) mpk.Aaut,
    takeD_encoded_append (vecE D (Fin 2)) mpk.d,
    drop_encoded_append (vecE D (Fin 2)) mpk.d]

  all_goals simp [Function.update_apply, hi]

/-- The intended coin-data writes, independently of stream splitting. -/
noncomputable def coinWrites (r : EncCoins (setting D) (Wb D) (Jh D) (Fin layers)) : List InitOp :=
  [.word (bSlot 1) ((rEnc D).enc r.s), .word (helperSlot 1) ((rEnc D).enc r.s),
   .word (autSlot 1) ((rEnc D).enc r.s), .word (tailSlot 1) ((rEnc D).enc r.s),
   .word (bSlot 5) ((vecE D (BCol (Wb D) D.K)).enc r.eb),
   .word (helperSlot 3) ((FixedEnc.fun (α := Jh D) (vecE D (Col D.K))).enc r.eh),
   .word (autSlot 3) ((FixedEnc.fun (α := Jh D) (vecE D (Col D.K))).enc r.eh),
   .word (autSlot 5) ((FixedEnc.fun (α := Fin D.b)
     (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))).enc r.eaut),
   .word (tailSlot 7) ((FixedEnc.fun (α := (Fin layers)) (vecE D (Col D.K))).enc r.ein),
   .word (tailSlot 8) ((FixedEnc.fun (α := (Fin layers)) (vecE D (Col D.K))).enc r.ein),
   .word (tailSlot 10) ((FixedEnc.fun (α := (Fin layers))
     (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))).enc r.edin),
   .word (tailSlot 12) ((vecE D (Col D.K)).enc r.e0), .word (tailSlot 14) ((rEnc D).enc r.em)]

set_option maxRecDepth 100000 in
set_option maxHeartbeats 4000000 in
/-- Loading an actual sampled coin word assigns all copies and exhausts the coin stream. -/
theorem eval_coinInitOps (S : Store 326) (r : EncCoins (setting D) (Wb D) (Jh D) (Fin layers))
    (hs : S (sourceTape 0) = encCoinWord D layers r) :
    initEval (coinInitOps D layers) S =
      initEval (coinWrites D layers r) (Function.update S (sourceTape 0) []) := by
  simp only [encCoinWord, floodEnc, FixedEnc.prod, List.append_assoc] at hs
  simp [sourceTape] at hs
  funext i
  by_cases hi : i = 321
  all_goals simp [initEval, coinInitOps, coinWrites, InitOp.eval, fixedSize,
    bSlot, helperSlot, autSlot, tailSlot, phaseSlot, coreTape, sourceTape,
    hs, hi, -List.drop_drop,
takeD_encoded_append (rEnc D) r.s,
    drop_encoded_append (rEnc D) r.s,
    takeD_encoded_append (vecE D (BCol (Wb D) D.K)) r.eb,
    drop_encoded_append (vecE D (BCol (Wb D) D.K)) r.eb,
    takeD_encoded_append (FixedEnc.fun (α := Jh D) (vecE D (Col D.K))) r.eh,
    drop_encoded_append (FixedEnc.fun (α := Jh D) (vecE D (Col D.K))) r.eh,
    takeD_encoded_append (FixedEnc.fun (α := Fin D.b) (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))) r.eaut,
    drop_encoded_append (FixedEnc.fun (α := Fin D.b) (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))) r.eaut,
    takeD_encoded_append (FixedEnc.fun (α := (Fin layers)) (vecE D (Col D.K))) r.ein,
    drop_encoded_append (FixedEnc.fun (α := (Fin layers)) (vecE D (Col D.K))) r.ein,
    takeD_encoded_append (FixedEnc.fun (α := (Fin layers)) (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))) r.edin,
    drop_encoded_append (FixedEnc.fun (α := (Fin layers)) (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))) r.edin,
    takeD_encoded_append (vecE D (Col D.K)) r.e0,
    drop_encoded_append (vecE D (Col D.K)) r.e0, takeD_encoded (rEnc D) r.em, drop_encoded (rEnc D) r.em]
  all_goals simp [Function.update_apply, hi]

theorem publicWrites_noRead (mpk : MPK (setting D) (Wb D) (Jh D) (Fin layers)) (x : Growing.Attribute layers) (μ : Bool) :
    ∀ op ∈ publicWrites D layers mpk x μ, op.NoRead := by
  simp [publicWrites, InitOp.NoRead]

theorem coinWrites_noRead (r : EncCoins (setting D) (Wb D) (Jh D) (Fin layers)) :
    ∀ op ∈ coinWrites D layers r, op.NoRead := by
  simp [coinWrites, InitOp.NoRead]

/-- Exact initialized store: the declared public and coin data, followed by constant templates. -/
noncomputable def loadedState (S : Store 326) (mpk : MPK (setting D) (Wb D) (Jh D) (Fin layers)) (x : Growing.Attribute layers) (μ : Bool)
    (r : EncCoins (setting D) (Wb D) (Jh D) (Fin layers)) : Store 326 :=
  initEval (templateInitOps D layers states) (initEval (coinWrites D layers r)
    (initEval (publicWrites D layers mpk x μ)
      (Function.update (Function.update S (sourceTape 1) []) (sourceTape 0) [])))

/-- The complete executable loader agrees with the declared field placement on actual inputs. -/
theorem run_encInitP_loaded (S : Store 326) (h : InitClean S)
    (mpk : MPK (setting D) (Wb D) (Jh D) (Fin layers)) (x : Growing.Attribute layers) (μ : Bool)
    (r : EncCoins (setting D) (Wb D) (Jh D) (Fin layers))
    (hpub : S (sourceTape 1) = (mpkEncAt D layers).enc mpk ++ (Growing.encAttribute layers x ++ [μ]))
    (hcoins : S (sourceTape 0) = encCoinWord D layers r) :
    (encInitP D layers states).run S = loadedState D layers states S mpk x μ r := by
  rw [run_encInitP D layers states S h, encInitOps, initEval_append, initEval_append,
    eval_publicInitOps D layers S mpk x μ hpub]
  rw [eval_coinInitOps D layers _ r (by
    rw [initEval_source _ (publicWrites_noRead D layers mpk x μ)]
    simpa [sourceTape] using hcoins)]
  rw [← initEval_update_source _ (publicWrites_noRead D layers mpk x μ)]
  rfl

/-- The fully initialized scheme store with all unassigned tapes blank. -/
noncomputable def preparedState (mpk : MPK (setting D) (Wb D) (Jh D) (Fin layers)) (x : Growing.Attribute layers) (μ : Bool)
    (r : EncCoins (setting D) (Wb D) (Jh D) (Fin layers)) : Store 326 :=
  loadedState D layers states (fun _ ↦ []) mpk x μ r

/-- The actual initializer reaches the declared blank-scratch scheme state. -/
theorem run_encInitP_start (mpk : MPK (setting D) (Wb D) (Jh D) (Fin layers)) (x : Growing.Attribute layers) (μ : Bool)
    (r : EncCoins (setting D) (Wb D) (Jh D) (Fin layers)) :
    (encInitP D layers states).run (encStart (encCoinWord D layers r)
      ((mpkEncAt D layers).enc mpk ++ (Growing.encAttribute layers x ++ [μ]))) = preparedState D layers states mpk x μ r := by
  rw [run_encInitP_loaded D layers states _ (by simp [InitClean, encStart, sourceTape]) mpk x μ r
    (by simp [encStart, sourceTape]) (by simp [encStart, sourceTape])]
  have hc (coins pub : List Bool) :
      Function.update (Function.update (encStart coins pub) (sourceTape 1) [])
        (sourceTape 0) [] = fun _ ↦ [] := by
    funext i
    by_cases h0 : i = sourceTape 0 <;> by_cases h1 : i = sourceTape 1 <;>
      simp_all [encStart, sourceTape, Function.update_apply]
  have hz : Function.update (Function.update (fun _ : Fin 326 ↦ ([] : List Bool))
      (sourceTape 1) []) (sourceTape 0) [] = fun _ ↦ [] := by
    funext i; simp [Function.update_apply]
  simp only [preparedState, loadedState, hc, hz]

end AdvancedEncryption.ExpLUT.Prog.EncW.Layer
