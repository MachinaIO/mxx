import MxxPrimitives.PECore.GrowingBranchingProgram
import MxxImplPEExpLUT.Core.ExpLUT.Prog.EncInputPhase

/-! Ciphertext fields produced by the two attribute loops for a positive layer count. -/
namespace AdvancedEncryption.ExpLUT.Prog.EncW.Layer

open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices SigabaNeo.Lattices.Algo
  SigabaNeo.Lattices.Algo.NegaG SigabaNeo.Tape SigabaNeo.Tape.Prog Matrix
open PE.BranchingProgram

variable {layers : ℕ}

/-- Natural positions read in the same order as the indexed attribute enumeration. -/
def layerAt (t : ℕ) : (Fin (layers+1)) := (Enum.list (α := (Fin (layers+1)))).getD t ⟨0, Nat.succ_pos layers⟩

/-- The loop visits the positions in public-key and ciphertext serialization order. -/
theorem layerBlocks_codec {α : Type} {n : ℕ} (e : FixedEnc α n) (F : (Fin (layers+1)) → α) :
    blockStream (fun t ↦ e.enc (F (layerAt (layers := layers) t))) 0 (layers+1) = (FixedEnc.fun (α := (Fin (layers+1))) e).enc F := by
  have h := blockStream_enum (fun p : (Fin (layers+1)) ↦ e.enc (F p)) ⟨0, Nat.succ_pos layers⟩
  simpa only [len_fin, layerAt, FixedEnc.fun, FixedEnc.encList, List.flatMap_map] using h

/-- The attribute tape contains one new byte per layer. -/
theorem layerAttribute_codec (x : Growing.Attribute (layers+1)) :
    blockStream (fun t ↦ symbolBits w8 (x (layerAt (layers := layers) t))) 0 (layers+1) = Growing.encAttribute (layers+1) x := by
  have h := blockStream_enum (fun p : (Fin (layers+1)) ↦ symbolBits w8 (x p)) ⟨0, Nat.succ_pos layers⟩
  simp only [len_fin] at h
  rw [show blockStream (fun t ↦ symbolBits w8 (x (layerAt (layers := layers) t))) 0 (layers+1) =
    (Enum.list (α := (Fin (layers+1)))).flatMap (fun p ↦ symbolBits w8 (x p)) from h]
  change _ = (List.ofFn x).flatMap (symbolBits w8)
  rw [List.ofFn_eq_map, List.flatMap_map]
  rfl

variable (D : Dims) (states : ℕ)

/-- Bottom rows computed by the attribute loop are the scheme's ciphertext field. -/
theorem inputBottom_encrypt (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (layers+1))) (x : Growing.Attribute (layers+1)) (μ : Bool)
    (r : EncCoins (setting D) (Wb D) (Jh D) (Fin (layers+1))) (t : (Fin (layers+1))) :
    inputBottom D states (x t) r.s (mpk.a t) (r.ein t) =
      (encrypt (helperMap D) states (half D) mpk (fun i => (x i).val) (msgR D μ) r).cinBot t := rfl

/-- Digit rows computed by the attribute loop are the scheme's ciphertext field. -/
theorem inputDigits_encrypt (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (layers+1))) (x : Growing.Attribute (layers+1)) (μ : Bool)
    (r : EncCoins (setting D) (Wb D) (Jh D) (Fin (layers+1))) (t : (Fin (layers+1))) :
    inputDigits D states r.s (x t) (mpk.a t) (r.ein t) (mpk.Ain t) (r.edin t) =
      (encrypt (helperMap D) states (half D) mpk (fun i => (x i).val) (msgR D μ) r).cin t := by
  funext d
  unfold inputDigits digitRows
  rw [decRM_wd]
  rfl

/-- The actual bottom-row program writes `ct.cinBot` for every attribute position. -/
theorem run_cinbotP_ciphertext (S : Store 104) (h : TailOK D.K D.N S)
    (hN : 2 ≤ D.N) (hw : states * 128 ≤ 2 * D.N)
    (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (layers+1))) (x : Growing.Attribute (layers+1)) (μ : Bool)
    (r : EncCoins (setting D) (Wb D) (Jh D) (Fin (layers+1)))
    (hs : S 1 = wd D r.s) (h1 : S 16 = wd D 1)
    (hτ : ∀ i < 8, τT S i = 2 * D.N - states * 2 ^ (7 - i)) (hcount : (S 35).length = layers+1)
    (hx : S 2 = Growing.encAttribute (layers+1) x)
    (ha : S 4 = (FixedEnc.fun (α := (Fin (layers+1))) (vecE D (Col D.K))).enc mpk.a)
    (he : S 7 = (FixedEnc.fun (α := (Fin (layers+1))) (vecE D (Col D.K))).enc r.ein)
    (hout : (layers+1) * ((D.K + D.K) * (D.N * D.K)) ≤ (S 0).length) :
    cinbotP.run S = cbG S ([], [], [],
      (S 0 ++ (FixedEnc.fun (α := (Fin (layers+1))) (vecE D (Col D.K))).enc
        (encrypt (helperMap D) states (half D) mpk (fun i => (x i).val) (msgR D μ) r).cinBot).drop
          ((layers+1) * ((D.K + D.K) * (D.N * D.K)))) := by
  have hc := run_cinbotP_stream D S h hN states hw r.s (fun t ↦ x (layerAt (layers := layers) t))
    (fun t ↦ mpk.a (layerAt (layers := layers) t)) (fun t ↦ r.ein (layerAt (layers := layers) t)) 0 (layers+1) [] [] [] hs h1 hτ hcount
    (by rw [layerAttribute_codec, List.append_nil]; exact hx)
    (by rw [layerBlocks_codec (vecE D (Col D.K)) mpk.a, List.append_nil]; exact ha)
    (by rw [layerBlocks_codec (vecE D (Col D.K)) r.ein, List.append_nil]; exact he) hout
  rw [layerBlocks_codec (vecE D (Col D.K))
    (fun t ↦ inputBottom D states (x t) r.s (mpk.a t) (r.ein t))] at hc
  exact hc

/-- The actual attribute digit loop writes `ct.cin` for every attribute position. -/
theorem run_cinP_ciphertext (S : Store 104) (h : TailOK D.K D.N S)
    (hN : 2 ≤ D.N) (hw : states * 128 ≤ 2 * D.N)
    (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (layers+1))) (x : Growing.Attribute (layers+1)) (μ : Bool)
    (r : EncCoins (setting D) (Wb D) (Jh D) (Fin (layers+1)))
    (hs : S 1 = wd D r.s) (h1 : S 16 = wd D 1)
    (hτ : ∀ i < 8, τT S i = 2 * D.N - states * 2 ^ (7 - i))
    (hentries : (S 34).length = D.K + D.K + (D.K + D.K)) (hcount : (S 35).length = layers+1)
    (hx : S 3 = Growing.encAttribute (layers+1) x)
    (ha : S 5 = (FixedEnc.fun (α := (Fin (layers+1))) (vecE D (Col D.K))).enc mpk.a)
    (he : S 8 = (FixedEnc.fun (α := (Fin (layers+1))) (vecE D (Col D.K))).enc r.ein)
    (hcopy : S 6 = (FixedEnc.fun (α := (Fin (layers+1))) (vecE D (Col D.K))).enc mpk.a)
    (hA : S 9 = (FixedEnc.fun (α := (Fin (layers+1)))
      (FixedEnc.fun (α := Dig D.K) (matE D (Fin 2) (Col D.K)))).enc mpk.Ain)
    (hE : S 10 = (FixedEnc.fun (α := (Fin (layers+1)))
      (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))).enc r.edin)
    (hout : (layers+1) * ((D.K + D.K + (D.K + D.K)) *
      (D.K * ((D.K + D.K) * (D.N * D.K)))) ≤ (S 0).length) :
    cinP.run S = ciG S ([], [], [], [], [], [],
      (S 0 ++ (FixedEnc.fun (α := (Fin (layers+1))) (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))).enc
        (encrypt (helperMap D) states (half D) mpk (fun i => (x i).val) (msgR D μ) r).cin).drop
          ((layers+1) * ((D.K + D.K + (D.K + D.K)) * (D.K * ((D.K + D.K) * (D.N * D.K)))))) := by
  have hc := run_cinP_stream D S h hN states hw r.s (fun t ↦ x (layerAt (layers := layers) t))
    (fun t ↦ mpk.a (layerAt (layers := layers) t)) (fun t ↦ r.ein (layerAt (layers := layers) t))
    (fun t ↦ mpk.Ain (layerAt (layers := layers) t)) (fun t ↦ r.edin (layerAt (layers := layers) t))
    0 (layers+1) [] [] [] [] [] [] hs h1 hτ hentries hcount
    (by rw [layerAttribute_codec, List.append_nil]; exact hx)
    (by rw [layerBlocks_codec (vecE D (Col D.K)) mpk.a, List.append_nil]; exact ha)
    (by rw [layerBlocks_codec (vecE D (Col D.K)) r.ein, List.append_nil]; exact he)
    (by rw [layerBlocks_codec (vecE D (Col D.K)) mpk.a, List.append_nil]; exact hcopy)
    (by rw [layerBlocks_codec (FixedEnc.fun (α := Dig D.K) (matE D (Fin 2) (Col D.K))) mpk.Ain,
      List.append_nil]; exact hA)
    (by rw [layerBlocks_codec (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K))) r.edin,
      List.append_nil]; exact hE) hout
  rw [layerBlocks_codec (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))
    (fun t ↦ inputDigits D states r.s (x t) (mpk.a t) (r.ein t) (mpk.Ain t) (r.edin t))] at hc
  have hf : (fun t ↦ inputDigits D states r.s (x t) (mpk.a t) (r.ein t) (mpk.Ain t) (r.edin t)) =
      (encrypt (helperMap D) states (half D) mpk (fun i => (x i).val) (msgR D μ) r).cin :=
    funext (inputDigits_encrypt D states mpk x μ r)
  rw [hf] at hc
  exact hc

end AdvancedEncryption.ExpLUT.Prog.EncW.Layer
