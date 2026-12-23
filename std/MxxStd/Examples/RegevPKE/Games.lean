import MxxStd.Examples.RegevPKE.Oracle

/-!
# The two typed scripts and the calls they make

The two equivalences below are definitional. In particular, the oracle
interface and the event scored are those of the actual DSL requirements.
-/

namespace SigabaNeo.Examples.RegevPKE
open SigabaNeo.Lattices Cslib Cslib.Probability Matrix
open SigabaNeo.DSL SigabaNeo.Foundations
open Code ROM

noncomputable section

def genCall (κ : ℕ) : Call (Bits × Bits) := Call.ofImpl (impl κ) .KeyGen (input κ) []
def encCall (κ : ℕ) (pk : Bits) (μ : Bool) : Call Bits :=
  Call.ofImpl (impl κ) .Enc (input κ) [bits pk,bits μ]
def decCall (κ : ℕ) (sk ct : Bits) : Call Bool :=
  Call.ofImpl (impl κ) .Dec (input κ) [bits sk,bits ct]

def checkMessage (κ : ℕ) (μ : Bool) : Prog Bool :=
  Drawable.prog (genCall κ) fun (pk,sk) ↦
    Drawable.prog (encCall κ pk μ) fun ct ↦
      Drawable.prog (decCall κ sk ct) fun ν ↦ Prog.ret (ν ≠ μ)

def errorGame (κ : ℕ) := Prog.recv (checkMessage κ)

def readKey (pk : Bits) : Bits → Body := Body.args fun (_ : Bits) ↦ Answerable.answer pk

def challenge (κ : ℕ) (b : Bool) (pk : Bits) : Bits → Body :=
  Body.args fun (x,y) ↦ Body.log 1 fun log ↦
    if log.isEmpty then Answerable.answer (encCall κ pk (if b then y else x))
    else Body.invalid

def lrGame (κ : ℕ) (b : Bool) : Prog Unit :=
  Drawable.prog (genCall κ) fun (pk,_) ↦
    Prog.oracle false (readKey pk) (Prog.oracle false (challenge κ b pk) (.done ()))

theorem correct_iff (I : ℕ → ROM.Impl) :
    problem.prop PublicKeyEncryption.Req.Correct oracle impl I ↔
    ∀ κ, PrLe 3 (errorGame κ) (input κ) (ext (I κ)) 0 := Iff.rfl

theorem indcpa_iff (I : ℕ → ROM.Impl) :
    problem.prop PublicKeyEncryption.Req.INDCPA oracle impl I ↔
    DecisionHard 5 (fun κ ↦ Ext.advCost oracle κ) lrGame input
      (fun κ ↦ ext (I κ)) growth(2 ^ κ) := Iff.rfl

variable {κ : ℕ} {I : ROM.Impl} {h : History κ}

def ctx (I : ROM.Impl) (h : History κ) : Ctx := { ext := ext I, extLog := view h }

theorem key_decoded (pk sk : Bits) :
    (Outs.decodeOuts (decodeTuple (PublicKeyEncryption.sig .KeyGen).outputs.length
      (encodeTuple [pk,sk])) : Option (Bits × Bits)) = some (pk,sk) := by
  rw [show (PublicKeyEncryption.sig .KeyGen).outputs.length = [pk,sk].length from rfl,
    decodeTuple_encodeTuple, decodeOuts_pair _ rfl]
  rfl

theorem cipher_decoded (ct : Bits) :
    (Outs.decodeOuts (decodeTuple (PublicKeyEncryption.sig .Enc).outputs.length
      (encodeTuple [ct])) : Option Bits) = some ct := by
  rw [show (PublicKeyEncryption.sig .Enc).outputs.length = [ct].length from rfl,
    decodeTuple_encodeTuple, decodeOuts_one _ rfl]
  rfl

theorem message_decoded (μ : Bool) :
    (Outs.decodeOuts (decodeTuple (PublicKeyEncryption.sig .Dec).outputs.length
      (encodeTuple [[μ]])) : Option Bool) = some μ := by
  rw [show (PublicKeyEncryption.sig .Dec).outputs.length = [[μ]].length from rfl,
    decodeTuple_encodeTuple]
  exact HasBits.fromBits_bits μ

/-- A key pair is sampled after consulting the current table, which may
already contain the new seed if the adversary has made earlier queries. -/
theorem advance_key {α : Type} (hg : Good I h) (k : Bits × Bits → Prog α) :
    Prog.advance (Drawable.prog (genCall κ) k) (ctx I h) =
      (unif (Seed κ)).bind fun ρ ↦
        (draw h (List.ofFn ρ)).bind fun A ↦
          (unif (Secret κ)).bind fun s ↦
            (errors (rows κ) (width κ) (noise κ)).bind fun e ↦
              Prog.advance (k (publicKey (List.ofFn ρ) (A *ᵥ s + e), vector s))
                (ctx I (h ++ [(List.ofFn ρ,A)])) := by
  let G : Seed κ → PMF (ArrayA κ × List ExtEntry) := fun ρ ↦
    (draw h (List.ofFn ρ)).map fun A ↦ (A,view (h ++ [(List.ofFn ρ,A)]))
  have hG (ρ : Seed κ) : (ext I).query false 0 (List.ofFn ρ) (view h) =
      (G ρ).map fun r ↦ (matrix r.1,r.2) := by
    unfold G
    rw [query hg,PMF.map_comp]
    rfl
  unfold genCall
  rw [Prog.advance_drawable_ofImpl (n := 1),Ext.runMachine,
    run_key _ _ G hG]
  simp only [G, keyLaw, keys, PMF.bind_bind, PMF.map_bind, PMF.bind_map, PMF.map_comp,
    Function.comp_def, key_decoded]
  rfl

theorem run_challenge (hg : Good I h) (ρ : Seed κ) (A : ArrayA κ) (b : Product κ)
    (μ : Bool) (hit : h.lookup (List.ofFn ρ) = some A) :
    (ext I).runMachine false ((impl κ).machine .Enc)
      (encodeTuple [input κ, bits (publicKey (List.ofFn ρ) b), bits μ]) (view h) =
      (unif (Coins (rows κ))).map fun r ↦
        (encodeTuple [ciphertext (encrypt (A,b) μ r)],view (h ++ [(List.ofFn ρ,A)])) := by
  have hr := run_enc (fun q ↦ (ext I).query false q.1.val q.2) (view h) ρ A b μ _
    (repeat_query hg hit)
  rw [encLaw, PMF.map_comp] at hr
  exact hr

end

end SigabaNeo.Examples.RegevPKE
