import SigabaNeoDSL

/-!
# Public-key encryption

The adversary chooses the message in the correctness game. In the security
game it can read the public key, choose its pair of messages adaptively and
continue after the one challenge. Public encryption needs no separate oracle.
-/

namespace SigabaNeo.Examples
open SigabaNeo.DSL

/-- Public-key encryption with a single left-or-right challenge. -/
sigaba primitive PublicKeyEncryption where
  types
    PK SK Msg CT
  given (unary κ)

  algorithms
    KeyGen ()                → (pk : PK, sk : SK) randomized
    Enc    (pk : PK, μ : Msg) → (ct : CT) randomized
    Dec    (sk : SK, ct : CT) → (μ : Msg)

  game DecryptionError :=
    (μ : Msg) ← receive
    (pk, sk) ← KeyGen
    ct ← Enc pk μ
    ν ← Dec sk ct
    return ν ≠ μ

  game LeftRight (b : Bool) :=
    (pk, _) ← KeyGen
    oracle PublicKey (x : Bits) := pk
    oracle Challenge (x : Msg, y : Msg) once := Enc pk (if b then y else x)

  requirement Correct (δ : ℝ) := Pr[DecryptionError] ≤ δ
  requirement INDCPA  (t : Growth) := DecisionHard LeftRight at t

end SigabaNeo.Examples
