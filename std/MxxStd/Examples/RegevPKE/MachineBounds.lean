import MxxStd.Examples.RegevPKE.KeyGen
import MxxStd.Examples.RegevPKE.Fields
import MxxStd.Examples.RegevPKE.ArithmeticBounds

/-! # Sweep counts of the three Regev programs -/

namespace SigabaNeo.Examples.RegevPKE.Code
open SigabaNeo.Tape SigabaNeo.Tape.Prog

variable {κ m n K η : ℕ}

def keySweeps (m n K η : ℕ) :=
  productSweeps m (η+η) 1 K + (productSweeps m n 1 K + zipSweeps m K)

def encSweeps (m n K : ℕ) :=
  productSweeps 1 m n K + (productSweeps 1 m 1 K + zipSweeps 1 K)

def decSweeps (n K : ℕ) :=
  productSweeps 1 n 1 K + (zipSweeps 1 K + zipSweeps 1 K)

theorem sweep_key : (keyPost κ m n K η).SweepBound (keySweeps m n K η) :=
  .pre (.drawMany ..) (.seq
    (.pre (.iter _ (.drawMany ..) _) (.pre (.putW ..) sweep_mulP))
    (.seq sweep_mulP (.post (sweep_zipP false)
      (.seq (.appendP ..) (.seq (.writeFixed ..) (.writeFixed ..))))))

theorem sweep_enc : (encPost m n K).SweepBound (encSweeps m n K) :=
  .pre (.seq (.readFixed ..) (.seq (.prim _) (.readFixed ..))) (.post
    (.pre (.drawMany ..) (.seq sweep_mulP (.seq sweep_mulP
      (.pre (.ifBit _ (.putW ..) (.putW ..)) (.post (sweep_zipP false)
        (.seq (.prim _) (.appendP ..))))))) (.writeFixed ..))

theorem sweep_dec : (decP κ n K).SweepBound (decSweeps n K) :=
  .pre (.seq (.dropN ..) (.seq (.readFixed ..) (.seq (.prim _)
    (.seq (.readFixed ..) (.readFixed ..)))))
    (.seq sweep_mulP (.seq (sweep_zipP true) (.pre (.putW ..) (.post (sweep_zipP false)
      (.seq (.dropN ..) (.writeFixed ..))))))

end SigabaNeo.Examples.RegevPKE.Code
