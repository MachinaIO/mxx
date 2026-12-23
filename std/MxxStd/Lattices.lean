import MxxStd.Lattices.Basic
import MxxStd.Lattices.Gaussian
import MxxStd.Lattices.Encoding
import MxxStd.Lattices.Gadget
import MxxStd.Lattices.Gaussian.Facts
import MxxStd.Lattices.Stat
import MxxStd.Lattices.Hardness
import MxxStd.Lattices.LWE
import MxxStd.Lattices.RingLWE
import MxxStd.Lattices.ModuleLWE
import MxxStd.Lattices.Estimator.Bound.Cbd
import MxxStd.Lattices.Estimator.Bound.CbdQ
import MxxStd.Lattices.Trapdoor
import MxxStd.Lattices.Trapdoor.Family
import MxxStd.Lattices.Homomorphic
import MxxStd.Lattices.Decode
import MxxStd.Lattices.LeftoverHash
import MxxStd.Lattices.BoxSampler
import MxxStd.Lattices.Boxes
import MxxStd.Lattices.Flood
import MxxStd.Lattices.FloodRing
import MxxStd.Lattices.CircularRingLWEInst
import MxxStd.Lattices.RingLWEInst
import MxxStd.Lattices.CoinMaps
import MxxStd.Lattices.BitLaw
import MxxStd.Lattices.SimNorm
import MxxStd.Lattices.Algo.Words
import MxxStd.Lattices.Algo.RingWords
import MxxStd.Lattices.Algo.MatWords
import MxxStd.Lattices.Algo.SLPWords
import MxxStd.Lattices.Algo.FhatLoop
import MxxStd.Lattices.Algo.FhatShadow
import MxxStd.Lattices.Algo.FhatGates
import MxxStd.Lattices.Algo.Coins
import MxxStd.Lattices.Algo.SimWords
import MxxStd.Lattices.Algo.BoxWords
import MxxStd.Lattices.ProgAlgo.Blocks
import MxxStd.Lattices.ProgAlgo.MulAlg
import MxxStd.Lattices.ProgAlgo.RingProgs
import MxxStd.Lattices.ProgAlgo.MulRW
import MxxStd.Lattices.ProgAlgo.Digits
import MxxStd.Lattices.ProgAlgo.MatAdd
import MxxStd.Lattices.ProgAlgo.MatMul
import MxxStd.Lattices.ProgAlgo.Transpose
import MxxStd.Lattices.ProgAlgo.Hash
import MxxStd.Lattices.ProgAlgo.Gadget
import MxxStd.Lattices.ProgAlgo.Nand
import MxxStd.Lattices.ProgAlgo.Spec
import MxxStd.Lattices.ProgAlgo.SLPTape
import MxxStd.Lattices.ProgAlgo.SLPPK
import MxxStd.Lattices.ProgAlgo.SpecT
import MxxStd.Lattices.ProgAlgo.SpecZ
import MxxStd.Lattices.ProgAlgo.SimSLP
import MxxStd.Lattices.ProgAlgo.GateListLayout
import MxxStd.Machines.Prog.Lookup
import MxxStd.Lattices.ProgAlgo.BoxProgs
import MxxStd.Lattices.ProgAlgo.SimTmpl
import MxxStd.Lattices.ProgAlgo.KeySum
import MxxStd.Lattices.ProgAlgo.KeySumT
import MxxStd.Lattices.ProgAlgo.SimStepT
import MxxStd.Lattices.ProgAlgo.ValArith
import MxxStd.Lattices.ProgAlgo.ValLeaves
import MxxStd.Lattices.ProgAlgo.ValRounds
import MxxStd.Lattices.ProgAlgo.ValCoef
import MxxStd.Lattices.ProgAlgo.ValCoefFull
import MxxStd.Lattices.ProgAlgo.FhatGenTape
import MxxStd.Lattices.Automorphism.Interface
import MxxStd.Lattices.Automorphism.Coeffs
import MxxStd.Lattices.Automorphism.Ring
import MxxStd.Lattices.Automorphism.Norm
import MxxStd.Lattices.Automorphism.Sieve
import MxxStd.Lattices.Automorphism.Instance
import MxxStd.Lattices.Automorphism.Basis
import MxxStd.Lattices.Automorphism.LUT
import MxxStd.Lattices.CircularRingLWE
import MxxStd.Lattices.Algo.NegaG
import MxxStd.Lattices.Algo.MersenneWords
import MxxStd.Lattices.ProgAlgo.Mersenne.Residue
import MxxStd.Lattices.ProgAlgo.Mersenne.Ring
import MxxStd.Lattices.ProgAlgo.Mersenne.Mul
import MxxStd.Lattices.ProgAlgo.Mersenne.Aut
import MxxStd.Lattices.ProgAlgo.Mersenne.Bounds

/-!
# Lattice library

Definitions and facts shared by claims and solutions (`SigabaNeo.Lattices`):

* `Basic`: `Z^m ⊂ R^m`, `Λ^⊥(B)`, independent draws.
* `Gaussian`: the discrete Gaussians `D_{Z,s}` (`gaussZ`) and `D_{Λ^⊥(B)+c,τ}` (`cosetGauss`);
  `Gaussian/*`: their sums, smoothing, tails and point masses.
* `Encoding`: matrices over `Z_q` as numbers and bit strings.
* `Gadget`: the gadget matrix and binary decomposition.
* `LWE`, `RingLWE`, `ModuleLWE`: registered decision and search families with a strength
  per shape, together with the distribution-level formulations in cslib-frontier.
* `CircularRingLWE`: circular Ring-LWE with automorphism keys. With no hints the underlying
  family coincides with decision Ring-LWE.
* `CircularRingLWEInst`: its laws as laws on ring-level pairs (`circRing`, `realLaw_eq_circRing`,
  `idealLaw_eq_uniform`); independent products split along sums, units and products.
* `Estimator/`: the lattice estimator's finite-parameter cost models (`docs/LWE_ESTIMATOR.md`). `Estimator/Bound/Cbd`, `Estimator/Bound/CbdQ`:
  certified lower bounds at `CBD(16)` laws (`q = 2^e`, one sample count; any `q ≥ 2^1024` given
  `log₂ q`, a range of sample counts).
* `Hardness`: an earlier conservative bound, kept as a cross-check (`docs/LWE_HARDNESS.md`).
* `Trapdoor`: the ideal preimage distribution and trapdoor samplers (`Trapdoor.Exists`);
  `Trapdoor/Family`: a sampler for one parameter family (`Trapdoor.Family.exists_sampler`).
* `Prob`, `Stat`: expectations and statistical distance.
* `Homomorphic/` (entry point `Homomorphic.lean`): gadget matrices over a ring and the binary digits
  of `ℤ_q[X]/(X^N + 1)` (cslib-frontier's `Cslib.Negacyclic`), NAND circuits, and their homomorphic evaluation on BGG+ encodings and
  Ring-GSW ciphertexts (the key relation and the Ring-GSW invariant).
* `LeftoverHash`: the leftover hash lemma for `x ↦ A · x` with a uniform matrix over any finite ring
  and binary inputs (`isTwoUniversal_binaryHash`, `closeTo_binaryHash`).
* `BoxSampler`: one try of preimage sampling by box rejection (Lyubashevsky–Wichs); its law does
  not depend on the trapdoor (`boxSample_eq`).
* `Flood`: noise flooding over `ℤ_q[X]/(X^N + 1)`: wide uniform errors hide a fixed shift
  (`closeTo_floodLaw_add`).
* `FloodRing`: the same for one ring element (`floodRing`, `closeTo_floodRing_add`) and for
  independent families shifted by elements of bounded norm (`closeTo_pi_floodRing_add_le`).
* `RingLWEInst`: the registry's Ring-LWE laws as laws on ring elements (`ringReal`,
  `ringLWE_realLaw_eq`, `ringLWE_idealLaw_eq`).
* `CoinMaps`: samples from fair coins (`bitsToZMod`, `uniform_bitsToZMod`).
* `BitLaw`: laws that are images of `m` uniform bits, closed under `pure`, `map`, `bind` and
  independent products; uniform residues mod `2^K`.
* `Decode`: threshold decoding of a bit `M · ⌊q/2⌋ + e` in `ℤ_q` and in `ℤ_q[X]/(X^N + 1)`, exact when
  `4|e| + 2 < q`.
* `Algo/`: bit-level algorithms, first-order loops over words proven equal to the mathematical
  definitions, with step counts — `Words` (fixed-width arithmetic mod `2^K` on `zmodEnc` words),
  `RingWords` (negacyclic addition and schoolbook multiplication on `ringEnc` words), `MatWords`
  (matrix sums and products, the binary gadget `G̲` and `G̲⁻¹`, the BGG+ NAND `G̲ − A G̲⁻¹(B)`),
  `SLPWords` (`EvalF` of programs and the key-matrix sum on words), `FhatLoop` (the compiler of `f̂`
  with explicit orders and gadget coefficients, equal to `fhatSLP` at the chosen orders), `Coins`
  (one try of box rejection as a function of a fixed number of fair coins), `SimWords` (the
  simulated short matrices `slpSim`/`evalSim` of `KeyGen*` on words, both binary gadgets).
* `ProgAlgo/`: the word algorithms of `Algo/` as programs of the verified tape language
  (`SigabaNeo.Tape.Prog`, compiled to machines by `Prog.toMachine`), with their laws, length and
  time bounds and state counts; interface in `ProgAlgo/Spec` (laws placed on any distinct tapes,
  bounds `C · (L + 1) ^ d`, state counts) — `Blocks` (block-wise programs on ring words: `addRW`,
  `subRW`), `MulAlg` (the product by Horner's rule in `X⁻¹`), `RingProgs` and `MulRW` (`mulRW`),
  `Digits` (`digitRW`, `monoW`, `constW`), `MatAdd` (`matAddW`, `matSubW`), `MatMul` (`matMulW`),
  `Gadget` (`ginvW`, `gadW`), `Nand` (`nandPKW`), `SimTmpl` (the content templates `gadW`,
  `gswGadW`, `zeroW`, `oneW` of the simulation step), `KeySum` (the key-matrix sum `keySumMW` read
  from the final store of an SLP evaluator, and `W_f`: the sum plus one block; bounds, per tape by
  the abstract interpreter, in `KeySumT`).
* `Automorphism/`: the automorphisms `σ_k : X ↦ X^k` of `R[X]/(X^n + 1)` for lookup tables over
  exponents (ePrint 2026/2539 §3.2, §4.3) — `Interface` (the abstract `ExpRing`), `Coeffs` (`σ_k` on
  coefficients), `Ring` (`σ_k` is a ring endomorphism for odd `k`; monomials), `Norm` (`σ_k` is a signed
  permutation of the coefficients and preserves `cnorm`, `ℓ₁`, `rnorm`), `Sieve` (Lemma 7), `Instance` (`Negacyclic R n` as an
  `ExpRing`: `expRingOf`, `expRing` for odd `q`, `expRingMersenne` for `q = 2^K − 1`), `Basis` (`H = ⟨g⟩`, `g = 1 + 2n/W`, and its
  binary basis `g^(2^j)`), `LUT` (Lemma 8 over an abstract `ExpRing`: `α_{k,L}`, `v_{k,L}`, the
  sums over `H` and over the binary basis, the rounds).
-/
