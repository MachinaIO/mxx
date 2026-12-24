# mxx

**Design, prove, and execute lattice-based cryptographic protocols end-to-end: Lean 4 formal
specifications and Turing-machine security/correctness/cost proofs verified against
[SigabaNeo](https://github.com/MachinaIO/SigabaNeo), paired with shared `LatticeIR` lowering and
Lachesis-decodable ABI v1 GPU PTX kernels executed on `sigaba-runtime`.**

> **Status:** research code under active development. It has not been audited.

## Repository Layout

`mxx` is a Lean-first multi-package repository (`leanprover/lean4:v4.36.0-rc2`) pinned to
`MachinaIO/SigabaNeo` (`009efaab` for submission verification; `94d88e0+` `sigaba-runtime` for
ABI v1 GPU execution):

| Layer | Path | Responsibility |
| --- | --- | --- |
| Lattice standard library | [`std/`](std/) (`Lattices`) | Self-contained lattice library migrated from `SigabaNeoStd/Lattices` plus the scheme-agnostic circular/KDM Module-LWE assumption ([`GeneralCircularRLWE`](std/Lattices/GeneralCircularRLWE.lean)): LWE/Ring-LWE/Module-LWE hardness, discrete Gaussians, trapdoors, Leftover Hash Lemma, BGG+/Ring-GSW homomorphic algebra, automorphisms, Mersenne/ring word tape programs, and lattice-dependent machine bridges. Zero `SigabaNeoStd.Lattices` imports remain in `mxx`. |
| Shared lattice IR & ABI v1 CUDA | [`irs/lattice-ir/`](irs/lattice-ir/) (`LatticeIR`) | Shared typed DAG IR (`Op`, `Graph`, `PGraph`, `OpSemSpec`), structural TM compiler (`LatticeIR.Compiler`: `compileGraph`, `compileGraph_run`, `compileGraph_runPMF`, `compileDesignWith`), probabilistic semantics (`RandInterpreter`, `Graph.runPMF`), `sigaba-exec-graph` v1 DAG lowering (`ExecGraph`, `AbiV1`), and shared Lachesis-decodable ABI v1 PTX kernels ([`cuda/lattice_ir_abi_v1.cu`](irs/lattice-ir/cuda/lattice_ir_abi_v1.cu), [`cuda/kernels.json`](irs/lattice-ir/cuda/kernels.json)). |
| LaTeX algorithm IR | [`irs/algo-ir/`](irs/algo-ir/) (`AlgoIR`) | Minimal IR whose reviewed source is LaTeX pseudocode ([`tex/`](irs/algo-ir/tex/)), a Lean program proved to print back to that file, and a proved rule for replacing a whole function by one optimized implementation. Covers TFHE `KeySwitch` and BGV `ModUp`; no scheme submission uses it yet. |
| FHE primitive & schemes | [`schemes/fhe/`](schemes/fhe/) | Implementation-agnostic `FHE` primitive ([`FHE.lean`](schemes/fhe/FHE.lean): `PublicKeyFHE` only, zero lattice dependencies) paired with sibling `sigaba submission` packages [`bgv/`](schemes/fhe/bgv/) (`Bgv`, problem `Bgv.BgvFHE` in [`Bgv/Problem.lean`](schemes/fhe/bgv/Bgv/Problem.lean), 0 custom opcodes) and [`tfhe/`](schemes/fhe/tfhe/) (`Tfhe`, public-key Regev-style CGGI TFHE, problem `Tfhe.TfheFHE` in [`Tfhe/Problem.lean`](schemes/fhe/tfhe/Tfhe/Problem.lean), 1 local custom opcode `tfhe.blind_rotation` + [`cuda/tfhe_blind_rotation_abi_v1.cu`](schemes/fhe/tfhe/cuda/tfhe_blind_rotation_abi_v1.cu)). |
| Predicate Encryption primitive & schemes | [`schemes/pe/`](schemes/pe/) | Implementation-agnostic `PE` primitive ([`PE.lean`](schemes/pe/PE.lean): `PredicateEncryption` and `BranchingProgram`, zero lattice dependencies) paired with sibling packages [`ring-btvw/`](schemes/pe/ring-btvw/) (`RingBTVW`) and [`explut/`](schemes/pe/explut/) (`ExpLUT`, problem `ExpLUT.GrowingBranchingPE` in [`ExpLUT/Problem.lean`](schemes/pe/explut/ExpLUT/Problem.lean), 0 custom opcodes). |
| Ideal Obfuscation primitive | [`schemes/io/`](schemes/io/) | Implementation-agnostic `IO` primitive ([`IO.lean`](schemes/io/IO.lean): re-export of `SigabaNeoStd.Foundations.IdealObfuscation`, zero lattice dependencies). |
| Approved problem snapshots | [`approved/`](approved/) | Frozen `sigaba-problem-v1` snapshots (`fhe-bgv.problem.json`, `fhe-tfhe.problem.json`, `pe-explut.problem.json`) checked byte-for-byte by `verify_submissions.py` and `sigaba_cli.py verify --against`. |
| Build & audit scripts | [`scripts/`](scripts/) | Two-tier Lean submission auditor ([`verify_submissions.py`](scripts/verify_submissions.py)), deterministic PTX builder & manifest generator ([`build_ptx.sh`](scripts/build_ptx.sh)), and regression tests ([`tests/test_verify_submissions.py`](scripts/tests/test_verify_submissions.py)). |

See [`docs/REDESIGN-SPEC.md`](docs/REDESIGN-SPEC.md) and
[`docs/SIGABANEO-ADDITIONS-SPEC.md`](docs/SIGABANEO-ADDITIONS-SPEC.md) for the full architecture
and Stage 1 / Stage 2 verification boundary.

### Stage 1 vs. Stage 2 Scope

- **Stage 1 (implemented in this repository):**
  - Closed `sigaba submission` proofs (`Bgv.Bgv`, `Tfhe.Tfhe`, `ExpLUT.ExpLUT`) verify the monolithic protocol TM families against `approved/*.problem.json` using standard axioms only (`propext`, `Classical.choice`, `Quot.sound`).
  - Each implementation is accompanied by a typed `LatticeIR` stage design (`design`), certified per-opcode TM contracts (`opTable_spec`), and structural DAG preview exporters (`stageExecGraphJson`); BGV and TFHE additionally provide native arithmetic profile proofs (`NativeProfile.lean`) and concrete PTX-bound ABI v1 GPU exporters (`Bgv.nativeEvalExecGraphJson`, `Tfhe.nativeNandExecGraphJson`), while ExpLUT provides a single-layer schematic IR preview.
  - All 24 checked-in ABI v1 PTX kernels (25 `opId`s) decode cleanly under Lachesis `decodeKernelText` with 6 `.u64` ABI parameters, zero `.global` declarations, zero `%envreg`, zero `trap`, and zero `.cc.` carry instructions.
- **Stage 2 (deferred):**
  - End-to-end whole-schedule refinement proving that `LatticeIR.compileGraph` on each full protocol design equals the monolithic submission TM family.
  - Machine-checked Lachesis PTX / x86-64 hardware equivalence certificates (`audit/` packages) binding each native kernel to its Lean `opTable` TM.

## Verification & Build Commands

### 1. Lightweight submission audit (`--mode fast`, dev & PR CI)

Runs incremental `lake build`, verifies exact byte-for-byte agreement with `approved/*.problem.json`
(nonempty closure containing the declared problem module), scans `std/`, `schemes/`,
`irs/lattice-ir/`, and the target implementation for forbidden constructs
(`sorry`, `admit`, `axiom`, `unsafe`, `partial`, `implemented_by`, `extern`, `initialize`, `addDecl`),
and checks `SigabaNeo.Submission.Goal` binding and standard-axiom-only dependencies:

```sh
python3 scripts/verify_submissions.py --mode fast --stream-build --target all
python3 -m unittest discover -s scripts/tests -p 'test_verify_submissions.py'
```

### 2. Full clean-room replay (`--mode full`, final release & submission gate)

Invokes `SigabaNeo`'s `sigaba_cli.py verify --against` for hermetic recompilation and Lean kernel
replay (`base.toKernelEnv.replay`):

```sh
python3 scripts/verify_submissions.py --mode full --target bgv \
  --sigaba-cli /path/to/SigabaNeo/python/sigaba_cli.py
```

### 3. Reproducible ABI v1 PTX build

```sh
bash scripts/build_ptx.sh
```

## License

See [`LICENSE`](LICENSE).
