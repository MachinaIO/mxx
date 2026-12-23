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
| Scheme-agnostic lattice assumptions | [`std/`](std/) (`MxxStd`) | Single scheme-agnostic circular/KDM Module-LWE assumption extending upstream `SigabaNeoStd` ([`GeneralCircularRLWE`](std/MxxStd/Lattices/GeneralCircularRLWE.lean)): adds arbitrary public functions `shift` of the secret(s) to Module-LWE samples with no scheme-specific concepts (`evk`, `relin`, `BK`, `KSK`). Shared LWE/Ring-LWE/Module-LWE/TM foundations are imported directly from `SigabaNeoStd`. |
| Shared lattice IR & ABI v1 CUDA | [`irs/lattice-ir/`](irs/lattice-ir/) (`LatticeIR`) | Shared typed DAG IR (`Op`, `Graph`, `PGraph`, `OpSemSpec`), structural TM compiler (`LatticeIR.Compiler`: `compileGraph`, `compileGraph_run`, `compileGraph_runPMF`, `compileDesignWith`), probabilistic semantics (`RandInterpreter`, `Graph.runPMF`), `sigaba-exec-graph` v1 DAG lowering (`ExecGraph`, `AbiV1`), and shared Lachesis-decodable ABI v1 PTX kernels ([`cuda/lattice_ir_abi_v1.cu`](irs/lattice-ir/cuda/lattice_ir_abi_v1.cu), [`cuda/kernels.json`](irs/lattice-ir/cuda/kernels.json)). |
| FHE schemes | [`schemes/fhe/`](schemes/fhe/) | Primitive & closed `sigaba problem` specs ([`primitive/`](schemes/fhe/primitive/): `PublicKeyFHE`, `SecretKeyFHE`, `BgvFHE`, `TfheFHE`) paired with sibling `sigaba submission` packages [`bgv/`](schemes/fhe/bgv/) (`Bgv`, 0 custom opcodes) and [`tfhe/`](schemes/fhe/tfhe/) (`Tfhe`, 1 local custom opcode `tfhe.blind_rotation` + [`cuda/tfhe_blind_rotation_abi_v1.cu`](schemes/fhe/tfhe/cuda/tfhe_blind_rotation_abi_v1.cu)). |
| Predicate Encryption schemes | [`schemes/pe/`](schemes/pe/) | Primitive & closed `sigaba problem` specs ([`primitive/`](schemes/pe/primitive/): `PredicateEncryption`, `GrowingBranchingPE`, `PECore`) paired with sibling packages [`ring-btvw/`](schemes/pe/ring-btvw/) (`MxxImplPERingBTVW`) and [`explut/`](schemes/pe/explut/) (`ExpLUT`, 0 custom opcodes). |
| Ideal Obfuscation primitive | [`schemes/io/`](schemes/io/) | Re-export of upstream `SigabaNeoStd.Foundations.IdealObfuscation` ([`primitive/`](schemes/io/primitive/): `MxxIOPrimitive.IdealObf`; no separate local problem yet). |
| Approved problem snapshots | [`approved/`](approved/) | Frozen `sigaba-problem-v1` snapshots (`fhe-bgv.problem.json`, `fhe-tfhe.problem.json`, `pe-explut.problem.json`) checked byte-for-byte by `verify_submissions.py` and `sigaba_cli.py verify --against`. |
| Concrete LWE estimator | [`lwemodel/`](lwemodel/) | Python LWE concrete-hardness estimator and Lean mirror cross-checks against `SigabaNeoStd`. |
| Build & audit scripts | [`scripts/`](scripts/) | Two-tier Lean submission auditor ([`verify_submissions.py`](scripts/verify_submissions.py)), deterministic PTX builder & manifest generator ([`build_ptx.sh`](scripts/build_ptx.sh)), and regression tests ([`tests/test_verify_submissions.py`](scripts/tests/test_verify_submissions.py)). |

See [`docs/REDESIGN-SPEC.md`](docs/REDESIGN-SPEC.md) and
[`docs/SIGABANEO-ADDITIONS-SPEC.md`](docs/SIGABANEO-ADDITIONS-SPEC.md) for the full architecture
and Stage 1 / Stage 2 verification boundary.

### Stage 1 vs. Stage 2 Scope

- **Stage 1 (implemented in this repository):**
  - Closed `sigaba submission` proofs (`MxxImplFHEBgv.Bgv`, `MxxImplFHETfhe.Tfhe`, `MxxImplPEExpLUT.ExpLUT`) verify the monolithic protocol TM families against `approved/*.problem.json` using standard axioms only (`propext`, `Classical.choice`, `Quot.sound`).
  - Each implementation is accompanied by a typed `LatticeIR` stage design (`design`), certified per-opcode TM contracts (`opTable_spec`), and structural DAG preview exporters (`stageExecGraphJson`); BGV and TFHE additionally provide native arithmetic profile proofs (`NativeProfile.lean`) and concrete PTX-bound ABI v1 GPU exporters (`MxxImplFHEBgv.nativeEvalExecGraphJson`, `MxxImplFHETfhe.nativeNandExecGraphJson`), while ExpLUT provides a single-layer schematic IR preview.
  - All 24 checked-in ABI v1 PTX kernels (25 `opId`s) decode cleanly under Lachesis `decodeKernelText` with 6 `.u64` ABI parameters, zero `.global` declarations, zero `%envreg`, zero `trap`, and zero `.cc.` carry instructions.
- **Stage 2 (deferred):**
  - End-to-end whole-schedule refinement proving that `LatticeIR.compileGraph` on each full protocol design equals the monolithic submission TM family.
  - Machine-checked Lachesis PTX / x86-64 hardware equivalence certificates (`audit/` packages) binding each native kernel to its Lean `opTable` TM.

## Verification & Build Commands

### 1. Lightweight submission audit (`--mode fast`, dev & PR CI)

Runs incremental `lake build`, verifies exact byte-for-byte agreement with `approved/*.problem.json`
(nonempty closure containing the declared problem module), scans `std/`, `schemes/*/primitive/`,
`irs/lattice-ir/`, `schemes/pe/ring-btvw/`, and the target implementation for forbidden constructs
(`sorry`, `admit`, `axiom`, `unsafe`, `partial`, `implemented_by`, `extern`, `initialize`, `addDecl`),
and checks `SigabaNeo.Submission.Goal` binding and standard-axiom-only dependencies:

```sh
python3 scripts/verify_submissions.py --mode fast --target all
python3 -m unittest discover -s scripts/tests -p 'test_verify_submissions.py'
```

### 2. Full clean-room replay (`--mode full`, final release & submission gate)

Invokes `SigabaNeo`'s `sigaba_cli.py verify --against` for hermetic recompilation and Lean kernel
replay (`base.toKernelEnv.replay`):

```sh
python3 scripts/verify_submissions.py --mode full --target bgv \
  --sigaba-cli /path/to/SigabaNeo/python/sigaba_cli.py
```

### 3. Reproducible ABI v1 PTX build & `lwemodel` tests

```sh
bash scripts/build_ptx.sh
python3 -m unittest discover -s lwemodel/tests
```

## License

See [`LICENSE`](LICENSE).
