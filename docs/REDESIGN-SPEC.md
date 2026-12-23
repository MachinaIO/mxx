# mxx Redesign Specification (SigabaNeo-Based Lean-First Architecture)

**Status:** Proposed specification (pre-implementation).  
**Companion document:** [`docs/SIGABANEO-ADDITIONS-SPEC.md`](SIGABANEO-ADDITIONS-SPEC.md) (detailed specification for the `MachinaIO/SigabaNeo` additions, implemented first).
**Implementation layout note:** This design document records the initial redesign plan. In the implemented repository, legacy `crates/` and `lwemodel/` have been removed, `std/` (`Lattices`) holds the migrated lattice library plus `GeneralCircularRLWE` (zero `SigabaNeoStd.Lattices` imports remain), implementation-agnostic primitives live at `schemes/{fhe/FHE.lean, pe/PE.lean, io/IO.lean}`, and concrete schemes use short 1-layer Lean packages (`Bgv`, `Tfhe`, `RingBTVW`, `ExpLUT`; see [`README.md`](../README.md) for the authoritative live layout and Stage 1 / Stage 2 boundary).

This document specifies a clean-slate redesign of `mxx` on top of
[`SigabaNeo`](https://github.com/MachinaIO/SigabaNeo) (baseline: `main` at commit `009efaab`,
which includes PR #60's standalone Lean verification layer and PR #62's oracle-agnostic
`IdealObfuscation`, `PseudorandomOracle`, and `StatefulOracle` DSL; plus lessons from
`MachinaIO/SigabaNeo#59` for Lean-native IR + Lachesis PTX verification and `MachinaIO/mxx#178`
for domain-agnostic execution/planning).

Backward compatibility with the current Rust-first `mxx` crates is intentionally dropped. Only
concrete Rust/CUDA opcode implementations, reusable GPU runtime/planning mechanics, and
cryptographic protocol constructions are salvaged; every DSL, IR framework, proof-generation
pipeline, and crate boundary is rebuilt from scratch for minimal complexity.

---

## 1. Design Goals and Scope

1. **Lean-first source of truth.** Lean 4 (pinned to `SigabaNeo`'s toolchain,
   `leanprover/lean4:v4.36.0-rc2`) is the primary language for primitives, problems, IRs,
   algorithms, and proofs. Rust and CUDA/HIP are execution backends, not statement generators.
2. **SigabaNeo as the end-to-end domain-agnostic engine.** `SigabaNeo` owns the entire
   domain-agnostic pipeline—verification, hardware opcode equivalence semantics, and hardware
   execution/GPU planning/benchmark estimation—while keeping `SigabaNeo/Trusted/` and
   `sigaba verify` pure Lean and free of Rust/CUDA/LWE dependencies.
3. **mxx as the concrete cryptography and implementation repository.** `mxx` owns all
   cryptography-specific assets: the upstream `SigabaNeoDSL` and local `MxxStd`, LWE
   hardness models (`lwemodel/`), primitive problems, AI-designed reusable IRs, Rust/CUDA opcode
   implementations, and concrete primitive implementations with `sigaba submission` proofs.
4. **Target primitives.**
   - **Predicate Encryption (PE)** — reusing `PredicateEncryption` from `SigabaNeo`.
   - **Fully Homomorphic Encryption (FHE)** — defined in `primitives/MxxPrimitives/FHE.lean`.
   - **Ideal Obfuscation (iO)** — using `IdealObfuscation` from `SigabaNeo` PR #62 (JLLW
     Definitions 6–7, oracle-agnostic mediated model).
   - **Functional Encryption (FE)** and **Witness Encryption (WE)** are removed.
   - Each primitive supports **multiple competing implementations** (`implementations/<prim>/<impl>/`),
     which may share an IR or use different IRs.
5. **AI-designed, reusable IRs without a rigid meta-framework.** Humans do not dictate a fixed
   IR or maintain a heavyweight `MxxCore` / `Mxx.IR.Contract` abstraction. AI agents freely
   design, share, and extend IRs under `irs/<ir-name>/`, provided each IR supplies:
   - a Lean Turing machine (`SigabaNeo.Machine 0`) definition for every pure opcode;
   - a deterministic compiler parameterized by its opcode TM table, producing
     `(κ : ℕ) → SigabaNeo.Impl P.sig (Oracle.join (uses.map P.oracles.get)).ops` (used directly
     as `implementation` in `sigaba submission`);
   - Rust (x86-64 `SigabaX86Image`) and/or CUDA (`.ptx`) opcode implementations with
     machine-checked proofs of **functional equivalence** (`DetEquiv`) and—for randomized
     opcodes—**exact input-output distribution (`PMF`) equality** (`RandEquiv`) against the
     opcode's Lean TM definition.
6. **Two Verification Stages (distinct from implementation milestones M0–M4):**
   - **Verification Stage 1 (current target): IR / opcode-level backend equivalence.** Prove Lean
     TM equivalence against pinned x86-64 images (`SigabaX86Image`) and pinned `.ptx` text for
     every opcode in the certified table, bind `sigaba submission` to the designated compiler
     applied to that table (with exclusive dispatch by the compiler treated as Stage 1 TCB), and
     discharge concrete `Fits` + `Nonempty (In p)` profile witnesses.
   - **Verification Stage 2 (next milestone): whole-primitive end-to-end equivalence.** Lift
     opcode equivalence across the compiler glue, host control glue, memory plan, and CUDA launch
     graph so the entire executable primitive binary is proved equivalent to the `sigaba submission`
     TM.

---

## 2. Repository Split: `SigabaNeo` vs. `mxx`

The boundary follows one rule with no exceptions: **everything domain-agnostic lives in
`SigabaNeo`; everything cryptography- or lattice-specific lives in `mxx`.** (Existing
`SigabaNeoStd`, `SigabaNeoDSL`, and `python/lwemodel` remain untouched in `SigabaNeo` for now;
temporary duplication with `mxx` is explicitly accepted.)

### 2.1 `SigabaNeo` (Domain-Agnostic End-to-End Platform — Canonical Layout in `docs/SIGABANEO-ADDITIONS-SPEC.md` §2)

```text
SigabaNeo/
├── SigabaNeo/Trusted/                   # Untouched minimal pure-Lean TCB
├── bin/sigaba & python/                 # Verifier CLI + lazy `sigaba_hardware.py` dispatch
├── hardware-verify/                     # Nested Lake package (isolated from `sigaba verify`)
│   └── SigabaNeoHardware/               #   Equiv.lean, X86.lean, PTX.lean, Audit.lean
└── runtime/                             # Nested Cargo workspace (zero lattice knowledge)
    ├── crates/
    │   ├── sigaba-exec-graph/           #   ExecGraph, TileExpr, validation, JSON/bincode
    │   ├── sigaba-kernel-abi/           #   SigabaKernel.h, SHA-256 PTX & X86 image loaders
    │   ├── sigaba-runtime/              #   CPU runner, GPU (W,C) planner, gpu_memory, tile_schedule,
    │   │                                #   gpu_timing_cache, FrozenGpuPlan, artifact_store, HTML profiler
    │   └── sigaba-runtime-cli/          #   `sigaba-runtime` binary
    └── gpu/                             #   SigabaKernel.h, GpuPlatform.h, Runtime/Control/Hip .cu
```

### 2.2 `mxx` (Concrete Cryptography, IRs, and Implementations)

To satisfy `SigabaNeo`'s strict package-resolution and external-snapshot rules
(`sigaba_verify.py` requires snapshots outside `--project`, and `sigaba_project.py` requires a
matching `lean-toolchain` and `lake-manifest.json` in every selected Lake package and forbids
shadowing provisioned `SigabaNeoDSL`/`SigabaNeoStd` roots), every standalone Lake package below
carries its own pinned `lean-toolchain` (`leanprover/lean4:v4.36.0-rc2`), `lakefile.toml`, and
`lake-manifest.json`, with module paths matching declared module names:

```text
mxx/
├── approved/                            # External frozen snapshots (*.problem.json), outside every
│                                        #   Lake project root so `sigaba statement snapshot --out`
│                                        #   and `sigaba verify --against` pass unmodified
├── std/                                 # Standalone Lake package `MxxStd` (lean-toolchain, lakefile.toml,
│                                        #   lake-manifest.json, MxxStd.lean, MxxStd/*:
│                                        #   Machines.{Prog,Compose,Inline,Pack}, Lattices)
├── lwemodel/                            # LWE hardness estimator & Python cross-check (ported from
│                                        #   SigabaNeo python/lwemodel + lwe_hardness.py; pairs with
│                                        #   MxxStd.Lattices.Hardness; replaces lattice_estimator.rs)
│
├── primitives/                          # Standalone Lake package `MxxPrimitives` (reviewed specs)
│   ├── lean-toolchain
│   ├── lakefile.toml                    #   require SigabaNeo, MxxStd
│   ├── lake-manifest.json
│   └── MxxPrimitives/
│       ├── PE.lean                      #   MxxPrimitives.PE (PredicateEncryption + sigaba problem)
│       ├── FHE.lean                     #   MxxPrimitives.FHE (sigaba primitive FHE + sigaba problem)
│       └── IdealObf.lean                #   MxxPrimitives.IdealObf (re-exports SigabaNeoStd.Foundations.IdealObfuscation)
│
├── irs/                                 # Reusable, AI-designed IRs (shared across primitives & impls)
│   ├── lattice-ir/                      #   Pure-Lean Lake package `LatticeIR` (SigabaNeo + MxxStd only)
│   │   ├── lean-toolchain
│   │   ├── lakefile.toml
│   │   ├── lake-manifest.json
│   │   ├── LatticeIR/
│   │   │   ├── IR.lean                  #     IR syntax, parametric `compileWith`, `ExecGraph` export
│   │   │   └── Opcodes.lean             #     Per-opcode `SigabaNeo.Machine 0`, specs, cost lemmas
│   │   ├── rust/                        #     no_std Rust crates -> pinned SigabaX86Image artifacts
│   │   ├── cuda/                        #     CUDA/PTX kernels -> pinned .ptx artifacts
│   │   ├── kernels.json                 #     Kernel manifest mapping (opId, backend) -> artifact path/sha256
│   │   └── equiv/                       #     [Stage 1b proposal for `LatticeIREquiv`]
│   │       ├── lean-toolchain
│   │       ├── lakefile.toml            #       require SigabaNeoHardware, LatticeIR
│   │       ├── lake-manifest.json
│   │       └── LatticeIREquiv/
│   │           ├── X86.lean             #       DetEquiv / RandEquiv for pinned SigabaX86Image ops
│   │           ├── PTX.lean             #       DetEquiv / RandEquiv for pinned .ptx ops
│   │           └── AllOpcodes.lean      #       Combined theorem covering every opcode in this IR
│   └── <other-ir>/                      #   AI may add parallel IRs freely without disturbing existing ones
│
└── implementations/                     # Multiple implementations per primitive
    ├── pe/
    │   ├── explut/                      #   Submission Lake package (NO SigabaNeoHardware / lachesis)
    │   │   ├── lean-toolchain
    │   │   ├── lakefile.toml            #     require SigabaNeo, MxxStd, MxxPrimitives, LatticeIR
    │   │   ├── lake-manifest.json
    │   │   ├── Protocol.lean            #     IR-level algorithm construction
    │   │   ├── Submission.lean          #     sigaba submission (impl := IR.compileWith tm protocol) + proofs
    │   │   └── audit/                   #     [Stage 1b proposal for `sigaba verify-opcodes`]
    │   │       ├── lean-toolchain
    │   │       ├── lakefile.toml        #       require SigabaNeoHardware, SubmissionPkg, LatticeIREquiv
    │   │       ├── lake-manifest.json
    │   │       └── Audit.lean           #       Opcode coverage + `isDefEq` submission binding + Fits
    │   └── ring-btvw/
    ├── fhe/
    │   ├── bgv/
    │   └── tfhe/
    └── io/
        └── <impl>/
```

---

## 3. Primitive Specifications and Submissions

### 3.1 Predicate Encryption (`primitives/MxxPrimitives/PE.lean`)

Reuses `PredicateEncryption` (from `SigabaNeo`'s `AdvancedEncryption/PE.lean` / `MxxStd`):
- **Algorithms:** `setup () → (mpk, msk) [randomized]`, `enc (mpk, x, μ) → (ct) [randomized]`,
  `keyGen (msk, C) → (sk) [randomized]`, `dec (sk, C, ct) → (μ)`.
- **Requirements:** `correctness (t : Growth)` (`Pr[DecryptionError] ≤ 1 / t`) and
  `attributeHiding (t : Growth)` (`∃ Sim, DecisionHard (AttributeHiding Sim) at t`).
- **Problems:** Fixes attribute universe `Attr`, message space `Msg`, predicate class `Pred`
  (e.g., `BranchingPrograms` with canonical table encoding), targets, and allowed assumptions.

### 3.2 Fully Homomorphic Encryption (`primitives/MxxPrimitives/FHE.lean`)

Defined with `sigaba primitive FHE` (verified to elaborate on `leanprover/lean4:v4.36.0-rc2`):

```lean
sigaba primitive FHE where
  types
    PK SK EVK CT Msg
    Circ ⊆ Msg → Msg

  given (unary κ)

  algorithms
    KeyGen ()                             → (pk : PK, sk : SK, evk : EVK)  randomized
    Enc    (pk : PK, m : Msg)             → (ct : CT)                      randomized
    Eval   (evk : EVK, C : Circ, ct : CT) → (ct' : CT)
    Dec    (sk : SK, ct : CT)             → (m : Msg)

  game EvalError :=
    ((C : Circ), (m : Msg)) ← receive
    (pk, sk, evk) ← KeyGen
    ct ← Enc pk m
    ct' ← Eval evk C ct
    m' ← Dec sk ct'
    return m' ≠ C m

  game INDCPA (isReal : Bool) :=
    (pk, sk, evk) ← KeyGen
    send (pk, evk)
    ((m₀ : Msg), (m₁ : Msg)) ← receive
    ct ← Enc pk (if isReal then m₀ else m₁)
    send ct

  requirement Correct (t : Growth) := Pr[EvalError] ≤ 1 / t
  requirement IndCpa  (t : Growth) := DecisionHard INDCPA at t
```

- Multi-input circuits instantiate `Msg` as a vector/tuple or define a multi-input variant.
- Leveled FHE (BGV) vs. bootstrapped FHE (TFHE) are distinguished by the circuit class `Circ`
  fixed in each `sigaba problem`. Optional compactness is stated as a plain Lean `Prop`.

### 3.3 Ideal Obfuscation (`schemes/io/primitive/MxxIOPrimitive/IdealObf.lean`)

Reuses the oracle-agnostic `IdealObfuscation` from `SigabaNeo` `main` (`009efaab`, PR #62;
Jain–Lin–Luo–Wichs Definitions 6–7):
- **Oracle model:** Works with *any* mediated idealized oracle (`advDirect := fun _ ↦ false`,
  preserving `isPublic` for honest algorithms and the real-world `Query` handler while preventing
  direct adversary bypass—such as `PseudorandomOracle` or `RandomOracle`).
- **Algorithms:** `Obf (P : Programs) → (c : ObfProg) [randomized]`,
  `Eval (c : ObfProg, x : Input) → (y : Output)`.
- **Requirements:**
  - `Model`: `1 ≤ sgbO.ops ∧ ∀ i, sgbO.advDirect i = false`.
  - `Correct (δ : ℕ → ℝ)`: `Pr[EvaluationError] ≤ δ κ`.
  - `IdealSecure (t s : Growth)`: `∃ S₁ within s, ∃ S₂ within s, ∃ S₃ within s, DecisionHard (RealOrIdeal S₁ S₂ S₃) at t`,
    where `S₂` (at `Challenge`) and `S₃` (on subsequent `Query` calls) receive only `blackBox P`,
    never `P`'s circuit description.
- **Concrete execution of oracle-aided submissions:** Pure opcode predicates (`DetEquiv` /
  `RandEquiv`) certify `Machine 0` opcodes. Any idealized oracle channel used by an Ideal
  Obfuscation or ROM submission (`ops > 0`) is instantiated operationally via
  `ExecNode::OracleCall` (or a concrete verified hash/PRF opcode) and recorded explicitly in the
  operational trust boundary.

### 3.4 Approved Snapshots and Verification Workflow

1. Freeze a reviewed problem from the standalone `primitives/` package into the external
   `approved/` directory:
   ```sh
   sigaba statement snapshot \
     --project /abs/path/to/mxx/primitives \
     --dependency MxxStd=/abs/path/to/mxx/std \
     --module MxxPrimitives.<Mod> --problem <ProblemName> \
     --out /abs/path/to/mxx/approved/<name>.problem.json --json
   ```
2. Verify any implementation's `sigaba submission` using the two-tier verification workflow
   ([`scripts/verify_submissions.py`](../scripts/verify_submissions.py)):
   - **Lightweight audit (`--mode fast`, development & PR CI):** runs incremental `lake build`,
     exact `approved/*.problem.json` source-match check, static source-policy audit (rejecting
     `sorry`, `admit`, `axiom`, `unsafe`, `partial`, `implemented_by`, `extern`, and
     metaprogramming escape hatches), and Lean `SigabaNeo.Submission` binding + `#print axioms`
     check (standard axioms only). Shared dependencies use the local Lake cache.
     ```sh
     python3 scripts/verify_submissions.py --mode fast --target all
     ```
   - **Full replay audit (`--mode full`, final release & submission gate ONLY):** invokes
     `SigabaNeo`'s `sigaba verify --against` for clean-room recompilation and full Lean kernel
     replay (`base.toKernelEnv.replay`):
     ```sh
     sigaba verify \
       --project /abs/path/to/mxx/implementations/<prim>/<impl> \
       --dependency MxxStd=/abs/path/to/mxx/std \
       --dependency MxxPrimitives=/abs/path/to/mxx/primitives \
       --dependency LatticeIR=/abs/path/to/mxx/irs/lattice-ir \
       --module <SubmissionModule> --theorem <SubmissionName> \
       --against /abs/path/to/mxx/approved/<name>.problem.json --json
     ```
3. **Stage 1b prospective example.** The following `hardware-verify` workflow assumes future
   `equiv/` and `audit/` packages and illustrative certificate names. It is outside the
   current submission checks. Verify opcode equivalence, designated compiler `isDefEq`
   submission binding, approved problem
   match, concrete `Fits` + `Nonempty` witnesses, and artifact digests from the separate `audit/`
   package, emitting an `audit-record.json` consumed once at load/plan time by
   `SigabaNeo/runtime/` (`--submission-project` automatically grants `SubmissionPkg` to the audit
   resolver; `--submission-dependency` grants apply to the submission resolver, `--dependency`
   grants apply to the audit resolver; shared modules across both closures are checked for
   identical resolved module records and the frozen submission `.olean`s are reused read-only
   when compiling `audit/`; `SigabaNeoHardware`/`lachesis` are mounted as separately provisioned
   trusted libraries):
   ```sh
   sigaba verify-opcodes \
     --project /abs/path/to/mxx/implementations/<prim>/<impl>/audit \
     --submission-project /abs/path/to/mxx/implementations/<prim>/<impl> \
     --submission-dependency MxxStd=/abs/path/to/mxx/std \
     --submission-dependency MxxPrimitives=/abs/path/to/mxx/primitives \
     --submission-dependency LatticeIR=/abs/path/to/mxx/irs/lattice-ir \
     --dependency MxxStd=/abs/path/to/mxx/std \
     --dependency MxxPrimitives=/abs/path/to/mxx/primitives \
     --dependency LatticeIR=/abs/path/to/mxx/irs/lattice-ir \
     --dependency LatticeIREquiv=/abs/path/to/mxx/irs/lattice-ir/equiv \
     --module Audit --cert auditCert \
     --manifest /abs/path/to/mxx/irs/lattice-ir/kernels.json \
     --scope approved_submission_bound \
     --opcode-spec-const LatticeIR.Opcodes.spec \
     --hw-spec-const LatticeIREquiv.AllOpcodes.hwSpec \
     --submission-module Submission --submission-theorem <SubmissionName> \
     --compiler-const LatticeIR.compileWith --protocol-const Protocol.protocol \
     --against /abs/path/to/mxx/approved/<name>.problem.json \
     --emit-audit-record /tmp/audit-record.json --json
   ```

---

## 4. AI-Designed IRs and Opcode Contract

There is no fixed human-designed IR and no mandatory meta-framework (`MxxCore` / `Mxx.IR.Contract`).
Any IR package `irs/<ir-name>/` is a reusable module consisting of:

1. **Pure Lean IR & Opcode TMs (`IR.lean`, `Opcodes.lean`):**
   - Arbitrary types, opcode enum `Op`, static parameter type `Param : Op → Type`, hardware-fit
     predicate `Fits : (o : Op) → Param o → Prop`, and program type `Program`.
   - One `SigabaNeo.Machine 0` per pure opcode `(o, p)` with `Deterministic` proofs where
     applicable.
   - A deterministic parametric compiler `compileWith` accepting the opcode TM dispatch family and
     producing `(κ : ℕ) → SigabaNeo.Impl P.sig (Oracle.join (uses.map P.oracles.get)).ops`
     (with `ops = 0` for oracle-free protocols and `ops > 0` for oracle-aided protocols such as
     Ideal Obfuscation), supporting either closed nullary-constructor `Op` coverage or
     `Fin N`-indexed dispatch coverage (`docs/SIGABANEO-ADDITIONS-SPEC.md` §3.5).
   - An `ExecGraph` exporter for concrete parameter instantiations.
2. **Native Opcode Implementations (`rust/`, `cuda/`):**
   - **CPU (`rust/`):** Compiled to page-separated, relocation-free `SigabaX86Image` (`no_std`
     Rust or asm).
   - **GPU (`cuda/`):** Compiled or written as `.ptx` (NVIDIA CUDA verified via Lachesis; AMD HIP
     uses HSACO as an uncertified execution path requiring `--allow-unaudited` until an AMD ISA
     model exists).
   - **Opcode contract (L1–L5):**
     - **L1 (operational assumption for benchmarking):** Execution work shape depends only on
       static `Param o` (including tile `(start, len)`), not input byte values; not implied by
       `DetEquiv`/`RandEquiv`. Data-dependent retries live in IR `Until` loops.
     - **L2 (proved by `DetEquiv`/`RandEquiv`):** Memory accesses stay strictly within declared
       input views, `scalar_params`, `rodata`, `coins`, output views, `scratch`, `status`, and
       local stack; writes stay strictly within declared output views (plus explicitly permitted
       `allowedAliases`), `scratch`, `status`, and local stack; observable outputs are independent
       of arbitrary initial `scratch` and stack contents; callee-saved registers are preserved.
     - **L3:** Zero dynamic memory allocation.
     - **L4:** Stateless across calls; randomness enters solely via the explicit `coinBytes`
       buffer (bytes, LSB-first bit order).
     - **L5:** GPU kernels perform no host synchronization.
3. **Opcode Equivalence Package (`equiv/`):**
   - Separate Lake package depending on `SigabaNeoHardware` proving `DetEquiv` / `RandEquiv`
     against trusted `x86Semantics` and `ptxSemantics` for all `p` satisfying `Fits o p` (including
     all multi-GPU tile widths and tails for `TileParallel` opcodes).

---

## 5. Trust Boundary: Verification Stage 1 vs. Verification Stage 2

| Component | Stage 1 (IR / Opcode-Level) | Stage 2 (Whole-Primitive End-to-End) |
| --- | --- | --- |
| Lean 4 kernel + `{propext, Classical.choice, Quot.sound}` | Trusted (TCB) | Trusted (TCB) |
| `SigabaNeo/Trusted/` + `sigaba verify` | Trusted (TCB) | Trusted (TCB) |
| Approved `approved/*.problem.json` + assumption definitions | Human-reviewed (TCB) | Human-reviewed (TCB) |
| `SigabaNeo/hardware-verify/` (`x86Semantics`, `ptxSemantics`, `Audit.lean`) | Human-reviewed (TCB) | Human-reviewed (TCB) |
| `SigabaNeoDSL`, `MxxStd`, IR syntax, `Protocol.lean`, `Submission.lean` | **Machine-verified** (`sigaba verify --against`) | **Machine-verified** |
| Per-opcode `SigabaX86Image` & `.ptx` bytes (`rustc`/`nvcc` excluded from TCB) | **Machine-verified** (`DetEquiv`/`RandEquiv` + `audit-record.json` at load/plan time) | **Machine-verified** |
| `IR.compileWith` surrounding glue + `SigabaNeo/runtime/` control glue (loops, memory arena, CUDA launch graph, host↔device copies, multi-entry callbacks, inter-call input encoding preservation) | **TCB in Stage 1** (checked via differential testing on deterministic / tape-correspondence fixtures; raw memory safety proved per opcode) | **Machine-verified** (whole-schedule & host-glue refinement à la `SigabaNeo#59` `IRSchedule`/`DenseChecked`) |
| Concrete instantiation of idealized oracles (`ExecNode::OracleCall`) | Operational TCB (heuristic ROM/PrO instantiation) | Operational TCB |
| External entropy source (OS CSPRNG supplying `coinBytes` buffers) | Operational TCB | Operational TCB (transferable via TV-distance bound) |
| `ptxas`, CUDA/HIP driver, OS ABI, CPU/GPU hardware | Operational TCB | Operational TCB |

---

## 6. Disposition of Existing `mxx` Crates (`1ddf8d93`)

| Current Path | Disposition | Notes |
| --- | --- | --- |
| `crates/func-enc` | **Delete** | FE abolished |
| `crates/we` | **Delete** | WE abolished |
| `crates/io` | **Delete** | Replaced by Lean `schemes/io/primitive/MxxIOPrimitive/IdealObf.lean` (Ideal Obfuscation; originally planned as `primitives/MxxPrimitives/IO.lean`) |
| `crates/dsl` | **Delete** | Rust DSL replaced by Lean-first IRs |
| `crates/ir-core` (incl. `crates/ir-core/lean`) | **Delete** | Replaced by `SigabaNeo` + `irs/` |
| `crates/backends/src/gpu_{schedule,graph_memory,execution_plan,runtime_direct,physical_lowering,physical_control,subgraph_kernel,io_worker,runtime_io}.rs`, `artifact.rs`, `host_control.rs`, `executor.rs`, `gpu/include/{SubgraphKernel.h,GpuPlatform.h}`, `gpu/src/{Runtime.cu,Control.cu,HipGraphSchedule.cu}` | **Extract & generalize → `SigabaNeo/runtime/`** | Strip lattice types/NTT domain logic; generalize to `ExecGraph` + `TileParallel` + `SigabaKernel.h` (see `docs/SIGABANEO-ADDITIONS-SPEC.md` §4.3) |
| `crates/backends/src/lattice_estimator.rs` | **Delete** | Replaced by `mxx/lwemodel/` + `MxxStd.Lattices.Hardness` |
| `crates/backends/gpu/src/matrix/`, `crates/backends/src/{poly,matrix,sampler}/` | **Salvage → `mxx/irs/lattice-ir/{rust,cuda}/`** | Repackaged as L1–L5 opcode kernels with pinned `SigabaX86Image` / `.ptx` artifacts |
| `crates/fhe`, `crates/pe`, `crates/exponent-lut`, `crates/khe` | **Salvage algorithm designs → `mxx/implementations/{fhe,pe}/`**, then **delete `crates/`** | Rewritten as Lean IR protocols + `sigaba submission` proofs |

---

## 7. Implementation Milestones (M0–M4)

- **Milestone M0 — `SigabaNeo` Additions (Priority 1; see `docs/SIGABANEO-ADDITIONS-SPEC.md` §6):**
  Deliver PRs 1–4 in `MachinaIO/SigabaNeo` (`hardware-verify/` X86 + Audit + PTX/Lachesis,
  `runtime/` `ExecGraph` + CPU runner + full GPU `(W, C)` planner & linear-interpolation estimator,
  and lazy `sigaba` CLI subcommands), preserving `coreDigest` and all existing `SigabaNeo` tests.
- **Milestone M1 — `mxx` Skeleton & Minimal Vertical Slice:**
  Use upstream `SigabaNeoDSL` and create `MxxStd`, `lwemodel/`, `primitives/MxxPrimitives/{PE,FHE,IO}.lean`,
  and external `approved/*.problem.json`; delete abolished crates (`func-enc`, `we`, `io`); run
  one minimal IR and implementation end-to-end through `sigaba verify --against`,
  `sigaba verify-opcodes`, `sigaba plan`, `sigaba bench`, and `sigaba run` (CPU + GPU).
- **Milestone M2 — Shared Lattice IR (`irs/lattice-ir/`):**
  Port core lattice opcodes (RNS arithmetic, NTT, tiled MatMul, gadget decomposition,
  Gaussian/ternary/uniform samplers, trapdoor/preimage samplers) with `DetEquiv`/`RandEquiv`
  proofs for `SigabaX86Image` and `.ptx`.
- **Milestone M3 — Production Implementations & Legacy Deletion:**
  Build `implementations/pe/{explut, ring-btvw}/`, `implementations/fhe/{bgv, tfhe}/`, and
  `implementations/io/<impl>/`; delete remaining legacy `crates/`.
- **Milestone M4 — Verification Stage 2 (Whole-Primitive End-to-End Equivalence):**
  Extend `SigabaNeo/hardware-verify/` and `SigabaNeo/runtime/` so exported `LaunchPlan` /
  `MemoryPlan` and host/compiler glue are formally refined against the `sigaba submission` TM.
