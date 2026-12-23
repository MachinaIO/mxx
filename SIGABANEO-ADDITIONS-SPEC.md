# SigabaNeo Hardware Verification and Runtime Additions Specification

**Status:** Proposed specification (ready for implementation handoff to `MachinaIO/SigabaNeo`).  
**Target repository:** `MachinaIO/SigabaNeo` (baseline: `main` at commit `009efaab`, `leanprover/lean4:v4.36.0-rc2`, CLI `0.9.0`).  
**Companion document:** [`REDESIGN-SPEC.md`](REDESIGN-SPEC.md) (overall `SigabaNeo` + `mxx` architecture in `MachinaIO/mxx`).

This specification is written to be **self-contained for a contributor or AI agent working in
`MachinaIO/SigabaNeo` with no prior conversation context**. It explains *why* these additions
exist, what design alternatives were explicitly rejected, and the exact technical specification
for adding domain-agnostic **opcode-level hardware verification (x86-64 and PTX)** and
**execution / GPU auto-planning / linear-interpolation benchmarking** to `SigabaNeo` without
disturbing `SigabaNeo/Trusted/`, `sigaba verify`, or existing libraries.

---

## 0. Background, Motivation, and Design Decisions

### 0.1 The End-to-End Goal

Historically, `SigabaNeo` verified cryptographic proofs over abstract Turing machines
(`SigabaNeo.Machine`), while `MachinaIO/mxx` was a separate Rust-first lattice DSL and GPU
runtime that exported correctness claims to Lean. The two ecosystems were disconnected:

- `mxx` had strong GPU execution features—automatic `(W, C)` parallelism tuning under a GPU
  memory budget, lane-independent scratch memory scheduling, multi-GPU partitioning, CUDA/HIP
  Graph replay, and 1/2-probe linear-interpolation benchmark estimation—but its Rust/CUDA kernels
  were not formally linked to a `SigabaNeo` submission.
- `SigabaNeo` (after PR #60 and PR #62) became a clean standalone Lean verification layer
  including oracle-agnostic `IdealObfuscation` (`SigabaNeoStd/Foundations/IdealObfuscation.lean`),
  and PR #59 demonstrated Lean-native typed IR + Lachesis PTX verification for ExpLUT predicate
  encryption, but `SigabaNeo` lacked a general, domain-agnostic hardware verification and GPU
  execution/benchmarking layer.

The overarching goal is to unify them into an **end-to-end pipeline** where cryptographic
primitives designed and proved in Lean compile into verified, high-performance hardware programs:

1. **`SigabaNeo`** becomes the **100% domain-agnostic end-to-end platform**:
   - Design/proof verification (`SigabaNeo/Trusted/`, `sigaba verify` — already built)
   - Opcode-level hardware equivalence (`hardware-verify/`: Lean TM ↔ x86-64 and PTX)
   - Hardware execution, GPU auto-planning, and benchmark estimation (`runtime/`)
2. **`mxx`** is being rewritten from scratch (zero backward compatibility) on top of `SigabaNeo`
   as the **concrete cryptography and lattice implementation suite** (targeting PE, FHE, and Ideal
   Obfuscation, with FE and WE abolished), hosting AI-designed IRs, concrete Rust/CUDA opcode
   kernels, and multiple competing `sigaba submission` implementations per primitive.

### 0.2 Key Architectural Decisions (and Why)

| Decision | Rationale |
| --- | --- |
| **Put `hardware-verify/` and `runtime/` in `SigabaNeo`, not `mxx`** | Neither depends on lattices, rings, LWE, PE, FHE, or Ideal Obfuscation. Keeping all domain-agnostic verification and execution/benchmarking in `SigabaNeo` makes `SigabaNeo` end-to-end for *any* cryptographic domain, while `mxx` stays purely concrete crypto/lattice IRs and implementations. |
| **Leave `SigabaNeoStd`, `SigabaNeoDSL`, and `python/lwemodel` untouched in `SigabaNeo`** | Concrete cryptography assets (`SigabaNeoStd`, `SigabaNeoDSL`, `python/lwemodel`) will be copied/migrated into `mxx` under distinct module roots (`MxxDSL`, `MxxStd`) so temporary duplication is accepted without shadowing. Leaving them untouched in `SigabaNeo` preserves `coreDigest`, existing tests, and approved snapshots. |
| **Keep `hardware-verify/` and `runtime/` as nested packages outside root `lakefile.toml` and `docker/Dockerfile`** | `SigabaNeo` `main` (`009efaab`) hashes `lakefile.toml`, `SigabaNeo/**`, `SigabaNeoDSL/**`, and `SigabaNeoStd/**` into `coreDigest`, enforces a strict module allowlist in `SigabaNeo/Trusted/Check.lean`, and ships a pure-Lean verifier container. Nested packages preserve `coreDigest` byte-for-byte, keep Rust/CUDA/Lachesis out of `sigaba verify`, and require zero changes to `Trusted/Check.lean`. |
| **Do NOT dictate a fixed IR or meta-framework (`MxxCore` / `Mxx.IR.Contract`)** | AI agents freely design, share, and extend IRs for new schemes. `SigabaNeo/hardware-verify/` defines only concrete ISA-bound opcode equivalence predicates (`DetEquiv`, `RandEquiv`) directly over `SigabaNeo.Machine`, plus an isolated audit checker (`Audit.lean`), imposing zero constraints on IR syntax. |
| **Verification Stage 1 = IR/opcode-level equivalence; Stage 2 = whole-primitive end-to-end equivalence** | Lesson from `SigabaNeo#59`: verifying individual kernels/opcodes is modular and tractable, while verifying the entire fused host + CUDA launch graph is much larger. Stage 1 verifies every opcode (Lean TM ↔ pinned x86-64 / PTX) and binds `Submission.data.impl` to the designated `IR.compileWith` application on the certified TM family (with exclusive use of that table and surrounding compiler/runtime glue treated as Stage 1 TCB); whole-schedule and compiler-glue refinement is explicitly Stage 2. |
| **Require exact `PMF` equality (not identical bit-order replay) for randomized opcodes (`RandEquiv`)** | Randomized opcodes take an explicit bounded fair-coin buffer (`coinBytes`), never calling hidden OS/HW RNGs. Requiring exact pushforward `PMF` equality over uniform byte buffers certifies distributional agreement with `SigabaNeo.Machine.run` while allowing GPU kernels to slice and consume coin bytes across parallel lanes in a different order than a sequential TM. |
| **Include `TileParallel` alongside `Parallel` in `ExecGraph`** | Current `mxx` (`gpu_schedule.rs`, `gpu_runtime_direct.rs`) optimizes two independent axes: wave width `W` (`Parallel` loops) and column/tile width `C` (batched matrix/preimage columns), and extrapolates full-width timings from representative tiles/waves without running every column. Modeling sliceable axes as opaque `TileParallel { total, min_tile, max_tile, body(start, len) }` preserves the entire `(W, C)` planner, multi-GPU interval scheduler, and linear-interpolation estimator with zero matrix/lattice knowledge. |
| **Verify compiled x86-64 images and `.ptx` text directly; enforce identity at audit and load/plan time only** | Verifying post-compilation bytes removes `rustc`, LLVM, and `nvcc` from the TCB. Performing all SHA-256 and audit-record checks once at module load / plan time keeps the GPU/CPU execution replay hot path free of extra overhead. |

### 0.3 Explicit Non-Goals (What NOT to Build)

- **Do NOT** modify or delete `SigabaNeo/Trusted/**`, `SigabaNeoDSL/**`, `SigabaNeoStd/**`,
  `python/lwemodel/**`, `python/sigaba_runtime.py` (`VERSION = "0.9.0"` — see §1), root
  `lakefile.toml`, root `lake-manifest.json`, `lean-toolchain`, `docker/Dockerfile`, or
  `.dockerignore`.
- **Do NOT** introduce a mandatory IR syntax, `MxxCore`, or IR-contract typeclass in `SigabaNeo`.
- **Do NOT** put any lattice, ring, CRT, NTT, LWE, PE, FHE, or Ideal Obfuscation types into
  `hardware-verify/` or `runtime/`.
- **Do NOT** add Rust or CUDA dependencies to `sigaba verify`, `sigaba doctor`, or the existing
  verifier Docker image.
- **Do NOT** add per-launch hashing, extra D2H synchronizations, or runtime hot-path verification
  checks that degrade GPU/CPU replay throughput.
- **Two-tier Lean verification workflow:** During ordinary development and PR CI, callers use
  lightweight incremental checks (`lake build` + approved-snapshot source match + static
  source-policy audit + `SigabaNeo.Submission` binding and `#print axioms` check; implemented in
  `mxx`'s `scripts/verify_submissions.py --mode fast`). Full clean-room `sigaba verify` /
  `sigaba verify-opcodes` kernel replay (`--mode full`) is invoked **only** for final release /
  submission gates. As a follow-up optimization on `SigabaNeo`, pre-verified shared libraries
  (e.g., Mathlib / frozen approved bases) may be mounted as read-only pre-checked bases so full
  replay checks only the implementation delta without weakening soundness.
- **Do NOT** attempt Verification Stage 2 (whole-primitive host-glue + CUDA-launch-graph proofs)
  in PRs 1–4.

### 0.4 Primary Reference Commits and Files

| Source | Commit / PR | What to Reference |
| --- | --- | --- |
| `MachinaIO/SigabaNeo` | `main` @ `009efaab` (PR #60, #61, #62) | `SigabaNeo/Trusted/Check.lean` (replay/axiom/forbidden-code/approval closure checks to mirror in `Audit.lean`), `python/sigaba_verify.py` (snapshot validation & frozen approved compilation), `python/sigaba_runtime.py` (`coreDigest`, Bubblewrap runner, `VERSION`), `python/sigaba_cli.py`, `python/tests/test_distribution.py`, `SigabaNeo/Trusted/Oracle.lean` (`advDirect`). |
| `MachinaIO/SigabaNeo` | PR #59 (`SoraSuegami/explut-predicate-encryption-proof`) | `gpu/explut_pe/verified_gate/prepare.py` (porting Lachesis `bf40794a187f21ede9e3550bc983d5f448fa6117` to Lean `v4.36.0-rc2`), `gpu/explut_pe/verified_gate/README.md` (`KDecoded`, existence + universal readback), `gpu/explut_pe/lachesis_verify/` (PTX proofs), `Fits` guard, abort-aware joint laws. |
| `MachinaIO/mxx` | `main` @ `1ddf8d93` | Authoritative runtime sources to extract and generalize into `SigabaNeo/runtime/`: `crates/backends/src/gpu_schedule.rs`, `gpu_graph_memory.rs` (+ `gpu_graph_memory/*`), `gpu_execution_plan.rs`, `gpu_runtime_direct.rs` (+ `gpu_runtime_direct/gpu_timing_cache.rs`), `gpu_physical_{lowering,control}.rs`, `gpu_subgraph_kernel.rs`, `artifact.rs`, `gpu_io_worker.rs`, `gpu_runtime_io.rs`, `host_control.rs`, `executor.rs`; native GPU sources `crates/backends/gpu/include/{SubgraphKernel.h,GpuPlatform.h}` and `crates/backends/gpu/src/{Runtime.cu,Control.cu,HipGraphSchedule.cu}`. |
| `MachinaIO/mxx` | PR #178 (`claude/dsl-simplification-arbitrary-compute-e010f1`) | `ARCHITECTURE-SPEC.md` §3.1–3.6 (domain-agnostic control model, leaf contract L1–L5). |

---

## 1. Baseline Invariants (Verified Against `SigabaNeo` `main` @ `009efaab`)

The existing standalone verifier in `SigabaNeo` enforces strict content-addressed invariants:

- **`coreDigest`** (`python/sigaba_runtime.py`): hashes `lean-toolchain`, `lakefile.toml`,
  `lake-manifest.json`, `SigabaNeo.lean`, `SigabaNeo/**/*.lean`, `SigabaNeoDSL.lean`,
  `SigabaNeoDSL/**/*.lean`, `SigabaNeoStd.lean`, and `SigabaNeoStd/**/*.lean`.
- **`verifierDigest`** (`python/sigaba_runtime.py`): hashes `bin/sigaba`,
  `python/sigaba_cli.py`, `python/sigaba_verify.py`, `python/sigaba_project.py`,
  `python/sigaba_runtime.py`, `python/sigaba_statement.py`, and `python/Resolve.lean`.
- **Distribution version lock** (`python/tests/test_distribution.py`): asserts that
  `sigaba_runtime.VERSION` matches the plugin and marketplace manifests. **Do NOT bump
  `VERSION` inside PRs 1–4**; leave version bumping to a coordinated release PR.
- **Module ownership allowlist** (`SigabaNeo/Trusted/Check.lean`): rejects any `/libroot/SigabaNeo/`
  module outside `SigabaNeo`, `SigabaNeo.Trusted.*`, `SigabaNeo.Standings`, `SigabaNeoStd.*`,
  and `SigabaNeoDSL.*`.
- **Verifier Docker image** (`docker/Dockerfile`, `.dockerignore`): installs only Bubblewrap,
  Python 3, Elan, and Lean (`SigabaNeo`, `SigabaNeoDSL`, `SigabaNeoStd`); excludes
  `python/sigaba_hardware.py` and contains zero Rust/CUDA tools.

### Non-Regression Requirements

1. **Zero changes to `SigabaNeo/Trusted/`, `SigabaNeoDSL/`, `SigabaNeoStd/`, `python/lwemodel/`,
   `python/sigaba_runtime.py`, root `lakefile.toml`, root `lake-manifest.json`, `lean-toolchain`,
   `docker/Dockerfile`, and `.dockerignore`.**
   - **`coreDigest` remains byte-for-byte identical** to `009efaab`, keeping every existing
     approved problem snapshot valid without re-approval.
   - All existing `SigabaNeo` tests (`lake build`, `tests/Standings.lean`, `tests/Submission.lean`,
     `python/tests/*`, `tests/container_smoke.py`) pass unchanged.
2. **Complete isolation of hardware dependencies:**
   - `hardware-verify/` is a **nested Lake package** (`hardware-verify/lakefile.toml`) whose
     `.olean` artifacts never enter root `.lake/build/lib/lean/`.
   - `runtime/` is a **nested Cargo workspace** (`runtime/Cargo.toml`).
   - `python/sigaba_cli.py` lazily imports `python/sigaba_hardware.py` inside a `try ... except
     ModuleNotFoundError` block only for hardware subcommands, returning exit `2` with
     `phase: "environment"` inside the minimal verifier Docker image.

---

## 2. Target Additions Layout in `MachinaIO/SigabaNeo`

Paths below are relative to the `MachinaIO/SigabaNeo` repository root. This layout is canonical
(and mirrored identically by `REDESIGN-SPEC.md`).

```text
SigabaNeo/
├── (existing files untouched: SigabaNeo/, SigabaNeoDSL/, SigabaNeoStd/, python/lwemodel/, ...)
│
├── hardware-verify/                     # [NEW] Nested Lake package (v4.36.0-rc2)
│   ├── lean-toolchain                   #   Same as root: leanprover/lean4:v4.36.0-rc2
│   ├── lakefile.toml                    #   require SigabaNeo from ".."; require lachesis (PR 2)
│   ├── lake-manifest.json
│   ├── SigabaNeoHardware.lean           #   Umbrella import
│   ├── SigabaNeoHardware/
│   │   ├── Equiv.lean                   #   AbiLayout, OpcodeOutcome, PtxLaunchConfig,
│   │   │                                #   RelationalSemantics, DetEquiv, RandEquiv, AuditCert
│   │   ├── X86.lean                     #   SigabaX86Image, decoder, SysV AMD64 relational model
│   │   ├── PTX.lean                     #   Lachesis KDecoded adapter & PTX relational model (PR 2)
│   │   └── Audit.lean                   #   Bubblewrap checker (#sigaba_verify_opcodes)
│   └── tests/                           #   Det, Rand, Tile, approved-binding & negative tests
│
├── runtime/                             # [NEW] Nested Cargo workspace (Rust + optional CUDA/HIP)
│   ├── Cargo.toml
│   ├── crates/
│   │   ├── sigaba-exec-graph/           #   Canonical ExecGraph, TileExpr, validation, JSON/bincode
│   │   ├── sigaba-kernel-abi/           #   SigabaKernel.h, SHA-256 PTX Driver API & X86 image loaders
│   │   ├── sigaba-runtime/              #   CPU runner, GPU (W,C) planner, gpu_memory, tile_schedule,
│   │   │                                #   gpu_timing_cache, FrozenGpuPlan, artifact_store, HTML profiler
│   │   └── sigaba-runtime-cli/          #   `sigaba-runtime` binary invoked by CLI
│   └── gpu/
│       ├── include/
│       │   ├── SigabaKernel.h           #   Domain-agnostic ABI v1 header (contiguous views)
│       │   └── GpuPlatform.h            #   Ported CUDA/HIP platform header
│       └── src/
│           ├── Runtime.cu               #   Ported graph runtime + CUDA Driver API PTX dispatch
│           ├── Control.cu               #   Ported device-native conditional control nodes
│           └── HipGraphSchedule.cu      #   Ported HIP host-scheduled region support
│
└── python/
    ├── sigaba_cli.py                    # [SMALL EDIT] Lazy dispatch for 4 hardware subcommands
    └── sigaba_hardware.py               # [NEW] Bubblewrap runner for `verify-opcodes` and
                                         #   subprocess wrapper for `plan` / `bench` / `run`
```

---

## 3. Component 1: `hardware-verify/` (Opcode-Level Equivalence Package)

### 3.1 Lake Configuration (`hardware-verify/lakefile.toml`)

- **PR 1:** Requires only `SigabaNeo` (`path = ".."`), keeping `X86.lean` + `Equiv.lean` +
  `Audit.lean` completely dependency-free beyond `SigabaNeo` (`cslib-frontier`, `Mathlib`).
- **PR 2:** Adds a pinned, self-contained `v4.36.0-rc2` port of `lachesis` (derived from upstream
  commit `bf40794a187f21ede9e3550bc983d5f448fa6117`, including its PTX parser, execution model,
  `FloatLib`, and existence/program proofs, committed cleanly with no runtime patching script).
  The exact Git URL and 40-character commit SHA must be pinned in `hardware-verify/lakefile.toml`
  and `hardware-verify/lake-manifest.json` before PR 2 merges.
- Consumer IR equivalence packages (e.g., `mxx/irs/<ir>/equiv/`) depend on `SigabaNeoHardware`
  by local path; consumer `Submission.lean` packages never depend on `SigabaNeoHardware` or
  `lachesis`.

### 3.2 Unified Contiguous Multi-View ABI (ABI v1) and Equivalence Predicates (`SigabaNeoHardware/Equiv.lean`)

All four layers—Lean (`AbiLayout`), x86-64 (`X86.lean`), PTX (`PTX.lean`), and `ExecGraph` /
`SigabaKernel.h`—share **one versioned ABI (`ABI v1`)** with **contiguous byte views**
(`{ ptr: u64, len: u64 }`; no strided view ambiguity in certified ABI v1):

- Each opcode accepts `numInputs` contiguous input views, `numOutputs` contiguous output views, a
  read-only `scalarParams : List UInt64`, a scratch buffer of `scratchBytes`, an explicit
  read-only fair-coin buffer of `coinBytes` (zero for deterministic opcodes; **bytes** is the sole
  coin unit everywhere, LSB-first bit order within each byte), and a 4-byte `status` word
  (`0` = success, `1` = algorithmic abort, `≥ 2` = fault).
- **Trusted status interpretation:** `decodeVal` reads **only** output bytes and returns
  `Option (Out p)`; it never inspects `status`. `DetEquiv` and `RandEquiv` enforce status semantics
  directly in trusted definitions (`status = 0` for `.ok y`, `status = 1` for `.abort`; fault
  status `≥ 2` is impossible on valid encoded inputs).
- **Memory safety on arbitrary raw input bytes:** In addition to functional/PMF equivalence on
  valid encodings (`encodeIn x`), both predicates require `MemSafe` for **all** raw `inViews`
  matching `inSizes` (returning `status ∈ {0, 1, 2}` safely with framing preserved, never causing
  OOB access, data races, or callee-saved clobber even on malformed bytes).
- **Explicit alias & constructive layout admissibility:** `allowedAliases : List (Fin numInputs × Fin numOutputs)`
  defaults to `[]`. Every alias `(i, j) ∈ allowedAliases` must satisfy
  `inSizes i = outSizes j ∧ inAligns i = outAligns j`; the aliased range receives **RW**
  permission initialized with `inViews i`, while all non-aliased `inViews` are strictly **R-only**
  and disjoint from all `outViews`, `scratch`, `status`, and stack, and distinct `outViews` are
  always pairwise disjoint. `AbiLayout` bounds every alignment to a power of two in `[8, 4096]`
  and bounds the **padded total footprint** (including worst-case alignment padding, view
  descriptors, scalar parameters, stack reserve, and image reserve) strictly below `2 ^ 47`;
  `X86.lean` and `PTX.lean` each prove a lemma `exists_admissible_layout` directly from these
  fields so universal quantification over admissible layouts can never be vacuous.

```lean
namespace SigabaNeo.Hardware

/-- Supported trusted ISA backends. Audit reconstructs semantics from this closed enum,
    never from a candidate-supplied `RelationalSemantics` function. -/
inductive BackendKind where
  | x86_64
  | ptx
  deriving DecidableEq, Repr

/-- Pinned native artifact. Digest is NEVER a separate unverified field; `Audit.lean`
    extracts `payload` directly from the replayed kernel term and hashes those exact bytes. -/
structure BackendArtifact where
  kind    : BackendKind
  symbol  : String
  payload : ByteArray
  deriving DecidableEq

/-- Launch geometry for a PTX entry point (ignored / `none` for x86-64). -/
structure PtxLaunchConfig where
  gridX       : UInt32
  gridY       : UInt32
  gridZ       : UInt32
  blockX      : UInt32
  blockY      : UInt32
  blockZ      : UInt32
  sharedBytes : UInt32
  cooperative : Bool := false
  deriving DecidableEq, Repr

/-- Distinguishes algorithmic abort from ABI decode failure (`Option.none`). -/
inductive OpcodeOutcome (α : Type) where
  | ok (val : α)
  | abort
  deriving DecidableEq, Repr

/-- Contiguous multi-view byte ABI (ABI v1) for one opcode at static parameter `p`. -/
structure AbiLayout (In Out : Type) where
  abiVersion     : ℕ := 1
  numInputs      : ℕ
  numOutputs     : ℕ
  paramCount     : ℕ
  inSizes        : Fin numInputs → ℕ
  outSizes       : Fin numOutputs → ℕ
  inAligns       : Fin numInputs → ℕ
  outAligns      : Fin numOutputs → ℕ
  scratchBytes   : ℕ
  coinBytes      : ℕ
  allowedAliases : List (Fin numInputs × Fin numOutputs) := []
  aligns_valid   : (∀ i, 8 ≤ inAligns i ∧ inAligns i ≤ 4096 ∧ Nat.isPowerOfTwo (inAligns i)) ∧
                   (∀ j, 8 ≤ outAligns j ∧ outAligns j ≤ 4096 ∧ Nat.isPowerOfTwo (outAligns j))
  aliases_compat : ∀ pair ∈ allowedAliases,
                     inSizes pair.1 = outSizes pair.2 ∧ inAligns pair.1 = outAligns pair.2
  /-- Constructive padded footprint bound covering every region, worst-case alignment padding,
      16-byte view descriptors, `paramCount * 8` scalar parameters, 1 MiB stack/status reserve,
      and 64 MiB code/rodata image cap (enforced by `decode`). `X86.lean` and `PTX.lean` prove
      `exists_admissible_layout` directly from `aligns_valid` and `footprint_fits`. -/
  footprint_fits :
    (∑ i, (inSizes i + inAligns i)) + (∑ j, (outSizes j + outAligns j)) +
    (numInputs + numOutputs) * 16 + paramCount * 8 + scratchBytes + coinBytes +
    (68 * 1024 * 1024) < 2 ^ 47
  encodeIn       : In → (Fin numInputs → ByteArray)
  encodeIn_len   : ∀ x i, (encodeIn x i).size = inSizes i
  encodeIn_inj   : Function.Injective encodeIn
  encodeOut      : Out → (Fin numOutputs → ByteArray)
  encodeOut_len  : ∀ y j, (encodeOut y j).size = outSizes j
  decodeVal      : (Fin numOutputs → ByteArray) → Option Out
  decode_encode  : ∀ y, decodeVal (encodeOut y) = some y

/-- Trusted relational ISA semantics (instantiated ONLY by `x86Semantics` and `ptxSemantics`).
    `Terminates` asserts that for EVERY admissible initial memory layout respecting
    `(inAligns, outAligns, allowedAliases)` (existence of at least one layout guaranteed by
    `AbiLayout.aligns_valid`/`footprint_fits`), arbitrary initial scratch/stack contents, and
    EVERY allowed ISA execution:
      1. At least one admissible terminating execution exists;
      2. Every allowed execution terminates safely (no OOB access, no RW/WW data race, no
         callee-saved clobber) with framing outside `(outViews, scratch, status, local stack)`;
      3. Every allowed execution produces the exact observable `(status, outViews)`. -/
structure RelationalSemantics (Prog : Type) where
  decode     : BackendArtifact → Option Prog
  Terminates : Prog → (launch : Option PtxLaunchConfig) → (params : List UInt64) →
    (numIn numOut : ℕ) →
    (inViews : Fin numIn → ByteArray) →
    (inAligns : Fin numIn → ℕ) →
    (coins : ByteArray) →
    (outSizes : Fin numOut → ℕ) →
    (outAligns : Fin numOut → ℕ) →
    (scratchBytes : ℕ) →
    (allowedAliases : List (Fin numIn × Fin numOut)) →
    (status : UInt32) →
    (outViews : Fin numOut → ByteArray) → Prop

/-- Uniform distribution over `n`-byte coin buffers (`8 * n` fair bits). -/
noncomputable def uniformCoinBytes (n : ℕ) : PMF ByteArray := ...

/-- Memory safety on arbitrary correctly sized raw input bytes (status 0, 1, or 2=invalid-input). -/
def RawMemSafe {Prog : Type} (sem : RelationalSemantics Prog) (prog : Prog)
    (launch : Option PtxLaunchConfig) (params : List UInt64)
    {In Out : Type} (abi : AbiLayout In Out) : Prop :=
  ∀ (inViews : Fin abi.numInputs → ByteArray) (r : ByteArray),
    (∀ i, (inViews i).size = abi.inSizes i) →
    r.size = abi.coinBytes →
    ∃ status outViews,
      (status = 0 ∨ status = 1 ∨ status = 2) ∧
      sem.Terminates prog launch params abi.numInputs abi.numOutputs
        inViews abi.inAligns r abi.outSizes abi.outAligns abi.scratchBytes
        abi.allowedAliases status outViews

/-- Deterministic opcode equivalence (`Prop` definition — elaborates cleanly in Lean 4.36). -/
def DetEquiv {Param : Type} {In Out : Param → Type} {Prog : Type}
    (sem : RelationalSemantics Prog)
    (fits : Param → Prop)
    (tm : (p : Param) → SigabaNeo.Machine 0)
    (encIn : (p : Param) → In p → List Bool)
    (encOut : (p : Param) → Out p → List Bool)
    (encIn_inj : ∀ p, fits p → Function.Injective (encIn p))
    (encOut_inj : ∀ p, fits p → Function.Injective (encOut p))
    (abi : (p : Param) → AbiLayout (In p) (Out p))
    (scalarParams : Param → List UInt64)
    (launchCfg : Param → Option PtxLaunchConfig)
    (art : BackendArtifact) : Prop :=
  (∀ p, fits p → (tm p).Deterministic) ∧
  (∀ p, fits p → (abi p).coinBytes = 0) ∧
  (∀ p, fits p → (scalarParams p).length = (abi p).paramCount) ∧
  ∃ prog, sem.decode art = some prog ∧
    ∀ p, fits p →
      RawMemSafe sem prog (launchCfg p) (scalarParams p) (abi p) ∧
      ∀ x : In p,
        ∃ outViews y,
          sem.Terminates prog (launchCfg p) (scalarParams p) (abi p).numInputs (abi p).numOutputs
            ((abi p).encodeIn x) (abi p).inAligns ByteArray.empty (abi p).outSizes (abi p).outAligns
            (abi p).scratchBytes (abi p).allowedAliases 0 outViews ∧
          (abi p).decodeVal outViews = some y ∧
          (tm p).run (encIn p x) = PMF.pure (encOut p y)

/-- Randomized opcode equivalence (`Prop` definition — exact output PMF equality).
    Trusted status law: `status = 0` iff `.ok y`; `status = 1` iff `.abort`; fault `≥ 2` excluded
    on valid encoded inputs. -/
def RandEquiv {Param : Type} {In Out : Param → Type} {Prog : Type}
    (sem : RelationalSemantics Prog)
    (fits : Param → Prop)
    (tm : (p : Param) → SigabaNeo.Machine 0)
    (encIn : (p : Param) → In p → List Bool)
    (encOutcome : (p : Param) → OpcodeOutcome (Out p) → List Bool)
    (encIn_inj : ∀ p, fits p → Function.Injective (encIn p))
    (encOutcome_inj : ∀ p, fits p → Function.Injective (encOutcome p))
    (abi : (p : Param) → AbiLayout (In p) (Out p))
    (scalarParams : Param → List UInt64)
    (launchCfg : Param → Option PtxLaunchConfig)
    (art : BackendArtifact) : Prop :=
  (∀ p, fits p → (scalarParams p).length = (abi p).paramCount) ∧
  ∃ prog, sem.decode art = some prog ∧
    ∀ p, fits p →
      RawMemSafe sem prog (launchCfg p) (scalarParams p) (abi p) ∧
      ∀ x : In p,
        ∃ f : ByteArray → OpcodeOutcome (Out p),
          (∀ r : ByteArray, r.size = (abi p).coinBytes →
            ∃ status outViews,
              sem.Terminates prog (launchCfg p) (scalarParams p) (abi p).numInputs (abi p).numOutputs
                ((abi p).encodeIn x) (abi p).inAligns r (abi p).outSizes (abi p).outAligns
                (abi p).scratchBytes (abi p).allowedAliases status outViews ∧
              ((status = 0 ∧ ∃ y, (abi p).decodeVal outViews = some y ∧ f r = .ok y) ∨
               (status = 1 ∧ f r = .abort))) ∧
          (uniformCoinBytes (abi p).coinBytes).map (fun r => encOutcome p (f r)) =
            (tm p).run (encIn p x)

end SigabaNeo.Hardware
```

- **L1 note:** `DetEquiv` and `RandEquiv` establish functional, memory-safety, and distributional
  equivalence, **not** execution time bounds; L1 (input-independent work shape) is an operational
  assumption of linear-interpolation benchmarking unless separately proved.
- **Tiled opcodes (`TileParallel`):** Tiled opcodes parameterize `Param` by `(baseParams, start,
  len)` with `fits` covering all admissible `(start, len)` pairs—including every per-device tail
  width `1 ≤ len ≤ maxTile`.

### 3.3 x86-64 ISA Semantics and Page-Separated Flat Image (`SigabaNeoHardware/X86.lean`)

- **Relocation-free, page-separated flat image (`SigabaX86Image`):** Eliminates `.so` dynamic
  linker and `.init_array` ambiguity while ensuring clean OS page permissions (`text` RX on
  distinct pages from `rodata` R):
  ```text
  Header (32 bytes, little-endian):
    magic         : [u8; 8] = b"SGBX8601"
    abi_version   : u32     = 1
    entry_offset  : u32     (offset within text section)
    text_offset   : u32     (4096-byte page aligned, >= 4096)
    text_len      : u32
    rodata_offset : u32     (4096-byte page aligned, >= align_up(text_offset + text_len, 4096))
    rodata_len    : u32
  Body:
    padding + text_bytes[0..text_len] + page_padding + rodata_bytes[0..rodata_len]
  ```
  Both `X86.lean` and `sigaba-kernel-abi` load this **exact same `ByteArray`**, mapping the
  `text` page range `PROT_READ | PROT_EXEC` and the `rodata` page range `PROT_READ` at the exact
  same relative offset (`rodata_offset - text_offset`).
- **Exact SysV AMD64 ABI (ABI v1 — 6 register arguments, contiguous views):**
  ```c
  struct SigabaCpuView {
      uint64_t ptr;
      uint64_t len;
  };
  // rdi = scalar_params_ptr (read-only uint64_t[])
  // rsi = in_views_ptr      (read-only SigabaCpuView[numInputs])
  // rdx = out_views_ptr     (read-only descriptor array; pointed bytes are RW)
  // rcx = scratch_ptr       (RW byte[scratchBytes])
  // r8  = coins_ptr         (read-only byte[coinBytes])
  // r9  = status_ptr        (RW uint32_t*; initialized to 0; callee sets 0=ok, 1=abort, 2=invalid_in)
  // returns rax = 0 on normal return
  uint64_t opcode_entry(const uint64_t *params,
                        const struct SigabaCpuView *in_views,
                        const struct SigabaCpuView *out_views,
                        uint8_t *scratch,
                        const uint8_t *coins,
                        uint32_t *status);
  ```
- **Relational machine model (`x86Semantics : RelationalSemantics X86Program`, `launch = none`):**
  - State: 16 64-bit GPRs (`rax`–`r15`), `rip`, `rflags` (`CF`, `ZF`, `SF`, `OF`), flat byte
    memory `UInt64 → UInt8`, explicit permission map (`text=RX`, `rodata/params/in_non_aliased/
    coins=R`, `out/aliased_in/scratch/status/stack=RW`).
  - Register, flag & stack discipline: `x86Semantics.Terminates` quantifies **universally over
    every SysV AMD64 ABI-admissible initial register and flag state**—arbitrary initial values of
    all caller-saved GPRs (`rax`, `r10`, `r11`), arbitrary initial values of all callee-saved
    GPRs (`rbx`, `rbp`, `r12`–`r15`), arbitrary initial `rflags` (`CF`, `ZF`, `SF`, `OF`), and
    every admissible caller return address `ret_addr : UInt64` (any canonical 64-bit address
    disjoint from the opcode's mapped `text`/`rodata`/data/stack regions) stored at `[rsp_init]`.
    Any instruction whose ISA specification leaves a flag **undefined** (e.g., `OF` on multi-bit
    shifts or unspecified `CF`/`OF` outcomes) updates that flag **nondeterministically** (both
    `false` and `true` must satisfy `Terminates`), so verified opcodes cannot rely on undefined
    flag state. Every step stays within the allotted stack frame; termination requires reaching
    `rip = ret_addr` with `rsp = rsp_init + 8`, `[rsp_init]` preserved (equal to `ret_addr`),
    callee-saved registers restored, `rax = 0`, and identical observable `(status, outViews)`
    independent of initial registers, flags, scratch, stack, and `ret_addr`.
  - **Staged instruction set:**
    - **Stage 1 (PR 1):** 64-bit ALU (`add`, `sub`, `adc`, `sbb`, `and`, `or`, `xor`, `neg`,
      `not`), `mul`/`imul`, shifts/rotates (`shl`, `shr`, `sar`, `rol`, `ror`), `cmp`/`test`,
      `jcc`/`setcc`/`cmovcc` over `{CF, ZF, SF, OF}` (explicitly excluding parity `jp`/`jnp` in
      Stage 1), `jmp`/`call`/`ret`, `mov`/`movzx`/`movsx`/`lea`/`push`/`pop`.
    - **Stage 2:** BMI2/ADX (`mulx`, `adcx`, `adox`) and `PF` if needed.
    - **Stage 3 (as needed):** AVX2/SIMD extensions.
  - Validation: `hardware-verify/tests/` cross-checks decoded Stage 1 instructions against native
    x86-64 hardware vectors.

### 3.4 PTX Semantics (`SigabaNeoHardware/PTX.lean` — PR 2)

- **Exact PTX `.entry` ABI v1 signature (generic 64-bit global pointers, matching x86-64 1-to-1):**
  ```ptx
  // SigabaGpuView in global memory: { uint64_t ptr; uint64_t len; } (16 bytes, 8-byte aligned)
  .visible .entry <symbol>(
    .param .u64 params_ptr,       // read-only uint64_t[numParams]
    .param .u64 in_views_ptr,     // read-only SigabaGpuView[numInputs]
    .param .u64 out_views_ptr,    // read-only SigabaGpuView[numOutputs] (pointed bytes RW)
    .param .u64 scratch_ptr,      // RW byte[scratchBytes]
    .param .u64 coins_ptr,        // read-only byte[coinBytes]
    .param .u64 status_ptr        // RW uint32_t* (initial 0; 0=ok, 1=abort, 2=invalid_in)
  )
  ```
- **Lachesis adapter:** Wraps Lachesis's `decodeKernelText` (returning `KDecoded`) into
  `PtxProgram`, validating that the entry point exists and matches the 6 `.param .u64` ABI v1
  signature.
- **Relational model (`ptxSemantics : RelationalSemantics PtxProgram`, `launch = some cfg`):**
  - Requires **existence** of at least one admissible grid execution at `(cfg.grid, cfg.block,
    cfg.sharedBytes, cfg.cooperative)` AND **universal safety & determinism** over all allowed
    Lachesis executions on arbitrary aligned admissible initial heaps (matching `SigabaNeo#59`'s
    `verified_gate` existence + readback pattern).
  - Enforces **read/write and write/write conflict freedom** across concurrent threads between
    barriers, read-only enforcement on `params`/`non-aliased inViews`/`coins`, framing outside
    `(outViews, scratch, status)`, and exact synchronized readback.
- **Target scope:** PTX verification certifies **NVIDIA CUDA** execution (`cuModuleLoadData` on
  the verified `.ptx` text). AMD HIP consumes HSACO code objects, not NVIDIA PTX; HIP remains an
  **uncertified** execution path (`audited: false`, requires `--allow-unaudited`) until an AMD
  ISA model is added.

### 3.5 Isolated Kernel Audit (`SigabaNeoHardware/Audit.lean`)

Mirrors `SigabaNeo/Trusted/Check.lean` and `python/sigaba_verify.py` without modifying Core:

- **Two-phase Bubblewrap isolation & resolver partitioning (`python/sigaba_hardware.py`):**
  1. **Provisioned trusted libraries:** `SigabaNeoHardware` and (for PR 2+) `lachesis` are
     mounted read-only from the provisioned `SigabaNeo/hardware-verify` installation as trusted
     libraries, never as candidate packages.
  2. **Partitioned dependency grants & shared-module identity check:**
     - When `submission_bound` or `approved_submission_bound` is requested, `--submission-project
       SDIR` is resolved by the **submission resolver** using only `--submission-dependency
       NAME=DIR` grants against the provisioned Core `SigabaNeo` (so its `lockDigest` matches
       `--against PROBLEM.json` with zero hardware dependencies).
     - The **audit resolver** (`--project ADIR`) automatically receives `SubmissionPkg=SDIR` from
       `--submission-project` (where `SubmissionPkg` is the submission package's Lake name) plus
       audit-side `--dependency NAME=DIR` grants (shared local packages and `irs/<ir>/equiv`),
       rejecting extraneous unused grants identically to `sigaba_project.py`.
     - **Shared-closure identity enforcement:** Before compiling anything, `sigaba_hardware.py`
       checks that every module appearing in both the submission closure and the audit closure has
       **identical resolved module records** (package name, exact source text, imports, and
       effective Lake options); any mismatch fails closed (`exit 1`, `phase: "ownership"`).
  3. **Staged compilation (reusing frozen submission artifacts):** Copies candidate sources and
     granted local packages into a fresh temp directory. For `approved_submission_bound` scope,
     validates `--against PROBLEM.json` (`approvalDigest`, `leanToolchain`, `coreDigest`, and the
     submission project's `lockDigest`), rejects snapshots inside any project root, and compiles
     the frozen approved problem modules FIRST from the snapshot's own bytes
     (`sigaba_verify.py:42–55, 154–165`). Next compiles the remaining submission closure once,
     freezes those `.olean` artifacts read-only, and compiles only the audit-exclusive modules
     (`irs/<ir>/equiv`, `Audit.lean`) against those exact frozen submission `.olean`s.
  4. **Independent checking:** Runs `#sigaba_verify_opcodes` inside a fresh Bubblewrap sandbox
     loading candidate `.olean`s with `loadExts := false` (**zero candidate initializers run in
     the checker process**), reading `/request.json` (with fresh `requestId`) and writing
     `/out/result.json` to a private writable directory.
- **Trusted checks enforced by `Audit.lean`:**
  1. **Forbidden code & ownership:** Reproduces `Check.lean`'s private `forbiddenCode` +
     `compilerAux` policy locally.
  2. **Trusted semantics reconstruction:** For every opcode entry, `Audit.lean` reconstructs the
     expected `DetEquiv` or `RandEquiv` proposition using the **trusted
     `SigabaNeo.Hardware.x86Semantics` or `SigabaNeo.Hardware.ptxSemantics` constant** (checking
     its declaring module owner), never accepting a candidate-defined `RelationalSemantics`.
  3. **Four explicit audit scopes:**
     - `opcodes_symbolic`: verifies universal `DetEquiv`/`RandEquiv` over `fits`. Vacuous `fits`
       is permitted only in this symbolic scope; **`runtime/` rejects `opcodes_symbolic` audit
       records for certified execution.**
     - `opcodes_profile`: requires kernel-checked **`fits p` AND `Nonempty (In p)`** witnesses for
       every concrete profile `(op, p)` (or proved range `∀ start len, ...` for `TileParallel`),
       rejecting vacuous `fits := fun _ => False` and empty `In p := Empty`. When
       `--opcode-spec-const S_sem` and `--hw-spec-const S_hw` are supplied (required in
       `submission_bound` / `approved_submission_bound`), `Audit.lean` enforces the full
       two-tier spec binding below.
     - `submission_bound`: includes all `opcodes_profile` checks, validates the closed submission
       declaration, owner, target, and registry (`Check.lean:45–69`), and verifies **two-tier
       designated IR-spec & compiler binding** (preserving package isolation so `Submission.lean`
       never imports `SigabaNeoHardware`):
       - The caller/operator explicitly identifies:
         1. `--opcode-spec-const S_sem` (owned by the pure IR module `irs/<ir>/Opcodes.lean`,
            outside `audit/`, containing **only** pure Lean/`SigabaNeo` types: `(Param, tmFamily,
            In, Out, fits, encIn, encOutOpt, opId)`—zero `SigabaNeoHardware` imports!),
         2. `--hw-spec-const S_hw` (owned by the IR's hardware-equivalence package
            `irs/<ir>/equiv/`, outside `audit/`, indexed by `(entry, backend : BackendKind)` so
            one opcode supports both `x86_64` [`launchCfg = none`] and `ptx` [`launchCfg = some
            cfg`], supplying `(abi, scalarParams, launchCfg)` over `S_sem`'s exact `(Param, In,
            Out)`),
         3. `--compiler-const C` (owned by the pure IR module, outside `audit/`), and
         4. `--protocol-const P` (owned by the protocol/submission module, outside `audit/`).
       - `Audit.lean` verifies ownership of `S_sem`, `S_hw`, `C`, and `P`, checks `isDefEq`
         between `submission.data.impl` and `C S_sem.tmFamily P`, checks **injectivity of
         `S_sem.opId`** across all covered entries (rejecting empty or duplicate `opId`s and
         deriving every emitted `audit-record.json` `"opId"` directly from evaluating
         `S_sem.opId entry`, preventing swapped runtime labels), and checks **both** complete
         table coverage AND **per-entry `isDefEq`** of `(tm, In, Out, fits, encIn, encOut /
         encOutcome)` against `S_sem` (mapping `OpcodeOutcome` via `Option` to `S_sem.encOutOpt`)
         and `(abi, scalarParams, launchCfg)` against `S_hw entry backend`:
         - **(a) Closed nullary-constructor `Op`:** `Op` is an inductive type whose **every
           constructor is nullary** (verified via `InductiveVal.ctors`), `S_sem.tmFamily :
           (o : Op) → (p : S_sem.Param o) → SigabaNeo.Machine 0`, and every constructor `c` of
           `Op` has an audited `DetEquiv`/`RandEquiv` entry matching `(S_sem c, S_hw c backend)`
           by `isDefEq`; or
         - **(b) Indexed finite dispatch:** `S_sem.tmFamily : (i : Fin N) →
           (p : S_sem.Param (ops i)) → SigabaNeo.Machine 0`, and every `i : Fin N` has an
           audited `DetEquiv`/`RandEquiv` entry matching `(S_sem i, S_hw i backend)` by `isDefEq`.
       - *Explicit Stage 1 trust boundary:* Checking `submission.data.impl ≡ C S_sem.tmFamily P`
         plus per-entry `isDefEq` against `(S_sem, S_hw)` and injective `S_sem.opId` binds the
         submission and every opcode's domain, encodings, ABI, launch config, runtime ID, and TM
         to the designated IR declarations, but **does not by itself prove that `C` uses
         `S_sem.tmFamily` exclusively** (an arbitrary Lean function `C` could ignore its
         parameter). In Stage 1, reviewing `C`, `S_sem`, and `ExecGraph` export to confirm
         exclusive dispatch and consistent `opId` emission is an explicit Stage 1 TCB assumption;
         formal compiler/schedule refinement is Verification Stage 2.
     - `approved_submission_bound`: runs all `submission_bound` checks **plus** `Check.lean:183–189`
       approved problem owner verification, exact `localClosure == approvedModules` matching, and
       confirmation that the submission and audit modules lie outside `approvedModules`.
  4. **Kernel replay & axioms:** Replays all local, IR, submission, and certificate modules in a
     fresh kernel environment and checks `collectAxioms ⊆ {propext, Classical.choice, Quot.sound}`
     for every opcode proof, `fits` witness, `Nonempty` witness, and binding root.
  5. **Direct payload extraction & trusted audit record emission:** `Audit.lean` evaluates each
     replayed `BackendArtifact.payload` literal directly, computes its SHA-256, and emits the
     complete evaluated ABI and launch contract into `/out/result.json`. Host `sigaba_hardware.py`
     compares every digest against `--manifest KERNEL_MANIFEST.json` and writes `audit-record.json`
     (`format: "sigaba-opcode-audit-v1"`, with `auditDigest`). Like `approved/*.problem.json`,
     **provenance comes from the operator running `sigaba verify-opcodes` and keeping the emitted
     `audit-record.json` read-only outside candidate control**.

### 3.6 Exact `audit-record.json` and `kernel-manifest.json` Schemas

```json
// audit-record.json (emitted by `sigaba verify-opcodes --emit-audit-record`)
{
  "format": "sigaba-opcode-audit-v1",
  "auditDigest": "<sha256-of-canonical-body>",
  "scope": "approved_submission_bound",
  "leanToolchain": "leanprover/lean4:v4.36.0-rc2",
  "coreDigest": "<sha256>",
  "hardwareVerifyDigest": "<sha256>",
  "verifierDigest": "<sha256>",
  "submission": {
    "module": "Submission",
    "theorem": "Submission.Impl",
    "problem": "MxxPrimitives.FHE.Problem",
    "problemModule": "MxxPrimitives.FHE",
    "approvalDigest": "<sha256-or-null>",
    "sourceDigest": "<sha256>"
  },
  "opcodes": [
    {
      "opId": "vec_add_mod",
      "backend": "ptx",
      "symbol": "vec_add_mod_entry",
      "payloadSha256": "<sha256-of-extracted-Lean-payload>",
      "abiVersion": 1,
      "authorizedProfiles": [
        {
          "kind": "exact",
          "numInputs": 2,
          "numOutputs": 1,
          "allowedAliases": [[0, 0]],
          "scalarParams": [4096, 1152921504606830593],
          "inSizes": [32768, 32768],
          "outSizes": [32768],
          "inAligns": [8, 8],
          "outAligns": [8],
          "scratchBytes": 0,
          "coinBytes": 0,
          "ptxLaunch": {
            "grid": [16, 1, 1], "block": [256, 1, 1],
            "sharedBytes": 0, "cooperative": false
          }
        }
      ]
    }
  ]
}
```

- `authorizedProfiles` supports two profile forms (empty ranges are **rejected** in every
  executable scope; `numInputs`, `numOutputs`, and `allowedAliases` live per profile so distinct
  profiles of one opcode may authorize different operand counts or alias sets):
  1. `"kind": "exact"`: fixed concrete `numInputs`, `numOutputs`, `allowedAliases`, `scalarParams`,
     `inSizes`, `outSizes`, `inAligns`, `outAligns`, `scratchBytes`, `coinBytes`, and optional
     `ptxLaunch`, backed by kernel-checked `fits p` and `Nonempty (In p)`.
  2. `"kind": "tile_range"`: explicitly binds **both** `tileStartRange: [minStart, maxStart]`
     (`minStart ≤ maxStart`) and `tileLenRange: [minLen, maxLen]` (`1 ≤ minLen ≤ maxLen`), with
     explicit affine formula objects `{ "base": u64, "startCoeff": u64, "lenCoeff": u64 }` for
     every element of `scalarParams`, `inSizes`, `outSizes`, `scratchBytes`, `coinBytes`, and
     `ptxLaunch.{grid, block, sharedBytes}`, plus constant `numInputs`, `numOutputs`,
     `allowedAliases`, `inAligns`, `outAligns`, and `cooperative`. `Audit.lean` requires a
     kernel-checked Lean theorem proving that for **every** `(start, len)` in
     `[minStart, maxStart] × [minLen, maxLen]`, `fits (base, start, len)` and
     `Nonempty (In (base, start, len))` hold AND the opcode's Lean `scalarParams`, `AbiLayout`
     (including `numInputs`, `numOutputs`, `allowedAliases`, `inAligns`, `outAligns`), and
     `launchCfg` equal the emitted constants and affine formulas.
- `kernel-manifest.json` maps `(opId, backend)` → `{ "path": "...", "symbol": "...", "sha256": "..." }`.

---

## 4. Component 2: `runtime/` (IR-Agnostic Execution, GPU Auto-Planning, and Benchmark Estimation)

`SigabaNeo/runtime/` is a standalone Rust workspace (optional `--features gpu` supporting
`SIGABA_GPU_BACKEND=cuda|hip`) extracted from `mxx/crates/backends/`. It has **zero lattice
types, rings, moduli, or NTT tables**.

### 4.1 Canonical `ExecGraph` Schema (`sigaba-exec-graph`)

```rust
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExecGraph {
    pub format_version: u32,                 // 1
    pub abi_version: u32,                    // 1 (must match SigabaKernel.h & AbiLayout)
    pub name: String,
    pub buffers: Vec<BufferDesc>,
    pub inputs: Vec<PortBinding>,
    pub outputs: Vec<PortBinding>,
    pub artifacts: Vec<ArtifactDesc>,
    pub root: ExecNode,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BufferDesc {
    pub id: u32,
    pub element_bytes: u64,
    pub align: u64,                          // Power of two, >= 8
    pub family_count: Option<u64>,           // None = single buffer, Some(n) = family of n members
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PortBinding {
    pub name: String,
    pub buffer: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ArtifactDesc {
    pub id: u32,
    pub production_id: String,               // Empty for outputs produced by this graph
    pub name: String,
    pub availability: ArtifactAvailability,  // Transferred | Cached
    pub buffer: u32,                         // Single buffer or family (member_index preserved)
}

/// Affine expression evaluated once at plan time (zero replay overhead).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum TileExpr {
    Const(u64),
    Affine { axis_var: u32, base: u64, start_coeff: u64, len_coeff: u64 },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum IndexExpr {
    Static(u64),
    LoopVar { loop_var: u32, scale: u64, offset: u64 },
    Dynamic { index_buffer: u32 },           // Read-only Gather/Select index; OOB writes 2 to op status slot
}

/// Contiguous byte slice (certified ABI v1 uses contiguous views only; zero stride ambiguity).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BufferSlice {
    pub buffer: u32,
    pub byte_offset: TileExpr,
    pub byte_len: TileExpr,
    pub family_index: Option<IndexExpr>,     // Dynamic index here expresses `Gather`
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BackendArtifactRef {
    pub sha256: String,
    pub symbol: String,
    pub ptx_launch: Option<PtxLaunchExpr>,   // Affine TileExpr for grid/block/sharedBytes
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum ExecNode {
    /// Opaque verified opcode call (ABI v1; L1–L5 compliant).
    Call {
        op_id: String,
        /// Per-backend artifact map (e.g., "x86_64", "ptx_sm89") so one graph runs on CPU or GPU.
        artifacts: BTreeMap<String, BackendArtifactRef>,
        shape_key: Vec<TileExpr>,            // Evaluated at plan time for region work identity
        scalar_params: Vec<TileExpr>,        // Evaluated at plan time for opcode ABI
        inputs: Vec<BufferSlice>,
        outputs: Vec<BufferSlice>,
        scratch_bytes: TileExpr,
        coin_bytes: TileExpr,                // Byte count of explicit fair-coin buffer (0 = det)
        in_place: Vec<(usize, usize)>,       // Rejected at plan time unless permitted by audit record
    },
    Seq { nodes: Vec<ExecNode> },
    /// Independent per-item loop -> planner tunes wave width `W`.
    Parallel {
        count: u64,
        loop_var: u32,
        body: Box<ExecNode>,
    },
    /// Contiguous sliceable axis -> planner tunes tile width `C` (replaces GpuColumnSchedule).
    TileParallel {
        total: u64,
        axis_var: u32,
        min_tile: u64,                       // Must be 1 if arbitrary multi-GPU tails are allowed
        max_tile: u64,                       // Cap within proved `Fits`
        body: Box<ExecNode>,
    },
    /// Counted sequential loop -> 1- vs 2-iter sibling delta probes.
    Loop {
        count: u64,
        loop_var: u32,
        carried: Vec<u32>,
        body: Box<ExecNode>,
    },
    /// Bounded retry loop -> 1-attempt probe; CUDA native conditional or HIP host-scheduled region.
    Until {
        max_count: u64,
        loop_var: u32,
        carried: Vec<u32>,
        flag_buffer: u32,                    // 1-byte/8-byte Bool stop flag; exhaustion sets status=1
        expected_iters: Option<f64>,         // Optional hint, reported separately from 1-attempt time
        body: Box<ExecNode>,
    },
    /// Pure byte movement (`View` is zero-copy alias when liveness allows; `Gather` uses dynamic family_index).
    Copy { src: BufferSlice, dst: BufferSlice },
    Select { selector_buf: u32, candidates: Vec<BufferSlice>, dst: BufferSlice },
    ImportArtifact { artifact_id: u32, member: Option<IndexExpr>, dst: BufferSlice },
    ExportArtifact { artifact_id: u32, member: Option<IndexExpr>, src: BufferSlice },
    /// Operational oracle instantiation for Stage 1 execution of oracle-aided submissions
    /// (e.g., Ideal Obfuscation instantiating a Random/Pseudorandom Oracle).
    OracleCall {
        channel: u32,
        impl_id: String,
        inputs: Vec<BufferSlice>,
        outputs: Vec<BufferSlice>,
    },
}
```

#### Plan-Time Validation and Sticky Status Rules (Zero Hot-Path Overhead)
Validated once in `sigaba-exec-graph` before planning or execution:
1. **Checked slice and family-member bounds (plan time):**
   - All `TileExpr` arithmetic uses checked `u64` operations; evaluated `[byte_offset, byte_offset
     + byte_len)` must lie within `BufferDesc.element_bytes` for every materialized slice
     (including every multi-GPU interval and tail).
   - Every `BufferSlice` and `ImportArtifact`/`ExportArtifact` targeting a family buffer
     (`family_count = Some n`) must supply a `family_index` (and non-family buffers must have
     `family_index = None`):
     - `IndexExpr::Static(k)`: checked `k < n` at plan time.
     - `IndexExpr::LoopVar { loop_var, scale, offset }`: `loop_var` must refer to an enclosing
       `Parallel`, `Loop`, or `Until` with iteration domain `0 ≤ i < bound`; when `bound > 0`,
       checked `u64` arithmetic validates `offset + scale * (bound - 1) < n` (covering every
       member index in `[0, bound)` at plan time, including artifact members).
     - `IndexExpr::Dynamic { index_buffer }`: permitted only on read-only sources (`Gather`,
       `Select`, read-only `ImportArtifact`), with runtime check `idx < n` writing `fault (2)` to
       that op's status slot on out-of-bounds.
2. **Exact byte-range initialization & dependency analysis:** Every byte range read must be fully
   initialized by an earlier write, input, or artifact import; `Loop`/`Until` carried buffers must
   match in size and alignment.
3. **Conservative conflict, aliasing & alignment checks (plan time and bind time):**
   - `Parallel` and `TileParallel` bodies must have no cross-iteration write-write **or**
     read-write byte-range conflicts; `TileParallel` must cover `[0, total)` completely and reject
     any device tail shorter than `min_tile`.
   - Within a single `Call`: all output slices must be **pairwise disjoint**; any overlapping
     input/output byte range is rejected unless `(i, j)` appears in `in_place`, matches
     `allowedAliases` in the audit record, AND has **exact byte-range equality**
     (`in_i.buffer == out_j.buffer ∧ in_i.byte_offset == out_j.byte_offset ∧ in_i.byte_len ==
     out_j.byte_len`).
   - Every effective slice address (`base_addr + byte_offset`, including dynamically rebound caller
     inputs/outputs at bind time) must satisfy `inAligns[i]` / `outAligns[j]`.
   - Dynamic destination writes (`family_index = Dynamic` on an output/`dst`) are rejected at plan
     time (dynamic indices are permitted on read-only `Gather` / `Select` sources, with OOB
     writing `2` to that op's status slot).
4. **Unified race-free per-call status slots & retry-local `Until` reduction (identical across CPU, CUDA `NativeConditional`, and `HostScheduledRegions`):**
   - Every scheduled `Call` (and each parallel lane / tile / attempt) receives a zero-initialized
     4-byte `status` slot (`*status_ptr == 0` on entry, eliminating concurrent write races across
     parallel lanes).
   - **Enclosing scope aggregation (`Seq` / `Parallel` / `TileParallel` / `Loop`):** aggregates
     all child final statuses monotonically where **`fault (2)` dominates `abort (1)` dominates
     `ok (0)`** (`max`), evaluated at existing sync boundaries (zero extra D2H syncs on the happy
     path).
   - **`Until` retry-local reduction (single rule for CPU, CUDA, and HIP):** each attempt
     `t ∈ [0, max_count)` aggregates its own body calls monotonically into `attempt_status`:
     - If `attempt_status ≥ 2` (`fault`): stop the `Until` loop immediately and publish `fault (2)`
       to the enclosing aggregate.
     - If `attempt_status == 0` and `flag == true`: stop and publish `ok (0)` to the enclosing
       aggregate.
     - Otherwise (`attempt_status == 1` [regardless of `flag`] or `attempt_status == 0 ∧ flag ==
       false`): **consume the attempt locally as a retry** (do NOT propagate `abort (1)` to the
       enclosing aggregate) and advance to attempt `t + 1`.
     - If all `max_count` attempts complete **without any attempt satisfying `attempt_status == 0
       ∧ flag == true` and without fault**, the `Until` loop is exhausted and publishes `abort (1)`
       to the enclosing aggregate (including `max_count = 1, attempt_status = 1, flag = true`).
5. **Audit-record matching at load/plan time:** Unless `--allow-unaudited` is set, every
   materialized `Call` (including every planned tile width `C` and per-device tail `(start, len)`)
   is verified once against `audit-record.json` for exact `(opId, backend, symbol, payloadSha256,
   numInputs, numOutputs, scalarParams, inSizes, outSizes, inAligns, outAligns, scratchBytes,
   coinBytes, allowedAliases, ptxLaunch)` (matching either an `"exact"` entry or a `"tile_range"` entry whose `[minStart,
   maxStart] × [minLen, maxLen]` contains `(start, len)`), and `scope` must not be
   `opcodes_symbolic`.

### 4.2 Unified Kernel ABI (`runtime/gpu/include/SigabaKernel.h`)

Domain-agnostic successor of `mxx/crates/backends/gpu/include/SubgraphKernel.h` (contiguous views
matching ABI v1; zero lattice types):

```c
struct SigabaBufferView {
    uint64_t address;
    uint64_t byte_len;
    uint32_t binding;         // Binding slot resolved into device descriptor table at bind time
    uint32_t reserved;
};

struct SigabaGraphPatch {
    void    *node;
    uint32_t target;          // KERNEL_ARG_FIELD | MEMCPY_SRC | MEMCPY_DST | MEMSET_DST
    uint32_t argument_index;
    uint32_t byte_offset;
    uint32_t byte_count;
    uint32_t binding_index;
    uint64_t address_addend;
};

struct SigabaKernelLaunch {
    void     *context;
    void     *stream;
    int32_t   physical_device;
    uint32_t  input_count;
    uint32_t  output_count;
    uint32_t  reserved;
    uint64_t  tile_start;
    uint64_t  tile_len;
    const struct SigabaBufferView *operands;   // inputs[0..input_count], outputs[0..output_count]
    void     *scratch;
    uint64_t  scratch_bytes;
    uint32_t  scratch_binding;
    const uint8_t *coins;                      // Explicit fair-coin buffer (NULL if coin_bytes == 0)
    uint64_t  coin_bytes;
    uint32_t  coins_binding;
    uint32_t *status;
    uint32_t  status_binding;
    const uint64_t *parameters;
    uint64_t  parameter_count;
};
```

- **Descriptor packing & bind-time device table refresh (24-byte host descriptor → 16-byte verified ABI v1 descriptor):**
  `SigabaBufferView` (24 bytes, carrying `binding`) is the host-side plan/binding struct. Because
  `SigabaGraphPatch` updates kernel argument bytes or transfer endpoints rather than bytes behind
  an indirect pointer (matching `Runtime.cu:2802–2821, 3030–3044` and `MXX_SUBGRAPH_MATRIX_FAMILY`
  in `SubgraphKernel.h:83`), the runtime uses a **plan-owned device descriptor table**:
  1. Each compiled plan allocates one persistent device descriptor buffer holding the packed
     16-byte `SigabaGpuView { uint64_t ptr; uint64_t len; }` arrays (`in_views`, `out_views`) and
     `uint64_t` `params` arrays for all calls in the plan. Its stable device pointers
     (`params_ptr`, `in_views_ptr`, `out_views_ptr`) are bound directly as the `.param .u64` PTX
     kernel arguments.
  2. At **bind time** (once per execution, before launching the graph on the execution stream), the
     runtime packs the rebound 16-byte `SigabaGpuView` entries into a **dedicated in-flight
     staging slot** (pinned host memory) and issues a single batched async `H2D` copy into a
     **dedicated device descriptor table slot** on that same launch stream. Each staging slot has
     exclusive ownership until its H2D copy completion event is signaled, and each device
     descriptor table slot has exclusive ownership until the graph launch completion event
     consuming it is signaled (managed via a completion-tracked slot ring, or by prohibiting
     overlapping binds on the same `&mut GpuExecutionPlan` instance until prior launch events
     retire—ensuring no in-flight H2D copy or active kernel read can ever be overwritten, with
     zero extra host syncs on non-overlapping executions).
  3. **CUDA `NativeConditional` (`WHILE`) loop-body resource lowering under ABI v1:** Because a
     CUDA `WHILE` conditional graph body replays fixed `.param .u64` kernel arguments across
     iterations (`Runtime.cu:3483–3521`), lowering uses `NativeConditional` for a `Loop`/`Until`
     body only when every `Call` inside the body has loop-invariant `scratch_bytes` and
     `coin_bytes`, and inserts a built-in device-side **iteration-prologue/epilogue kernel**
     inside the `WHILE` body (reading the device loop counter `iter` maintained by `Control.cu`)
     that:
     - updates the body's fixed-address device descriptor entries (`in_views_ptr`/`out_views_ptr`)
       for loop-indexed views before the opcode kernel launches;
     - for randomized opcodes (`coin_bytes > 0`), copies the current attempt's disjoint slice
       `coins_stream[iter * coin_bytes .. (iter + 1) * coin_bytes]` on-device into the body's
       fixed-address `coins_ptr` buffer before the opcode kernel launches;
     - zeroes the body's fixed-address `status_ptr` slot in the prologue, and in the epilogue
       applies the exact status reduction rule of §4.1 item 4 (monotonic `fault 2 > abort 1 > ok
       0` for `Loop`; retry-local `Until` reduction publishing only the loop's final status to
       the enclosing aggregate).
     Any `Loop`/`Until` whose body cannot satisfy these fixed-pointer conditions (e.g.,
     iteration-varying buffer sizes or unsupported dynamic shapes) lowers via the existing
     `HostScheduledRegions` control strategy instead, where each iteration rebinds descriptors,
     coin pointers, and fresh status slots cleanly at region launch.
  4. On CPU, `cpu_runner.rs` packs the 16-byte `SigabaCpuView` arrays directly on the host stack
     / arena before calling the `SigabaX86Image` entry point.
- **CUDA Driver API PTX adapter:** Adds `cuModuleLoadData` → `cuModuleGetFunction` →
  `cuGraphAddKernelNode` over the verified `.ptx` bytes so NVIDIA CUDA runs the exact audited PTX
  text with zero `nvcc` recompilation and zero per-launch overhead.
- **Direct PTX vs. multi-entry callbacks:** Direct single-entry `.ptx` kernels require zero C++
  glue; optional multi-entry callbacks are explicitly host-trusted glue in Stage 1 and may only
  dispatch SHA-256-verified PTX functions loaded by the runtime.

### 4.3 Exact Porting Map from `mxx/crates/backends/` (`1ddf8d93`) → `SigabaNeo/runtime/`

| Source in `mxx/crates/backends/` | Destination in `SigabaNeo/runtime/` | Preserved Production Mechanics |
| --- | --- | --- |
| `src/gpu_schedule.rs` | `sigaba-runtime/src/tile_schedule.rs` | `TileInterval`, `TileRun`, `TileWaveClass`, `TileSchedule`: per-device independent interval decomposition (handling per-device tails), compressed wave classes, multi-GPU ownership preservation. |
| `src/gpu_graph_memory.rs` + `src/gpu_graph_memory/{gpu_host_backing,gpu_body_scratch,gpu_replay_spans}.rs` | `sigaba-runtime/src/gpu_memory.rs` | Replace `ConcreteWireType` with `BufferDesc`; preserve lane-local scratch reuse & empty barrier chains, cross-region arena sharing, widened live spans across host-loop replay & wave read-ahead, conditional-body lifetime pinning, outstanding caller-output ownership, and separately budgeted `SIGABA_GPU_HOST_BACKING` pinned host spill. |
| `src/gpu_execution_plan.rs` | `sigaba-runtime/src/execution_plan.rs` | Keep `FrozenGpuPlan` (keyed by graph digest, manifest/audit digest, GPU UUID, driver, backend, control strategy; reloaded by `sigaba run --plan`), `GpuControlExecution` (`NativeConditional` / `HostScheduledRegions`), `StorageRef`, `PhysicalValueId`; drop lattice `PhysicalEncoding` and `GpuNativePrimitive`. |
| `src/gpu_runtime_direct.rs` + `src/gpu_runtime_direct/gpu_timing_cache.rs` + `src/gpu_physical_{lowering,control}.rs` | `sigaba-runtime/src/{gpu_planner,gpu_executor,gpu_timing_cache}.rs` | Preserve exact `(W, C)` ceiling-halving search (max `C` while halving `W`, then `W = 1` while halving `C`), **retaining the first feasible candidate** and stopping on strictly `< 25%` adjacent change; preserve full probe cache key `(device_mapping, gpu_uuid, driver, context, native_build, region_dag, probe_limits, kernel_digests)`; preserve 1-vs-2 sibling delta linear interpolation (`baseline + Σ E_root`, negative-delta retention with baseline floor, control reset & production-limit restoration, separate retry expectation reporting); preserve cold+steady artifact I/O trials and `profile_nodes` HTML output. |
| `src/gpu_subgraph_kernel.rs`, `gpu/include/{SubgraphKernel.h,GpuPlatform.h}`, `gpu/src/{Runtime.cu,Control.cu,HipGraphSchedule.cu}` | `sigaba-kernel-abi/` & `runtime/gpu/` | Generalize to `SigabaKernel.h` + CUDA Driver API PTX graph node dispatch + uncertified HIP/HSACO execution path. |
| `src/artifact.rs`, `src/gpu_io_worker.rs`, `src/gpu_runtime_io.rs` | `sigaba-runtime/src/artifact_store.rs` | Preserve full `(production_id, name, member_index)` key identity, planning-time payload size queries, staged publication, completion ownership, trial discard, and lazy family-member loading. |
| `src/host_control.rs`, `src/executor.rs` | `sigaba-runtime/src/cpu_runner.rs` | Structural `ExecNode` interpreter dispatching to SHA-256-verified `SigabaX86Image` opcodes (page-separated `mmap` RX/R); canonical draw-site slicing of `--coins-file`. |

### 4.4 Randomness and Differential Testing Policy

- **Production runs:** Draw fresh independent bytes from the OS CSPRNG for every `(Call, loop_iter,
  tile_start, retry_attempt)` draw site; benchmark probes use separate throwaway randomness.
- **Differential testing (`--coins-file`):** Assigns a deterministic, canonical disjoint byte
  slice of `--coins-file` to each logical draw site (ordered by static call path, enclosing loop
  indices, tile start, and retry attempt).
  - Bit-exact CPU/GPU vs. Lean replay applies to **deterministic opcodes** and to randomized
    opcodes that additionally supply a computable Lean deterministic tape interpreter proved
    consistent with `SigabaNeo.Machine.run`.
  - General `RandEquiv`-only opcodes (where parallel GPU lane coin slicing differs from sequential
    TM coin order) are certified by their Lean `PMF` proof rather than same-tape bit equality,
    and checked operationally by decode/fault/distribution sanity tests.

---

## 5. Component 3: Unified `sigaba` CLI Extensions

`python/sigaba_cli.py` adds four lazily dispatched subcommands handled by `python/sigaba_hardware.py`
(catching `ModuleNotFoundError` and exiting `2` with `phase: "environment"` when
`sigaba_hardware.py` is absent, as in the minimal verifier Docker image):

| Command | Purpose | Exit Codes & JSON Output |
| --- | --- | --- |
| `sigaba verify-opcodes --project DIR --module M --cert C --manifest K.json [--scope opcodes_symbolic\|opcodes_profile\|submission_bound\|approved_submission_bound] [--opcode-spec-const S_SEM --hw-spec-const S_HW] [--submission-project SDIR --submission-module SM --submission-theorem ST --compiler-const CC --protocol-const PC --submission-dependency NAME=DIR] [--against PROBLEM.json] [--emit-audit-record OUT.json] [--dependency NAME=DIR] [--timeout S] [--json]` | Isolated Bubblewrap audit via `Audit.lean` (trusted semantics, concrete `fits` + `Nonempty`, optional full approval + two-tier `(S_sem, S_hw)` & compiler `C` `isDefEq` binding + injective `opId` + coverage, standard axioms only), direct payload SHA-256 comparison against `K.json`, and `audit-record.json` emission. | `0` (`verdict: "verified"`), `1` (`"rejected"` with `phase`), `2` (`"error"`). |
| `sigaba plan --graph G.json --kernels K.json [--audit-record A.json \| --allow-unaudited] [--out PLAN.json] [--profile-nodes] [--json]` | Validates `G.json` and `A.json` once, runs GPU `(W, C)` auto-planning and memory scheduling, writing a reusable `FrozenGpuPlan` (`PLAN.json`) and predicted timings. | `0` (`ok: true`, `audited`, `selectedW`, `selectedC`, `peakDeviceBytes`, `predictedSeconds`), `2` on setup/OOM/audit mismatch. |
| `sigaba bench --graph G.json --kernels K.json [--audit-record A.json \| --allow-unaudited] [--json]` | Runs 1/2-probe linear-interpolation estimation (and cold+steady I/O trials) without full execution. | `0` (`audited`, `predictedSeconds`, `ioPredictedSeconds`, `perOpBreakdown`, `profileHtmlPath`). |
| `sigaba run --graph G.json --kernels K.json [--audit-record A.json \| --allow-unaudited] [--plan PLAN.json] --inputs IN/ --outputs OUT/ [--backend cpu\|gpu] [--coins-file R.bin] [--json]` | Validates `--plan` (if supplied) and audit digests once at load time, then executes `G.json` on CPU (`SigabaX86Image`) or GPU (PTX/HIP) at full native speed. | `0` (`ok: true`, `audited`, `elapsedSeconds`, `outputDigests`), `1` on runtime abort (`status=1`), `2` on fault/error. |

---

## 6. Phased PR Roadmap for `MachinaIO/SigabaNeo`

1. **PR 1 — `hardware-verify/` Core + `X86` Stage 1 + `Audit` + `sigaba verify-opcodes`**
   - Add `hardware-verify/` nested Lake package (`Equiv.lean`, `X86.lean` Stage 1 + page-separated
     `SigabaX86Image`, `Audit.lean`), `python/sigaba_hardware.py`, and lazy CLI dispatch (leaving
     `sigaba_runtime.VERSION` unchanged).
   - Add positive fixtures covering `opcodes_symbolic`, `opcodes_profile`, `submission_bound`,
     and `approved_submission_bound` (deterministic + randomized `SigabaX86Image`), plus negative
     controls (vacuous `fits` in profile/bound scopes, empty `In p`, candidate semantics, fault
     status `≥ 2`, modified approved problem, bad payload bytes, missing opcode coverage,
     `unsafe`/`partial`, non-standard axiom).
2. **PR 2 — `hardware-verify/` Lachesis PTX (`v4.36.0-rc2`)**
   - Pin the `v4.36.0-rc2` Lachesis port (`bf40794a` baseline) in `hardware-verify/lakefile.toml`
     and implement `PTX.lean` (`KDecoded` adapter, RW/WW conflict-free `ptxSemantics`, 6-param
     ABI v1 check, disjoint-lane and coin-permutation lemmas).
   - Add deterministic, randomized, and tiled (`TileParallel`) PTX opcode tests.
3. **PR 3 — `runtime/` Core (`ExecGraph` + `SigabaKernel.h` + CPU Runner)**
   - Add `runtime/` Cargo workspace (`sigaba-exec-graph`, `sigaba-kernel-abi`, `sigaba-runtime`
     CPU runner with page-separated RX/R `SigabaX86Image` loader, `sigaba-runtime-cli`), plan-time
     validation, load-time `audit-record.json` enforcement (with `--allow-unaudited` dev flag),
     and `sigaba run --backend cpu`.
   - End-to-end smoke test: `sigaba verify-opcodes --emit-audit-record` → `sigaba run --backend cpu
     --audit-record --coins-file` matching a Lean deterministic tape reference bit-for-bit.
4. **PR 4 — `runtime/` GPU Planner, Memory Scheduler, `TileParallel`, and Linear-Interpolation Estimator**
   - Port `tile_schedule.rs`, `gpu_memory.rs`, `execution_plan.rs`, `gpu_planner.rs`,
     `gpu_executor.rs`, `gpu_timing_cache.rs`, `artifact_store.rs`, CUDA Driver API PTX dispatch,
     and HIP/HSACO execution support from `mxx/crates/backends/`.
   - Wire `sigaba plan` (including `FrozenGpuPlan` reload in `sigaba run --plan`), `sigaba bench`,
     and `sigaba run --backend gpu`.
   - Validate `(W, C)` auto-planning, memory admission, multi-GPU tile intervals & tails, 1/2-probe
     linear interpolation, artifact I/O trials, and `profile_nodes` HTML output.

---

## 7. Acceptance Criteria Checklist (Cumulative Per PR)

### Global Invariants (Required on Every PR 1–4)
- `git diff` touches **zero** files under `SigabaNeo/`, `SigabaNeoDSL/`, `SigabaNeoStd/`,
  `python/lwemodel/`, `python/sigaba_runtime.py`, `docker/`, `.dockerignore`, root
  `lakefile.toml`, root `lake-manifest.json`, and `lean-toolchain`.
- `sigaba doctor --json` reports the **exact same `coreDigest`** as `main` (`009efaab`).
- All existing `SigabaNeo` tests (`lake build`, `tests/Standings.lean`, `tests/Submission.lean`,
  `python/tests/*` including `test_distribution.py`, and `tests/container_smoke.py`) pass.
- Hardware subcommands invoked inside the unchanged verifier Docker image fail cleanly with exit
  `2` and `phase: "environment"`.
- Zero references to lattices, RNS, NTT, LWE, PE, FHE, or Ideal Obfuscation anywhere in
  `hardware-verify/`, `runtime/`, or `python/sigaba_hardware.py`.

### PR 1 Gates
- `hardware-verify` builds cleanly on `leanprover/lean4:v4.36.0-rc2` (`DetEquiv` and `RandEquiv`
  elaborate and check with standard axioms only).
- `sigaba verify-opcodes` passes positive deterministic & randomized `SigabaX86Image` fixtures in
  `opcodes_symbolic`, `opcodes_profile`, `submission_bound`, and `approved_submission_bound`
  scopes, and rejects all negative controls (vacuous `fits` in profile/bound scopes, `In p = Empty`,
  restricted `In := Unit` mismatched against `--opcode-spec-const`, swapped runtime `opId`s between
  identical-ABI opcodes, duplicate `opId`s, candidate semantics, fault status `≥ 2`, modified
  approved problem, mismatched payload bytes, missing opcode coverage, `unsafe`/`partial`,
  non-standard axiom).

### PR 2 Gates
- `PTX.lean` builds against the pinned `v4.36.0-rc2` Lachesis package; deterministic, randomized,
  and tiled PTX fixtures pass `sigaba verify-opcodes` with standard axioms only.

### PR 3 Gates
- `cargo test` passes for `sigaba-exec-graph` (including static/affine `family_index` bounds
  rejection), `sigaba-kernel-abi`, and `sigaba-runtime` (CPU, including `Until` abort-then-success,
  exhaustion, `max_count = 1 ∧ attempt_status = 1 ∧ flag = true`, and fault-precedence tests).
- `sigaba run --backend cpu --audit-record` rejects tampered `SigabaX86Image` bytes, mismatched
  ABI/scalar parameters, `opcodes_symbolic` audit records, and unaudited `in_place` aliases at
  load/plan time, and matches Lean reference outputs bit-for-bit on deterministic and
  tape-correspondence fixtures with zero per-call hashing overhead.

### PR 4 Gates
- **Certified NVIDIA CUDA path:** builds and executes `ExecGraph` via verified `.ptx` loaded
  through the CUDA Driver API (`cuModuleLoadData`), reporting `audited: true` when matched
  against `--audit-record`.
- **Uncertified AMD HIP path (where provisioned):** builds and executes HIP/HSACO code objects
  (not NVIDIA PTX), requiring `--allow-unaudited` and reporting `audited: false`.
- `sigaba plan` / `sigaba bench` / `sigaba run --plan` pass tests covering `(W, C)` selection
  (first feasible, `< 25%` plateau stop), multi-GPU `TileParallel` tails, memory-budget rejection,
  unified per-call status + `Until` retry-local reduction (abort-then-success, exhaustion,
  `max_count = 1 ∧ attempt_status = 1 ∧ flag = true`, and fault precedence across CPU, CUDA
  `NativeConditional`, and `HostScheduledRegions`), 1/2-probe linear interpolation, probe-cache
  isolation, artifact I/O trials, and `profile_nodes` HTML output.
