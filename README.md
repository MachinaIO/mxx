# mxx

**Design, prove, and execute lattice-based cryptographic protocols end-to-end: Lean 4 formal
specifications and Turing-machine security/correctness/cost proofs verified against
[SigabaNeo](https://github.com/MachinaIO/SigabaNeo), paired with shared IR lowering and GPU/CPU
execution.**

> **Status:** research code under active development. It has not been audited.

## Lean-First `SigabaNeo` Architecture

`mxx` pairs machine-checked Lean 4 protocol implementations against `SigabaNeo`'s trusted verifier
(`SigabaNeo` + `SigabaNeoDSL` + `sigaba-exec-graph` runtime) with Rust/CUDA lattice backends:

| Layer | Path | Responsibility |
| --- | --- | --- |
| Standard lattice library | [`std/`](std/) (`MxxStd`) | Reusable LWE / Ring-LWE / Module-LWE / Circular-BGV-RLWE / Circular-TFHE hardness assumptions, TM combinators, and parameter bounds. |
| Cryptographic primitives & problems | [`primitives/`](primitives/) (`MxxPrimitives`) | `SigabaNeoDSL` primitive and closed problem definitions for Predicate Encryption (`GrowingBranchingPE`), leveled RNS-BGV (`BgvFHE`), bootstrapped CGGI TFHE (`TfheFHE`), and ideal obfuscation (`IdealObf`). |
| Approved problem snapshots | [`approved/`](approved/) | Frozen `SigabaNeo` problem snapshots (`pe-explut.problem.json`, `fhe-bgv.problem.json`, `fhe-tfhe.problem.json`) checked by `sigaba_cli.py verify --against`. |
| Shared lattice IR | [`irs/lattice-ir/`](irs/lattice-ir/) (`LatticeIR`) | Domain-agnostic extensible typed DAG IR (`OpSpec.extend`), shared polynomial/matrix/sampling opcodes, constant-state `padClock` TM compiler (`LatticeIR.compileWith`), `sigaba-exec-graph` (`format_version = 1`, `abi_version = 1`) JSON emission (`stageExecGraphJson`), and shared ABI v1 CUDA/PTX kernels ([`irs/lattice-ir/cuda/lattice_ir_abi_v1.cu`](irs/lattice-ir/cuda/lattice_ir_abi_v1.cu)). |
| Verified implementations | [`implementations/`](implementations/) | Independent `SigabaNeo.Submission` packages over `LatticeIR`: [`implementations/pe/explut/`](implementations/pe/explut/) (0 custom opcodes), [`implementations/fhe/bgv/`](implementations/fhe/bgv/) (0 custom opcodes), and [`implementations/fhe/tfhe/`](implementations/fhe/tfhe/) (1 local custom opcode `tfhe.blind_rotation` + [`cuda/tfhe_blind_rotation_abi_v1.cu`](implementations/fhe/tfhe/cuda/tfhe_blind_rotation_abi_v1.cu)). |
| Concrete LWE estimator | [`lwemodel/`](lwemodel/) | Python LWE concrete-hardness estimator and Lean mirror tests. |
| Rust & GPU execution crates | [`crates/`](crates/) | Existing Rust/CUDA/HIP lattice arithmetic, samplers, FHE/PE/KHE libraries, and GPU planner/runtime. |

See [`REDESIGN-SPEC.md`](docs/REDESIGN-SPEC.md) and [`SIGABANEO-ADDITIONS-SPEC.md`](docs/SIGABANEO-ADDITIONS-SPEC.md)
for the full specification and `SigabaNeo` runtime/hardware-verification contract.

### Proof and runtime revisions

All six Lean packages (`std`, `primitives`, `irs/lattice-ir`, BGV, TFHE, and ExpLUT) pin
SigabaNeo to `009efaab` for reproducible submission verification. GPU execution of exported
ABI v1 graphs uses `sigaba-runtime` from SigabaNeo `main` (`94d88e0+`). The legacy
`crates/fhe` GPU build uses the Rust workspace and its own backend. Its tests do not
exercise the ABI v1 graph loader or establish hardware equivalence.

### Verification Modes (Lightweight vs. Full Final Gate)

Submission verification is split into two tiers via [`scripts/verify_submissions.py`](scripts/verify_submissions.py):

- **Lightweight audit (`--mode fast`, default for development & PR CI):** runs incremental `lake build`, verifies exact byte-for-byte agreement with `approved/*.problem.json`, audits `std/`, `primitives/`, `irs/lattice-ir/`, and the target implementation for forbidden constructs (`sorry`, `admit`, `axiom`, `unsafe`, `partial`, `implemented_by`, `extern`, metaprogramming escape hatches), and checks `SigabaNeo.Submission` goal binding + `#print axioms` (standard axioms only).
  ```sh
  python3 scripts/verify_submissions.py --mode fast --target all
  ```
- **Full replay audit (`--mode full`, final release & submission gate ONLY):** invokes `SigabaNeo`'s `sigaba_cli.py verify --against` for clean-room recompilation and full Lean kernel replay (`base.toKernelEnv.replay`).
  ```sh
  python3 scripts/verify_submissions.py --mode full --target bgv --sigaba-cli /path/to/SigabaNeo/python/sigaba_cli.py
  ```

## Why mxx

Lattice-based schemes spend most of their time on polynomial matrix arithmetic, gadget
decomposition, and preimage sampling, which is work that GPUs do well. Running such a scheme on a
GPU usually requires three kinds of work:

- hand-writing GPU kernels for each operation,
- splitting the work into batches small enough to fit in GPU memory, and
- retuning those batch sizes whenever the parameters, the protocol, or the GPU changes.

With mxx you write only the protocol. You state its steps in terms of ring elements, matrices,
and samples, and mxx executes them on the GPU. It also chooses the degree of parallelism that fits
in GPU memory and runs fastest.

## What it looks like

The example below encrypts one bit `m` with Ring-LWE and decrypts it on the GPU. It computes
`b = a·s + e + floor(Q/2)·m`, where `a` is a public element derived from a seed, `s` is a
Gaussian secret, and `e` is Gaussian noise. It then recovers `m` by rounding the constant term
of `b - a·s`. Every parameter, such as the ring's CRT width and depth, the noise
width `sigma`, and the gadget base, is a named variable, and it gets a value only when the
program is bound for a run. The example also exports the Lean statement that every execution
decrypts its message, which a machine-checked proof establishes. The full program is
[`crates/dsl/examples/rlwe_encrypt.rs`](crates/dsl/examples/rlwe_encrypt.rs); run it
with `cargo run -r -p mxx-dsl --example rlwe_encrypt --features gpu`.

```rust
use bigdecimal::BigDecimal;
use mxx_backends::{
    GpuRuntime, RuntimeValue, backend::poly_gpu::gpu_backend, poly::dcrt::gpu::GpuDCRTPolyParams,
    sampler::bounds::hard_cutoff_from_sigma_bound,
};
use mxx_dsl::{BuiltGraph, DslContext, DslError, HashTag, Int, IntType, Ring};
use mxx_ir_core::{IntExpr, ParamEnv, Rational, RealExpr, generate_crt_basis};
use num_bigint::BigInt;
use std::{collections::BTreeMap, sync::Arc};

/// Describes the protocol. Named parameters stay symbolic until they are bound.
fn rlwe_program(ring_dimension: u32) -> Result<BuiltGraph, DslError> {
    // R_Q = Z_Q[X]/(X^N + 1), where Q is a product of `crt_depth` primes of `crt_bits` bits.
    let ring = Ring::new(
        IntExpr::Var("crt_bits".into()),
        IntExpr::Var("crt_depth".into()),
        ring_dimension,
    );
    // Gaussian parameters: the width sigma and the bound on every sampled coefficient.
    let sigma = RealExpr::Var("sigma".into());
    let cutoff = IntExpr::Var("cutoff".into());
    let context = DslContext::new("rlwe-encrypt")
        .int_parameter("crt_bits")
        .int_parameter("crt_depth")
        .int_parameter("gadget_base_bits")
        .int_parameter("cutoff")
        .real_parameter("sigma");

    // Inputs supplied at run time: a 32-byte public seed and the message bit (0 or 1).
    let seed = ring.bytes_input("seed", 32);
    let message: Int = context.input("message", IntType)?;

    // The public element a is derived from the seed, so another party can recompute it.
    let a = ring.hash_matrix(seed, HashTag::from(b"rlwe-example/a".as_slice()), (1, 1));
    let s = ring.gaussian((1, 1), sigma.clone(), cutoff.clone());
    let e = ring.gaussian((1, 1), sigma, cutoff);

    // Encrypt the message as the constant term: b = a*s + e + floor(Q/2) * message.
    let delta = ring.polynomial([ring.modulus().floor_div(2)]);
    let plaintext = message.lift_to_constant_polynomial(ring.matrix_type((1, 1)));
    let b = &a * &s + e + &delta * &plaintext;

    // Decrypt: round the constant term of b - a*s to the nearest multiple of Q/2.
    let decrypted = (b.clone() - &a * &s).threshold_decode_bools(2, 1).remove(0);

    context.output("ciphertext", b)?.output("decrypted", decrypted)?.build()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ring_dimension = 4096;
    let (crt_bits, crt_depth, gadget_base_bits) = (60, 3, 20);
    let sigma = 4;
    let cutoff = hard_cutoff_from_sigma_bound(&BigDecimal::from(sigma)); // 6.5 sigma

    // Bind the parameters, then check the whole program under them.
    let bindings = ParamEnv {
        integers: BTreeMap::from([
            ("crt_bits".to_owned(), BigInt::from(crt_bits)),
            ("crt_depth".to_owned(), BigInt::from(crt_depth)),
            ("gadget_base_bits".to_owned(), BigInt::from(gadget_base_bits)),
            ("cutoff".to_owned(), BigInt::from(cutoff)),
        ]),
        reals: BTreeMap::from([("sigma".to_owned(), Rational::from_integer(BigInt::from(sigma)))]),
        ..ParamEnv::default()
    };
    let program = rlwe_program(ring_dimension)?;

    // State the program's correctness in Lean: for every seed and message bit, the decrypted bit
    // is the message. `lake build` in `crates/dsl/examples/rlwe` checks the proof.
    let lean = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/rlwe/generated");
    mxx_ir_core::lean::protocol::export(&correctness_protocol(&program, &bindings)?, &lean)?;

    let program = program.validate(&bindings)?;

    // Register the same ring with a GPU backend.
    let moduli = generate_crt_basis(ring_dimension, crt_depth, crt_bits)?;
    let gpu_params = GpuDCRTPolyParams::new(ring_dimension, moduli, gadget_base_bits, None);
    let mut runtime = GpuRuntime::new(gpu_backend([gpu_params]))?;

    let inputs = |seed: u8, bit: bool| {
        BTreeMap::from([
            ("seed".to_owned(), RuntimeValue::Bytes(Arc::from([seed; 32]))),
            ("message".to_owned(), RuntimeValue::Int(BigInt::from(bit))),
        ])
    };

    // Planning picks the parallelism and memory schedule that fit this GPU. It needs inputs of
    // the right types, so it gets dummy ones.
    let mut plan = runtime.plan(program, &inputs(0, false))?;

    // The plan then runs on real inputs without being planned again.
    for (seed, bit) in [(1, false), (2, true)] {
        let result = runtime.execute(&mut plan, inputs(seed, bit))?;
        assert_eq!(runtime.download_bool(&result["decrypted"])?, bit);
        println!("bit {bit} decrypted correctly");
    }
    Ok(())
}
```

Running `rlwe_program` does not compute anything. It records the protocol as a program: a graph
whose nodes are primitive operations, such as a matrix product, a Gaussian sample, or a
coefficient decoding, and whose edges carry values between them. Computation happens only when
a backend executes the graph. This is why one description can run on a GPU or on a CPU.

The same graph also becomes a Lean theorem. `correctness_protocol`, defined in
[`crates/dsl/examples/rlwe_encrypt.rs`](crates/dsl/examples/rlwe_encrypt.rs), declares it as a
protocol whose ideal functionality returns the message bit, and `main` exports the statement that
every execution decrypts its message to
[`crates/dsl/examples/rlwe/generated`](crates/dsl/examples/rlwe/generated). The proof in
[`crates/dsl/examples/rlwe`](crates/dsl/examples/rlwe) checks it with `lake build`; see
[Correctness in Lean](#choosing-parameters-and-correctness-in-lean).

To see the recorded graph, write `rlwe_program(ring_dimension)?.render_html()` to a file and open
it in a browser. Hovering a node shows its operation and the shapes it reads and writes, still in
terms of the named parameters, and a loop or call opens its body. Below, the pointer is on the
subtraction `b - a·s` of the decryption:

![The graph of the RLWE example, with the tooltip of the subtraction b - a·s](images/rlwe-graph.png)

A plan made with `MXX_GPU_PROFILE_NODES=1` also measures every node while planning, and
`plan.render_html()` shows the concrete shapes, colors each node by its predicted share of one
execution, and ranks the bottlenecks. Below is the relinearization step of the BGV integration
test (`crates/fhe/tests/gpu_bgv.rs`), planned on an RTX 4080 SUPER, with the pointer on its
key-switching matrix product:

![The BGV relinearization graph with predicted node times](images/bgv-relinearize-costs.png)

## What mxx does for you

### Describing a protocol

Every supported value type, primitive operation, and sampler is listed, with how to call it, in
[`crates/dsl/SPEC.md`](crates/dsl/SPEC.md).

- **Lattice objects as values.** You work with matrices of polynomials over RNS rings
  `Z_Q[X]/(X^N + 1)`, where Q is a product of word-sized primes. You also work with matrices of
  small (bounded) coefficients, lattice trapdoors and their preimages, integers, Booleans, byte
  strings, and indexed collections of these. `+`, `-`, and `*` behave as in the math.
- **Standard lattice operations.** mxx provides NTT-based polynomial arithmetic, gadget
  decomposition, ring automorphisms, modulus switching and reduction, threshold decoding, and
  more.
- **Sampling built in.** You can draw uniform, interval, and discrete Gaussian samples, generate
  lattice trapdoors, and sample trapdoor preimages. You write a sample where the protocol needs
  it, and every run draws fresh randomness automatically.
- **Seeds instead of large public matrices.** A matrix that is sampled from public random coins
  can instead be derived from a fixed-size random seed with a hash function (a random oracle).
  One party then sends only the 32-byte seed, not the matrix, and the other parties recompute the
  same matrix from it, which cuts communication.
- **Loops, choices, and reusable pieces.** You can loop over independent items (`parallel`), or
  repeat a step that updates a state, such as rounds of an evaluation (`iterate`). You can pick
  one of several computed values using a value known only at run time (`select`), and define a
  named block once and call it many times (`Subgraph`). Loops are recorded once, not copied per
  iteration, so a protocol with thousands of iterations stays a small program.
- **Parameters that vary.** Dimensions, loop counts, moduli, and sampler widths can be named
  parameters, so one protocol description serves many parameter sets.
- **Errors caught before running.** Before execution, mxx checks every step for matching shapes,
  rings, and bounds under the chosen parameters.

### Running it on GPUs

The API for running programs on the CPU and GPUs is described in
[`crates/backends/SPEC.md`](crates/backends/SPEC.md).

- **One description for CPU and GPU.** The same program runs both on the CPU and GPU, so there
  is no separate GPU implementation to keep in sync.
- **Automatic tuning under a memory budget.** On a GPU, more parallelism, for example batching
  more matrix operations together, lowers latency but needs more GPU memory. mxx automatically
  chooses the parallelism with the lowest latency that fits within the memory of the machine it
  runs on.
- **Plan once, run many times.** Before the first run, mxx builds a *plan* for the program. The
  plan fixes the parallelism described above and a schedule for allocating and freeing GPU
  memory. Once the plan exists, you can run the program any number of times on new inputs with
  those tuned settings, without planning again.
- **Multiple GPUs.** A single plan can spread work over multiple GPUs. At present only large
  matrix products, preimage sampling, and independent loop iterations are spread; other steps
  run on one GPU.
- **(Advanced) Your own GPU kernel when it matters.** If part of a protocol needs a specialized
  kernel for better performance, you write only that kernel. The rest of the protocol stays in the
  DSL, and the automatic tuning of parallelism and memory scheduling still applies around your
  kernel, so you do not reimplement it. TFHE blind rotation uses this option: see
  [`TfheParams::gpu_blind_rotation_kernel`](crates/fhe/src/tfhe.rs#L1144).

### Protocols with multiple parties

- **Using other parties' outputs.** Real protocols run in stages, often by different parties:
  one party runs setup and publishes public keys, another encrypts, and a third decrypts. Each
  stage is its own program. A stage can export its results, and another party's stage can
  import them as inputs, from memory or from disk, loading only the parts it uses.

## Choosing parameters, and correctness in Lean

mxx runs a protocol with whatever parameters you bind. It does not yet tell you which
parameters make the protocol correct and secure.

**Today: each application chooses its own parameters.** To find concrete lattice parameters,
such as the ring dimension, the moduli, and the noise widths, you need two checks for each
application:

- a *noise growth simulation*, which tracks how the error terms grow through the protocol and
  confirms that decryption or decoding still succeeds; and
- a *security check*, which confirms that the underlying lattice problems are hard enough at
  those parameters.

At present, each application must implement both itself. We tried to estimate noise growth
automatically from the DSL description, but what counts as noise differs from one application to
another, and this has not succeeded so far.

**Correctness statements generated from the protocol.** Instead, mxx has a *statement
compiler*. It reads the DSL description of a protocol and deterministically generates a
correctness statement in Lean. The statement says that, at specific parameters, the protocol
returns what its ideal functionality computes, for every execution or except with a stated
failure probability. Anyone who trusts the statement compiler and the Lean kernel can then
delegate the noise growth simulation and the Lean proofs to an AI. A human does not have to audit
all of that work, only check that a fixed Lean theorem passes.

A protocol declares its stages, its ideal functionality, and the contracts of its external
inputs, then calls `mxx_ir_core::lean::protocol::export(&protocol, &directory)`, which writes the
generated statement `GeneratedClaim.CorrectnessClaim`. A proof package beside it proves the
statement, and a three-line certificate checks the proof against it with `lake build`.

[`crates/ir-core/LEAN-SPEC.md`](crates/ir-core/LEAN-SPEC.md) specifies the declaration, the generated
modules, the statement, and how a proof package checks it.

**Goal: security statements as well.** Eventually, we aim to generate the Lean statement of
security from the DSL description in the same deterministic way. Then a new lattice protocol
proposed by an AI could be checked automatically for both correctness and security, which would
make autoresearch in lattice cryptography, research carried out by AI systems, feasible.

## Repository layout

| Crate | Responsibility |
| --- | --- |
| [`mxx-ir-core`](crates/ir-core/README.md) | The executable graph IR: rings, compile expressions, validation, artifact manifests, protocol declarations, and Lean export. |
| [`mxx-dsl`](crates/dsl/README.md) | The Rust-based DSL that builds graphs. |
| [`mxx-backends`](crates/backends/README.md) | Polynomial and matrix arithmetic, samplers, the CPU executor, the GPU runtime and native CUDA/HIP, and artifacts. |
| [`mxx-khe`](crates/khe/README.md) | Key-homomorphic encodings: BGG+ keys, encodings, circuit evaluation, lookups, and slot transfer, with the circuits and gadgets they evaluate, and WEE25 commitments. |
| [`mxx-fhe`](crates/fhe/README.md) | TFHE with NAND bootstrapping, and leveled BGV with SIMD, rotations, and noise tracking. |
| [`mxx-exponent-lut`](crates/exponent-lut/README.md) | The shared Exponent-LUT library: programs over exponent-encoded values, their RNS-BGG evaluation with Static and Dynamic RHS packages, output decoding, and noise simulation. |
| [`mxx-pe`](crates/pe/README.md) | Predicate encryption for branching programs, built on the Dynamic RNS-BGG evaluator of `mxx-exponent-lut`. |

The crates form a pipeline from protocols to execution. An arrow points from a crate to the
crate it builds on:

```text
                    mxx-pe              predicate encryption for branching programs
                       |
                       v
  mxx-fhe   mxx-khe   mxx-exponent-lut  applications and the shared Exponent-LUT library
       \       |       /
        v      v      v
           mxx-dsl                      records a protocol as a program
              |
              v
         mxx-ir-core                    the program: a graph of primitive operations
              ^
              |
         mxx-backends                   executes programs on the CPU and GPUs
```

The backends build on the IR from below: they consume the programs that the layers above
produce. Applications also call the backends directly to run their programs, and applications
never depend on each other. `mxx-exponent-lut` is a shared library rather than an application:
`mxx-pe` builds on it, and it depends on no protocol crate.

Each crate's README introduces the crate. The DSL's operations are listed in
[`crates/dsl/SPEC.md`](crates/dsl/SPEC.md), the API for executing programs in
[`crates/backends/SPEC.md`](crates/backends/SPEC.md), and the Lean correctness statements and
their proofs in [`crates/ir-core/LEAN-SPEC.md`](crates/ir-core/LEAN-SPEC.md). The API
documentation, built with `cargo doc --workspace --no-deps --features gpu --open`, is the
reference for details such as the GPU runtime's options and current limitations.

## Requirements and building

- Rust with edition 2024 support.
- OpenFHE and OpenMP. OpenFHE is expected under `/usr/local`; set `OPENFHE_ROOT` to use another
  prefix (its `lib` directory must then be on the runtime library search path).
- On macOS, OpenMP comes from LLVM's libomp (`brew install libomp`, or `LIBOMP_ROOT` for another
  prefix); without it the native exact-basis code builds single-threaded. Artifact page-cache
  eviction (`posix_fadvise`) is Linux-only and is skipped elsewhere.
- No GPU SDK is required for a build without the optional `gpu` feature.
- With `gpu`, `MXX_GPU_BACKEND=cuda` (the default) selects the CUDA toolkit;
  `CUDA_ARCH` defaults to `89`.
- `MXX_GPU_BACKEND=hip` selects ROCm/HIP. Set `HIP_ARCH` to the target AMD `gfx` architecture;
  `HIPCC` and `ROCM_PATH` select the compiler and SDK. See the
  [backend build and validation notes](crates/backends/README.md#gpu-backend-selection).

```sh
scripts/run_tests.sh --python --rust
MXX_GPU_BACKEND=cuda scripts/run_tests.sh --gpu-compile
MXX_GPU_BACKEND=hip HIP_ARCH=gfx942 scripts/run_tests.sh --gpu-compile
```

The architecture above is an example, not a verified support claim. GPU compilation and
device execution are separate gates; TFHE on AMD is deferred, while BGV uses the common
backend. Integration tests require explicit authorization; the default script runs lib tests.

Recorded CPU, CUDA, and HIP compilation results and the remaining AMD hardware gates are in
[`AMD_GPU_VALIDATION.md`](AMD_GPU_VALIDATION.md). Short GPU unit tests now execute on a gfx942
wave64 AMD device; wave32 and multiple physical AMD GPUs remain unverified.
