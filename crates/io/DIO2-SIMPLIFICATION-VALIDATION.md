# DIO2 simplification implementation and validation

The accepted simplification and local CUDA toy acceptance are complete. The fresh
three-step test passed on 2026-10-19: initial state1, evaluator chunks010,
obfuscator chunks101, **actual0 = expected0**, two refreshes plus final decode,
exit0. Wall time was2977.060 seconds (49.62 minutes); sampled device VRAM peaked
at6278MiB. Three short backend regression sets each passed300/300. The final
source/binary identities, command and remaining verification scope are recorded
in **Final acceptance** below. Earlier sections retain the failed intermediate
runs and diagnosis as historical evidence, not current acceptance status.

Production parameters remain unchanged (n=65536, 27 60-bit primes, base bits6,
width270, smudge digits306).

## Reading one step

Before this change, a step crossed the application `StepProgram`, `StepData`,
`StepPlan`, `ChainProgram`, `ChainOutputs`, `ChainKeys`, `Compose`, `StepRows`,
`Obfuscator` and `Evaluator` wrappers, spread across the separate declaration,
composition, carrier, obfuscation and evaluation files.

The current application read path is:

1. `crates/io/src/dio2/function.rs`: `StreamingFunction::build`, `clear`, `ideal`
   and validated per-step data rows define the uniform function.
2. `crates/io/src/dio2/step.rs`: `build_step` declares typed input/output feedback
   and the common refresh or final-decoder samplers. `next_rows` connects the
   next private/state/public/label/helper families and anchor hint. `output_plaintext`
   connects the final state to the same centered decoder.
3. `crates/io/src/dio2/scheme.rs`: `Dio2::evaluation_state` runs the sequential
   carry and final step; `evaluate_step` lowers the Program once and connects
   it to `RnsBggFixedRefresh`. Obfuscation builds the matching key path and samples
   each instance's preimages under one shared anchor.

Reviewing the common arithmetic uses `crates/exponent-lut/src/refresh/mod.rs`
(declarations), `rns_bgg/refresh/mod.rs` (connection, prime actions, smudges and
residue reconstruction), `rns_bgg/rows.rs` (shared key/row operations), and
`decoder/unmask.rs` (centered unmask and explicit destination rounding). The
application target classification is not needed to understand those formulas.
`decoder/mod.rs::monomial_exponent` validates only the already-rounded plaintext.

## Ownership and remaining branches

- Existing Program declarations own typed `OutputId` feedback and named input,
  RHS and data bindings. Existing stage artifacts own the Program, fixed-output
  declaration and preprocessing descriptor. There is no persisted application
  shape plan or replacement universal context.
- Fixed sampler declarations own their outputs, PRFs and audit intervals. The
  RNS connection owns lowering bindings and the derived workload. It rejects
  dropping chains; existing high-level Static/Dynamic admission is unchanged.
- `Kind` remains for refreshing/final artifact namespaces and instance indexing.
  Sampler and decoder behavior is owned by `FixedOutputDeclaration` instead of
  separate application Program wrappers.
- Key versus row behavior is the existing carrier operation contract, shared by
  common arithmetic. Moving the carrier definitions is not counted as removing
  that contract.
- `NoiseTargets` remains only for full versus representative noise audits;
  production uses lazy symbolic label products. Both derive sampler counts from
  the same declarations. Labels retain chunk-dependent correction and full
  event multiplicities in representative mode.
- `InputStorage` remains because it owns public/secret publication and cleanup.
  `LabelProducts` retains shared hashed column handles and its algorithm.

The main application files are now `mod`, `function`, `step`, `scheme`, `noise`,
`claim`, and `test_support`. The former carrier, compose, evaluate, input_storage,
labels, obfuscate, params and search files are consolidated or removed. Removed
application wrappers include `StepData`, `StepProgram`, `StepPlan`, `ChainProgram`,
`ChainOutputs`, `ChainKeys`, `KindMaterial`, `NextStep`, `Targets`, `Target`, `Part`,
`Compose`, `StepRows`, `StepRowsValue`, `InitialRowsValue`, `Obfuscator`, `Evaluator`.
The new common contracts are `OutputId`, `FixedSmudgeDeclaration`,
`FixedRefreshDeclaration`, `FixedOutputDeclaration`, `RnsBggFixedRefresh`.
`Carrier`, `Key`, `Row`, `PublicRow` and the associated `Public` type moved.

Application target wiring is still the most intricate code: `with_targets`
explicitly takes its common connection, parameters, destination, anchor, label
recipe, public leaves and consumer. It builds alternatives inside the consuming
lane so they do not survive across every part. No global synchronization,
application concurrency controller, or all-target matrix was introduced.

## Observed validation

- CPU and CUDA workspace release library compilation passed without warnings
  before the final plaintext check. Compilation was repeated after that check;
  the CPU pass took27.75s and the CUDA pass took2m 15s, both warning-free.
- Typed Program binding, malformed binding, scalar carrier-key graph identity,
  label transition, input-storage ownership, sampler shape and fixed-Q0 rejection
  tests passed. These are lightweight unit/graph checks, not CPU round trips.
- The graph size check after the plaintext fix passed3.70s: both tested parameter
  sets produced4963 obfuscation and18669 evaluation nodes.
- The intermediate-source local CUDA decoder-key test passed0.90s (four key
  comparisons). This does not cover every refreshed target or prove the final
  source's complete correctness.
- The intermediate-source three-step CUDA test failed exit101 after2626.063s:
  obfuscation1311.543s, then final state conversion failed. Initial state1 and
  evaluator input0b010 exercised two refreshes and both chunks. Random obfuscator
  bits were not recorded before failure; no clear equality was achieved.
  Sampled peak device memory was5930MiB, not a process-only allocation figure.
- The failing source and executable are frozen in the external task evidence
  directory. Backend inspection confirms parity-separated carry reads/writes,
  per-invocation selected imports, joined scratch publication and ordinary carry
  copy barriers. This has not established the failure's root cause.
- Fresh local CUDA monomial validation passed (harness0.665s), including valid
  positive/negative monomials, rejection of zero/multiple/invalid terms and
  misaligned exponents, and acceptance of a noisy pre-rounding source.
- Fresh repeated-carry projections/hash-domain diagnostics passed
  (harness0.665s). The first diagnostic attempt failed graph construction because
  its test used a runtime label as a compile-time polynomial coefficient; using
  the DSL runtime integer lift fixed the diagnostic. No backend fix was made.
- The fresh admitted four-prime/base15 three-step CUDA round trip failed exit101
  after2459.340s, reporting DecodedState(-1), an invalid final monomial.
  Obfuscation completed in1226.687s (planning417.469s, execution808.590s).
  Initial state1, evaluator bits[false,true,false], and obfuscator bits
  [true,false,true] give clear transitions1→1→1→0. Equality was
  unsuccessful (evaluation planning659.477s, execution569.755s; peak device6112MiB).
  Local GPU jobs remain sequential; the user authorized local work
  alongside independent remote production planning.

The old final-state conversion could map an all-zero polynomial to state0.
The new check rejects it. This makes a historical expected0 equality insufficient
by itself to exclude zero; it does not prove that historical plaintext was zero,
and is not presented as the cause of the three-step failure.

A light analytical sweep admitted n4, Q=P4 toys with four60-bit primes/base15
(error168 bits, spacing180), four/base16 (175,180), and five/base20 (208,240).
These preserve the function and refresh coverage but increase gadget width;
GPU runtime savings are unmeasured. The failed test used six60-bit primes/base30
(error285,spacing300). No toy configuration establishes production security.

## Historical acceptance gate

The earlier required gate was a rebuilt, fresh three-step CUDA round trip with
multiple refreshes and different input chunks. A two-step or diagnostic-only
success could not replace it. This gate is now satisfied by the final run below;
all intermediate failures remain recorded.

## Subsequent isolation

The legacy integer decoder formula agrees with the new check on valid GPU
monomials (0.616s). Nested step/chunk/member root keys match constant-index keys
(0.715s). Neither result establishes the crypto refresh failure's cause.
A single-step function exposed a separate zero-count DSL-loop construction bug:
the body referenced nonexistent refresh artifacts. Evaluation now bypasses that
loop when the function has one step. The resulting actual CUDA crypto test passed
both inputs for initial1,y=true: false decoded1 and true decoded0. Obfuscation
1.202s, evaluations1.290s/1.099s, total4.169s. This isolates a working final decoder
path without replacing the still-failing three-step acceptance requirement.


The standalone GPU cofactor/CRT reconstruction and exact signed-mask refresh
algebra also passed (0.618s and0.615s). The latter includes nested part/prime/column
reductions but does not execute the encrypted sampling Programs.

Inspection found an independent concrete declaration error: fresh column
placement consumed the PRF's exponent readout rather than the sampler's CBD
coefficient output. `place_sample_columns` now takes the explicit output and
member count; both `FixedRefreshDeclaration` and `FreshNoiseProgram` select the
sampling LUT output, while smudges retain their coefficient PRF output. A narrow
regression checks coefficient lineage and distinguishes the raw exponent lineage.
The four-prime/base15 analytical gate still reports168/180 bits. The subsequent two-step run still failed; this fix alone did not resolve the
invalid final plaintext.

The first-refresh two-step diagnostic from the preceding source used Wcap1.
Subsequent runs allow W up to2, retaining automatic C and ordinary I/O trials
under backend resource admission. Scheduling changes are reported with measured
timing and do not weaken the three-step equality requirement.

### First-refresh isolation after the three-step failures

The pre-CBD-fix four-prime/base15 two-step case also failed with
`DecodedState(-1)` after1472.046s (obfuscation860.670s, evaluation planning327.663s
and execution280.667s). Its recorded case was initial1, evaluator bits01 in
step order, obfuscator bits10, expected1. This shows that repeated refresh-body
execution is not required to reproduce the invalid monomial. It does not
identify the arithmetic defect.

The corrected-source wide preimage test passed on local CUDA in about0.62s:
two independently sampled wide keys obeyed `B K=A` after actual artifact
publication and import. The encrypted mask/helper diagnostic stopped during
GPU planning with `runtime Zip base was not published`, before plaintext
comparison; that diagnostic used individual family-member outputs. The repaired
trial path and revised scalar-output oracle subsequently passed, as recorded below. None of these
small checks replaces the required three-step clear-equality regression.

## Subsequent bounded GPU diagnostics

The first-refresh two-step test still failed after the CBD output-placement fix:
`20261018T215155Z-test_gpu_dio2_bounded_round_trip`, exit101,
2128.54 seconds, `DecodedState(-1)`. The generic budget selected W1/C64 even with
W capped at2. This is not a measured speed improvement or a successful round trip.

A separate I/O-trial planning defect prevented a small encrypted sampler oracle:
a Zip-base publication outside the measured ranges was skipped but still read by
the trial importer. The trial importer now uses representative member0, as its
emulated Gather path does. Actual execution retains the original runtime selector
and bounds. The affected missing-artifact/Zip-base CUDA regression passed3/3.
This planning fix has not been established as the full round-trip failure's cause.

The exact encrypted mask/helper oracle passed all four labels, including negative
signed masks, with zero residual in both components of every column (10.21s).
One actual encrypted refresh component, with real sampler declarations, deferred
blocks, trapdoor preimage and common centered decode, passed against the scalar
PRF oracle for both a zero target (22.69s) and a nonzero next-mask target (22.79s).
These gates use four60-bit primes, base15, ring dimension4 and all16 columns.
They do not replace the required successful three-step application regression.


### Application and artifact boundary checks

The rooted noisy encrypted component passed with mask residual88 bits and
prime-rounding residual103 bits against180-bit spacing (22.74s). The all-CRT
variant used the second declared part and all four actual prime preimages;
its full-modulus matrix equalled the expected refreshed encoding (62.04s).

A test of the real application `build_step` and `with_targets` key/row paths
passed all20 private, public, state, label and helper components (1028.79s,
peak sampled device memory3812MiB). This bounded diagnostic reused one declared
decoder sampler while varying the application target; it isolates target wiring,
not independence of all sampler parts. Its initial label columns were uniform.
A stronger variant with distinct label-column values is prepared but unexecuted.

Dynamic selection of every nested Row carrier field passed for24 selectors.
Two rooted preprocessing instances, including actual RHS and exponent-LUT
switching artifacts, passed after flattened publication and reverse-order import.
The singleton shared-trapdoor test passed all128 flattened preimage members after
publication/import (1.966s). An earlier version of that diagnostic failed graph
construction on an auxiliary nested matrix output; it did not reach equality.

A full three-step run failed from frozen source
`232e90522c6146392b5dd5a344caa5a853a0a9d4c0309e10ea0281c6b09c32a5`, with
fresh binary`c466433c0a3567473a0a94ece4ab20efbf88d0d2ad5df277c255de38bd927c63`.
It first compares stored production preimages against online reconstructed keys
for both chunks and eight target parts, then evaluates the same obfuscation for
initial1, x010, y101, expected0. The graph-only setup check passed4.10s. All16 stored-key comparisons passed,
but the same-obfuscation three-step evaluation failed `DecodedState(-1)`, exit101,
wall3489.667s. Obfuscation took1469.583s; key-probe planning/execution took
203.214s/40.673s; evaluation planning/execution took1055.743s/711.401s.
Peak sampled device memory was12784MiB. Thus both the CBD and I/O-trial fixes
remain insufficient to establish a correct round trip.

### Narrow refresh boundary checks (2026-10-19)

The varied-label diagnostic passed all six label components with distinct
column values `[3, 1, 2]`, full CRT reconstruction, and actual application
`with_targets` composition (297.787 seconds, exit 0). The anchor diagnostic
passed all four hint components, including the hashed padding tail (197.265
seconds, exit 0). These checks use four 60-bit primes, base 15, W cap 1, automatic
C, and the default I/O trial waves on the local RTX 4080 SUPER.

A test-only checkpoint save/drop/restore/evaluate test passed for a one-step
function (3.268 seconds, exit 0). It validates diagnostic artifact reuse, not
three-step acceptance. An initial fixture omitted its step row and failed
before GPU execution; the corrected fixture explicitly declares its row.

The production three-step failure remains unresolved. The next diagnostic
extracts the first actual refreshed state component and hint, then uses GPU
residuals for the 16 possible signed masks at n=4 to check the root-row contract.
This is intended to locate the first bad boundary before repeating full
three-step evaluation. No passing isolated diagnostic is counted as a full
round trip.

The saved three-step obfuscation now supports bounded replay checks. Its initial
state and hint passed first (10.627 seconds), and then all initial root-row
components passed (11.077 seconds): absolute residual at most 1 for each CBD(1)
row and at most 2 for the private/state target relation. Both stored final
decoder keys matched their online reconstruction (13.130 seconds). A separate
symbolic shared-secret material test passed (0.965 seconds).

A replay through the actual first refresh, with runtime step/chunk inputs,
passed for state component 1 and the hint (188.007 seconds): clear state 1,
unique signed-mask candidate 0, and CBD(1) residuals. This uses the complete
production declarations and their stored artifacts, but does not cover every
refreshed row or the production iterate boundary. The all-row check is pending.

The earlier constant-index boundary diagnostic was rejected before arithmetic
because a zero-offset data view was interpreted as a whole family. Replaying
with production-style runtime indices resolved that diagnostic setup issue.
Direct re-export of imported families was also rejected by backend admission;
the initial-row oracle reads existing artifacts directly. Neither setup error
is evidence for the still-unresolved full round-trip failure.

### Import-readiness regression diagnosis (2026-10-19)

The all-row first-refresh oracle passed, but the same saved ciphertexts exposed
zero Private components in the first host-driven carry iteration. State and all
other roles passed. Removing the inner component loop or separating the scalar
families eliminated the failure; a resident-only nested-loop regression also
passed. These controls did not establish a carry serialization failure.

The decisive GPU trace showed imported matrices becoming ready at operation 12,
while indexed-table selections consumed them at operations 6 and 11. Import
boundary relocation omitted indirect table operands and compared local physical
storage slots, which do not preserve allocation provenance across views. The
candidate repair uses allocation identity and shares the operation operand
visitor with scratch liveness. It retains asynchronous import overlap up to the
actual first consumer and adds no device-wide synchronization.

With that repair, saved-row carry iterations 1, 2, and 3 passed exact equality
(`032520Z`, local CUDA). A direct no-iterate diagnostic separately exposed a
missing import completion at a metadata-only wave boundary; its follow-up repair
and self-contained backend regression remain under validation. A full three-step
checkpoint round trip is running from the frozen main readiness repair. It is
restored-artifact evidence, not fresh-obfuscation acceptance. The required final
300-run short GPU regression, clean workspace compile gates, and fresh-source
round trip remain open.

The frozen main repair did not resolve the complete checkpoint round trip:
`20261019T033040Z` exited 101 with `DecodedState(-1)` after 1768.519 seconds.
Stored refresh/final key comparisons were zero; evaluator planning took
826.509 seconds and execution 720.121 seconds. Peak sampled whole-device memory
was 12236 MiB. A concurrent host-only compilation prevents treating this as a
controlled performance comparison. The late-import defect is confirmed by its
small reproducer, but is not the sole established cause of the full failure.

The clean follow-up passed saved ciphertext carry cases 0, 1, 2, and 3
(`040056Z`, 1.816 seconds) and the independent indexed-import backend regression
(`040117Z`, 0.464 seconds). The latter also covers a direct transition without
iterate. The permanent regression subsequently gained a nonzero baseline check;
its final 300-run set remains pending. Three-second VRAM sampling misses these
short tests' allocation peaks, so their samples are not peak-memory evidence.

Both CPU and CUDA workspace library compile gates passed without warnings.
A first-refresh iterate diagnostic initially rejected direct streamed-carry
root export before arithmetic (`040142Z`). Its corrected graph publishes
arithmetic row copies, matching the backend's consumer contract. A separate
saved-S1 input mode isolates the second refresh with chunk 1 and updated labels.
These are diagnostic helpers, not replacements for fresh three-step acceptance.

### Captured Zip base diagnosis (2026-10-19)

The remaining first-refresh failure is reproducible without evaluating the cryptographic
refresh. A GPU test that multiplies the stored preimages by their anchor fails when the
part/step base is constructed outside the prime loop and captured, but passes when the
same expression is constructed inside the prime loop. The failing run took 11.028 seconds;
the paired runs used the same binary and saved production artifacts.

Tracing the existing host-side artifact selection shows that repeated prime-wave offsets
`0, 1, 2, 3` all select member `base`, rather than `base + offset`. When a host-driven
sequential body is appended to its parent, `gpu_physical_control.rs` relocates
`PhysicalWave::import_template_indices` but leaves `PhysicalWave::indexed_imports` in
body-local numbering. `GpuRuntime::start_imports` therefore misses the membership check
that applies the repeated-wave offset. This explains why the original refresh has the
correct first CRT limb while later limbs use incorrect decoder preimages.

The diagnostic that disabled body coalescing, graph-owned reuse, and overlapping arena
placement still produced the exact original incorrect hint. Those temporary overrides
were removed. Their result does not establish a scratch-lifetime bug as the cause of this
failure. The fix and final round-trip validation are still pending at this checkpoint.

### Captured Zip base repair and narrow verification (2026-10-19)

The nested-body relocation now rebases `wave.indexed_imports` alongside
`import_template_indices` and `invocation_imports`. The runtime membership test
therefore applies each repeated wave's member offset after a captured base.
This is a generic backend metadata correction; no application indexing workaround,
additional device synchronization, or production W/C restriction is introduced.

The permanent GPU regression has a preceding root import, two sequential steps,
four parts and four indexed members per part. Before the repair it reached the
arithmetic assertion and failed (exit101, 0.25 seconds, evidence directory
`20261019T064726Z-gpu_physical_control::tests::test_gpu_nested_zip_captured_base_tracks_each_wave`).
After the repair it passed (`065251Z`). Actual saved refresh preimages passed
with the captured base (`065305Z`, exit0, 11.626 seconds), and the original
refresh helper passed its previously failing hint oracle (`065326Z`, exit0,
122.098 seconds, decoded current signed mask0). The latter did not use the
inline diagnostic expression.

These runs use `source-zip-fixed.patch`, SHA256
`1da5283ba18e9b6642ab33728f18385fc6891c8db6d374623c66513e1e579992`;
backend binary SHA256
`2bf35865d82ac03bfcc19b8700fa9d33706db62cd55b37188faef426bb6951d9`;
io binary SHA256
`03ba241bf335b191dc22c3e7f0baef09d5a16eddeb5d5bc9caafbb2c6ec8de59`.
The source, exact command/environment, logs and results are archived under
`/tmp/dio2-simplification-evidence`. Temporary tracing, inline refresh probes
and the large checkpoint diagnostic module were subsequently removed from the
source; their frozen source and binaries remain available for reproduction.

The independent in-place-carry reader guard now includes pointer-table/hash/
subgraph reads via the common operation visitor. Its small contract test passed,
but no old-guard failure has been established; it is not the demonstrated cause
of the original refresh failure. Final full round-trip and repetition gates
remain pending at this checkpoint.

### Final short gates

The local CUDA backend compiled from `source-final-zip.patch` (SHA256
`9d279cad80542efdd60748deb8bb21ea2c1f4b7876f9222c989a0996bf7995a5`)
passed the following independent 300-run sets, each with an identical binary,
command and parameters throughout its set:

| Exact test suffix | Runs | Failures | Measured wall seconds |
| --- | ---: | ---: | ---: |
| `test_gpu_indexed_imports_before_nested_carry_consumers` | 300 | 0 | 142.334 |
| `test_gpu_nested_zip_captured_base_tracks_each_wave` | 300 | 0 | 104.163 |
| `test_gpu_loop_carry_waits_for_indexed_reads` | 300 | 0 | 113.472 |

The shared backend binary SHA256 is
`fc9fd5b77181f226b53150afbe5e37fe0eec6e08e113ab86fe1ac6325277e525`.
Durable directories begin `20261019T070109Z-repeat-`, `070343Z-repeat-`,
and `070657Z-repeat-` under the evidence root. The monomial decoder's valid
noisy inputs and invalid plaintext cases passed on CUDA (`070556Z`, 1.171 seconds).
CPU workspace and selected CUDA workspace library compile gates passed without
warnings. Nine lightweight structure/binding tests passed. An obsolete test
finished a PRF program without declaring any output; the test now declares its
actual PRF output, and passes. This last edit changes no production behavior
or backend code. HIP compilation is unverified: the local environment has no
HIP compiler, and the separate AMD worktree is owned by the parent task.

A fresh three-step run began at `20261019T070927Z`, with source patch SHA256
`0c51e9ae464d66bbc90aa51182cecf6cbe1ecc39710cc2eb40f3c8e5f9e75e07`
and integration binary SHA256
`9303859b58b959232ad577fe7b4983b6e1038a5dbe8d993ec8cc0838042970cd`.
It retains the failing case's four60-bit primes/base15, n4, two refreshes,
evaluator chunks010, obfuscator chunks101, initial state1 and expected final
state0. Obfuscation is freshly generated, not restored from a checkpoint.
Wcap1 is a diagnostic execution bound; C and I/O trial waves remain automatic.
The admitted three-prime/base8 alternative increases gadget work, and no
sub-30-minute end-to-end configuration has been measured. Final runtime and
semantic equality remain pending until this run terminates.

The final io CUDA `--all-targets` check passed without warnings (83 seconds),
including examples and integration targets. This CPU compilation overlapped the
fresh run's planning stage; its wall timing is not an isolated benchmark.
Four further lightweight graph/noise checks passed: graph counts stayed
`[5101,20349]` (obfuscation,evaluation) for both parameter sets; shared-anchor/
resident-family graph assertions passed; representative/full sampler counts
matched; and the ordinary unit toy's exact noise bound fit. These checks took
3.80,4.26,0.12,0.02 seconds, respectively. They executed no cryptographic
round trip on CPU. Together with the prior nine checks, 13 lightweight tests
passed. Their graph-level memory assertions are not production GPU VRAM evidence.


## Final acceptance

The final integration executable was rebuilt from the final source before use.
The exact successful command was:

```sh
MXX_IO_DIO2_PRIMES=4 MXX_IO_DIO2_BASE_BITS=15 MXX_IO_DIO2_Y_BITS=5 \
python3 /tmp/dio2-simplification-evidence/run_local_gpu.py \
  /tmp/dio2-simplification-evidence/gpu_round_trip-acceptance \
  test_gpu_dio2_three_step_round_trip \
  --source-patch /tmp/dio2-simplification-evidence/source-acceptance.patch
```

The harness recorded CUDA, RUST_LOG=debug and Wcap1, and invoked the binary with
`--exact test_gpu_dio2_three_step_round_trip --nocapture`. C and trial-wave counts
were automatic. It generated a new obfuscation; no checkpoint was loaded.
The admitted toy uses n4, four60-bit primes, base15, six fixed-Q0 levels,
Q=P4, smudge1, sigma4 and stride0. Its own noise admission assertion passed
before crypto execution. Both intermediate refreshes and final decoding ran on
the local RTX4080SUPER. The log's semantic assertion is:

```text
round trip verified for input [[false], [true], [false]]: actual=0 expected=0, initial=1, y=[[true], [false], [true]]
test result: ok. 1 passed; 0 failed
```

| Measured quantity | Seconds |
| --- | ---: |
| Obfuscation planning | 514.572 |
| Obfuscation execution | 990.229 |
| Obfuscation call total | 1505.415 |
| Evaluation planning | 754.739 |
| Evaluation execution | 713.735 |
| Evaluation call total | 1470.519 |
| Harness wall time | 2977.060 |

The source is base `edeb06825b1def9fb363a474ccdb958f11f15d03` plus the archived
patch SHA256 `0c51e9ae464d66bbc90aa51182cecf6cbe1ecc39710cc2eb40f3c8e5f9e75e07`.
The executable SHA256 is
`9303859b58b959232ad577fe7b4983b6e1038a5dbe8d993ec8cc0838042970cd`.
The current tracked diff was checked against that patch after execution and
matched exactly. The run directory is
`/tmp/dio2-simplification-evidence/20261019T070927Z-test_gpu_dio2_three_step_round_trip`;
it contains metadata.json, run.log, result.json, vram.csv and compiler/device
versions. Exit status is0. The986 device-wide samples (nominal3-second interval)
peaked at6278MiB; baseline was68MiB. This is sampled device usage including
non-test allocations, not an exact per-process allocation peak. Driver580.178.04
and nvcc13.1.80 were recorded. Compute applications were empty after completion.

The same final integration binary passed decoder key-only versus key-plus-row
agreement for both source keys and both smudge keys (`075939Z`, exit0,
0.665 seconds). Valid noisy monomials and invalid plaintext rejection passed
on the immediately preceding production-equivalent integration build. The only
subsequent edit was the unrelated unit-test output declaration described above.
The exact final source passed CPU and CUDA workspace release-library no-run
gates without warnings, and io CUDA all-target checks. The three backend300-run
sets use identical final backend code; that unit-test-only io edit does not
change their executable or tested code.

Remaining scope: HIP compilation of this worktree is unverified because no HIP
compiler is installed locally. The parent's independent AMD arena/scheduling
changes are not integrated here, so their combined revision needs its own gates.
No production-scale cryptographic execution or security conclusion is claimed.
The successful toy is one specified three-step input case, not exhaustive
functional/security validation. It exceeded30 minutes; no sub-30-minute full
case preserving this failure's semantics was demonstrated. No push or merge
was performed.

## Unit-test ownership cleanup (2026-10-19)

The four application round trips remain in `crates/io/tests/gpu_round_trip.rs`.
Each selects the first noise-admitted prefix of the configured CRT basis (`PRIMES`
is the ceiling), then uses the GPU stage executor for planning and execution and
compares decoded outputs with the clear function. No full round trip was rerun
for this test-organization change; compilation alone is not end-to-end acceptance.

Nine reusable component regressions moved into the existing
`crates/exponent-lut/src/rns_bgg/gpu.rs`, with a crate-local small-parameter fixture
(`MXX_EXPONENT_LUT_COMPONENT_*`) and no dependency on io. The application hash-domain
regression moved beside `xbits_key` in `crates/io/src/dio2/step.rs`. The explicit
request to use existing source files takes precedence over the GPU filename
convention for that one inline, GPU-feature-gated test module. Device tests are
ignored by default and run explicitly with `--ignored`.

The noise-only candidate sweep moved from `examples/dio2_toy_parameters.rs` to
`dio2::noise::parameter_candidates::test_toy_parameter_candidates`, asserting
that at least one candidate satisfies all decoder bounds. It is a normal unit
test. `examples/dio2_residency.rs` remains a capacity diagnostic: synthetic-input
planning and printed residency estimates are not round-trip validation.

Validation on the local RTX 4080 SUPER (driver 580.178.04):

- Targeted release library compilation of `mxx-io` and `mxx-exponent-lut`, with
  and without the CUDA GPU feature, passed without warnings. The GPU compile
  also built `--test gpu_round_trip`.
- `rns_bgg::gpu::component_tests:: --ignored --nocapture --test-threads=1`:
  9 passed, 0 failed, 26.55 seconds, one run of each test.
- `dio2::step::gpu_domain_tests::test_gpu_dio2_parallel_root_domains --exact
  --ignored --nocapture`: 1 passed, 0 failed, 0.43 seconds.
- The noise-only candidate test passed (1 test, 0.05 seconds).
- All 14 original GPU tests are retained exactly once across the integration
  and unit-test locations. Formatting and `git diff --check` passed.

No cryptographic implementation, native GPU code, main-thread job, branch,
commit or merge was changed by this cleanup. Earlier runtime evidence above
retains its original source identity and test names.

## Round-trip lattice security admission (2026-10-19)

The round-trip parameter search now requires both decoder-noise admission and
actual lattice-estimator results before constructing the GPU runtime. As in
`crates/exponent-lut/tests/lwr_prf.rs`, `MXX_IO_DIO2_ERROR_SIGMA` defaults to 4
and must be positive, and `MXX_IO_DIO2_SECURITY_BITS` defaults to 1 and must be
positive. The selected error width is also used by preprocessing and the noise
model; the former zero-error integration fixture is no longer the default.

The gate calls `lattice_security_bits` for the actual candidate ring and Gaussian
encoding error, and `binary_secret_cbd_security_bits` for root rows, following
the existing dio2 search model (binary secret, CBD(1), 2*n coefficient equations).
Both estimates must meet the threshold. Estimator failures fail closed; no
selected-parameter override bypasses the estimates. These checks inherit the
estimator models and do not establish complete iO/PRF security.

`MXX_IO_DIO2_SIMULATION_ONLY=1` runs the same parameter gates without GPU planning
or execution, matching the parameter-only workflow in lwr_prf. It is not a
successful cryptographic round trip.

Validation: warning-free CUDA integration-test compilation passed. With
the Sage environment's `bin` directory prepended to `PATH`, the bounded test in simulation-only
mode accepted the default candidate (n=4, six 60-bit primes, sigma=4), with both
estimates reporting 11 bits against the 1-bit test threshold, in 1.90 seconds.
Raising SECURITY_BITS to 12 rejected the candidate before GPU planning. Separate
checks rejected SECURITY_BITS=0 and ERROR_SIGMA=0. The initial invocation without
Sage on PATH also failed closed. No full GPU round trip was rerun after changing
the encoding error from zero to four; earlier round-trip results do not validate
this new integration-test configuration. `git diff --check` passed.

## Representative-only noise analysis (2026-10-19)

Removed `NoiseTargets` and `simulate_noise_targets`; `simulate_noise` now always
uses the maximal-leaf representative analysis. Production Programs still use
all symbolic label families and actual smudge digits. Analysis retains the full
protocol decoder coefficient count and corrects evaluation event counts for
omitted label products and smudge digits. The specification describes this
single analysis path.

Before removal, the existing Full-versus-Representative comparison test passed.
Its replacement checks production/analysis declaration counts, the explicit
protocol coefficient count, and omitted-digit event correction for multiple
label dimensions and digit counts (including 60 digits).

Validation: DIO2 unit tests passed (23 passed, 1 ignored); CUDA library and
round-trip integration test compilation passed. The bounded simulation-only
parameter/security gate passed in 1.72 seconds with both estimates at 11 bits
against the 1-bit toy threshold. No GPU round trip was executed for this change.
Logs: `/tmp/dio2-noise-unified-final.log`,
`/tmp/dio2-noise-unified-gpu-build.log`, and
`/tmp/dio2-noise-unified-security.log`. These temporary logs are not durable
artifacts; this section records their results.

## Shared public-IP right-deep product (2026-10-19)

`program_gadgets/public_ip.rs` now declares a right-deep public product instead
of a balanced tree. For monomial plaintexts, public multiplication propagates
error asymmetrically: `E = A E_left + E_right`. Keeping the accumulator on the
right gives `A (p - 1) e + e` for equal leaf bounds, avoiding repeated gadget
gains on an accumulated left subtree. This is a bound, not measured noise.

Both DIO2's noise Program and its production `LabelProducts::product` call the
shared schedule in that module. Program nodes unroll the chain; production DSL
uses a single sequential loop with active-prefix flags. Zero/one selected leaves
are padded with ONEPUB to two operands. The production graph size remains
independent of label width. Public-IP Program size and depth are now linear in
the selected count; no runtime speedup is claimed. The specification is updated.

Validation on the final right-deep implementation:

- CUDA library test compilation of mxx-io and mxx-exponent-lut passed without warnings.
- Five public-IP structural/unit tests passed, including operand order,
  asymmetric gain recurrence, runtime-prefix padding, and declared Program depth.
  The existing CPU cryptographic execution test was excluded.
- DIO2 unit tests: 23 passed, 1 ignored; GPU tests were excluded from this invocation.
  Noise admission and constant graph-size checks passed.
- Local RTX 4080 SUPER: `dio2::step::gpu_domain_tests::test_gpu_dio2_shared_label_products`
  passed once in 55.71 seconds. The test compares dynamic selected label products
  with compact static applications of the shared schedule, using actual GPU row,
  key, and plaintext operations for every column of both chunks. The default
  fixture has three label rows (overridable by MXX_IO_DIO2_LABEL_TEST_ROWS).
  It verifies composition/indexing equality, not end-to-end cryptographic decoding.
- Formatting and `git diff --check` passed. No full GPU round trip or integration
  test was run for this change.

Temporary logs: `/tmp/dio2-shared-product-build.log`,
`/tmp/dio2-shared-public-ip-tests.log`, `/tmp/dio2-shared-io-tests.log`, and
`/tmp/dio2-shared-product-gpu.log`; this section preserves their results.

## Payload preparation and noise-refresh stages (2026-10-19)

`build_step` now composes `declare_step_payloads` and `declare_refresh_noise`.
The former declares the streaming transition, the next signed secret and helper
payloads, and the noise representative of the label update. The shared
`FixedMaskDeclaration` owns secret preparation independently of fresh-error
sampling. `FixedRefreshDeclaration::declare` consumes that prepared mask and
appends CBD errors; the decoder stage appends smudge. Root input names are
assigned where each input is declared, without a separate root_inputs map.

Production still prepares label products and their mask products lazily inside
`with_refresh_payloads`, whose typed callback exposes the prepared mask and
component targets. `decoded_keys` and `next_rows` apply the generic refresh;
`RnsBggFixedRefresh::decoded` remains responsible for fresh-error and smudge
block evaluation. `assemble_refreshed_rows` only routes refreshed parts into
next-step families and the anchor hint. Preparation stays inside component lanes
so this refactor does not move all payloads into long-lived resident families.

The declaration order changes Program identities. Existing recorded artifacts
must be rebuilt; no compatibility shim or old-artifact reuse was introduced.
The updated specification describes the logical stages and lazy execution boundary.

Validation: warning-free CUDA library-test compilation passed for mxx-io and
mxx-exponent-lut. DIO2 unit tests passed (24 passed, 1 ignored), including a new
check that prepared payload output ports and input names remain a prefix when
refresh noise is appended. The refresh-related unit filter passed (19 passed,
1 ignored). Local RTX 4080 SUPER refresh arithmetic regression passed once in
1.39 seconds. This GPU check validates the common refresh arithmetic, not a full
execution of the reordered DIO2 Program. No full round trip or integration test
was run. Formatting and `git diff --check` passed.

Temporary logs: `/tmp/dio2-stages-build.log`, `/tmp/dio2-stages-unit.log`,
`/tmp/dio2-stages-refresh-tests.log`, and `/tmp/dio2-stages-gpu-refresh.log`.

## Fresh-secret naming and step commentary (2026-10-19)

Renamed FixedMaskDeclaration to FreshSecretDeclaration, including its caller
variables and the fresh_secret / fresh_secret_output accessors. The PRF role is
now `fresh-secret`, defined once by FreshSecretDeclaration::ROLE and used for
both the declared key domain and downstream role enumeration. This changes the
PRF domain and artifact names; prior artifacts must be regenerated. Mathematical
mask carriers and automorphism indices retain their existing meaning.

CUDA library-test compilation passed without warnings. DIO2 unit tests passed
(24 passed, 1 ignored), and the refresh-related unit filter passed (19 passed,
1 ignored). No GPU execution or full round trip was rerun for this rename.
Temporary logs are `/tmp/dio2-fresh-secret-build.log`,
`/tmp/dio2-fresh-secret-unit.log`, and `/tmp/dio2-fresh-secret-refresh.log`.

Subsequent step.rs comments explain input roles, private-one feedback, identity
helper reuse, scalar analysis versus deferred production helper families, label
products, component routing, and destination keys. That edit was checked to
change comments only; formatting and `git diff --check` passed, with no rebuild
needed for the commentary-only edit.

## Refresh API names (2026-10-19)

Removed the Fixed prefix from the remaining refresh-related APIs:
FixedSmudgeDeclaration -> SmudgeDeclaration,
FixedRefreshDeclaration -> NoiseRefreshDeclaration,
FixedOutputDeclaration -> OutputDeclaration, and
RnsBggFixedRefresh -> RnsBggNoiseRefresh. Callers, exports, tests, rustdoc links,
the specification and handoff use the new names. Local `fixed` carrier handles
in step.rs are named `refresh`. Historical entries above retain their original
names. Fixed-modulus requirements remain documented and enforced; this rename
changes neither arithmetic nor PRF roles.

Warning-free CUDA library-test compilation passed. DIO2 unit tests passed
(24 passed, 1 ignored), and the refresh-related unit filter passed (19 passed,
1 ignored). Formatting and `git diff --check` passed. No GPU execution or full
round trip was rerun for these identifier changes. Temporary logs:
`/tmp/dio2-refresh-names-build.log`, `/tmp/dio2-refresh-names-io.log`, and
`/tmp/dio2-refresh-names-common.log`.

## Per-target refresh loops (2026-10-19)

DIO2 now builds separate payload loops for private one, public one, state,
labels, helpers, and anchor. `RefreshTarget` is chosen by a Rust match while
constructing each loop; state and anchor lanes no longer build label products
or helper payload alternatives. The common refresh API accepts component ranges
and retains prime enumeration internally. Global component IDs still select the
same fresh-noise and smudge outputs. Preimages are exported/imported per target
kind, with group-local component and prime indexing. Initial/carried rows keep
ONEPUB separately from label column zero; Program binding reconstructs the public
input view on read. Old initial-row and refresh-preimage artifacts require
regeneration. No IR or backend changes were made for this change.

Validation:
- Warning-free CUDA-feature release library compilation for io and exponent-lut.
- DIO2 unit tests: 25 passed, 1 ignored; includes range/offset partition checking,
  full preprocessing/evaluation graph construction and residency checks.
- Common refresh unit tests: 19 passed, 1 ignored.
- Both parameter sets have identical graph node counts: preprocessing 12,645,
  evaluation 25,476 (counts across sets, not a before/after speed comparison).
- Resident-family byte totals, before -> after: w0=25 preprocessing
  359,040 -> 167,040, evaluation 816,000 -> 96,000; w0=15 preprocessing
  261,888 -> 123,648, evaluation 587,520 -> 69,120. Exported preimage byte totals
  are unchanged. Other ledger categories are not a peak estimate: separate
  loop bodies increase aggregate operation-node storage accounting.
- No GPU round trip or runtime peak/timing measurement was performed.

Logs: `/tmp/dio2-groups-build5.log`, `/tmp/dio2-groups-tests5.log`,
`/tmp/dio2-groups-common.log`. Baseline residency: `/tmp/dio2-callback-before.log`.

## Protocol comparison API (2026-10-19)

`ClosedProtocolBundle` now holds a single `Comparison`. DIO2 declares the
workflow output and ideal output once with `Comparison::exact`; this constructs
the existing endpoint wiring and equality comparator. `failure_value` was removed
from the shared interface. Failure is always true; the mapped-comparator test
fixture now returns inequality instead of equality to preserve its failure event.
Other declaration callers were migrated, including examples and GPU tests.

Validation:
- Workspace release library-test compilation passed both without GPU features and
  with `MXX_GPU_BACKEND=cuda --features gpu`, without warnings.
- Targeted unit tests: 11 DSL protocol/export, 18 bundle validation, 2 IR Lean
  exporter, and 1 DIO2 comparison regression passed.
- The DIO2 regression builds graphs only. For both `None` and `Some(128)` failure
  bounds, `Claim.lean` is byte-identical between the concise constructor and the
  previous explicit endpoint wiring. The exporter change only updates field paths.
- CUDA workspace all-target type checking passed, including integration-test and
  example callers. It reports two existing test-only unused imports in
  `dio2/step.rs` (`BTreeMap` and `PolyParams`) in the non-test library build.
- Formatting and diff checks passed. No GPU execution, integration test execution,
  HIP compilation, or standalone excluded `crates/we` build was performed.

Logs: `/tmp/comparison-workspace-build2.log`, `/tmp/comparison-cuda-build.log`,
`/tmp/comparison-all-targets.log`, `/tmp/comparison-protocol-tests.log`,
`/tmp/comparison-bundle-tests.log`, `/tmp/comparison-export-tests.log`, and
`/tmp/comparison-dio2-test.log`. Export regression artifacts are written under
`test_data/dio2_comparison/` with a fresh directory per run.

## Merge preparation checkpoint (2026-10-20)

This checkpoint is **not merge acceptance**. No merge was performed.

- Release PRF key layouts immediately after extracting owned selector/table data,
  before growing accumulated input arrays. No measured RAM saving is claimed yet.
- Share the GPU implementation registry across cloned region plans using `Arc`;
  registration uses copy-on-write. The focused regression verifies both sharing
  and stable IDs when either clone registers a new implementation (1 passed).
- The round-trip gate accepts actual LWR dimension/support overrides and an exact
  CRT-basis range, plus an optional average failure exponent and optional existing
  per-value statistical hiding threshold. The requested adversary model allows
  at most `2^100` observed random values. No additional observation-count margin
  is imposed. This numerical gate does not prove the security reduction under
  that model. The production search now fails if no configuration meets both
  its noise and lattice targets, while continuing past rejected configurations.
- A successful GPU evaluation exports the average correctness statement from its
  actual selected parameters and recorded graphs to its retained file-store run
  directory. Statement export is not proof acceptance.

The CUDA release build passed without warnings. Final DIO2 unit checks passed
(26 passed, 1 production-search test ignored, 2 GPU tests filtered out). Four
admission regressions passed: zero failure exponent rejected, zero statistical
threshold rejected, insufficient toy smudging rejected, and the average-case toy
accepted. Logs are under `test_data/dio2-merge-validation/`.

The bounded local GPU trial uses n=4, four 60-bit primes, base bits 15, six levels,
positive encoding sigma 4, and automatic backend W/C selection. Reducing the
levels to four or five failed the existing exact-gadget admission check. The
first GPU attempt was intentionally cancelled after 159.88 seconds to incorporate
registry sharing; it is neither a pass nor an arithmetic failure. Its successor
is still pending at this checkpoint. Commands, source/binary hashes, VRAM samples,
and eventual exit status are retained in the `toy-final-*` files in that directory.

The fresh Lean export exposed two export/runtime-library gaps: an untyped integer
power exponent and missing centered-round-division semantics. These are repaired
without changing GPU arithmetic. The coefficient theorem and scaled rounding-error
bound typecheck and depend only on `propext`, `Classical.choice`, and `Quot.sound`.
The separate `simplified-average-toy-100` package is a graph-only n=8 fixture used
to validate the exporter; it is not the actual n=4 GPU-run certificate. Existing
stage-specific proof generators reject the new two-stage workflow (`online_0` is
absent). A proof of the complete current DIO2 claim remains outstanding; neither
primitive lemmas nor declaration typechecking discharge it.

The fixed production numerical gate (n=65536, 27x60-bit CRT, base bits 6, levels
64, PRF nu=1024/h=31/Q=256/P=32, smudge digits 306, sigma 4, failure exponent 100,
per-value hiding target 100, lattice target 100) passed in 1421.04 seconds with
exit status 0. Estimated lattice security was 105 bits for encodings and 104 bits
for root rows. Evidence: `test_data/dio2-merge-validation/production-admission.log`
and its `.exit` file. This is numerical parameter admission, not production GPU
execution, a complete security reduction, or a Lean proof. The separately running
AMD physical-planning job is unchanged by this merge-preparation work.

Subsequent statement validation completed: `lake build` in
`crates/io/lean/dio2/simplified-average-toy-100` succeeded (2731 jobs), including
`Claim` and all generated Facts modules. The complete application correctness
proof is still outstanding. This result validates the repaired export's typing,
not the truth of `GeneratedClaim.CorrectnessClaim`.

The local toy remained in CPU-side preparation for approximately 30 minutes with
RSS around 35.2 GiB and one CPU fully busy. A live stack could not be collected
because ptrace attachment was denied. This does not establish the hot function.
Inspection found that nested `CompiledGpuOp` bodies still used deep-copying
`Box` ownership, unlike the frozen AMD planning implementation. The same immutable
`Arc` body sharing is now ported here, with copy-on-write for scratch dependency
edits and an isolation regression test. Validation and an updated GPU round trip
are pending; no speedup or memory saving is claimed from this change yet. The
remote AMD binary and its in-progress measurements remain unchanged.

The shared-body isolation regression test and the rebuilt GPU round-trip binary
passed compilation. The first new invocation stopped before GPU execution because
the wrapper omitted Sage from PATH; its evidence is preserved under `toy-shared-*`.
The corrected invocation uses `toy-shared-v2-*` and has completed several measured
candidates. The earlier run used INFO logs, while the new run uses runtime DEBUG:
absence of earlier candidate logs cannot establish a candidate-time speedup.

A second metadata optimization ports suffix rollback for `PhysicalOwners`: loop
range widening removes only newly appended value IDs, rather than scanning all
owners retained by enclosing scopes. Allocation-view reverse indices are updated
for each removed owner. Its shared-view regression test passed, and the GPU round-trip test binary
rebuilt successfully. This change is not part of the currently running v2 binary
or the remote measurement; an end-to-end run on the final source is still needed.

Smaller toy configurations were checked without GPU execution before changing the
live trial: Q=2/P=2 fails the existing PRF profile gate; Q=4/P=2 fails exact
distribution representability; n=2 with Q=P=4 also fails exact distribution
representability. Logs are `toy-q2p2-admission.log`, `toy-q4p2-admission.log`, and
`toy-n2-admission.log` under `test_data/dio2-merge-validation/`. None of these
rejected configurations is used to claim a round-trip pass, and no admission
condition was weakened.

The v2 trial was intentionally stopped after 1880.60 seconds while preparing a
wider-wave candidate (last completed W=4/C=64); it is not a round-trip result.
Inspection identified materialized `BTreeSet` transitive ancestors in body scratch
planning, with quadratic reachable-pair storage on long dependency chains. The
representation is now packed into bit rows, preserving exact reachability; empty
rows allocate nothing and other rows stop at their highest direct predecessor.
Reference DFS tests cover disconnected, chain, branching, and dense DAGs across
word boundaries, plus rejection of non-topological dependencies. Existing scratch
reuse tests continue to check all terminal readers. Final-source validation and
GPU timing are pending. DEBUG phase timings now distinguish physical lowering,
scratch planning, and native region construction. The remote AMD run is unchanged.

### Ordered scratch placement follow-up

The shared backend scratch packer now retains placements in address order. It
filters overlapping lifetimes directly, avoiding a temporary busy-range vector
and repeated sorting for each allocation. Allocation ordering, first-fit gap
selection, device separation, and lifetime predicates are unchanged. This does
not alter the frozen AMD planning binary currently under observation.

Validation: `MXX_GPU_BACKEND=cuda cargo test -r -p mxx-backends --features gpu --lib scratch -- --nocapture`
passed 5 tests with 4 device tests ignored; log: `/tmp/dio2-scratch-packing-tests.log`.
An isolated comparison against the original repository packer matched offsets
and capacities in 100 randomly generated cases. A 4,000-item all-overlapping
microbenchmark measured 21.580 ms before and 7.755 ms after in one run. This is
not an end-to-end planning speedup measurement. The `toy-bitset` run was
intentionally terminated after 1,527.414 seconds while planning W=8 scratch;
exit -15 is not a decoding failure. The `toy-ordered-packing` run uses the new
binary with the same toy parameters and automatic concurrency selection.
Its W=2/C=64 scratch stage took 8.408 seconds versus 21.089 seconds before;
W=4/C=64 took 107.305 seconds versus 281.733 seconds before. These are individual
stage measurements, not completed round-trip timings. Exact source identities,
raw log events, and comparisons are retained under
`test_data/dio2-merge-validation/ordered-packing-stage-comparison.json` and the
corresponding run prefixes. Final-source GPU round-trip validation remains pending.

### Conservative lifetime index for scratch packing

The root scratch packer now indexes already placed allocations by conservative
inclusive region bounds. Disjoint bounds skip the exact overlap predicate;
remaining candidates use the existing predicate and sorted first-fit ranges.
All four root packing alternatives use the index, including the lifetime-priority
permutation. Nested body DAG packing retains the unindexed implementation because
linear operation intervals alone do not establish DAG ordering.

The index uses linear metadata storage. Dense overlapping lifetimes can still
require quadratic comparisons; this change targets the large collection of
allocations in disjoint regions without changing layout selection or device/host
placement. The randomized regression compares exact offsets and capacities with
the existing unindexed implementation, including widened bounds and several
devices. A 4,096-disjoint-lifetime regression verifies no overlap-predicate calls.

`MXX_GPU_BACKEND=cuda cargo test -r -p mxx-backends --features gpu --lib scratch -- --nocapture`
passed 7 tests, with 4 GPU device tests ignored; log `/tmp/dio2-scratch-index-tests.log`.
A standalone 12,000-allocation/1,500-region comparison retained identical placement
and measured 53.088 ms unindexed versus 1.665 ms indexed in one run. This is not
end-to-end GPU validation. The `toy-ordered-packing` run was intentionally
terminated after 2,227.759 seconds with W=8 scratch planning still active. The
updated round-trip binary built successfully and is running as
`toy-indexed-packing`, with unchanged parameters and automatic concurrency.
Final round-trip acceptance remains pending. The AMD production binary remains
unchanged.

## Indexed scratch placement GPU round trip (2026-10-20)

The local GPU run recorded in
`test_data/dio2-merge-validation/toy-indexed-packing-round-trip.log` passed
`test_gpu_dio2_bounded_round_trip`: one test passed, no failures, exit code 0.
The complete runner took 4,534.280570 seconds. The checked input was
`[[false], [true]]`, with actual and expected outputs both equal to 1.
This supersedes the pending status of the indexed-packing trial above.

| Stage | Planning seconds | Execution seconds | I/O-inclusive predicted execution seconds |
| --- | ---: | ---: | ---: |
| Obfuscation | 1701.242 | 1312.080 | 1308.727 |
| Evaluation | 1196.408 | 311.560 | 381.125 |

These are measurements from one toy run, not production runtime estimates.
The complete run still exceeds the desired 30-minute iteration time.

The actual generated claim from
`crates/io/test_data/gpu_round_trip/run-368aefcd16aaf732/claim-input-2`
is preserved unchanged in
`crates/io/lean/dio2/simplified-gpu-roundtrip-100/generated`.
Running `lake build` from that package completed successfully (2,738 jobs).
This establishes type checking of the generated statement and facts; it does
not prove `GeneratedClaim.CorrectnessClaim`. A complete correctness proof and
AMD production planning completion remain outstanding. No merge has been performed.


## Final runtime cleanup and merge-preparation checks (2026-10-20)

Scope: `codex/dio2-simplification`. The requested scratch-placement optimization
is already connected in this branch: all four root packings (joint, lifetime
priority, graph-only, and host-arena-only) use conservative lifetime bounds and
retain the exact overlap predicate. Nested body DAG packing deliberately passes
no interval index, because linear intervals do not establish DAG ordering.
The index remains linear in metadata storage; dense overlap can still require
quadratic comparisons. No additional scratch algorithm change was needed.

The only runtime cleanup in this final pass removes temporary phase timers and
DEBUG messages from `crates/backends/src/gpu_runtime_direct.rs`. It changes no
arithmetic, scheduling, resource ownership, allocation, or parameter admission.
All ten source hashes recorded by the passing indexed-packing GPU run matched
before cleanup. Nine still match afterward; only that runtime file differs by
seven removed diagnostic blocks. Evidence is retained in
`test_data/dio2-merge-validation/final-source-comparison.json` and
`runtime-diagnostics-removed.json`. The successful 4534.280570-second GPU run
therefore remains applicable to the semantic path. It was not repeated solely
for logging removal; its duration still exceeds the desired 30 minutes.

Final checks:

- `cargo +nightly fmt --all` and `git diff --check`: passed.
- `MXX_GPU_BACKEND=cuda cargo test -r --workspace --lib --features gpu --no-run`:
  passed, warning-free, 154 seconds.
- `cargo test -r --workspace --lib --no-run`: passed, warning-free, 48.91 seconds.
- Rebuilt CUDA library test binary, filters `scratch`,
  `test_region_registry_preserves_ids_when_a_clone_registers`,
  `test_region_body_dependency_edit_preserves_other_programs`, and
  `test_gpu_physical_owners_truncate_preserves_shared_views`: 10 metadata tests
  passed, no failures. Four device tests matched by `scratch` remained ignored;
  these checks do not establish additional device execution.

The final compile logs/exit files and metadata test logs are retained under
`test_data/dio2-merge-validation/final-*`. HIP compilation was not performed:
`hipcc` is absent locally. No remote job was stopped, restarted, or changed.

The original production admission evidence was located and inspected at
`test_data/dio2-merge-validation/production-admission.log` and `.exit`: exit 0,
1421.04 seconds, estimated encoding/root-row security 105/104 bits against 100.
The source invokes the external `lattice-estimator-cli`, rejects missing/failed
or nonpositive estimates, and requires both estimates to pass. The fixed
parameters and existing optional per-value statistical threshold remain
unchanged. The adversary model permits at most `2^100` observed random values;
no aggregate observation-count penalty was added. This is numerical admission,
not a complete security reduction or production GPU execution.

Runtime cleanup and local CUDA validation are complete for this scope. Full
merge acceptance remains blocked by the actual application correctness proof
and the separately owned AMD production validation; HIP compilation is also
unverified locally. The complete toy run did not meet the requested iteration
time. No commit or merge was performed, and pre-existing dirty/untracked work
was preserved.


## Structural probe cache validation (2026-10-20)

Historical policy (superseded by the descending search below): the C sweep stopped after the first non-improving candidate (20% threshold),
so two feasible candidates suffice when the narrower one does not improve by
more than 20%. The W sweep retains its prior thresholds and stops on rejection.

The runtime now shares raw one/two-iteration structural probe averages between
runtime instances and graphs within one process. Static loop production counts
are reapplied through the existing nested-loop estimator, rather than reusing
an estimate computed for another count. Complete region keys include static
loop counts. Only subgraph kernels actually referenced by the region enter its
key; registration indices and unrelated registrations are not work identities.
Referenced kernel build identities, parameters and entry points remain relevant.

The shared cache is bounded to 65,536 scalar entries, retains no GPU owners,
and is namespaced by physical GPU mapping, UUID, driver/runtime/context/build
identity and executable-residency mode. Only completed batches publish measured
averages; warmups are excluded and measurement repetitions remain independent
on cache misses. A changed parallel DAG or launch shape is still measured.
This is not a model that extrapolates arbitrary W values, nor a decomposition
of a changed region into individually cached operations. Cache persistence
across processes and full production planning speedup are not established.

Validation on the local RTX 4080 SUPER (driver 580.178.04, CUDA 13.1.80):

- CUDA release backend library build and `test_probe_cache`: passed, warning-free.
- Two new GPU regression tests: passed with ring dimension 32 and 4 columns.
- All ten ignored `gpu_runtime::sampling_tests::` GPU tests, default parameters:
  three repetitions, 30 passes, zero failures; wall times 1.502, 1.444 and 1.462
  seconds for the complete test invocations. These include cross-graph loop-count
  reuse without GPU launches, referenced-kernel invalidation, concurrent sibling
  probes, three-level timing comparison and control restoration.
- `cargo +nightly fmt --all` and `git diff --check`: passed.

Logs and source hashes: `test_data/dio2-merge-validation/probe-cache-*`.
These changes supersede the earlier final source snapshot. The 75-minute toy
round trip has not been repeated for this cache change; this is focused GPU
sampling validation, not a new end-to-end result. HIP remains unverified locally.
The frozen AMD production job was not modified or restarted. No merge performed.


## Descending candidate search (2026-10-20)

The user's latest search policy supersedes the earlier C-only 20% stopping rule.
Start at maximum `(W,C)`, halve W (rounding up) to one while retaining maximum C,
then halve C to one at W=1. Reject infeasible candidates and continue downward.
Compare consecutive successful measured scores: stop when the absolute difference
is strictly below 25% of the previous score. Exactly 25% continues; two zero
scores stop. Failures and non-finite/negative scores do not become comparison
points. Keep the first feasible measured candidate, prioritizing C over W,
including if the full search path finishes without a plateau. This selection
policy is deliberately not a minimum-runtime search.

Whole-candidate C-width extrapolation was removed from this path so the stop
rule uses measured probes, with compatible cached probes still reusable. The
runtime still performs the selected candidate's final physical rebuild.

Before first-fit scratch packing, a cheap interval sweep bounds arena residency;
the largest individual graph allocation supplies another conservative bound.
The bounds are combined by maximum, not addition, because arenas and graph
allocations may legally share storage at different times. Candidates exceeding
free memory or the configured device-memory fraction are rejected before packing.
Exact packed-pool sizes are admitted again before allocating any pool. Lowering
and some persistent allocations still precede this gate; it is not an allocation-
free whole-program memory predictor.

Validation: warning-free CUDA release backend library build; five candidate tests,
one memory-admission lower-bound test, and scratch metadata tests passed. The ten
GPU sampling tests passed three times (30/30); the existing automatic planning
and node-profile execution GPU regression also passed. Formatting and diff checks
passed. Logs: `test_data/dio2-merge-validation/descending-*`.
No full toy rerun or HIP run is claimed for this search change. The running AMD
binary was preserved. The source archive prepared before this change is superseded
and must not be used as its validation/deployment snapshot.
