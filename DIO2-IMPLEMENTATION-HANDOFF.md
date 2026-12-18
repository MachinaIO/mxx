# Current outcome: local CUDA acceptance passed (2026-10-19)

The task's fresh three-step semantic round trip PASSED, exit0, actual0=expected0,
initial1/x010/y101, two refreshes and final decode. Full wall2977.060s (49.62min),
obfuscation1505.415s, evaluation1470.519s. Sampled device peak6278MiB,
986 samples at nominal3s intervals. Local RTX4080SUPER; no CPU crypto fallback.

Final source patch SHA256:
0c51e9ae464d66bbc90aa51182cecf6cbe1ecc39710cc2eb40f3c8e5f9e75e07
Final integration binary SHA256:
9303859b58b959232ad577fe7b4983b6e1038a5dbe8d993ec8cc0838042970cd
Base edeb06825b1def9fb363a474ccdb958f11f15d03, branch codex/dio2-simplification.
Current tracked diff matches the executed patch. No code edits since that run.

Evidence root /tmp/dio2-simplification-evidence; machine-readable final report
acceptance-result.json; full run20261019T070927Z-test_gpu_dio2_three_step_round_trip.
Exact command, metadata and hashes are in the validation document's Final acceptance.
Authoritative session62411 exit0 collected; watcher14891 exited0. Decoder-key
agreement075939Z passed0.665s on same final binary. GPU process list empty;
reservation explicitly RELEASED to parent. No job/watcher of ours remains.

Three final backend regressions each passed300/300 (900 total,0 failures):
import readiness142.334s, captured Zip104.163s, indirect carry113.472s.
CPU/CUDAworkspace lib compile gates warning-free; io CUDA all-target check passes;
13 lightweight graph/binding/noise tests pass; nightly fmt and diff checks pass.
The old oversized-PRF unit test was corrected to declare its actual output.
HIP this worktree remains UNVERIFIED (no local compiler). Parent AMD changes
are separate and UNMERGED, requiring integration gates later. No production run,
security acceptance, commit, push or merge. All historical failed evidence kept.

Confirmed root cause: sequential-body import-template relocation omitted
wave.indexed_imports rebasing; captured-base Zip waves read prime0 repeatedly.
Permanent small negative regression fails on old code; patched version passes.
Related backend fixes preserve allocation-identity/indirect-read readiness and
in-place carry safety without blanket synchronization. Temporary diagnostic
branches/module removed; frozen diagnostic sources remain outside worktree.

Historical chronological work log follows; its old pending statuses are superseded.

---

# DIO2 simplification implementation (in progress)

Worktree `/tmp/mxx-dio2-simplification`, branch `codex/dio2-simplification`, base
`edeb06825`. The original worktree remains untouched; its 12-file formatting patch
and accepted Japanese plan were copied here.

GPU ownership remains with parent job. Do not run GPU until parent releases it.
Heavy execution and round trips MUST use LOCAL RTX4080SUPER, never CPU/remote AMD.
No runtime validation has been performed yet.

Completed edits so far (not yet compiled):
- Corrected §8 specification to fixed Q0 / first-prime output contract before implementation.
- Consolidated StreamingFunction's body callbacks and validated rows; removed StepData/StepProgram.
- Moved generic key/row carrier operations into existing exponent-lut rows module.
  This is a move, not a claimed reduction.
- Introduced shared low-level centered unmask and connected both existing exponent-lut
  output/refresh decoders and dio2 output/refresh decoding. Static/Dynamic admission unchanged.
- Replaced StepRows/StepRowsValue/InitialRowsValue with existing Vec/Family graph values,
  singleton scalar families, and (groups, hint, labels) loop state.

Remaining: finish shared refresh arithmetic/PRF connection, remove redundant plan/material
wrappers, simplify execution ownership/file structure, align noise/claim, targeted CPU/build
checks then coordinated local CUDA toy round trips with rebuilt binary and durable logs.

## Latest verified checkpoint

`cargo check -p mxx-io --tests` passes warning-free after removal of
ChainKeys, KindMaterial, NextStep, Part, StepData, StepProgram, StepRows and the
two row-state aliases. KindMaterial now uses existing StageArtifacts ownership.
Additional changes since that check add symbolic decoder-key agreement coverage
and a new three-step GPU test; CUDA release build currently in progress.

Proposed local CUDA gate (requires parent GPU release):
```
MXX_GPU_BACKEND=cuda MXX_GPU_MAX_PARALLEL_INSTANCES=1 RUST_LOG=debug \
  <fresh gpu_round_trip executable> --exact test_gpu_dio2_three_step_round_trip --nocapture
```
Defaults: n4, six 60-bit primes, gadget base30, six levels, Q=P4,
smudge1, trapdoor sigma4. Two internal refreshes, chunks 0/1/0, final decode.
Initial state1 distinguishes the initial private encoding of one from the state.
All crypto randomness remains sampled each run. Original exhaustive two-step
GPU test remains and still checks all four evaluator inputs.

The prior C48 value was a planner selection, not an environment override.
Leave automatic C and default I/O waves intact. Prior measured two-step CUDA
baseline: obfuscation880.829661518s, first evaluation657.285377308s.
The three-step gate may take more than30min; no new timing has been measured.
Toy smudge1 correctness is not hiding/security acceptance.

Not yet completed: ChainProgram, ChainOutputs, StepPlan, Targets, Compose,
Obfuscator/Evaluator elimination and final file consolidation. Do not call the
entire accepted plan complete based on the intermediate migration.

## Subsequent consolidation

- Targets removed; target callbacks are local to the component lane.
- Evaluator removed; Dio2 owns direct loop graph construction and one generic
  evaluate_step lowering method. Concrete roots remain step/chunk dependent.
- Common centered_decode now owns centering plus modulus switching for existing
  exponent-lut refresh/final callers and dio2 final output. decode_refresh_residues
  owns dio2 CRT unmask/recombination and bounded reduction in exponent-lut.
- Latest cargo check -p mxx-io --tests passes warning-free.
- Prior CUDA release checkpoint build5 passed. Scalar carrier canonical agreement,
  function tests, and graph-size test passed. Graph counts [4963,18654] were equal
  across both parameter sizes. No GPU run yet.
- Current CUDA build6 is rebuilding subsequent decoder/evaluator changes;
  log /tmp/dio2-simplification-cuda-build6.log.
- Checkpoint GPU binary/source are preserved under
  /tmp/dio2-simplification-evidence with exact hashes in the parent handoff.
  That checkpoint predates evaluator removal and decode_refresh_residues extraction.
- Still unfinished: ChainProgram, ChainOutputs, StepPlan, Compose, Obfuscator,
  remaining execution/file consolidation, full noise/claim declaration unification.

## Checkpoint 6 and subsequent placement extraction

Checkpoint6 CUDA release build passed warning-free. Binary:
`/tmp/dio2-simplification-evidence/gpu_round_trip-checkpoint6`, SHA256
`91956f2c97457e043d68cdab965024e1720a1a612016f9320d9edf06b5efce0b`.
Source patch: `/tmp/dio2-simplification-evidence/source-checkpoint6.patch`, SHA256
`7d32f568e9718212b53f2211897ee7a6198c08cc11460de83eb96f69941ae4a4`.
Graph-size regression on this checkpoint passed: [4963,18649] for both sizes.

After checkpoint6, `refresh::place_sample_columns` replaces dio2's placed_row and
also replaces the duplicate coefficient placement in common FreshNoiseProgram.
The common primitive validates member count and retains lazy indexed packing,
including interleaved PRF members versus digit-major output columns. `cargo check
-p mxx-io --tests` passes. Build7 is rebuilding this current source for CUDA.

Architectural caveat: existing high-level RefreshDeclaration admits a single LUT
target and binary mask, and owns mod-drop child chains. Its admission cannot be
silently reused for signed-mask, multi-target fixed-Q0 dio2. Current migration
shares low-level operations but still must finish the common declaration boundary
and remove ChainProgram/ChainOutputs/StepPlan/Compose, rather than merely move them.

Checkpoint7 includes placement extraction and compiled warning-free. Binary:
`/tmp/dio2-simplification-evidence/gpu_round_trip-checkpoint7`, SHA256
`d72a5fb89118def9398e3b05bea7509bebfea4df000ab8ba75c6242cb29f2ccb`.
Patch: `/tmp/dio2-simplification-evidence/source-checkpoint7.patch`, SHA256
`17497bb3b7d07e1468d54ae57227cc5a821e086af12b143bbc1bc357e6a4e54e`.
Graph-only tests passed: shared smudge output, stable graph node count
([4963,18649] for both sizes), Program identity independent of instance, scalar
key/row carrier canonical subexpressions. No GPU work executed as of this entry.
Workspace CUDA lib compile gate started, log /tmp/dio2-workspace-cuda-build.log.

## Runtime reservation and active intermediate gate

Parent released sole GPU reservation after remote AMD exit124 (3h guard).
Local checkpoint7 key agreement passed exit0, test0.90s/harness1.123s; numerical
comparisons cover two cofactor key rows and two multi-column smudge key rows.
Evidence: /tmp/dio2-simplification-evidence/20261018T164849Z-test_gpu_dio2_decoder_key_agreement.
VRAM3s sampling was too coarse to establish this subsecond test's peak.

Checkpoint7 three-step round trip is ACTIVE, tool session34234, host harness PID
1661070, test PID1661108. Evidence:
/tmp/dio2-simplification-evidence/20261018T164916Z-test_gpu_dio2_three_step_round_trip.
Use SAME session and log; do not restart. Sandboxed ps cannot see host PIDs;
authoritative escalated ps and nvidia-smi confirmed1661108 alive with1754MiB.
Parent retains no other GPU job and plans a12h remote retry only AFTER reservation
release. Notify parent when the local test terminates and release is safe.

## Current implementation beyond checkpoint7

Parent explicitly directs completing the full accepted plan, including necessary
minimal common fixed-Q0 API/descriptor extensions. No new user permission needed.

- Added builder-issued OutputId and declare_output. Existing finish outputs append
  after explicit declarations; no source body semantics changed by typed handles.
- Updated io output connections, retargeting and noise consumers to typed handles.
- Added common SmudgeDeclaration and NoiseRefreshDeclaration in existing
  refresh module. These actually construct PRFs, packed output declarations and
  sampler bindings (not just renamed io metadata). Fresh noise remains shared
  across primes. Signed-mask multi-target low-level contract explicitly makes no
  inherited binary-mask/single-LUT security claim.
- ChainProgram now owns these declarations instead of separate sigma/cbd/smudge
  PRFs and representative smudge ranges. Removed duplicate crypto handles from
  ChainOutputs. Common declarations own those handles and the PRF event ranges.
- Common declarations also own lazy smudge evaluation and fresh-term block layout
  through methods in rns_bgg/refresh; io supplies deferred block lowering only.
- CUDA cargo check --tests passed after declaration construction was connected;
  subsequent arithmetic methods not yet built. Do not treat checkpoint7 GPU test
  as validation of these newer declaration changes.
- Workspace CUDA lib --no-run completed exit0 but found two unused imports in
  rns_bgg/rows.rs tests. Those are removed in newer source; warning-free broad
  gate still needs rerun after final implementation.

Remaining major work: genuinely finish common output/binding ownership and target
contract, remove ChainProgram/ChainOutputs/StepPlan/Compose/Obfuscator, align
noise/claim from the same declaration, file consolidation, final rebuild/runtime.
Do not merely rename/move these remaining wrappers to exponent-lut.

## Ownership checkpoint after checkpoint7 (2026-10-18)

- ChainOutputs and ChainProgram are removed. Typed OutputId feedback lives in
  existing Program input declarations; named RHS/data bindings live in Program.
  Direct Program plus common OutputDeclaration are owned by StageArtifacts.
- Common OutputDeclaration owns refresh versus final decoder declarations,
  sampler enumeration and deferred output set. Common RnsBggNoiseRefresh owns
  key/row lowering connection, fixed-Q0 validation, mask, refresh arithmetic and
  final cofactor decoder arithmetic. No application target taxonomy moved there.
- io Compose removed. Application target selection and row reassembly are ordinary
  functions in compose.rs, to be placed in step.rs after further cleanup.
- Obfuscator removed. Its locals and builder closures live in the Dio2 execution
  method, preserving singleton initial publication and one shared anchor. No new
  context/plan wrapper replaces it. Evaluator was removed previously.
- LabelProducts owns shared hashed-column graph handles created outside loops.
- CUDA cargo check -p mxx-io --tests --features gpu passed on current ownership
  connection, log /tmp/dio2-ownership-check.log (one unused loop variable then
  removed). cargo +nightly fmt --all completed. These changes are newer than the
  frozen checkpoint7 GPU executable and NOT covered by that runtime result.

Remaining: StepPlan and duplicate Target role taxonomy removal; generic declaration
validation/tests and final noise/claim alignment; meaningful file consolidation and
rustdoc cleanup; full checks and fresh local GPU round trip in coordinated slot.
The active checkpoint7 GPU session is34234; last seen evaluation runtime-carry
publication17:16:20 UTC. Parent must receive terminal and cleanup before releasing
GPU reservation. Parent has a waiting12h AMD planning job, not yet launched.

## Complete structural connection (before final runtime validation)

All requested wrappers now removed: StepPlan, ChainProgram, ChainOutputs, ChainKeys,
KindMaterial, NextStep, Targets, Part, Compose, StepRows and its value wrappers,
StepData, StepProgram, Obfuscator and Evaluator. Target enum removed too; noise uses
RootObject plus member, with an explicit anchor case (not another role taxonomy).
No replacement Plan/Context wrapper. Three-step GPU result is still checkpoint7,
not this substantially newer source.

- Helpers are discovered once before declaration; existing Program encryption-input
  metadata exposes canonical helper automorphisms/families. RnsBggNoiseRefresh
  retains helper indices alongside its source workload. StepPlan was removed from
  persisted obfuscations, execution, Program construction and noise analysis.
- Physical dimensions come from parameters; sampler/output/part counts from the
  common fixed-output declaration. Noise's existing StepNoise context keeps mode
  and helper references, not a second shape plan. Typed feedback is in Program.
- Final layout is seven files: mod,function,step,scheme,noise,claim,test_support.
  step includes application target wiring; scheme includes execution/resource
  methods. scheme has about1590 implementation lines before tests, within builder
  guidance. This follows removal of duplicate arithmetic and wrapper state.
- Residency example updated to actual Program/declaration API; spec and Python
  generator commentary updated. Production parameter defaults unchanged.
- CUDA all-targets check passed warning-free after consolidation. New typed-output
  binding tests added (projection, identity, missing/ambiguous bindings); latest
  release unit build session12535/log /tmp/dio2-final-unit-build.log is running.
  A final helper-order/part-count assertion was added after starting this build,
  so verify it is included or rebuild before tests as needed.
- Need run fresh lightweight graph/unit checks, warning-free workspace CPU+CUDA
  lib no-run gates, final integration rebuild and fresh final-source CUDA test.
  No HIP backend selected. No GPU runtime additional jobs until parent coordination.

GPU session34234 is still checkpoint7 actual evaluation; I/O trial completed
650.096s, evaluation planning680.929s. Log last17:28:29 UTC. Parent awaits release
only after terminal+cleanup, for its prepared12h AMD production planner.
Final toy needs smaller admitted parameters: four primes alone is NOT admitted by
original285-bit worst-case bound/300-bit spacing. Candidate smaller PRF Q=P2 or
smaller base must keep full noise-fit assertion, three steps, both chunks,
intermediate refresh and final clear equality. Existing n4 algebraic admission
is lightweight; no CPU round trip or heavy simulation substitute permitted.

## Checkpoint7 terminal failure and current reservation (supersedes running notes)

The three-step local CUDA gate FAILED exit101 after2626.063439236s. Obfuscation
1311.542753275s; evaluation ended with Input("the decoded state is not a state").
Evidence: /tmp/dio2-simplification-evidence/20261018T164916Z-test_gpu_dio2_three_step_round_trip.
No clear equality was achieved. Device VRAM samples peaked at5930MiB (device total).
Session34234 collected; process absent and CUDA compute-app list empty. Parent now
owns GPU reservation (AMD session66359). Do not run any local GPU job until released.

The failing case is initial1, three steps, input0b010; random y was not printed on
failure. Preserve this three-step regression; a passing two-step test cannot replace
it. Backend carry metadata already alternates parity: reads iteration%2, writes
(iteration+1)%2, with a fresh per-execution production. Static artifact name reuse
alone is not evidence of aliasing. No backend defect established or fix made yet.

Latest consolidated CUDA all-target check and release io/exponent-lut unit build
passed warning-free. Fresh light typed-binding, scalar key, label transition,
Program identity, residency-graph and toy analytical admission tests passed.
The n4 six60 base30 Q=P4 toy has worst error285 bits versus spacing300. Q=P2 is
NOT valid for CBD(1); n2 cannot hold width4 state LUT. No smaller admitted runtime
configuration established. Final runtime validation remains blocked on diagnosis
and subsequent coordinated GPU slot, not considered complete.

## CPU-only diagnosis and additional gates

Frozen checkpoint7 source extracted to /tmp/dio2-checkpoint7-source. Its host loop
waits for each region; each wave exports and waits for scratch publication before
return. Constant-index carry member reads use selected imports on every invocation.
Ordinary hint/label copies have body-wide dependency barriers. No backend bug is
confirmed; do not apply blanket synchronization.

Added test_gpu_dio2_repeated_carry_bindings (not run): three iterations over five
row families, hint, labels, changing step/chunk hash domains; independently built
constant-index expected matrices are also computed on GPU. This isolates bindings
without cryptographic refresh. The original failed three-step test remains required.
Failure diagnostics now print y/input/expected before evaluation and preserve the
invalid decoded integer in Dio2Error::DecodedState.

CPU workspace release lib no-run passed warning-free51.22s, log
/tmp/dio2-final-workspace-cpu-build.log. CUDA counterpart session82873 is running,
log /tmp/dio2-final-workspace-cuda-build.log. Integration binary rebuild remains.
Light analytical sweep found four60/base15 admitted (error168,spacing180 bits),
five60/base20 admitted (208,240), five60/base24 admitted (239,240). Gadget columns
increase to16/15/13 versus12; no runtime improvement measured. Results in
/tmp/dio2-simplification-evidence/toy-admission-sweep.json.

## Full structural checkpoint ready for coordinated GPU diagnostics

CUDA workspace lib compile passed warning-free2m13s. Integration build confirmed
warning-free1m31s after related edits. Frozen binary:
/tmp/dio2-simplification-evidence/gpu_round_trip-full-structural-checkpoint
SHA2564e2ffa5a5df191e36e0e7d2bc938bfcc23dfcc1d4b692a56f011cd2e4d2e7372.
Frozen patch: source-full-structural-checkpoint.patch under same evidence directory,
SHA2568459ab31c99d9865150d9d5d262c8ee55bc465a0cc88e47cf7d109fa27d7d97d.
The patch includes a new declaration-only negative unit test being compiled in
session36306 (/tmp/dio2-fixed-contract-test.log); no production change after freeze.

First prepared GPU command (NOT launched; parent still owns reservation):
python3 /tmp/dio2-simplification-evidence/run_local_gpu.py /tmp/dio2-simplification-evidence/gpu_round_trip-full-structural-checkpoint test_gpu_dio2_repeated_carry_bindings --source-patch /tmp/dio2-simplification-evidence/source-full-structural-checkpoint.patch

The failed three-step cryptographic case must still pass after diagnosis. This
small binding diagnostic is not a substitute. Four60/base16 admitted with
error175/spacing180 bits; runtime remains unmeasured. No production parameters changed.
Rustdoc built with no broken references; existing private-item link warnings remain
(16 exponent-lut,3 io), including under --document-private-items.
Type-name audit across io+exponent-lut removed23 names from io, added10 in exponent-lut;
5 of those are moved carrier/associated/alias names, not net simplifications.
New shared contracts are SmudgeDeclaration,NoiseRefreshDeclaration,
OutputDeclaration,RnsBggNoiseRefresh,OutputId. This lexical audit counts aliases
and associated types, not just structs.

## Separate final-plaintext validation fix (newer than structural checkpoint)

Found that old decode_state maps the all-zero polynomial to state0. This makes a
historical expected0 equality insufficient to exclude zero; it does NOT establish
that any historical output was zero or explain checkpoint7's failure.

Spec8 explicitly rounds into the first-prime ring before interpreting a signed
monomial. Under its strict error bound, valid noisy rows round to exact monomial
coefficients. Added shared decoder::monomial_exponent: checks canonical residues
(one +1 or q-1, others0), requires stride alignment, returns -1 for invalid.
Canonical extraction range0..q-1 is enforced by gpu_physical_control's lowering.
Dio2 uses this after rounding; no constraint was placed on the noisy source row.
GPU-only diagnostic test_gpu_dio2_monomial_decoder_validation covers positive,
negative, zero-state, zero/multiterm/invalid coefficient/misaligned polynomials,
and a valid noisy source that rounds correctly. Prepared, not run.
Integration build session33889, log /tmp/dio2-decoder-validation-build.log.
Previous frozen binary is therefore NOT final-source decoder validation.
Fixed-Q0 boundary unit fixed_decoder_rejects_dropping_chains_and_missing_outputs
passed0.00s, build1m40s, log /tmp/dio2-fixed-contract-test.log.

Latest integration build warning-free1m31s. Ready binary:
/tmp/dio2-simplification-evidence/gpu_round_trip-decoder-validation-checkpoint
SHA2569c27e14c0000307e7fd14fb0763745e06100c2d851713a7e8dc2716e7f3a6df3.
Patch source-decoder-validation-checkpoint.patch:
SHA256387e1a420f04b8ee332fb5401c001de3e2c3520ae52e07c37f3830c909965d92.
First two tests after parent GPU release: test_gpu_dio2_monomial_decoder_validation,
then test_gpu_dio2_repeated_carry_bindings, via run_local_gpu.py binary test
--source-patch patch. Parent has exact paths and is still sole GPU owner.

Latest post-decoder-fix workspace release lib compilation passed warning-free:
CPU27.75s, CUDA2m 15s; logs /tmp/dio2-decoder-workspace-{cpu,cuda}-build.log.
Post-fix graph-shape gate passed3.70s, nodes4963/18669 for both parameter sets,
log /tmp/dio2-decoder-graph-shape.log. No runtime GPU acceptance yet.
Read crates/io/DIO2-SIMPLIFICATION-VALIDATION.md for current reading path,
ownership/branch/type audit and explicit outstanding acceptance.

## Local GPU work resumed by explicit user instruction

Parent lifted cross-host reservation wait for this task; AMD planning continues
independently. Keep local RTX4080SUPER jobs sequential.
Monomial validation passed exit0/harness0.665s (20261018T202913Z evidence).
Carry diagnostic initially failed CompileTimeIndex before GPU execution because
it used a runtime label in a compile-time polynomial constructor. Fixed the test
to lift runtime integers, rebuilt warning-free, and diagnostic passed exit0/0.665s
(20261018T203128Z). Neither result proves the cryptographic round trip.

Three-step crypto run currently active, session53812, harness1745332,test1745355:
MXX_IO_DIO2_PRIMES=4 MXX_IO_DIO2_BASE_BITS=15 python3 /tmp/dio2-simplification-evidence/run_local_gpu.py /tmp/dio2-simplification-evidence/gpu_round_trip-carry-lift-checkpoint test_gpu_dio2_three_step_round_trip --source-patch /tmp/dio2-simplification-evidence/source-carry-lift-checkpoint.patch
Evidence directory20261018T203147Z-test_gpu_dio2_three_step_round_trip.
Source SHA256f2bb64ce70ca779f6055d210a26b9bd00d9b4c95f24e647b1bcf0d726e010564;
binary SHA2562abd8ed1b64d7941832d4afeb1672c3b73e6f820f425cb737036d12a6b547135.
Case initial1,x010,y=[[true],[false],[true]]; clear transitions1→1→1→0.
Both refreshes and different chunks retained. Four60/base15 analytically admitted
168/180 bits; no runtime speed improvement claim yet. New monomial validity check
prevents zero plaintext from masquerading as legitimate state0.

While three-step session53812 continues, prepared (NOT run) a one-step actual
crypto roundtrip diagnostic, both chunks, to isolate final preprocessing/unmasking
from refresh. Build91234 passed; frozen gpu_round_trip-single-step-diagnostic,
source-single-step-diagnostic.patch and hashes in single-step-diagnostic.json
under evidence directory. Also preparing test_gpu_dio2_parallel_root_domains:
parallel instance/nested member root hashes versus constant-index keys, including
step and chunk monomials. Build session44253/log /tmp/dio2-parallel-domain-build.log.
No production edits after carry-lift checkpoint; additions are diagnostic tests.
Three-step PID1745355 was live at15:32, GPU29%,1790MiB; artifact publication had
advanced. Do not restart that job based on sandbox-limited process visibility.

Three-step session53812 obfuscation completed1226.686959489s; plan417469ms,
execute808590ms. Evaluation began20:52UTC; expected0 for recorded case.
No terminal/equality yet. Prepared parallel-root diagnostic latest frozen binary
gpu_round_trip-domain-diagnostics SHA256d471e1d88246bc655f4af026a0e2783a4ebf8a7a3dcda5f8171ecf468e6a9790,
source-domain-diagnostics.patch SHA25698239a4b37f130a7f26022ed1448d6e8693fae8445ff6e24d95d1c0a6dd47a16.
Build44253 passed; includes single-step crypto diagnostic too. Do not run until
53812 terminal. Source production code unchanged since running checkpoint.

## Second three-step failure and bounded isolation

Session53812 terminal exit101, wall2459.339799723s, DecodedState(-1).
Evaluation plan659477ms/execute569755ms; obfuscation1226.686959489s.
Case initial1,x010,y101,expected0; peak sampled device6112MiB.
Contexts destroyed, compute-apps empty. Evidence20261018T203147Z preserved.
This proves invalid final monomial, not its cause; not backend acceptance.

Frozen gpu_round_trip-isolation-diagnostics SHA2564ebb7d41ebc43a7792245db1183ba6d8e1e26e12f280509e671a3313b29348b7;
source-isolation-diagnostics.patch SHA25669c429195f3daf93ea855514b7fda36e08ea9f32751e1b1d2f5d533131459d76.
20261018T211352Z monomial test passed0.616s including former wide arithmetic
on all valid cases; no evidence that old integer formula explains failure.
20261018T211333Z parallel-root test failed admission on nested-family output,
not mismatched key values. Test changed to consume nested members within lane.
20261018T211402Z single-step test: obfuscation1.212625262s, then graph building
failed Input("a one-step function") because zero-count iterate builds body and
reads absent Refreshing material. Production fix now bypasses refresh loop for
steps==1. This is separate from unresolved three-step invalid plaintext.
Test optional Y_BITS records/reproduces a logical obfuscator case (random default).
Current build6730 began before one-step fix; MUST rebuild before freezing next binary.

Fresh one-step-fix binary cf64437e0315527c4226a60c372afb8bb2db86ba7b47c7f1dc927477467b10da,
patch1228e861dfa49d8150df665b36947ced4813be075b34099815bef636d51aa1d7.
20261018T211754Z parallel-root diagnostic PASS0.715s.
20261018T211802Z one-step crypto PASS4.169301258s total: obf1.201850633s,
xfalse actual1 expected1 eval1.290310662s; xtrue actual0 expected0 eval1.098869269s.
Initial1,ytrue fixed through MXX_IO_DIO2_Y_BITS=1. This isolates working final
preprocessing/unmask/decoder without refresh. Three-step failure not repaired.
Preparing GPU test_gpu_dio2_refresh_residue_reconstruction: random target times
selected cofactor plus unit noise, common centered rounding/CRT reconstruction,
compare exact target. Build1574 /tmp/dio2-residue-diagnostic-build.log active.

## Refresh isolation after arithmetic passes

GPU residue test20261018T212114Z PASS0.618s; exact refresh arithmetic with nested
part/prime/column reductions20261018T212416Z PASS0.615s. Frozen arithmetic binary
6d57d7c8811caa5165cf9a70cf885ae2c960c096fd3c669516515056dbdf673d,
source patch142547890b815cc25cbea842af4038237fcced20b5195e71fcf93d9f6a2e108e.
Current local GPU session64996 runs UNFIXED first-refresh bounded two-step case:
MXX_IO_DIO2_PRIMES=4 MXX_IO_DIO2_BASE_BITS=15 MXX_IO_DIO2_Y_BITS=1 python3 /tmp/dio2-simplification-evidence/run_local_gpu.py /tmp/dio2-simplification-evidence/gpu_round_trip-refresh-arithmetic test_gpu_dio2_bounded_round_trip --source-patch /tmp/dio2-simplification-evidence/source-refresh-arithmetic.patch
This is diagnostic, never replacement for required three-step success.

Concrete CBD declaration bug found in checkpoint7 and current code: placement
used sampler.prf().output() (exponent readout), bypassing sampler.output() (CBD
coefficient LUT). Fixed common place_sample_columns signature to accept explicit
output/member count, NoiseRefreshDeclaration and FreshNoiseProgram pass sampled
output; smudge passes coefficient-valued PRF output. Regression
refresh::tests::fresh_noise_columns_use_sampled_coefficients PASS0s, log
/tmp/dio2-cbd-placement-test.log (actual1test, earlierexactshortfilter0superseded).
Four-prime/base15 analytical admission still168/180bits,0.01s,
/tmp/dio2-cbd-fix-admission.log. This defect is NOT yet established as root cause.

Preparing actual encrypted sign-sampler + packed helper automorphism oracle test
and wide preimage B K=A test in gpu_round_trip.rs. All crypto on local GPU after
64996 terminal. Build42457 began before newest preimage test; rebuild/freeze
again after completion. Prior helper build66345 failed StdRng type; corrected
using seed53. No new diagnostics run since64996 launch.

Parent confirmed Wcap1 historical, not user fixed constraint. Future fixed-source
runs may use MXX_GPU_MAX_PARALLEL_INSTANCES=2, auto C/default trials and backend
admission maintained. Harness now respects supplied cap (defaults1). Running64996
untouched. Do not claim speed gain without measurement. No local concurrentGPUjobs.

Build85428 completed warning-free1m44s. Latest READY frozen binary (not run):
gpu_round_trip-cbd-fix-isolation SHA2566821197f8daf7a6f7ecbc0a8190025bd2630e130f3bc6a2a40ab12686955f873;
source-cbd-fix-isolation.patch SHA256114ab874cfe95041de66981cbd8d1f3981f0062d950253be3f915758e8d0f7a9.
Includes CBD placement fix, mask_sampler_and_helpers encrypted GPU oracle, and
refresh_preimage_equation (wide B K=A after transferred artifact publication/import).
Local GPU64996 still live: obfuscation860.670461433s, plan438196ms/execute421886ms;
evaluating x=[false,true] expected1, y=[true,false],initial1. No terminal yet.
CPU lightweight representative_targets_preserve_toy_noise_and_counts also passed
1test0.12s on fresh-CBD-fix lib binary; log/tmp/dio2-cbd-fix-representative-noise.log.
No source production edits since ready snapshot. No actual encrypted sampler or
wide-preimage GPU diagnostic run yet; they wait for64996 terminal. Prefer no CPU
build overlap during later measured acceptance (current timing includes concurrent
build activity; not a controlled speed comparison).

## First-refresh failure and isolated GPU equations

Session64996 collected exit101, wall1472.045714915s, DecodedState(-1).
Obfuscation860.670461433s; evaluation plan327663ms/execute280667ms.
Evidence20261018T212451Z, initial1,x=[false,true],y=[true,false],expected1.
This already fails after the first refresh; repeated body alias is not necessary.
Binary predates CBD placement fix. GPU contexts destroyed, compute-apps empty.
Current-source wide preimage publication/import B K=A diagnostic PASS:
20261018T214950Z-test_gpu_dio2_refresh_preimage_equation, exit0, approximately0.62s.
Encrypted mask/helper diagnostic20261018T215124Z failed during online GPU I/O
planning: runtime Zip base was not published. It used explicit family-member
outputs, unlike production packed helper sum_columns. Not a plaintext mismatch.
Diagnostic now uses individual scalar automorphism outputs to isolate sampler
arithmetic; rebuild needed. Its key generator now uses fresh OS randomness.

Local session35910 runs fixed-CBD first-refresh diagnostic, same four60/base15
and Y_BITS1, Wcap2 (historical run Wcap1), auto C/default trials retained:
MXX_GPU_MAX_PARALLEL_INSTANCES=2 MXX_IO_DIO2_PRIMES=4 MXX_IO_DIO2_BASE_BITS=15 MXX_IO_DIO2_Y_BITS=1 python3 /tmp/dio2-simplification-evidence/run_local_gpu.py /tmp/dio2-simplification-evidence/gpu_round_trip-cbd-fix-isolation test_gpu_dio2_bounded_round_trip --source-patch /tmp/dio2-simplification-evidence/source-cbd-fix-isolation.patch
Mandatory three-step regression remains unresolved. No claim CBD is root cause.

Revised scalar-helper diagnostic build63244 PASS warning-free1m44s.
Frozen source-scalar-helper.patch SHA2566f87a06fae54f2ae82b1045af3780746cdad4bc19f29cc2d6c7e0b2b1c223be3;
gpu_round_trip-scalar-helper SHA256cbf0f1962e83a9a95e316f3364d921b5e17fc0bd628156ef64633421bc2b40e0.
Only diagnostic changed since fixed-CBD source: use scalar automorphism LUT outputs
instead of explicit family-member outputs, and fresh random key generation.
Run next after35910 terminal; do not overlap localGPU jobs. Exact command:
MXX_IO_DIO2_PRIMES=4 MXX_IO_DIO2_BASE_BITS=15 python3 /tmp/dio2-simplification-evidence/run_local_gpu.py /tmp/dio2-simplification-evidence/gpu_round_trip-scalar-helper test_gpu_dio2_mask_sampler_and_helpers --source-patch /tmp/dio2-simplification-evidence/source-scalar-helper.patch

Session35910 fixed-CBD/Wcap2 obfuscation completed1045.274952761s;
planning535346ms/execution509303ms. Evaluation expected1 started22:09:20UTC.
Evidence20261018T215155Z-test_gpu_dio2_bounded_round_trip. No terminal yet.
Earlier failed first-refresh run20261018T212451Z sampled device peak6112MiB.
Wide preimage pass harness wall was0.664501177s (test/tool approximately0.62s);
its3-second VRAM sampler is too sparse to measure such a short GPU peak.

## Corrected CBD did not fix the first refresh

Session35910 collected exit101 after2128.540812881s; DecodedState(-1).
Obfuscation1045.274952761s, eval planning698311ms/execution381367ms.
Backend selectedW1,C64 for both stages despite cap2. This is not a speedup.
The CBD placement defect is real but insufficient to explain/repair invalid state.
Scalar-helper diagnostic20261018T222747Z also failed during online I/O planning
with runtime Zip base was not published (2.44s test). Explicit member outputs
were therefore not the cause. No localGPU job active after75433 terminal.

Bounded backend planning fix now in gpu_runtime_direct.rs: runtime Zip base,
like an existing Gather selector, may be produced/published by root operations
that the I/O trial models rather than executes. Trial imports already emulate
measured descriptor loads, so select representative member0 during the trial;
normal execution still reads and validates the published runtime base unchanged.
Added nonzero runtime-base regression to gpu_io_trial_tests.rs: plan before
producer artifacts exist, assert actual runtime Zip import presence, produce
and execute, verify selected offset members. No synchronization change or claim
that this explains the full roundtrip. Parent explicitly asked to unblock this
small diagnostic. Build session47767 compiles backendlib then integration oracle;
logs /tmp/dio2-zip-base-backend-build.log and /tmp/dio2-zip-base-oracle-build.log.
After successful fresh build freeze source/binaries, run backend regression and
scalar-helper oracle sequentially on localGPU. Three-step acceptance unresolved.

Zip-base backend compile47767 PASS1m53s; integrationcompilePASS1m40s warning-free.
Frozen source-zip-base-trial.patch SHA2560a400d4126c38b6d7a526d575c9731edb85c63de041535423db3da29c1e6caa0;
backends-zip-base-trial SHA256077db1ebc8dfe90cdfe492decb08d8af7b1c52fa82703c839a81c747d0621dee;
gpu_round_trip-zip-base-trial SHA256e2b1d593aece044fd8992ac48bc723e6c8c6d22b31a8815e90b5ec86557e96b7.
GPU regression exact name gpu_runtime::io_trial_tests::io_trial_plans_without_the_imported_artifacts_and_leaves_no_trial_data, --ignored:
3/3 PASS at20261018T223351Z,223505Z,223509Z (~0.30s each), including real nonzero
offset member equality and assertion runtime Zip-base imports exist.
Earlier223334Z used wrong gpu_runtime_direct module name and ran0tests; not evidence.
Harness now supports --ignored argument explicitly.
Encrypted scalar-helper oracle223410Z reached verification after successfulGPU
preprocess/encrypt/eval; rejected diagnostic chain mismatch outputlevel4 vs terminal5.
Changed its chain length to derived sampler output level+2, same as established
common sampler test contract. No plaintext mismatch observed yet.
Build25741 active, /tmp/dio2-oracle-terminal-build.log. Freeze fresh binary and run
oracle next (localGPU idle). The first-refresh invalid plaintext remains unresolved.

## Deferred encrypted oracle narrowed the remaining failure

Oracle-terminal binary/source frozen in evidence/oracle-terminal.json; scalar
mask + individual automorphisms PASS223718Z,2.64s, positive sign case.
Oracle-family froze410c5e0830e20158790aafa6a539ade54b103a937c50a2cfa8a32c74fb4cec41.
224134Z verified label0 all scalar/family outputs, then session descriptor conflict
on repeated encryption context. Diagnostic now uses fresh store/context per label.
First attempted dual eager/deferred lowering in one builder224506Z rejected its
RHS ownership contract beforeGPU. Replaced with one deferred online lowering and
an exact raw encryption-residual graph (zero-noise fixed-Q diagnostic), avoiding
terminal-output metadata constraints and duplicate lowering.

SUCCESS224917Z-test_gpu_dio2_mask_sampler_and_helpers: all4 labels, positive and
negative signed masks, actual lower_deferred and dynamically indexed packed-helper
blocks; every coefficient of both residual components equalszero.10.21s test.
Frozen source-oracle-exact.patch SHA256bc65800b0cdf43ef0a80c4992219aa88ebb17b0b31af0e139798b483142c6cd7;
gpu_round_trip-oracle-exact SHA256be7c50ec414e5436bcecf4924a852792d41adfbf0f49a256baf523aa1b32d7e9.
This does not exercise full application root aliases, target classification,
multiple-instance material selection, or full refresh CRT reconstruction.

New test_gpu_dio2_encrypted_refresh_component prepared: one component, prime0,
all gadget columns, real FixedRefresh/FixedSmudge declarations, generated key/data
bindings, deferred key/row composition, actual sampled trapdoor preimage, exact
old-mask hint, centered decoding, equality against (sigma,1)A_prime+CBD moduloq0.
Uses labelQ-1 to exercise negative signs/nonzero CBD. No CPUcrypto.
Build27162 active; log/tmp/dio2-encrypted-component-build.log. May need routine
compile/warning fixes. After fresh build freeze patch+binary and run locally with
four60/base15, defaultW1/autoC. No localGPU currently active. Full three-step
invalid-state root cause remains unresolved; no further long rerun started.

Continuation: encrypted refresh component GPU gates passed on local RTX4080SUPER.
- Zero target: 20261018T230042Z-test_gpu_dio2_encrypted_refresh_component, exit0,
  wall22.692972535s; all16 columns modulo prime0 equal (sigma,1)A_prime+CBD.
  source-encrypted-component.patch c35a77edc86f2e56b33fe60611db553dd3df72fd7a8617b1b9fcc5eeb812cc4b;
  binary aae3c1d2e1f751d0d36f1403f5eb34a9bfcf2a659bdc47c31b92d2be876ddc16.
- Nonzero target (the first component of the next-mask carrier):
  20261018T230439Z-test_gpu_dio2_encrypted_refresh_component, exit0;
  expected (sigma,1)A_prime-sigma*G+CBD moduloprime0, fullmatrix equality.
  source-encrypted-target.patch 4feac58928b754794102548b29097322e9da32fb9f9cd1ef04012f23639c63d1;
  binary16aa7e166fb5ddcc0b76faec3b98897621ce55d08b9680ee0baff9735139b835.
Both commands: MXX_IO_DIO2_PRIMES=4 MXX_IO_DIO2_BASE_BITS=15 python3
/tmp/dio2-simplification-evidence/run_local_gpu.py <frozenbinary>
test_gpu_dio2_encrypted_refresh_component --source-patch <frozenpatch>.
No full roundtrip bug fixed by these checks. Next bounded diagnostic adds actual
rooted chain step/hash domains, shared root input aliases, manually encoded root
rows and helper rows to the same nonzero-target component; pending build94082,
/tmp/dio2-rooted-component-build.log. GPU idle. Existing unrooted test preserved,
new test_gpu_dio2_rooted_refresh_component calls shared helper(rooted=true).

Rooted-component investigation (local GPU only):
- 20261018T230731Z-test_gpu_dio2_rooted_refresh_component failed equality22.43s,
  but diagnostic encoded PRF labels without profile stride. For n4/Q4 stride2,
  production already used the correct stride. Do not attribute this diagnostic
  mistake to the fullroundtrip defect.
- Corrected test 20261018T231247Z passed exit0,22.843772768s; all16 mask residual
  columns zero. source-rooted-stride.patch363a6cc205c003acbf923c5295610589531e45255e3cade3f384985a24d175ca;
  binary5932d05aa3a1c319477f5b1e727caac86e2f13bd2c685aa0fa85d07bf2a7acb3.
- Added actual CBD(1) input, helper and hint noise:
  20261018T231509Z-test_gpu_dio2_noisy_rooted_refresh_component PASS exit0,
  wall22.743824707s. Mask residual max88bits; centered refresh error max103bits,
  compared with180bit spacing. Exact decoded target equality remains required.
  source-noisy-component.patch92364c277ec497193f9fd1a29dd96903fac2df14ed2ab75e2966c878f92f46dc;
  binarya1efc082dd300cb337d360c9b019f84e42f50300aef57d81696636d88937e9d2.
These gates only isolate one target/prime; full application remains unsuccessful.

New test_gpu_dio2_rooted_material_instances composes two rooted preprocessing
instances, publishes flattened RHS/row families, reads both in reverse runtime
order via with_material_member, and asserts both raw output residuals zero.
Build7573 active, /tmp/dio2-material-instances-build.log. GPU idle after9072 exit0.
Use fresh frozen binary+patch, same4prime/base15 env, run newtest locally next.
No long fullroundtrip restarted. Potential compile fixes may be needed.

Material-instance test update:
- First new diagnostic232008Z failed CompileTimeIndex before onlineexecution:
  its expected-value oracle called expression() on a runtime integer. Corrected
  to lift_to_constant_polynomial; this was diagnostic setup, not backend failure.
- 20261018T232222Z-test_gpu_dio2_rooted_material_instances PASSED exit0,
  wall0.714566253s, both components of both instance outputs have exactzero
  residual, reading flattened RHS/rows in reverse runtime order.
  source-material-lift.patch6386ba15201c94a74c054794817a900829ff10ba2f8084a9f50c9f0df007219c;
  binary7902e5113e115402380ee5ec7d8f0b410aae8d2c755ae1a3e32e2bd6e3260190.

Next bounded gate test_gpu_dio2_encrypted_refresh_crt: extends shared encrypted
component helper to2declaredparts, selectsnonzero part1, samples preimages for
all4CRTprimes throughDSLparallel, uses production decode_refresh_residues and
asserts fullQ equality to (sigma,1)A_prime-sigmaG+fresh. Root aliases, input/hint
CBDnoise retained; prime0 raw residual still reports errorbits. Old component
variants retained with oneprime/part0. Build46806 active, logfile
/tmp/dio2-encrypted-crt-build.log; GPU idle. Freezefreshsource/binary then run
newtest with4primes/base15 locally. Full3step rootcause remains unresolved.

Full CRT encrypted component passed:
20261018T232508Z-test_gpu_dio2_encrypted_refresh_crt, exit0, wall62.039841401s.
Noisy rooted part1, all4prime preimages, production decode_refresh_residues,
fullQ matrix equality; mask88bits, prime0 rounding error103bits.
source-encrypted-crt.patch e765b8263cfc2e3c03677ff247fc84d887b85e1a7fd8415a9303b6e5872b456f;
binarydf9ec4d4c6a43bb4599f7dd4933105c86e9bb19babdea0af566e1f0229ab1969.

Application-boundary diagnosis in progress:
Moved the encrypted refresh component tests/helper from integration gpu_round_trip.rs
into NEW UNTRACKED crates/io/src/dio2/gpu_refresh_tests.rs, registered under
cfg(all(test,feature="gpu")) inmod.rs. They now are ignored GPU unit tests as
required byGPU.md, names dio2::gpu_refresh_tests::<test>. Integration3step and
otherdiagnostics retained. step::with_targets is pub(super) only to allow sibling
GPUunit test to exercise real application connection; no publicAPI addition.
Added test_gpu_dio2_application_refresh_target: real build_step and typedfeedback,
real rootinput tags and XBITS-derived key, selected step data and y RHS, actual
with_targets Key/Row paths for private targetpart0, allprime decode, expected
(sigma,1) A_next_private - t_bar G + fresh. Rootrows/noise remain GPU graphs.
Build20313 active: /tmp/dio2-application-target-build.log. First build82804 failed
simple movedanchor compileerror; fixedclone before20313. No GPU active.
After build: freeze libtestbinary mxx_io-<hash> fromcargooutput, append newmodule
using git diff --no-index /dev/null crates/io/src/dio2/gpu_refresh_tests.rs to the
tracked git diff --binary sourcepatch (plain git diff omits thisuntrackedcode!),
copynewmodule separately+hash, then run local harness exact
 dio2::gpu_refresh_tests::test_gpu_dio2_application_refresh_target --ignored
with4prime/base15 env. Frozenearlierbinaries unaffected. Full3step notyetpassing.

Application-target first configuration did NOT reach equality:
20261018T233324Z-dio2::gpu_refresh_tests::test_gpu_dio2_application_refresh_target,
exit101, wall329.930117372s; GPU resource admission failed for every W1/C64..1
candidate with native compile/binding OOM. This standalone diagnostic retained
all24parts' sampler material, unlike production's streamed outer instance graph.
This is a diagnostic resource failure, not reproduction of the invalid-state bug.
Frozen source-application-target.patch c1839c7ae4674b3f125f0aaade232a17b969f09629135d7a8088c402c0d73bd2
includes newmodule diff; binarymxx_io-application-target ddee978d3b440149fbd78d1c00e986c4ea8d87b0174b3627ab6e94d9757859cf.
PID1850441 terminated; session17940 collected terminal101.

Reduced application test prepared, build72715active /tmp/dio2-application-classes-build.log:
The exact same build_step/with_targets target classification now declares only
one decoder part and reuses its sampler for a selected target at a time. The
purpose is isolation of target/key/payload wiring, not validation of per-target
sampler independence (the separate commonpart1/allprime gate alreadypassed).
Test iterates target_part0..20 (bothcomponents private/public/state/labels/helpers),
selecting fresh part0 and using independently computed expected rootkey+payload
fromexisting function.clear, step.next_labels and PRFsample oracle. Anchor targets
notyetincluded. Expected helper sigma automorphisms and label exponents included.
Stoponfirstequalityfailure. GPUidle; afterfreshbuildfreeze newmoduleincludedpatch
and libtestbinary then run local exactsame unitfilter --ignored. Production code
unchanged except pub(super)with_targets visibility to let internalGPUtestsaccess.

Latest diagnosis (2026-10-19 UTC):
- Application target diagnostic passed all20 components, exit0,1028.789720325s,
  run20261018T234440Z-dio2::gpu_refresh_tests::test_gpu_dio2_application_refresh_target.
  One decoder sampler reused to isolate target wiring; does not prove per-part independence.
- Carrier dynamic selection passed (20261019T000315Z); rooted multiinstance
  material including exponent LUT passed (20261019T000507Z).
- Strengthened shared-anchor preimage diagnostic000345Z failed graph setup
  (unsupported nested matrix output), not equality. Current source fixes diagnostic
  to export only flattened Leaf preimages and derive expected keys online.
- Production refresh-key graph shape passed4.10s (11850 collected exit0).
  New GPU test test_gpu_dio2_production_refresh_round_trip uses actual3step
  obfuscation, probes stored B*K against online keys on bothchunks/eightparts,
  then actual roundtrip initial1,x010,y101. No actual fullrun yet.
- Integration build66142 inprogress /tmp/dio2-shared-preimage-fixed-build.log.
- New untracked gpu_refresh_tests.rs MUST be included in source snapshots via
  git diff --no-index --binary /dev/null in addition to tracked git diff.
- CBDfix alone did not resolve full roundtrip. Generic I/O trial Zipbase fix
  has3GPU regression passes but is not proven to cause original failure.

Shared flattened preimage diagnostic PASSED exit0 wall1.966250805s:
20261019T001506Z-test_gpu_dio2_refresh_preimage_equation.128members, singleton
shared trapdoor family, nested Leaf publication, online expected rootkeys.
Fresh CUDA integration andlib builds passed warningfree.
Current local GPU fullproduction-key/3step gate session95768:
MXX_GPU_MAX_PARALLEL_INSTANCES=2 MXX_IO_DIO2_PRIMES=4 MXX_IO_DIO2_BASE_BITS=15
python3 /tmp/dio2-simplification-evidence/run_local_gpu.py
/tmp/dio2-simplification-evidence/production-refresh-probe
dio2::gpu_refresh_tests::test_gpu_dio2_production_refresh_round_trip
--source-patch /tmp/dio2-simplification-evidence/source-production-refresh-probe.patch --ignored
Source232e90522c6146392b5dd5a344caa5a853a0a9d4c0309e10ea0281c6b09c32a5
Binaryc466433c0a3567473a0a94ece4ab20efbf88d0d2ad5df277c255de38bd927c63
No otherlocalGPU job. Parent AMD independent; do nottouch.

Fullgate PID1870975/harness1870960, session95768; logdirectory
20261019T001701Z-dio2::gpu_refresh_tests::test_gpu_dio2_production_refresh_round_trip.
At4m02s GPUcontext2974MiB; no outcome yet.
Prepared stronger application label diagnostic, CUDA build83592 passed.
New test dio2::gpu_refresh_tests::test_gpu_dio2_varied_label_targets (ignored)
selects6labelcomponents; application helper now uses distinct columnvalues1,2
while PRF public-coordinate column remains3, expected fromstep::next_labels.
Frozen mxx_io-varied-labels / source-varied-labels.patch, not yetexecuted.
Running fullgate source/binary unchanged.

Fullproduction-key gate milestone (session95768 stilllive):
Obfuscation1469.58333086s, plan531900ms, execute937059ms.
ALL16actual stored B*K versus online refresh-key comparisons PASSED, every
coefficientzero; chunks0/1,parts0,1,2,4,6,12,14,20,prime0. This excludes
those concrete key/anchor/material mismatches for thisrun, notallparts/primes
or row-carry correctness. Sameobfuscation nowactual3step evaluation inprogress.
No finaldecodedresult yet; do notlabelroundtripsuccess.
Parent reassertedcontinueuntil actual3stepsemantic success onlocalGPU.

Next diagnostic preparation (current95768 remains unchanged/live):
Added test-only immutable session snapshot save/restore to fullproductionprobe.
New default fullprobe saves checkpoint afterobfuscation; MXX_IO_DIO2_CHECKPOINT
canexplicitlyload diagnostic artifacts, with parameter/function/ProgramID checks.
Fresh finalacceptance MUSTunset thisenv and generatenew source artifacts.
New test_gpu_dio2_checkpoint_replay checks one-step actualGPU serialization flow,
not yetexecuted. Devdepsserde/serde_json added (Cargo.lock changed). No production
serialization API/type changes. Initialcompile failedbecause Program/declaration
notserde; resolvedby reconstructing sameProgram andcheckingID, storing existing
RnsPreprocess descriptor only. Freshbuild45002exit0; binary now7249a507009ba2d9.
Productionkeyprobe expandedto also compare bothlastdecoderkeys (2x1), total18.
GraphOnlyshape87129exit0. This is NEW source, existing fullrunfrozen old16probe.
Frozen newbinary mxx_io-checkpoint-final-keys, source-checkpoint-final-keys.patch.
Varied-label test previously frozen mxx_io-varied-labels stays available.

Parent explicitly approved nextcostly toy Wcap1; keepautoC/defaultI/Otrials.
Do notfixedW inproductionbackend. Current95768unchangedWcap2.
Evaluationplan completed1055.705991704s (log01:03:17UTC); selectedW1/C64.
W2candidateestimate565.964s vsW1~549.696s; W2trial took~246s betweenlogs,
not anend-to-end latencycomparison. Currentevaluationactualexecutioninprogress.
Checkpoint/finalkeyprobe freshsnapshot sourceb8eec0fe451055d8d2a52f3602c1aac7171e4bb37ab6818da9aa0453ad8e6aa4,
binary45e77de0eef4565949e37702f0bf764ba24fa7fe13b95164a7443f03609f02a8.
GraphOnlyexpanded18keys passed4.55s. Diagnostic snapshot/replay GPUunitpending.

Prepared anchor hint component diagnostic test_gpu_dio2_anchor_hint_components:
realwith_targets key/row paths, first2unpaddedanchorcomponents20/21, allCRT
preimages, expectedzero target andactualBsegment A_prime, CBDfreshretained.
Moved diagnostictrapdoorconstruction beforeexpectedA_prime; no productionchange.
Build55843passed. Frozen mxx_io-anchor-components / source-anchor-components.patch.
Includesvariedlabels andcheckpointreplay testsalso. None ofthese3newtestsGPUrunyet.
Current95768actualevaluationcontinues.

Actual production-key plus3step gate FAILED:
20261019T001701Z-dio2::gpu_refresh_tests::test_gpu_dio2_production_refresh_round_trip
exit101 wall3489.667057294s (58.16min), DecodedState(-1), expected0initial1x010y101.
Session95768collected; contexts destroyed; nvidia-smi computeapps empty.
ALL16key comparisons passed first. CBD+Zip-trialfixes stillinsufficient.
Obfuscation1469.58333086s (plan531900ms,execute937059ms), keyprobe
plan203214ms/execute40673ms, actualevaluationplan1055743ms/execute711401ms.
Peak sampledevice12784MiB (devicewide, notprocessallocation).
Startedlocalvariedlabels6components session7498 usingfrozenmxx_io-varied-labels
and source-varied-labels.patch, fourprimes/base15, Wcap1 defaultautoC.
Nextafterterminal: missinganchorhintcomponents frozenmxx_io-anchor-components
ifvariedlabelsdoesnotisolatecause; checkpointreplayunitpending.
For deeper rowdiagnosis ifbothpass, possible bounded n4 GPU oracle:
refreshmask is signpolynomial (16candidates), initialmask bits(16candidates).
Can identify maskfromhintB+smallnoise byGPU residualchecks andthen inspect
actualrefreshed state/public/helper rows againstknownrootkeys. Do notrunCPU
cryptocalculations orclaimbackendcausewithoutproof. Need exposeactualfirstrefresh
rows viaunithelper/evaluate_step (currentlyprivate) ifnecessary. This is only
a nextdiagnosisidea, notimplemented.

Varied-label first attempt7498 terminated101 before crypto (16.44s test):
callback called value.expression() on a runtime hash-selected index. Diagnostic
fixed to parallel family of monomial payloads with runtime .at(value), matching
production runtime lookup. Not evidence of round-trip cause. Build38116passed.
Rerun14334 uses mxx_io-label-family, source-label-family.patch SHA256
44058fb99a95cd122408bf81af74e4d07a4b920bf277043533a1e43a5ff6b026;
binary525017ae8f7858ea366e724d1c6a88d1978cdb7468c68143d7148340adc1a2ef.
Samefour60/base15 Wcap1 autoC, sixlabelcomponents. Anchor/checkpoint tests in
this same new binary can run after terminal14334.

Varied-label rerun14334 PASSED all6components, exit0 wall297.787088472s,
log20261019T012201Z-dio2::gpu_refresh_tests::test_gpu_dio2_varied_label_targets.
Checkpoint test012710Z failedbeforecrypto: additivefunction lackedstep row.
Fixedfixture with_step_row([1,0,1,0]); buildingnewbinary whileanchorjobruns.
Anchor diagnostic expandedall4components includinghashedpadding. Build18985passed.
Frozen source-anchor-all.patch f27567614588d1ed6cc924642c1ca46e24d6a90f0c5a025877dbed9edf0ddf40,
binarymxx_io-anchor-all938a000b5827e356000f111f2c6693263ad12247f395711220aec350303923de.
Localanchorjob session40466running, samefourprimebase15 Wcap1autoC.

Anchor40466 PASSED all4components includingpadding; exit0wall197.265186055s,
log20261019T012837Z-dio2::gpu_refresh_tests::test_gpu_dio2_anchor_hint_components.
Correctedcheckpointfixture32014 PASSED actualGPU save/drop/restore/evaluate,
log20261019T013233Z-dio2::gpu_refresh_tests::test_gpu_dio2_checkpoint_replay,
sourceee6528e9bab3499d3dedba8e24675a35e2b5fa0f8c6d50aa5d2c05012b966465,
binarye08d5348aaac0721b431ad5607b4289d9e34700af3289771860750b74be5b492.
Thisone-stepcheckpointcannotbeusedfor3stepduevalidatedfunctionmismatch.
Prepared firstactualrefresh boundary GPUtest: fresh3stepobfuscation+save OR
explicitcheckpointrestore; productionevaluate_step+next_rows, outputs onlystate
component1andhint+anchor. Subsequent tinyGPU graph tests16signmask candidates
andstate residual againstconcretenextrootkey andfirstclearstate. CBD1 bound
requiresuniquehintcandidate<=1bit andmatchingstate<=1bit. Build17232running.
NoGPUjobcurrentlyactive. evaluate_step visibilitypub(super) for testaccess.

Firstboundary cleanbuild28549 passedwarningfree. LaunchedlocalGPU72196:
MXX_IO_DIO2_PRIMES=4 MXX_IO_DIO2_BASE_BITS=15 MXX_GPU_MAX_PARALLEL_INSTANCES=1
python3 /tmp/dio2-simplification-evidence/run_local_gpu.py
/tmp/dio2-simplification-evidence/mxx_io-first-boundary
dio2::gpu_refresh_tests::test_gpu_dio2_first_refresh_boundary
--source-patch /tmp/dio2-simplification-evidence/source-first-boundary.patch --ignored
Frozen sourceca272c2bf36bfaa208a5019f0011c9674011f97ea0c854785071b23e42041379,
binary326dd5bb8979b814111bb3f816f0372791bb966c9f9b08fc7a6a202b057896e2.
Awaitsame72196; don'tduplicateGPUjob. BuildsCPUonlyallowedconcurrently.

Prepared initial-boundary variant using sameGPU16candidate oracle, initialmask
0/1andinitialstate1; test_gpu_dio2_initial_boundary. Sharedhelper
production_row_boundary(refresh) comparesactualrow/hint from productionstore.
Build7209passedwarningfree. Frozenmxx_io-initial-boundary/source-initial-boundary.patch.
Current72196oldfrozenfirstboundary continuesunchanged. Initialvariantshoulduse
MXX_IO_DIO2_CHECKPOINT pointingto3stepcheckpoint fromcurrent72196afterterminal,
notgenerateanotherobfuscation. Initialvariantdoesnotcallnext_rows.

Runtime-boundary build54559passedwarningfree; frozenmxx_io-runtime-boundary
/source-runtime-boundary.patch includesinitial-boundary, first-boundary(runtime
step/chunk inputsvalue0 andruntimepreimagebase), declared_part_five(allCRTpart5
withsixdeclaredparts). NoneGPUexecutedyet; useafter72196terminal, initialprobe
with saved3stepcheckpoint firstifneeded. Existing72196frozenstatic0unchanged.
AuthoritativePID1898738/harness1898723, log014012Z, W1C64; at9mcontext1736MiB.

Additionalnarrowgap: productionSecrets payload/mask areparent-scopeMat samplers
sharedacrossinitialandmaterialloops; priorrootedmaterialtestusedpre-sampled
runtimeinputsecrets. Newtest_gpu_dio2_rooted_material_symbolic_secrets shares
Mat samplers, publishesreference singletonsecrets withmaterial, importssecrets
forGPUresidualoracle. Runtimevariantunchanged. Build47550passedwarningfree.
Frozenintegrationgpu_round_trip-symbolic-material, source-symbolic-material.patch.
PendingGPUafter72196; expectsubsecond-smalltest, noCPUcrypto.

Final-key-only checkpointtestprepared: test_gpu_dio2_checkpoint_final_keys
requiresMXX_IO_DIO2_CHECKPOINT, restores3stepfixture, comparesactualbothstored
finaldecoderpreimages B*K toonlinekeys withruntimechunkselection, allcoeffzero.
Build58448passedwarningfree; frozenmxx_io-final-key-only/source-final-key-only.patch.
Alsoincludesruntimeinitial/firstboundaryandpart5tests. Current72196stilllive
obfuscationat~21m, logfile02:01:44UTCpublishedmember12287, nocheckpointyet.
NoadditionalGPUjobstarted. Nextafterterminal: initialboundaryiffirstfails,
symbolicsharedsecrettest(~1sec), finalkeys(~small), part5(~minutes)asrelevant.
DoNOT countfrozenstaticstep/chunkfirstboundaryasfulliterateproof.

72196exit101wall1527.940897s: obfuscationcompletedplan535995ms execute985888ms;
checkpoint SAVED test_data/dio2_production_refresh/90d2cb1c2a0c8260d7f36c328332318425627e885ef5040d3e778c7df551c290-a3e5953f1af4a0699262624dd60dc7ed1be2d876750dd3dd8e2380e6c5acf91a/checkpoint.json.
Thenconstant-indexdiagnostic evaluate_step graphdata validation failedbecause
validate_data_values treatsstaticoffset0aswholefamily, butKind::data returns
fullmulti-chunktable withoffset0. Preparedruntime-indexvariant avoidsbyusing
same runtimeinputsasproduction; no productionrootcauseclaimfromthiserror.
Initialboundary35666usingcheckpoint PASSED: initialstate1, uniquebinarymask14,
hint/state residualboth1bit; log020620Z. Outputtext incorrectlysaysrefresh
boundary thoughrefreshed=false; treatasINITIALonly. Symbolicsecretmaterial
test020709Z PASSED, wholelocalGPUprocess<1s. Finalkey-only27417nowrunning
usingcheckpoint andfrozenmxx_io-final-key-only. Nextpart5andruntimefirstrefresh
replay pending. Noadditionalfullobfuscationneededfordiagnosis.

Actualfirst-refreshstatecomponent1+hint81777 PASS188.007s, log020822Z,
uniquesignedmaskcandidate0, clearstate1, bothresidual1bit. Actualdeclaredpart5
thereforecheckedalready; standalonepart5testnolongernecessaryunlessnewcause.
Actualfinalkeys27417PASS13.130s, log020729Z, bothchunksallcoeffzero.
Next expandedroot-roworacle: publishALLrootrowgroups+hint as transferred
artifact(sameschemaasproductioninitial); recoverinitial/currentmaskvia16GPU
residuals; verifyallpublic/label/helpercomponents, private/statecomponent1;
verifyprivatecomponent0preservestargetagainstinitialrow andstatecomponent0
matchessameprivatetarget. Normbound1bit forCBD1,2bits fordifferenceof2CBD1rows.
Build76698initiallyfailedDslContextnotClone; fixedindependentoraclecontext.
Cleanbuild36998passed. Frozenmxx_io-all-row-boundary/source-all-row-boundary.patch
sourcea5b94adce2b6006f4cdbebbf6bc7851bc3880f7652858a5e4451054d11ab3a5b,
binary1e23ab09df77cc882ac6e828e37c7175971dee884c5e83c84b082bb4b65ee14b.
InitialALLrowsoraclejob12274runningagainstexisting3stepcheckpoint; thisvalidates
oracleandpublicationbeforeexpensiverefreshedALLrows. Sourcecurrentlythisversion.
NoGPUjobexcept12274; afterterminalsuccesslaunchsamebinaryfirst_refresh_boundary
withsamecheckpoint (doesactualrefreshallrows, noobfuscation). Full3stepacceptance
stillNOTachieved; ifallrowspass nextisiteratecarryconsumption.

ALLinitialoracle12274failedbeforearithmetic atadmission: directre-export of
importedrootfamilies unsupported('GPUoutputboundary-rows.0hasnophysicalvalue').
Notcryptoerror/notclaimedfullrootcause. Adjustedinitialvariant toinspect
existingproductionartifactdirectly; refreshvariantstillpublishesnewcomputed
rootfamilies, matchingactualproductionstorage. Build37117running; noGPUactive.
RerunALLinitialwithfreshbinarybeforeALLrefresh. Lastknownfrozenall-rowbinary
isobsoleteforinitialdiagnostic; oldstate/hintpassedfrozenmxx_io-final-key-only
remainsusefulandcheckpointpreserved.

ALLinitialrows18609 PASSlog022345Z, exactabsCBDbound1andprivate/state
relationbound2 (notbit-only). Allhelper4roles*2,label2*2,public2*2,private1,
state1validated; private-preserved0, state-private-relationmax2.
Frozenmxx_io-all-row-exact/source-all-row-exact.patch SHA
8bccbcd3a0bfcb0a026dc94e982befaa8667e890facd1969137e71a5a5f1c644 /
f1e68b4c24bf560d3365bb368f97cbc8a3e16e6ef66477474cdfec974b866d9d.
Build76201runningaddsToyBoundaryCheckpoint save ofNEWrefreshedrows beforeoracle;
smallartifact snapshot allowsnextdiagnosiswithoutrepeatingfirstrefresh.
Datarecordincludesparameters,originalhash,producerbinary,StageArtifacts(),
finalizedsessionsnapshot,payloads; pathprintedtest_data/dio2_first_refresh_rows.
NoGPUactive. Afterbuildfreeze/runfirst_refresh_boundary withoriginalcheckpoint.

## 2026-10-19 carry boundary investigation
All actual first-refresh root rows passed exact CBD bounds in job 022610Z
(647.661 s); the saved S1 checkpoint is under test_data/dio2_first_refresh_rows.
The saved-row carry diagnostic then failed only both Private matrix fields in
one, two, and three iterations; State, all other roles, hint and labels passed.
Its outer scalar parallel contains inner component parallel, unlike the earlier
passing small carry test. The direct no-iterate control errors on missing pending
artifact import 163; this is a separate runtime failure, not a numeric result.
A second graph probing whether failed Private equals rotated State did not match
(job 025710Z, source f42d2d0f). Expanded signed-rotation/zero candidates are building
in session 72356. No backend root cause is established. No local GPU job active.
The full three-step semantic round trip remains failing and required.

Carry controls: 030636Z direct-components passes iterations 1/2/3, retains
no-loop missing-import error. 030655Z separate scalar families passes all
0/1/2/3. Self-contained nested arithmetic carry passes 030212Z and030440Z,
so artifact/host-loop execution is necessary for this reproducer. 025938Z
proved first-iteration Private is exactly zero; later iterations are not a
simple zero/rotation. Ownership trace030938Z shows distinct first and second
outer-wave allocations and expected binding addresses; no repair yet.
Temporary MXX_GPU_DEBUG_WAVE_OWNERS tracing is present in gpu_runtime_direct.rs;
MUST REMOVE before completion. Build22002 adds diagnostic post-joined-wave tiny
matrix downloads, enabled only by that flag; these are not production behavior.
Only local GPU tests; AMD untouched. Full three-step semantic gate remains open.

## Import readiness root cause and candidate repair (03:28 UTC)
Trace031951Z proves imports20/22/28/30 were joined at operation12 although
indexed-table consumers run at6 and11; matrices were valid when finally joined,
but selected outputs26/34 were zero. relocate_import_boundaries omitted indirect
table operands and compared local StorageRef names instead of allocation identity.
Candidate source-import-boundary-fix.patch shares existing operation-use visitor
from gpu_graph_memory.rs and compares allocation identity in gpu_physical_lowering.
032520Z saved-row carry: iterations1/2/3 ALL EXACT PASS. Direct/no-loop still
fails missing pending import163. This occurs at an empty metadata-only wave;
new candidate defers selected/static joins until after empty groups are dispatched.
Temporary backend debug/D2H scaffolding has now been removed. Build50149 compiles
clean candidate plus self-contained GPU producer/carry regression
(test_gpu_indexed_imports_before_nested_carry_consumers) in backend lowering tests.
No local GPU job active. Next: freeze new binaries, run saved-row0/1/2/3 and
self-contained regression, then actual three-step checkpoint eval (must not claim
fresh-source acceptance from restored obfuscation); final fresh-source roundtrip
and workspace compile/repetition gates remain required. Shared visitor refactor
has not intentionally changed scratch liveness or memory placement itself.

PROVENANCE CORRECTION: build50149 failed on test ring dimension usize/u32,
preventing io rebuild. The executable copied as mxx_io-import-boundary-clean
is byte-identical f7a5a33e to mxx_io-import-boundary-fix (actual source is
source-import-boundary-fix.patch). Jobs033000Z and live033040Z/session91410 use
that confirmed main readiness fix, disabled diagnostic hooks, and NO empty-wave
join fix. Their metadata now records this correction and original mistaken patch.
Do not claim those jobs validated clean source or empty-wave edits. The full
checkpoint3-step job remains valid main-fix evidence when it terminates.
Backend regression compiled successfully after n cast in96998. IO build94152
now compiling actual clean source. No additional local GPU run until91410 ends.

Fresh clean builds now complete: source-import-boundary-clean2.patch SHA
4691120e6e256ab4649f44993b5265587b675bf41683c48537c067f7d2270dac;
mxx_io-import-boundary-clean2 binary SHA
abf5c33ec7580bea869daf654ba99cd3c0780daf9009482ac47362b705a2fdab;
mxx_backends-import-regression SHA
6c9d952ad983aa027a23a0a19dacea3a1c190b6cd2e4e0ae240fb7b5afba7c15.
Queued GPU tests after91410 terminates: saved-row all0/1/2/3 with clean2, then
backend test gpu_physical_lowering::tests::test_gpu_indexed_imports_before_nested_carry_consumers.
The earlier no-loop failure did NOT test the new empty-wave changes due to the
corrected stale-binary incident. Source/runtime debug hooks are removed in clean2.
New repeat_local_gpu.py harness prepared but NOT launched; final300 runs must
use final-source binary and record failures. CUDA-only; no HIP or AMD runtime.

Light scalar admission tests (0.01s each, no CPU crypto) on n4,Q=P4,levels6:
4x60/base17 REJECT184bits>180spacing;3x60/base8 ACCEPT116<120;
4x56/base14 ACCEPT160<168. Existing4x60/base15 is168<180.
3prime/base8 increases gadget width (24 vs16), so fewer primes alone does not
establish a speedup;4x56/base14 retains16columns. These are admission-only, no
runtime/security claim. Logs admission-{3x60-b8,4x56-b14,4x60-b17}.log.
Live91410 restored checkpoint in9.548s; key-equation plan157.662s/execution43.656s,
all stored refresh and final-key equations zero. Actual evaluator currently runs.

Current active sessions:91410 local GPU checkpoint3-step (PID1955385,
033040Z log; sole local GPU job),83645 CUDA workspace lib no-run with
CARGO_BUILD_JOBS=2 (log workspace-cuda-import-fix.log). CPU compilation shares
host resources with evaluation; elapsed timing is not a controlled performance
comparison. No CPU crypto tests or remote GPU jobs run by this agent.

2026-10-19 03:59 UTC continuation: CUDA workspace lib no-run83645 and CPU
workspace lib no-run23518 both finished exit0, with no warning/error lines in
workspace-{cuda,cpu}-import-fix.log. Local GPU91410 remains sole local job.
The permanent backend regression now also downloads each independently imported
baseline and rejects zero, guarding against zero-vs-zero false success. This
assertion and explanatory empty-wave comment are newer than clean2 frozen
binaries; final builds/repetitions must use a new source snapshot.

Checkpoint3-step91410 ended exit101 at04:00:08UTC, wall1768.519s,
DecodedState(-1); eval plan826.509s/execution720.121s; sampled whole-device peak
12236MiB. Main readiness fix alone is insufficient. Saved-row clean2 all0/1/2/3
040056Z passes (1.816s), self-contained backend test040117Z passes (0.464s).
040034Z was a filename typo, failed before GPU0.00s; corrected040056Z above.
First-refresh iterate oracle040142Z/session49187 rejected direct streamed-carry
root export before arithmetic (12.38s), diagnostic construction issue.
Current diagnostic source adds optional MXX_IO_DIO2_BOUNDARY_INPUT for a validated
S1 checkpoint: direct second refresh uses step1/chunk1, updated clear labels,
signed initial mask, and same stored production keys; source build53203 passed.
Subsequent source changes publish arithmetic copies of iterate outputs (required
by backend export contract), compiling in51127 build-second-boundary-copy.log.
GPU slot currently free. Next freeze new source/binaries after51127 succeeds,
then run corrected first-iterate boundary and saved-S1 second boundary sequentially.
Do not restart full expensive roundtrip until remaining divergence is narrowed.

2026-10-19 04:38UTC: corrected first-refresh iterate1823/041111Z FAILED
valid hint invariant (no signed mask fits CBD1), wall777.498s, plan401.795s,
execute362.020s. Saved bad S1 checkpoint ends
0d394ebfc60804299e1918c3d1e42119d0f4d959e0e513a51c5c4f01f7da70de.json
in test_data/dio2_first_refresh_rows, same hash-prefix as good2d90aedf checkpoint.
Read-only byte comparison using documented MXE1 format: every matrix has limb0
EXACTLY equal good direct S1 (16columns;hint36); all blocks of limbs1/2/3 differ.
This is no CPU cryptographic computation: only serialized block equality.
GPU difference comparison043408Z confirmed all21 matrices differ; none zero.

Diagnostic construction corrections:042519Z second-refresh key test had used
step0 material with step1 roots/preimages, so failure is invalid diagnostic;
corrected with Kind::member(step,chunk).042931Z comparison failed duplicate
artifact input names;043408Z renamed good rows via GPU publication, then ran.
No production conclusions from these setup failures. First-iterate hint failure
remains valid. Corrected second-key probe currently running session28090, frozen
mxx_io-compare-alias binary5fd5a377bb62cc9f476a343ffe273b265c19083f1c23a23d89c133241515a33d,
source-compare-alias.patch a691c78523a68b1403a2d9d883bdfa6d605a0dee76a99b4b8069b4717a11f210.
Source adds tiny test_gpu_dio2_nested_crt_sum: GPU-produced imported cofactor
family, outer streamed iterate0/1/3, inner parallel_component_sum/decoded_residue_term
must recover a GPU-sampled small row exactly. It targets per-prime imports and
nested sum without encryption. Compile75585 underway; prior43968 was cancelled
exit130 to fix nonexistent DslError variant before compilation reached IO.
No backend production edits since import-readiness/empty-wave repairs; new
nonzero baseline assertion in backend test still needs final build/300repeats.
Parent editing independent replay-span/PhysicalOwners tail-truncation optimizations
in its own worktree; do NOT overwrite those during later integration.

Further localization (04:42-05:05UTC): current initial-row contracts pass044251Z;
encrypted full-CRT single component passes044507Z. Tiny nested CRT sum0/1/3
passes044208Z; dynamic Zip base step/component/prime variant passes044637Z.
These controls do not reproduce actual first-iterate corruption. All356 NTT
blocks in limb0 of bad S1 match good S1; none of1068 blocks in limbs1-3 matches
ANY good block (so not a simple whole-block permutation).
Actual direct hint-only refresh passes045036Z wall87.022s. Same hint-only exit
but full iterate carry job38628/045327Z is LIVE; omitting exit rows does not
prune other carry fields' refresh computations, so it still takes minutes.
045241Z failed from a mistyped checkpoint path before crypto; helper toy_env.sh
now holds VERIFIED exact full/good/bad checkpoint paths. Always source it rather
than retyping hashes. Default MXX_IO_DIO2_CHECKPOINT is full original a3e5953.

Frozen next short test: mxx_io-nested-preimages SHA
32e1b35c147096aaa7bdfd85997e5e3db3acdd4d5d88ee8906cc6e83a57175aa;
source-nested-preimages.patch SHA
f3d7f095fc71ecee2e680fcafec38dbe53c6d1842e2331695da145addc79343c.
Test dio2::gpu_refresh_tests::test_gpu_dio2_nested_preimage_imports: actual stored
anchor times all24parts/all4prime preimages, nested carry1/2 compared with direct
imports. No cryptographic refresh needed; queued after38628 terminates.

Current source adds MXX_IO_DIO2_HINT_CARRY_ONLY (requires HINT_ONLY and iterate)
to preserve other carry groups/labels while updating only hint; reduces actual
body rather than just outputs. This compiled74419 successfully. Then added
MXX_IO_DIO2_PUBLISHED_BOUNDARY: replay an existing bad/good boundary snapshot,
skip refresh execution/publication, print GPU-computed hint residual per-prime
scalar norms for all16signed masks. Compiling87495 build-replay-hint.log; this
new combined binary must be frozen after successful terminal build.
Next GPU order: finish38628; tiny nested-preimage imports; replay bad hint norms;
then truly narrowed hint-carry if useful. One local GPU job at a time.

Continuation 05:30UTC: 045327Z wholecarry hint-only exit failed101 after780.530s.
050750Z replay confirms bad hint signedmask0 residual norms perprime
[1,574119171858300868,566754539006661972,576312881905059932].
051210Z actual nested preimage anchor products ALL24parts x4primes,carry1/2,
match direct sums (exit0). Initial nestedFamily diagnostic rejected before
arithmetic; corrected to Family<Mat> with innerprime sum.
051553Z genuinely narrowed HINT_CARRY_ONLY+HINT_ONLY firstiterate fails101
117.533s; its hint bytes exactly equal fullcarry badhint. Other groups are
identity row+zero copies and labels rem(q), preserving carry ownership.
052208Z outeriterate decoder keys part20,constantprime0/1,bothchunks pass0.
Current symbolic-innerprime key test successfully built session24697. Frozen
source-symbolic-loop-keys.patch SHA37fc20c8505b706da94ed971beea2640c6679cd97972944e5ffe64237985c2d5;
mxx_io-symbolic-loop-keys SHA26eb08458437472ede8bcd889355bedd3358e6d539f6b944ff189c696f295e9b.
NOT RUN YET: localGPU temporarily reserved for parent shortbackendtest. Await
parent release, then run dio2::gpu_refresh_tests::test_gpu_dio2_loop_symbolic_decoder_keys
with sourced /tmp/dio2-simplification-evidence/toy_env.sh and existing harness.
This key test builds fixedoutputs inside primeclosure, unlike production's
captured Program outputs; keep that coverage distinction if it passes.
Parent localGPU smoke completed/released. Symbolic key probe43701 completed0:
20261019T052921Z-dio2::gpu_refresh_tests::test_gpu_dio2_loop_symbolic_decoder_keys,
wall65.015s, bothchunkresidualszero. Keys checked, not ciphertext evaluation.
Next source adds test-only MXX_IO_DIO2_COMPONENT_LOOP to existing encrypted
fullCRT component: outeriterate carries (hint,zeroresult), performs full
prime-loop unmask/recombine, compares result to same expected ciphertext.
Build76709/build-component-loop.log running. Freeze only after successful exit.
Normal existing component test unchanged unless optional flag is present.
No production edits in this continuation, no new root cause claim.

05:38UTC: outer-loop encrypted component probe84430 passed0 wall63.994s,
20261019T053433Z; source-component-loop.patch SHA6720b2c332152bfc3dfc5128e4efadf0b7896145772dc2d6cdc72c236d11d71a,
bin5a49fff31447d216580069d41c098c39fcc089aafd96fe889e13f4c14b4b44d6.
Generalized key helper part_filter toInt; new symbolic-part+prime key probe
compiled3721 exit0 and frozen source-symbolic-part-keys.patch
12062f2a32d5089ab1ac93c21b294b57fbe895a88f735832fbaa6344a6666de3,
binmxx_io-symbolic-part-keys278e4a8ecdeca65df5b81e2e577c22e1f42802c10b6c2fb8c0ed62e555d69b3a.
NOT RUN YET: parent reserveslocalGPU for300shortregressions; awaitrelease.
Current build11984/build-decode-stage.log adds cfg(test)-only decode-stage
snapshot in step::next_rows. MXX_IO_DIO2_DECODE_PROBE=encoded:1 (or product,
unmasked,rounded with prime0..3) retains innerprime sum but zerosnonselected
prime lanes. existing boundarytest saves snapshot then returnsWITHOUToracle;
its exit0 is snapshot-generation only, never semantic acceptance. Compare
actual direct vsiterate bytepayload to locate firstwrongstage, using hintonly
andhintcarryonly as appropriate. Remove this diagnostic beforefinalacceptance.
05:50UTC: symbolicpart+prime key probe20121 passed0 (054134Z).
Decode-stage build11984 success; source-decode-stage.patch
8779690c3e5e26c5adeb711655d60e12637a0ebd288c7f115eeb6f2aaeb336e2,
binmxx_io-decode-stagef7c265208a4f9c096e7ecae23c51d44e4ad65111bee999ab0a6ce7d41fc177d9.
Actual encoded:1 snapshot direct054553Z84.477s / iterate054733Z111.504s,
bothsnapshotgenerationexit0. Hint4384bytes EXACTLYequal SHA7fee5a273199810ec6417eebffd16b12c81a6465bb7d50e7140681f6140c1da0.
Labels differintentionally sinceHINT_CARRY_ONLY holdsoldlabels. compare script
nowaccepts --name boundary-rows.10 toavoidunrelatedlabelsassertion.
Important: exportingearlierstage pruneslaterops, canchangeallocationliveness;
equalitydoesnotyetexcludeoverwriteinoriginalgraph. Nextproduct:1direct86593
LIVE,thenmatchingiterate. KeeponeGPUjob.
05:53UTC: prime1preimageproduct snapshots direct054956Z10.372s and
iterate055033Z10.377s arebyteidentical(4384bytes,722f17d9d4f8f4488211387390c1bf635b7f955ecc395d3ba84e56abeca7f993).
Bothencodedandproductisolatedequal; combinedunmasked:1direct055110Zcompleted0,
matchingiterate37314isLIVE. Samefrozendecode-stagebinary/source,noedits.
Nextcomparewithcompare_boundary_bytes.py --name boundary-rows.10. Ifequal,
nextstagerounded:1 direct/iterate. Thesearetemporarysnapshotstages,nottoyacceptance.
06:00UTC boundary results: unmasked:1 direct055110Z84.572s /iterate055249Z113.958s
identical4384bytesSHA5ac0e4e918359af5be6a6566b37db3b8ceaef6f1d7e5bfa964353e511040ea27.
rounded:1 direct055501Z91.462s /iterate055646Z111.157s likewiseidentical
SHA645f739bb2a37c27a1c857aea9f3304aa22c03437899168e1e8bf507c69bb608.
Itsprime1 limb alsoexactlyequalsknown-goodS1hint anddiffersbadS1hint. Other
limbszeroasexpected(singleprimecontribution). Noallzeroaccidentalpass.
Likelydiagnosticextraoperationchangesallocation; notproofofbackendrootcause.
Current build96739/build-scratch-diagnostic.log adds TEMPORARY backendenv
MXX_GPU_DIAGNOSTIC_NO_SCRATCH_REUSE=all/body/graph/arena in gpu_graph_memory.rs.
allskipsgpu_body_scratchcoalesce,graph-ownedreuse,andarena;fallbackdistinct
allocationsstillobeyplannerbudgetadmission. Notafinalfix, MUSTREMOVE.
Afterfreshbuildfreeze,runoriginalHINT_ONLY+HINT_CARRY_ONLY iterate test with
NO DECODE_PROBE (realoracle), no_reuse=all. Ifpasses,isolatereusecategory then
findminimalcorrectlifetimes/dependencies; noblanketsyncorreuse-disablefinalfix.
LocalGPUcurrentlyidle; parentnotifiedhypothesis/approach.
06:07UTC: firstscratchdiag96739buildsuccess frozen
source-scratch-diagnostic.patch b3393930bac3c13fa86f69787d6ae4a1f2cae5518ab6c824856bdb4c0865e4db;
mxx_io-scratch-diagnostic aba903e21ead470c962548a1d302245af8a2f69d98dbe844f5aaf22e25c92387.
allrun42625/060349Zfailed10115.383s beforeactualevaluation: placedboundedimport
requiresGpuDeviceBuffer,rawfallbackusesotherowner. Invaliddiagnosticsetup,
NOTevidenceoffailingcrypto. body-onlyrun14052isLIVE(originaloracle,noDECODE_PROBE).
Currentcorrecteddiagnosticbuild95704/build-scratch-diagnostic2.log LIVE:
all/arenanowpreservearenastoragebutwidenallarenarangesoverentireplan(nooverlap
reuse);allalsoskipsgpu_body_scratchcoalescingandgraph_ownedreuse. graphmode
routesgraph-ownedallocationsthroughnormalarena;bodymodeonlyskipscoalescing.
Thesearetemporaryflagsandmustberemovedafterdiagnosis;donotcommitdisable.
06:15UTC: correctedall-reuse-disabledrun57876/060855Z reachedrealoracle,
failed10176.521s. Hint bytes EXACTLYsameasoriginalbad(04c6456674c83c7fbf4c16fbf200e344e45c33a03262607e83e9627e34685d6f).
body-only14052/060444Zfailed101117.432s. Thusinvestigatedscratchreuseisnot
sufficienttoexplainfailure. Parentnotified; donotattributehisarenalifetimes
asourconfirmedrootcause. AlltemporaryMXX_GPU_DIAGNOSTIC_NO_SCRATCH_REUSEcode
REMOVEDfromcurrentsource. Existinglegitimateoperationvisitorfixpreserved.
Currentbuild53049completed0; source-rounded-all.patch
3d05b25bf0e5c9f4af012b5bba5cadd54a7d1909e2e3acb8184203c49ab0b269;
binmxx_io-rounded-all d442358d48f49acce925f0290a8bd0b8c53a2b0d1ae93e8f27acba368d6fe8e3.
Test-onlyDECODE_PROBE supportsrounded:all (nosingleprimefilter,originalsum)
androunded:identity (eachprimecontributiontimesidentity). Bothnowrunactual
hintoracleaftersnapshot; otherperprimesnapshotsstillreturnwithoutoracle.
NOT RUN YET: localGPUreservedtoPARENTfor2nestedimportarena300repeats.
Awaitparentreleasebeforenextrounded:all/identityoriginalHINT_CARRY_ONLYtest.
NoGPUjobofoursactive,nobuildactive.
06:27UTC important: frozenpre-inplace-fix rounded:all run13693/062031Z PASSED
actualhintmaskoracle116.760s(currentmask0). Thisremovesfilter/identitymultiply
asnecessarycondition. Formulaequivalentbutmanualprobecomputespreimagebase
INSIDEprimeclosure;normaldecode_refresh_residuescapturesprecomputedouterInt.
Newcandidatecapturedintegerbasebinding (NOTYETPROVEN). Earlierkey/preimage
probesconstructedbaseinsideprimeandthusmissedthatdifference.
AddedMXX_IO_DIO2_CAPTURED_BASE toactualnestedpreimageimports test: whenpresent,
computesstep/partbaseoutsideprimeclosurethenaddsprimeinside;absentoriginal.
IO build2560/build-captured-base.log LIVE (afterbackendregressionbuild84779passed).
Currentproductionchangeafterfrozenrounded-all: write_carry_in_place usescommon
visit_operation toaccountindexed/hash/subgraphindirectreads. Independentstatic
safetygap,notconfirmedroundtripcause. NewsmallGPUtest
 gpu_physical_control::tests::test_gpu_loop_carry_waits_for_indexed_reads
passed062613Z(exit0). NegativecontrolagainstoldreadguardSTILLREQUIRED before
claimitcapturesgap;300finalgatesstillpending. Backendbin
mxx_backends-inplace-regression cf3da9ddcdffc8ad5e213636d0ab468e3a11eae9fd919121834e7ca2e0bff7c3,
source-inplace-regression.patch d354ac0891adb343d052ed71907fc91d67c06945b945afd68ac9afe551abf80a.
EarlierIOinplace-readerbuild62458successfrozenmxx_io-inplace-readers
6ddd95c67afa982582e05ad79be52740fd67ad487dd652ac831998991bc0dd4d/source859a9076f6acfcd701d867591851cc3bebbe7829969e3c49e0996d6856ed3449.
ParentreleasedlocalGPUafterhis2x300tests;localGPUcurrentlyidle,nojobofours.
NextGPU captured-basepreimageprobe after2560success+freshfreeze.
06:38UTC ROOTCAUSECONFIRMEDbytrace:
Capturedbase actualpreimageprobe062926Zfailed10111.028s; samebinaryinnerbase
control062958Zpassed0. source-captured-base.patchd354ac0891adb343d052ed71907fc91d67c06945b945afd68ac9afe551abf80a,
bin2c0c49753514a3f1f831680beeef423124907031740f0a360aeec816c1609607.
Tracebuild15498completed0/frozensource-zip-base-trace.patch
1f208a1e5f189b2f709a64cd038e98ad07958b28ecc8a4b2ef6212097fbbc620,
binmxx_io-zip-base-trace0aa6bf8ab522f0cbeff018032643f74eccd2b80fcf96652acd1d7eb36f29a3b9.
Trace14945/063625Zfails101andprints:
 template=1 wave=(1,0/1/2/3),base=0,relative=0,selected=0ALLFOUR;
 nextpartbase4 selects4ALLFOUR. Thusprime0keyrepeatedforallprimes.
STATICCAUSEgpu_physical_control.rs~8169: sequentialhostbodyrebases
wave.import_template_indicesandinvoction_importsbyfirst_import,butDOESNOT
rebasewave.indexed_imports. runtimegpu_runtime_direct::start_importschecks
indexed_imports.contains(templateindex)beforeaddingrepeatedwaveoffset.
Withprefixrootimport,localsetcontains0/globaltemplateis1,sooffsetskipped.
Nextfix: rebaseindexed_importsbyfirst_importinthesameblock. Donotchangeapp
indexexpressionsasworkaround. RemoveMXX_GPU_TRACE_ZIP_BASEtemporarytrace.
CURRENTbuild53015/build-zip-negative.log LIVE: backendlibwithnewselfcontained
GPUtest test_gpu_nested_zip_captured_base_tracks_each_wave,BEFORErebasingfix.
GPUproducer32taggedmatrices;rootprefiximportforcesnonzerooffset;outercarry2,
part4,prime4,expectedknownsum84+32part. N4,2x28bits,columns4,W1C4testgeometry.
Runnegativefirstandpreservefailure,thenapplyrebasingfix+remove trace,build
backendandIO,runshortregression+capturedactualpreimages+originalhintoracle,
thenactual3stepandfinalgates. Needfinalfreshartifactroundtrip,notjustcheckpoint.
NoGPUjoblivecurrently,parentreleasedGPU;nootherbuildlive.
Independentwrite_carry_in_placeindirect-readfixexistsandnewtestpassesbutold
negativecontrolSTILLPENDING;keepseparatefromconfirmedZiprootcause.

2026-10-19 06:50 UTC: Permanent captured-Zip regression now reaches arithmetic
and fails before the fix: 064726Z, exit 101, test time 0.25 s, part-0 expected
sum assertion. Earlier 064004Z/064350Z attempts were test construction errors,
not semantic evidence. Frozen source-zip-negative3.patch SHA256
757d2f464b12cc3737acf3cb2862a624c17a5db7f3da834a6f334e2c20db2f19;
backend binary mxx_backends-zip-negative3 SHA256
e34237b337700229a858e9de688867f02c023dca1417ca3b8df61d936ffad3f7.
Applied indexed_imports rebasing beside the other template-ID relocation;
removed temporary MXX_GPU_TRACE_ZIP_BASE logging. Build session 50131 running
MXX_GPU_BACKEND=cuda cargo test --release -p mxx-backends -p mxx-io
--features gpu --lib --no-run, log build-zip-fixed.log. Earlier invocation with
nonexistent feature cuda exited 101 immediately and produced no binary.
Next freeze successful binaries, run tiny positive, captured actual preimages,
then original helper hint oracle (no DECODE_PROBE). Full fresh three-step toy
and final gates remain pending; do not treat diagnostic success as acceptance.

06:57 UTC: Repair passes tiny regression 065251Z and actual captured preimages
065305Z (11.626s), plus ORIGINAL hint helper 065326Z (122.098s), all exit0.
source-zip-fixed.patch1da5283ba18e9b6642ab33728f18385fc6891c8db6d374623c66513e1e579992;
backend2bf35865d82ac03bfcc19b8700fa9d33706db62cd55b37188faef426bb6951d9;
io03ba241bf335b191dc22c3e7f0baef09d5a16eddeb5d5bc9caafbb2c6ec8de59.
Removed huge gpu_refresh_tests module (saved outside tree as gpu_refresh_tests-zip-fixed.rs),
DECODE_PROBE branch, temporary serde devdeps; evaluate_step private again.
Added N/columns overrides to two new backend tests, formatted all Rust.
Final CUDA workspace build session8276/live build-final-cuda.log. Need integration
binary build next, freeze final patch/binaries, fresh3step test Y_BITS5,
PRIMES4 BASE_BITS15 Wcap1 autoC. Need final300 import-readiness +Zip regressions.
Parent notified LOCAL GPU NOW AVAILABLE for his short300 set; await release
before new GPU job. Parent AMD arena-host backing changes are separate/unmerged.

07:06 UTC: Final short regressions on workspace backend executable
mxx_backends-557e2cd217bcf0d6 (frozen mxx_backends-final-zip,
SHA fc9fd5b77181f226b53150afbe5e37fe0eec6e08e113ab86fe1ac6325277e525):
import-readiness 070109Z 300/300 pass,142.334s; captured-Zip070343Z
300/300 pass,104.163s. source-final-zip.patch
9d279cad80542efdd60748deb8bb21ea2c1f4b7876f9222c989a0996bf7995a5.
Initial freeze accidentally copied old package-specific backend file; corrected
immediately to exact workspace log path BEFORE any execution. All repetition
metadata records correct fc9fd... hash.
Integration compile36699 succeeded0 (1m48s), frozen gpu_round_trip-final-zip
SHA bcd7b8a8f0e37981e68eb5fea6c1e192cb7bfbd9636b8647fe9532c3f95359fe.
CPUworkspace15037 succeeded0 warning-free. Lightweight tests found old oversized
PRF test called finish(empty) without outputs: InvalidOutputCount. Corrected
TEST ONLY to declare its actual PRF member output; it and remaining2 step tests
pass, total9 light structure/binding tests passed across logs final-light-*.
This test-only edit changes no backend/production execution. CUDAworkspace
recheck77203 running(build-acceptance-cuda.log); after completion build integration
again and freeze acceptance patch/binary. No repeat300 needed for test-only io edit.
Current GPU monomial decoder integration session19751 running (old final-zip
binary matches production). Parent localGPU released; reservation ours.
Fresh full3step NOT started yet, still required. Use PRIMES4 BASE15,Y_BITS5,
Wcap1,autoC. Parent expects local GPU only; no AMD interference.

07:10 UTC: FRESH FULL THREE-STEP RUN ACTIVE, session62411, PID2165803.
Directory /tmp/dio2-simplification-evidence/20261019T070927Z-test_gpu_dio2_three_step_round_trip.
Command: MXX_IO_DIO2_PRIMES=4 MXX_IO_DIO2_BASE_BITS=15 MXX_IO_DIO2_Y_BITS=5
python3 /tmp/dio2-simplification-evidence/run_local_gpu.py
/tmp/dio2-simplification-evidence/gpu_round_trip-acceptance
test_gpu_dio2_three_step_round_trip --source-patch
/tmp/dio2-simplification-evidence/source-acceptance.patch
Harness defaults Wcap1, autoC/defaulttrialwaves; no checkpoint reuse.
source SHA0c51e9ae464d66bbc90aa51182cecf6cbe1ecc39710cc2eb40f3c8e5f9e75e07;
binary SHA9303859b58b959232ad577fe7b4983b6e1038a5dbe8d993ec8cc0838042970cd.
CUDAworkspace77203 and integration89675 succeeded0 warning-free.
Source changes from 300-repeat source are only the corrected PRF unit-test output.
Third short carry regression070657Z300/300pass113.472s; decoder validation
070556Zpass1.171s; carry smoke070644Zpass. Parent informed and GPU reservedours.
Do not launch another local GPU job until62411 terminal. Do not conclude semantic
success before expected==actual message + exit0. CPU heavyweight crypto forbidden.
Remaining: fresh roundtrip terminal, any failure diagnosis/fix, final relevant
public API target compile ifneeded, docs actualresult/runtime/VRAM, finalhandoff.
No HIP SDK on local host, HIP compilation unverified. Parent's AMD source changes
are separate and NOT merged. Do not amend his source or stop his jobs.

07:24 UTC: Fresh62411 remains active. Progress watcher14891 (bounded7200s,
watch_acceptance.py) follows only stage/error/equality milestones; use it for
waits, then collect authoritative62411 after terminal. Obfuscation planning
finished07:18:02,514.565s; now actualobfuscationexecution. Parent updated.
All-targets check81977 passedwarningfree83s; overlappedplanning,recorded.
Four graph/noise checks51786 allpass8.2stotal, noCPUcrypto; counts[5101,20349]
identicalbothsets/sharedanchor-residentfamilyaudit/representativecount/exactnoise.
Total13lightchecks passed. No source changes since acceptancefreeze.

07:35 UTC fresh progress: obfuscation complete07:34:32.910,
plan514.572s execute990.229s total1505.414872804s. Evaluation now started for
x010 expected0. No actual output yet. Prior failed saved-checkpoint run033040Z
had evaluation plan826.509s+execute720.121s; this is historical, not current
prediction/measurement. Currentfullrun may therefore exceed30min; preserve it.
No extra GPU job. Parent notified milestone. Next wait watcher14891 for evaluate
planning/terminal, then collect62411 and measureVRAM; no restart on quietoutput.
