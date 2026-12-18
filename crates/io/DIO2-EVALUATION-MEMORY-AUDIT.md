# DIO2 evaluation memory audit

## Evidence and scope

This audit distinguishes logical shapes, planned overlapping allocations, and actual device
usage. The baseline is the AMD production planning run with 110 input bits, n=65536,
27 CRT limbs stored as u64, base_bits=6, and w0=270. Host backing was disabled.
The diagnostic binary is identified in
`/tmp/codex-dio2-scratch-diagnostic-20261021/binary.sha256` on the AMD host; its full
allocation report is `diagnostic.log` in that directory. The baseline predates the
single-column preimage artifacts and hint reduction change described below.

The scratch admission sweep found 220,270,952,448 bytes live in 43 arena allocations,
at region 2870 / physical operation 33539. This is a planned scratch overlap, not a
measurement of total VRAM. Persistent allocations are charged separately. The largest
individual graph temporary was 30,576,476,160 bytes and did not determine this arena peak.
The report lists the largest 24 of the 43 allocations; it is not a full attribution.

## Confirmed baseline contributors

| Allocation | Bytes | Decimal GB | Evidence |
| --- | ---: | ---: | --- |
| Refresh private preimage, 544 x 270, compact 5-byte coefficients | 48,129,638,400 | 48.13 | Peak rank 0; `dio2/refreshing/preimages/private` |
| Shared anchor public matrix, 2 x 544 | 15,401,484,288 | 15.40 | Peak rank 1; `dio2/anchor` |
| Decoder target key, 2 x 270 | 7,644,119,040 | 7.64 | Peak rank 2 |
| Each full CRT row, 1 x 270 | 3,822,059,520 | 3.82 | Peak ranks 3 through 23; 21 rows total 80.26 GB |

Several row allocations alias loop-carried families and private `runtime-carry-*`
imports. Their use spans cross multiple nested host loops and, in some cases, most
of the evaluation frame. Reducing the ordinary multiplication tile width C does not
shrink these owners. Inspection must preserve genuine replay dependencies; shortening
these lifetimes without ordering their uploads/readers would be unsound.

There is only **one** 48.13 GB preimage in the reported peak's largest allocations.
The earlier two-import-buffer figure of 96.26 GB is a capacity calculation, not evidence
that two full preimages overlap at this peak.

## Other statically identified pressure points

- **Anchor hint b.** The logical row has 544 columns: 7,700,742,144 bytes (7.70 GB).
  `assemble_refreshed_rows` previously reduced four padded 270-column blocks into a
  1080-column row (15.29 GB) before taking a view of the first 544 columns. The new
  code refreshes only the 544 real columns and places each directly in the final
  544-column accumulator. No padded row is constructed or sliced afterward. Old hint, new hint, and loop carry-copy storage can overlap.
- **Coefficient/evaluation conversion.** `full_eval_value` and `full_coeff_value`
  retain both representations when the graph uses both. Each full 270-column row is
  3.82 GB per representation. Conversion caching avoids recomputation but is not a
  guarantee of low peak residency.
- **Arithmetic result owners.** `lower_matrix_mul_small_rhs` allocates the complete
  output before using a narrow workspace. C and the small-RHS workspace column count
  do not reduce that output owner. The new single-column decoder path reduces these
  decoder products and unmask/centering intermediates to one column.
- **Sparse column placement and reductions.** `place_in_column` uses a tensor with a
  unit row. GPU geometry lowering allocates the full result, and each reduction has
  carried/result owners. Sparse mathematical support therefore does not imply sparse
  storage. This is a remaining candidate for generic backend scatter/reduction fusion.
- **Negation and centering.** GPU negation currently allocates a zero matrix and a
  result matrix. Decoder subtraction and centering also create intermediate owners.
  Reuse depends on actual physical lifetimes and dependencies, rather than C alone.
- **Anchor padding (removed).** Previously, `padded_anchor` concatenated a 2 x 544
  public anchor with padding to 2 x 1080 before selecting a block, creating a
  30.58 GB intermediate. The new path selects real columns directly from the shared
  anchor and never generates the unused 536 columns or their decoder preimages.
  The public anchor itself remains necessary; this is not a measured peak reduction.

## Bounded paths and safeguards

The label/helper families and huge PRF integer-table declarations are logical families,
not evidence of materializing every member in VRAM. The backend's streamed carries use
private file artifacts with reusable generations. Keep those paths streamed; replacing
families with ordinary full matrix returns would cause a severe regression. Likewise,
compact preimages must not be expanded into full CRT matrices.

The new preimage layout is column-major, prime-minor across the component range,
with one 544 x 1
preimage per file artifact (178,257,920 bytes at this production bound). Preprocessing
samples that shape directly; evaluation reads the matching column member. The
anchor group contains only its 544 real columns, rather than 1080 padded columns.
Fresh-noise
and smudge PRF indices retain their original full-declaration strides. Compile and toy
GPU execution must pass before claiming correctness or a production memory reduction.

The next production processes must set `MXX_GPU_MAX_PARALLEL_INSTANCES=1` and
`MXX_GPU_MAX_COLUMNS_PER_JOB=5` for obfuscation, or `17` for evaluation. These cap the
search and retain descending fallback; they are not evidence that evaluation is feasible.

## Single-column production admission results

The frozen HIP binary in `/tmp/codex-dio2-column-artifacts-20261021/planning-binary`
has SHA-256 `1c34657feb5de1f04c27c445524e500cd7db047b9264c511229333b97283794f`.
At W=1, both C=17 and C=9 passed the preliminary lower-bound check but were
rejected before allocating the packed scratch pool. Both required
260,304,797,696 bytes of packed scratch against a remaining device budget of
233,361,693,081 bytes. These are admission predictions, not observed VRAM peaks.
The unchanged pool size indicates that lowering C alone did not address this
constraint. The older 220,270,952,448-byte overlap and this packed-pool size are
different quantities and must not be presented as a measured regression.

The follow-up packed-layout diagnostic has SHA-256
`6573e7b6554f68c35853109404e86377384b119f7d0e0675627a65e0a6a23514` in
`/tmp/codex-dio2-packed-ledger-20261021/planning-binary`.
It preserves disabled host backing and reports the existing logical lifetime
ledger on device-budget rejection too, before any oversized pool allocation.
This separates logical overlap from fragmentation without relaxing admission.

At C=5, the packed-layout diagnostic reported 252,703,145,984 bytes in 57
simultaneously live logical allocations at operation 252607. Thus fragmentation
alone does not explain the 260,304,797,696-byte packed pool. The largest temporary
was a 540 x 270 compact gadget decomposition (19,110,297,600 bytes), overlapping
a 2 x 540 full matrix (15,288,238,080 bytes) and a 540 x 1 multiplication workspace
(7,644,119,040 bytes). The one-column refresh preimage at this peak was only
178,257,920 bytes; it no longer accounted for the former 48.13 GB import.
Many 1 x 270 rows (3,822,059,520 bytes each) remained live through surrounding
loops. These figures are a logical lifetime report, not measured device usage.

The next backend change borrows structurally unchanged ports of mixed sequential
carries instead of making initialization and update copies. Changed ports retain
simultaneous-update staging whenever a returned value aliases a carried input,
so swaps remain valid. This removes proven redundant copies but has no claimed
production peak reduction until the next physical plan is inspected.


## Mixed-carry validation and production follow-up

The new mixed-carry GPU unit test passed five independent runs on the local CUDA
GPU with host backing disabled. Each run checks unchanged wide captures, changed
ports, and simultaneous swaps against the existing CPU executor, and checks that
the native loop body does not write the unchanged wide capture. This is a targeted
backend validation, not a complete iO round trip. The two existing sequential
liveness GPU tests still fail before execution because candidate timing is
`invalid time`; their memory and execution assertions remain unverified.

Production admission is being retried with frozen HIP binary SHA-256
`435302d2dfd75b68f2555b3c46625138d957833c28b291d4eaae68427e7104b1`
in `/tmp/codex-dio2-passthrough-20261021/planning-binary`. The managed driver
runs evaluation first, then obfuscation, with 110 input bits and host backing
explicitly disabled. Its production source matches the tested implementation;
the local test fixture was subsequently revised without changing production code.
This run is not yet evidence of successful admission or completed planning.


The CUDA workspace library compile gate subsequently passed without warnings
(`dio2-passthrough-workspace-cuda.log`). Increasing the supported streamed test
ring dimension from 8 to 256, with one warmup and three measurements, allowed
`test_gpu_sequential_carry_memory_tracks_liveness` to pass. The nested native
scratch test still failed; see its retained diagnostic log. This is consistent
with a sensitivity of tiny loop timing probes, but does not by itself prove the
cause of every rejected timing estimate.


The mixed-carry production run rejected W=1, C=17 before pool allocation:
packed scratch remained 260,304,797,696 bytes and logical overlap remained
252,703,145,984 bytes (57 allocations). Thus no production peak reduction
was established by that optimization. The follow-up C=9 lowering was stopped
to avoid repeating the same known constraint. Logs remain in the frozen run
folder; the service stop is intentional, not a device OOM.

The next action keeps gadget sources lazy until contraction. Column-local
parallel terms decompose the selected source entries, reuse these digits
across acted rows, and reduce their output columns through the existing bounded
parallel reduction. Row blocks are multiplied separately, avoiding the full
concatenated left operand as well as the full quadratic digit matrix. The
arithmetic remains the same exact CRT product; no cryptographic parameter or
noise threshold changes. Device validation and production admission remain
required before claiming a memory reduction.


The lazy column action CUDA unit test passed five runs (three at W=1 and two
at W=2), covering every column of two independent rows and both equal-basis
and strict-subset-source CRT rebases against the existing dense CPU arithmetic.
The scalar/family RHS consumer-schema regression passed. CUDA library and HIP
production-example builds passed without warnings. The next frozen production
binary has SHA-256
`920a649fea1e75cd9f832ab1cc3353f516e446ba628febe1f306cf303d8af77a`
in `/tmp/codex-dio2-column-action-20261021/planning-binary`. Its driver retains
110 input bits, unchanged production cryptographic parameters, no host backing,
and the evaluation-first W=1/C=17 search cap. Production planning is pending;
component arithmetic success does not establish the complete iO round trip.

The full CPU and CUDA workspace library compile gates also passed without
warnings for this source. The frozen AMD process remained live during the
W=1/C=17 physical-lowering phase at 22:40 UTC on October 20, with roughly
33,837,704 KiB resident host memory. A 12-second `perf` sample captured active
CPU work, but the release executable is stripped, so the sample does not yet
identify a source-level bottleneck. Neither this observation nor the currently
allocated device memory establishes the final planned VRAM peak. The HIP
workspace library compile gate is being run separately against the frozen
source; the running production executable is unchanged.

The first lazy-action production candidate completed lowering in 795.35 seconds
(1,638,982 operations and 3,653,640 values). W=1/C=17 was rejected before
scratch allocation: packed scratch was 243,119,685,632 bytes against
230,724,049,305 available bytes within the 90% memory budget. This is
17,185,112,064 bytes less packed scratch than the prior 260,304,797,696-byte
plan; it is a measured planning-size reduction, not a successful runtime peak.
The logical simultaneous-allocation ledger reports 241,300,668,416 bytes across
69 allocations. Full-width 1x270 rows dominate: 36 non-graph allocations and
19 graph allocations total 210,213,273,600 bytes. The shared 2x544 anchor is
15,401,484,288 bytes and the 1x544 view/copy is 7,700,742,144 bytes. These
are overlapping allocations from this candidate, not independent lower bounds
or proof that all those copies are mathematically necessary. The driver moved
to C=9; completed evaluation planning remains unverified.

The 90%-budget driver was intentionally stopped during the subsequent C=9
lowering (exit 143), with its logs and VRAM trace retained. A separate managed
run, `codex-dio2-column-action-95pct-production-20261021.service`, uses the same
frozen binary and cryptographic parameters with `MXX_GPU_MEMORY_FRACTION=0.95`.
Host backing remains disabled. The prior combined known requirement is
259,483,762,688 bytes, below the physical 274,542,362,624-byte device capacity;
raising the configured budget only reduces reserved headroom and does not
reduce actual memory usage. Successful allocation, representative measurements,
and both final stage completion markers remain to be verified.

The frozen-source HIP workspace library compile gate passed without warnings
(`cargo test -r --workspace --lib --features gpu --no-run`, 18m43s). A
402-file source comparison found 401 byte-identical files; the only difference
is inside the local `cfg(test)` mixed-carry fixture in
`crates/backends/src/gpu_physical_control.rs`. Its production prefix is
byte-identical. Thus the HIP gate covers the frozen remote test fixture; the
revised local fixture was exercised by the recorded CUDA tests. Source comparison
evidence is retained with the 95%-budget run.

At 95% budget, W=1/C=17 completed physical lowering at 23:05:10 UTC
and entered graph compilation at 23:05:14 UTC on October 20. The same
243,119,685,632-byte scratch pool was physically allocated: the retained
partial trace reaches 261,209,399,296 bytes of device VRAM usage. This is an
observed partial-run peak, not final planning residency. The physical capacity
is 274,542,362,624 bytes; host backing is still off. Representative GPU
measurements and final evaluation/obfuscation completion remain unverified.

The same W=1/C=17 candidate passed the post-compilation allocation check
at 23:09:33 UTC: tracked allocations were 252,566,704,724 bytes against
a 260,815,244,492-byte budget. GPU trial control schedules appeared from
23:11:45 UTC, and device utilization was observed at 100%. Small negative
loop-probe deltas also appeared; final timing-score validity must be checked
when measurement finishes. This proves neither final candidate selection
nor the final physical-plan construction has completed.

Evaluation W=1/C=17 completed candidate measurement without OOM at
2026-10-20T23:16:52.740641Z. Elapsed time from candidate lowering through memory release
was 1480.00 seconds. The logged modeled total was 1.7113473851703049e+27
seconds across 51,620 regions (zero region-cache hits for this first
candidate). This modeled quantity is not the observed elapsed time and
its extrapolation accuracy is not certified by the memory result. The
partial run's observed device peak is now 270,288,396,288 bytes. The driver
started C=9 for comparison; final evaluation selection/construction and
obfuscation are still pending.

A separate local CUDA toy diagnostic used the freshly built integration binary,
W<=1/C<=17, n=4, four 60-bit primes, base_bits=15, six levels, and the
existing Q=P=4 PRF profile. Numerical admission passed and candidate selection
completed in about ten seconds (selected W=1/C=17). The subsequent obfuscation
artifact I/O trial did not complete within the 300-second diagnostic limit; the
runner terminated the test at 302.03 seconds. The last reported I/O group was
site 3042. Sampled device usage reached 6,272 MiB; this is not a successful
round trip. Logs, command, binary hash, resource samples and exit status are
retained in `crates/io/test_data/dio2-column-action-toy-mod4-20261021/`.
A preceding Q=P=2 attempt was rejected before GPU execution because the PRF
profile does not fit the configured ring; no admission check was relaxed.
These local diagnostics did not alter the running AMD production executable.

Evaluation C=9 finished lowering at 2026-10-20T23:31:41.417408Z
(2,248,221 operations and 5,481,357 values). Its post-compilation allocation
check passed at 23:36:39.582361Z with 252,566,704,724 tracked bytes against
the 260,815,244,492-byte budget, exactly the same tracked allocation total as
C=17. This confirms that lowering C from 17 to 9 did not reduce this tracked
post-compilation total in this run. It does not yet establish C=9 measurement
completion, final candidate selection, or the final device peak.

Evaluation W=1/C=9 completed candidate measurement and release without OOM
at 2026-10-20T23:44:02.901542Z (1,630.16 seconds from lowering start).
Of 51,620 timing regions, 22,132 reused cached measurements (42.88%). Its
modeled total was 1.717458600155967e27 seconds, about 0.3571% above C=17;
these are extrapolated scores, not wall-clock execution times. The descending
sweep therefore stopped after two feasible candidates under the requested
strictly-less-than-25% rule and selected W=1/C=17. Final evaluation plan
construction is now running; neither the final stage marker nor its exit0
has yet been observed.

A 90-second local debugger diagnostic launched its own toy child (no attach
privilege or implementation change). At interruption a file worker was inside
`fsync(fd=36)`, another worker was reading, and the test thread was waiting.
The retained artifact snapshot contains 33,483 distinct files/inodes totaling
74,944,049 bytes: 16,729 published artifact files in one production and
16,749 canonical temporary files in the I/O-trial production, plus metadata
and two active temporary stages. The file store synchronizes each canonical
file before publication and synchronizes parent directories on publication.
This sample supports investigating small-file synchronization in the toy I/O
trial; it does not by itself prove the dominant cumulative bottleneck.
The debugger killed its child and exited0 after 90.48 seconds; this is diagnostic
success only, not round-trip acceptance. Evidence is retained in
`crates/io/test_data/dio2-column-action-toy-gdb-20261021/`.

A bounded toy comparison changed only base_bits from 15 to 6, retaining
Q=P=4, n=4, four 60-bit primes, positive sigma4, six levels, and all existing
numerical admission checks. Admission passed; the GPU artifact I/O trial
still did not finish within 300 seconds, and the runner terminated it at
302.06 seconds. Thus reducing this base alone did not resolve the observed
toy timeout. Evidence is retained in
`crates/io/test_data/dio2-column-action-toy-base6-20261021/`.

The final evaluation plan emitted its physical-plan marker after the final
post-compilation allocation check at 2026-10-21T00:02:02.618503Z:
`dio2-evaluate synthetic_input_physical_plan W_limit=1 planned_device_bytes={0: 252566704724} regions=51620 launches=0`.
This verifies final selected-plan construction, beyond candidate measurement.
At this checkpoint the driver has not yet provided the evaluation exit status;
obfuscation on this same frozen binary remains pending. The final marker is a
synthetic-input physical planning result, not cryptographic execution acceptance.

Evaluation planning then completed with `evaluate-plan.exit=0`, and the
driver verified `stage_planning_verified stage=evaluate input_bits=110`.
The recorded wall time is 4,405.60 seconds and peak host RSS is 89,544,888 KiB.
The observed evaluation-planning VRAM peak, including candidate measurements
and final construction, is 270,288,396,288 bytes on a 274,542,362,624-byte
physical device. This completes the evaluation physical-planning gate without
OOM, with host backing off and unchanged production parameters. The driver
has started the separate obfuscation planning process; its final gate is
still outstanding on this binary.

### Obfuscation lower-bound admission after evaluation completion

The same frozen binary rejected W=1/C=5, C=3, and C=2 before scratch
allocation. Each candidate required at least 302,126,727,168 scratch bytes
against 229,183,900,876 available bytes within the 95% budget. These are
planner admission failures, not actual GPU allocation OOMs. Their identical
requirements show that lowering C has not reduced this constraint. The driver
continues to the remaining candidate; obfuscation completion is still open.
The early admission path currently omits the lifetime ledger attached to
post-placement failures; a local diagnostic refactor is being compiled to
reuse that ledger without changing admission or allocation decisions.

The 95%-budget original run is terminal: evaluation exit 0, obfuscation exit 1,
and driver exit 1. C=1 did not reach scratch planning: metadata lowering
rejected available host RAM 7,582,728,192 bytes below its 7,600,355,533-byte
reserve. Obfuscation wall time was 848.70 seconds and peak RSS was
150,900,012 KiB. No obfuscation final physical-plan marker was emitted.
The archived final verifier reports incomplete; this run does not satisfy
the two-stage planning goal. The diagnostic-only refactor compiled for CUDA
and HIP; six existing non-device scratch tests passed, one device test was
ignored. An isolated C=5 diagnostic will stop after the first rejection.

### Affine column templates (2026-10-21)

The backend now lowers binary matrix operations once per device-owned column
interval. Native grid-stride kernels traverse the interval while C bounds the
active output-polynomial grid. Preimage sampling represents all full-width
tiles as one counted device loop and a possible tail as a second loop. Each
loop reuses its target tile, retry controls and sampling workspaces, gathers
its input using a resident tile index, and publishes directly into the final
output window. Seeds include both tile and attempt indices; failure stops
the run before another tile can overwrite its status. Covariance transforms
are shared once per device. The same lowering serves application graphs.

Column-plan metadata is O(device-owned intervals), with at most two preimage
bodies per interval, rather than O(ceil(columns/C)). This does not remove
full-size output or anchor allocations, nor the O(W) physical lane copies
used by parallel-loop lowering. It therefore does not establish that the
production graph fits VRAM or that all plan metadata is independent of W.

On the local RTX 4080 SUPER, five affected GPU tests each passed three
repetitions with identity, two-logical-device and three-logical-device
mappings: 45/45 successful executions. Duplicate mappings validate scheduling,
not physical multi-GPU capacity. The matrix test used actual C=1,3,11 with W=1.
The preimage test used actual C=1,3,6,4 with W=1: C=1,3,6 each produced
58 recursive operations, 79 values and one retry template; C=4 required
89 operations, 109 values and two templates because of the tail. Public
preimage relations, independent column randomness and replay were checked.
CPU and CUDA workspace library compile gates passed without warnings.
These targeted tests do not constitute the full iO toy round trip.
Evidence and source hashes are retained in
`crates/io/test_data/dio2-affine-columns-20261021/`.

The unchanged-parameter AMD production attempt after affine lowering completed
obfuscation lowering at W=1, C=1: 638,985 operations and 1,077,274 values.
Host metadata stayed within the guard (sampled peak RSS 66,771,576 KiB;
156.37 seconds wall time), but scratch admission rejected a lower bound of
302,126,727,168 bytes against 229,183,900,876 available bytes. The diagnostic
logical-span peak was 328,944,844,800 bytes across 93 live allocations. Numerous
1-by-270 evaluation-format matrices each occupied 3,822,059,520 bytes. The
sampled device peak of 17,780,510,720 bytes is not the memory required to run
the rejected plan: admission prevented allocating its scratch pools.
Obfuscation and driver exits were 1; evaluation did not start. The verifier
therefore records incomplete. HIP workspace compilation and the example
rebuild both passed without warnings. Source-equivalence and frozen-binary
hash evidence are archived with this attempt.

### Demand-driven family selection (2026-10-21)

Import provenance in the failed C=1 plan identifies the long-lived full rows
as selected members of private `runtime-carry-*` artifacts. The allocation
request can precede its final slice by over 200,000 physical operations.
The scope consumer scheduler previously drained pure descendants of each
completed loop, including family selections. For metadata-only families,
selection imports a complete member rather than releasing a resident loop
output. Eagerly draining these branches consequently retained many imported
matrices across unrelated loops.

Consumer draining now stops at static and dynamic family selections. Their
actual consumers pull them into the ordinary dependency traversal. Stateful
operations retain their order; each ordinary node still executes once.
Direct pure consumers of resident loop outputs remain eligible for early
execution. Three ordering tests pass, including both the existing early
release behavior and the new demand-driven selection case. Four affected GPU
regression tests passed three repetitions under identity, `0,0`, and `0,0,0`
logical mappings (36/36). These check nested import lifetime, carry updates,
staging reuse and captured family indices, not the full iO round trip.
CPU and CUDA workspace library compile gates passed without warnings.
The unchanged-parameter AMD production check is tracked separately in
`crates/io/test_data/dio2-demand-family-20261021/`; compilation and the local
regressions do not establish production memory admission or completion.
The same updated binary also passed all five affine-column/preimage GPU tests
under the same three mappings and three repetitions (45/45), covering bounded
plan metadata, tiled preimage public relations, shared-anchor replay and
one-attempt planning probes. The two affected regression sets total 81/81
successful GPU test executions; this remains separate from a full toy round trip.

The demand-driven production obfuscation stage completed with exit 0 and
both exact-110-input and final physical-plan markers. W=1, C=1 was measured
and selected; the final plan reports 157,711,341,756 device bytes and 18,086
regions. Wall time was 1,378.66 seconds and peak process RSS 149,240,400 KiB.
The final stage-specific sampled device peak was
238,962,704,384 bytes; this includes native/runtime reservations and differs
from the final plan's accounted device bytes. Neither value is an execution
certificate for real artifact payloads: this diagnostic uses synthetic inputs
and performs planning probes, not a full obfuscation. HIP workspace compilation
also passed without warnings. All eleven frozen source hashes match the
local manifest. Evaluation of the same 110-bit shape also completed, as below.

In the evaluation sweep, both W=1, C=17 and W=1, C=9 lower to exactly
986,226 operations and 1,695,372 values. The C=17 candidate completed its
measurement; C=9 reached compilation at 02:27:24 UTC. This is production-shape
evidence that these two column widths do not multiply operation/value metadata
by the number of chunks; it does not establish identical host RSS, arbitrary
W independence, or final evaluation planning completion. C=17 passed the
post-compilation allocation check at 252,566,704,724 bytes against a
260,815,244,492-byte budget. C=9 passed the same allocation check and completed
measurement at 02:37:41 UTC. The adjacent modeled scores were
1.7088673726882252e27 and 1.7105218183539646e27 seconds (about 0.097% apart,
not measured wall times). The configured less-than-25% rule stopped the sweep
after these two candidates and selected W=1, C=17. A broader manifest additionally
confirms 226 runtime Rust/CUDA/header files match the frozen remote source.

The selected evaluation plan completed final rebuilding and compilation,
reporting 252,566,704,724 device bytes and 51,624 regions. Both the evaluation
and complete driver exited 0; service state was inactive/dead with
ExecMainStatus=0 and Result=success. Evaluation wall time was 3,620.27 seconds,
with peak process RSS 51,769,980 KiB. Its final sampled device peak was
272,863,338,496 bytes against physical capacity 274,542,362,624 bytes: only
1,679,024,128 bytes of sampled headroom. Peaks use the three-second trace
within remote stage start/end timestamps and supersede interim live readings.
Both stages used 110 one-bit evaluator inputs, unchanged crypto parameters,
and host backing disabled; final verification found no OOM signatures.

This completes the production-shape synthetic physical-planning check for
both stages. It does not establish an instantaneous peak certificate, a full
artifact-backed execution/round trip, or a production cryptographic proof.
