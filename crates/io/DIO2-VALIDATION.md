# DIO2 implementation verification

Implementation branch: `redesign/full`, original base `1830090b9`. Integration
branch: `codex/diamond-io2-roundtrip`; no push. Raw evidence is retained in the
task scratchpad `redesign/e3/`. Production capacity remains under investigation.

## Hint reduction correction and current capacity (2026-10-18)

`Compose::next_rows` now uses the existing `parallel_sum` helper for the anchor
hint. The former member-zero initializer followed by `count - 1` additions did
not match the shared backend reduction recognizer. It retained four wide hint
terms even at W=C=1. The canonical first-two sum followed by `count - 2`
additions preserves the arithmetic order and exposes the same independent
parallel producers to backend concurrency selection.

The io unit suite passes (22 passed, one ignored). Four allocation-only probes
(n=128 and 256, obfuscation and evaluation) pass with the updated graphs. The
probes retain 27 60-bit primes, base 6 and width 270, and substitute a bound
requiring the production five-byte preimage coefficient representation. They
use reduced control counts and stop before CUDA Graph compilation/execution.
The evaluation pool falls from 751,251,456 to 661,671,936 bytes at n=128, and
both sizes double at n=256. The production-n projection decreases from
418,247,114,988 to 372,379,041,968 bytes, including the other allocation terms
and a conservative native-resource envelope. This still exceeds 256 GB per GPU
and excludes full production control counts and CUDA Graph/context overhead.
It is not a measured production peak or a capacity acceptance result.

Evidence: `codex-hint-sum-io-units.log`,
`codex-production-width-hint-sum-native-resources-{128,256}-{obfuscate,evaluate}.log`
and `codex-production-width-hint-sum-native-resources-summary.json` in the task
scratchpad. The successful GPU round trip below predates this correction; a
fresh round trip and the final repetition gate remain required.

## Current merge validation (2026-10-18)

The results below predate the merge of local `feat/exponent-lut` (`300d9124a`)
into `redesign/full` as `560ad24e2`. They are historical acceptance evidence,
not acceptance of the current merged implementation. The new full four-input
GPU round trip passed as recorded below. The final synchronization repetition
gate and production capacity investigation remain outstanding.

Two backend regressions were diagnosed after the merge:

- Packed scalar family replay replaced a whole-family binding with a single
  member's allocation, causing `physical view exceeds allocation`. Commit
  `336deb43f` preserves contiguous family storage on replay.
- Nested parallel waves dropped their enclosing host-loop identity. Selected
  streamed-carry imports belonged to that host loop, but the executor checked
  root imports instead, so it could launch consumers before the requested data
  arrived. The first observed divergence in the captured evaluation was the
  first refresh's two-row concatenation (operation 2746, region 116), reading
  `dio2/initial.4` and `.5`. Commit `224034ad9` propagates the enclosing loop
  identity and avoids joining requests issued outside the current range twice.

The selected-import regression failed before the fix (exit 101, 0.23 seconds)
and passed after it. This test and three related nested-loop/carry tests each
passed three GPU executions: 12 passes, zero failures. CPU and CUDA workspace
library compile gates and the production toy compile were warning-free.
The saved failing evaluation passed with ordinary production pooling, operation
ordering and I/O trials: `dio2/state = 1`, one test passed, exit 0, 837.95 seconds
(838.90 seconds process wall time). This is not a replacement for a fresh full
round trip. That four-input run passed, using the existing backend
`MXX_GPU_MAX_PARALLEL_INSTANCES=1` setting to avoid a known local W=2 planning
OOM; C remains automatically selected. Evidence uses the
`codex-selected-carry-*` task-log prefix.

The current noise model was also rerun for smaller toy candidates, without
evaluating ciphertexts on the CPU. Four 60-bit primes with base `2^15` pass the
model (168-bit maximum error, 180-bit minimum spacing), but increase the gadget
width from 12 to 16, so a runtime improvement is not established. Ring dimension
2 fails exact representation of the sampler distribution; two primes with base
`2^3` fail the noise bound. The accepted two-step/four-input scope is retained.
Evidence: `codex-selected-carry-parameter-candidates.log`.

### Fresh four-input acceptance after the merge

Runtime source `224034ad9` passed the complete two-step, four-input GPU test:
`1 passed; 0 failed`, exit 0, 3,063.92 seconds test time and 3,064.29 seconds
process wall time. Both target branches (`feat/exponent-lut` and
`codex/diamond-io2-roundtrip`) were fast-forwarded to `f285786d5` after the
second input passed, following the user's updated merge instruction. The same
running test then completed both remaining inputs successfully. Nothing was pushed.

| Stage | Seconds, including planning and trials |
| --- | ---: |
| Obfuscation | 872.022589 |
| Evaluate false, false | 556.553931 |
| Evaluate true, false | 536.814410 |
| Evaluate false, true | 546.517602 |
| Evaluate true, true | 551.435736 |

The unchanged toy uses n=4, six 60-bit primes, base `2^30`, two steps and all
four inputs. W is capped at 1 through the existing backend setting; C was
automatically selected as 48. The merged backend measures cold and steady I/O
waves; it no longer reads the historical `MXX_GPU_IO_TRIAL_WAVES` setting.

Planned payload peaks were 3,111,860 bytes for obfuscation and 5,342,364 bytes
for evaluation. The 1,022 three-second NVML samples observed a device-wide peak
of 5,244,977,152 bytes (5,002 MiB), including planning and CUDA overhead.
Execution-only peaks were 1,916,796,928 bytes for obfuscation and 5,114,953,728
bytes for evaluation. Sampling can miss shorter peaks. Host peak RSS was
3,669,508 KiB. Evidence: `codex-selected-carry-toy.log`, `-toy-vram.csv`,
`-toy-phase-vram.json`, `-toy.sha256` and `-toy.sh`.

This run exceeds 30 minutes. A four-prime/base-15 comparison is prepared, using
the same production binary and all four inputs; its performance is not yet
measured. The available production capacity is **256 GB per GPU**. The earlier
197.65 GB estimate covered only reduced-control obfuscation, not evaluation.
Also, preimage coefficient storage grows from four bytes at n=128/256 to five
bytes at n=65,536. New allocation probes must account for that width change;
the old subtotal is not a whole-program production fit claim.

## Historical accepted toy GPU round trip

The RTX 4080 SUPER test passed all four clear-function equality assertions,
`1 passed; 0 failed`, with normal exit **0**. Framework duration was
**1,647.73 seconds (27m28s)**; process wall time was 1,648.94 seconds. The
45-minute timeout did not fire. This acceptance includes the backend residency
changes and evaluator target/hint lane placement described below.

The toy retains two steps and all four inputs, n=4, Q=P=4, six 60-bit primes,
base 2^30 and twelve gadget digits. Its modeled worst-case error is 285 bits
against 300-bit spacing. It defaults to one backend I/O trial wave, honoring
an explicit environment override. W/C selection remains automatic.

| Stage | Seconds, including planning and trials |
| --- | ---: |
| Obfuscation | 404.169708261 |
| Evaluate false, false | 310.665406875 |
| Evaluate true, false | 310.291123144 |
| Evaluate false, true | 313.693374122 |
| Evaluate true, true | 308.2596357 |

Planned device payload peak: obfuscation **3,765,884 bytes**, evaluation maximum
**5,853,044 bytes**. The 550 NVML samples, at three-second intervals, recorded
**15,382,609,920 bytes (14,670 MiB) device-wide** across planning and execution.
During execution after preparation, obfuscation peaked at **3,082,813,440 bytes**
and evaluation at **6,197,084,160 bytes**. These device-wide readings include
context/driver/cache memory outside the payload ledger; sampling can miss shorter
peaks. Host peak RSS was 15,125,716 KiB.

The prior accepted version took 1,689.13 seconds and planned up to 16,775,008
evaluation payload bytes. The new payload is smaller, but the overall NVML
planning peak increased from 13,798 to 14,670 MiB; payload reduction must not be
reported as the same reduction in total VRAM. No assertions or inputs were
removed, and the unchanged toy remains below 30 minutes.

Evidence: `codex-hint-lanes-toy.log`, `codex-hint-lanes-toy-vram.csv`,
`codex-hint-lanes-toy-phase-vram.json`, `codex-hint-lanes-source.patch`,
`codex-hint-lanes-hashes.txt`, and `codex-hint-lanes-toy.sh`.
Frozen toy SHA-256:
`7646e2e3323a7e7ecf95d819504a7fa92675c8e35be7163880e5d97fd4b790e2`.

## Validation gates

- Workspace CPU units: **1,022 passed, zero failed, 21 ignored, 43 filtered**.
  Round-trip names were excluded; no CPU DIO2 round trip was run.
- IO tests include noise bounds, graph-size invariance and resident-family
  assertions. Initial private/state/hint outputs publish from parallel loops.
- After the CUDA zero fix, zero-integer, wide-integer and U64Le hash comparisons
  each passed five times in identity, `0,0` and `0,0,0` modes: **45 executions,
  zero failures**, including replay with two fresh hash keys per execution.
- The preceding backend memory/capture changes passed **5,475 GPU repetitions**
  (including 900 two-concurrent-lane sampler repetitions), with zero failures.
  These completed gates are separate from the latest 45 hash executions.
- CPU/GPU workspace library no-run and the final GPU toy build were warning-free.
  Rust was formatted with `cargo +nightly fmt --all`.
- Both full production graphs validate at n=65,536, 27x60-bit primes, base 2^6,
  64 levels and production label/part counts. This was graph-only validation.

Evidence: `codex-wide-member-cpu-units.log`, `codex-wide-member-cpu-build.log`,
`codex-zero-tag-fixed-gpu-build.log`, `codex-zero-tag-fixed-toy-build.log`,
`codex-zero-tag-fixed-results.txt`, `codex-shared-hash-final-results.txt`,
`codex-concurrent-workspace-results.txt`, and
`codex-wide-member-production-liveness.log`. Logical-device aliases do not
constitute validation on multiple physical GPUs.

## Implementation and diagnosed regressions

DIO2 exposes independent work through parallel loops. The generic backend chooses
concurrency and tile widths; no application concurrency controller was added.
PRF/CBD/smudge members are consumed where needed, retargeting processes individual
blocks, and initial and carried material is streamed through artifact families.
Key-only and row composition retain their shared helpers and noise recurrence.

The computational sampler reuses coefficient/evaluation tails after their final
readers, including an in-place NTT for the correction. Ordered equal-width tiles
share native P1/GQ/cutoff resources; covariance refresh explicitly depends on the
previous retry loop. R/E views share their stacked allocation. Allocation accounting
unions overlapping ranges rather than counting aliases repeatedly.

Fixed-shape public hashes are rematerialized inside parallel bodies. A failed
intermediate implementation memoized dead temporary node pointers and conflated
hash domains; a 32-domain regression reproduced it. Sealing original arguments
and caching only original node identities fixed it. Packed symbolic-width hashes
remain captures. The failed intermediate toy is not acceptance evidence.

Full production evaluation originally rejected member tag component 5 with value
`318893230573092864000` (69 bits). All three member-tag producers/readers now use
the existing Integer/Operand encoding through `HashTag::push_integer`, ensuring
constant, loop and runtime indices agree. Instance/domain U64Le tags are unchanged.
This changes member-tag bytes, so old hash-derived artifacts must be regenerated.
No new cryptographic hash encoding or truncation was introduced.

The first toy after that migration failed on its first evaluation
(`codex-wide-member-toy.log`, 747.10 seconds, exit 101). A focused GPU test reproduced
the cause: dynamic integer zero used an empty magnitude, while static/CPU BigInt
tags use one zero byte. CUDA now matches the host representation. The latest
45 comparisons and full four-input toy above validate the correction.

## Production capacity: unresolved whole-program peak

Nine native sampler/ownership smoke checks and two physical capacity diagnostics
passed at n=128, 27x60-bit primes, base 2^6, two anchors and W=C=1:

| Diagnostic | Planned bytes | n=65,536 projection with compact-width correction |
| --- | ---: | ---: |
| Sampler | 301,778,112 | 164,171,972,608 |
| Sampler plus eight retained caller rows | 361,508,216 | 194,753,785,856 |

The projection multiplies by 512 and adds 9,661,579,264 bytes for the production
preimage/cutoff width. Initial-output streaming removes 22,988,980,224 production
bytes from root return storage. These figures are payload estimates, not a
whole-program 200 GB certificate: context/driver graph metadata, other stages
and additional caller state are not covered by the synthetic sampler envelope.

The liveness diagnostic now inspects evaluation preimage artifact/family reads,
not only sampling nodes. Seven evaluation read sites appear in
`codex-evaluation-preimage-reads.log`. One enclosing step scope has
191,230,377,984 logical full-word bytes, but views/captures can overlap, bounded
values can be compact, and native scratch is additional. The logical sum does
not prove a physical peak in either direction.

A full-graph physical planning experiment used synthetic ordinary inputs with
explicit ranges: full label modulus for labels, [0,1] for this example's one-bit
state/chunks and Boolean step data. The n=64 attempt was rejected because the
production PRF does not fit that ring. The n=128 experiment exposed backend
metadata enumeration, expanded bit-position candidates, and scratch lifetime
issues. Family-wide artifact payload bounds, lazy captures, repeated wave
templates, direct device bit extraction, and scratch reuse now address those
issues. Import payload bounds are checked again when the payload is loaded.

This experiment is not a production execution or a capacity certificate. Its
latest exploratory binary included a subsequently removed native-body scratch
coalescing prototype. At W=1, C=135 its region pool occupied 4,188,727,296 bytes,
but CUDA graph compilation still failed. The search was explicitly stopped
(exit 143, 583.95 seconds). Do not extrapolate that failed candidate into an
accepted production peak. Allocation-specific extrapolation and small component
measurements take priority over further full-shape OOM searches.

Sampler evidence: `codex-native-alias-capacity.log` and
`codex-native-alias-capacity_retained_rows.log`. Full-plan diagnostic source,
binary hash, settings and logs use the `codex-full-plan-*` prefix. The least-change
choices were to reuse existing integer tag encoding and backend planning options.
No production end-to-end or whole-program 200 GB acceptance is claimed.

## Backend memory changes validated by the latest toy

The backend retains automatic W/C selection. DIO2 introduces no application-specific
concurrency controller. The current work also includes:

- Family-wide Int/TypedBlob artifact payload bounds, enforced at import, so a plan
  need not enumerate metadata for every member.
- Lazy integer artifact captures and repeated streamed wave templates, including
  nested Zip imports, with actual member indices preserved on replay.
- Device-side dynamic bit extraction with BigInt-compatible sign extension,
  without a candidate array proportional to the bit-position range.
- Deferred sequential carries, allocation-by-allocation rebinding of composite
  views, and explicit liveness for indexed pointer-table reads.
- Scratch reuse within host loops while preserving the whole lifetime of wave
  staging that can overlap replays.

Four new GPU tests compare short and long chains, check results against ordinary
matrix arithmetic, and assert bounded memory growth. They do not execute a CPU
DIO2 round trip. Broader testing found a regression when arena lifetimes were
shortened inside waves: streamed carry and read-ahead tests failed 21 of 330
repetitions. Restoring the whole-wave lifetime while retaining host-loop-local
reuse fixed the focused seven tests and all 330 subsequent repetitions across
identity, two-logical-device, and three-logical-device configurations.
Evidence: task logs `codex-wave-arena-smoke.log`,
`codex-wave-arena-{identity,double,triple}.log`, and
`codex-wave-arena-results.txt`.

The warning-free CPU unit run passed 1,022 tests (21 ignored, 43 round-trip-name
filters excluded) in nine suites. The warning-free CPU/GPU workspace compile gates
also passed. Both n=128 sampler diagnostics were repeated on the updated backend
and retained the allocation totals in the table above. Evidence: task logs
`codex-wave-arena-cpu-units.log`, `codex-wave-arena-workspace-build.log`,
`codex-wave-arena-capacity.log`, and `codex-wave-arena-capacity_retained_rows.log`.

The three affected replay/read-ahead tests also passed 300 repetitions each in
each of the identity, two-logical-device, and three-logical-device modes:
2,700 executions, zero failures. Evidence: `codex-wave-arena-sync-progress.log`,
`codex-wave-arena-sync-{identity,double,triple}.log`, and
`codex-wave-arena-sync-results.txt`.

Whole-program production capacity accounting remains unresolved; the latest
successful toy above validates the backend and application changes, not a
production end-to-end execution.

The evaluator constructs temporary targets inside refreshed-component lanes,
matching the obfuscator, and computes hint anchor parts as a parallel family with
the existing disjoint-column sum. All 22 DIO2 unit tests passed after these
changes, including graph-size invariance, residency, and noise checks. Both
full-production graphs validated. The largest enclosing evaluation parent
scope in the preimage-read diagnostic decreased from 191,230,377,984 to
91,913,453,568 logical full-word bytes. This is a liveness comparison, not a
physical allocation peak: captures and views can alias, and native workspaces
must be added separately.

Final application gates: `codex-hint-lanes-units.log`,
`codex-hint-lanes-{cpu,gpu,toy}-build.log`, and
`codex-hint-lanes-production-liveness.log`. Backend code was unchanged after
the 330 + 2,700 successful GPU checks. The final application graph was then
tested by the complete four-input GPU round trip.

## AMD validation in progress (2026-10-18)

The current candidate is `3401fe166` plus a backend conversion-cache scope change
and native event-destruction error propagation. Conversions created inside a
parallel body remain reusable within that body but do not extend their lifetime
across later sibling loops. This candidate has not yet passed a fresh complete
DIO2 GPU round trip and is not a production-capacity acceptance.

On the remote `gfx942` device (274,542,362,624 bytes of VRAM), HIP workspace and
DIO2 integration-test compilation passed without warnings. CUDA workspace
compilation also passed without warnings. The HIP runtime needs
`LD_LIBRARY_PATH=/opt/rocm/core-7.14/lib` on this machine; the first launch failed
before GPU execution because this directory was absent from the loader path.
No system loader configuration was changed.

The nested selected-carry import, parallel member reduction, shared-expansion
rematerialization, and shared compact-anchor preimage tests each passed three
HIP executions: 12 passes, zero failures. These smoke checks do not replace the
required synchronization repetition gate. Fresh application tests passed 22
DIO2 tests and 59 exponent-LUT noise tests, with one ignored diagnostic in each
suite. DIO2 residency and graph-size invariance assertions passed.

The smaller toy candidate uses `n=4`, four 60-bit CRT primes, base bits 15,
levels 6, input/output moduli 4, one smudge digit, trapdoor sigma 4, and stride
log2 zero. It retains two steps and checks all four inputs. The existing backend
W limit is one and C remains automatically selected. The remote attempt was stopped to prioritize the requested production planning
check. Obfuscation planning took 807.88 seconds; actual obfuscation did not finish
before cancellation. Its 361 three-second sysfs samples reached 17,856,974,848
bytes. This partial attempt is not a successful round trip or a complete peak
measurement, and no speedup is claimed.
Evidence: task artifacts `codex-remote-hip-gates.tar.gz`,
`codex-hip-cleanup-cuda-build.log`, `codex-current-io-units.log`,
`codex-current-noise-units.log`, and `codex-remote-runtime.sh`.

### Full-parameter HIP planning attempt

The requested real-device planning check used `n=65536`, 27 60-bit primes,
base bits 6, 64 chain levels, LWR dimension 1024, support weight 31, input/output
moduli 256/32, and 306 smudge digits. W and C were selected by the generic
backend without the toy's W=1 override. The stock `dio2_residency` example called
`runtime.plan` with synthetic ordinary inputs and deferred artifacts; this was
not a production ciphertext round trip.

Obfuscation planning failed after 195.11 seconds, exit status 1, before evaluation
planning. `finite_loop_count` rejected node 20 in the body of root parallel node
448: its count is 318,898,285,953,889,075,200, greater than `u64::MAX`
(18,446,744,073,709,551,615). This is a planning cardinality limitation, not a VRAM
allocation failure. The 66 three-second device samples peaked at 1,775,693,824
bytes; the requested large plan was not constructed, so this peak says nothing
about whether a complete production plan fits the device.

Evidence: `codex-remote-production-plan.tar.gz`,
`codex-remote-production-plan-summary.json`, `codex-remote-production-plan.sh`,
and the matching graph-only export `codex-remote-full64-bundles`. An initial
export with the example's default 16 levels failed the chain-level validation;
64 levels match the earlier full-parameter planning configuration.

### Wide logical cardinalities (validation in progress)

The backend now carries parallel iteration counts and artifact member identities
as `u128`, while resident buffer positions and physical wave widths remain
host-addressable. Wide device loop indices use the existing signed-word integer
encoding. Wave counts are calculated arithmetically, and private execution
scratch is discarded by production identity instead of enumerating every
possible member. These changes preserve the production parameter values.

On the same HIP device, the bounded streamed-plan test passed three times with
counts 7, 1,000,003, and 2^64 + 7. All three counts retained two wave templates
and equal operation, value, and export-template counts. The first attempt
exposed an incorrect signed-word physical view; representing the scalar as
three 8-byte words corrected that failure. This tests bounded GPU planning,
not execution of all members of the enormous family.

The file artifact store round-tripped distinct member keys with identical low
64 bits. The I/O worker test removed a private member above 2^80 while preserving
another production. Additional artifact tests passed 35/35, frozen wave geometry
and compact-plan tests passed 2/2, and non-device carry tests passed 2/2. DIO2 unit
tests passed 22/22, including residency and graph-size assertions; one diagnostic
was ignored. The latest full production planning run and fresh toy round trip
are still pending. No production memory-fit claim follows from these tests.

Evidence: `codex-wide-hip-attempt1.tar.gz`, `codex-wide-hip-attempt2.tar.gz`,
`codex-wide-host-tests.log`, `codex-wide-regressions.log`, and
`codex-remote-production-wide-plan.sh`. The incoming `feat/exponent-lut` GPU
zero-initialization and index-binding fixes are included through merge
`a6fe9ef4d` (source tip `177ded6cf`).

The next full-parameter attempt was canceled after 458.58 seconds (exit 143),
before resource admission completed. A brief CPU stack inspection located
repeated ring/type resolution in `append_fixed_child_candidates`. A symbolized
binary was verified to have identical `.text` bytes and virtual address before
using its symbols for the running process. That diagnostic attachment and
concurrent build make the canceled duration unsuitable as a timing comparison.
The sequential candidate builder now skips repeated type resolution when no
body output type contains a loop index. The non-device regression constructs
candidates for 3 and `u64::MAX` iterations and verifies equal plan sizes; it
passed. Index-dependent type checks remain in place. A fresh full-parameter
attempt includes this change; its result is pending.

Evidence: `codex-production-wide-canceled.tar.gz`,
`codex-static-type-diagnosis.json`, `codex-static-sequential-result.log`, and
`codex-remote-production-static-plan.sh`.

### Production mapped-host admission follow-up

The static-type planning fix reached allocation, but the actual full-parameter
HIP process was killed by the Linux global host OOM killer after 37.13 seconds
(exit 137; maximum RSS 158,212,304 KiB). Sampled VRAM reached 3,442,302,976 bytes;
this is not a completed-plan peak or a production fit result. The kernel reported
151,706,752 KiB of shared resident memory in that process.

The backend now budgets mapped import/export headers and host payloads before
pinning them, sharing one budget across nested lowering contexts. The existing
memory fraction applies to Linux available host RAM at candidate start, allowing
the planner to reject a candidate and try smaller parallel widths. The boundary
and overflow unit test passes; actual full production planning with this guard
is pending. This check is not an OS memory reservation or a cgroup-limit check.

The guarded full production attempt completed with exit 1 in 293.29 seconds:
all twelve tile-width candidates at W=1, including C=1, were rejected by the
mapped-host budget at root node 85. Maximum RSS was 128,710,024 KiB; sampled
VRAM peaked at 3,526,139,904 bytes, and minimum available host memory was
29,432,148 KiB. This proves graceful capacity rejection, not successful planning
or VRAM fit. The admission error now reports the largest admitted artifact slot
counts and byte totals to identify the remaining staging requirement.

Seven targeted HIP regressions passed three repetitions each (21/21): pooled
scratch zeroing, sparse resident bindings, wide integer hash captures, nested
selected-carry imports, parallel member sums, shared rematerialized expansions,
and shared compact anchor preimage replay. All logs assert one test passed;
these smoke checks do not replace the complete toy or synchronization gates.

### Streamed export slot lifetime pooling (validation in progress)

Mapped slot allocation is deferred until all wave lifetimes are known. The
backend shares same-sized host buffers across disjoint streamed wave intervals,
whose I/O consumers join before reuse. Parent/child and same-wave outputs remain
separate; ordinary asynchronous exports, import selectors, and device payload
slots remain private. The complete physical pool is admitted before any pinning.

The lifetime unit test and two existing slot-plan checks pass. A new GPU test
asserts physical slot sharing and compares two distinct artifact families against
the existing CPU primitive evaluator across two replays. It compiles; actual HIP
repetitions and full production planning are pending. This optimization alone
has not established production memory fit or a new toy round-trip result.

The new pooled-slot GPU test passed all three HIP repetitions (0.15, 0.15,
0.16 seconds), and CUDA/HIP workspace builds passed without warnings. Full
production planning then reached a different host OOM after 99.23 seconds:
maximum RSS 160,161,544 KiB, sampled VRAM 14,103,474,176 bytes. The kernel reported
159,978,084 KiB anonymous RSS and only 179,620 KiB shared RSS.

A separate bounded diagnostic stopped its own process at 20 GiB RSS and captured
a symbolized stack. It identified `lower_parallel_loop` collecting every parent
occurrence's cloned `ParamEnv` into `active_parallel_instances`. This metadata
scales with logical loop count even at W=1. Compact parent-occurrence metadata
remains required before production planning can complete; the diagnostic was
intentionally terminated and is not an acceptance run.

### Compact parent occurrence metadata (validation in progress)

Parent positions now have an arithmetic-range representation with `u128`
cardinality, membership, and lane checks. When descendant types, counts, and
parameter bindings are structurally independent of loop indices, lowering keeps
one representative environment and a range instead of cloning every parent
environment. Uniform nested streamed loops also retain full-wave/tail templates
rather than enumerating every wave. Index-dependent cases retain explicit
variants. Runtime reachability and replay cost counts use the same representation.

The wide membership unit test passes. New GPU coverage compares nested plans
with 7 and `2^64 + 7` parent occurrences and checks actual nested artifact contents
across replays. The nested wide-plan, nested artifact-content, and selected-carry
regressions each passed three HIP repetitions (9/9 total). CUDA and HIP workspace
compile gates passed without warnings. These smoke repetitions do not replace
the final synchronization repetitions or the complete toy round trip.

Full production planning now reaches native GPU scratch allocation rather than
failing while enumerating parent environments. The ongoing automatic W=1 search
has rejected these candidates on the 274,542,362,624-byte device:

| C | Requested shared scratch bytes |
| ---: | ---: |
| 1080 | 4,306,087,968,768 |
| 540 | 4,306,087,968,768 |
| 270 | 4,306,087,968,768 |
| 135 | 2,215,591,280,640 |
| 68 | 1,174,207,463,424 |
| 34 | 645,744,033,792 |
| 17 | 607,891,488,768 |

These are failed allocation requests for individual candidates, not measured
VRAM peaks or a lower bound at C=1. Smaller candidates and the complete
obfuscation/evaluation plans remain unverified. Remote jobs have explicit RSS
cutoffs to prevent another global host OOM; reaching a cutoff is a failed run.
The live evidence snapshot is `codex-production-parent-range-live.log`; final
results must supersede it after the process terminates.

The automatic search subsequently finished with exit 1 after 2738.86 seconds.
C=17, 9, 5, 3, and 2 all requested 607,891,488,768 scratch bytes and failed.
C=1 failed earlier in mapped host-slot admission: 94,571,185,096 bytes requested
against a candidate budget of 94,438,172,262 bytes. Its largest admitted slot
was the refreshing preimage artifact at 48,129,638,440 bytes. C=1 therefore
has no GPU scratch measurement from this run.

Sampled VRAM peaked at 29,655,584,768 bytes; the RSS guard sampled
131,522,524 KiB. These are observations from a failed search, not a
completed-plan peak. All twelve candidates failed; neither a complete
obfuscation plan nor an evaluation plan was accepted. The process returned a
resource error rather than being killed by the RSS guard.
Evidence: codex-production-parent-range-result.tar.gz and
codex-production-parent-range-summary.json supersede the live snapshot.

Allocation failure diagnostics now report the largest physical ranges and
maximum simultaneous arena bytes with its region, per device. This describes
the current lifetime model, not an inherent requirement of the computation.
A bounded diagnostic follow-up is in progress.

### Deferred hash and concat preparation (validation in progress)

A fixed W=1/C=2 diagnostic measured 580,953,047,040 bytes of simultaneous
graph scratch reference spans, with zero parallel-lane lifetime extensions.
The 607,891,488,768-byte pool therefore primarily reflects long-lived values,
rather than a large placement gap. Many 2-by-270 full matrices, each
7,644,119,040 bytes, were concatenated long before their decomposition consumed
them. Node-origin tracing identified adjacent Concat/GadgetDecompose nodes
inside root parallel body 448 (for example nodes 962/963).

The backend previously delayed GadgetDecompose and CenteredRebase while
preparing their deterministic hash and concat operands early. Consumer-local
rematerialization now includes those pure preparations transitively. Fresh
sampling, I/O, selections, and loop outputs still execute once. A new GPU test
compares shared hash/concat preparations at two consumers, both at the root and
inside an iterate, with the existing CPU primitive evaluator over two GPU
replays. The CUDA backend test build is warning-free and three host ordering
tests pass; HIP execution and actual production fit remain pending.

The modified backend subsequently passed warning-free CUDA and HIP workspace
library compile gates. The new hash/concat regression, existing shared-expansion
regression, and nested selected-carry regression each passed three HIP runs
(9/9). The new test took 0.29, 0.28, and 0.27 seconds. Full production planning
has restarted with automatic W/C selection; its capacity result remains pending.

The automatic full-production HIP planning run with deferred hash/concat
preparations rejected `W=1, C=17` at 2026-10-18 06:22:44 UTC with a shared scratch
request of 381,512,318,976 bytes. The corresponding pre-fix candidate requested
607,891,488,768 bytes. This confirms a reduction in the planner's allocation
request, not a completed execution or measured peak: allocation still failed.
The graph reference-span peak was 350,751,817,728 bytes; the separate arena
lifetime peak was 290,660,548,608 bytes. These peaks occur at different locations
and must not be added. Lower-concurrency candidates remain under investigation.

The deferred-preparation automatic production run finished with exit 1 after
2,758.11 seconds: all 12 candidates were rejected. At `W=1`, `C=9,5,3,2`
requested the same 351,813,500,928-byte shared scratch pool. The `C=2` graph
reference-span peak fell to 122,320,060,416 bytes, but the separate arena lifetime
peak remained 290,660,548,608 bytes. `C=1` stopped earlier at host-slot admission:
94,571,185,096 required bytes exceeded the 94,443,182,489-byte host budget.
The sampled device VRAM peak of 29,647,040,512 bytes only covers these failed
planning attempts; it does not establish production fit. The terminal log,
telemetry, and candidate details are archived in the task evidence directory as
`codex-production-deferred-prep-result.tar.gz` and its companion JSON report.

The remaining arena peak was traced to selected internal carry imports with
long actual read-to-last-use spans, rather than interval widening by the arena
packer. Family selections feeding deferred expansions now move to their first
consumer while still executing only once. Four host ordering tests passed;
CUDA and HIP workspace library builds completed without warnings. Twelve HIP
GPU smoke runs (four regression filters, three repetitions each) passed,
including the new family-selection regression. This establishes small-case
correctness only; production memory fit and the fresh iO round trip remain
pending. A full-parameter `W=1, C=2` diagnostic is measuring the changed lifetime
behavior before another automatic concurrency search.

The delayed-family full-production diagnostic reduced the W=1, C=2 shared
scratch request from 351,813,500,928 to 182,538,731,520 bytes and the arena
lifetime peak from 290,660,548,608 to 80,482,664,448 bytes. The graph reference
span remained 122,320,060,416 bytes. Allocation failed and teardown exited 139;
these figures therefore remain planner requests, not measured successful peaks.

A standalone HIP reproducer isolated an allocator limitation on the installed
HIP 7.14.60850 runtime: default hipMallocAsync failed for 182,538,731,520 bytes,
retained approximately 136 GB in its pool, and aborted during cleanup. Ordinary
hipMalloc succeeded, but production continues to use stream-ordered allocation.
With DEBUG_HIP_MEM_POOL_VMHEAP=0, the same hipMallocAsync/hipFreeAsync sequence
succeeded both alone and after a separate 25,903,059,556-byte allocation.
The latter used 208,441,791,076 pool bytes and returned both used and reserved
pool bytes to zero (exit 0). This is an allocation diagnostic, not an iO result.
Evidence: codex-hip-large-allocation-results.tar.gz in the task evidence directory.
The full-production automatic W/C attempt with this runtime setting later hit
the host RSS guard. The bounded-executable diagnostic below addresses that
host-memory failure; complete automatic planning remains unverified.

Native graph residency is now bounded under host or device memory pressure,
using the backend memory fraction. Every region is compiled during planning.
Large plans retain the physical operations and prepared resources, release the
native executable, and rebuild it before use with identical scratch barriers
and current bindings. Release after launch occurs only after the existing
explicit completion wait succeeds. Small plans keep their native executables.
Rebuild/upload time is included in measured region latency.

The change passed warning-free CUDA and HIP workspace library builds. All
21 HIP smoke runs passed: 12 existing related regression runs and nine new
nested-loop eviction/rebuild/rebinding runs (three each in identity, two logical
devices, and three logical devices). Duplicate logical mappings use one physical
GPU. These passes do not establish production fit or the fresh iO round trip.

The bounded-executable full-production W=1, C=2 diagnostic passed native graph
construction and entered actual GPU timing probes. It ended at the 1,800-second
diagnostic time limit (exit 124), not the host memory limit. Guard-sampled peak
RSS was 133,352,328 KiB; sampled VRAM peaked at 219,855,654,912 bytes. Several
probes completed, including after long intervals, but no complete obfuscation
or evaluation planning result was obtained. This is not a successful plan,
a completed production execution, or a 200 GB fit result. Evidence:
codex-production-bounded-graphs-c2-result.tar.gz in the task evidence directory.

The temporary allocation-failure diagnostic that enumerated graph values,
imports, and lifetime peaks has been removed from the final source. Allocation
errors still report the requested device pool sizes and allocation/range counts.
This cleanup removes diagnostic bookkeeping only; placement and execution are
unchanged. The active fresh HIP toy run uses the preceding diagnostic build;
the final repeated checks must use a rebuilt binary of the cleaned source.

The fresh bounded-graph HIP toy run was stopped after exceeding 30 minutes
(exit 143), without an obfuscation or evaluation correctness result. Its W=8
candidate finished timing, but teardown spent many minutes registering producer
waits for tiny GPU buffers. Two GDB snapshots inside gpu_device_buffer_free
showed hipStreamWaitEvent and different 16-byte buffer owners, demonstrating
slow teardown progress rather than a single stuck owner. Logs, source identity,
telemetry, and stacks are in codex-bounded-graphs-toy-canceled-result.tar.gz.
The canceled run lasted 1,871.55 seconds; sampled VRAM peaked at
117,711,306,752 bytes and guard-sampled RSS at 125,800,004 KiB. These include
planning resources and do not establish a successful toy execution peak.

Buffer destruction now queries producer completion without blocking. A completed
producer needs no additional stream wait; a pending producer retains the former
wait dependency. Free remains stream-ordered, and event-query errors fail closed.
The existing pool-reuse regression covers both an uploaded owner dropped without
an explicit wait and an owner dropped after download completion. CUDA/HIP build
validation, repeated GPU checks, and the restarted toy result are pending for
this change. No performance improvement is claimed before measurement.

The completed-producer change passed warning-free CUDA and HIP workspace library
builds. All 18 HIP smoke runs passed: pool reuse and native-region eviction/rebuild,
three runs each in identity, two-logical-device, and three-logical-device modes.
Evidence: codex-completed-producer-smokes-result.tar.gz. The fresh toy run is
active; full repeated synchronization checks and production planning remain pending.

Two further planner changes have passed warning-free CUDA and HIP workspace
library compile gates; GPU regression and round-trip validation remain pending:

- Region timing resets only the controls and retry state referenced by the
  measured region, rather than uploading the complete frame's state for every
  probe. Loop index and limit addresses participate in region-control matching,
  including child regions that read an enclosing index. Tests retain the existing
  whole-frame sampling coverage and add unrelated-control/retry-limit preservation.
- Placed-import scratch lifetime collection uses the existing member-to-owner
  index. The index contains the same associations as the former full group scan,
  including composite views and wave/read-ahead owners, in the same pointer order.
  This removes a scan across every allocation group for every placed import.
  A short instruction-prefix match in the symbolized build identified that scan
  as a candidate for the long evaluation-side host work; the complete 64-byte
  instruction sequence did not match across builds.

The active completed-producer toy binary predates both changes. It completed
obfuscation in 1,893.364587187 seconds including planning and is awaiting its first
evaluation assertion. Neither this intermediate result nor the compile gates
establish a completed round trip for the latest source.

Region probing now has a separate control lookup from production wave resets.
The probe lookup includes enclosing loop indices and limits; production resets
retain their status-only matching so a child wave cannot reset its enclosing
loop through the added probe metadata. This final separation passed warning-free
CUDA and HIP workspace library compile gates (probe-isolation build logs).
GPU regression execution and the latest-source round trip remain pending.

The completed-producer toy reached its 5,400-second guard without an evaluation
assertion (exit 124, wall 5,401.02 seconds). Obfuscation took
1,893.364587187 seconds including planning; evaluation planning did not finish.
Sampled VRAM peaked at 116,840,931,328 bytes and process peak RSS was
125,943,216 KiB. This is not a successful round trip or a production estimate.
Evidence: codex-completed-producer-toy-timeout-result.tar.gz, SHA-256
34b12c01a810c210e1da9d4ecd3e9df66a7038a0c6a7892deff87878a20e1402.

The probe-isolation/indexed-import source passed all 117 HIP smoke runs:
13 affected filters, three repetitions each in identity, 0,0, and 0,0,0 logical
device modes. Every log contains one successful test and zero failures.
This includes region sampling, unrelated control/retry preservation, native graph
eviction/rebuild, pooled buffer reuse, imported arenas, and streamed carries.
Both build logs are warning-free. Evidence, source identity, and both test binary
hashes are archived in codex-probe-isolation-smokes-result.tar.gz (SHA-256
cf9e374a4381ab52799af6bb8865e57bc858b5187d07e83b21e972bd2b119147).
The latest-source toy has started; the full 300-run synchronization sets and
production planning acceptance are still pending.

The automatic-W four-prime/base-15 HIP toy was stopped at the new 960-second
obfuscation feedback deadline (exit 143, wall 960.87 seconds), with no completed
obfuscation or evaluation assertion. Planning selected W=1, C=64 after exploring
W=1,2,4,8. A sampled execution stack waited in hipEventSynchronize; this does
not identify the slow kernel or prove a synchronization defect. Diagnostic logs
are preserved in codex-probe-isolation-toy-stage-timeout-result.tar.gz,
SHA-256 aaed18a610aa44d13a7c9a753f4e88ca6edec7be283eba053d292c634c25f15f.

The earlier successful 872-second obfuscation used CUDA, six primes/base-30,
and W capped at one; it is not a same-backend, same-parameter regression baseline
for the latest HIP run. A same-binary HIP comparison restores those parameters
and the existing W cap without rebuilding or repeating successful smoke checks.
This diagnostic is not final automatic-W acceptance. Subsequent feedback is
bounded to 16 minutes for obfuscation and 12 minutes for the first evaluation,
rather than waiting for the former 90-minute outer guard.

Short HIP diagnostics followed the early deadlines rather than restarting a full
round trip unchanged. ROCm profiler traces are unsuitable for identifying the
ordinary-run bottleneck here: a full-start trace stalled in an event wait until
the profiler finalized on SIGINT, after which planning resumed. The apparent
30/87-second waits in those traces must not be attributed to normal execution.

Ordinary timing instrumentation observed no region-completion wait above 100 ms
in its 90-second diagnostic. A separate 90-second run recorded 32,589 seed uploads
(total 4.90174649 seconds, maximum 0.000477023 seconds) and 51,510 launch preparations
(total 7.417498744 seconds, maximum 0.003920239 seconds). These include planning and
execution activity; they are not an isolated production latency benchmark.
No synchronization or seed semantics were changed based on these observations.
Temporary logging existed only in diagnostic overlays and has been removed from
the remote source; the local production source was never instrumented.

The latest-source CUDA comparison on the original RTX 4080 SUPER passed the first
input's semantic assertion: round trip verified for input [[false], [false]].
It used six 60-bit primes, base 30, n=4, and the existing W cap of one with C=48.
Obfuscation took 880.829661518 seconds (planning 454.984742009 seconds);
evaluation took 657.285377308 seconds (planning 354.927170533 seconds).
The assertion watcher then stopped the remaining inputs as requested (driver
exit 143). This establishes one verified input, not four-input or automatic-W
acceptance. Planned device payload was 3,111,604 bytes for obfuscation and
5,851,392 bytes for evaluation; sampled whole-device VRAM peaked at 6,042 MiB.
Evidence: current-cuda-toy-first-eval.json, current-cuda-toy-roundtrip.log,
current-cuda-toy-vram.csv, and the matching source/binary SHA-256 manifests.

Compared with the historical same-GPU/same-parameter run, obfuscation increased
from 872.022588593 seconds by approximately 1.01%; first evaluation increased
from 556.553931 seconds by approximately 18.1%. The evaluation difference is
an unresolved performance issue, not evidence of a correctness failure.
Full synchronization repetition sets and production planning acceptance remain
pending; this toy success does not establish that production fits 200 GB.

The ordinary six-prime HIP reference did finish obfuscation planning before its
early stop: 933.354655589 seconds, including a 922.088789339-second I/O trial.
The matching CUDA I/O trial took 450.850786777 seconds. Both plans had 207 regions
and 627,044 launches, with 129,687 exports and 129,683 published artifacts.
During the HIP trial, 640 control-schedule records account for only
4.673327278 seconds of control waits and 0.633936599 seconds of host scheduling;
artifact publish time was 1.526629117 seconds. Thus neither these control waits
nor publication explains the approximately twofold trial difference.
Plain graph launches are omitted from the control-schedule log and require
separate timing. A bounded diagnostic is investigating those costs.
