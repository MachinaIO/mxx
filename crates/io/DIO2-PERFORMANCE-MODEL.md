# DIO2 evaluation prediction from PRF throughput

This scalar model separates declared logical PRF work, retained invocation work in a frozen
evaluation graph, and encoded matrix size. It predicts one evaluation of one complete input.
It does not choose secure parameters, prove correctness,
plan memory, or measure a GPU. Parameters must come from the existing correctness/security
gates; helper counts must come from `step::helper_requirements` for the actual function.

## Declared logical workload equations

Let `L` be evaluator input bits, `c` evaluator chunk bits, and `T = L/c` complete steps.
Require exact divisibility: the model does not silently pad the function. Let:

| Symbol | Parameter |
| --- | --- |
| `N` | Ring dimension |
| `p, k` | CRT depth and bits per prime |
| `a` | Gadget base bits |
| `nu, Q, P` | PRF LWR dimension, input modulus, output modulus |
| `d` | Smudge digits, already selected by the noise/hiding gates |
| `H` | Number of helper automorphisms required by the actual function |
| `h` | Bits of the label hash's chain value (`LabelHashSettings::chain_bits`, 256 in production) |

The current implementation has `w = p ceil(k/a)` gadget columns, anchor width
`A = 2(w+2)`, and refresh component count (the `nu` labels and `h` chain bits of the label hash
replace the former `nu (nu log2(Q) + 1)` label matrix)

```
R = 2 [3 + nu + h + H + ceil(A/(2w))].
```

The label hash's public products (about 4.5 million per refreshing step and chunk at
production sizes) are not PRF output samples and are not counted by this model.

These mirror `Dio2Parameters::{columns,chain_bits}`, `dio2::anchor_columns`, and
`step::refresh_parts`. Count logical PRF output samples on the selected evaluation path:

| Role | PRF output samples per complete evaluation | Source |
| --- | --- | --- |
| Fresh secret | `(T-1) N` | `FreshSecretDeclaration::declare` |
| CBD fresh error | `(T-1) R w N` | `NoiseRefreshDeclaration::declare` |
| Refresh smudge | `(T-1) R p w N d` | `declare_refresh_noise`, `SmudgeDeclaration::declare` |
| Final output smudge | `N d` | Final `(1,1,d)` smudge layout |

Each raw PRF output has `log2(P)` bits, before the sign/CBD sampling LUT. Thus

```
B_total = log2(P) N [(T-1) (1 + R w + R p w d) + d].
```

This is a work normalization unit, not the Shannon entropy of the post-sampling noise,
the bit width of its integer representation, or its encoded matrix bytes. In particular,
a sign sample still costs one PRF output even though only one sampled bit is retained.
The helper automorphisms derive from the same secret and do not each require another PRF.
There is no `2^c` multiplier for one input's evaluation. Preprocessing stores every chunk
choice, whereas evaluation selects one choice per step. Input length alone does not define
the streaming function: its chunk width and helper requirements must also be supplied.

## Throughput and prediction contract

For role `r`, measure `M_r` completed outputs in `s_r` seconds on encodings:

```
rho_r = M_r log2(P) 3600 / s_r       # raw PRF bits/hour
E_PRF = sum_r B_r / rho_r           # hours per complete input
E_serial = E_PRF + E_other_compute + E_artifact_IO.
```

The role measurement must include the PRF, its role-specific terminal sampling LUT, and
packing into the sample columns. Exclude preprocessing and unrelated refresh decode work.
Count completed scalar outputs, not buckets, selector bits, ring coefficients, or artifact
bytes. A bare `lwr_prf` benchmark can provide an initial PRF-only rate, but cannot be labelled
as this role-compute rate without adding and measuring the missing sampler/packing work.
An end-to-end refresh rate that already includes decoding must not be added to decode time
again. One common rate can be entered for every role if a representative measurement
justifies that approximation; otherwise retain the four rates.

Logical-work calibration records pin a workload signature plus hardware, source revision, execution
configuration (including W/C, backend, device count, and memory/I/O mode), and evidence.
The signature includes all supplied shape parameters except input length, so changing
repetition counts permits reuse while changing the lattice or chunk shape rejects it.
Changing hardware or runtime configuration requires the caller to supply a compatible
calibration: the scalar tool cannot discover these properties. A signature is not a security
certificate and does not make an unmeasured throughput trustworthy.

Check at least several affordable output counts at the same production lattice parameters,
with repeated GPU measurements, and hold out one larger batch. Check that latency follows
`s(M) = alpha + beta M`, report residuals and variation, and use the saturated range for
throughput. If launch cost is material, use separate short-batch rates or an intercept model
instead of pretending one rate is valid for every batch. Validate a complete small streaming
evaluation against the sum, including non-PRF operations and file-store I/O. Do not extrapolate
a tiny-ring toy throughput to production lattice parameters. The tool supplies no synthetic
measured rate, confidence interval, or automatic claim of linearity.

The serial sum does not model GPU/I/O overlap, cache reuse, sustained storage limits, or
changes in batching at enormous scales. Evaluate multiple independent inputs by multiplying
the *online* prediction only when the same reuse and throughput assumptions hold.

## Calculator

From the repository root:

```sh
python3 crates/io/scripts/predict_evaluation.py crates/io/scripts/production-performance-model.json
python3 -m unittest discover -s crates/io/scripts -p 'test_predict_evaluation.py'
```

The checked-in configuration records the 110-bit production workload. It deliberately
contains no throughput: counts and a calibration signature are returned, while time fields
remain `null`. To predict time, add a `calibration` object to a copy of the configuration:

```json
{
  "workload_signature": "copy workload_signature from calculator output",
  "scope": "prf-role-compute",
  "hardware": "device model and count",
  "source_commit": "revision actually measured",
  "execution_configuration": "backend, W/C, batching and memory/I/O mode",
  "evidence": "durable measurement log path and measurement interval",
  "raw_bits_per_hour": {
    "fresh-secret": "measured decimal rate",
    "cbd": "measured decimal rate",
    "smudge": "measured decimal rate",
    "output": "measured decimal rate"
  }
}
```

Set top-level `non_prf_compute_hours` and `artifact_io_hours` independently to obtain
`total_evaluation_hours`; otherwise only `prf_compute_hours` is reported. Zero overheads
must be explicit assumptions. Integer counts are exact and time arithmetic uses Decimal.
`prf_compute_hours_exact` separately retains the exact rational value before decimal rounding.

### Use the actual evaluation graph

The default path reports `count_basis: declared-logical`. Those counts describe publication
domains; a role rate used with them must include the evaluator's effective recomputation
pattern. A standalone PRF throughput is insufficient. To recount retained invocations, pass
the producer's work record and the exact frozen graph together:

```sh
python3 crates/io/scripts/predict_evaluation.py MODEL_CONFIG.json \
  --execution-work test_data/dio2_execution_work/work.json \
  --evaluation-graph test_data/dio2_execution_work/graph.json
```

`MODEL_CONFIG.json` must contain the parameters of this exported graph, not the production
parameters when using a toy graph. The work producer records `model_parameters` (the complete
predictor parameter map), `ir_version`, `graph_spec_hash`, retained invocation anchors and
sites, pruned invocation count, and `scalar_outputs`. Missing producer metadata, changed
parameters, a changed graph hash, missing anchors, duplicate event ownership, or totals
disagreeing with the independent structural recount are rejected. The canonical hash follows
the Rust IR version 11 contract with the empty parameter environment used by `EvaluationWork`.
This is an integrity and multiplicity check, not authentication of an untrusted producer or
a proof that producer annotations cover every PRF operation.

The recount charges each site once per scope execution and traverses calls and loops with
their actual integer bindings. Multiple reads of one producer do not charge it again.
Loop counts proven independent of the index are multiplied without enumerating iterations;
index-dependent bounds are summed with a 100,000-iteration verification limit. Unsupported
cost expressions (including ring-derived integer expressions), open compile-parameter
environments, negative bounds, recursion and counts beyond Rust `u128` fail closed. Zero
iterations contribute no child work. The limit is a verifier limitation, not an estimate.

The result uses `count_basis: verified-execution`, includes the graph and execution signatures
under `execution_work`, and returns actual counts in `prf_outputs`. `logical_prf_outputs`
retains publication counts. **Preprocessed RHS storage always uses logical declarations**;
recomputing an existing PRF output does not create another stored key domain.

Calibration for this mode requires scope `retained-evaluation-prf-role-compute`, the returned
`execution_signature`, and a nonempty `projection_contract`, in addition to the usual
workload signature, hardware, source revision, configuration, evidence and role rates.
The execution signature conservatively pins the exact graph, invocation sites and full
parameter map; it does not permit automatic reuse after changing the number of steps.
`projection_contract` describes the measured retained row components, sampler/packing work,
sharing, repeated reads and any partial-prefix work included in the rate. The script checks
that this contract is supplied but cannot establish its empirical truth or that every
invocation has equal cost. Role-average rates require evidence covering the actual mixture
of retained projections. No counts-only run supplies a measured time.

## Lean certificate scope

`lean/dio2/performance-model` connects the current production protocol's native public-table
index types and ideal input length to the calculator's declared logical output counts and
exact rational time formula. `scripts/export_performance_proof.py` regenerates the certificate;
`scripts/check_performance_proof.py` kernel-checks it and rejects an intentionally altered total.
See that package's README for source hashes, commands and its distinction from the separate
execution certificate below.

That logical certificate alone does not count retained executions in `Stage_evaluate`.
The native relation lowers away PRF boundaries, and key-domain cardinality alone does not
establish how much work a demand-driven evaluator repeats or shares. The separate execution
certificate below uses application-owned boundary annotations and the same native graph to
check those multiplicities. Its retained-projection workload still needs matching throughput
calibration before predicting GPU time; a bare standalone PRF rate is insufficient.

The execution-cost layer must remain application-independent. `IRCost.lean` supplies generic
costed transitions, iteration and value-reuse rules; PRF roles, output widths, terminal
boundaries and throughput calibration belong to the application. No PRF-specific IR node,
DSL operation or backend change is required or authorized by this model. The existing
`Graph::operation_counts` recurrence already visits each frozen node once per scope
invocation and expands each call and loop with its bindings. Analysis memoization must not
be interpreted as sharing between executions.

The application-owned bridge is `dio2::cost`. Enable it with `Dio2::with_work_accounting()`
and read `Dio2::evaluation_work()` after evaluation graph construction. It records actual
deferred block reads in `evaluate_step`; each CBD/smudge block contains `N` scalar members
(smudge digits are separate block requests). Eager fresh-secret output is recorded once,
not on every mask or helper read. Both row components are candidate anchors; a surviving
invocation receives one event on a retained producer, independent of its number of ports.
Fully pruned invocations are counted separately and contribute no execution work.

Generic producer provenance now survives operation copies during lexical sealing and input
hoisting. `Graph::producer_map()` reconstructs it after the DSL context has been consumed;
`FreezeMap::resolve_unique` still rejects ambiguity. `Graph::execution_work()` uses the same
structural traversal as `operation_counts`, with opaque event labels and constant per-site
weights. It rejects missing producers, duplicate event ownership and overflow. Neither the
DSL nor backend needs application-specific changes. Accounting is opt-in and adds no graph
nodes; the record pins the exact evaluation graph specification hash.

These construction-derived counts are independently recounted by the predictor. The generated
Lean execution correspondence is checked separately for each exported graph, as described below.
A completion marker alone is insufficient if partial PRF work
is recomputed without completing another output; such work needs region/primitive accounting
or a calibration that explicitly includes it. Retained projections also need matching
calibration: recording an invocation does not establish equal GPU cost for every projection.

The graph-only regression `work_accounting_preserves_the_actual_evaluation_graph` compares
the same obfuscation's frozen evaluation graph with accounting disabled and enabled, and
writes `test_data/dio2_execution_work/{graph,work}.json`. It validates graph construction and
accounting only; it executes no cryptographic round trip or GPU workload.
It also builds `Dio2::protocol`, checks that its evaluation stage is exactly the counted
graph, and records that stage's hash and failure-probability declaration. The native export
uses the matching sampling-tape mode and facts association. The declaration is not a proof
of average correctness; the cost certificate is conditional on a native evaluation run.
Large external selector/table inputs may already use artifact storage. The protocol connects
them through identity publication stages with the same input contracts and selector
requirements; it preserves the recorded evaluation graph and its artifact references.
Conflicting types for one external artifact are rejected before export.

For the recorded 110-bit production lattice and sampler configuration, use a separate output
directory. `graph_export` supplies sampler parameters and the claim's probability exponent;
these are not extra throughput-model dimensions or new parameter-admission conditions.

```sh
MXX_IO_DIO2_TEST_WORK_CONFIG="$PWD/crates/io/scripts/production-performance-model.json" \
MXX_IO_DIO2_TEST_WORK_EXPORT="$PWD/test_data/dio2_execution_work_production" \
  cargo test -r -p mxx-io --lib work_accounting_preserves_the_actual_evaluation_graph -- --nocapture
```

The regression also emits native evaluation Lean modules and their counted companions from
the same validated graph. `lean-export.json` pins the graph hash, source hashes and dependency
order. `scripts/export_execution_proof.py` checks those sources and independently verified
execution counts, then generates a certificate connecting native counted execution, the
loop/call work recurrence, and the predictor's exact rational hours. For example:

```sh
python3 crates/io/scripts/export_execution_proof.py \
  test_data/dio2_execution_work test_data/dio2_execution_proof
python3 crates/io/scripts/check_execution_proof.py test_data/dio2_execution_proof \
  --environment "$LEAN_ENVIRONMENT"
```

The checker compiles every native/counting module and certificate, scans the reported axioms,
and requires an intentionally increased actual CBD execution count to fail. The small native
IR fixtures for shared fanout, separate calls, parallel loops and sequential state loops have
passed the kernel gate. Full DIO2 execution correspondence is complete only when the matching
generated DIO2 certificate passes; generation alone does not establish that result.

For an interrupted check, add `--resume`. A checkpoint is written after each successful
module. Reuse requires an unchanged contiguous prefix: every source, compiled artifact,
Lean executable, checker script, and compiled import dependency must match its recorded hash.
Changing one module invalidates that module and all following results. The altered-count
negative gate is always rerun, and only a completed check emits `verification-result.json`.
Logs retained across a resumed check can include an earlier failed attempt; the final result
and its source hashes identify the successful checked snapshot.

The two-step `N=8` execution certificate has passed this complete gate, including the native
evaluation modules, compositional cost proofs, recurrence/predictor equality, rational-hours
equality, and rejection of a CBD count increased by one. Its actual scalar-output counts are
`fresh-secret=8`, `cbd=34160`, `smudge=34160`, and `output=8`, or `205008` raw output bits.
The checked snapshot and log are in `test_data/dio2_execution_proof_final/`; its graph hash is
`841d857379200e4d76cd53c5a3b51d523c7f94ae5d314af0e0c3fa196a75c55a`.
The positive theorem reports use only `propext`, `Classical.choice`, and `Quot.sound`.
The deliberately invalid negative-gate section is logged separately and is expected to fail.
This toy result alone does not establish the production result below or a measured time.

The 110-bit production graph at the recommended parameters of `tests/dio2_parameters.csv`
(ring dimension `2^17`, 43 60-bit primes, gadget base `2^30`, 38 levels, 492 smudge digits,
256 chain bits, 12 hash rounds; `scripts/production-performance-model.json`) has passed graph
construction, unchanged-graph comparison, protocol identity, independent structural recount,
and the complete native/cost/time kernel gate, including altered-count rejection (2026-10-22).
The exported graph hash is
`f4c42bbf2a8ba5b8242433d6b31f091718a729f72a8204b17542252eaf2968a1`.
Its scalar-output invocations are:

| Role | Actual retained execution | Declared logical outputs |
| --- | ---: | ---: |
| Fresh secret | 14286848 | 14286848 |
| CBD | 149519179186176 | 3479590404096 |
| Smudge | 73563436159598592 | 73614214589054976 |
| Final output | 64487424 | 64487424 |

At five raw bits per output this is `368564777087795200` bits (declared logical:
`368088471291166720`). The native/cost/time certificate is in
`test_data/dio2_execution_proof_production_n131072/` (not checked in; regenerate with the
commands above, `MXX_IO_DIO2_TEST_WORK_EXPORT=$PWD/test_data/dio2_execution_work_production`
and `--config crates/io/scripts/production-execution-model-calibrated.json`). Every native, cost and
model/certificate module has passed, and `validation/verification-result.json` pins their
source hashes and the successful altered-count rejection. The four reported theorems
`execution_counts_match_python`, `native_counted_execution_iff`,
`native_evaluation_predicts_work`, and `execution_hours_match_python` use only `propext`,
`Classical.choice`, and `Quot.sound`. These are metadata-derived counts, not GPU measurements.
The symbolic hours prediction is the sum of each role's five-times-output count divided by
that role's calibrated raw-bit throughput per hour; with the rate measured on 2026-10-22
(below), `calibrated_execution_hours_match_python` proves 5.156e19 hours.

For comparison with stored program size, the tool also returns static RHS payload:
`2^c [2 b u K_total + 2 T]` matrices, where `b` is PBC bucket count and `u` its row width.
Each matrix has `w p ceil(N k/8)` bytes. This is not the PRF output-bit workload and excludes
non-RHS program payload and metadata. The 110-bit result matches the separately enumerated
333 production output families' RHS payload. No production program was generated to obtain
that number, and it is not a measurement of evaluation artifact traffic.

## Recorded parameter sets

`tests/dio2_parameters.csv` records production parameter sets found by the noise
search in `src/dio2/noise.rs` (simulation only, `BISECT=1`), one row per set, with
the date and the commit the search ran on (`-dirty` marks uncommitted changes). Every
row targets 100-bit lattice security (the row and encoding estimates, from
lattice-estimator) and an average-case decryption failure of `2^-100`, with 60-bit
CRT primes and the recommended LWR PRF parameters of
`crates/exponent-lut/tests/lwr_prf_parameters.csv` (`v = 1024`, `h = 31`, `Q = 256`,
`P = 32`). `gadget_columns` is `crt_depth * ceil(crt_bits / base_bits)`;
`refresh_parts` is `2 (3 + v + chain_bits + |K| + N_B)`. The predicted hours of the
`n = 2^17` row come from the measured PRF rate below; those of the `n = 2^16` row were
extrapolated from the H200 standalone LWR PRF log as per-output cost proportional to
`n * crt_depth * gadget_columns^2` (compute only, and with I/O). Neither row has run a
DIO2 round trip on a GPU.

## Measured PRF rate at the recommended parameters

On 2026-10-22, `crates/exponent-lut/tests/lwr_prf.rs` in estimate mode
(`MXX_EXPONENT_LUT_ESTIMATE_ONLY=1`) planned and timed the PRF as DIO2 evaluates it at the
`n = 2^17` row: `SELECTED_PARAMETERS=131072,43,0` keeps the complete 43-prime basis at every
level (no modulus drops) and `LEVELS=38` reserves the DIO2 chain, with 60-bit primes, gadget
base `2^30` and `nu = 1024`, `h = 31`, `Q = 256`, `P = 32`. It ran on one AMD Instinct gfx942
GPU (256 GiB, HIP 7.14) with the runtime defaults (W = 1, `DEBUG_HIP_MEM_POOL_VMHEAP=0`) and
selected C = 86 in every stage. Evidence: `crates/exponent-lut/logs/lwr-prf-amd-mi325x-dio2-estimate-2026-10-22.csv`
and the run log next to it.

| Stage | Compute (s) | With I/O trial (s) | Planned device bytes |
| --- | ---: | ---: | ---: |
| Preprocess | 2,022,286 | 2,076,999 | 85,952,598,892 |
| Encrypt | 14,394 | 11,119 | 27,504,884,772 |
| Online, one 5-bit PRF output | 2,517,994 | 2,579,918 | 143,981,704,120 |

One online output gives `rho = 5 * 3600 / 2,517,994 = 0.0071485` raw bits per hour of compute
(0.1716 per day; 0.0069770 per hour with the I/O trial). This is a bare LWR PRF output: the
role-specific sampling LUT and column packing are not measured, so one common rate is
entered for every role. `scripts/production-performance-model-calibrated.json` (declared
logical bits) and `scripts/production-execution-model-calibrated.json` (retained execution)
carry it as their calibration:

| Basis | Raw PRF bits | Compute hours |
| --- | ---: | ---: |
| Declared logical outputs | 368,088,471,291,166,720 | 5.149e19 |
| Retained evaluation invocations | 368,564,777,087,795,200 | 5.156e19 |

With the I/O-inclusive rate the totals are 5.276e19 and 5.283e19 hours. The logical
certificate (`lean/dio2/performance-model`) and the execution certificate are generated from
these configurations, so `calibrated_hours_match_python` and
`calibrated_execution_hours_match_python` prove the exact rational hours of these rates.
Non-PRF work and artifact I/O of the full evaluation are not included.
