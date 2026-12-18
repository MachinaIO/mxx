# DIO2 logical PRF workload certificate

The certificate targets the recommended production parameters of
`crates/io/tests/dio2_parameters.csv` (ring dimension `2^17`, 43 60-bit primes, gadget base
`2^30`, 38 levels, 492 smudge digits, LWR PRF `1024/31/256/32`, 256 chain bits, 110 steps) of
the label-hash protocol, with `parts nu chainBits helperCount w = 2 (3 + nu + chainBits +
helperCount + blocks)`.

## Verified statement and boundary

This package checks the **declared logical key/output workload** of the recorded 110-bit
production protocol, and its conversion to a rational throughput prediction. This logical
certificate does **not** count lowered evaluation recomputation. The separate execution
certificate now checks the native execution/cost/model chain for both the toy and the 110-bit
production graph; see the execution correspondence section below. Neither package proves
physical elapsed time or validates empirical GPU throughput.

The input-publication stage (`Stage_input_artifacts_0`, the stage republishing the PRF tables)
and the ideal function in `generated/` are byte-identical copies from the production
correctness-claim export (`crates/io/lean/dio2/production-average-n131072-110-100`), not new
toy substitute definitions.
`certificate-sources.json` records hashes of the native Claim, stage mapping, these original
modules, the parameter configuration, and both Python tools used to generate the certificate.
The exporter checks that Claim imports the publication stage and ideal function. The package
imports those two modules, not the full production Claim or its evaluation graph.

The Lean certificate checks all 136 actual public table index types (four roles, 34 buckets),
and reads the stream length from the native ideal function's input type. It divides table
domains by the number of evaluator chunk choices and the PBC width to count the declared
keys per selected step. Repeating refreshing keys `T-1` times and final keys once is the
**model's coverage contract**, not a proved execution property. Bucket names/order and the
role interpretation come from the pinned `stages.json` and current PRF declaration convention.

Theorems check:

- finite refreshing-site cardinality for arbitrary step/key counts;
- actual declared-domain counts equal the Python result, for every native input value;
- the closed parameter formula equals that same result;
- raw output-bit totals equal the Python result;
- exact rational time expressions agree for **all** role throughputs;
- if a calibration is supplied, its exact rational predicted time equals the emitted value.

No extra assumption is needed for these arithmetic statements. Their axiom reports contain
only standard Lean axioms; no `sorry`, custom axiom or `native_decide` is used. This does not
verify the Python interpreter for every possible configuration: generated certificates check
the particular supplied configuration/result against the native types.

The certificate is generated from `scripts/production-performance-model-calibrated.json`,
which adds the PRF rate measured on 2026-10-22 (`crates/io/DIO2-PERFORMANCE-MODEL.md`) to
the parameters, so `calibrated_hours_match_python` also proves its exact rational hours
(5.149e19 hours). The nominal 110-bit bit total is `368088471291166720`. A deliberately altered total is
required to fail Lean checking. Decimal strings displayed by the calculator are rounded;
`prf_compute_hours_exact` supplies the fraction to which the calibrated theorem applies.

## Separate execution correspondence

The native evaluation relation has already lowered the PRF to matrix operations and loops.
It does not expose a primitive PRF-cost event. Counting hash samples alone does not establish
PRF counts: a PRF has many hash samples, and decoder/column demand can duplicate its work.
Conversely, a shared graph value need not imply repeated physical computation. Neither can
be silently equated with distinct declared keys.

The separate certificate uses application-owned PRF-output boundary annotations and generic
execution-cost semantics on the generated evaluation graph. It accounts for shared values,
repeated demand, sequential and parallel loops, and dead outputs.
The application-independent rules in `crates/ir-core/lean/IRCost.lean` now provide costed
iteration, erasure to the existing iteration relation, indexed cost sums, constant-cost
multiplication, and composition with free value reuse. They contain no PRF-specific concepts.
The checker compiles these rules and the IR entry point from this checkout. Connecting the
actual evaluation scopes and application-owned boundary annotations is handled separately by
`scripts/export_execution_proof.py`. Both the two-step `N=8` certificate and the production
110-bit certificate have passed the complete native/cost/time kernel gate and
altered-execution-count rejection. The production evidence is in
`test_data/dio2_execution_proof_production/validation/verification-result.json`. See
`crates/io/DIO2-PERFORMANCE-MODEL.md` for the checked snapshots, counts and graph hashes.
Use the execution counts with compatible retained-projection calibration, or include the
actual repeated-work pattern in an effective rate for the nominal declared counts. The workload certificate alone does not
justify borrowing a standalone PRF benchmark's rate for the whole evaluator.

Constancy of GPU throughput, linear extrapolation, non-PRF work, artifact traffic and
wall-clock prediction remain measurement/model assumptions rather than consequences of this
correspondence.

## Reproduce

From the repository root, with `PROTOCOL_EXPORT` naming the production `generated/` directory
(`crates/io/lean/dio2/production-average-n131072-110-100/generated`, regenerated as its README
states) and `LEAN_ENVIRONMENT` an existing built Lake environment (a Lake package with built
Mathlib and ir-core, for example `crates/ir-core/lean` after `lake build`):

```sh
python3 crates/io/scripts/export_performance_proof.py \
  crates/io/scripts/production-performance-model-calibrated.json \
  "$PROTOCOL_EXPORT" crates/io/lean/dio2/performance-model
python3 crates/io/scripts/check_performance_proof.py --environment "$LEAN_ENVIRONMENT"
```

The checker rebuilds both copied native modules and both proof modules in the local `.lake`
directory; it does not borrow their previously compiled proof results or modify the original
production proof package. Logs are retained under `validation/`. With dependencies available
locally, the package also supports ordinary `lake build`.
