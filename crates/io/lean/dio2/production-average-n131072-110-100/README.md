# Production correctness-claim export (n = 2^17)

`generated/` is the Lean export of the DIO2 correctness claim (`mxx_io::dio2::claim`) of the
label-hash protocol at the recommended production parameters of `crates/io/tests/dio2_parameters.csv`:
ring dimension `2^17`, 43 CRT primes of 60 bits, gadget base `2^30`, 38 levels, 492 smudge
digits, LWR PRF `nu = 1024`, `h = 31`, `Q = 256`, `P = 32`, 256 chain bits, 12 TurboSHAKE128
rounds, trapdoor and encoding error sigma 4, failure probability `2^-100`. The function is the
production residency driver's additive 1-bit state / 1-bit input function with 110 alternating
rows `[1,0,1,0]`, `[0,1,1,0]`. The export is graph-only (no lattice arithmetic is executed); it
states the claim, it does not prove it.

The generated modules are not checked in (about 420 MB). `crates/io/tests/dio2_claim.rs`
regenerates them from the repository root:

```sh
MXX_GPU_HOST_BACKING=0 MXX_IO_DIO2_RING_DIMENSION=131072 MXX_IO_DIO2_PRIMES=43 \
MXX_IO_DIO2_CRT_BITS=60 MXX_IO_DIO2_BASE_BITS=30 MXX_IO_DIO2_LEVELS=38 \
MXX_IO_DIO2_SMUDGE_DIGITS=492 MXX_IO_DIO2_PRF_NU=1024 MXX_IO_DIO2_PRF_H=31 \
MXX_IO_DIO2_PRF_Q=256 MXX_IO_DIO2_PRF_P=32 MXX_IO_DIO2_PRF_BUCKET_WIDTH=0 \
MXX_IO_DIO2_ERROR_SIGMA=4 MXX_IO_DIO2_TRAPDOOR_SIGMA=4 MXX_IO_DIO2_CHAIN_BITS=256 \
MXX_IO_DIO2_HASH_ROUNDS=12 MXX_IO_DIO2_STEPS=110 MXX_IO_DIO2_CLAIM_FAILURE_EXPONENT=100 \
MXX_IO_DIO2_CLAIM_EXPORT=$PWD/crates/io/lean/dio2/production-average-n131072-110-100/generated \
  cargo test -r -p mxx-io --test dio2_claim -- --nocapture
```

On 2026-10-22 the export took about 9 to 13 minutes and 32 GB of peak RSS. The obfuscation and
evaluation graphs have 22,879 and 44,392 scopes. `Dio2::protocol` closes the externally stored
PRF selector and table families with two identity publication stages (`input_artifacts_0`, the
136 tables; `input_artifacts_1`, the 136 selector families). Two independent exports (a
standalone exporter and the test above) were byte-identical; the SHA-256 of the files the
performance certificate reads are:

| File | SHA-256 |
| --- | --- |
| `Claim.lean` | `9a32a808ad5effe987b13f3072a2f76d41d279e0fa788b782d0ebe8e6ae964ff` |
| `stages.json` | `47a292bdb2fcd97310adf7c4b06a73ca5c3eb5e6ba0b98a5ae7f9f656a884f67` |
| `Ideal.lean` | `e51cbf66024da0962b4271a1b6b7dcd4829c2d07e560192c0cf7438be9a34b3b` |
| `Stage_input_artifacts_0.lean` | `0dcf5b47c5d40bcbc8b023c6776da4bdaf6478fd9d76581e1257f82ac91d4004` |

`crates/io/lean/dio2/performance-model` copies `Stage_input_artifacts_0.lean` and `Ideal.lean`
from this export. The correctness proof generator (`crates/io/lean/dio2/generator`) has not been
updated for the label hash, so no complete correctness proof targets this export yet; `proof/` holds the
unfinished n = 2^16 proof ported to this export (see `proof/README.md`).
