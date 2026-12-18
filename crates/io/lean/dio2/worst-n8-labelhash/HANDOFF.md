# Handoff: toy DIO2 label-hash Lean correctness proof

Completed on 2026-10-26: the unchanged `GeneratedClaim.CorrectnessClaim` for this
**toy, worst-case n=8 label-hash package** is proved by `LHProof.correctness` in
`proof/LHCorrectRun.lean`. The theorem has no hypotheses. It applies the existing
`LHCorrect.correct` reduction to the newly proved `LHProof.correctInputs`, whose
`CorrectInputs.final` field is fully discharged. No proof holes or new axioms are used.
This result concerns this frozen toy package, not a production parameter instance.

Branch: `feat/exponent-lut-shake128`. Do not push. Work only in
`crates/io/lean/dio2/`; preserve the other agent's backend changes and pre-existing
scratch files. No GPU or remote execution is needed for these proofs.

## Current validation

- `validation/correct-run-build.jsonl`: all 1614 modules in the entry point's
  dependency closure pass, including 1350 package proof modules. Most dependencies
  are cached. `LHLabelRefreshRun` elaborated in 8.5 seconds and `LHCorrectRun` in
  8.7 seconds; actual label-key agreement elaborated in 176.7 seconds.
- `correctness-proof-gates.json` and `validation/correctness-proof-gates.log`:
  11 modules / 110 public theorem declarations pass. The recursive axiom audit
  includes `LHProof.correctInputs` and `LHProof.correctness` and their transitive
  dependencies. Only `propext`, `Classical.choice`, and `Quot.sound` are used.
- `validation/correctness-source-checks.json`: all 1350 reachable package proof
  sources pass the forbidden-token scan; ten continuation generators parse.
- The SHA-256 of `generated/Claim.lean` remains
  `41f94ef618e0fb3cfdfc10e152cdcc781c97ac3540344f2329b697c99f63d654`.
  The generated exports, claim statement, and original `correct` signature are unchanged.
- No correctness obligation remains for this toy claim. Historical notes below
  describe intermediate, superseded checkpoints and their then-open obligations.

## Build and audit

Run from `crates/io/lean/dio2/worst-n8-labelhash/`:

```sh
python3 ../generator/lean_build.py \
  --environment ../../../../ir-core/lean \
  --build .lake/build/lib/lean --root proof --root generated \
  --root ../../../../exponent-lut/lean/refresh_top/generic \
  --root ../../../../ir-core/lean --root ../../../../exponent-lut/lean \
  --timeout 600 --keep-going --jobs 4 \
  --log validation/correct-run-build.jsonl LHCorrectRun

python3 ../generator/proof_gates.py \
  --environment ../../../../ir-core/lean \
  --build .lake/build/lib/lean --root proof --root generated \
  --root ../../../../exponent-lut/lean/refresh_top/generic \
  --root ../../../../ir-core/lean --root ../../../../exponent-lut/lean \
  --claim generated/Claim.lean \
  --scope "Complete unconditional toy label-hash correctness and transitive axiom audit" \
  --output correctness-proof-gates.json \
  LHCorrectRun LHLabelRefreshRun LHHashLabelKeyRun LHLabelSourceKeyRun \
  LHRefreshOutputAt LHLabelSourceModel LHLabelSourceWire LHHashPublishedRaw \
  LHHashSourceKey LHHashLabelRun LHHashOffsetRead
```

The audit tool writes its own `.log`; redirect its console output to a different
filename if desired. Split/generalize a Lean module if elaboration exceeds about
ten minutes. Do not build every scratch file: `proof/LHStepSwitchGen.lean` is a
pre-existing failed experiment and is outside the completed theorem's dependency closure.

## Completed module map

| Module(s) | Role |
|---|---|
| `LHCorrectRun` | Unconditional `correctInputs` and `correctness` entry points |
| `LHInitialFullSampler` | Actual initial invariant and one shared sampler/mask witness |
| `LHHashStateRun`, `LHHashStateKeyFamily` | Actual first hash and its selected published key family |
| `LHHashLabelRun` | Complete encrypted label hash with one bounded clear monomial; `hash_label_run_with_raw` retains both raw and published payloads |
| `LHHashKeyIndices`, `LHHashLabelAgree`, `LHHashLabelKeyRun` | All actual label-hash key leaves and final published key agreement |
| `LHHashSource`, `LHHashSourceKey`, `LHHashPublishedRaw` | Certified inverse-256 normalization and actual raw decoder keys |
| `LHLabelSourceModel`, `LHLabelSourceWire`, `LHLabelSourceKeyRun` | Shared source relation and actual decoder row/key transport |
| `LHLabelRefreshRun` | Actual decoder 99, refreshed label relation and five concrete noise margins |
| `LHRefreshInvariantRun` | Full refreshed invariant using all proved object/helper/hint relations |
| `LHRefreshOutputAt` | Transport the chosen actual step witness through its published output tuple |
| `LHRunFinal`, `LHCorrect` | Final decoder obligation, then the unchanged generated correctness claim |

Continuation generators are in `../generator/` with matching `gen_lh_*` names;
read their docstrings before regeneration. `gen_lh_correct_run.py` emits the final
assembly. `gen_lh_label_refresh_run.py` emits the actual label decoder proof.

The source normalization preserves integer errors: its bound is
`(25+25)*8*Ba*(L.base/2) + initialSamplerBound`. Modular inverse scaling alone is
never used to claim a smaller integer error. The shared error relation is chosen
before quantifying over independent decoder lane witnesses. Final assembly uses
`lastInput_of_refreshed_body` to retain the actual chosen masks and payload.

## Historical checkpoints (superseded)

The sections below record earlier states in chronological continuation order.
Their statements that the final claim remains open describe those checkpoints,
not the completed status above. Their older conditional interfaces remain useful
for understanding the proof decomposition.

### Actual normalized label-key correspondence

- `LHHashLabelKeyRun.hash_label_keys_run` closes all 715 leaf equations from
  actual stage bodies and selected-family offsets. Build: 176.7 seconds.
  Closed captured-index bounds use kernel-checked `decide` after the proved
  index equation, avoiding incomplete simplification of runtime selectors.
- `LHLabelSourceKeyRun.label_source_keys_run` identifies every actual lane-187
  source key with `labelSourceKey`, combining the actual hash, sampler and
  public keys. Build: 4.9 seconds.
- `LHRefreshOutputAt.lastInput_of_refreshed_body` transports one actual step's
  invariant and payload through its published output tuple. This avoids
  requiring shared existential masks/payloads for all implementation witnesses.
  Build: 5.1 seconds.
- `label-key-run-proof-gates.json`: three modules, 15 theorem declarations,
  standard three axioms only. Generators have matching `gen_lh_*` filenames.
- Work in progress: `LHLabelRefreshRun` connects decoder 99 and its five
  concrete margins; `LHCorrectRun` assembles `CorrectInputs.final` and the
  frozen claim. Neither has passed yet. The final correctness claim remains open.

### Shared normalized label source and raw payload

- `LHLabelSourceModel.label_source_model` proves one shared normalized source
  relation from the actual encrypted hash and sampler/public rows. Its error
  bound is `(25+25)*8*Ba*(L.base/2) + initialSamplerBound`; the integer error
  is not scaled by the modular inverse of 256.
- `LHLabelSourceWire.label_source_wire` identifies every actual scope-107
  source row with that shared expression. It keeps the actual raw payload and
  an explicit seed identity, both supplied by the actual run.
- `LHHashSourceKey.hash_source_key187` proves the actual normalized decoder
  keys are the corresponding raw-key column action. `LHHashPublishedRaw`
  identifies its four raw reads with the actual published hash keys.
- `LHHashLabelRun.hash_label_run_with_raw` retains the raw payload and the
  published monomial for the same bounded exponent. The old theorem remains
  available with its original signature.
- These modules build in at most 8.7 seconds. Audit:
  `label-source-model-proof-gates.json`, standard three axioms only.
- Remaining: finish actual label-key agreement, instantiate normalized key
  correspondence and decoder 99, then assemble the refreshed invariant and
  `CorrectInputs.final`. The final correctness claim is still open.

### Actual hash key families and normalized label source

- `LHHashStateKeyFamily.hash_state_keys_run` proves all 1600 actual first-layer
  evaluator keys equal the selected slice of the four published 3200-member
  key families. It extracts both stages' own witnesses and discharges the seed
  and selected-chunk equality from the actual root inputs.
- `LHHashKeyIndices` proves all 176 actual label operand index identities:
  the obfuscation index is `1600*x + evaluator_index`, where `x : Fin 2` is
  the selected evaluator chunk. Eight chunks elaborate in at most 7.9 seconds.
- `LHHashLabelAgree` now proves the complete 220-step conditional output-key
  agreement, including actual Add nodes. It retains 715 explicit leaf equations;
  the actual run must discharge them with the preceding family/index results.
  Elaboration: 266.2 seconds, below the ten-minute split threshold.
- `LHHashSource.hash_source107` proves the actual inverse-256 row multiplication
  at bound `(25+25)*8*Ba*(L.base/2) + K*Bs`. It keeps the actual input/output
  rows and canonical output keys, preserving the right integer error unscaled.
  Transport of these canonical keys to decoder lane 187 is still required.
- Generators: `gen_lh_hash_state_key_run.py`, `gen_lh_hash_key_indices.py`,
  `gen_lh_hash_source.py`; full label agreement uses `gen_lh_agree.py`.
  `hash-key-family-proof-gates.json` audits 12 modules / 2097 theorem declarations;
  `hash-source-proof-gates.json` additionally records the whole-row digit dependency.
  Both use only the standard three axioms.
- Work in progress: `gen_lh_hash_label_key_run.py` / `LHHashLabelKeyRun` closes
  all actual read leaves using the selected-family offsets. Then connect the
  normalized source to obfuscation lane 187, close decoder 99, instantiate the
  refresh invariant and final run. `GeneratedClaim.CorrectnessClaim` is still open.

### Hash key contracts and whole-row decomposition

- `gen_lh_hash_key_lanes.py` emits 426 missing key-only lane/sum adapters in
  fifteen bounded chunks. `LHHashStateKeys` and `LHHashLabelKeys` now cover
  all 213 actual public sites of both hashes, using `--lane-import LHHashKeyLanes`.
- `LHHashStateSites` exposes the three first-layer evaluator site contracts.
  `LHHashSelectValue.hash_select_value` canonicalizes actual selector witnesses.
  `LHHashStateAgree` proves conditional first-layer output-key agreement,
  keeping both stages' enclosing indices independent (`--split --out-ports 0,1,2,3`).
- The agreement generator expands scalar notation in its defining file: Facts
  and source parts can assign different values to the same local notation.
  It now handles actual Add nodes and explicit output ports. Optional family
  leaves must only be used for families of matching cardinality; the label
  evaluator has 1600 members while the obfuscation publishes 3200 members.
- `LHMatrixDigits.decompose_columns_eq` identifies a whole-row runtime
  decomposition with the individual column digits, for exact regular layouts.
  This is needed by the actual inverse-256 source in scope 107.
- `hash-key-contracts-proof-gates.json` audits these completed modules. The
  unconditional label key agreement, label decoder 99 and final correctness
  remain open. Work in progress: `LHHashLabelAgree`, `LHHashStateKeyFamily`,
  and `LHHashSource`; do not treat their conditional contracts as a final claim.

### Complete actual encrypted label hash closed

- `LHHashLabelLinear_0` through `_3` prove all 44 actual chi and packing
  operations. `LHHashLabelBlocks_0` through `_3` assemble the sixteen parity
  paths and these operations into four blocks, with bound `176*T + 12*I`.
- `LHHashLabelEncoding.hash_label_encoding` composes all 220 actual trace steps
  with raw-label bound `331760*T + 20736`, where
  `T = (25+25)*8*(4*((25+25)*8*(L.base/2))+4)*(L.base/2)`.
- `LHHashLabelRun.hash_label_run` supplies the common signed-state family from
  the actual initial execution and `refreshInput`. It proves the actual raw
  keys/rows encode `256 * Xe e` and the actual publication is `Xe e`, for the
  same `e < 16`. No residual hash-sign, hash-index or circuit-encoding premise
  remains at this boundary. The retained initial mask identity is required.
- Generators: `gen_lh_hash_label_linear.py`, `gen_lh_hash_label_blocks.py`,
  `gen_lh_hash_label_encoding.py`, `gen_lh_hash_label_run.py`.
  Builds: linear chunks at most 49.3 seconds; blocks 10.8 seconds; complete
  encoding 8.9 seconds; actual run 9.8 seconds.
  `hash-label-run-proof-gates.json` audits twelve modules / 400 theorem declarations using only the standard three axioms.
- Next: normalize sampler-key source scope 107 by inverse 256, prove its
  actual key correspondence to obfuscation decoder lane 187, and close label
  decoder 99. The existing key-only hash lane adapters are missing; generate
  targeted missing adapters and canonical key site contracts before composing
  this agreement. Then instantiate `refresh_invariant_of_label`,
  `lastInput_of_refreshed`, and `LHRunFinal.final_of_lastInput`.
  The unconditional correctness claim remains open.

### Actual encrypted label parity products closed

- `LHHashLabelProducts_0` through `_15`, generated by
  `gen_lh_hash_label_products.py`, compose the sixteen actual eleven-factor
  normalized multiplication paths. Every path retains its actual clear payload.
  With `T = (25+25)*8*B*(L.base/2)`, a path maps input error `I` to `11*T + I`.
- The four paths in each block have real dependencies `A <- input`, `B <- A`,
  `C <- A`, `D <- B`. C and D are interleaved in trace order; their eleven-factor
  paths must be extracted by dependency rather than consecutive trace slices.
- `LHHashLabelBases`, generated by `gen_lh_hash_label_bases.py`, closes all
  three literal public-one base captures: the first product and the two packing
  reads. It derives the actual keys, ciphertext rows and clear payloads from
  the selector Facts and the common public-one encoding.
- Builds: parity paths at most 29.7 seconds; three bases 10.0 seconds.
  `hash-label-products-proof-gates.json` audits products and bases. Next connect
  all 44 linear chi/packing operations and four block assemblies, then the
  actual label run and inverse-256 sampler source. The final claim remains open.

### Actual normalized label operand reads closed

- `LHHashLabelOperands`, generated by `gen_lh_hash_label_operands.py`, imports
  eight bounded chunks for all 176 normalized public-multiplication operands
  in scope 706. Each theorem matches four actual key reads, two ciphertext
  reads and one clear read to the same finite preceding-state member.
- The result retains the raw signed-two encoding at its original integer error
  bound, while proving the actual inverse-two clear payload equals the chosen
  signed message. It applies no modular inverse to an error bound.
- Build: chunks at most 34.1 seconds. `hash-label-operands-proof-gates.json`
  audits nine modules / 176 theorem declarations. The final correctness claim
  remains open. Next compose the sixteen eleven-factor parity products, chi
  additions and four packing stages, then normalize decoder source 107.

### Actual encrypted first hash layer closed

- `LHHashStateEncoding.hash_state_encoding`, generated by
  `gen_lh_hash_state_encoding.py`, composes all 12 actual first-layer trace steps.
  The raw integer message is `2 * α` with `α = ±1`; keys, both ciphertext rows
  and the clear payload are the actual generated output wires. With
  `D = (25+25)*8*(L.base/2)`, its uniform error bound is `4*D + 4`.
  The B/C copies and their round phases are identified before chi arithmetic.
- `LHHashStateFamily.hash_state_family` lifts this relation over the actual
  1600-member parent loop and retains every actual output key, row and payload.
  `LHHashStateRun.hash_state_run` supplies its initial chain, clear-bit and
  public-one premises from the actual initial execution and shared `refreshInput`.
  Use the retained mask identity from `initial_full_sampler_with_mask_run`.
- Builds: composition 30.4 seconds; family 6.6 seconds; actual run 7.3 seconds.
  `hash-state-encoding-proof-gates.json` audits these three modules.
- Next: choose the signed-message family from `hash_state_run`, use actual
  dynamic family reads for all 176 normalized public operands in scope 706,
  compose its 220 trace steps, normalize sampler source 107 by inverse 256,
  and discharge decoder 99. The unconditional correctness claim remains open.

### Initial encrypted hash operands

- `LHInitialChain.initial_chain` and `initial_chain_rows` prove the actual eight
  initial chain-bit encryptions under the supplied initial mask at bound one.
  Their payload is `Xe ((8 * input) % 16).toNat`, including arbitrary integer inputs.
  `LHInitialChainRun.initial_chain_input_run` transports those rows to actual
  evaluator families `w_521` / `w_523`, with the external clear bits and root key.
- `initial_full_sampler_with_mask_run` retains the initial mask's scalar wire
  identity in addition to the existing complete shared sampler conclusions.
  The original `initial_full_sampler_run` signature is preserved. Use this new
  variant when constructing the final run witness, so initial chain encodings
  use exactly the same old mask as the other refreshes.
- `LHHashRelAlgebra` proves message addition, small-scalar multiplication,
  signed monomial shifts, negation and simultaneous key/row/payload selection.
  `LHHashOperand0` through `3`, generated by `gen_lh_hash_operands.py`, close
  the actual first hash layer's four input selections from uniform initial
  chain encodings, the initial public-one encoding, and matching clear payloads.
  They return a signed integer message, an actual key/row relation at bound one,
  and its exact clear payload equation. All selector and hash-key premises are closed.
- `LHHashOperandShared`, generated by `gen_lh_hash_operand_shared.py`, proves
  the actual B and C operand copies have equal keys and rows. Reuse operand 1's
  chosen integer message for operand 2 by these equalities; independently choosing
  two existential messages would unnecessarily require an injectivity argument.
- Builds: initial chain 5.1 seconds; run transport 4.7 seconds; full shared sampler
  with retained mask 6.6 seconds; relation algebra 7.8 seconds; operand modules
  at most 18.6 seconds; duplicated operand equality 4.7 seconds.
  `hash-operands-proof-gates.json` audits 9 modules / 92 theorem declarations
  with only the three standard axioms.
- Next: compose the first layer's 12 trace steps (`2555351990946549580`, scope
  526). They are three public multiplications, six sign/monomial operations,
  and three additions. With `D = (25+25)*8*(L.base/2)`, a uniform raw-state bound
  is `4*D + 4`. The two repeated B/C operands and their round-sign shifts agree.
  Use shared-parity chi arithmetic over `ErrorPoly 8` to return a signed-two
  integer message with its actual clear payload, then lift over the 1600 members.
  Compose the 220 label trace steps in scope 706 (176 normalized public sites)
  from that uniform state relation and public one. Finally normalize the sampler
  keys by inverse 256 in decoder source scope 107 and close label decoder 99.
  The unconditional correctness claim remains open.

### Actual clear label monomial closed

- `LHHashClearRun.hash_clear_raw` derives the actual raw label output
  `w_706_6 cS 0 = 256 * X^e` for some `e < 16`, from the root body, the actual
  step input tuple and the refresh-step body. `hash_clear_publish` proves the
  actual published `w_787_0 cS 0 = reducePoly (Xe e)`. There are no residual
  clear-state sign, parity-index or chi hypotheses at this boundary.
- Module map: `LHHashContext` extracts the actual label call; `LHHashIndices`
  imports eight small chunks proving all 176 captured index equations;
  `LHHashPairs` proves all 44 duplicated C/D reads agree; `LHHashChiBase` and
  `LHHashChi_0` through `_3` derive the four signed chi equations; and
  `LHHashStateSigns` uniformly proves signed-two closure of the preceding
  1600-member state. `LHHashSigns` contains the shared ring and selector lemmas.
- Generators: `gen_lh_hash_context.py`, `gen_lh_hash_pairs.py`,
  `gen_lh_hash_chi.py`, `gen_lh_hash_state_signs.py`, `gen_lh_hash_clear_run.py`.
  Run the clear-run generator after its chi and state-sign generators when
  regenerating this layer. Index and pair generation is shared by imports.
- Builds: index chunks at most 6.6 seconds; pairs 5.4 seconds; chi chunks at
  most 11.7 seconds; uniform state signs 11.3 seconds; clear run 6.5 seconds.
  `hash-clear-run-proof-gates.json` checks 20 modules / 938 theorem declarations,
  with only the three standard axioms. The frozen claim was unchanged.
- Remaining production obligation: prove the encrypted hash-state and label
  relation, normalize its sampler-key source, and close actual label decoder 99.
  Then combine that label relation with `refresh_invariant_of_label`, the clear
  payload above, `lastInput_of_refreshed`, and `LHRunFinal.final_of_lastInput`.
  No unconditional `CorrectInputs.final` or correctness claim is yet constructed.

### Normalized hash multiplication and signed parity arithmetic

- `LHScaledPublic` proves public multiplication when the left raw message carries
  an invertible scalar and the right key is scaled before decomposition. The
  resulting message and right error use the normalized scalar. The left error
  only undergoes gadget-digit multiplication; no modular inverse is applied to
  an integer error bound.
- `gen_lh_sites.py --normalized-public` emits `LHScaledHashSites` and six chunks
  for all 210 public multiplication sites in current trace `14814343354807005356`.
  The actual key scaling and modular inverse equations are discharged, rather
  than retained as site premises. Ordinary relation and gain premises remain.
  Existing default generator behavior is preserved.
- `LHHashSigns` proves sign multiplication, finite parity products, shared-parity
  chi arithmetic, gain one, and sign preservation by the round constant.
- Builds: scaled algebra 8.2 seconds; site chunks at most 51.3 seconds; signs
  4.8 seconds. `scaled-hash-proof-gates.json` audits 10 modules / 1275 theorem
  declarations, using only `propext`, `Classical.choice`, and `Quot.sound`.
- The actual clear hash-state signs, the correlated parity indices, the encrypted
  hash relation and the label refresh still need connecting. The final claim
  remains open.

### Refreshed invariant reduced to its label fields

- `LHRefreshInvariantRun.refresh_invariant_of_label`, generated by
  `generator/gen_lh_refresh_invariant.py`, combines all actual private, state,
  public-one, eight helper and hint outputs under the same `newMask`, initial
  invariant, trapdoor and full sampler relation. It returns `refreshedInput` at
  coefficient bound one, with the actual local anchor and selected transition state.
- The only object-specific fields retained are the label relation and bounded
  monomial payload. No decoder operational hypotheses are retained for the other
  fields. Build: 5.8 seconds. This is a conditional assembly theorem, not a proof
  of the unconditional correctness claim.

### Clear label packing and publication normalization

- `LHHashPacking` proves the literal packing recurrence and its four-stage scale:
  signed chi values `±2p` produce `256 * X^e`, with the four Boolean bits determining
  `e`. `hashPack_normalized` cancels this scale with any certified inverse.
- `LHHashPackingRun`, generated by `generator/gen_lh_hash_packing.py`, proves the
  actual initial selector chooses literal one, exposes all four actual scalar
  recurrences (`w_6635`, `w_6694`, `w_6753`, `w_6812`), and connects their output
  to `256 * X^e` **conditional on the four signed chi equations**.
- Publication loop `parallel_sequential_generatedRoot_79_787` is not a plain copy:
  it scales by `219089036031829445592811799854487743320524387605977847215365204910691587089`,
  the inverse of 256 modulo `modulus_0` (`256 * inverse = 1 + 31 * modulus_0`).
  `hashPackInverse_spec` and `hash_pack_publish` prove that this actual loop
  publishes the unscaled monomial. The initially suspected scale mismatch is resolved.
- Builds: generic arithmetic 11.3 seconds; actual wire/publication bridge 7.2 seconds.
  No generated export or frozen claim was changed. The signed chi equations, their
  connection to the preceding hash-state family, the encrypted hash relation and
  the actual label refresh remain open. These are not an unconditional payload
  theorem or a proof of `GeneratedClaim.CorrectnessClaim`.

### Complete actual helper refresh assembly

- `LHHelperRefreshRun.helper_refresh_run` proves every one of the eight actual helper
  outputs `w_771` is a relation under the shared `newMask`, destination domain one,
  target `unitPair (helperMask (2 * jm + 1) newMask)`, and coefficient bound one.
  All decoder operational premises and all five concrete CRT margins are discharged.
- `LHHelperSourceRun.helper_source_run` chooses one source error per valid column,
  before its prime lanes; the error has the uniform `initialHelperLutBound`.
  `LHHelperRowLocal`, `LHHelperObjectLocal` and `LHHelperStepLocal` retain this local
  existential while assembling the actual fresh error. This avoids an unjustified
  shared-error assumption across independent gadget witnesses.
- `LHHelperIdentities` proves identity substitution, member/automorphism correspondence,
  and the actual packed lane's identity selector. Builds: source 8.4 seconds, row 10.0,
  object 7.0, step 6.7, final helper assembly 6.9 seconds.
- `helper-refresh-run-proof-gates.json` audits six modules / 19 theorem declarations
  with only the standard three axioms. Remaining: label refresh and its clear monomial
  payload, assemble the refreshed invariant, then construct `CorrectInputs.final`.

### Actual helper automorphism LUT

- `LHHelperLutRun.helper_lut_run` consumes the full shared sampler relation and the
  initial invariant, and proves the actual column-local helper LUT encodes the selected
  automorphism of `newMask`. Its target is the reduced substituted mask times
  `unitPair tp`; its explicit bound is `initialHelperLutBound`.
- All LUT operational premises are closed using the seven published switching branches,
  the invariant's helper relations, and pure decoder input-wire transport. Build: 7.8
  seconds. `helper-lut-run-proof-gates.json` audits the theorem with only the standard
  three axioms. The source-error existential still must be retained inside each column
  and then lifted through the row/object/step assembly.
- `generator/lh_decoder_wire_rules.py` provides bounded pure-wire simp closures, stopping
  at the step context and rejecting witness-dependent wires.

### Actual helper sources and keys

- `LHHelperSource.helper_source_wire` follows the actual column selectors: member zero
  uses sampler row 3015; other members use component one of the local helper LUT;
  component one of the source pair uses public-one row 307. `helper_source_keys195`
  proves the matching decoder source-key selection, with selector values explicit.
- `LHHelperFamiliesRun.helper_families_run` transports all four seven-branch switching
  families through root packing and the actual parent lane outputs. No uniqueness of
  independently valid lane witnesses is assumed. It builds in 5.0 seconds.
- `LHHelperKeyRun.helper_key_run` closes all seven leaves of `LHHelperKeyStep` on the
  actual run, using shared sampler keys, those switching families and the seed atoms.
  It builds in 5.9 seconds. Source selection builds in 4.5 seconds.
- `helper-source-proof-gates.json` audits all three modules (39 theorem declarations)
  with only the standard three axioms. The local helper LUT relation and its per-column
  source error are the next connection; label correctness and the final claim remain open.

### Helper LUT plumbing checkpoint

- `LHHelperKeyGen` proves key agreement of the variable one-branch helper LUT in
  `scope_109` and decoder lane 195. `gen_lh_agree.py` now explicitly transports the
  branch index as well as its matrix/hash arguments; omitting it previously exhausted
  four million heartbeats. The corrected module builds in 4.9 seconds.
- `LHHelperKeyStep` lifts this to decoder 103's column contexts, with seven explicit
  leaves (sampler keys, switching families, seed). It builds in 19.5 seconds.
  `gen_lh_declift.py` preserves bounded quantifier types when parsing residues and
  selects the final trace even when error contexts precede the trace stream.
- `LHRefHelperSwitch` proves the actual seven helper switching branches have coefficient
  one and transports their rows to published families 142/144/146/148 (seven members
  per refreshing instance). Build: 7.0 seconds.
- The helper source LUT consumes both sampler rows. Its source error must be chosen
  inside each valid decoder column body: arbitrary independent gadget witnesses do
  not imply a single shared source error across all columns. Keep this existential
  inside the per-column source contract when lifting the helper refresh assembly.
- The helper refresh, label refresh/payload, refreshed invariant and final claim remain
  open; these key/switching theorems do not close those obligations.

### Shared full sampler encoding

- `LHInitialFullSampler.initial_full_sampler_run`, generated by
  `generator/gen_lh_initial_full_sampler.py`, retains the full two-row sampler relation
  and its second-row equation under one chosen `newMask` and error vector. Use these
  shared witnesses for the helper LUT and the already closed refresh fields.
- Build: 5.8 seconds; `full-sampler-proof-gates.json` passes the theorem and its
  transitive axiom audit with only the standard three axioms. Helper and label refreshes,
  the clear label payload, `S_1`, and the final correctness claim remain open.

### Hint refresh assembly

- `LHHintZeroSource` proves the actual hint decoder object source and both selected
  source key rows are zero. Its `select_two_same` lemma uses the actual valid selector
  witness and does not constrain the selector value externally.
- `LHHintRefreshRun.hint_refresh_run`, generated by
  `generator/gen_lh_hint_refresh_run.py`, closes the actual `w_785` hint under the shared
  `newMask`, with coefficient bound one and anchor `anchorRow (w_780 0)`. It uses the
  same initial invariant and fixed sampler row as the private/state/public-one results;
  no decoder operational premises remain.
- Build: 7.3 seconds; `hint-refresh-run-proof-gates.json` passes 2 modules / 9 theorem
  declarations with only the standard three axioms. Label and helper refreshes,
  clear label payload/monomial correctness, `S_1`, and `CorrectInputs.final` remain open.

### State and public-one refresh assemblies

- `LHStateRefreshRun.state_refresh_run` derives the transition source relation using
  `transition_run`, transports its key with `refresh_keys_run`, and selects the actual
  source row/key with `LHStateSource`. The actual `w_514` output encodes
  `Xe (2 * selected transition value) * unitPair tp` under the shared `newMask`, bound one.
- `LHPubRefreshRun.pub_refresh_run` and `LHPubSource` use component zero of the sampler
  row and component one of the initial public-one row. A single error vector
  `![samplerError, publicError]` is chosen before all decoder bodies. The actual `w_776`
  output encodes `unitPair newMask`, bound one.
- Both results share the initial invariant and sampler row with `private_refresh_run`;
  all decoder operational premises and concrete margins are discharged. Normalize
  destination seed aliases (`w_367` / `w_775` to `w_308`) explicitly before applying
  the decoder assembly. Otherwise elaboration can exhaust eight million heartbeats
  trying to reduce the large input tuple.
- State assembly builds in 10.7 seconds; public-one in 7.5 seconds; source modules in
  4.5 seconds. `state-pub-refresh-proof-gates.json` passes 4 modules / 64 theorem
  declarations with only the standard three axioms. The label, helper and hint
  assemblies, refreshed invariant, and final correctness claim remain open.

### Private refresh assembly

- `LHPrivateRefreshRun.private_refresh_run`, generated by
  `generator/gen_lh_private_refresh_run.py`, closes the private-one relation on the
  actual `w_363` output families at coefficient bound one. Given the initial invariant
  and fixed shared sampler row from `LHInitialSampler.initial_sampler_run`, it chooses
  public/private/hint errors before independent decoder witnesses, derives key/gadget
  equalities from the run, and proves all five concrete decoder noise inequalities.
- Its target is `unitPair tp` under `newMask` and destination domain one. It retains
  no decoder operational premises. Use the same initial mask, trapdoor, new mask,
  sampler error and invariant when assembling the other refreshed fields.
- Build: 6.5 seconds; `private-refresh-run-proof-gates.json` passes 1 module / 6
  theorem declarations with only the standard three axioms. The full correctness
  claim still requires the state, label, public-one, helper and hint refresh fields.

### Latest checkpoint: published decoder preimages

- `generator/gen_lh_preimage_run.py` proves `LHPreimageRun<D>.preimage_run_<D>`
  for all seven decoders. It follows evaluator input wires to `LHArtifacts`, selects
  the matching lane through the root packing Facts, then uses the actual parent and
  nested lane output equalities. The hint proof also normalizes its quotient/remainder
  indexing across 25-column chunks.
- All actual-run column/row/object/step/hint assemblies now discharge their preimage
  premise internally. Operational premises quantify over witnesses of the parent's
  published output; they do not require uniqueness of arbitrary trapdoor samples.
- The 34 connected modules build in 5.4–10.4 seconds each and pass
  `preimage-run-proof-gates.json`: 109 theorem declarations, only the standard three
  axioms. Build evidence: `validation/preimage-assembly-build.jsonl`.
- The prior decoder assembly checkpoint is `b7ef0cd37`. Its dependency-wide audit
  `published-lane-proof-gates.json` passes 376 modules / 114789 theorem declarations.
- Remaining: close shared source equations/noise margins, prove label-hash lowering,
  assemble `S_1`, and instantiate `CorrectInputs.final`. The unconditional correctness
  claim remains open. A private-one refresh assembly is being developed separately.

### Build

From this directory:

```
python3 ../generator/lean_build.py --environment ../../../../ir-core/lean \
  --build .lake/build/lib/lean --root proof --root generated \
  --root ../../../../exponent-lut/lean/refresh_top/generic --root ../../../../ir-core/lean \
  --root ../../../../exponent-lut/lean <Module>...
```

Single-file check (needs dependencies built): `cd <ENV> && LEAN_PATH=<pkg>/.lake/build/lib/lean:$(lake env printenv LEAN_PATH) lake env lean <file>`.
Files that take over ~10 minutes should be split.

### Structure

- Toy run: one refreshing step (evaluation root loop 79, body `sequential_generatedRoot_79`,
  obfuscation lane `parallel_generatedRoot_100`, instance `x : Fin 2`), then the last step.
- Last step done: `LHLastRun2.last_run2` (sorry-free). Remaining hypotheses: `S : lastInput …`
  (the step-1 `StepInput`), `he`, `hle`, `hlp`, `hreq`, `hnoise`.
- `S_1` comes from the refresh decoders: 97 one-private, 98 state, 99 label, 100 chain (not
  needed), 103 helpers, 104 pub, 353 hint. Decoder ↔ obfuscation lane: 97:132, 104:134, 98:181,
  99:187, 100:193, 103:195, 353:197.

### Done for the refreshing step (all axiom-clean, hypotheses explicit)

| Module | Content |
|---|---|
| `LHAgreeStepRun` | step-body/lane key agreement in a run (`agree_step_run`) |
| `LHAgreeDec<D>`, `LHDecStep<D>`, `LHDecAtomsRun` | chain key agreement per decoder, lifted to the step; its 35 step/lane atoms proven in a run |
| `LHChains<D>`, `LHChainsS79` | fresh/smudge chains per decoder and the secret sampler chain with selectors, helpers, switching supplied |
| `LHFreshStep<D>`, `LHSmudgeStep<D>`, `LHDetStep<D>`, `LHDetKeyStep<D>`, `LHDecTermStep<D>` | lifts to the step contexts (`generator/gen_lh_declift.py`) |
| `LHDecPrime<D>` | one CRT prime's term at the step (`gen_lh_decprime.py`) |
| `LHDecVal<D>`, `LHDecCol<D>` | prime independence and column CRT sum |
| `LHDecKey`, `LHKeySlice` | destination key column = column of `rootKey` |
| `LHDecRow<D>` | component row entries (97–104), and the hint row entry (353) |
| `LHRowRel.rel_of_cols` | rows from columns as a `Rel` |

Generators live in `../generator` (`gen_lh_*.py`, helpers `lh_stmt.py`, `lh_nest.py`,
`lh_sites_sel.py`, `lh_dechyps.py`). Lifts use a two-pass "prototype → residues → hypotheses"
scheme; see each generator's docstring.

### Remaining

1. Prove the clear hash-state/sign invariant for family `w_526_6` and discharge the
   signed chi equations of `LHHashPackingRun.hash_pack_output`. Normalize via actual
   publication loop 787, obtaining the bounded monomial needed by `S_1.labelMonomial`.
2. Connect the hash lowering's encrypted output and key to label decoder 99. Respect
   the lowering's inverse-two operands and the inverse-256 final normalization;
   do not infer small integer error bounds from modular scaling alone.
3. Close the label decoder's actual source equation and noise margin, then assemble
   `S_1` from the shared full sampler witnesses and the already closed private,
   state, public-one, helper and hint refresh theorems.
4. Transport through `lastInput_of_refreshed`, use `LHRunFinal.final_of_lastInput`,
   and construct `CorrectInputs.final`. The final theorem is still conditional.

### Continuation checkpoint (2026-10-26)


### Shared private-one decoder source

- `generator/gen_lh_private_source.py <package>` emits `LHPrivateSource`.
  `private_source_wire` connects each actual column's selected private row to
  the initial invariant. `private_source_key_132` identifies the independently
  sampled obfuscation key column. `private_selector_index_132` proves the packed
  lane selects the same component as the evaluation column.
- `private_source_at_lanes` chooses a single error vector from `S.priv` before
  quantifying over all column bodies and independent obfuscation lane bodies.
  It supplies decoder 97's object-source equation at bound `B`, with target
  `unitPair tp jk`. Only the shared seed identity remains explicit; the actual
  run's agreement atoms supply it. Replace the decoder's gadget with `G` using
  `LHDecoderGadgets` when instantiating its `dt_hs_hc₁` premise.
- The module builds in 5.1 seconds. `private-source-proof-gates.json` audits its
  27 theorem declarations with only the standard three axioms. Build evidence:
  `validation/private-source-build.jsonl`. Other object source equations and the
  final correctness claim remain open.



### Actual-run CRT prime terms

- `generator/gen_lh_decprime_run.py <package> <D>` emits `LHDecPrimeRun<D>` for
  all seven decoders. `decprime_run_<D>` directly uses `LHFreshRun<D>` and
  `LHSmudgeRun<D>`, derives all 35 shared agreement atoms with `LHDecAtomsRun`,
  transports them to arbitrary matching contexts, and proves the destination
  seed agreement. `LHAnchorRun` supplies the actual concrete trapdoor contract.
- For hint 353 the destination premise is an anchor matrix read, not a seed:
  extract the column and lane static reads and identify the root's published
  anchor family. Do not treat it as the ordinary decoder's seed premise.
- The caller still provides source-row equations/errors and the smudge noise
  inequality; the column body is required as `hbe3`. Its actual per-prime
  obfuscation witness may vary independently. Next lift these run-level prime
  theorems through variable-witness CRT columns and component rows.
- All seven modules build in 7.4–7.6 seconds. `decprime-run-proof-gates.json`
  audits 7 modules / 34 theorem declarations with only the standard three axioms.
  `validation/decprime-run-build.jsonl` records the successful build. The final
  correctness claim and complete refreshed invariant remain open.



### Actual refreshing transition state

- `generator/gen_lh_transition_run.py` emits `LHTransitionSwitchRun` using the
  existing last-step bridge's coefficient-loop proof and the refresh artifact
  map. The refresh table is row zero, unlike the last step's row one.
  `transition_switch_run` supplies the actual four switching branches and Walsh
  coefficients for `luttotal_sequential_generatedRoot_79_509`.
- `generator/gen_lh_transition_rhs_run.py` emits `LHTransitionRhsRun`.
  `refresh_y_zero` proves the actual input-bit monomial; `transition_rhs_run`
  connects the published RHS to the evaluation step with zero encoding error.
- `LHTransitionRun.transition_run` discharges `LHStepFn.step_trans` in an actual
  run from the initial invariant at bound 1. Its target is the table value at
  `(input_22[0]).toNat + input_24.toNat + (input_23[0]).toNat`; validity proves
  that index is below 4. The full source-row error remains `initialTransitionBound`.
  This is the state decoder's source relation, before refreshing, not `S_1.state`.
- Switching, RHS, and transition modules build in 7.4, 6.7, and 5.5 seconds.
  `transition-run-proof-gates.json` checks 3 modules / 36 theorem declarations
  with only the standard three axioms. Build evidence is in
  `validation/transition-run-build.jsonl`. Complete decoder combination,
  label-hash lowering, and refreshed invariant assembly remain open.



### Actual-run fresh and smudge chains for every refresh decoder

- `generator/gen_lh_chain_run.py <package> <D> <Fresh|Smudge>` emits
  `LHFreshRun<D>.fresh_run_<D>` and `LHSmudgeRun<D>.smudge_run_<D>` for
  97, 98, 99, 100, 103, 104, and 353. These retain the existing chain conclusion
  and valid nested decoder body, with the concrete backend/layout and initial bound 1.
- All residual `hs_*` premises are discharged from the actual run: initial
  private/public/label relations and label payload, bitstream membership, PRF
  rows, selector-pair sums/nonnegativity, offsets, and switching rows. Fresh uses
  external selector tables 6/7; smudge uses 12/13. Both use the run requirement.
- Static family reads are extracted from the step Facts. Normalize pure wires,
  context inputs, artifact identities, then external inputs, in separate passes.
  Prove selector-index equalities explicitly before rewriting table lookups;
  `convert ... <;> congr` unfolds integer division inside lookups and exhausted
  eight million heartbeats for nonzero packed offsets. The explicit equalities
  reduce elaboration to 19–22 seconds per module.
- `decoder-chain-run-proof-gates.json` audits all 14 modules / 539 theorem
  declarations, including generated auxiliaries; only the standard three axioms
  occur. Build evidence: `validation/decoder-chain-run-build.jsonl`.
- Still supply the initial invariant and payload-mask identity (constructible
  with `LHInitialRun`), valid decoder body, then combination/decoder premises.
  The refreshed invariant and unconditional correctness claim remain open.



### Actual trapdoor contract and shared lane hint

- `LHAnchorRun.root_anchor_sample` extracts the actual root anchor's trapdoor
  sample with sigma 4, base 4096, 25 digits, and cutoff 22011706.
  `lane_anchor_sample` transports that contract through `refreshLaneInputs`.
- `hint_row_at_lanes` chooses a single bounded hint error before quantifying over
  arbitrary matching lane contexts. This discharges the anchor-row source
  equation without choosing errors independently in each decoder call.
- `LHAnchorRun` builds in 4.3 seconds. `anchor-run-proof-gates.json` checks its
  six theorem declarations, including auxiliary declarations, with only the
  standard three axioms. The final correctness claim remains open.


- `generator/gen_lh_refresh_output.py` emits `LHRefreshOutput`. `refreshStepInputs`
  reads the initial carry and argument tuple from the generated root loop's Facts.
  `refresh_step_body` extracts the actual step witness, body, and root hash-key identity.
- `refreshedInput` names `S_1` on the refreshing step's actual output wires.
  `lastInput_of_refreshed` transports that invariant and its published clear label payload
  through the actual body output equality to `lastInput` and root wire `w_79_13`.
  This removes the root-loop transport obligation; construction of the refreshed invariant
  and its payload remains explicit, including every decoder and label-hash premise.
- Validation: `LHRefreshOutput` elaborates in 5.1 seconds;
  `refresh-output-proof-gates.json` audits its three theorems with only `propext`,
  `Classical.choice`, and `Quot.sound`. Build log: `validation/refresh-output-build.jsonl`.
- The final claim is still open. Next construct `refreshedInput` using the six object
  assemblies and hint assembly, prove the label-hash payload, and discharge initialization,
  operational decoder premises, and noise budgets. The original `CorrectInputs.final`
  and `GeneratedClaim.CorrectnessClaim` are unchanged.

### Final decoder margin and sampler source rows

- `LHRunFinal.last_noise_margin` proves the complete final decoder inequality at `B = 1`.
  `final_of_lastInput` derives the selector pairs from the run's requirement and the final
  ideal index/range from external validity. Given the actual `lastInput` at the first ideal
  table output and its published payload, it proves the exact `CorrectInputs.final` result.
  The final noise margin and final selector/index obligations no longer need caller proofs.
- `LHRunSetup` supplies `runGadget` and its runtime contract, plus `runPayloadMask`, an integer
  lift of the obfuscation's actual scalar payload mask, with its reduction identity. The lift
  identity asserts no smallness or equality with a particular original sampled integer mask.
- `LHSamplerRows` uses the sampler's actual table `r11` (distinct from fresh-error table `r13`).
  Its `samplerMask` has coefficient norm at most one for arbitrary PRF indices. `sampler_target`
  normalizes the chain target, and `sampler_source_rows` / `sampler_second_row` extract bounded
  errors independently of decoder witnesses. Apply these to `LHChainsS79.sampler_79` after its
  operational premises have been discharged; they do not yet discharge that chain's premises.
- All three modules elaborate in 4.5–5.9 seconds. `run-final-proof-gates.json` audits 12 theorems
  with only the standard three axioms. Corresponding build logs are `validation/run-final-build.jsonl`,
  `validation/run-setup-build.jsonl`, and `validation/sampler-rows-build.jsonl`.
- Avoid importing the shared `GenInstKeys` just for `rel_row_maskPart`: its current import
  closure fails in `GenBridge_Prf` on `PrfCell0.Comp_1` / `PrfCell1.Comp_1`. The sampler error
  extraction uses the definition of `Rel` directly and has no such dependency. No shared
  source outside `crates/io/lean/dio2/` was modified.

### Shared decoder combination sources

- `LHCombRows.comb_pub_wire` proves the step's `w_307` really selects component one of
  `ONEPUB`. `comb_pub_row` and `comb_hint_row` extract its error and the hint's error from
  `refreshInput`. `comb_sampler_row` / `comb_sampler_agree` extract the bounded next mask
  and sampler error, optionally transporting the latter through the sampler key agreement.
- `generator/gen_lh_comb_pub.py` emits `LHCombPubKeys`: for all seven obfuscation decoder
  lanes, `comb_pub_key_<lane>` identifies their actual sampled column-one keys. The
  `comb_pub_source_<lane>` theorems choose one source error before quantifying over all
  independent lane bodies. The lane's seed identity remains explicit.
- `generator/gen_lh_decoder_gadgets.py` emits `LHDecoderGadgets`: for all seven decoder
  bodies, both `w_17` and its same-modulus centered rebase `w_18` equal the caller's gadget.
  Use these identities to replace the remaining local gadget terms in `dt_hs_*` premises.
- Build times: 2.1–6.0 seconds. `comb-rows-proof-gates.json` audits 30 theorems in these
  three modules with only the standard three axioms. These close shared source-row and
  gadget algebra, conditional on the actual step input, sampler chain, and seed identities;
  they do not yet instantiate every `LHRefreshStepObject<D>` premise in a run.

### Complete initial invariant in a run

- `LHInitialEncoding` proves bound-one binary-difference errors, the initial pair relation,
  and existence of norm-one integer representatives for the actual scalar samples.
- `LHInitialPrivatePub`, `LHInitialStateLabel`, `LHInitialHelper`, and `LHInitialHint` prove
  the actual obfuscation outputs: private/public one, state `X^(2 z)`, label monomials,
  odd-automorphism helpers, and anchor hint. Every key is identified by its actual hash
  samples; helper targets use the runtime automorphism and reduction/substitution identity.
- `LHInitialInput.initial_input` assembles all seven fields of `StepInput` on the
  obfuscation's published families, at error bound one.
- `gen_lh_artifacts.py --include-initial` emits `LHInitialArtifacts`: thirteen published
  initial-family identities. The existing refreshing-artifact output is unchanged.
- `LHInitialRun.initial_input_run` closes initialization from external validity, actual
  obfuscation body, and input identity. It returns bounded `sm` and `tp`, their scalar
  reduction identities, and the complete `refreshInput` for every actual step witness.
  The initial state is `external.input_24.toNat`; labels are `Xe (input_0 r).toNat`.
- Validation: eight modules / 39 theorems pass `initial-input-proof-gates.json` with only
  `propext`, `Classical.choice`, and `Quot.sound`. Elaboration takes 4.3–6.4 seconds per module;
  logs are `validation/initial-{rows,hint,state-label,helper,input,run}-build.jsonl`.
  Both refreshing and initial artifact regeneration were checked for unchanged output.
- Remaining: discharge refresh operational premises in the run, prove the label-hash
  lowering and build `S_1`, then use `LHRunFinal.final_of_lastInput` to construct
  `CorrectInputs`. The unconditional `GeneratedClaim.CorrectnessClaim` is still open.

### Actual initial sampler and shared source row

- `LHInitialRun.initial_label_payload` proves the evaluator's clear initial label matrix
  equals the reduction of the same integer monomial used by the initial ciphertext relation.
- `generator/gen_lh_sampler_run.py` emits `LHSamplerRun` and `LHInitialSampler`.
  `sampler_run` discharges all forty arguments of `LHChainsS79.sampler_79` from an actual run:
  source slots, binary PRF inputs, instance offsets, one-hot selector pairs and nonnegativity,
  published selector ciphertexts (`refresh_prf_24` / `28`), helper identities, and switching
  ciphertexts (`refresh_switching_r8` / `r11`). Its inputs retain the actual `S_0` and scalar
  payload-mask identity; no operational chain premise is assumed.
- `initial_sampler_run` also discharges those inputs using `initial_input_run`. Given valid
  run bodies and the step-input identity, it returns shared bounded `sm`, `tp`, `newMask`,
  the actual `S_0`, and one bounded error for the actual sampler second row `w_301_5`.
  `initialSamplerBound` is generated from the original chain conclusion, preserving its
  full coefficient bound at `B = 1`. This is the sampler source needed by decoder combination.
- Normalization must rewrite the scalar instance witness before rewriting context inputs,
  and transport artifact equalities before unfolding `evalCtx` / `evalInputs`; otherwise
  context expansion hides those equalities. The generator keeps these passes separate.
- Validation: `LHSamplerRun` elaborates in 15.3 seconds and `LHInitialSampler` in 5.3 seconds;
  its `LHChainsS79` dependency rebuilt in 86.6 seconds. `sampler-run-proof-gates.json` audits
  three modules / 54 theorem declarations (including generated auxiliaries), using only the
  standard three axioms. Both generated modules reproduce byte-for-byte.
- Remaining: use the sampler key agreement to transport this row to each obfuscation lane;
  discharge the fresh/smudge decoder chains and trapdoor/noise premises, the state transition
  source, and label-hash correctness. Then construct `S_1` and `CorrectInputs.final`.
  The final claim remains open.

### Actual refresh keys and fixed sampler-row transport

- `gen_lh_refresh_key_run.py` emits `LHRefreshKeyRun`, naming the actual lane input/output
  tuples and extracting its witness with `refresh_lane_body`.
- Both one-iteration scalar exponent loops have second carry **one**.
  Their equality discharges the old `agree_step_run.loopconst` premise.
  `refresh_keys_run` returns both actual state-transition and sampler key identities,
  given the step and published lane bodies with their root input identities.
- `sampler_row_at_lane` transports the actual sampler second row to
  `![lane.w_118_1, lane.w_118_3]`. It preserves the supplied `newMask` and error;
  choose the sampler witnesses once, before quantifying over decoder lanes.
- Build: `LHRefreshKeyRun`, 5.0 seconds. `refresh-key-run-proof-gates.json` checks the
  module's theorem closures with only the three standard axioms. The remaining decoder
  fresh/smudge chains, state and label-hash sources, and trapdoor/noise premises are open.

### Continuation checkpoint (2026-10-25)

- Added `generator/gen_lh_anchor.py`, emitting `LHAnchorColumn` and `LHDecRow353`.
  `anchor_column` isolates a column of the step's 54-column hint sum;
  `anchor_key_column` identifies the decoder destination with that column of the anchor input.
  `decrow_353` retains all decoder premises, quantified over columns and prime bodies.
- Added `LHRowRel.hint_of_cols`, collecting bounded column errors into the hint relation.
- Build targets: `LHDecRow353 LHRowRel`, using the command above with `--timeout 600`.
  Changed modules elaborate in 5–18 seconds. Axiom gate: `anchor-proof-gates.json`
  (3 modules, 6 theorems, only `propext`, `Classical.choice`, `Quot.sound`).
- The final claim remains incomplete. None of the run-level decoder premises, initialization,
  label-hash correctness, or final noise budgets were assumed away by this checkpoint.

### Sharp fresh errors and hint relation

- `LHFreshError` proves the signed CBD value has absolute value at most 1 and that
  placing one digit at each monomial preserves that sharp coefficient bound. This holds for
  arbitrary PRF indices; no selector distribution is needed for the bound.
- `LHRefreshedHint.hintError_bound` applies this to the hint decoder's actual PRF expression.
  `refreshed_hint` assembles `w_785_0` into the hint relation with bound 1 and anchor input
  `w_780_0 0`, conditional on `β = reducePoly sm`, `xv = 0`, and the decoder's existing premises.
- Build target `LHRefreshedHint` passed in 13.2 seconds. The updated axiom gate checks
  5 modules / 14 theorems, with only the standard three axioms. Audit log:
  `validation/anchor-proof-gates.log`.

### Component outputs and variable lane witnesses

- `generator/gen_lh_components.py` emits `LHComponentRows.component_row_<D>` for all six
  ordinary decoders (97, 98, 99, 100, 103, 104). Each selected object output comes with a
  component context, its input equality, its body proof, and equality to the component row sum.
  `LHComponentRows` builds in 4.6 seconds.
- Important run-level plumbing repair: the old `deccol_<D>` / `decrow_<D>` interfaces fix
  a single obfuscation `wo` / `oo` across different prime and column calls. They also leave
  a duplicate column body `hbe3` with a fixed `oe3` output. Do not attempt to instantiate
  these fixed witnesses with actual independent loop witnesses.
- Use `gen_lh_deccol.py <D> --vary-lane` and `gen_lh_decrow.py <D> --vary-lane` instead:
  `LHDecColVary<D>.deccol_<D>_vary` extracts each obfuscation call's own witness from
  `hbL` and the corresponding generated Facts loop, with an index bound proved by `omega`.
  It discharges `hbe3` from the enclosing column body rather than requiring a fixed output.
  All other lane-dependent premises are universal over valid lane bodies.
  `LHDecRowVary<D>.decrow_<D>_vary` lifts this over columns (six ordinary decoders).
- For 353, `gen_lh_anchor.py --vary-lane` emits `LHDecRowVary353` and
  `LHRefreshedHintVary.refreshed_hint_vary`. The latter is the preferred hint assembly:
  bound 1, separate lane witnesses, and no separate lane-existence or duplicate-body premise.
- These are still conditional assemblies. The six `component_row_<D>` results
  and `decrow_<D>_vary` are now connected to `rel_of_cols` by `LHRefreshedObject<D>`;
  `LHRefreshStepObject<D>` wires the relations to the step output families. Next combine these
  relations, label-hash correctness, and `refreshed_hint_vary` into `S_1` / `lastInput`.
  Initialization, selectors/switching/helpers, trapdoor bounds and final noise budgets remain.
- Completed checkpoints: `48dc5cc3b` (hint column algebra), `09c54e973` (sharp fresh errors
  and conditional hint relation). No unconditional `CorrectInputs` has been constructed.
- Variable-witness checkpoint validation: 16 modules / 23 theorems pass
  `vary-lane-proof-gates.json`, with only the three standard axioms. Columns elaborate in
  15 seconds and rows in 17–18 seconds; the hint assembly elaborates in 14 seconds.

### Refreshed objects as actual step-output relations

- `generator/gen_lh_refobject.py <D>` emits `LHRefreshedObject<D>` for
  97, 98, 99, 100, 103, 104. It combines the actual component outputs and
  `decrow_<D>_vary` into `refreshed_object_<D> : Rel ... 1`, with component-dependent
  `xv`, `eg`, `e₁`, `ex`. `objectError<D>` is the decoder's actual CBD expression.
  The coefficient bound is proved with `LHFreshError.fresh_error_bound`.
- Key normalization: label, chain, and helper member tags use
  `fdiv(2 * jm + jk, 2)`, which is independent of `jk < 2`. The proof establishes
  that integer equality before rewriting the root key. The final member expression
  is stated with `jk = 0`; it can be simplified to `jm` at the StepInput boundary.
- `generator/gen_lh_refstep.py <D>` emits `LHRefreshStepObject<D>` with
  `refreshed_step_<D>` on the step's actual output families (`w_363`, `w_514`,
  `w_707`, `w_760`, `w_771`, `w_776`). It extracts the object-loop witness from
  `hbS`, then projects the output equality. Operational premises depending on
  that witness are quantified over valid object-loop bodies.
- Object relation modules elaborate in 14–15 seconds. The sampler identity
  `β = reducePoly newMask`, source-row relations, selector/switching/helper
  contracts, trapdoor facts, and decoder noise premises remain explicit.
- The final correctness claim is still open: construct the complete `S_1` and `S_0`,
  discharge those operational premises in a run, prove the label-hash payload properties,
  and instantiate the final noise margins before constructing `CorrectInputs`.
- Validation records: `object-relations-proof-gates.json` and its log check the
  12 object/step modules. `validation/refresh-assembly-build.jsonl` records the last
  noncached successful elaboration of all 33 modules checked during this continuation.
  The gates cover conditional theorem closures, not a completed correctness claim.
