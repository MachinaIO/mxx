# mxx-exponent-lut

`mxx-exponent-lut` is the shared Exponent-LUT library. Its programs keep private values in the
exponents of monomials and compute on them with private products and table lookups. It evaluates
these programs over RNS-BGG key-homomorphic encodings and simulates their noise. Protocols
built on it, such as [`mxx-pe`](../pe/README.md), depend on it as a library. It depends on
`mxx-dsl`, `mxx-ir-core`, and `mxx-backends`.

## Contents

| Item | What it provides |
| --- | --- |
| `program` | `ExponentLutProgram` and its builder: inputs, RHS inputs and families, additions, public (optionally scaled) and private products, lookups, parallel family bodies, and sums. |
| `api` | The stage lifecycle: preprocessing, encryption, online evaluation, and noise simulation, with their artifacts and executions. |
| `rns_bgg` | The RNS-BGG evaluator: parameters and level chains, public-key preprocessing, encryption, online evaluation, output verification, and the noise simulator. |
| `rns_bgg::setup`, `rns_bgg::dynamic` | The Dynamic setup schema and its shared packages, automorphism helpers, and public scalar actions. |
| `decoder` | Decoders of program outputs, including the smudged decoder. |
| `refresh`, `rns_bgg::RnsBggRefresh` | The noise refresh of an exponent LUT output to a level-0 encoding: its declaration from PRF settings, and its RNS-BGG chains, noise acceptance, security estimate, run and claim. |
| `claim` | Building blocks of the closed-protocol claim of recorded stage graphs. |
| `nand_circuit`, `program_gadgets` | NAND circuits compiled to programs, and gadgets such as the sparse LWR PRF, public inner products, and the counter-mode TurboSHAKE128 label hash. |
| `lean/` | Lean proofs of the evaluator's correctness claims. |
| `tests/` | Integration tests: NAND circuits, the LWR PRF, decoders, public inner products, the noise refresh, and the TurboSHAKE128 label hash. |

## Caller-owned graphs

`api::preprocess` and `api::online_eval` remain convenience execution wrappers. To compose
several Programs into one execution, bind a builder, call `api::lower(program, &mut builder)`,
and pass the resulting carriers to `builder.emit(context, outputs)`. Emission neither freezes
nor executes the caller's `DslContext`. `api::GraphEmission` returns that context, resident
input bindings, dependency manifests, and descriptors. Merge the bindings and manifests of all
emissions, add application outputs, and call `GraphEmission::build` only once. It discards
bindings for inputs that freezing pruned.

`ProgramBuild::lower_deferred(program, deferred)` lowers the same Program without any graph
loop over a Program family: every family member is lowered where it is read (a `Sum` is one
sequential loop over the members), and the `Sum` outputs at the positions `deferred` come back
as `DeferredColumns`, whose column blocks `ProgramBuild::deferred_block` lowers in the caller's
current graph scope. A caller that reads a sampler's or PRF's row one part at a time (the
`dio2` refresh) thus never holds the family of all members or the row of all parts.

Give each Program instance a distinct, nonempty `with_artifact_prefix` **before binding**.
Preprocessing prefixes its generated hash-key, plaintext and Program-data inputs, public keys,
RHS ciphertexts, LUT material, and composed child artifacts. Online evaluation infers the
namespace from its preprocessing descriptor (or checks an explicitly supplied prefix) and
prefixes its `output-N` names as well. A composed preprocessing child must use the parent's
instance prefix; its existing hash namespace still distinguishes its inputs from the parent's.
Application-supplied graph expressions and intentionally shared root/reference inputs remain
caller-owned: choose their names and bindings consistently. Prefixes do not change hash tags or
sampling seeds.

For an obfuscate-like graph, `RnsBggPayloadSecret::from_row(parameters, polynomial)` and
`RnsBggMaskSecret::from_row` construct `(polynomial, 1)` secret rows without a resident-secret
handoff. `RnsPreprocessBuild::bind_rhs_values` takes Static RHS plaintext `Mat`/`Family<Mat>`
expressions at level zero, retaining symbolic family counts instead of expanding host vectors.
It builds Static RHS ciphertexts, not an encryption or online-evaluation stage.

For an evaluate-like graph, `RnsOnlineEvalBuild::bind_rows` takes the Program's input rows and
public plaintexts as scalar/family graph values, plus its preprocessing artifacts. It reads no
encryption production. On a rooted chain, supply the same `with_root_inputs` tags as
preprocessing: rows are at the root modulus and retargeting happens in the graph at each input's
level. Without a root, supply rows in the input's logical ring and width. LUTs additionally need
`bind_lut_helper_rows`, keyed by `LutTable::helper_family_key`; a composed decoder can take its
graph-produced hint with `bind_decoder_hint`. Dynamic ciphertext packages still use
`bind_artifacts`.

Multiple emitted preprocessings may publish into one production. Retain each returned
descriptor with its prefix; after finalizing that production, attach descriptors with
`api::StageArtifacts::new` and the production's manifest/session. Finalize an encryption
descriptor with `with_source(production)` before attaching it. This does not duplicate or load
artifact payloads. Namespaced `StageOutputs` retain their prefixed names; extract the selected
instance's outputs before using the standalone verification/decoding helpers.

## RHS modes

- **Static.** RHS ciphertexts and LUT switching material are sampled at preprocessing for one
  Program, and each level drops moduli as the program proceeds.
- **Dynamic.** A setup fixes input coordinates, RHS packages, and an automorphism group without
  naming a Program. An encryption publishes one package per RHS coordinate (member) and per
  automorphism, and any Program bound to the setup reads them at any level of an equal-basis
  chain. A lookup is `sum_k SMul_{D_k}(Aut_k(c))`, so table values enter only public actions,
  never encryption. Preprocessing publishes the public action of every root-scope product and
  lookup: its output key and its lookup branches' product keys. Online evaluation imports them
  and accumulates only the encoding rows. Products and lookups inside family bodies recompute the
  same action from the setup.
  A setup may decompose its cyclic group `H = <g>` of order `B^r` in radix `B`
  (`RnsBggDynamicSetup::with_lut_radix`): encryption then publishes switching packages for
  `K_B = {g^(a B^j) : 1 <= a < B, j < r}` only (`(B - 1) log_B |H|` instead of `|H| - 1`) and
  helpers for `J_B = K_B u K_B^-1`. A branch `k = g^e` is switched once per nonzero radix-`B`
  digit of `e`, from the branch without its top digit, so a lookup still performs `|H| - 1`
  switches, in a tree of depth at most `log_B |H|`; each switch adds one decomposition gain to the
  noise of the branches below it. `B = |H|` is the direct switching.
  A setup may also publish its digit companions compactly
  (`RnsBggDynamicSetup::with_compact_encodings`): each is a two-column row `s (Ã - p d I_2) + e`
  over `pq` for an extension `p` of the level's own size, and readers expand it to the full gadget
  width at `q` by `ModSwitch_{pq -> q}(c G̃)`. The expansion adds about `B q / p + (n + 3) / 2` to
  the error, and the simulator carries each expanded row as an opaque term. Helpers, inputs, and
  GSW ciphertexts stay at `q`.
  Every RHS gadget ciphertext `C = [a; c]` has a public top row `a` that the setup hashes
  (`rhs_public_top`); encryption samples only the bottom row `c` (`rhs_bottom`), in its own
  prelude from the bound plaintexts or in an enclosing scheme's prelude, and, as for an
  automorphism package's public top row, the digit rows of `a` need no companion, which halves
  the package's companions.
  A Dynamic Program may declare integer data families (`ExponentLutProgramBuilder::data_family`)
  whose values are supplied at run time (`ProgramData`) to preprocessing and online evaluation:
  a root-scope private product may read the RHS member at a data entry (`Operand::Selected`),
  and a lookup may take its table from data (`LutTable::from_data`). One graph then serves every
  value of the data; preprocessing binds the data's commitment, and online evaluation checks it.
  The noise simulator treats a selected RHS member as member 0.
  A data family declared with a bound (every entry below it) may also select wire members
  wherever a member read is valid (the key of a Dynamic input member is tagged by a static
  index, so a selection reads Static input families and evaluated families): a multi-member PRF
  reads its input vector at each key cell's coordinate this way. The noise simulator treats such a member as unknown.
  The data of a decoder's or refresh's child Program are bound to its preprocessing builder,
  exported by preprocessing, and read by online evaluation from that export.

## LUTs on public payloads

A LUT may read a public input (or any public wire); its output is public, and its payload is
evaluated in the clear from the table (constants or Program data). Encryption publishes nothing
new: a public encoding has one secret for its mask and payload, so instead of a switching
ciphertext each branch `k` is switched by the LUT helpers. The helper of `k^-1`, automorphed by
`sigma_k`, switches the payload back with a public product that also applies the branch
coefficient as a bounded scalar action, and the helper of `k` then switches the mask
(`rns_bgg::public_lut`). Static helpers carry the level's scale, so a public LUT ends with one
ModDown and its output is a public encoding at the next level in either output representation; a
Static layout of stride above zero, whose automorphisms are not closed under inverses modulo `2n`,
bridges each payload switch through a shortest word of the layout's own helpers;
Dynamic LUTs read no digit companion and follow the setup's radix plan. A public coefficient
output needs no finalization, but it is still not a LUT input or a product operand.

Sampling contracts (`RnsBggGaussian`) keep their sigma as a `BigDecimal` and their cutoff as a
`BigUint`, so a contract may be wide: above `2^40` the backends sample by convolution, as for the
noise-flooding contract of predicate encryption (sigmas up to `2^58`). The noise simulator reads
every contract exactly, without floating point.

Outputs are consumed by an explicit `RnsOutputUse`. `DirectDecode`, the default, applies a
coefficient output's decoding action. `Gadget` keeps the full-gadget carrier for protocols, such
as predicate encryption, that contract it further.
