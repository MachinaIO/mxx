# Diamond iO 2 (dio2): specification

Status: implementation-aligned description of the simplification worktree, updated 2026-10-19.
The arithmetic and dataflow below describe `crates/io/src/dio2` and its shared exponent-lut
components. Implementation is not a claim of complete security, a completed Lean proof, or a
production GPU capacity result. §12 states assumptions; §13 separates validation modes and
current evidence. Historical run results retain their source identities in
`crates/io/DIO2-SIMPLIFICATION-VALIDATION.md`. Paths are relative to the repository root.

## 1. Overview

dio2 obfuscates a *streaming function*. The function is public. It is evaluated over at most
`stream_length` steps. At step `i`:

- the obfuscator's secret chunk `y_i ∈ {0,1}^obf_chunk_bits` and the evaluator's chunk
  `x_i ∈ {0,1}^eval_chunk_bits` enter;
- the step's Exponent-LUT program maps `(x_i, y_i, z_i)` to the next state
  `z_{i+1} ∈ [0, 2^state_bits)`.

The obfuscator cannot predict `z_i`, and the evaluator never sees `z_i` or `y_i`.

Each step runs on RNS-BGG encodings in Static RHS mode under mask secret `s_i`. Every
non-final step ends with a noise refresh (`crates/exponent-lut/src/refresh/mod.rs`), which re-encrypts every object
the next step needs under `s_{i+1}`. The evaluator derives `s_{i+1}` inside the encodings with
the sparse-LWR PRF: the key is chosen by `x_i`, and the input is a public label vector
`A_i ∈ Z_Q^v`. Each refreshing step derives the next labels and a public chain value with a
hash computed on the encodings, `(A_{i+1}, h_{i+1}) = G(h_i, x_i)` (§6.4). Because the refresh
output noise does not depend on `i` (§9), the noise does not accumulate across steps.

## 2. Notation and encoding conventions

- `R = Z[X]/(X^n + 1)` and `R_M = R / M R`. All rings share `n` and the gadget base `B =
  2^base_bits`.
- **Moduli.** `Q_0 = ∏ P` for a set `P` of NTT primes (canonical order). `G_M` is the full RNS
  gadget row of a CRT sub-basis `M` of `Q_0` (`RnsBggParameters::public_gadget`,
  `crates/exponent-lut/src/rns_bgg/mod.rs`), with `m_M` columns. `G_M^{-1}` is its signed digit
  decomposition, so `G_M G_M^{-1}(w) = w mod M`.
- **Rows.** A *row* at modulus `M` is `c = (c_0, c_1)` with each `c_j ∈ R_M^{1×w}`, paired with a
  key `K = (K_{kj})_{k,j∈{0,1}}`, `K_{kj} ∈ R_M^{1×w}`. Under a mask `s = (s̄, 1)` it encodes a
  target `T = (T_0, T_1) ∈ R^2` in form `F ∈ R_M^{1×w}` with error `e` when

  `c_j = s̄ K_{0j} + K_{1j} − T_j F + e_j    (j = 0, 1)`                                    (Rel)

  This is `Rel` in `crates/exponent-lut/lean/ExponentEncoding.lean`, with `t_j = T_j F`.
- **Forms at level `l` of a chain `Q_0 ⊇ Q_1 ⊇ …`.**
  - The *state form* is `F^st_l = Δ_l G^st_l`, with `Δ_l = Q_l / Q_{l+1}` and `G^st_l = G_{Q_{l+1}}`
    (`message_scale`, `state_gadget`).
  - The *public form* is `F^pub_l = G_{Q_l}`.
- **Encoding kinds** (`crates/exponent-lut/src/rns_bgg/encoding/mod.rs`,
  `crates/exponent-lut/lean/ExponentPublic.lean`):
  - A *private encoding* of `μ` under payload secret `r = (r̄, 1)` has `T = μ r` in state form.
  - A *public encoding* of `α` has `T = α s` (payload = mask) in public form.
  - A *Static LUT helper* for automorphism `σ_k` at level `l` has key `P_{l,k}` and `T = σ_k(s)` in
    state form (`encrypt_lut_helper`, `crates/exponent-lut/src/rns_bgg/encoding/encrypt.rs`).
  - A *gadget carrier* has `T` in public form at the level after its LUT. It is the normalized
    coefficient output used with `RnsOutputUse::Gadget`.

  Only components matter for per-component operations (§2.1). A row whose `T` is not of the form
  `μ r` for the Static payload secret is still a valid row, but no private product or LUT may read
  it (§4.3).
- **Monomials.** `mono(e) = X^{e · 2^stride}` in the exponent layout `(stride_log2, width_log2)`,
  with exponent modulus `Q_exp = 2n / 2^stride` (`ExpLayout`,
  `crates/exponent-lut/src/program/mod.rs`).

### 2.1 Operations used on rows

| Operation | Effect on `(c, K, T, F)` | Reference |
| --- | --- | --- |
| Ring scalar `ρ ∈ R` | `(ρ c, ρ K, ρ T, F)`; error `ρ e` (unchanged norm for `ρ = ±X^a`) | `mul_small_constant` |
| Right action `D` (small) | `(c D, K D, T, F D)` | `pairMul` |
| ModDown `M → M'` | divides an exact multiple `(M/M') F'` form by `M/M'`, adds rounding | `ExponentScale.lean` |
| `MulPub(P, c)` (public `P` of `α`, any row `c`) | per component `j`: `P_0 G^{-1}(K_{0j}) + P_1 G^{-1}(K_{1j}) + α c_j`; target `α T_j` | `ExponentPublic.lean` (`mul_public`) |
| Private product / LUT | needs `T = μ r` with the Static payload `r` | `ExponentLut.lean` |

**Re-targeting `Γ`.** Let `c` have form `F = (M/N) G_N` at modulus `M`, with `N | M`. Let `M' | N`
be a target modulus and `F'` any form over `R_{M'}`. Then

`Γ_{M→M', F'}(c) = ModDown_{M→M'}( c · G_N^{-1}((N/M') F') )`

encodes the same `T` in form `F'` at `M'`. Here `D := G_N^{-1}((N/M') F')` is the signed digit
matrix of the centered lift of `F'`. Both the row and every key block are acted on by `D`
(`K' = ModDown(K D)`), and all three are rounded by the same runtime ModDown.

*Check.* `F · D = (M/N)(N/M') F' = (M/M') F' (mod M)`, so the ModDown is exact on the target. With
`p = M/M'`, rounding remainders `r_c` (row) and `r_0`, `r_1` (key blocks), each bounded by `p/2`,
the new error is `e'_j = (e_j D − r_{c,j} + s̄ r_{0j} + r_{1j}) / p`
(`Rel.modDown`, `crates/exponent-lut/lean/ExponentEncoding.lean`). For a binary or ternary `s̄`
this gives `‖e'‖∞ ≤ (‖e D‖∞ + (n + 2)⌊p/2⌋) / p`, the same bound as `lut_mod_down_bound`
(`crates/exponent-lut/src/rns_bgg/noise/rules.rs`), where
`‖e D‖∞ ≤ n · m_N · ⌊B/2⌋ · ‖e‖∞`. For `p = 1` there is no rounding: `e' = e D`.

`Γ` covers public alignment (`F' = G_{M'}`), private ModDown, and conversion between public,
state, and gadget forms. It requires `M' | N`: a state form at level `l` (`N = Q_{l+1}`) can only
move to a modulus that divides `Q_{l+1}`.

## 3. Parameters and the public function

- Streaming shape: `state_bits`, `obf_chunk_bits`, `eval_chunk_bits`, `stream_length`.
- **Uniform step program.** All `i < stream_length` share one Static `ExponentLutProgram`
  body `Π`, with the same wires, LUT registrations, layouts and data-family shapes. Per-step
  behavior is data: one public bounded integer row per step, bound to the body's data family.
  The fixed interface is:
  - input `state`: a private scalar of exponent layout `L_z` with `2^state_bits ≤ 2^{width_log2(L_z)}`;
  - input `xbits`: a public family of `eval_chunk_bits` members;
  - an RHS family `yrhs`, with plaintexts `Enc_i(y_i)` given by a public encoder of the function
    (for example bit `b ↦ mono(b)`);
  - output `new_state`: the output of an exponent LUT of layout `L_z` (a signed monomial).
    The implemented public result is the final state (§8).

  The body may read only these inputs and the selected integer row, so its keys and
  preprocessing are independent of the preceding evaluation path. There are two uniform
  enclosing Programs: the refreshing kind and the final-output kind; neither specializes its
  instructions on the step index or evaluator chunk. PRF coordinate tables and selectors are
  data under one declared key shape per role, not concrete-key commitments in the Program.
- **Initial state.** `z_0` is chosen by the obfuscator and kept secret.
- **Lattice parameters.**
  - Ring dimension `n`, base `B`, and the prime set `P` with `Q_0 = ∏ P`.
  - Initial row/hint error and refreshed row error: CBD(1) (§9).
  - Static RHS and switching ciphertext error: Gaussian width `encoding_error_sigma`.
    This is distinct from CBD(1); setting it to zero does not remove input/refresh noise.
  - Trapdoor width.
- **PRF parameters.**
  - The sparse-LWR profile (`SparseLwrPrfProfile`): layout, so `Q := Q_exp` (a power of two),
    output modulus `P_out`, LWR dimension `v := ν`, support weight `h`, and the bucket width.
- **Label hash** (`LabelHashSettings`): the chain value width `h_bits` (a multiple of 8; 256 in
  production) and the rounds of the Keccak-p permutation (12, TurboSHAKE128, in production;
  tests may use fewer). The hash `G` is the counter-mode TurboSHAKE128 label hash
  (`crates/exponent-lut/src/program_gadgets/turboshake128.rs`) under the 16-byte tag
  `mxx-dio2/labels\0` and domain byte `0x1F`; its message is `h_i` (`h_bits / 8` bytes) followed
  by `x_i` (little-endian, zero-padded to `ceil(c/8)` bytes, `c = eval_chunk_bits`), and its
  stream gives `v` labels of `log2 Q` bits and then `h_{i+1}`.
- **Refresh parameters.**
  - The `TopReference` with `top = next = P`: `Δ_0 = 1` and `G^st_0 = G_{Q_0}` (decision §4.1).
  - `levels` copies of the same root ring, with decoding level `L = levels - 2`.
    Logical levels schedule operations; they do not remove CRT primes.
  - CBD η = 1 for the fresh noise, and the decoder's smudge digits `d`.
  - The refreshed slots: all of `P`.
  - Extension primes: none (decision §4.2).
- **Hash key.** `hk`, from which every public matrix below is expanded (`HashSample`).

`Dio2Parameters` in `scheme.rs` holds the concrete ordered `primes: Vec<u64>`, ring dimension,
CRT width, gadget base width, level count, PRF settings, smudge digits, trapdoor width and
preprocessing error width. `pool()` constructs their common root ring; `chain()` repeats it
at every level; `rings()` also registers the final decoder's first-prime ring. A prime count
and bit width alone do not identify the concrete modulus or its CRT component ordering.
`validate()` checks structural constraints, not lattice security or decoder-noise admission.
The integration-test admission workflow is specified separately in §13.

## 4. Design decisions forced by the existing primitives

### 4.1 One fixed-modulus chain (`TopReference.next = TopReference.top`)

Every level uses `Q_0` and the same ordered CRT basis. Thus `Δ_l = 1` at every level with a
successor, `F^st_l = F^pub_l = G_{Q_0}`, and `w_0 = m_{Q_0}`. The decoder level is
`L = levels - 2`. `Dio2Parameters::chain` and `reference` in `scheme.rs` construct this contract.

There is one Program per kind (refreshing or final), not one Program per CRT prime. A
refreshing instance computes its shared PRF outputs on that chain; per-prime decoders read
those outputs. Initial rows and refreshed rows have the same root format. Generic re-targeting
in §2.1 specializes to `M = N = M' = Q_0`, so it has no modulus-rounding term here.

### 4.2 No extension primes or modulus drops

The state body, mask sampler, CBD samplers, smudge samplers and automorphism helpers all use
this fixed-modulus chain. Their inputs are supplied from `S_i`, not freshly encrypted child
inputs. No extension-prime pool or per-prime reordered sub-chain is constructed.

The level count must accommodate the Program's operations and output re-targeting. Increasing
`levels` does not enlarge `Q_0` or shrink noise through modulus drops. The chosen prime basis
must accommodate all within-step noise and decoding spacing, and separately pass the requested
security checks. Parameters of the separate high-level refresh API cannot be copied by adding
its slot and extension-prime counts.

### 4.3 The new-mask encoding is built from component rows

Step 4 of the proposal asks for an encoding "of `s_{i+1} G`". The refresh needs exactly the
two-component row `Σ` with `T = σ = (σ̄, 1)` in public form at the decoding modulus `Q_L`. The
refresh's own combination reads `[g | c_one]` with the second component of a public encoding of
one (`refresh_combination`, `crates/exponent-lut/src/rns_bgg/refresh/mod.rs`).

The Static PRF output is a private encoding with payload `t`, so its target is `v (t̄, 1)`, not
`(σ̄, 1)`. Its *component 1*, however, has target `v · 1`, independent of `t`. Hence:

- `g := component 1 of the σ sampler's gadget carrier`, target `v G_{Q_L}` with
  `v = σ̄` on the common fixed-modulus chain;
- `ω := component 1 of Γ_{Q_0 → Q_L, G_{Q_L}}(ONEPUB)`, target `1 · G_{Q_L}`;
- `Σ := (g, ω)`, key `(K_g | K_ω)` per component, target `(σ̄, 1)` mod `q` in form `G_{Q_L}`.

`Σ` is used only per component: by `MulPub` and by the refresh, which are linear in each component
(§2.1; `MulPub` reads component `j` of the private row and column `j` of its key). It is never the
input of a private product or a LUT, which would require payload `t`.

### 4.4 The automorphism primitive `Aut_k`

A bare substitution `X ↦ X^k` of an encoding also substitutes its secrets: it gives mask
`σ_k(s_i)` and payload `σ_k(t)`, so the result could not be refreshed with `Σ`, which is under
`s_i`. The LUT evaluation already switches both secrets back. One Static LUT branch (`lut_branch`,
`crates/exponent-lut/lean/ExponentLut.lean`; `lut_branch_action`,
`crates/exponent-lut/src/rns_bgg/encoding/lowering.rs`) performs these steps on a private state-form
input `c` of `μ` under `(s, r)` at level `l`:

1. **Routes:** applies `σ_k` to the row and to every key block, giving mask `σ_k(s)` and payload
   `σ_k(r)`.
2. **Switches the payload:** multiplies the stacked routed row by the decomposition `D_j` of a
   switching ciphertext `B_k` at level `l + 1`. `B_k` is preprocessed under `t` and satisfies
   `σ_k(r̄) B_{k,0j} + B_{k,1j} = T^sw_j + e_B`.
3. **ModDowns** the switched key.
4. **Switches the mask:** adds the helper `h_k` (target `σ_k(s)`), acted on by the decomposition
   `E_j` of the switched key.

The output is under the *original* mask `s` and has target `σ_k(μ) T^sw_j` at level `l + 1`.

dio2 adds this branch as a Program primitive:

`Aut_k(c)`: the branch with the switching plaintext `1`, i.e. `T^sw_j = Δ_{l+1} r_j G^st_{l+1}`,
and with no table coefficient and no sum.

- **Output:** the private encoding of `σ_k(μ)` under the same `(s, r)` at level `l + 1`, in state
  form, with the input's representation. Neither the mask nor the payload changes.
- **Plaintext:** any `μ`. The relation of `lut_branch` holds for every `μ`, because the
  substitution is a ring automorphism, so the LUT's monomial input contract is not needed.
- **Noise.** Let `p = Q_l / Q_{l+1}` and let `B_sw` bound the switching-ciphertext error `e_B`.
  The routed error times `D_j`, the helper error times `E_j`, the rounding of the intermediate
  ModDown of the switched key, and the final rounding are divided by the final ModDown. The
  switching term `p σ_k(μ) e_B` is not divided (`ExponentLut.lean`, the branch and finishing
  theorems; `crates/exponent-lut/src/rns_bgg/noise/rules.rs`). Hence

  `‖e_out‖∞ ≤ ⌈(routed + helper + switched-key rounding + final rounding) / p⌉ + ‖μ‖_1 B_sw`.

  For a monomial LUT input, `‖μ‖_1 = 1`. The implemented σ sampler returns a sign
  polynomial `σ̄ ∈ {−1,1}^n`, so its payload gain is `‖σ̄‖_1 = n`. There is no
  `(q + 1)` binary-sampler lifting factor. Since `p = 1` in dio2, modulus drops do not
  attenuate the routed, helper or switching errors.
- **Material:** the switching ciphertext `B_k` (Static preprocessing under `t`, by the
  obfuscator), and the level-`l` helper `HLP_l[k]` of the consuming chain (§6.9). Because
  `Aut_k` is used only for `k ∈ 𝒦`, the helpers it needs are in `S_i`.

In dio2, `Aut_k` is applied to the σ sampler's private output, which is under `(s_i, t)`, before
its component 1 is taken (§6.3). This gives `g^{(k)}` with `v^{(k)} ≡ σ_k(σ̄) (mod q)` and
`Σ^{(k)} := (g^{(k)}, ω)`. The constant `1` is fixed by `σ_k`, so `ω` serves every `k`.

### 4.5 Every refresh PRF key depends on `x`

`A'` does not depend on `x` (proposal, step 7). Suppose two inputs `x ≠ x'` at the same prefix
(same `A_i`, same label) refreshed target `o` with the same CBD keys. Then they would give
`y_x − y_{x'} = (σ_x − σ_{x'}) A' − (T_x − T_{x'}) G + 0`, a noise-free linear system in
`σ_x − σ_{x'}`. The same holds for repeated smudges.

Therefore:
- the σ key `k^σ_x`, the CBD keys `k^cbd_{x,o,j}`, and the smudge keys `k^sm_{x,q,o,j}` are all
  indexed by `x`;
- they are shared across steps `i`, because the label `A_i` varies with the path;
- the CBD keys of one target are shared by the chains, which is required so that every chain
  decodes the same `e'_{o,j}`;
- distinct targets use distinct `A'` and CBD keys, so no two refreshes share `(s, A', e')` (the
  refresh's precondition in `crates/exponent-lut/src/refresh/mod.rs`).

### 4.6 Path independence (invariants of the design)

- **Labels separate inputs.** The label `A_i` depends on every past chunk through the chain
  `h_{j+1}` (computed with `A_{j+1}` by `G(h_j, x_j)`), with a path-dependent value;
  distinctness over paths is an assumption (collision resistance of the chain and
  pseudorandomness of the labels, §12), not an unconditional consequence of this recurrence.
  Two input sequences that differ in some `x_j` with `j < i` reach step `i` with labels intended
  to be distinct. PRF pseudorandomness motivates the sign-mask distribution of `s_{i+1}`;
  deterministic label evolution does not prove collision freedom or independence. Inputs that
  agree on `x_0 … x_{i−1}` share `A_i` and are separated only by the key choice of the current
  chunk `x_i` (§4.5).
- **Keys scale with the chunk alphabet, not with steps or paths.** Every PRF key family (σ, CBD,
  smudge) is indexed by the current chunk `x ∈ {0,1}^eval_chunk_bits` and by the output it
  produces, never by `i` or by past chunks. Their number is proportional to `2^eval_chunk_bits`
  times the PRF outputs of one step.
- **Preprocessing is path-independent.** Refreshed keys `A'_{i,o}` and helper keys `P'_{i,k}`
  depend only on `(i, o)` or `(i, k)`, and BGG+ evaluation keys do not depend on attribute
  values. So every public key of step `i`, every decoder key `K`, and every preimage `K_pre`
  depend only on `(i, x_i, q, o, j)`, never on `x_0 … x_{i−1}`.

### 4.7 Anchor refreshes and the anchor width

The unmask decoder needs `b = s B + e_b` (`crates/exponent-lut/src/decoder/unmask.rs`). For
`i ≥ 1` this hint comes from the previous step: a refresh of the zero row (`c = 0`, `K = 0`,
`T = 0`) with `A' := ` a column block of `B_{i+1}` yields `σ B + e'`.

One refresh has output width `2 w_0`, and `B_{i+1} ∈ R_{Q_0}^{2 × M_B}`. The anchor therefore uses
`N_B = ⌈M_B / (2 w_0)⌉` zero-target refreshes. The last block is padded with columns from
`padded_anchor` in `step.rs`, using the next root domain and the literal tag
`"dio2/anchor-padding"`; the padded columns are discarded after decoding.

One pair `(B, T)` is sampled over `Q_0` and shared by every step and part of one
obfuscation. In the indexed equations below, `B_i := B` and `T_i := T` for all `i`.
The hints `b_i` remain step-specific because their masks `s_i` change. Preimages are
sampled separately for every target; sharing the anchor does not reuse a sampled preimage.
The public anchor is published as the singleton artifact `dio2/anchor`.
The same anchor and hint are used at `Q_0` by every decoder. Preimages satisfy
`B K_pre = K_decoded (mod Q_0)`, including the smudge key. No CRT lift from a smaller
per-prime chain is needed. `anchor_columns(w_0) = 2(w_0 + 2)` defines `M_B`.

## 5. Secrets and objects of step `i`

| Object | Value |
| --- | --- |
| `s_i = (s̄_i, 1)` | mask; `s̄_0` uniform binary, sampled by the obfuscator; `s̄_{i+1}` = σ PRF output (§6.3) |
| `t = (t̄, 1)` | Static payload secret, `t̄` ternary, shared by every step |
| `z_i` | state |
| `A_i ∈ Z_Q^v`, `h_i ∈ {0,1}^{h_bits}` | labels and chain value, **public in the clear**: `A_0` and `h_0` uniform, sampled and published by the obfuscator; the evaluator computes `(A_{i+1}, h_{i+1}) = G(h_i, x_i)` (§6.4) |
| `B_i ∈ R_{Q_0}^{2 × M_B}` | shared anchor `B_i = B`, with shared trapdoor `T_i = T` |
| `A'_{i,o} ∈ R_{Q_0}^{2 × 2 w_0}` | root key of input `o` in step domain `i`; no `x` |
| `P'_{i,k}` | root helper key of `σ_k` in step domain `i` |

`step::root_key` selects the actual input tags `dio2/one-private`, `dio2/state`,
`dio2/label-0` and `dio2/chain`, or `RnsBggRoot::helper_tag` for helpers. Mathematical
key subscripts are not literal hash-transcript strings. Each row key has four blocks
stored as an `RnsBggMatrix`; the two-by-two block notation above denotes their concatenation.

The step input `S_i` is the following set of level-0 rows (modulus `Q_0`, form `G_{Q_0}`, error
CBD(1)), all under mask `s_i`. This is exactly the proposal's input list:

| Name | Key | Target `T` | Proposal name |
| --- | --- | --- | --- |
| `ONEPRIV` | `A'_{i,priv}` | `(t̄, 1)` | `one_private_encoding` |
| `ONEPUB` | `A'_{i,pub}` | `(s̄_i, 1)` | `one_public_encoding` |
| `STATE` | `A'_{i,state}` | `mono(z_i) (t̄, 1)` | `state_encoding` |
| `LBL[r]`, `r < v` | `A'_{i,(lbl,r)}` | `mono(A_i[r]) (s̄_i, 1)` | `label_encodings` |
| `CHN[b]`, `b < h_bits` | `A'_{i,(chn,b)}` | `X^(n h_i[b]) (s̄_i, 1)` | chain value |
| `HLP[k]`, `k ∈ 𝒦` | `P'_{i,k}` | `(σ_k(s̄_i), 1)` | `helper data` |
| `b_i` | `B_i` | 0 | `anchor_sample` |

`𝒦` is the union of `automorphism_indices` of every LUT input layout of every program evaluated in
a step:
- `Π_i` for all `i`;
- the PRF readout LUT and the sampling LUT;
- the CBD and smudge children.

`ONEPRIV` and `STATE` are Static private inputs at level 0. `ONEPUB`, `LBL` and `CHN` are public
inputs. As every existing public encoding does (`RnsBggEncoding::public_payload`), they carry
their clear plaintexts `1`, `mono(A_i[r])` and `X^(n h_i[b])`, which the evaluator carries as
polynomials from the previous step's label hash (§6.4) or from the published `A_0`, `h_0`.
`MulPub` and the label hash read them.
`HLP[k]` is the level-0 Static helper `s P − σ_k(s) G_{Q_0}`, matching the proposal's
`s A_k − σ_k(s) G + e`. Helpers at level `l ≥ 1` of the common chain are derived publicly by the
evaluator (§6.9).

## 6. Evaluation of step `i` on input `x = x_i`

For a non-final step (`i < i_f`, §8), the common Program is evaluated on one chain with
`Q_l = Q_0` at every level. Every intermediate remains under `s_i`. The ordinary Program
keys depend on `(i, x)` and declared roles; each decoder additionally selects its part and
prime. They do not depend on preceding chunks `x_0 … x_{i−1}`, so preprocessing remains
path-independent. §6.7–§6.8 decode every prime of a part and recombine the results.

### 6.1 Evaluator bits (proposal step 2)

`XB[b] := X^(x_monomial(b, x_b)) · ONEPUB` for `b < eval_chunk_bits`: a public exponent encoding
with key `X^(x_monomial(b, x_b)) A'_{i,pub}` and that same clear monomial as plaintext. The
evaluator constructs this family outside `Π` from the public chunk value. One shared graph
helper applies `multiply_monomial(exponent)` to both the ONEPUB row and its key blocks. The
exponent form is the default because `MulPublic` accepts only exponent operands (Program
validation, `crates/exponent-lut/src/program/mod.rs`). A coefficient bit `x_b · ONEPUB`, with key
`x_b A'_{i,pub}` (the zero row when `x_b = 0`), is allowed only where `Π_i` reads it outside
`MulPublic`. `P_{i,x}` denotes the common `Π` with its step row and `xbits` inputs bound as data,
not a Program rebuilt with those bits fixed. The keys depend on `x`, which is allowed because
preprocessing is per `(i, x)`; the Program identity and declared key shapes do not.

### 6.2 State transition (proposal step 3)

Evaluate `Π_i` (Static) on `state = STATE`, `xbits = XB`, and `yrhs = RHS(y_i)`. The Static RHS
ciphertexts encrypt `Enc_i(y_i)` under `t` at the levels where `Π_i` reads them.

The result is `NS`: a private encoding of `mono(z_{i+1})` under `t` at the level of the last LUT.
Then `NS_L := Γ(NS → Q_L, F^st_L)`.

### 6.3 Next mask (proposal step 4)

`FreshSecretDeclaration::declare` builds the sign sampler with `PrfSampler::sign_polynomial`
(`crates/exponent-lut/src/refresh/mod.rs`,
`crates/exponent-lut/src/program_gadgets/prf_sampler.rs`). It uses the
chunk-specific σ keys, the labels `LBL` plus `ONEPUB` as its PRF input, and `ONEPRIV`
as accumulator. The sampling LUT returns `±1` with no binary offset.

Its private output `S^σ` has target `σ̄ t`, where `σ̄ ∈ {−1,1}^n`. The same polynomial is used
for all CRT primes. `Aut_k(S^σ)` supplies the helper mask outputs for `k ∈ 𝒦`. The Program
must leave sufficient logical levels for these operations and re-targeting to level `L`.

Take component 1 directly from the full-gadget output: `g` encodes `σ̄ G_{Q_0}` and
`g^(k)` encodes `σ_k(σ̄) G_{Q_0}`. Let `ω` be component 1 of `ONEPUB`, encoding
`G_{Q_0}`. Then `Σ = (g, ω)` and `Σ^(k) = (g^(k), ω)` have targets `(σ̄,1)` and
`(σ_k(σ̄),1)`. `RnsBggNoiseRefresh::mask` constructs the shared mask row `E^σ`
by joining these components. The nonterminal fixed-modulus boundary guarantees
that public and state forms coincide, so neither the shared mask nor its helpers
need another gadget decomposition or right multiplication after assembly.
State and private-one payloads are also read directly. The label hash's public outputs
already use the same gadget and need no level-conversion action before multiplication.
The direct output accessors check source-level admission; scalar decoder weights,
fresh-error and smudge conversions still use explicit re-targeting.
The initial mask is binary; subsequent masks are signs.

### 6.4 Label hash (proposal step 5)

The step Program of a refreshing step appends the counter-mode TurboSHAKE128 label hash
(`TurboShake128LabelHash::append`, `crates/exponent-lut/src/program_gadgets/turboshake128.rs`) on
one public input family, root tag `dio2/hash-input`, of `8 |M| + 1` members:

- members `b < h_bits` read `CHN[b]` (the sign encodings `X^(n h_i[b]) s_i`);
- the next `8 ceil(c/8)` members are the evaluator bits as signs, `X^(n x_b) ONEPUB` for
  `b < c` and `ONEPUB` (bit 0) for the padding bits, formed outside `Π` like `XB` (§6.1), rows and
  keys alike (`HashInputLayout`, `step_root`);
- the last member is `ONEPUB`, the hash's unit.

The hash evaluates `Y_k = TurboSHAKE128(T || BE32(k) || h_i || x_i, 0x1F)` for every needed
instance `k` with sign encodings `(-1)^bit = X^(n bit)`, computing each chi output as an exact
four-term sign identity of public-by-public products whose gadget-side operand is always a
round input, and sharing each theta column-parity prefix between the outputs that read it. It
outputs two families:

- `v` label encodings of payload `4^(log2 Q) mono(A_{i+1}[r])` (the first `v log2 Q` stream bits,
  little-endian per label, packed in the last round);
- `h_bits` chain encodings of payload `2^rounds X^(n h_{i+1}[b])` (the next stream bits).

Their public scales are removed by the payload switch (§6.5). The hash's round, prefix, label and
chain families are materialized once per step and chunk (`parallel_materialized`), also where
the deferred lowering of the samplers lowers other families where they are read; the label and
chain families are exported to the refresh composition
(`ProgramBuild::lower_deferred_exporting`), and each label or chain refresh lane reads one member
(`ProgramBuild::family_member`). The evaluator reads each output's clear payload once per step
and carries `2^-(2 log2 Q)` and `2^-rounds` times them as the clear payloads of the next `LBL` and
`CHN`. The final step has no label hash.

The noise of the hash is the simulated noise of `Π_i`: the noise Program declares the label and
chain member 0 as representative outputs (their bound is the family envelope), and the simulated
event counts include every member. At production sizes the hash is about 4.5 million public
products per step and chunk.

Graph-only claim construction uses `Dio2::with_inputs_by_shape` to declare PRF tables,
selectors and other inputs without materializing them. This does not execute the graph:
execution requires concrete bindings. Production family cardinalities are retained in
symbolic integer expressions, and runtime materialization must reject unaddressable sizes.
Noise-representative Programs must not replace production sampler/event counts.

The full smudge Program places all weight-one digits into a single row, in digit-major
column order: PRF member `(column n + coefficient) d + r` is placed at coefficient
`coefficient` of column `r * smudge_columns + column`. Both placement and column sums
use indexed bodies; adding digits changes counts, not the number of Program operations.
The graphs never form that row (§14.1): it is a deferred output, read one
column block at a time where a part's decoder needs it. Column `c` of a decoder's smudge
is a parallel loop over the digits `r` followed by an ordered sum, each digit reading block `r * smudge_columns + column`
(one loop over its `n` coefficient members, each a PRF member lowered in place) and
re-targeting it alone to the scalar form `P^r 2^-1 mod Q`; the columns are one loop that
places each column with a loop-dependent unit row. The weight `P^r 2^-1 mod Q` of digit `r`
is one indexed power-of-base constant times `2^-1`; there is no digit-sized literal table and
no family of weights. The graph body size is independent of `d`; executed work still scales with the digit count.
No re-targeting acts on several blocks at once (no `I_k ⊗ target`), and the centering row is
one all-coefficients constant of the decoded row's width.
Noise-representative Programs still store one digit and apply every weight to its bound;
they do not replace the full production member counts or the full noise event budget.
The noise model restores the packed sum node's logical per-digit reduction multiplicity,
preserving the pre-packing scalar-digit event budget and its tail multiplier.
Counts occur in loop/family bounds; fixed PBC bucket schedules, the label hash's constant
index tables and the user's Program body remain explicit graph structure.

### 6.5 Payload switch of the labels (proposal step 6)

`N[r] := MulPub_k(H_lbl[r], E^σ)` with `k = 2 log2 Q` and `N'[b] := MulPub_k(H_chn[b], E^σ)` with
`k = rounds` have targets `mono(A_{i+1}[r]) (σ̄, 1)` and `X^(n h_{i+1}[b]) (σ̄, 1)` in state form
at `Q_L`. `MulPub_k(P, c)` is the scaled raw-row product (`Carrier::mul_public_scaled`,
`RnsBggParameters::mul_public_rows_scaled`): with `P` of plaintext `α = 2^k` times a signed
monomial, it decomposes `2^-k K^c` and adds `2^-k α c_j`, so the error of `c` is multiplied by
the signed monomial `2^-k α` only, and the result encodes `2^-k α T`.

The proposal names `new_state_encoding` as the second operand. The operand that replaces the
payload by `s_{i+1}` is the step-4 encoding `E^σ`, so this spec uses `E^σ`.

`E^σ` is not a Program wire: it is not a Static private exponent wire, and Program validation
rejects coefficient operands of `MulPublic`. `MulPub` here is therefore the *raw-row*
multiplication of §10 item 9. It acts on a public row (with its clear `α`) and a general row
(modulus, form, key blocks, error bound), and its relation is the general component theorem
`mul_public` (`crates/exponent-lut/lean/ExponentPublic.lean`) applied to the plaintext `2^-k α`
and the key `2^-k K^c`.

### 6.6 Refresh targets (proposal step 7)

All targets are rows at `Q_L` in form `F^st_L`:

| Target `o` | Row | `T` (mod `q`) | `A'` | Becomes in `S_{i+1}` |
| --- | --- | --- | --- | --- |
| `priv` | `Γ(ONEPRIV)` | `(t̄, 1)` | `A'_{i+1,priv}` | `ONEPRIV` |
| `pub` | `E^σ` | `(σ̄, 1)` | `A'_{i+1,pub}` | `ONEPUB` |
| `state` | `NS_L` | `mono(z_{i+1}) (t̄, 1)` | `A'_{i+1,state}` | `STATE` |
| `(lbl, r)` | `N[r]` | `mono(A_{i+1}[r]) (σ̄, 1)` | `A'_{i+1,(lbl,r)}` | `LBL[r]` |
| `(chn, b)` | `N'[b]` | `X^(n h_{i+1}[b]) (σ̄, 1)` | `A'_{i+1,(chn,b)}` | `CHN[b]` |
| `(hlp, k)` | `Γ(Σ^{(k)} → F^st_L)` | `(σ_k(σ̄), 1)` | `P'_{i+1,k}` | `HLP[k]` |
| `(anc, β)`, `β < N_B` | zero row | `0` | block `β` of `B_{i+1}` | part of `b_{i+1}` |

### 6.7 Refresh of one part `(q, o, j)`

This is the existing per-part combination (`refresh_combination`,
`crates/exponent-lut/src/rns_bgg/refresh/mod.rs`), with the inputs replaced as follows:

- `u = [g | ω] (I_2 ⊗ G_{Q_L})^{-1}(Q_q A'_{o,(j)})`, where `Q_q = Q_L / q`.
- `v = c_{o,j} · G^st_L{}^{-1}(R_q)`, with `R_q ≡ Δ_L^{-1} Q_q (G_{Q_0} mod q) (mod q)` and
  `R_q ≡ 0` modulo the other primes of `Q_{L+1}`.
- `w = [f_{o,j,k} G_{Q_L}^{-1}(Q_q)]_k`. Here `f_{o,j}` is the CBD fresh-noise carrier with:
  - keys `k^cbd_{x,o,j}`;
  - PRF input `Γ(LBL)` and accumulator `Γ(ONEPRIV)`;
  - target `e'_{o,j} G_{Q_L}`.
- `d = u − v + w = s_i K − Q_q y_{o,j} + E`.
- Decode with the smudged unmask decoder:
  - hint `b_i mod Q_L` and preimage `K_pre`, with `B_i K_pre ≡ K̃ + K^sm (mod Q_0)`;
  - smudge child with keys `k^sm_{x,q,o,j}`, the same PRF input, and the same accumulator.

  This gives `y^{(q)}_{o,j} = y_{o,j} mod q`.

`y_{o,j} = σ A'_{o,(j)} − T_j G_{Q_0} + e'_{o,j}`, which is a level-0 row of `S_{i+1}` (§4.1).

### 6.8 Recombination

`y_{o,j} := CRT_{q ∈ P}(y^{(q)}_{o,j}) mod Q_0`. Then `S_{i+1}` is:
- `ONEPRIV`, `ONEPUB`, `STATE`, `LBL`, `CHN`, and `HLP` with rows `(y_{o,0}, y_{o,1})` and keys
  `A'_{i+1,o}` / `P'_{i+1,k}`;
- `b_{i+1} = [y_{(anc,β),0} | y_{(anc,β),1}]_β`, truncated to `M_B` columns.

### 6.9 Derived helpers

Every consuming LUT or automorphism reads the root helper for its automorphism index,
re-targeted to the consuming logical level. All these levels have modulus `Q_0` and gadget
`G_{Q_0}`. The helper's input key and row are supplied through the same rooted Program
bindings as other inputs, including local level 0; there is no freshly encrypted helper
per child or per prime. Its error starts from the root-row CBD bound and is propagated by
the relevant re-targeting/consuming actions.

## 7. Obfuscator

**Setup.**
- Sample `hk`, `t̄`, `s̄_0`, `A_0`, `h_0`, and one shared `(B, T)` (§8).
- Sample the PRF key layouts `k^σ_x`, `k^cbd_{x,o,j}`, and `k^sm_{x,q,o,j}` for every
  `x ∈ {0,1}^eval_chunk_bits`.

**Step-0 encryption.** Encrypt `S_0` directly in the format of §5: `y = s_0 A'_{0,o} − T G_{Q_0}
+ e` and `b_0 = s_0 B_0 + e`, with `e ← CBD(1)`. The implementation subtracts two independent uniform binary
matrices: coefficient probabilities are `Pr[-1]=1/4`, `Pr[0]=1/2`, `Pr[1]=1/4`.
A single uniform ternary sample would have a different distribution.

This contract applies only to the rows of `S_0` and to `b_0`. The Static preprocessing
ciphertexts keep their Gaussian contract (`encoding_contract`): the RHS ciphertexts and the LUT
switching ciphertexts under `t`.

**Per `(i, x)` preprocessing** of the evaluation of §6 (one fixed-modulus chain). This is the proposal's
`noise_refresh_preprocess` together with the program preprocessing:

- **Public keys.** Every public key of the Static evaluation is derived from the input keys
  `A'_{i,o}` and the helper keys `Γ(P'_{i,k})`. These replace the hash-sampled input and helper
  keys. The keys of the evaluator bits are `X^{x_monomial(b, x_b)} A'_{i,pub}` (§6.1).
- **Static RHS ciphertexts under `t`** for:
  - `Enc_i(y_i)` (the proposal's `RHS(y_i)`);
  - the selectors of `k^σ_x` (the proposal's `RHS(new_secret_prf_key)`), `k^cbd_{x,o,j}` and
    `k^sm_{x,q,o,j}`;
  - the sampler offsets.
- The switching ciphertexts `B_k` of the `Aut_k` steps (§4.4), under `t`, for `k ∈ 𝒦`.
- The LUT switching ciphertexts of every LUT.
- **Per part `(o, j)` and prime `q`:** the decoder key `K = K_u − K_v + K_f Z + K^sm` and its
  preimage `K_pre` under `(B_i, T_i)` (§4.7).

The obfuscation is `S_0`, `{B_i}`, and the per-`(i, x)` preprocessing; `hk`, `A_0`, `h_0`, the step
rows of the function and the PRF coordinate tables are public inputs it shares with the
evaluator.

**One graph.** The obfuscator is one DSL graph, executed once into one artifact production
(`Dio2::obfuscate_with_hash_key` in `crates/io/src/dio2/scheme.rs`):

1. Sample `t̄` (ternary), `s̄_0` (binary) and, in a singleton parallel loop, the shared anchor
   `(B, T)`; encrypt `S_0` and `b_0`. These are the only encryptions: no other row or
   ciphertext of the obfuscation reads `s_0`.
2. For each Program kind (a refreshing step, the last step) one parallel loop over its
   instances (every refreshing step and chunk `(i, x)`, every chunk of the last step) lowers the
   Static preprocessing of the uniform step Program once: its RHS plaintexts (`Enc_i(y_i)`, the
   chunk's selectors, the offsets) and integer data (the step's row, the chunk's coordinate
   tables) are graph values selected by the loop index, and its hashed public matrices carry the
   instance's hash domain `(i, x)` (root keys: `i`).
3. The instance's decoded keys come from the key-only refresh composition on the lowered public
   keys — the same composition the evaluator runs on rows, with the same key helpers — not from
   an online evaluation; neither the payload `t` nor the mask enters them. One parallel loop over
   every part and prime computes each decoded key (its target, its CBD blocks and smudge
   blocks computed in the lane, §14.1) and samples its preimage under the shared
   anchor trapdoor, selected in the lane, so no family of decoded keys is held.
4. Every per-instance artifact role is published as one family of the instances' values, so the
   evaluator reads instance `(i, x_i)` by its runtime index. The RHS ciphertexts of the PRF
   selectors are sampled once, at binding, in one loop over the selector bits (each bit lifted
   where its ciphertext is sampled); their bottom rows are exported, and a PRF member lowered
   in a part's lane reads its ciphertexts' bottom rows back by index and hashes their top rows
   again.

**Evaluator.** For `0 ≤ i < i_f`: run §6 with `x_i` to get `S_{i+1}`. At `i_f`, run §6.1–§6.2
with `x_{i_f}` and decode the outputs (§8). This is one DSL graph
(`evaluate_chunks` in `crates/io/src/dio2/scheme.rs`): a sequential loop over the refreshing steps carries `S_i`
and the clear payloads of `LBL` and `CHN`, its body lowers the step Program once on the rows of `S_i` (graph
values, each family member encoded where it is read) and reads the material of instance
`(i, x_i)` by index; the last step's Program and output decoder follow the loop. Each family of
`S_{i+1}` (`LBL` with `ONEPUB`, `CHN`, the helpers) is one loop over
its members, each decoding the two parts of its target; `ONEPRIV` and the state are singleton row-pair families whose two components are
decoded in a parallel loop, and the hint uses a loop over the anchor parts.

## 8. Outputs

**Implemented output.** The plaintext output is the final state, released only at
`i_f = stream_length − 1`. The final Program has a dedicated state-output decoder.

The last step evaluates `Π_{i_f}`, decodes its outputs, and performs no refresh, because
`S_{stream_length}` is never used. The one shared anchor still serves both refresh
and final-output preimages; §6.3–§6.8 run only for `i < i_f`.

Every earlier step still decodes internally: the refresh of §6.7 is a decode, by the smudged
unmask decoder, of `y_{o,j} mod q` for every part. Those decoded values are the rows of
`S_{i+1}`, which are encodings and not plaintext outputs of the function.

The final state wire is a private exponent LUT output, a signed monomial
`mono(z_stream_length)` under the payload secret. All ordinary levels have modulus `Q_0`.
Let `q_out = primes[0]` and `Delta_out = Q_0 / q_out`. Retarget component 1 of the
final state to the scalar form `Delta_out` and add the weight-one smudge digits,
each retargeted to `P_s^r / 2 mod Q_0`. Preprocessing applies exactly these same
operations to the public key and samples its preimage under the shared anchor.
Evaluation computes

```
v = b_last K_pre - (Gamma(c_state)_1 + u) - AllCoefficients((Q_0 + 1) / 2)
plaintext = Round_(Q_0 -> q_out)(v)
```

The sign is inherited from `c = s K - payload + error`. The all-coefficient half
correction centers the digit smudge; it is not a scalar constant polynomial.
The already-rounded plaintext must contain exactly one coefficient equal to `+1` or `-1`,
with all other coefficients zero. Its exponent must be divisible by the layout stride.
Only then is the decoded monomial mapped to the released state; zero and malformed
polynomials are rejected. These checks apply after rounding, not to the noisy row `v`.
The preimage is per `(i_f, x)` and smudge keys are indexed by current chunk and
purpose only (§4.6), independently of past inputs. No next-mask, CBD, label, or
helper refresh is computed at the final step.

| Boundary | Existing contract | Fixed-modulus connection |
|---|---|---|
| High-level Static decoder | Next-level modulus is the plaintext modulus; requires a strict drop | Preserved for existing callers |
| High-level Dynamic decoder | Explicit plaintext modulus | Preserved; dio2 does not switch modes |
| Low-level smudged unmask | Hint times preimage minus encoded row, with centered smudge | Shared by internal refresh and final output |
| Dio2 final output | Fixed-modulus state carrier | Explicit scalar cofactor and first-prime rounding above |

**Output admission.** Check output correctness and hiding independently of internal
refresh admission, with spacing `Delta_out = Q_0 / q_out`. Every final decoder must satisfy

`2(P_s^{d_u}/2 + F_u) < Delta_out`.

Here `F_u` includes the output-selection action, child/helper errors, and
`e_b K_pre` using the shared anchor's actual preimage bound. Each final decoder's
failure probability and smudge exposure enter the global correctness and hiding
budgets of §9. Merely satisfying an internal refresh check does not discharge these
output obligations.

Releasing coefficient outputs directly would instead need a new coefficient-output decoder
(normalization, selection action, spacing, and noise contract), which is not specified here.

## 9. Correctness and noise

**Steady state (unconditional part).** Every row of `S_{i+1}` has error exactly `e'_{o,j}`, the
fresh-noise PRF output, provided every part decodes correctly; the noise inside step `i` does
not enter. The sampler's support gives `‖e'‖∞ ≤ 1` for any label, and `S_0` meets the same bound
by construction. Correctness therefore reduces to one step whose input rows have `‖e‖∞ ≤ 1`.

The *distribution* CBD(1) of `e'`, and its independence across targets, steps, and paths, hold
only under the PRF and label assumptions of §12. The sampler's exact distribution requires a
uniform PRF readout (`crates/exponent-lut/src/program_gadgets/prf_sampler.rs`). Worst-case
admission uses only the support bound; average-case admission additionally uses these
assumptions.

**Admission of one step.** Every part `(q, o, j)`, for every non-final step program `Π_i` (`i < i_f`), every `x`, and
every target `o`, must satisfy the existing acceptance conditions (`fits`:
`2(P_s^d/2 + F) < Q_q`; `hides`: `P_s^d > F 2^bits`;
`crates/exponent-lut/src/rns_bgg/noise/refresh.rs`). Under the average-case model, the union of
their failure probabilities over all parts, steps, and inputs of one evaluation must fit an
overall failure budget.

`F` must bound all of the following error sources, each with a contract that dio2 supplies
instead of the simulator's fresh-sample assumption (§10 item 8):
- `e_g` (σ-sampler carrier) and `e_ω` (`Γ` of `ONEPUB`), through `(I_2 ⊗ G)^{-1}`. Dio2 supplies its derived input error rather than assuming a new encryption.
- The target error through `Y`. This is the simulated noise of `Π_i`, of the label hash output
  followed by the scaled raw-row `MulPub`, or of the `Γ` steps, all starting from input bound 1.
- The fresh carrier `f` through `Z`, with child inputs derived by `Γ` from rows of bound 1
  instead of fresh encryptions.
- The smudge carrier's encoding error.
- `e_b K_pre`, with `‖e_b‖∞ ≤ 1` and the preimage width and bound of the trapdoor of `B_i` over
  `Q_0` with `M_B` columns, not of a per-part trapdoor at the decoding modulus.
- The `Aut_k` branches of §6.3: the undivided switching term with payload gain
  `‖σ̄‖_1 = n` (§4.4), plus derived helper errors. Fixed-modulus re-targeting adds no
  modulus-drop rounding; decoder rounding is accounted by the spacing condition.
- Inside every child and the step program: LUT helper errors from §6.9 (the `Γ` bound of input 1)
  instead of fresh helper errors.

Rows derived from one source (for example `ω`, every child accumulator, and every helper) share
provenance. The average-case model must either track it or use the worst-case bound for those
terms.

**Aggregate hiding budget.** The `hides` condition is per smudged value, and the decoder's
statistical hiding must be accounted over every observed value
(`crates/exponent-lut/src/decoder/decoding.rs`). The parameters must satisfy

`Σ_a F_a / P_s^{d_a} ≤ 2^{−λ}`

over all smudged coefficients `a` an adversary observes: columns, polynomial coefficients, both
components, all parts `(q, o, j)`, all steps, all evaluated paths, and all output decoders of
§8. With a uniform budget, every value needs at least `λ + ⌈log2 N_obs⌉` hiding bits. This
budget is separate from the correctness-failure budget.

**Plaintext condition.** Each decoder returns the residue of the same refreshed row
modulo its selected prime. The Program, sign mask and part's CBD output are shared; only
prime-specific actions and smudges differ. Correct decoding and CRT reconstruction therefore
recover one row modulo `Q_0`. No prime-dependent binary lift is used.

**Implemented checks versus security requirements.** `simulate_noise` produces bounds for
refresh and final decoders; `noise_accepted` checks `fits()` and `hides(statistical_bits)` per
returned bound. The average model's tail multiplier uses `decoded_coefficients` for the
configured evaluation, retaining full declared multiplicities. Choosing the global observation
budget and proving the aggregate hiding inequality above remain caller/security obligations.
The GPU round-trip tests check `fits()` and lattice estimates. Optional `STATISTICAL_BITS`
checks the existing per-value hiding condition without adding an observation-count margin.
The requested deployment model bounds the adversary to at most `2^100` observed random values;
connecting that model to the aggregate security reduction remains a proof obligation, not an
additional parameter-admission constraint. Without `STATISTICAL_BITS`, the test explicitly
reports toy-only acceptance. These checks are not a complete iO security proof. Correctness-model arithmetic is CPU work; cryptographic GPU test
execution is separate (§13).

## 10. Shared exponent-lut contracts used by dio2

These are the implemented interfaces, rather than a list of proposed API extensions.

The implementation separates preparation from noise refresh:

- `step::declare_step_payloads` declares the streaming transition and the next secret
  polynomial (`FreshSecretDeclaration`, PRF role `fresh-secret`), including its derived helper
  payloads, and the label hash (§6.4). Production prepares the refresh encodings lazily inside
  `prepare_refresh_payload`, including the scaled label- and chain-times-secret products.
  `RefreshTarget` statically separates ONEPRIV, ONEPUB, state, labels, chain bits, helpers and
  anchor into seven loop kinds. A Rust match builds only that kind's payload and
  destination-key arithmetic; there is no runtime selection across these kinds.
  It returns only the selected component, destination key and fresh-secret components
  as `RefreshPayload` graph handles. Preparation and consumption remain in the same
  loop lane; no family of all target payloads is materialized.
- `step::declare_refresh_noise` appends the refresh's fresh-error and smudge PRFs to
  the same Program. `NoiseRefreshDeclaration::declare` consumes the prepared mask;
  it no longer generates the next secret itself. The final decoder appends only smudge.
- `decoded_keys` calls `RnsBggNoiseRefresh::preprocess_keys` separately for each
  target kind's global component range. The common API owns prime enumeration and
  immediately passes each decoder key to the preimage consumer inside its lane.
  Preimages are stored separately as `dio2/refreshing/preimages/{private,one,state,labels,chain,helpers,anchor}`.
  Each artifact is instance-major, then group-local component-major, then prime-minor.
  Global component IDs still select the unchanged fresh-noise and smudge PRF outputs.
  No combined family of all decoder keys or grouped preimages is materialized.
- `next_rows` supplies each component to `RnsBggNoiseRefresh::evaluate_row`.
  The corresponding group's artifact and component-range start identify its
  preimages. This API owns prime enumeration, matching preimage indexing, unmasking
  and CRT recombination. Both APIs use the private `decoded` arithmetic internally to
  evaluate fresh errors and smudges through deferred block lowering.
  `assemble_refreshed_rows` routes the resulting parts to next-step inputs and the hint.
  In the carried row representation, ONEPUB is a singleton separate from the labels.
  Program input binding exposes their combined public input family, and the label-hash input
  family, on demand. Initial row artifacts use the six-family layout
  `[ONEPRIV, STATE, LBL, CHN, HLP, ONEPUB]`; old initial/preimage artifacts must be
  regenerated.

The stages share one Program and typed output handles so lowering and noise analysis
use the same sampler declarations. The boundary is logical, not a requirement to
materialize all prepared payloads before starting any refresh. Program identities
change with declaration order; previously recorded artifacts must be rebuilt.

1. **Output declaration.** `OutputDeclaration` is `Refresh { refresh, smudge }`
   or `Decode(smudge)` in `crates/exponent-lut/src/refresh/mod.rs`. `build_step` returns it
   together with the Program. It owns sampler outputs, counts and deferred block metadata.
2. **External anchor.** `step.rs` supplies the shared public anchor/hint and preimages to
   the existing low-level unmask decoder; no per-part trapdoor is created.
3. **Common key/row arithmetic.** `RnsBggNoiseRefresh<C, E>` in
   `crates/exponent-lut/src/rns_bgg/refresh/mod.rs` exposes `mask`, `decoded` and `output`.
   `Carrier` in `rns_bgg/rows.rs` has key-only and row/key implementations. Preprocessing
   computes decoded keys with the same arithmetic that evaluation applies to rows.
4. **Existing rows as inputs.** The Program owns input feedback, RHS and data declarations.
   Rooted `RnsPreprocessBuild`/`RnsOnlineEvalBuild` lower them with caller rows and helpers;
   sampler members consume those bindings without a separate encryption stage.
5. **Root/domain bindings.** `RnsBggRoot` fixes the input keys and helper keys at `Q_0`.
   Root domains distinguish steps; preprocessing instances additionally distinguish chunks.
   Material is selected from artifact families at the runtime instance index.
6. **Automorphisms.** `LutTable::automorphism` expresses the one-branch operation of §4.4;
   the ordinary Program lowering handles switching material, helper use and noise.
7. **Label hash.** `TurboShake128LabelHash::append` (with `mul_public_scaled` and materialized
   families) implements §6.4, and `Carrier::mul_public_scaled` the payload switch of §6.5.
   Noise-only Programs declare the label and chain member 0 as representatives, without
   changing production counts.
8. **Noise contracts.** `crates/io/src/dio2/noise.rs` supplies CBD input/hint errors,
   derived helper errors, declared sampler counts and the shared-anchor preimage bound.
   Its calculations account for both refresh and final-output decoders.
   `simulate_noise` always uses representatives; there is no full-target analysis mode.
9. **Raw-row actions.** Carrier re-targeting and public products act on general row targets
   without asserting that every target has the Static private payload `t`.
10. **Initial CBD sampling.** The obfuscator uses two independent bit samples per error
    matrix; Static preprocessing retains its separate Gaussian error contract.

The low-level fixed-modulus contract does not inherit the binary-mask or single-LUT security
claims of the separate high-level Static/Dynamic refresh APIs.

## 11. Cost (per refreshing step and evaluator chunk)

Let `N_tgt = 3 + v + h_bits + |𝒦| + N_B`, with `N_B = ceil(M_B/(2w_0))`.

- Component parts: `2 N_tgt` (`refresh_parts` in `step.rs`).
- Decoders/preimages: `2 N_tgt |P|`, one per component part and prime.
- Fresh CBD output coefficients: `2 N_tgt w_0 n`, shared by all primes.
- Smudge output coefficients: `2 N_tgt |P| w_0 n d` for refresh decoders.
- Label hash: per refreshing instance, about 57,000 public products per TurboSHAKE128 instance
  and later round, `ceil((v log2 Q + h_bits) / 1344)` instances, and `44` per label bit in the
  fused last round (4,493,248 for `v = 1024`, `Q = 256`, `h_bits = 256`, 12 rounds); the same
  products build the public keys at preprocessing.
- Static preprocessing instances: `(stream_length - 1) 2^eval_chunk_bits` refreshing
  instances and `2^eval_chunk_bits` final instances. Only decoder-specific work gains the
  explicit per-prime factor; the entire Program is not duplicated per prime.

These are logical work/cardinality counts, not simultaneous residency or measured latency.
Deferred outputs avoid materializing entire sampler families, but still perform their work.
For `v = 1024` and `h_bits = 256` there are 1,280 label and chain targets (the former label
matrix had about 8.4 million). The label hash materializes each round's `1600 K` public
encodings (`K` instances) and `320 K` parity prefixes once per step and chunk, about 21 GB per
encoding (row and key) at production sizes.

## 12. Security assumptions outside this specification

- The sparse-LWR PRF is a weak PRF on labels `A_i`.
- **Label freshness.** Keys are indexed by `x` only (§4.6), so the same pair
  `(x_i, A_i)` reached twice repeats `σ`, every `e'`, and every smudge. Within one path, a
  repeat at steps `i ≠ i'` would make the refreshed `ONEPRIV` rows (same payload target, keys
  `A'_{i+1,priv} ≠ A'_{i'+1,priv}`, same `σ`, same `e'`) satisfy a noise-free relation.

  The design therefore assumes that the labels `A_i` of all (step, path) pairs that an
  adversary can evaluate are pairwise distinct, except with probability below the collision
  budget `N_eval^2 / Q^v` plus the chain's collision probability. Same-label repeats with equal
  `(i, x_{<i})` are the same computation and are harmless.
- **Label hash.** `G` is modeled as a random oracle: counter-mode TurboSHAKE128 with a fixed tag
  and a fixed-length message is an injective encoding, so its stream is a random-oracle output
  under sponge indifferentiability (128-bit generic security, capacity 256), and distinct
  `(h_i, x_i)` give independent uniform `A_{i+1}` and `h_{i+1}`. The chain value `h_i` therefore
  separates paths up to its collision probability (`2^-128`-level for 256 bits). The hash is
  evaluated as an explicit circuit on encodings, so the random-oracle model is a heuristic here,
  and TurboSHAKE128's 12-round permutation has a smaller margin than SHA-3 (RFC 9861).
- One trapdoor anchor `B` is shared by all steps and parts (GPV preimages for many keys).
- The smudge heuristic of the existing decoder.
- Circular use of `t` across all steps.
- Hash-sampled public matrices model uniform ones.

## 13. Validation and parameter admission

### 13.1 End-to-end GPU workflow

`crates/io/tests/gpu_round_trip.rs` contains only complete application workflows: exhaustive
small two-step input coverage, a single-step case, a bounded two-step case and a three-step
case with two refreshes. Each uses the same sequence:

1. Build the configured ring/PRF/function fixture. Search increasing prefixes of its concrete
   CRT basis, up to the `PRIMES` ceiling. Ring dimension is configured by `N`, not automatically
   searched by this test.
2. Simulate all decoder errors with the selected preprocessing error width. Require a
   nonempty set of bounds and `fits()` for every bound.
3. Run the actual external lattice estimator on the candidate's ring dimension and modulus:
   `lattice_security_bits` for ternary-secret/Gaussian-error preprocessing, and
   `binary_secret_cbd_security_bits` for binary-secret/CBD(1) root rows with `2*n` coefficient
   equations, matching the existing dio2 search model. Both results must meet `SECURITY_BITS`.
   Estimator errors, non-positive requirements and non-positive error widths fail closed.
4. Construct the GPU runtime for the admitted parameters. The stage executor plans and
   executes obfuscation and evaluation with the same parameter object and artifact store.
5. Compare every selected input's decoded result against `StreamingFunction::evaluate`.

The variables below have prefix `MXX_IO_DIO2_`:

| Setting | Default | Meaning |
| --- | --- | --- |
| `N` | 4 | Ring dimension |
| `CRT_BITS`, `BASE_BITS` | 60, 30 | Prime and gadget widths |
| `PRIMES`, `LEVELS` | 6, 6 | Candidate prime-count ceiling and fixed-modulus level count |
| `INPUT_MODULUS`, `OUTPUT_MODULUS` | 4, 4 | Toy PRF moduli (dimension/support weight are 1) |
| `SMUDGE_DIGITS`, `TRAPDOOR_SIGMA` | 1, 4 | Decoder smudge count and trapdoor width |
| `ERROR_SIGMA`, `SECURITY_BITS` | 4, 1 | Positive preprocessing error width and required estimate |
| `STRIDE_LOG2` | 0 | State exponent-layout stride |
| `Y_BITS` | random | Optional obfuscator input bit mask, least-significant bit first |
| `SIMULATION_ONLY` | 0 | With 1, return after parameter admission; no GPU planning/execution |

The error-width and security-threshold defaults follow the test convention in
`crates/exponent-lut/tests/lwr_prf.rs`; 1 bit is not a production security target. No
selected-parameter setting bypasses the estimator. The binary initial-mask model does not
by itself cover all refreshed sign-mask observations, shared-secret samples or the PRF.
Lattice estimates are not a complete security argument for dio2 (§12).

The default parameter-only run returned 11 bits for each estimator model and met the 1-bit
test threshold; requesting 12 bits rejected the candidate. This is recorded tool output,
not a claim that the tiny ring offers practical security. Sage must be available on PATH.
The positive-error configuration has not yet completed a new full GPU round trip; older
zero-preprocessing-error round-trip results do not validate that changed configuration.

### 13.2 Unit tests and diagnostics

- `crates/exponent-lut/src/rns_bgg/gpu.rs`: nine GPU component regressions for decoded-key
  agreement, repeated carries, monomial validation, CRT reconstruction, refresh arithmetic,
  sampler/helpers, preimage equations and two rooted-material cases. Their small fixture
  accepts `MXX_EXPONENT_LUT_COMPONENT_*` overrides. These are opt-in with `--ignored`.
- `crates/io/src/dio2/step.rs`: the application root-domain GPU regression, also opt-in, plus
  graph/declaration tests. Other existing source unit tests cover noise and graph structure.
- `crates/io/src/dio2/noise.rs`: the ordinary `parameter_candidates` test compares small
  noise-only candidates and asserts at least one satisfies every decoder bound. It replaces
  the former `dio2_toy_parameters` example and does not claim lattice-security acceptance.
- `crates/io/examples/dio2_residency.rs`: a retained diagnostic command for payload/graph
  inspection and optional synthetic-input GPU planning. Its numbers do not certify complete
  execution, artifact-backed correctness, or peak VRAM at production scale.

The ten relocated GPU unit tests and noise-only candidate test passed after relocation.
Compilation, parameter admission, unit execution and full round-trip acceptance are separate
results. Commands and historical source-specific evidence are in
`crates/io/DIO2-SIMPLIFICATION-VALIDATION.md`.

### 13.3 Claims and proofs

`crates/io/src/dio2/claim.rs` connects the recorded obfuscation and evaluation graphs into a
closed `ProtocolDecl`, including external inputs, artifact dependencies, selector one-hot
requirements and the ideal streaming function. The export fixture is
`crates/io/tests/dio2_claim.rs`. Exporting a proposition or validating a graph is not proving
it. Graph-only inputs do not supply real PRF tables or executable ciphertext artifacts.

## 14. Implementation ownership and execution

| Owner | Responsibility |
| --- | --- |
| `crates/io/src/dio2/function.rs` | Streaming function, step data and clear/DSL ideal evaluation |
| `crates/io/src/dio2/scheme.rs` | Parameters, public API, initial material, preprocessing, artifact storage and evaluation |
| `crates/io/src/dio2/step.rs` | Application Program, root objects, label hash and refresh target wiring |
| `crates/io/src/dio2/noise.rs` | Decoder error composition, representative noise analysis and event counts |
| `crates/io/src/dio2/claim.rs` | Two-stage correctness protocol and external-input contracts |
| `crates/exponent-lut/src/refresh/mod.rs` | Fixed sampler/output declarations |
| `crates/exponent-lut/src/rns_bgg/refresh/mod.rs` | Shared key/row refresh and final-output arithmetic |
| `crates/exponent-lut/src/rns_bgg/rows.rs` | Carrier abstraction and general row actions |
| `crates/exponent-lut/src/decoder/unmask.rs` | Shared unmask/centered decoding primitives |
| `crates/backends/src/` | Generic lowering, GPU planning, memory ownership and execution |

The former io-specific carrier, composition, obfuscation and evaluation wrapper files are
not separate implementation layers. `scheme.rs` owns the application orchestration;
`step.rs` connects typed Program outputs to `OutputDeclaration` and
`RnsBggNoiseRefresh` rather than duplicating decoder arithmetic.

### 14.1 Material ownership and residency

Initial private/state rows and the hint are singleton artifact families. Labels and helpers
are indexed families. Evaluation selects their members into the initial carry and carries
row families, hint and the clear label and chain payloads through one sequential loop. The shared anchor is a
singleton, independent of stream length. Preimages remain independently sampled for each
decoded key; sharing the anchor does not merge those artifacts.

Program sampler outputs are deferred and read by column block at their consumer. Preprocessing
artifacts and PRF input tables/selectors are indexed by instance/member, rather than requiring
one resident matrix per logical output. Large integer inputs use artifact-backed storage when
the combined payload exceeds the threshold in `InputStorage`; secret selector artifacts are
removed from the public object after obfuscation. Shape-only mode avoids their concrete
materialization and cannot substitute for executable input data.

Host input generation, artifact volume and total work can still be large. A symbolic family
count, a graph-node bound and a VRAM bound are different properties.

### 14.2 Parallelism and graph size

Independent instances, refresh targets, components, columns, smudge digits, CRT terms and
preimage generation are exposed through parallel loops. Step-to-step state transitions and
internal recurrences remain sequential. The generic backend chooses concurrency; io does not
supply a separate W/C controller. Ordered sums of independent terms preserve the arithmetic
and noise sample identity.

The Program uses family/loop counts for large parameter-dependent multiplicities. Fixed PBC
bucket schedules, the helper schedule and the user's step body can contribute graph structure.
Graph-size regression tests cover their stated parameter variations; they do not establish
constant runtime or memory for arbitrary Programs. Capacity results require the actual
backend revision, parameters, device, native resources and complete measured stage.
Historical extrapolated payload subtotals are not normative memory guarantees in this spec.

### 14.3 Hash domains and large indices

Root keys separate steps and object roles. Preprocessing instances additionally separate
chunks, while PRF key families are shared across steps and indexed by chunk/purpose. Member
hash tags use signed, length-prefixed integer components, allowing symbolic indices beyond
64 bits. Compile-time integer and runtime operand forms must serialize the same bytes.
Instance/domain components retain their defined U64Le framing. Artifacts from an older
member-tag encoding are not interchangeable and must be regenerated.

## 15. Review boundaries and outstanding obligations

- The fixed-modulus chain and sign sampler described in the body are the current design;
  there is no overriding per-prime-chain or binary-mask revision to apply afterward.
- Correctness depends on matching key-only and row/key lowering, artifact indices, state
  feedback and all decoder error bounds, not merely on one passing toy output.
- Security additionally needs the assumptions and aggregate observation/hiding budgets of
  §9 and §12. In particular, `2*n` root-row samples in the test estimator are a model choice,
  not an audit of every ciphertext exposed under a shared secret.
- Production parameter planning, complete production execution, Lean proof completion and
  practical cryptographic security are separate obligations; none is implied by this document
  or by successful graph construction.
