//! The shared, scheme-independent RNS-BGG core.
//!
//! This module intentionally contains only the contracts shared by the stage
//! owners. Public-key preparation, encoding/encryption, and noise evaluation
//! live in their respective modules; this file does not provide a scheme
//! facade or an artifact/material wrapper hierarchy. Member-group companion loops share each
//! expansion across the parent digit sets of all branches using that member.

mod dynamic;
mod encoding;
#[cfg(all(test, feature = "gpu"))]
pub(crate) mod gpu;
mod noise;
mod public_key;
mod public_lut;
mod refresh;
mod rows;
mod setup;
mod workload;

use bigdecimal::BigDecimal;
use mxx_backends::poly::{PolyParams, dcrt::params::DCRTPolyParams};
use mxx_dsl::{Bytes, Family, Mat, Preimage, Ring, SmallMatrix};
use mxx_ir_core::{IntExpr, ring::ConcreteRing};
use num_bigint::{BigInt, BigUint};
use num_traits::{One, ToPrimitive, Zero};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use thiserror::Error;

use crate::{
    decoder::decoding::{DecoderDeclaration, DecoderError},
    program::{
        ExponentLUTProgramLowering, ExponentLutProgramId, InputBinding, InputShape, LutId, RhsId,
        WireId,
    },
    program_gadgets::prf::PrfError,
};

pub use dynamic::{compact_expansion_bound, expand_compact_entry};
pub use encoding::{
    EncodingLowering, REFRESH_TERMS_INPUT, RnsBggEncoding, RnsBggMaskSecret, RnsBggPayloadSecret,
    RnsEncryptBuild, RnsOnlineEvalBuild, decode_output, decode_public_output, decode_refresh,
    refresh_error, root_helper_input_name, root_row_input_name, verify_output,
};
pub(crate) use noise::simulate_decoder_noise;
pub use noise::{
    RefreshSigmaNoise, RnsBggDecoderNoise, RnsBggDynamicNoise, RnsBggMaskSecretComponent,
    RnsBggNoiseBindings, RnsBggNoiseBound, RnsBggNoiseEvaluator, RnsBggNoiseFamily, RnsBggNoiseRhs,
    RnsBggNoiseTrace, RnsBggNoiseValue, RnsBggParameterManifest, RnsBggPlanRequest,
    RnsBggRefreshNoise, RnsNoiseBuild, simulate_refresh_noise,
};
pub use public_key::{PublicKeyLowering, RnsBggPublicKey, RnsPreprocessBuild};
pub use refresh::{
    REFRESH_MATRIX_INPUT, RefreshActions, RefreshChain, RefreshPayload, RefreshRun,
    RefreshSecurity, RefreshSigma, RefreshSigmaRequest, RnsBggNoiseRefresh, RnsBggRefresh,
    SIGMA_ROW_OUTPUT, decode_refresh_residues, decoded_residue_term, parallel_component_sum,
    refresh_combination, refresh_fresh_term, refresh_noise_accepted, residue_term, smudge_term,
    smudge_weight, smudge_weights,
};
pub use rows::{Carrier, Key, PublicRow, Row, block_columns};
pub(crate) use setup::RnsBggPackage;
pub use setup::{
    RnsBggDynamicBinding, RnsBggDynamicDistributions, RnsBggDynamicSetup, RnsBggGaussian,
    covering_automorphism_layout, helper_automorphisms, radix_depths, radix_step,
    switching_automorphisms,
};
pub use workload::RnsBggDerivedWorkload;

/// Name of the graph input carrying the shared 32-byte hash key. A stage
/// graph declares it only where it samples hash-derived public matrices.
pub(crate) const HASH_KEY_INPUT: &str = "rns-bgg/hash-key";

/// Whether `graph` declares a root input named `name`, so a stage binds an
/// optional runtime input only when its graph consumes it.
pub(crate) fn graph_declares_input(graph: &mxx_dsl::BuiltGraph, name: &str) -> bool {
    graph.graph.root_scope().nodes().iter().any(|node| {
        matches!(node.kind(), mxx_ir_core::node::NodeKind::Input { name: input, .. } if input == name)
    })
}

/// A two-polynomial row block.
pub type RnsBggRow = (Mat, Mat);
/// A two-by-two polynomial block matrix.
pub type RnsBggMatrix = ((Mat, Mat), (Mat, Mat));
/// Raw signed gadget digits of a right-action matrix in its decomposition ring.
pub(crate) type RnsBggDigits = ((Preimage, Preimage), (Preimage, Preimage));
/// Bounded digits of a right action, represented in the ring that consumes them.
#[cfg(test)]
pub(crate) type RnsBggDecomposition = ((SmallMatrix, SmallMatrix), (SmallMatrix, SmallMatrix));
fn decoder_commitment_hex(commitment: [u8; 32]) -> String {
    commitment.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// `decoder/<key>/<role>`: the namespace of every artifact of one decoder
/// declaration (`key` its [`DecoderDeclaration::artifact_key`]).
///
/// [`DecoderDeclaration::artifact_key`]: crate::decoder::decoding::DecoderDeclaration::artifact_key
pub(crate) fn decoder_artifact_name(key: &str, role: &str) -> String {
    format!("decoder/{key}/{role}")
}

/// `decoder/<key>/smudge/<role>`: an artifact of the decoder's smudge
/// Program child.
pub(crate) fn decoder_smudge_artifact_name(key: &str, role: &str) -> String {
    decoder_artifact_name(key, &format!("smudge/{role}"))
}

/// The public-key artifact `port` of smudge Program input `wire`.
pub(crate) fn decoder_smudge_input_key_artifact_name(
    key: &str,
    wire: WireId,
    port: usize,
) -> String {
    decoder_smudge_artifact_name(key, &format!("input-key/{wire:?}.{port}"))
}

/// Build the canonical path of the switching ciphertexts of LUT `lut`
/// evaluated at `level` with input layout `layout`, followed by `suffix`.
pub(crate) fn lut_switching_role(
    level: usize,
    lut: LutId,
    layout: crate::program::ExpLayout,
    suffix: &str,
) -> String {
    format!("lut-switching/{level}/{}/{lut:?}/{layout:?}{suffix}", level + 1)
}

/// Number `m^2` of digit-companion encodings of one Dynamic package read at
/// `level` whose two components have `output_columns` columns each: one per
/// digit row and output column.
pub(crate) fn companion_count(
    parameters: &RnsBggParameters,
    level: usize,
    output_columns: usize,
) -> Result<usize, RnsBggError> {
    Ok(4 * parameters.component_columns(level)? * output_columns)
}

/// Number of digit-companion encodings of one Dynamic package read at
/// `level` whose leading `public_rows` digit rows are public (a public top row,
/// see [`automorphism_public_rows`]): one per private digit row and output
/// column.
pub(crate) fn companion_count_without(
    parameters: &RnsBggParameters,
    level: usize,
    output_columns: usize,
    public_rows: usize,
) -> Result<usize, RnsBggError> {
    Ok(companion_count(parameters, level, output_columns)? - 2 * public_rows * output_columns)
}

/// Number `D` of leading digit rows of an automorphism package's switching
/// ciphertext `C_k` that need no companion: its top row `sigma_k(H^0_{k^-1})`
/// is public, so the key absorbs `A_{:,a} Dec(C_k)_{a,:}` for those rows (see
/// [`companion_columns`]). The rows are the digits of the top entry of each
/// stacked column `[top; bottom]`.
pub(crate) fn automorphism_public_rows(
    parameters: &RnsBggParameters,
    level: usize,
) -> Result<usize, RnsBggError> {
    parameters.component_columns(level)
}

/// Number `m D` of digit-companion encodings of one automorphism package read
/// at `level`: one per private digit row (the bottom row of `C_k`, see
/// [`automorphism_public_rows`]) and output column.
pub(crate) fn automorphism_companion_count(
    parameters: &RnsBggParameters,
    level: usize,
    output_columns: usize,
) -> Result<usize, RnsBggError> {
    companion_count_without(
        parameters,
        level,
        output_columns,
        automorphism_public_rows(parameters, level)?,
    )
}

/// Errors raised by the retained RNS-BGG contracts.
#[derive(Debug, Error)]
pub enum RnsBggError {
    #[error("invalid RNS-BGG parameters: {0}")]
    Parameters(&'static str),
    #[error("RNS-BGG budget exceeded: {0}")]
    Budget(&'static str),
    #[error("invalid RNS-BGG artifact or graph binding: {0}")]
    Binding(&'static str),
    #[error("RHS {rhs:?} is consumed at level {expected}, not {actual}")]
    RhsLevelMismatch { rhs: crate::program::RhsId, expected: usize, actual: usize },
    #[error(transparent)]
    Prf(#[from] PrfError),
    #[error(transparent)]
    Decoder(#[from] crate::decoder::decoding::DecoderError),
    #[error("invalid RNS-BGG LUT")]
    Lut,
    #[error("RNS-BGG graph construction failed: {0}")]
    Graph(String),
}

impl From<mxx_dsl::DslError> for RnsBggError {
    fn from(error: mxx_dsl::DslError) -> Self {
        Self::Graph(error.to_string())
    }
}

fn canonical_encoding_sigma(sigma: BigDecimal) -> Result<BigDecimal, RnsBggError> {
    let sigma = sigma.normalized();
    let (_, exponent) = sigma.as_bigint_and_exponent();
    if sigma < BigDecimal::zero() || exponent.unsigned_abs() > u64::from(u32::MAX) {
        return Err(RnsBggError::Parameters("encoding_error_sigma must be nonnegative"));
    }
    Ok(sigma)
}

/// A zero sigma selects noise-free encodings: no error is sampled or added.
fn encoding_error_bound(sigma: &BigDecimal) -> Result<BigUint, RnsBggError> {
    if sigma.is_zero() {
        return Ok(BigUint::zero());
    }
    let bound = std::panic::catch_unwind(|| {
        mxx_backends::sampler::bounds::hard_cutoff_from_sigma_bound(sigma)
    })
    .map_err(|_| RnsBggError::Parameters("encoding_error_sigma is unrepresentable"))?;
    if bound.is_zero() {
        return Err(RnsBggError::Parameters("encoding_error_sigma derives a zero cutoff"));
    }
    Ok(bound)
}

/// When the RHS values of a Program, and every secret-dependent helper, are
/// fixed. One execution of a Program has exactly one mode.
///
/// `Static` binds the RHS plaintexts during preprocessing under a payload
/// secret distinct from the encryption mask, and multiplies by setup-fixed
/// ciphertexts. `Dynamic` finishes preprocessing from public material only,
/// against a [`RnsBggDynamicSetup`] on an equal-basis chain: encryption binds
/// one secret `s = (s_bar, 1)` as both mask and payload, and publishes one
/// package per RHS coordinate and per automorphism of the setup, each a
/// gadget ciphertext `C` with the public encodings `z = s B - d s G + e` of
/// its gadget digits `d`. A private product then has the
/// ciphertext-independent key `T = sum_a B_a U_a`, where `U = Dec(A)` is the
/// gadget decomposition of the state key, and a LUT is a sum of public
/// scalar actions on automorphism-switched encodings (see [`dynamic`]).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub enum RhsMode {
    #[default]
    Static,
    Dynamic,
}

/// How the consumer of a Program uses its outputs. Preprocessing, online
/// evaluation, and noise simulation resolve every output carrier through
/// [`RnsBggParameters::output_carrier`] from the same value, so they agree on
/// its ring, column width, and payload form.
///
/// Normalization is separate from this choice: a coefficient output is always
/// moved once to the level after its LUT (a ModDown by the level's drop, an
/// identity on an equal-basis chain), whatever its use.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub enum RnsOutputUse {
    /// The normalized carrier itself: a private output is the full-gadget
    /// encoding `s (A - v G) + e` with `A` of shape `2 x m`. It is consumed by
    /// a further key-homomorphic computation (for example a predicate
    /// encryption key equation), never decoded directly.
    Gadget,
    /// The normalized carrier followed by the direct-decoding action: a
    /// coefficient output is right-multiplied by `G^-1(k)` (see
    /// [`RnsBggParameters::coefficient_output_scale`]); a Dynamic exponent
    /// output below the terminal level by `G^-1(floor(q/2))`. Terminal
    /// exponent outputs already have that scalar form.
    #[default]
    DirectDecode,
}

/// The payload gadget of a resolved output carrier.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum RnsOutputGadget {
    /// The state gadget of the carrier's level (a private exponent wire).
    State,
    /// The full public gadget of the carrier's level (a public wire, or a
    /// normalized coefficient wire).
    Public,
    /// A scalar column per component: the payload is `scale v s_j`.
    Scalar,
}

/// The resolved carrier of one Program output: its ring level, its columns
/// per component, the payload scale and gadget, the weight of the direct
/// decoding action applied after normalization, and the plaintext modulus a
/// direct decode reads it with. The public-key, encoding, and noise paths
/// derive it from one call, so they cannot choose different actions.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct RnsOutputCarrier {
    /// Ring level of the normalized carrier.
    pub level: usize,
    /// Columns per component.
    pub columns: usize,
    /// Payload scale: the row is `s A - scale v s G + e` for gadget `G`.
    pub scale: BigUint,
    /// Payload gadget.
    pub gadget: RnsOutputGadget,
    /// Weight `w` of the action `G^-1(w)` applied after normalization.
    pub action: Option<BigUint>,
    /// Plaintext modulus of a direct decode, when the carrier is decodable.
    pub plaintext_modulus: Option<u64>,
}

/// Validated modulus-chain and encoding-noise parameters.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct RnsBggParameters {
    levels: Vec<DCRTPolyParams>,
    drops: Vec<BigUint>,
    #[serde(with = "crate::noise_utils::bigdecimal_string")]
    encoding_error_sigma: BigDecimal,
    encoding_error_bound: BigUint,
    operations_per_drop: usize,
    rhs_mode: RhsMode,
    root: Option<std::sync::Arc<RnsBggRoot>>,
    /// Components appended to the tag of every public matrix a Program's preprocessing and
    /// evaluation hash on this chain (see [`Self::with_hash_domain`]).
    #[serde(default, with = "empty_graph_domain")]
    hash_domain: Vec<mxx_dsl::Int>,
}

impl std::fmt::Debug for RnsBggParameters {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RnsBggParameters")
            .field("levels", &self.levels)
            .field("drops", &self.drops)
            .field("encoding_error_sigma", &self.encoding_error_sigma)
            .field("operations_per_drop", &self.operations_per_drop)
            .field("rhs_mode", &self.rhs_mode)
            .field("root", &self.root)
            .field("hash_domain", &self.hash_domain.len())
            .finish()
    }
}

/// The root of a Static chain whose input keys and LUT helper keys, and so the rows of its
/// inputs and helpers, are derived from one root modulus `Q_0` rather than sampled per level.
///
/// A root object is a row or key at `Q_0` in the full public form `G_(Q_0)`. A rooted chain
/// reads it at its level `l` (whose modulus `Q_l` divides `Q_0`) in the form `F'` of that level
/// by the re-targeting `Gamma`:
///
/// `Gamma(c) = ModDown_(Q_0 -> Q_l)(c G_(Q_0)^-1((Q_0 / Q_l) F'))`,
///
/// applied alike to a row and to every block of its key, so the target `T` of
/// `c = s K - T G_(Q_0) + e` is kept and becomes `T F'` (the ModDown is exact on the target).
/// `F'` is the state form `Delta_l G^st_l` of a private input or a helper, or the public
/// gadget `G_(Q_l)` of a public input. The error becomes
/// `(e D - r_c + s_bar r_0 + r_1) / (Q_0 / Q_l)` for the digit matrix `D` and the rounding
/// remainders of the row and of the key blocks (`Rel.modDown`). `Gamma` is the identity when
/// `F'` is `G_(Q_0)` itself.
///
/// Root keys are hash-sampled at `Q_0` under the root hash key (graph input
/// [`RnsBggRoot::hash_key_input_name`]), an input's under its root tag, a helper's under its
/// automorphism, so
/// every chain and every Program reading the same root object derives the key of the same
/// root row. Diamond iO 2 (`mxx-io`) roots every chain of a step at the modulus of its refreshed
/// rows.
///
/// A graph that reads the root objects of several instances under one root hash key (Diamond
/// iO 2 reads every step's objects in one loop) separates them by a hash domain
/// ([`Self::with_domain`]), whose components follow every root tag. An input whose root key is
/// a public function of other root keys is declared with [`Self::with_derived_input`].
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct RnsBggRoot {
    parameters: DCRTPolyParams,
    hash_key: [u8; 32],
    #[serde(default, with = "empty_graph_domain")]
    domain: Vec<mxx_dsl::Int>,
    #[serde(default, with = "empty_derived_roots")]
    derived: BTreeMap<String, DerivedRootKey>,
}

/// The root key of a derived root input: a function of this root, the root hash key handle and
/// the input member.
pub type DerivedRootKey = std::sync::Arc<
    dyn Fn(&RnsBggRoot, Bytes, Option<mxx_dsl::Int>) -> Result<RnsBggMatrix, RnsBggError>
        + Send
        + Sync,
>;

impl std::fmt::Debug for RnsBggRoot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RnsBggRoot")
            .field("parameters", &self.parameters)
            .field("hash_key", &self.hash_key)
            .field("domain", &self.domain.len())
            .field("derived", &self.derived.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl RnsBggRoot {
    pub fn new(parameters: DCRTPolyParams, hash_key: [u8; 32]) -> Self {
        Self { parameters, hash_key, domain: Vec::new(), derived: BTreeMap::new() }
    }

    /// This root with the hash domain `domain`: every root key is hashed under its tag followed
    /// by `domain` (`u64` components, static for loop indices and runtime otherwise, see
    /// [`mxx_dsl::HashTag::push_u64_le`]), so one root hash key serves several instances.
    pub fn with_domain(mut self, domain: Vec<mxx_dsl::Int>) -> Self {
        self.domain = domain;
        self
    }

    /// This root reading input root objects tagged `tag` under the key `key` computes instead
    /// of a hashed one: a public function of other root keys (for example a public monomial
    /// times a hashed key). Every reader of the root, preprocessing and evaluation alike, then
    /// derives the same key subexpression.
    pub fn with_derived_input(mut self, tag: impl Into<String>, key: DerivedRootKey) -> Self {
        self.derived.insert(tag.into(), key);
        self
    }

    /// The root key of input root object `tag` (member `member` of a family): the derived key
    /// of [`Self::with_derived_input`], or the key hashed under [`Self::input_tag`].
    pub fn input_key(
        &self,
        hash_key: Bytes,
        tag: &str,
        member: Option<mxx_dsl::Int>,
    ) -> Result<RnsBggMatrix, RnsBggError> {
        match self.derived.get(tag) {
            Some(derived) => derived(self, hash_key, member),
            None => Ok(self.key(hash_key, Self::input_tag(tag, member))),
        }
    }

    /// The parameters of the root modulus `Q_0`.
    pub fn parameters(&self) -> &DCRTPolyParams {
        &self.parameters
    }

    pub fn hash_key(&self) -> &[u8; 32] {
        &self.hash_key
    }

    /// The ring of `Q_0`.
    pub fn ring(&self) -> Ring {
        Ring::from_crt_moduli(
            self.parameters.to_crt().0.into_iter().map(IntExpr::from).collect(),
            self.parameters.ring_dimension(),
        )
    }

    /// The columns `m_0` of a root row: the digits of `Q_0`.
    pub fn columns(&self) -> usize {
        self.parameters.modulus_digits()
    }

    /// The name of the graph input of the root hash key, distinct per key, so that one graph
    /// may read the keys of several roots (a refresh reads the next root's keys).
    pub fn hash_key_input_name(&self) -> String {
        let digest: [u8; 32] = Sha256::digest(self.hash_key).into();
        let hex = digest[..8].iter().map(|byte| format!("{byte:02x}")).collect::<String>();
        format!("rns-bgg/root-hash-key/{hex}")
    }

    /// The graph input of the root hash key. A stage creates it once in its root scope and
    /// passes the handle wherever a root key is sampled, as it does the stage hash key: a loop
    /// body reads it from the enclosing scope.
    pub fn hash_key_input(&self) -> Bytes {
        self.ring().bytes_input(self.hash_key_input_name(), 32)
    }

    /// The root key of the root object tagged `tag`: four `1 x m_0` blocks hashed at `Q_0` under
    /// the root hash key `hash_key` ([`Self::hash_key_input`]).
    pub fn key(&self, hash_key: Bytes, tag: impl Into<mxx_dsl::HashTag>) -> RnsBggMatrix {
        public_key::matrix_from_hash(&self.ring(), hash_key, self.domain_tag(tag), self.columns())
    }

    /// `tag` followed by this root's hash domain ([`Self::with_domain`]): the tag of any other
    /// public matrix a caller hashes per instance under the root hash key.
    pub fn domain_tag(&self, tag: impl Into<mxx_dsl::HashTag>) -> mxx_dsl::HashTag {
        let mut tag = tag.into();
        push_domain(&mut tag, &self.domain);
        tag
    }

    /// The root row `c_j = s_bar K_(0j) + K_(1j) - T_j G_(Q_0) + e_j` of the target
    /// `T = (T_0, T_1)` (two `1 x 1` polynomials at `Q_0`) under the key `key`, the mask row
    /// `mask = (s_bar, 1)` and the error row `error` (two `1 x m_0` rows), all at `Q_0`: the
    /// form in which a rooted chain reads its input and helper rows (see [`RnsBggRoot`]).
    pub fn encode(
        &self,
        key: &RnsBggMatrix,
        mask: &RnsBggRow,
        target: (Mat, Mat),
        error: RnsBggRow,
    ) -> Result<RnsBggRow, RnsBggError> {
        let gadget =
            self.ring().gadget(1, public_gadget_base(self.parameters.base_bits())?, self.columns());
        Ok((
            mask.0.clone() * key.0.0.clone() + mask.1.clone() * key.1.0.clone() -
                target.0 * gadget.clone() +
                error.0,
            mask.0.clone() * key.0.1.clone() + mask.1.clone() * key.1.1.clone() - target.1 * gadget +
                error.1,
        ))
    }

    /// The root tag of the LUT helper of automorphism `sigma`.
    pub fn helper_tag(sigma: mxx_dsl::Int) -> mxx_dsl::HashTag {
        let mut tag = mxx_dsl::HashTag::from(b"rns-bgg/root-lut-a".to_vec());
        tag.push(sigma);
        tag
    }

    /// The root tag of an input's root object `tag`, or of its member `member`.
    /// Member indices use the same length-prefixed integer encoding in static
    /// and runtime tags, including indices wider than 64 bits.
    pub fn input_tag(tag: &str, member: Option<mxx_dsl::Int>) -> mxx_dsl::HashTag {
        let mut tag = mxx_dsl::HashTag::from(format!("rns-bgg/root-input/{tag}").into_bytes());
        if let Some(member) = member {
            tag.push("member");
            tag.push_integer(member);
        }
        tag
    }
}

/// The form `F'` a rooted chain reads a root object in (see [`RnsBggRoot`]).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RnsBggForm {
    /// The state form `Delta_l G^st_l` of a private input or a LUT helper at level `l`.
    State,
    /// The public gadget `G_(Q_l)` of a public input at level `l`.
    Public,
}

/// Validated source-to-target route for a public operand.
///
/// `source_level` and `target_level` describe the physical rings, while
/// `ratio` is the exact coefficient-modulus quotient used by scaled
/// ModDown.  A ratio of one is a compatible physical no-op; it is not an
/// instruction to insert a synthetic level transition.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct RnsBggPublicAlignment {
    source_level: usize,
    target_level: usize,
    ratio: BigUint,
}

impl RnsBggPublicAlignment {
    pub(crate) fn ratio(&self) -> &BigUint {
        &self.ratio
    }

    pub(crate) fn is_noop(&self) -> bool {
        self.ratio == BigUint::one()
    }
}

impl RnsBggParameters {
    /// Validates the ring chain and computes every modulus-drop scale once.
    pub fn new(
        levels: Vec<DCRTPolyParams>,
        sigma: impl Into<BigDecimal>,
        operations_per_drop: usize,
    ) -> Result<Self, RnsBggError> {
        if levels.is_empty() {
            return Err(RnsBggError::Parameters("empty modulus chain"));
        }
        if operations_per_drop == 0 {
            return Err(RnsBggError::Parameters("operations_per_drop must be positive"));
        }
        let sigma = canonical_encoding_sigma(sigma.into())?;
        let encoding_error_bound = encoding_error_bound(&sigma)?;
        let first = &levels[0];
        if first.dropped_moduli() != 0 {
            return Err(RnsBggError::Parameters("partial modulus bases are not supported"));
        }
        if levels.iter().any(|level| {
            level.ring_dimension() != first.ring_dimension() ||
                level.base_bits() != first.base_bits() ||
                level.dropped_moduli() != 0
        }) {
            return Err(RnsBggError::Parameters("incompatible ring or partial basis"));
        }

        let mut drops = Vec::with_capacity(levels.len());
        for pair in levels.windows(2) {
            if pair[0].modulus() == pair[1].modulus() {
                if !compatible_level_parameters(&pair[0], &pair[1]) {
                    return Err(RnsBggError::Parameters(
                        "equal modulus levels have incompatible ring or gadget parameters",
                    ));
                }
                drops.push(BigUint::from(1u8));
                continue;
            }
            let source = pair[0].to_crt().0;
            let target = pair[1].to_crt().0;
            if target.len() >= source.len() || target.iter().any(|prime| !source.contains(prime)) {
                return Err(RnsBggError::Parameters(
                    "levels must be equal or strictly nested prime bases",
                ));
            }
            let source_modulus = pair[0].modulus();
            let target_modulus = pair[1].modulus();
            let quotient = source_modulus.as_ref() / target_modulus.as_ref();
            if &quotient * target_modulus.as_ref() != *source_modulus.as_ref() {
                return Err(RnsBggError::Parameters("modulus drop is not exact"));
            }
            drops.push(quotient);
        }
        drops.push(BigUint::from(1u8));
        Ok(Self {
            levels,
            drops,
            encoding_error_sigma: sigma,
            encoding_error_bound,
            operations_per_drop,
            rhs_mode: RhsMode::Static,
            root: None,
            hash_domain: Vec::new(),
        })
    }

    /// These parameters with the hash domain `domain`: the tag of every public matrix that a
    /// Program's preprocessing and online evaluation sample from their stage hash key (input
    /// keys, LUT keys, RHS and LUT-switching tops) ends with `domain`
    /// ([`mxx_dsl::HashTag::push_u64_le`] components). One graph that lowers a Program for many
    /// instances in a loop (one hash key, one Program) passes the instance indices here, so
    /// every instance samples its own matrices: loop indices hash statically, runtime integers
    /// as hash arguments of the same bytes. The parameter identity does not depend on it.
    pub fn with_hash_domain(mut self, domain: Vec<mxx_dsl::Int>) -> Self {
        self.hash_domain = domain;
        self
    }

    /// Append the hash domain ([`Self::with_hash_domain`]) to `tag`.
    pub(crate) fn push_hash_domain(&self, tag: &mut mxx_dsl::HashTag) {
        push_domain(tag, &self.hash_domain);
    }

    /// RHS timing mode shared by preprocessing, encryption, online
    /// evaluation, and noise analysis.
    pub fn rhs_mode(&self) -> RhsMode {
        self.rhs_mode
    }

    /// These parameters with RHS timing mode `mode`.
    pub fn with_rhs_mode(mut self, mode: RhsMode) -> Self {
        self.rhs_mode = mode;
        self
    }

    pub fn levels(&self) -> &[DCRTPolyParams] {
        &self.levels
    }

    /// Levels with distinct ordered CRT bases, in chain order. Adjacent
    /// logical levels between drops share one physical ring; an execution
    /// backend registers each physical ring once.
    pub fn distinct_levels(&self) -> Vec<&DCRTPolyParams> {
        let mut levels = Vec::<&DCRTPolyParams>::new();
        for level in &self.levels {
            if !levels.iter().any(|known| known.to_crt().0 == level.to_crt().0) {
                levels.push(level);
            }
        }
        levels
    }

    pub fn level(&self, level: usize) -> Result<&DCRTPolyParams, RnsBggError> {
        self.levels.get(level).ok_or(RnsBggError::Parameters("level outside modulus chain"))
    }

    pub fn scale(&self, level: usize) -> Result<&BigUint, RnsBggError> {
        self.drops.get(level).ok_or(RnsBggError::Parameters("level outside modulus chain"))
    }

    /// Public scale of the message in a level-`level` payload relation.
    /// Below the terminal level it is the level's drop `p_level`, which the
    /// next ModDown removes. The terminal level has no further drop and an
    /// identity state gadget, so its message carries the public scale
    /// `floor(q / 2)`: distinct monomial plaintexts then differ by about
    /// `q / 2` per coefficient and fail the `q / 4` residual decode.
    pub fn message_scale(&self, level: usize) -> Result<BigUint, RnsBggError> {
        if level + 1 == self.levels.len() {
            Ok(self.level(level)?.modulus().as_ref() / 2u8)
        } else {
            self.scale(level).cloned()
        }
    }

    pub fn component_columns(&self, level: usize) -> Result<usize, RnsBggError> {
        self.level(level)?;
        Ok(self.levels.get(level + 1).map_or(1, PolyParams::modulus_digits))
    }

    /// Columns per component of the switching target of a LUT whose switching
    /// ciphertexts live at `next_level`, and so of its raw output carrier.
    ///
    /// An `Exponent` output uses the state gadget of `next_level`, i.e.
    /// `component_columns(next_level)`. A `Coefficient` output uses the full
    /// public gadget of `next_level`, i.e. its `modulus_digits`: its payload
    /// carries no scale that could annihilate the multiples of a smaller
    /// gadget modulus, so the gadget modulus must be the finalized carrier's
    /// own (see `lut_switching_target`).
    pub fn lut_output_columns(
        &self,
        next_level: usize,
        representation: crate::program::LutOutputRepresentation,
    ) -> Result<usize, RnsBggError> {
        match representation {
            crate::program::LutOutputRepresentation::Coefficient => {
                Ok(self.level(next_level)?.modulus_digits())
            }
            crate::program::LutOutputRepresentation::Exponent(_) => {
                self.component_columns(next_level)
            }
        }
    }

    /// The scale and gadget of the switching target of a LUT whose switching
    /// ciphertexts live at `next_level`. An `Exponent` output uses
    /// `message_scale(next_level)` and `state_gadget(next_level)`; a
    /// `Coefficient` output uses scale 1 and `public_gadget(next_level)`, so
    /// that after the source-level action (`Delta_l`) and the one finalizing
    /// ModDown its payload is exactly `v r G_(next_level)`.
    pub(crate) fn lut_switching_target(
        &self,
        next_level: usize,
        representation: crate::program::LutOutputRepresentation,
    ) -> Result<(BigUint, Mat), RnsBggError> {
        match representation {
            crate::program::LutOutputRepresentation::Coefficient => {
                Ok((BigUint::from(1u8), self.public_gadget(next_level)?))
            }
            crate::program::LutOutputRepresentation::Exponent(_) => {
                Ok((self.message_scale(next_level)?, self.state_gadget(next_level)?))
            }
        }
    }

    /// Return the number of key columns for a wire with the supplied
    /// attribute knowledge.  Public attributes use the full gadget at their
    /// current modulus; private payloads use the next-level state gadget.
    /// Keeping this choice in the parameter contract prevents callers from
    /// inferring cryptographic role from a matrix shape.
    pub fn key_component_columns(
        &self,
        level: usize,
        knowledge: crate::program::AttributeKnowledge,
    ) -> Result<usize, RnsBggError> {
        let parameters = self.level(level)?;
        match knowledge {
            crate::program::AttributeKnowledge::PublicPayload => Ok(parameters.modulus_digits()),
            crate::program::AttributeKnowledge::PrivatePayload => self.component_columns(level),
        }
    }

    /// Validate one public source-to-target route.
    ///
    /// The source may be at a strictly larger modulus than the target, or
    /// both levels may describe the same compatible physical ring.  Upward
    /// conversion and unrelated CRT bases are rejected before any graph node
    /// is created.
    pub(crate) fn public_alignment(
        &self,
        source_level: usize,
        target_level: usize,
    ) -> Result<RnsBggPublicAlignment, RnsBggError> {
        let source = self.level(source_level)?;
        let target = self.level(target_level)?;
        if !compatible_level_parameters_except_basis(source, target) {
            return Err(RnsBggError::Parameters("incompatible public alignment levels"));
        }
        let source_modulus = source.modulus();
        let target_modulus = target.modulus();
        if source_modulus == target_modulus {
            if source.to_crt() != target.to_crt() {
                return Err(RnsBggError::Parameters(
                    "equal modulus levels have incompatible CRT bases",
                ));
            }
            return Ok(RnsBggPublicAlignment { source_level, target_level, ratio: BigUint::one() });
        }
        if source_modulus < target_modulus {
            return Err(RnsBggError::Parameters("public alignment cannot increase modulus"));
        }
        let source_basis = source.to_crt().0;
        let target_basis = target.to_crt().0;
        if target_basis.len() >= source_basis.len() ||
            target_basis.iter().any(|prime| !source_basis.contains(prime))
        {
            return Err(RnsBggError::Parameters("public alignment requires a nested CRT drop"));
        }
        let ratio = source_modulus.as_ref() / target_modulus.as_ref();
        if ratio.is_zero() || &ratio * target_modulus.as_ref() != *source_modulus.as_ref() {
            return Err(RnsBggError::Parameters("public alignment modulus ratio is not exact"));
        }
        Ok(RnsBggPublicAlignment { source_level, target_level, ratio })
    }

    /// Select the target level for `MulPublic`.
    ///
    /// The public LHS is aligned to the RHS-owned level when the RHS is
    /// private. For a public RHS, both carriers are aligned to the compatible
    /// lower physical modulus (and the larger logical index when equal).
    /// No upward conversion is accepted in either case.
    pub fn mul_public_target_level(
        &self,
        lhs_level: usize,
        rhs_level: usize,
        rhs_knowledge: crate::program::AttributeKnowledge,
    ) -> Result<usize, RnsBggError> {
        match rhs_knowledge {
            crate::program::AttributeKnowledge::PrivatePayload => {
                self.public_alignment(lhs_level, rhs_level)?;
                Ok(rhs_level)
            }
            crate::program::AttributeKnowledge::PublicPayload => {
                let lhs = self.level(lhs_level)?;
                let rhs = self.level(rhs_level)?;
                let target_level = match lhs.modulus().cmp(&rhs.modulus()) {
                    std::cmp::Ordering::Greater => rhs_level,
                    std::cmp::Ordering::Less => lhs_level,
                    std::cmp::Ordering::Equal => lhs_level.max(rhs_level),
                };
                self.public_alignment(lhs_level, target_level)?;
                self.public_alignment(rhs_level, target_level)?;
                Ok(target_level)
            }
        }
    }

    /// Construct the source-ring public alignment action
    /// `H = Dec_(G_source)(alpha * G_target)`.
    ///
    /// The returned preimage is shared by every component of a public key or
    /// encoding.  Equal compatible physical rings return `None`, which is a
    /// deliberate no-op and does not create a graph node.
    pub(crate) fn public_alignment_action(
        &self,
        source_level: usize,
        target_level: usize,
    ) -> Result<Option<Preimage>, RnsBggError> {
        let alignment = self.public_alignment(source_level, target_level)?;
        if alignment.is_noop() {
            return Ok(None);
        }
        let source = self.level(source_level)?;
        let target_gadget =
            self.public_gadget(target_level)?.centered_rebase(&self.ring(source_level)?);
        let alpha = self.scalar(source_level, BigInt::from(alignment.ratio().clone()))?;
        let scaled_target_gadget = alpha * target_gadget;
        let base = 1u64
            .checked_shl(source.base_bits())
            .ok_or(RnsBggError::Parameters("alignment decomposition base overflow"))?;
        Ok(Some(scaled_target_gadget.decompose(base, source.modulus_digits())))
    }

    pub fn encoding_error_sigma(&self) -> &BigDecimal {
        &self.encoding_error_sigma
    }

    pub fn encoding_error_bound(&self) -> &BigUint {
        &self.encoding_error_bound
    }

    /// The default sampling contract of fresh encoding errors: the encoding
    /// sigma with its cutoff. Static stages sample every encoding role under
    /// it; Dynamic stages sample under their setup's contracts.
    pub fn encoding_contract(&self) -> RnsBggGaussian {
        RnsBggGaussian::new(self.encoding_error_sigma.clone(), self.encoding_error_bound.clone())
            .expect("validated encoding sigma and cutoff")
    }

    pub fn operations_per_drop(&self) -> usize {
        self.operations_per_drop
    }

    pub fn ring(&self, level: usize) -> Result<Ring, RnsBggError> {
        let parameters = self.level(level)?;
        Ok(Ring::from_crt_moduli(
            parameters.to_crt().0.into_iter().map(IntExpr::from).collect(),
            parameters.ring_dimension(),
        ))
    }

    pub fn scalar(&self, level: usize, value: impl Into<BigInt>) -> Result<Mat, RnsBggError> {
        Ok(self.ring(level)?.polynomial([value.into().into()]))
    }

    /// Stable identity of the validated parameter contract.
    pub(crate) fn parameter_identity(&self) -> [u8; 32] {
        let mut digest = Sha256::new();
        digest.update(b"mxx-rns-bgg-parameters/v1");
        digest.update(self.encoding_error_sigma.normalized().to_string().as_bytes());
        digest.update(self.encoding_error_bound.to_bytes_be());
        digest.update((self.operations_per_drop as u64).to_le_bytes());
        for level in &self.levels {
            digest.update(level.ring_dimension().to_le_bytes());
            digest.update((level.base_bits() as u64).to_le_bytes());
            digest.update(level.modulus().to_bytes_be());
            for prime in level.to_crt().0 {
                digest.update(prime.to_le_bytes());
            }
        }
        for drop in &self.drops {
            digest.update(drop.to_bytes_be());
        }
        if self.rhs_mode == RhsMode::Dynamic {
            digest.update(b"dynamic-rhs");
        }
        if let Some(root) = &self.root {
            digest.update(b"root");
            digest.update(root.parameters.modulus().to_bytes_be());
            digest.update(root.hash_key);
        }
        digest.finalize().into()
    }

    /// Check that every level has the same ordered CRT basis and gadget and
    /// that the chain has at least two levels. On such a chain every drop is
    /// one, every ModDown is an identity with no rounding, and every level
    /// below the terminal one has the full gadget of its successor as its
    /// state gadget and message scale one. Dynamic evaluation requires it:
    /// a package is read at any logical level, so every level must be its
    /// physical ring.
    pub fn validate_equal_basis(&self) -> Result<(), RnsBggError> {
        let first = &self.levels[0];
        if self.levels.len() < 2 ||
            self.levels.iter().any(|level| !compatible_level_parameters(first, level))
        {
            return Err(RnsBggError::Parameters(
                "Dynamic evaluation needs an equal-basis chain with a gadget successor",
            ));
        }
        Ok(())
    }

    /// Check one Dynamic evaluation at `level`: Dynamic parameters on an
    /// equal-basis chain, with a gadget successor after `level`. A route with
    /// a real modulus drop is rejected; there is no fallback.
    pub(crate) fn dynamic_route(&self, level: usize) -> Result<(), RnsBggError> {
        if self.rhs_mode != RhsMode::Dynamic {
            return Err(RnsBggError::Parameters("a Dynamic route needs Dynamic parameters"));
        }
        self.validate_equal_basis()?;
        if level + 1 >= self.levels.len() {
            return Err(RnsBggError::Parameters("a Dynamic evaluation level needs a successor"));
        }
        Ok(())
    }

    /// These Static parameters rooted at `root` (see [`RnsBggRoot`]): every level's CRT basis
    /// must be a sub-basis of the root's, with its ring dimension and gadget base.
    pub fn with_root(mut self, root: RnsBggRoot) -> Result<Self, RnsBggError> {
        let primes = root.parameters.to_crt().0;
        if self.rhs_mode != RhsMode::Static ||
            self.levels.iter().any(|level| {
                level.ring_dimension() != root.parameters.ring_dimension() ||
                    level.base_bits() != root.parameters.base_bits() ||
                    level.to_crt().0.iter().any(|prime| !primes.contains(prime))
            })
        {
            return Err(RnsBggError::Parameters("a rooted chain must divide its root modulus"));
        }
        self.root = Some(std::sync::Arc::new(root));
        Ok(self)
    }

    /// The root of these parameters, if they are rooted.
    pub fn root(&self) -> Option<&RnsBggRoot> {
        self.root.as_deref()
    }

    fn rooted(&self) -> Result<&RnsBggRoot, RnsBggError> {
        self.root().ok_or(RnsBggError::Parameters("the chain has no root"))
    }

    /// The form `F'` of `form` at `level`, in that level's ring.
    pub fn form(&self, level: usize, form: RnsBggForm) -> Result<Mat, RnsBggError> {
        Ok(match form {
            RnsBggForm::State => {
                self.scalar(level, self.message_scale(level)?)? * self.state_gadget(level)?
            }
            RnsBggForm::Public => self.public_gadget(level)?,
        })
    }

    /// The digit matrix `D = G_(Q_0)^-1((Q_0 / Q_l) F')` of re-targeting a root object to `form`
    /// at `level` (see [`RnsBggRoot`]), `None` when `F'` is `G_(Q_0)` itself.
    fn root_action(&self, level: usize, form: RnsBggForm) -> Result<Option<Preimage>, RnsBggError> {
        let root = self.rooted()?;
        let target = self.level(level)?;
        let full = target.to_crt() == root.parameters.to_crt();
        let identity = full &&
            match form {
                RnsBggForm::Public => true,
                // The state gadget of `level` is the public gadget of `level + 1`.
                RnsBggForm::State => self
                    .levels
                    .get(level + 1)
                    .is_some_and(|next| next.to_crt() == root.parameters.to_crt()),
            };
        if identity {
            return Ok(None);
        }
        let ratio = root.parameters.modulus().as_ref() / target.modulus().as_ref();
        let ring = root.ring();
        let lifted = self.form(level, form)?.centered_rebase(&ring) *
            ring.polynomial([IntExpr::from(BigInt::from(ratio))]);
        let base = public_gadget_base(root.parameters.base_bits())?;
        Ok(Some(lifted.decompose(base, root.columns())))
    }

    /// `Gamma` of the root row `row` (two `1 x m_0` rows at `Q_0`) to `form` at `level`.
    pub fn retarget_row(
        &self,
        level: usize,
        form: RnsBggForm,
        row: RnsBggRow,
    ) -> Result<RnsBggRow, RnsBggError> {
        let Some(action) = self.root_action(level, form)? else { return Ok(row) };
        let acted = (row.0.mul_small_rhs(action.clone()), row.1.mul_small_rhs(action));
        if self.level(level)?.modulus() == self.rooted()?.parameters.modulus() {
            return Ok(acted);
        }
        checked_mod_down_encoding(acted, &self.ring(level)?)
    }

    /// `Gamma` of the root key `matrix` (four `1 x m_0` blocks at `Q_0`) to `form` at `level`.
    pub fn retarget_matrix(
        &self,
        level: usize,
        form: RnsBggForm,
        matrix: RnsBggMatrix,
    ) -> Result<RnsBggMatrix, RnsBggError> {
        let Some(action) = self.root_action(level, form)? else { return Ok(matrix) };
        let acted = (
            (matrix.0.0.mul_small_rhs(action.clone()), matrix.0.1.mul_small_rhs(action.clone())),
            (matrix.1.0.mul_small_rhs(action.clone()), matrix.1.1.mul_small_rhs(action)),
        );
        if self.level(level)?.modulus() == self.rooted()?.parameters.modulus() {
            return Ok(acted);
        }
        checked_mod_down_public(acted, &self.ring(level)?)
    }

    /// The key at `level` in `form` of the root object tagged `tag`, under the root hash key
    /// `hash_key` ([`RnsBggRoot::hash_key_input`]).
    pub fn root_key(
        &self,
        hash_key: Bytes,
        tag: impl Into<mxx_dsl::HashTag>,
        level: usize,
        form: RnsBggForm,
    ) -> Result<RnsBggMatrix, RnsBggError> {
        self.retarget_matrix(level, form, self.rooted()?.key(hash_key, tag))
    }

    /// The root hash key input of a rooted chain ([`RnsBggRoot::hash_key_input`]), `None`
    /// otherwise: a stage creates it in its root scope.
    pub(crate) fn root_hash_key_input(&self) -> Option<Bytes> {
        self.root().map(RnsBggRoot::hash_key_input)
    }

    pub(crate) fn state_gadget(&self, level: usize) -> Result<Mat, RnsBggError> {
        self.level(level)?;
        match self.levels.get(level + 1) {
            Some(low) => {
                let base = 1u64
                    .checked_shl(low.base_bits())
                    .ok_or(RnsBggError::Parameters("state gadget base overflow"))?;
                Ok(self
                    .ring(level + 1)?
                    .gadget(1, base, low.modulus_digits())
                    .centered_rebase(&self.ring(level)?))
            }
            None => Ok(self.ring(level)?.identity(1)),
        }
    }

    /// The full public gadget row `g` of `level`: the RNS gadget of its CRT
    /// basis with its base and digit count, `1 x modulus_digits`.
    pub fn public_gadget(&self, level: usize) -> Result<Mat, RnsBggError> {
        let parameters = self.level(level)?;
        let base = public_gadget_base(parameters.base_bits())?;
        Ok(self.ring(level)?.gadget(1, base, parameters.modulus_digits()))
    }

    /// `G^-1(weight)`: the gadget decomposition of the `1 x 1` `weight` (in
    /// the ring of `gadget_level`) under that level's full gadget, rebased to
    /// `ring_level`.
    ///
    /// Right-multiplying a carrier whose payload is `v G` by it selects
    /// `v weight`: per tower it selects the base digits of
    /// `weight mod q_t`, and `G G^-1(weight) = weight` modulo the gadget
    /// modulus. Its digits are bounded by the gadget base, so its noise gain
    /// [`Self::gadget_inverse_l1`] does not grow with `weight`. `weight` is a
    /// graph value, so a loop body may select it per member.
    pub(crate) fn gadget_inverse(
        &self,
        gadget_level: usize,
        ring_level: usize,
        weight: Mat,
    ) -> Result<SmallMatrix, RnsBggError> {
        let parameters = self.level(gadget_level)?;
        let base = public_gadget_base(parameters.base_bits())?;
        Ok(weight
            .decompose(base, parameters.modulus_digits())
            .centered_rebase(&self.ring(ring_level)?))
    }

    /// The largest `l1` norm of [`Self::gadget_inverse`] over `weights`: the
    /// balanced digits of each weight, as the runtime decomposes it (see
    /// [`Self::gadget_inverse_norms`]).
    pub(crate) fn gadget_inverse_l1(
        &self,
        gadget_level: usize,
        weights: &[BigUint],
    ) -> Result<BigUint, RnsBggError> {
        weights.iter().try_fold(BigUint::zero(), |largest, weight| {
            let (l1, _) = self.gadget_inverse_norms(gadget_level, weight)?;
            Ok(largest.max(l1))
        })
    }

    /// The decryption modulus `t = 2 (W + 1)` of a coefficient output with
    /// payload bound `W` (see
    /// [`crate::program::ExponentLutProgram::wire_coefficient_bound`]), so
    /// that its payload lies in `(-t/2, t/2)`.
    pub fn coefficient_decoding_modulus(bound: u64) -> Result<u64, RnsBggError> {
        bound
            .checked_add(1)
            .and_then(|bound| bound.checked_mul(2))
            .ok_or(RnsBggError::Parameters("coefficient decoding modulus overflow"))
    }

    /// The scale `k` of a coefficient output finalized at `level` and
    /// decrypted modulo `t`, and the loss `r = q - t k`.
    ///
    /// `k = floor(floor(q/t) / 2^b) 2^b` for the largest `b >= 0` with
    /// `t 2^b <= q/(32 t)` (`b = 0` if there is none), so `0 <= r < t 2^b`:
    /// clearing the low bits of `k` keeps the balanced digits of `G^-1(k)`
    /// small while the decoding loss `r W / t` stays below `q/(64 t)`.
    pub fn coefficient_output_scale(
        &self,
        level: usize,
        t: u64,
    ) -> Result<(BigUint, BigUint), RnsBggError> {
        if t < 2 {
            return Err(RnsBggError::Parameters("coefficient decoding modulus below two"));
        }
        let q: BigUint = self.level(level)?.modulus().as_ref().clone();
        let t = BigUint::from(t);
        let limit = &q / (&t * &t * 32u8);
        let low_bits = if limit.is_zero() { 0 } else { limit.bits() - 1 };
        let k = ((&q / &t) >> low_bits) << low_bits;
        if k.is_zero() {
            return Err(RnsBggError::Parameters(
                "coefficient output modulus below its decoding modulus",
            ));
        }
        let loss = &q - &t * &k;
        Ok((k, loss))
    }

    /// The decryption of the coefficient output `wire` of `program`, finalized
    /// at `level`: its decryption modulus `t` (from the payload bound), its
    /// scale `k` and the loss `r = q - t k` (see
    /// [`Self::coefficient_output_scale`]).
    pub(crate) fn coefficient_output_decoding(
        &self,
        program: &crate::program::ExponentLutProgram,
        wire: WireId,
        level: usize,
    ) -> Result<(u64, BigUint, BigUint), RnsBggError> {
        let bound = program
            .wire_coefficient_bound(wire)
            .map_err(|_| RnsBggError::Binding("coefficient output metadata"))?
            .ok_or(RnsBggError::Binding("not a coefficient output"))?;
        let t = Self::coefficient_decoding_modulus(bound)?;
        let (k, loss) = self.coefficient_output_scale(level, t)?;
        Ok((t, k, loss))
    }

    /// The direct-decoding action `G^-1(w)` of an output carrier normalized at
    /// `level` with weight `w`: right-multiplying a carrier whose payload is
    /// `v G` gives the payload `w v` against the identity gadget.
    pub(crate) fn output_action(
        &self,
        level: usize,
        w: &BigUint,
    ) -> Result<SmallMatrix, RnsBggError> {
        self.gadget_inverse(
            level,
            level,
            self.ring(level)?.polynomial([IntExpr::constant(w.clone())]),
        )
    }

    /// The carrier of output `wire` of `program`, whose lowered value is at
    /// logical level `level`, under `output_use`.
    ///
    /// A coefficient output is normalized once to `level + 1`: its payload is
    /// then `v s G` against the full public gadget there. `DirectDecode`
    /// applies `G^-1(k)` (a scalar column with payload `k v s_j`, decoded
    /// modulo `t`); `Gadget` keeps the full gadget. An exponent output is not
    /// moved. A terminal exponent output already has the scalar form `floor(q
    /// / 2) v s_j` and has no gadget successor, so `Gadget` rejects it. A
    /// Dynamic exponent output below the terminal level has scale one on an
    /// equal-basis chain; `DirectDecode` applies `G^-1(floor(q / 2))` to it.
    /// A Static exponent output below the terminal level keeps its scaled
    /// state-gadget form, which is not directly decodable. Public outputs
    /// other than coefficient outputs keep their form.
    pub fn output_carrier(
        &self,
        program: &crate::program::ExponentLutProgram,
        wire: WireId,
        level: usize,
        output_use: RnsOutputUse,
    ) -> Result<RnsOutputCarrier, RnsBggError> {
        let metadata = |_| RnsBggError::Binding("output wire metadata");
        if let Some(bound) = program.wire_coefficient_bound(wire).map_err(metadata)? {
            let normalized =
                level.checked_add(1).ok_or(RnsBggError::Parameters("output level overflow"))?;
            let parameters = self.level(normalized)?;
            return Ok(match output_use {
                RnsOutputUse::Gadget => RnsOutputCarrier {
                    level: normalized,
                    columns: parameters.modulus_digits(),
                    scale: BigUint::one(),
                    gadget: RnsOutputGadget::Public,
                    action: None,
                    plaintext_modulus: None,
                },
                RnsOutputUse::DirectDecode => {
                    let t = Self::coefficient_decoding_modulus(bound)?;
                    let (k, _) = self.coefficient_output_scale(normalized, t)?;
                    RnsOutputCarrier {
                        level: normalized,
                        columns: 1,
                        scale: k.clone(),
                        gadget: RnsOutputGadget::Scalar,
                        action: Some(k),
                        plaintext_modulus: Some(t),
                    }
                }
            });
        }
        if program.wire_knowledge(wire).map_err(metadata)? ==
            crate::program::AttributeKnowledge::PublicPayload
        {
            return Ok(RnsOutputCarrier {
                level,
                columns: self.level(level)?.modulus_digits(),
                scale: BigUint::one(),
                gadget: RnsOutputGadget::Public,
                action: None,
                plaintext_modulus: None,
            });
        }
        let terminal = level + 1 == self.levels.len();
        let state = RnsOutputCarrier {
            level,
            columns: self.component_columns(level)?,
            scale: self.message_scale(level)?,
            gadget: if terminal { RnsOutputGadget::Scalar } else { RnsOutputGadget::State },
            action: None,
            plaintext_modulus: terminal.then_some(2),
        };
        match (output_use, terminal) {
            (RnsOutputUse::Gadget, true) => {
                Err(RnsBggError::Parameters("a gadget output needs a gadget successor level"))
            }
            (RnsOutputUse::DirectDecode, false)
                if self.rhs_mode == RhsMode::Dynamic && self.scale(level)?.is_one() =>
            {
                let half = self.level(level)?.modulus().as_ref() / 2u8;
                Ok(RnsOutputCarrier {
                    level,
                    columns: 1,
                    scale: half.clone(),
                    gadget: RnsOutputGadget::Scalar,
                    action: Some(half),
                    plaintext_modulus: Some(2),
                })
            }
            _ => Ok(state),
        }
    }

    /// The gadget row of `carrier`'s payload in its ring: the state or public
    /// gadget of its level, or `1` for a scalar column.
    pub(crate) fn output_gadget(&self, carrier: &RnsOutputCarrier) -> Result<Mat, RnsBggError> {
        match carrier.gadget {
            RnsOutputGadget::State => self.state_gadget(carrier.level),
            RnsOutputGadget::Public => self.public_gadget(carrier.level),
            RnsOutputGadget::Scalar => Ok(self.ring(carrier.level)?.identity(1)),
        }
    }

    /// The `l1` norm and the squared `l2` norm of `G^-1(k)` at `level`, the
    /// finalization action of a coefficient output: per tower, the balanced
    /// base-`B` digits of the centered residue of `k`, exactly as the runtime
    /// decomposition computes them. The level's gadget must be exact (no
    /// dropped moduli), so that `G G^-1(k) = k`.
    pub fn gadget_inverse_norms(
        &self,
        level: usize,
        k: &BigUint,
    ) -> Result<(BigUint, BigUint), RnsBggError> {
        let parameters = self.level(level)?;
        if parameters.dropped_moduli() != 0 {
            return Err(RnsBggError::Parameters("a coefficient output needs an exact gadget"));
        }
        let (moduli, _, _) = parameters.to_crt();
        let digits = parameters.modulus_digits() / moduli.len();
        let base = 1i128 << parameters.base_bits();
        let (mut l1, mut l2_squared) = (BigUint::zero(), BigUint::zero());
        for modulus in moduli {
            let residue = (k % modulus).to_u64().expect("a residue fits its tower");
            let mut value = if 2 * u128::from(residue) > u128::from(modulus) {
                i128::from(residue) - i128::from(modulus)
            } else {
                i128::from(residue)
            };
            for _ in 0..digits {
                let (quotient, remainder) = (value.div_euclid(base), value.rem_euclid(base));
                let (digit, next) = if remainder < base / 2 {
                    (remainder, quotient)
                } else if remainder > base / 2 || quotient % 2 != 0 {
                    (remainder - base, quotient + 1)
                } else {
                    (remainder, quotient)
                };
                l1 += digit.unsigned_abs();
                l2_squared += digit.unsigned_abs() * digit.unsigned_abs();
                value = next;
            }
        }
        Ok((l1, l2_squared))
    }

    /// The unmask trapdoor of a decoder at `level`: its gadget base
    /// and digit count are the level's own, and the preimage coefficient
    /// bound is the sampler's default cutoff for trapdoor sigma `sigma`.
    pub fn unmask_gadget(
        &self,
        level: usize,
        sigma: f64,
    ) -> Result<(u64, usize, BigUint), RnsBggError> {
        let parameters = self.level(level)?;
        let base = public_gadget_base(parameters.base_bits())?;
        let digits = parameters.modulus_digits();
        let bound = mxx_backends::sampler::bounds::default_preimage_cutoff(
            parameters.ring_dimension(),
            crate::decoder::unmask::UNMASK_ROWS,
            digits,
            u32::try_from(base).map_err(|_| RnsBggError::Parameters("unmask gadget base"))?,
            sigma,
            mxx_ir_core::types::TrapdoorInstantiation::Computational,
        )
        .ok_or(RnsBggError::Parameters("invalid unmask trapdoor sigma"))?;
        Ok((base, digits, bound))
    }

    /// The level of the source output of `declaration` in `source_program`.
    pub(crate) fn decoder_source_level(
        declaration: &DecoderDeclaration,
        source_program: &crate::program::ExponentLutProgram,
    ) -> Result<usize, RnsBggError> {
        if source_program.id() != declaration.source_program() {
            return Err(RnsBggError::Decoder(DecoderError::TargetMismatch));
        }
        RnsBggDerivedWorkload::from_program(source_program)?.level(declaration.source_output())
    }

    /// The plaintext modulus `p` of `declaration`'s decoder of
    /// `source_program`, its CRT primes, and the decoding spacing
    /// `Delta = q_L / p` at the source level `L`.
    ///
    /// A Static decoder has no explicit modulus: `p = q_(L+1)`, the strict
    /// drop after the source, and `Delta` is that drop. A Dynamic chain keeps
    /// one modulus `q`, so its declaration names `p` explicitly
    /// ([`DecoderDeclaration::with_plaintext_modulus`]): an odd proper CRT
    /// divisor of `q`, the product of a nonempty strict subset of its primes.
    pub fn decoder_plaintext(
        &self,
        declaration: &DecoderDeclaration,
        source_program: &crate::program::ExponentLutProgram,
    ) -> Result<(BigUint, Vec<u64>, BigUint), RnsBggError> {
        let relation = || RnsBggError::Decoder(DecoderError::InvalidModulusRelation);
        let level = Self::decoder_source_level(declaration, source_program)?;
        let decoding = self.level(level)?;
        let q: BigUint = decoding.modulus().as_ref().clone();
        let (p, primes) = match (self.rhs_mode, declaration.plaintext_modulus()) {
            (RhsMode::Static, None) => {
                let plaintext = self.level(level + 1).map_err(|_| relation())?;
                (plaintext.modulus().as_ref().clone(), plaintext.to_crt().0)
            }
            (RhsMode::Dynamic, Some(p)) => {
                let primes = decoding
                    .to_crt()
                    .0
                    .into_iter()
                    .filter(|prime| (p % prime).is_zero())
                    .collect::<Vec<_>>();
                let product: BigUint = primes.iter().copied().map(BigUint::from).product();
                if &product != p || primes.is_empty() || p == &q {
                    return Err(relation());
                }
                (p.clone(), primes)
            }
            _ => return Err(relation()),
        };
        if p.is_zero() || !(&q % &p).is_zero() || p == q {
            return Err(relation());
        }
        let spacing = &q / &p;
        Ok((p, primes, spacing))
    }

    /// The ring `R_p` of the decoded plaintext.
    pub(crate) fn decoder_plaintext_ring(
        &self,
        declaration: &DecoderDeclaration,
        source_program: &crate::program::ExponentLutProgram,
    ) -> Result<Ring, RnsBggError> {
        let (_, primes, _) = self.decoder_plaintext(declaration, source_program)?;
        let dimension = self.level(0)?.ring_dimension();
        Ok(Ring::from_crt_moduli(primes.into_iter().map(IntExpr::from).collect(), dimension))
    }

    /// The source selection of `declaration`'s decoder: the action
    /// `Dec_g(w)`, in the source ring, on component 1 of the source output,
    /// and its gadget level and weight. A Static source at level `L` carries
    /// `p_L mu s G_(L+1)`, and `Dec_(g_(L+1))(1)` selects `Delta mu` with
    /// `Delta = p_L`. A Dynamic source carries `mu s G` against the full
    /// gadget of `q`, and `Dec_g(Delta)` selects `Delta mu`.
    pub(crate) fn decoder_selection(
        &self,
        declaration: &DecoderDeclaration,
        source_program: &crate::program::ExponentLutProgram,
    ) -> Result<(SmallMatrix, usize, BigUint), RnsBggError> {
        let level = Self::decoder_source_level(declaration, source_program)?;
        let (gadget_level, weight) = match self.rhs_mode {
            RhsMode::Static => (level + 1, BigUint::one()),
            RhsMode::Dynamic => {
                self.dynamic_route(level)?;
                (level, self.decoder_plaintext(declaration, source_program)?.2)
            }
        };
        let action = self.gadget_inverse(
            gadget_level,
            level,
            self.ring(gadget_level)?.polynomial([IntExpr::constant(weight.clone())]),
        )?;
        Ok((action, gadget_level, weight))
    }

    /// The level `s` of the final smudge LUT input of `declaration`: its
    /// smudge chain has `s + 2` levels, the last being the decoding level.
    pub fn decoder_smudge_level(declaration: &DecoderDeclaration) -> Result<usize, RnsBggError> {
        RnsBggDerivedWorkload::from_program(declaration.smudge().program())?
            .level(declaration.smudge().output())
    }

    /// The smudge chain of `declaration`'s decoder of `source_program`: `s + 2`
    /// levels `j` whose moduli are the first `depth(L) + primes_per_drop *
    /// ceil((s + 1 - j) / operations_per_drop)` primes of `pool`, where
    /// `depth(L)` is the CRT depth of the decoding level `L` and `pool` lists
    /// the primes of `q_L` first. The last level is `q_L` itself and the step
    /// into it is always a drop, so every smudge LUT, including the final
    /// coefficient LUT, divides its noise at a cadence boundary.
    pub fn decoder_smudge_parameters(
        &self,
        declaration: &DecoderDeclaration,
        source_program: &crate::program::ExponentLutProgram,
        pool: &DCRTPolyParams,
        primes_per_drop: usize,
    ) -> Result<Self, RnsBggError> {
        let level = Self::decoder_source_level(declaration, source_program)?;
        let smudge_level = Self::decoder_smudge_level(declaration)?;
        if self.rhs_mode == RhsMode::Dynamic {
            // The smudge is evaluated at the source modulus itself, with a
            // gadget successor after its normalized members.
            let smudge = Self::new(
                vec![self.level(level)?.clone(); smudge_level + 3],
                self.encoding_error_sigma.clone(),
                self.operations_per_drop,
            )?
            .with_rhs_mode(RhsMode::Dynamic);
            self.validate_decoder_smudge_parameters(&smudge, declaration, source_program)?;
            return Ok(smudge);
        }
        let smudge = self.child_chain(level, smudge_level, pool, primes_per_drop)?;
        self.validate_decoder_smudge_parameters(&smudge, declaration, source_program)?;
        Ok(smudge)
    }

    /// The chain of a child Program evaluated down to the decoding level
    /// `level`, whose last LUT input level is `child_level`: `child_level + 2`
    /// levels `j` whose moduli are the primes of level `level` and the first
    /// `primes_per_drop * ceil((child_level + 1 - j) / operations_per_drop)`
    /// other primes of `pool`, in `pool`'s tower order. The last level is
    /// level `level` itself, entered by a drop.
    pub(crate) fn child_chain(
        &self,
        level: usize,
        child_level: usize,
        pool: &DCRTPolyParams,
        primes_per_drop: usize,
    ) -> Result<Self, RnsBggError> {
        let decoding_primes = self.level(level)?.to_crt().0;
        let primes = pool.to_crt().0;
        if primes_per_drop == 0 || !decoding_primes.iter().all(|prime| primes.contains(prime)) {
            return Err(RnsBggError::Decoder(DecoderError::InvalidModulusRelation));
        }
        let extra = primes
            .iter()
            .copied()
            .filter(|prime| !decoding_primes.contains(prime))
            .collect::<Vec<_>>();
        let levels = (0..child_level + 2)
            .map(|j| {
                let drops = (child_level + 1 - j).div_ceil(self.operations_per_drop);
                let modulus = extra
                    .get(..drops * primes_per_drop)
                    .ok_or(RnsBggError::Decoder(DecoderError::InvalidModulusRelation))?
                    .iter()
                    .chain(&decoding_primes)
                    .copied()
                    .map(BigUint::from)
                    .product();
                pool.select_modulus(&modulus)
                    .ok_or(RnsBggError::Decoder(DecoderError::InvalidModulusRelation))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self::new(levels, self.encoding_error_sigma.clone(), self.operations_per_drop)?
            .with_rhs_mode(self.rhs_mode))
    }

    /// Check that `child` is a child chain (see [`Self::child_chain`]) of
    /// `child_level + 2` levels ending at level `level` of these parameters:
    /// non-increasing moduli, each a CRT sub-basis of the one before, a strict
    /// drop into the last level, which has level `level`'s CRT basis, and the
    /// same noise and RHS settings.
    pub(crate) fn validate_child_chain(
        &self,
        child: &Self,
        level: usize,
        child_level: usize,
    ) -> Result<(), RnsBggError> {
        let relation = RnsBggError::Decoder(DecoderError::InvalidModulusRelation);
        let decoding = self.level(level)?;
        let levels = child.levels();
        let depth = |params: &DCRTPolyParams| params.to_crt().0.len();
        if levels.len() != child_level + 2 ||
            !compatible_level_parameters(&levels[child_level + 1], decoding) ||
            depth(&levels[child_level]) <= depth(decoding) ||
            child.encoding_error_sigma != self.encoding_error_sigma ||
            child.rhs_mode != self.rhs_mode
        {
            return Err(relation);
        }
        for pair in levels.windows(2) {
            if !compatible_level_parameters_except_basis(&pair[0], &pair[1]) ||
                !pair[1].to_crt().0.iter().all(|prime| pair[0].to_crt().0.contains(prime))
            {
                return Err(relation);
            }
        }
        Ok(())
    }

    /// Check that `smudge` is a smudge chain of `declaration`'s decoder of
    /// `source_program` at these parameters, and that the decoder has a
    /// valid plaintext modulus (see [`Self::decoder_plaintext`]). A Static
    /// chain has `s + 2` levels of non-increasing moduli, each a CRT
    /// sub-basis of the one before, with a strict drop into the last level,
    /// which is the decoding level `L` with its CRT basis. A Dynamic chain has
    /// `s + 3` levels, every one the decoding level's basis. Source and smudge
    /// share the encoding sigma and RHS mode, and the declaration must smudge
    /// every coefficient of the decoding ring.
    pub(crate) fn validate_decoder_smudge_parameters(
        &self,
        smudge: &Self,
        declaration: &DecoderDeclaration,
        source_program: &crate::program::ExponentLutProgram,
    ) -> Result<(), RnsBggError> {
        let relation = RnsBggError::Decoder(DecoderError::InvalidModulusRelation);
        let level = Self::decoder_source_level(declaration, source_program)?;
        let decoding = self.level(level)?;
        self.decoder_plaintext(declaration, source_program)?;
        // Every coefficient of the decoded row carries noise, so every
        // coefficient is smudged.
        if declaration.coefficients() != decoding.ring_dimension() as usize {
            return Err(RnsBggError::Decoder(DecoderError::InvalidSmudgeProgram));
        }
        if self.rhs_mode == RhsMode::Dynamic {
            let smudge_level = Self::decoder_smudge_level(declaration)?;
            if smudge.encoding_error_sigma != self.encoding_error_sigma ||
                smudge.rhs_mode != self.rhs_mode ||
                smudge.levels.len() != smudge_level + 3 ||
                smudge.levels.iter().any(|level| !compatible_level_parameters(level, decoding))
            {
                return Err(relation);
            }
            return Ok(());
        }
        let plaintext = self
            .level(level + 1)
            .map_err(|_| RnsBggError::Decoder(DecoderError::InvalidModulusRelation))?;
        if plaintext.modulus() == decoding.modulus() {
            return Err(relation);
        }
        self.validate_child_chain(smudge, level, Self::decoder_smudge_level(declaration)?)
    }

    /// `2^-1 w mod q_level` for every weight numerator `w`: `q_level` is a
    /// product of odd primes, so 2 is invertible.
    pub(crate) fn halved_weights(
        &self,
        level: usize,
        numerators: &[BigUint],
    ) -> Result<Vec<BigUint>, RnsBggError> {
        let modulus: BigUint = self.level(level)?.modulus().as_ref().clone();
        let half = (&modulus + 1u8) / 2u8;
        Ok(numerators.iter().map(|numerator| numerator * &half % &modulus).collect())
    }

    /// The level's constant `2^-scale_log2 mod q_level` of a scaled `MulPublic`, or `None`
    /// for the plain product (`scale_log2 = 0`).
    /// [`Self::inverse_scale`] of a scale exponent that may vary with the loop indices: the
    /// constant of the exponent's value, selected among those of `0..=scale.max`.
    pub fn public_inverse_scale(
        &self,
        level: usize,
        scale: &crate::program::PublicScale,
    ) -> Result<Option<Mat>, RnsBggError> {
        if let Some(log2) = scale.as_constant() {
            return self.inverse_scale(level, log2);
        }
        let ring = self.ring(level)?;
        let weights = (0..=scale.max)
            .map(|log2| {
                Ok(self
                    .inverse_scale(level, log2)?
                    .unwrap_or_else(|| ring.polynomial([IntExpr::constant(1)])))
            })
            .collect::<Result<Vec<_>, RnsBggError>>()?;
        mxx_dsl::select(mxx_dsl::Int::evaluate(scale.log2.clone()), weights)
            .map(Some)
            .map_err(|error| RnsBggError::Graph(error.to_string()))
    }

    pub fn inverse_scale(&self, level: usize, scale_log2: u32) -> Result<Option<Mat>, RnsBggError> {
        if scale_log2 == 0 {
            return Ok(None);
        }
        let modulus: BigUint = self.level(level)?.modulus().as_ref().clone();
        let half = self.halved_weights(level, &[BigUint::one()])?.remove(0);
        let weight = half.modpow(&BigUint::from(scale_log2), &modulus);
        Ok(Some(self.ring(level)?.polynomial([IntExpr::constant(weight)])))
    }
}

fn public_gadget_base(base_bits: u32) -> Result<u64, RnsBggError> {
    1u64.checked_shl(base_bits).ok_or(RnsBggError::Parameters("public gadget base overflow"))
}

/// Check the metadata that must remain identical when no physical modulus
/// conversion is performed.  Equal numeric moduli alone are insufficient:
/// gadget decomposition and ring coordinates must describe the same basis.
fn compatible_level_parameters(lhs: &DCRTPolyParams, rhs: &DCRTPolyParams) -> bool {
    compatible_level_parameters_except_basis(lhs, rhs) && lhs.to_crt() == rhs.to_crt()
}

fn compatible_level_parameters_except_basis(lhs: &DCRTPolyParams, rhs: &DCRTPolyParams) -> bool {
    lhs.ring_dimension() == rhs.ring_dimension() &&
        lhs.base_bits() == rhs.base_bits() &&
        lhs.dropped_moduli() == rhs.dropped_moduli()
}

/// Map a logical operation level to the CRT depth selected by a drop cadence.
/// Logical chain slots remain present; adjacent slots in one cadence window
/// therefore intentionally carry equal physical moduli. A zero prime drop retains
/// the complete `max_crt_depth` basis at every logical level.
pub(crate) fn planned_crt_depth(
    logical_level: usize,
    operations_per_drop: usize,
    primes_per_drop: usize,
    max_crt_depth: usize,
    terminal_depth: usize,
) -> Result<usize, RnsBggError> {
    if operations_per_drop == 0 || terminal_depth == 0 || max_crt_depth < terminal_depth {
        return Err(RnsBggError::Parameters("invalid CRT drop cadence"));
    }
    let dropped = (logical_level / operations_per_drop).saturating_mul(primes_per_drop);
    Ok(max_crt_depth.saturating_sub(dropped).max(terminal_depth))
}

/// Return the reusable LUT mask-helper keys required by the encryption
/// projection.  These keys are deliberately derived from the complete LUT
/// vector rather than from the Program body: an unreferenced registered LUT
/// still describes part of the input contract, and every nonterminal logical
/// level needs the same deterministic public mask matrix when it can host a
/// LUT operation.  Logical levels remain part of the key even when adjacent
/// levels have equal physical moduli.
pub(crate) fn canonical_lut_helper_keys(
    parameters: &RnsBggParameters,
    inputs: &crate::program::EncryptionInputs,
) -> Result<Vec<(usize, usize)>, RnsBggError> {
    let mut keys = std::collections::BTreeSet::new();
    let nonterminal_levels = parameters.levels().len().saturating_sub(1);
    for level in 0..nonterminal_levels {
        let ring_dimension = parameters.level(level)?.ring_dimension() as usize;
        for table in inputs.luts() {
            for sigma in table.branch_automorphisms(ring_dimension).map_err(|_| RnsBggError::Lut)? {
                keys.insert((level, sigma));
            }
        }
    }
    Ok(keys.into_iter().collect())
}

fn update_projection_json<T: Serialize>(digest: &mut Sha256, value: &T) -> Result<(), RnsBggError> {
    let encoded = serde_json::to_vec(value)
        .map_err(|_| RnsBggError::Binding("encryption projection is not serializable"))?;
    digest.update((encoded.len() as u64).to_le_bytes());
    digest.update(encoded);
    Ok(())
}

fn resolved_input_cardinality(
    shape: &crate::program::InputShape,
    parameters: &mxx_ir_core::ParamEnv,
) -> Result<Option<usize>, RnsBggError> {
    match shape {
        crate::program::InputBinding::Scalar(()) => Ok(None),
        crate::program::InputBinding::Family(count) => count
            .evaluate(parameters)
            .ok()
            .and_then(|value| value.to_usize())
            .filter(|value| *value > 0)
            .map(Some)
            .ok_or(RnsBggError::Binding("encryption input family count is not concrete")),
    }
}

/// Hash the exact projection and resolved invocation cardinalities consumed by
/// encryption.  This intentionally does not include the Program identifier,
/// computation body, or gate schedule.
pub(crate) fn encryption_projection_identity(
    inputs: &crate::program::EncryptionInputs,
    parameters: &mxx_ir_core::ParamEnv,
    rns_parameters: &RnsBggParameters,
) -> Result<[u8; 32], RnsBggError> {
    let mut digest = Sha256::new();
    digest.update(b"mxx-rns-bgg/encryption-projection/v1");
    for (wire, declaration) in inputs.inputs() {
        digest.update(wire.0.to_le_bytes());
        digest.update([match declaration.knowledge() {
            crate::program::AttributeKnowledge::PrivatePayload => 0,
            crate::program::AttributeKnowledge::PublicPayload => 1,
        }]);
        update_projection_json(&mut digest, declaration.shape())?;
        match resolved_input_cardinality(declaration.shape(), parameters)? {
            Some(cardinality) => digest.update(cardinality.to_le_bytes()),
            None => digest.update([0xff; std::mem::size_of::<usize>()]),
        }
    }
    digest.update([0xfe]);
    for (index, table) in inputs.luts().iter().enumerate() {
        digest.update((index as u64).to_le_bytes());
        update_projection_json(&mut digest, table)?;
    }
    digest.update([0xfd]);
    for (level, sigma) in canonical_lut_helper_keys(rns_parameters, inputs)? {
        digest.update((level as u64).to_le_bytes());
        digest.update((sigma as u64).to_le_bytes());
    }
    Ok(digest.finalize().into())
}

/// Where the public key of a Program input comes from: Static keys are
/// sampled from the hash key per wire and logical level, Dynamic keys per
/// setup input coordinate (see [`RnsBggDynamicSetup::input_key`]), so they
/// do not depend on the Program.
#[derive(Clone)]
pub enum InputKeySource {
    /// A key sampled from the stage hash key per wire and level, or, with a root tag on a
    /// rooted chain, the re-targeted root key of that tag under the root hash key handle (see
    /// [`RnsBggRoot`]).
    Static {
        level: usize,
        knowledge: crate::program::AttributeKnowledge,
        root: Option<(String, Bytes)>,
    },
    Dynamic {
        setup: std::sync::Arc<RnsBggDynamicSetup>,
        coordinate: u32,
    },
}

impl InputKeySource {
    /// The key of input `wire`, or of its member `member`. A Static member
    /// may be a runtime index (a data entry, see [`crate::program::Operand::Selected`]);
    /// a Dynamic setup's member keys are tagged by index expressions, so
    /// their member is known when the graph is built.
    pub fn key(
        &self,
        parameters: &RnsBggParameters,
        hash_key: mxx_dsl::Bytes,
        wire: WireId,
        member: Option<mxx_dsl::Int>,
    ) -> Result<RnsBggPublicKey, RnsBggError> {
        match self {
            Self::Static { level, knowledge, root: Some((tag, root_hash_key)) } => {
                let form = match knowledge {
                    crate::program::AttributeKnowledge::PublicPayload => RnsBggForm::Public,
                    crate::program::AttributeKnowledge::PrivatePayload => RnsBggForm::State,
                };
                Ok(RnsBggPublicKey::new(
                    wire,
                    parameters.retarget_matrix(
                        *level,
                        form,
                        parameters.rooted()?.input_key(root_hash_key.clone(), tag, member)?,
                    )?,
                ))
            }
            Self::Static { level, knowledge, root: None } => {
                public_key::sampled_key(parameters, *level, hash_key, wire, *knowledge, member)
            }
            Self::Dynamic { setup, coordinate } => Ok(RnsBggPublicKey::new(
                wire,
                setup.input_key(parameters, hash_key, *coordinate, member)?,
            )),
        }
    }
}

/// The sole descriptor shared by RNS-BGG stage checkpoints.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub(crate) struct RnsBggArtifactBinding {
    /// Instance namespace within a production shared by several Programs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    artifact_prefix: Option<String>,
    context: [u8; 32],
    /// The Program of a preprocessing stage, and of a Static encryption; a
    /// Dynamic encryption belongs to its setup only.
    program: Option<ExponentLutProgramId>,
    parameters: [u8; 32],
    hash_key_commitment: [u8; 32],
    sources: Vec<mxx_ir_core::artifact::ProductionId>,
    /// The applied decoder: its declaration commitment and the coefficient
    /// bound of its unmask preimage `K`.
    decoder: Option<([u8; 32], BigUint)>,
    /// The logical level of each Program input, which encryption encodes it
    /// at.
    input_levels: BTreeMap<WireId, usize>,
    /// RHS timing mode of the bound stages.
    rhs_mode: RhsMode,
    /// Dynamic only: the identity of the setup the stage belongs to.
    dynamic_setup: Option<[u8; 32]>,
    /// Dynamic preprocessing only: the mapping of the Program's inputs and
    /// RHS to setup coordinates.
    dynamic_binding: Option<RnsBggDynamicBinding>,
    /// Preprocessing of a Program with integer data: the commitment to the data
    /// ([`crate::program::ProgramData::commitment`]), which online evaluation must match.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    data: Option<[u8; 32]>,
    /// Dynamic encryption only: the prelude production holding every RHS
    /// family's ciphertexts, and its manifest.
    ciphertext_prelude:
        Option<(mxx_ir_core::artifact::ProductionId, mxx_ir_core::artifact::Manifest)>,
    /// The entries of every integer data family of a decoder's or refresh's
    /// child Program that preprocessing exported, by artifact name (`None`
    /// for a family bound by shape only). Online evaluation binds each one as
    /// a resident graph input, which a protocol links to that artifact.
    child_data: BTreeMap<String, Option<Vec<usize>>>,
    /// Preprocessing only: how the Program's outputs are consumed, and the
    /// resolved carrier of each declared output.
    output_use: RnsOutputUse,
    output_carriers: Vec<RnsOutputCarrier>,
}

impl RnsBggArtifactBinding {
    pub(crate) fn new(
        context: [u8; 32],
        program: Option<ExponentLutProgramId>,
        parameters: [u8; 32],
        hash_key_commitment: [u8; 32],
        sources: Vec<mxx_ir_core::artifact::ProductionId>,
        rhs_mode: RhsMode,
    ) -> Result<Self, RnsBggError> {
        if sources.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(RnsBggError::Binding("artifact sources must be canonical and unique"));
        }
        let mut binding = Self {
            artifact_prefix: None,
            context,
            program,
            parameters,
            hash_key_commitment,
            sources: Vec::new(),
            decoder: None,
            ciphertext_prelude: None,
            input_levels: BTreeMap::new(),
            rhs_mode,
            dynamic_setup: None,
            dynamic_binding: None,
            data: None,
            child_data: BTreeMap::new(),
            output_use: RnsOutputUse::default(),
            output_carriers: Vec::new(),
        };
        for source in sources {
            binding = binding.with_source(source)?;
        }
        Ok(binding)
    }

    /// Set the instance namespace used by every published and imported artifact.
    pub(crate) fn with_artifact_prefix(mut self, prefix: Option<String>) -> Self {
        self.artifact_prefix = prefix;
        self
    }

    /// Resolve an artifact role within this instance of a shared production.
    pub(crate) fn artifact_name(&self, role: impl AsRef<str>) -> String {
        instance_name(self.artifact_prefix.as_deref(), role.as_ref())
    }

    /// Records the logical level of each Program input.
    pub(crate) fn with_input_levels(mut self, input_levels: BTreeMap<WireId, usize>) -> Self {
        self.input_levels = input_levels;
        self
    }

    /// The logical level of each Program input.
    pub(crate) fn input_levels(&self) -> &BTreeMap<WireId, usize> {
        &self.input_levels
    }

    /// Records the entries of the exported child data families, by artifact
    /// name.
    pub(crate) fn with_child_data(mut self, data: BTreeMap<String, Option<Vec<usize>>>) -> Self {
        self.child_data = data;
        self
    }

    /// The entries of the exported child data family `name`: `None` when no
    /// such family was exported, `Some(None)` for a family bound by shape
    /// only.
    pub(crate) fn child_data(&self, name: &str) -> Option<Option<&[usize]>> {
        self.child_data.get(name).map(Option::as_deref)
    }

    /// Records the Dynamic setup of the stage and, for preprocessing, the
    /// Program's mapping to its coordinates.
    pub(crate) fn with_dynamic_setup(
        mut self,
        setup: [u8; 32],
        binding: Option<RnsBggDynamicBinding>,
    ) -> Self {
        self.dynamic_setup = Some(setup);
        self.dynamic_binding = binding;
        self
    }

    pub(crate) fn rhs_mode(&self) -> RhsMode {
        self.rhs_mode
    }

    /// Records the commitment to the preprocessed Program's integer data.
    pub(crate) fn with_data(mut self, commitment: [u8; 32]) -> Self {
        self.data = Some(commitment);
        self
    }

    /// The commitment to the preprocessed Program's integer data.
    pub(crate) fn data(&self) -> Option<&[u8; 32]> {
        self.data.as_ref()
    }

    /// Records the output use and the resolved carrier of every declared
    /// output.
    pub(crate) fn with_outputs(
        mut self,
        output_use: RnsOutputUse,
        carriers: Vec<RnsOutputCarrier>,
    ) -> Self {
        self.output_use = output_use;
        self.output_carriers = carriers;
        self
    }

    /// How the Program's outputs are consumed.
    pub(crate) fn output_use(&self) -> RnsOutputUse {
        self.output_use
    }

    /// The resolved carrier of every declared output.
    pub(crate) fn output_carriers(&self) -> &[RnsOutputCarrier] {
        &self.output_carriers
    }

    /// The identity of the stage's Dynamic setup.
    pub(crate) fn dynamic_setup(&self) -> Option<&[u8; 32]> {
        self.dynamic_setup.as_ref()
    }

    /// The Program's mapping to setup coordinates of a Dynamic
    /// preprocessing stage.
    pub(crate) fn dynamic_binding(&self) -> Option<&RnsBggDynamicBinding> {
        self.dynamic_binding.as_ref()
    }

    /// Binds a decoder declaration to this stage's artifact identity.
    /// Attach the applied decoder or noise refresh: the decoder declaration
    /// commitment or the refresh specification commitment, and the
    /// coefficient bound of its unmask preimages.
    pub(crate) fn with_decoder(mut self, commitment: [u8; 32], preimage_bound: BigUint) -> Self {
        self.decoder = Some((commitment, preimage_bound));
        self
    }

    /// Attach the producing checkpoint once execution assigns its nonce.
    pub(crate) fn with_source(
        mut self,
        source: mxx_ir_core::artifact::ProductionId,
    ) -> Result<Self, RnsBggError> {
        if self.sources.binary_search(&source).is_ok() {
            return Err(RnsBggError::Binding("artifact sources must be unique"));
        }
        self.sources.push(source);
        self.sources.sort();
        Ok(self)
    }

    pub(crate) fn context(&self) -> &[u8; 32] {
        &self.context
    }

    pub(crate) fn program(&self) -> Option<ExponentLutProgramId> {
        self.program
    }

    pub(crate) fn parameters(&self) -> &[u8; 32] {
        &self.parameters
    }

    pub(crate) fn hash_key_commitment(&self) -> &[u8; 32] {
        &self.hash_key_commitment
    }

    pub(crate) fn sources(&self) -> &[mxx_ir_core::artifact::ProductionId] {
        &self.sources
    }

    pub(crate) fn with_ciphertext_prelude(
        mut self,
        production: mxx_ir_core::artifact::ProductionId,
        manifest: mxx_ir_core::artifact::Manifest,
    ) -> Self {
        self.ciphertext_prelude = Some((production, manifest));
        self
    }

    /// The Dynamic encryption prelude holding the RHS family ciphertexts.
    pub(crate) fn ciphertext_prelude(
        &self,
    ) -> Option<&(mxx_ir_core::artifact::ProductionId, mxx_ir_core::artifact::Manifest)> {
        self.ciphertext_prelude.as_ref()
    }

    pub(crate) fn decoder_commitment(&self) -> Option<&[u8; 32]> {
        self.decoder.as_ref().map(|(commitment, _)| commitment)
    }

    /// The coefficient bound of the applied decoder's unmask preimage.
    pub(crate) fn unmask_preimage_bound(&self) -> Option<&BigUint> {
        self.decoder.as_ref().map(|(_, bound)| bound)
    }
}

/// A stage descriptor is deliberately distinct at the type level even though
/// all three RNS-BGG checkpoints carry the same binding metadata.  The
/// transparent wrapper keeps the serialized representation owned by the
/// binding while preventing a preprocess, encryption, or online evaluation checkpoint
/// from being passed to the wrong stage API by accident.
macro_rules! rns_bgg_stage_descriptor {
    ($name:ident) => {
        #[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
        #[serde(transparent)]
        #[doc = "Typed RNS-BGG stage artifact descriptor."]
        pub struct $name(RnsBggArtifactBinding);

        impl $name {
            /// Namespace of this Program's artifacts in its containing production.
            pub fn artifact_prefix(&self) -> Option<&str> {
                self.0.artifact_prefix.as_deref()
            }

            /// Resolve a relative artifact role within the containing production.
            pub fn artifact_name(&self, role: impl AsRef<str>) -> String {
                self.0.artifact_name(role)
            }

            pub(crate) fn from_binding(binding: RnsBggArtifactBinding) -> Self {
                Self(binding)
            }

            pub(crate) fn binding(&self) -> &RnsBggArtifactBinding {
                &self.0
            }
        }
    };
}

rns_bgg_stage_descriptor!(RnsBggPreprocessEncryptDescriptor);

rns_bgg_stage_descriptor!(RnsBggPreprocessOnlineEvalDescriptor);

rns_bgg_stage_descriptor!(RnsBggEncryptionDescriptor);

impl RnsBggPreprocessEncryptDescriptor {
    /// Finalize this descriptor against the production containing its namespaced artifacts.
    pub fn with_source(
        self,
        source: mxx_ir_core::artifact::ProductionId,
    ) -> Result<Self, RnsBggError> {
        Ok(Self::from_binding(self.0.with_source(source)?))
    }
}

pub(crate) fn hash_key_commitment(hash_key: &[u8]) -> [u8; 32] {
    let mut digest = Sha256::new();
    digest.update(b"mxx-rns-bgg/hash-key/v1");
    digest.update(hash_key);
    digest.finalize().into()
}

/// Qualify a graph input or artifact without changing its sampling domain or value.
pub(crate) fn instance_name(prefix: Option<&str>, role: &str) -> String {
    match prefix {
        Some(prefix) => format!("{prefix}/{role}"),
        None => role.to_owned(),
    }
}

/// One-shot decoder invocation shared by the stage lowerers: the source
/// carrier of the decoded output, lowered by the outer stage.
pub(crate) struct RnsBggDecoder<'a, E: ExponentLUTProgramLowering> {
    pub(crate) lowerer: &'a mut E,
    pub(crate) source: E::Wire,
}

/// The member transform of the decoder smudge: member `member` of the smudge
/// Program, whose finalized carrier at `level` has payload `v r G_level`, is
/// right-multiplied by `G_level^-1(w)` for its halved weight `w = 2^-1 P^digit
/// mod q_level` and then by `X^coefficient`. Returns that action and that
/// monomial; both are graph values chosen per member. The weight is the
/// constant `2^-1 P^digit` of the member's digit expression (one
/// power-of-base constant scaled by `2^-1 mod q_level`), so the member body
/// does not grow with the digit count.
pub(crate) fn smudge_member_action(
    parameters: &RnsBggParameters,
    declaration: &DecoderDeclaration,
    member: IntExpr,
    level: usize,
) -> Result<(SmallMatrix, mxx_dsl::Int), RnsBggError> {
    let half = parameters.halved_weights(level, &[BigUint::one()])?.remove(0);
    let (coefficient, digit) = declaration.member_placement(member);
    let ring = parameters.ring(level)?;
    let weight = ring.polynomial([IntExpr::constant(half)]) *
        ring.constant(
            (1, 1),
            mxx_ir_core::node::ConstantMatrix::PowerOfBase {
                base: IntExpr::constant(declaration.digit_base()),
                exponent: digit,
            },
        );
    Ok((parameters.gadget_inverse(level, level, weight)?, mxx_dsl::Int::evaluate(coefficient)))
}

/// `X^coefficient * entry * action` for one carrier entry.
pub(crate) fn act_on_entry(entry: Mat, action: &SmallMatrix, coefficient: &mxx_dsl::Int) -> Mat {
    action.clone().right_multiply(entry).multiply_monomial(coefficient.clone())
}

/// A carrier entry `E` in column `column` of a row of `columns` blocks:
/// `e_column ⊗ E`, the unit row of the column tensored with the entry (see
/// the row `Sum` of [`crate::program::ExponentLutProgramBuilder::sum_columns`]).
pub fn place_in_column(entry: Mat, columns: usize, column: &IntExpr) -> Mat {
    let ring = Ring::from_ref(entry.matrix_type().ring.clone());
    ring.constant(
        (1, columns),
        mxx_ir_core::node::ConstantMatrix::UnitRow { index: column.clone() },
    )
    .tensor(entry)
}

/// [`place_in_column`] for several entries of one lane: they share one unit row, which a GPU
/// lane materializes once at full ring size instead of once per entry. An entry of another
/// ring gets its own.
pub fn column_placement(columns: usize, column: &IntExpr) -> impl FnMut(Mat) -> Mat {
    let column = column.clone();
    let mut unit: Option<Mat> = None;
    move |entry: Mat| {
        let ring = entry.matrix_type().ring.clone();
        if unit.as_ref().is_none_or(|unit| unit.matrix_type().ring != ring) {
            unit = Some(Ring::from_ref(ring).constant(
                (1, columns),
                mxx_ir_core::node::ConstantMatrix::UnitRow { index: column.clone() },
            ));
        }
        unit.clone().expect("unit row").tensor(entry)
    }
}

/// The members per column of a row `Sum` of `columns` columns over a family
/// of `count` members.
pub(crate) fn row_sum_block(
    count: &IntExpr,
    columns: usize,
) -> Result<usize, crate::program::ProgramLowerError<RnsBggError>> {
    count
        .evaluate(&mxx_ir_core::ParamEnv::default())
        .ok()
        .and_then(|count| count.to_usize())
        .map(|count| count / columns)
        .ok_or(crate::program::ProgramLowerError::Backend(RnsBggError::Parameters(
            "a row Sum needs a constant member count",
        )))
}

fn map_row(row: RnsBggRow, mut operation: impl FnMut(Mat) -> Mat) -> RnsBggRow {
    (operation(row.0), operation(row.1))
}

/// `entry * c(X) X^shift` in `ring` for the small constant of
/// [`crate::program::ExponentLutProgramBuilder::mul_small_constant`]. A
/// signed monomial is applied as one monomial product.
fn mul_small_constant_entry(ring: &Ring, entry: Mat, coefficients: &[i64], shift: &IntExpr) -> Mat {
    let terms = coefficients
        .iter()
        .enumerate()
        .filter(|(_, coefficient)| **coefficient != 0)
        .collect::<Vec<_>>();
    let shifted = |entry: Mat, power: usize| {
        let exponent = IntExpr::Add(Box::new(shift.clone()), Box::new(IntExpr::constant(power)))
            .canonicalize();
        if exponent == IntExpr::constant(0) {
            entry
        } else {
            entry.multiply_monomial(mxx_dsl::Int::from(exponent))
        }
    };
    match terms.as_slice() {
        [(power, 1)] => shifted(entry, *power),
        _ => shifted(
            ring.polynomial(coefficients.iter().map(|coefficient| IntExpr::constant(*coefficient))) *
                entry,
            0,
        ),
    }
}

fn map_matrix(matrix: RnsBggMatrix, mut operation: impl FnMut(Mat) -> Mat) -> RnsBggMatrix {
    ((operation(matrix.0.0), operation(matrix.0.1)), (operation(matrix.1.0), operation(matrix.1.1)))
}

/// The nonzero coefficients of `value`, centered into `(-q/2, q/2]`.
fn centered_terms<P: mxx_backends::poly::Poly>(value: &P) -> Vec<(usize, BigInt)> {
    use mxx_backends::element::PolyElem;
    value
        .coeffs()
        .iter()
        .enumerate()
        .filter(|(_, coefficient)| !coefficient.value().is_zero())
        .map(|(index, coefficient)| {
            let modulus: std::sync::Arc<BigUint> = coefficient.modulus().clone().into();
            let value = BigInt::from(coefficient.value().clone());
            let centered = if coefficient.value() > &(modulus.as_ref() >> 1usize) {
                value - BigInt::from(modulus.as_ref().clone())
            } else {
                value
            };
            (index, centered)
        })
        .collect()
}

/// The coefficient of a constant polynomial with these terms.
fn constant_term(terms: &[(usize, BigInt)]) -> Option<BigInt> {
    match terms {
        [] => Some(BigInt::zero()),
        [(0, coefficient)] => Some(coefficient.clone()),
        _ => None,
    }
}

/// The position `k < n` and sign of a signed monomial `+-X^k` with these
/// terms; `true` marks `-X^k`.
fn monomial_term(terms: &[(usize, BigInt)]) -> Option<(usize, bool)> {
    match terms {
        [(position, coefficient)] if coefficient.is_one() => Some((*position, false)),
        [(position, coefficient)] if (-coefficient).is_one() => Some((*position, true)),
        _ => None,
    }
}

/// A graph constant with these terms, sized by them rather than by the ring
/// dimension where it can be: a constant polynomial keeps one coefficient and a
/// signed monomial is a (negated) rotation. Any other polynomial keeps its
/// coefficients up to its last nonzero one.
fn constant_from_terms(ring: &Ring, terms: &[(usize, BigInt)]) -> Mat {
    if let Some(coefficient) = constant_term(terms) {
        return ring.polynomial([IntExpr::constant(coefficient)]);
    }
    if let Some((position, negated)) = monomial_term(terms) {
        let rotation = ring.constant(
            (1, 1),
            mxx_ir_core::node::ConstantMatrix::Rotation { exponent: IntExpr::constant(position) },
        );
        return if negated { -rotation } else { rotation };
    }
    let length = terms.last().map_or(0, |(position, _)| position + 1);
    let mut coefficients = vec![IntExpr::constant(0); length];
    for (position, coefficient) in terms {
        coefficients[*position] = IntExpr::constant(coefficient.clone());
    }
    ring.polynomial(coefficients)
}

/// A caller's plaintext polynomial as a graph constant over `ring`, sized by
/// its nonzero terms (see `constant_from_terms`).
pub(crate) fn plaintext_constant<P: mxx_backends::poly::Poly>(ring: &Ring, value: &P) -> Mat {
    constant_from_terms(ring, &centered_terms(value))
}

/// The signed monomial `c * X^k` of a caller's plaintext, as `(c, k)` with
/// `c` centered and `0 <= k < n`; zero is `(0, 0)`. A plaintext with more
/// than one nonzero coefficient is refused.
fn plaintext_monomial<P: mxx_backends::poly::Poly>(value: &P) -> Result<(BigInt, usize), String> {
    match centered_terms(value).as_slice() {
        [] => Ok((BigInt::zero(), 0)),
        [(exponent, coefficient)] => Ok((coefficient.clone(), *exponent)),
        _ => Err("a plaintext must have at most one nonzero coefficient".into()),
    }
}

/// A plaintext family read member by member inside loop bodies, so it is
/// never a resident family of full matrices: member `i` is
/// `coefficients[i] * X^(exponents[i])`.
#[derive(Clone)]
pub(crate) enum PlaintextFamily {
    /// Compact signed monomials supplied as resident integer inputs.
    Monomials { coefficients: Family<mxx_dsl::Int>, exponents: Family<mxx_dsl::Int> },
    /// Plaintexts supplied by a composing graph ([`RhsPlaintexts`]).
    Graph(RhsPlaintexts),
}

/// A family of RHS plaintexts supplied by a composing graph
/// ([`RnsPreprocessBuild::bind_rhs_values`]).
#[derive(Clone)]
pub enum RhsPlaintexts {
    /// Arbitrary level-zero plaintext expressions.
    Values(Family<Mat>),
    /// The `count` constant polynomials of the integers `integers` from member `first`, each
    /// lifted where it is read, so no family of plaintexts is a graph value.
    Lifted { integers: Family<mxx_dsl::Int>, first: mxx_dsl::Int, count: IntExpr },
}

impl PlaintextFamily {
    pub(crate) fn count(&self) -> &IntExpr {
        match self {
            Self::Monomials { coefficients, .. } => coefficients.count(),
            Self::Graph(RhsPlaintexts::Values(values)) => values.count(),
            Self::Graph(RhsPlaintexts::Lifted { count, .. }) => count,
        }
    }

    /// Member `index`, built where it is read in the ring `ring`.
    pub(crate) fn member(&self, ring: &Ring, index: mxx_dsl::Int) -> Mat {
        match self {
            Self::Monomials { coefficients, exponents } => {
                signed_monomial(ring, coefficients.at(index.clone()), exponents.at(index))
            }
            Self::Graph(RhsPlaintexts::Values(values)) => values.at(index),
            Self::Graph(RhsPlaintexts::Lifted { integers, first, .. }) => integers
                .at(first.clone().add(index))
                .lift_to_constant_polynomial(ring.matrix_type((1, 1))),
        }
    }
}

pub(crate) fn signed_monomial(
    ring: &Ring,
    coefficient: mxx_dsl::Int,
    exponent: mxx_dsl::Int,
) -> Mat {
    coefficient.lift_to_constant_polynomial(ring.matrix_type((1, 1))).multiply_monomial(exponent)
}

/// Bind a caller's plaintext, or plaintext family, as graph integer inputs:
/// the plaintext `c * X^k` is read from the inputs `{name}.coefficient` and
/// `{name}.exponent`, whose values are inserted into `runtime`. A stage graph
/// therefore does not depend on its plaintexts, and an exported claim
/// quantifies over them. Callers make `name` unique per binding, as they do
/// for secrets, so stages with different plaintexts have distinct
/// specifications.
pub(crate) fn plaintext_inputs<P: mxx_backends::poly::Poly>(
    ring: &Ring,
    name: &str,
    value: &InputBinding<P, Vec<P>>,
    runtime: &mut BTreeMap<String, mxx_backends::RuntimeValue>,
) -> Result<InputBinding<Mat, PlaintextFamily>, String> {
    use mxx_backends::RuntimeValue;
    use rayon::prelude::*;
    let (coefficient_name, exponent_name) =
        (format!("{name}.coefficient"), format!("{name}.exponent"));
    let shape = match value {
        InputBinding::Scalar(value) => {
            let (coefficient, exponent) = plaintext_monomial(value)?;
            runtime.insert(coefficient_name, RuntimeValue::Int(coefficient));
            runtime.insert(exponent_name, RuntimeValue::Int(BigInt::from(exponent)));
            InputBinding::Scalar(())
        }
        InputBinding::Family(values) => {
            let (coefficients, exponents): (Vec<_>, Vec<_>) = values
                .par_iter()
                .map(plaintext_monomial)
                .collect::<Result<Vec<_>, _>>()?
                .into_iter()
                .map(|(coefficient, exponent)| (coefficient, BigInt::from(exponent)))
                .unzip();
            runtime.insert(coefficient_name, RuntimeValue::integer_values(coefficients));
            runtime.insert(exponent_name, RuntimeValue::integer_values(exponents));
            InputBinding::Family(IntExpr::constant(values.len()))
        }
    };
    plaintext_handles(ring, name, shape)
}

/// The graph inputs of the plaintext binding `name` of `shape` (a scalar, or
/// a family of `count` members) that [`plaintext_inputs`] binds, without
/// values: a graph that binds its plaintexts by shape only is the graph of
/// any plaintexts of that shape, which can be validated and exported but not
/// executed. Family counts remain integer expressions, so shape-only bindings do not require
/// an addressable host vector or truncate large symbolic PRF selector tables.
pub(crate) fn plaintext_handles(
    ring: &Ring,
    name: &str,
    shape: InputBinding<(), IntExpr>,
) -> Result<InputBinding<Mat, PlaintextFamily>, String> {
    let (coefficient_name, exponent_name) =
        (format!("{name}.coefficient"), format!("{name}.exponent"));
    let context = mxx_dsl::DslContext::new("plaintext");
    Ok(match shape {
        InputBinding::Scalar(()) => {
            let input = |name: String| {
                context.input::<mxx_dsl::Int>(name, mxx_dsl::IntType).map_err(|e| e.to_string())
            };
            InputBinding::Scalar(signed_monomial(
                ring,
                input(coefficient_name)?,
                input(exponent_name)?,
            ))
        }
        InputBinding::Family(count) => InputBinding::Family(PlaintextFamily::Monomials {
            coefficients: context.int_family_input(coefficient_name, count.clone()),
            exponents: context.int_family_input(exponent_name, count),
        }),
    })
}

/// The name prefix of one binding's plaintext inputs: `role` (`input` or `rhs`) of the builder
/// with hash namespace `namespace` (`None` for a stage's own Program). One stage binds each
/// (namespace, role) once, so the names are unique in a stage graph and reproducible, and an
/// exported claim can route each external input by its builder.
pub fn plaintext_input_prefix(namespace: Option<&[u8; 32]>, role: &str) -> String {
    let mut digest = Sha256::new();
    digest.update(b"mxx-exponent-lut/plaintext-prefix/v1");
    digest.update(role.as_bytes());
    digest.update([u8::from(namespace.is_some())]);
    digest.update(namespace.copied().unwrap_or([0; 32]));
    let digest: [u8; 32] = digest.finalize().into();
    format!("rns-bgg/plaintext/{}", decoder_commitment_hex(digest)[..32].to_owned())
}

/// The graph input name of the integer data family `family` of a Program
/// lowered under the hash namespace `namespace`: the Program's own name
/// ([`crate::program::ProgramData::input_name`]) without a namespace, else
/// that name under the namespace's plaintext prefix, so the data of Programs
/// lowered next to each other (a decoder's or refresh's children) are distinct
/// inputs.
pub fn data_input_name(namespace: Option<&[u8; 32]>, family: crate::program::DataId) -> String {
    let name = crate::program::ProgramData::input_name(family);
    match namespace {
        None => name,
        Some(_) => format!("{}/{name}", plaintext_input_prefix(namespace, "data")),
    }
}

pub(crate) fn concrete_ring(value: &Mat) -> Result<ConcreteRing, RnsBggError> {
    resolve_ring(&value.matrix_type().ring)
}

pub(crate) fn resolve_ring(ring: &mxx_ir_core::RingRef) -> Result<ConcreteRing, RnsBggError> {
    ring.resolve(&mxx_ir_core::ParamEnv::default())
        .map_err(|_| RnsBggError::Parameters("matrix ring must be concrete"))
}

/// Convert a matrix between concrete CRT rings without constructing an
/// invalid modulus-reduction node.  Reduction is only valid when the
/// destination basis is a strict CRT subset of the source; a destination
/// that contains the source modulus is reached by centered rebasing, and
/// equal rings are preserved as-is.
pub(crate) fn checked_modulus_convert(value: Mat, destination: &Ring) -> Result<Mat, RnsBggError> {
    let source = concrete_ring(&value)?;
    let target = resolve_ring(destination.as_ref())?;
    if source == target {
        return Ok(value);
    }
    if target.crt_moduli().iter().all(|prime| source.crt_moduli().contains(prime)) &&
        target.crt_depth() < source.crt_depth()
    {
        return Ok(value.reduce_modulus(destination));
    }
    if (target.modulus() % source.modulus()).is_zero() {
        return Ok(value.centered_rebase(destination));
    }
    Err(RnsBggError::Parameters("destination modulus must divide or contain the source"))
}

pub(crate) fn checked_modulus_convert_row(
    row: RnsBggRow,
    destination: &Ring,
) -> Result<RnsBggRow, RnsBggError> {
    Ok((checked_modulus_convert(row.0, destination)?, checked_modulus_convert(row.1, destination)?))
}

pub(crate) fn checked_modulus_convert_matrix(
    matrix: RnsBggMatrix,
    destination: &Ring,
) -> Result<RnsBggMatrix, RnsBggError> {
    Ok((
        (
            checked_modulus_convert(matrix.0.0, destination)?,
            checked_modulus_convert(matrix.0.1, destination)?,
        ),
        (
            checked_modulus_convert(matrix.1.0, destination)?,
            checked_modulus_convert(matrix.1.1, destination)?,
        ),
    ))
}

pub(crate) fn add_public_matrices(lhs: RnsBggMatrix, rhs: RnsBggMatrix) -> RnsBggMatrix {
    ((lhs.0.0 + rhs.0.0, lhs.0.1 + rhs.0.1), (lhs.1.0 + rhs.1.0, lhs.1.1 + rhs.1.1))
}

pub(crate) fn add_encoding_rows(lhs: RnsBggRow, rhs: RnsBggRow) -> RnsBggRow {
    (lhs.0 + rhs.0, lhs.1 + rhs.1)
}

/// The ciphertext `C = [top; target - prefix * top + e]` at `level`, with a
/// fresh error row `e` of `columns` columns sampled under `contract`, so
/// `(prefix, 1) C = target + e`. RHS ciphertexts have this form.
pub(crate) fn ciphertext_matrix(
    parameters: &RnsBggParameters,
    level: usize,
    columns: usize,
    prefix: Mat,
    top: RnsBggRow,
    target: RnsBggRow,
    contract: &RnsBggGaussian,
) -> Result<RnsBggMatrix, RnsBggError> {
    let error = contract.sample_row(&parameters.ring(level)?, columns)?;
    let bottom = (
        target.0 - prefix.clone() * top.0.clone() + error.0,
        target.1 - prefix * top.1.clone() + error.1,
    );
    Ok((top, bottom))
}

/// Append a hash domain to `tag`: the marker `domain` and every component as a `u64`, so tags
/// of distinct domains differ and an empty domain leaves `tag` unchanged.
pub(crate) fn push_domain(tag: &mut mxx_dsl::HashTag, domain: &[mxx_dsl::Int]) {
    if domain.is_empty() {
        return;
    }
    tag.push("domain");
    for component in domain {
        tag.push_u64_le(component.clone());
    }
}

/// Push a 32-byte digest to `tag` as one decimal integer component.
pub(crate) fn push_digest(tag: &mut mxx_dsl::HashTag, digest: &[u8]) {
    let value = num_bigint::BigInt::from_bytes_be(num_bigint::Sign::Plus, digest);
    tag.push_decimal(mxx_dsl::Int::evaluate(IntExpr::Const(value)))
        .expect("a constant is a compile-time integer");
}

/// Artifact role of a Dynamic root site's public action in preprocessing: `key` names
/// the output key (ports `.0` to `.3`); `branches` prefixes product-key row families
/// indexed by internal depth or leaf member group and slot (see [`branch_keys_role`]).
pub(crate) fn public_action_role(wire: WireId, part: &str) -> String {
    format!("public-action/{wire:?}/{part}")
}

/// The branch layout of a published product-key family. Internal lanes are branches at
/// one depth; leaf lanes are switch members, with a separate family for each branch slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BranchGroup {
    Internal { depth: usize },
    Leaf { group: usize, slot: usize },
}

/// Two row families of product keys `T_b`, each lane holding two `1 x m` rows
/// (`m = 2 * component_columns`). Leaf families are direct fields of the member-group
/// loop, so publishing a lane does not retain the other members' rows.
#[derive(Clone)]
pub(crate) struct BranchKeys {
    pub(crate) group: BranchGroup,
    pub(crate) rows: [mxx_dsl::Family<Mat>; 2],
}

/// Artifact role of product-key row `port`: `branches.d{depth}.internal.{port}` or
/// `branches.leaf.g{group}.s{slot}.{port}`, under the root site's public-action prefix.
pub(crate) fn branch_keys_role(wire: WireId, group: BranchGroup, port: usize) -> String {
    let suffix = match group {
        BranchGroup::Internal { depth } => format!("d{depth}.internal"),
        BranchGroup::Leaf { group, slot } => format!("leaf.g{group}.s{slot}"),
    };
    format!("{}.{suffix}.{port}", public_action_role(wire, "branches"))
}

/// The sum of the `count` members of `family`, in the shape a GPU plan fuses into its producing
/// root parallel loop (members 0 and 1 added, then a loop adding member `index + 2`), so that no
/// member stays resident.
pub(crate) fn member_sum<T: mxx_dsl::GraphValue + Clone + 'static>(
    family: &mxx_dsl::Family<T>,
    count: usize,
    add: impl Fn(T, T) -> T + Clone + 'static,
) -> Result<T, RnsBggError> {
    if count == 0 {
        return Err(RnsBggError::Binding("a member sum needs a member"));
    }
    let first = family.at(mxx_dsl::Int::constant(0));
    if count == 1 {
        return Ok(first);
    }
    let first = add(first, family.at(mxx_dsl::Int::constant(1)));
    let rest = family.clone();
    Ok(mxx_dsl::iterate(count - 2, first, move |index, state| {
        Ok(add(state, rest.at(index.add(2))))
    })?)
}

/// The public key `B_{a,j}` of digit row `a` of output column `j` of the
/// package named by `tag` (see [`RnsBggDynamicSetup::package_tag`]): a
/// `2 x M` key at `level`, as four `1 x D` blocks, since a digit is a
/// public attribute encoded under the full public gadget.
pub(crate) fn companion_key(
    parameters: &RnsBggParameters,
    setup: &RnsBggDynamicSetup,
    level: usize,
    hash_key: mxx_dsl::Bytes,
    tag: &mxx_dsl::HashTag,
    a: IntExpr,
    j: IntExpr,
) -> Result<RnsBggMatrix, RnsBggError> {
    let tag = companion_tag(tag, a, j);
    if setup.compact_extension().is_some() {
        let compact = setup.compact_matrix(parameters, level, hash_key, tag)?;
        return dynamic::expand_compact_matrix(
            parameters,
            setup,
            level,
            &parameters.public_gadget(level)?,
            compact,
        );
    }
    Ok(public_key::matrix_from_hash(
        &parameters.ring(level)?,
        hash_key,
        tag,
        parameters.level(level)?.modulus_digits(),
    ))
}

/// The hash tag of the companion key `B_{a,j}` of the package tagged `tag`.
pub(crate) fn companion_tag(tag: &mxx_dsl::HashTag, a: IntExpr, j: IntExpr) -> mxx_dsl::HashTag {
    let mut tag = tag.clone();
    tag.push("column");
    tag.push(j);
    tag.push("digit-row");
    tag.push(a);
    tag
}

/// The `1 x width` unit row at a loop-dependent `index`: a window of one
/// constant row, so no constant depends on the loop.
pub fn unit_row(ring: &Ring, width: usize, index: IntExpr) -> Mat {
    let start = (IntExpr::constant(width - 1) - index).canonicalize();
    ring.constant(
        (1, 2 * width - 1),
        mxx_ir_core::node::ConstantMatrix::UnitRow { index: IntExpr::constant(width - 1) },
    )
    .slice(
        None,
        Some(mxx_ir_core::node::IndexRange {
            start: start.clone(),
            end: (start + IntExpr::constant(width)).canonicalize(),
        }),
    )
}

/// Entry `index` of a `1 x n` row.
pub(crate) fn row_entry(row: &Mat, index: IntExpr) -> Mat {
    row.clone().slice(
        None,
        Some(mxx_ir_core::node::IndexRange {
            start: index.clone(),
            end: (index + IntExpr::constant(1)).canonicalize(),
        }),
    )
}

/// The two blocks of a `1 x 2c` row.
pub(crate) fn split_row(row: &Mat, columns: usize) -> RnsBggRow {
    let block = |start: usize| {
        row.clone().slice(
            None,
            Some(mxx_ir_core::node::IndexRange {
                start: IntExpr::constant(start),
                end: IntExpr::constant(start + columns),
            }),
        )
    };
    (block(0), block(columns))
}

/// A row's two blocks as one row.
pub(crate) fn join_row(row: &RnsBggRow) -> Mat {
    Mat::concat(mxx_ir_core::node::ConcatAxis::Columns, vec![row.0.clone(), row.1.clone()])
}

/// The pre-rounding keys `T_s` and companion rows `E_s` of the Dynamic
/// products of `branches` state keys `A_s` at `level` (spec Eq. 049, 086,
/// 087): for every branch `s`, output column `j < m_(i+1)`, and digit row
/// `a < m_i`,
///
/// `T_{s,j} = sum_a B_{s,a,j} U_{s,:,a}` and `E_{s,j} = sum_a z_{s,a,j} U_{s,:,a}`,
///
/// with `U_s = Dec(A_s)`. `key_entry(s, r, a)` is entry `(r, a)` of
/// `A_s`, `companion_key(s, a, j)` the key `B_{s,a,j}`, and `companion(s, a,
/// j)` the encoding `z = s B - d s G + eps` of digit `d = Dec(C_s)_{a,j}`.
/// Since `G U_s = A_s`, `E_s = s T_s - s A_s Dec(C_s) + eps U_s`, and for
/// `c_s = s (A_s - mu G) + e` and `s C_s = nu s G + e_C`,
/// `E_s + c_s Dec(C_s) = s (T_s - mu nu G) + eps U_s - mu e_C + e Dec(C_s)`.
/// `T_s` depends only on public keys. The caller adds `c_s Dec(C_s)` (see
/// [`column_action`]).
///
/// With `public_rows` (`public_top(s)` the joined top row of `C_s`, known
/// when keys are built), the first `public_rows` digit rows, which are the
/// digits of that row, have no companion: the loop visits only the digit
/// rows `a >= public_rows`, and the keys add `sum_{a < public_rows} A_{s,:,a}
/// Dec(C_s)_{a,:}` instead, which `c_s Dec(C_s)` carries as `s A_s Dec(C_s)`
/// without a companion to cancel it.
///
/// An outer loop visits every `(s, a)` and decomposes column `a` of `A_s`
/// once; its inner loop visits every `j`, holding one key and two
/// companions (the current one and the next one, read ahead), and
/// accumulates the `1 x m_(i+1)` block of branch `s`, which the outer body
/// then places. Both loops read companions, so on a GPU both are host-driven
/// and the inner one reads each companion one iteration ahead. The graph and
/// the working set are linear in `M_i + m_i + branches m_(i+1)`. Returns, given
/// `companion_key`, the key rows and, given companions, the companion row, each
/// `1 x branches m_(i+1)` with branch `s` at columns `s m_(i+1) ..`. An online
/// evaluation that imports `T_s` from preprocessing (its public actions) passes no
/// `companion_key`, so it expands no `B_{s,a,j}` and accumulates the companion
/// row alone.
pub(crate) fn companion_columns(
    parameters: &RnsBggParameters,
    level: usize,
    branches: usize,
    output_columns: usize,
    key_entry: &dyn Fn(IntExpr, usize, IntExpr) -> Result<Mat, RnsBggError>,
    companion_key: Option<&dyn Fn(IntExpr, IntExpr, IntExpr) -> Result<RnsBggMatrix, RnsBggError>>,
    companion: Option<&dyn Fn(IntExpr, IntExpr, IntExpr) -> Result<RnsBggRow, RnsBggError>>,
    public_rows: Option<(usize, &dyn Fn(IntExpr) -> Result<Mat, RnsBggError>)>,
) -> Result<Vec<Mat>, RnsBggError> {
    if companion_key.is_none() && companion.is_none() {
        return Err(RnsBggError::Binding("a companion loop accumulates no row"));
    }
    let ring = parameters.ring(level)?;
    let current = parameters.level(level)?;
    let base = public_gadget_base(current.base_bits())?;
    let digits = current.modulus_digits();
    let first_row = public_rows.as_ref().map_or(0, |(rows, _)| *rows);
    if first_row > digits {
        return Err(RnsBggError::Binding("public digit rows exceed one entry's digits"));
    }
    let digit_rows = 2 * parameters.component_columns(level)? - first_row;
    let block = 2 * output_columns;
    let schema = |_| mxx_dsl::DslError::Schema;
    let sums = 2 * usize::from(companion_key.is_some()) + usize::from(companion.is_some());
    let mut rows = vec![ring.zero((1, branches * block)); sums];
    // The public rows' keys `A_{s,:,a} Dec(top_s)_{a,:}`: per branch, the top
    // row is decomposed once and each of its digit rows scales one key entry.
    if let (Some((count, top)), true) = (&public_rows, companion_key.is_some()) {
        let count = *count;
        let public = mxx_dsl::iterate(branches, rows[..2].to_vec(), |branch, rows: Vec<Mat>| {
            let branch = branch.expression()?;
            let decomposition =
                top(branch.clone()).map_err(schema)?.decompose(base, digits).centered_rebase(&ring);
            let keys =
                mxx_dsl::iterate(count, vec![ring.zero((1, block)); 2], |a, keys: Vec<Mat>| {
                    let a = a.expression()?;
                    let digit =
                        unit_row(&ring, digits, a.clone()).mul_small_rhs(decomposition.clone());
                    keys.into_iter()
                        .enumerate()
                        .map(|(r, key)| {
                            Ok(key +
                                key_entry(branch.clone(), r, a.clone()).map_err(schema)? *
                                    digit.clone())
                        })
                        .collect()
                })?;
            let place = unit_row(&ring, branches, branch);
            Ok(rows
                .into_iter()
                .zip(keys)
                .map(|(row, key)| row + place.clone().tensor(key))
                .collect())
        })?;
        rows.splice(..2, public);
    }
    Ok(mxx_dsl::iterate(branches * digit_rows, rows, |pair, rows: Vec<Mat>| {
        let pair = Box::new(pair.expression()?);
        let digit_rows = Box::new(IntExpr::constant(digit_rows));
        let branch = IntExpr::FloorDiv(pair.clone(), digit_rows.clone()).canonicalize();
        let a = (IntExpr::Rem(pair, digit_rows) + IntExpr::constant(first_row)).canonicalize();
        let [u0, u1] = [0, 1].map(|r| {
            key_entry(branch.clone(), r, a.clone()).map(|entry| entry.decompose(base, digits))
        });
        let (u0, u1) = (u0.map_err(schema)?, u1.map_err(schema)?);
        let act = |(left, right): RnsBggRow| {
            left.mul_small_rhs(u0.clone()) + right.mul_small_rhs(u1.clone())
        };
        let read = |j: IntExpr| {
            companion.map(|companion| companion(branch.clone(), a.clone(), j)).transpose()
        };
        // Each inner iteration reads the next companion (the first again
        // after the last) and carries it, so that load overlaps this
        // iteration's work.
        let mut initial = vec![ring.zero((1, block)); sums];
        if let Some((left, right)) = read(IntExpr::constant(0)).map_err(schema)? {
            initial.extend([left, right]);
        }
        let blocks = mxx_dsl::iterate(block, initial, |j, mut carried: Vec<Mat>| {
            let j = j.expression()?;
            let next = IntExpr::Rem(
                Box::new(j.clone() + IntExpr::constant(1)),
                Box::new(IntExpr::constant(block)),
            )
            .canonicalize();
            let mut terms = Vec::with_capacity(sums);
            if let Some(companion_key) = companion_key {
                let (top, bottom) =
                    companion_key(branch.clone(), a.clone(), j.clone()).map_err(schema)?;
                terms.extend([act(top), act(bottom)]);
            }
            if let Some((left, right)) = read(next).map_err(schema)? {
                let current = carried.split_off(sums);
                terms.push(act((current[0].clone(), current[1].clone())));
                carried.extend([left, right]);
            }
            let unit = unit_row(&ring, block, j);
            for (row, term) in carried.iter_mut().zip(terms) {
                *row = row.clone() + term * unit.clone();
            }
            Ok(carried)
        })?;
        let place = unit_row(&ring, branches, branch);
        Ok(rows
            .into_iter()
            .zip(blocks)
            .map(|(row, block)| row + place.clone().tensor(block))
            .collect())
    })?)
}

/// Companion blocks for branches sharing one member. Each companion is expanded once per
/// `(a, j)` and contracted with every branch's digits. Results are branch-major, with two key
/// rows and/or one encoding row per branch. Companion read-ahead is shared by the whole group.
pub(crate) fn companion_block(
    parameters: &RnsBggParameters,
    level: usize,
    output_columns: usize,
    branches: usize,
    key_entry: &dyn Fn(usize, usize, IntExpr) -> Result<Mat, RnsBggError>,
    companion_key: Option<&dyn Fn(IntExpr, IntExpr) -> Result<RnsBggMatrix, RnsBggError>>,
    companion: Option<&dyn Fn(IntExpr, IntExpr) -> Result<RnsBggRow, RnsBggError>>,
    public_rows: Option<(usize, &dyn Fn() -> Result<Mat, RnsBggError>)>,
) -> Result<Vec<Mat>, RnsBggError> {
    if companion_key.is_none() && companion.is_none() {
        return Err(RnsBggError::Binding("a companion loop accumulates no row"));
    }
    let ring = parameters.ring(level)?;
    let current = parameters.level(level)?;
    let base = public_gadget_base(current.base_bits())?;
    let digits = current.modulus_digits();
    let first_row = public_rows.as_ref().map_or(0, |(rows, _)| *rows);
    if first_row > digits {
        return Err(RnsBggError::Binding("public digit rows exceed one entry's digits"));
    }
    let digit_rows = 2 * parameters.component_columns(level)? - first_row;
    let block = 2 * output_columns;
    let schema = |_| mxx_dsl::DslError::Schema;
    let sums = 2 * usize::from(companion_key.is_some()) + usize::from(companion.is_some());
    let mut rows = vec![ring.zero((1, block)); sums * branches];
    // The public rows' keys `A_{:,a} Dec(top)_{a,:}`: the top row is decomposed once and each
    // of its digit rows scales one key entry.
    if let (Some((count, top)), true) = (&public_rows, companion_key.is_some()) {
        let decomposition = top()?.decompose(base, digits).centered_rebase(&ring);
        let keys = mxx_dsl::iterate(
            *count,
            vec![ring.zero((1, block)); 2 * branches],
            |a, keys: Vec<Mat>| {
                let a = a.expression()?;
                let digit = unit_row(&ring, digits, a.clone()).mul_small_rhs(decomposition.clone());
                keys.into_iter()
                    .enumerate()
                    .map(|(r, key)| {
                        Ok(key +
                            key_entry(r / 2, r % 2, a.clone()).map_err(schema)? * digit.clone())
                    })
                    .collect()
            },
        )?;
        for (branch, key) in keys.chunks(2).enumerate() {
            rows[branch * sums..branch * sums + 2].clone_from_slice(key);
        }
    }
    Ok(mxx_dsl::iterate(digit_rows, rows, |row, rows: Vec<Mat>| {
        let a = (row.expression()? + IntExpr::constant(first_row)).canonicalize();
        let digits = (0..branches)
            .map(|branch| {
                let u0 = key_entry(branch, 0, a.clone())?.decompose(base, digits);
                let u1 = key_entry(branch, 1, a.clone())?.decompose(base, digits);
                Ok((u0, u1))
            })
            .collect::<Result<Vec<_>, RnsBggError>>()
            .map_err(schema)?;
        let read = |j: IntExpr| companion.map(|companion| companion(a.clone(), j)).transpose();
        // The inner loop accumulates into the outer rows directly (no per-row scratch sums).
        // Each inner iteration reads the next companion (the first again after the last) and
        // carries it, so that load overlaps this iteration's work.
        let mut initial = rows;
        if let Some((left, right)) = read(IntExpr::constant(0)).map_err(schema)? {
            initial.extend([left, right]);
        }
        let mut rows = mxx_dsl::iterate(block, initial, |j, mut carried: Vec<Mat>| {
            let j = j.expression()?;
            let next = IntExpr::Rem(
                Box::new(j.clone() + IntExpr::constant(1)),
                Box::new(IntExpr::constant(block)),
            )
            .canonicalize();
            let key =
                companion_key.map(|key| key(a.clone(), j.clone())).transpose().map_err(schema)?;
            let current = if let Some((left, right)) = read(next).map_err(schema)? {
                let current = carried.split_off(sums * branches);
                carried.extend([left, right]);
                Some((current[0].clone(), current[1].clone()))
            } else {
                None
            };
            let mut terms = Vec::with_capacity(sums * branches);
            for (u0, u1) in &digits {
                let act = |(left, right): &RnsBggRow| {
                    left.clone().mul_small_rhs(u0.clone()) + right.clone().mul_small_rhs(u1.clone())
                };
                if let Some((top, bottom)) = &key {
                    terms.extend([act(top), act(bottom)]);
                }
                if let Some(current) = &current {
                    terms.push(act(current));
                }
            }
            let unit = unit_row(&ring, block, j);
            for (row, term) in carried.iter_mut().zip(terms) {
                *row = row.clone() + term * unit.clone();
            }
            Ok(carried)
        })?;
        rows.truncate(sums * branches);
        Ok(rows)
    })?)
}

/// `row Dec(matrix)` for every row of `rows`, one column at a time: column
/// `j` of `matrix` (a `2 x m_(i+1)` matrix at `decomposition_level` whose
/// components have `columns` columns each) is
/// sliced before it is decomposed, so only its `m_i` digits are held, never
/// the whole `m_i x m_(i+1)` decomposition. Each row is `1 x m_i` at
/// `evaluation_level`; the results are `1 x m_(i+1)`.
pub(crate) fn column_action(
    parameters: &RnsBggParameters,
    evaluation_level: usize,
    decomposition_level: usize,
    matrix: &RnsBggMatrix,
    columns: usize,
    rows: Vec<Mat>,
) -> Result<Vec<Mat>, RnsBggError> {
    let ring = parameters.ring(evaluation_level)?;
    let decomposition = parameters.level(decomposition_level)?;
    let base = public_gadget_base(decomposition.base_bits())?;
    let digits = decomposition.modulus_digits();
    let width = 2 * columns;
    let [top, bottom] = [&matrix.0, &matrix.1].map(join_row);
    Ok(mxx_dsl::iterate(width, vec![ring.zero((1, width)); rows.len()], |j, sums: Vec<Mat>| {
        let j = j.expression()?;
        let column = Mat::concat(
            mxx_ir_core::node::ConcatAxis::Rows,
            vec![row_entry(&top, j.clone()), row_entry(&bottom, j.clone())],
        )
        .decompose(base, digits)
        .centered_rebase(&ring);
        let unit = unit_row(&ring, width, j);
        Ok(sums
            .into_iter()
            .zip(&rows)
            .map(|(sum, row)| sum + row.clone().mul_small_rhs(column.clone()) * unit.clone())
            .collect())
    })?)
}

/// A lazy column action: decompose only the selected source column inside
/// a backend-scheduled parallel loop, sharing its digits across all acted rows.
/// The two source rows remain separate, avoiding a full concatenated left operand.
#[derive(Clone)]
pub(crate) struct ColumnDecomposition {
    entries: RnsBggRow,
    ring: Ring,
    base: u64,
    digits: usize,
    columns: usize,
}

/// Validate and retain the source of a gadget action without materializing its
/// full quadratic digit matrix. Production consumers lower column work through
/// `parallel_component_sum`, so wave width bounds concurrent decompositions.
pub(crate) fn compact_decompose_columns(
    parameters: &RnsBggParameters,
    evaluation_level: usize,
    decomposition_level: usize,
    matrix: RnsBggMatrix,
) -> Result<(ColumnDecomposition, ColumnDecomposition), RnsBggError> {
    let evaluation_ring = parameters.ring(evaluation_level)?;
    let evaluation = resolve_ring(evaluation_ring.as_ref())?;
    let decomposition = parameters.level(decomposition_level)?;
    let decomposition_ring = resolve_ring(parameters.ring(decomposition_level)?.as_ref())?;
    for entry in [&matrix.0.0, &matrix.0.1, &matrix.1.0, &matrix.1.1] {
        if concrete_ring(entry)? != decomposition_ring {
            return Err(RnsBggError::Parameters(
                "compact action matrix does not match its decomposition ring",
            ));
        }
    }
    if evaluation.modulus() < decomposition_ring.modulus() {
        return Err(RnsBggError::Parameters(
            "evaluation modulus must contain the decomposition modulus",
        ));
    }
    let base = 1u64
        .checked_shl(decomposition.base_bits())
        .ok_or(RnsBggError::Parameters("decomposition base overflow"))?;
    let ((top_left, top_right), (bottom_left, bottom_right)) = matrix;
    let column = |top: Mat, bottom: Mat| {
        let columns = top
            .matrix_type()
            .columns
            .evaluate(&Default::default())
            .ok()
            .and_then(|columns| columns.to_usize())
            .ok_or(RnsBggError::Parameters("column action needs a fixed width"))?;
        if top.matrix_type() != bottom.matrix_type() {
            return Err(RnsBggError::Parameters("column action source shapes differ"));
        }
        Ok(ColumnDecomposition {
            entries: (top, bottom),
            ring: evaluation_ring.clone(),
            base,
            digits: decomposition.modulus_digits(),
            columns,
        })
    };
    Ok((column(top_left, bottom_left)?, column(top_right, bottom_right)?))
}

impl RightAction for ColumnDecomposition {
    /// Both column actions in one loop over their `2c` columns: column `j < c` of `first`,
    /// then column `j - c` of `second`. Each loop member reads the rows, so a chain of products
    /// computes both blocks of every product together instead of as two independent chains
    /// (which a consumer-ordered lowering would run one after the other, keeping every row
    /// operand live from its use in the first chain to its use in the second).
    fn right_multiply_rows_pair(first: Self, second: Self, rows: Vec<RnsBggRow>) -> Vec<RnsBggRow> {
        if first.columns != second.columns ||
            first.base != second.base ||
            first.digits != second.digits
        {
            return first
                .right_multiply_rows(rows.clone())
                .into_iter()
                .zip(second.right_multiply_rows(rows))
                .collect();
        }
        let columns = first.columns;
        let sums = refresh::parallel_component_sum(2 * columns, |index| {
            let index =
                index.expression().map_err(|error| RnsBggError::Graph(error.to_string()))?;
            let block = mxx_dsl::Int::evaluate(
                IntExpr::FloorDiv(Box::new(index.clone()), Box::new(columns.into())).canonicalize(),
            );
            let column = (index.clone() % columns).canonicalize();
            let digits = |left: &Mat, right: &Mat| -> Result<mxx_dsl::SmallMatrix, RnsBggError> {
                let entry = mxx_dsl::select(
                    block.clone(),
                    vec![row_entry(left, column.clone()), row_entry(right, column.clone())],
                )
                .map_err(|error| RnsBggError::Graph(error.to_string()))?;
                Ok(entry.decompose(first.base, first.digits).centered_rebase(&first.ring))
            };
            let top = digits(&first.entries.0, &second.entries.0)?;
            let bottom = digits(&first.entries.1, &second.entries.1)?;
            let mut place = column_placement(2 * columns, &index);
            Ok(rows
                .iter()
                .map(|(left, right)| {
                    let product = left.clone().mul_small_rhs(top.clone()) +
                        right.clone().mul_small_rhs(bottom.clone());
                    place(product)
                })
                .collect())
        })
        .expect("validated column action");
        sums.iter().map(|row| split_row(row, columns)).collect()
    }

    fn right_multiply(self, lhs: Mat) -> Mat {
        let left = lhs.clone().slice(
            None,
            Some(mxx_ir_core::node::IndexRange {
                start: IntExpr::constant(0),
                end: IntExpr::constant(self.digits),
            }),
        );
        let right = lhs.slice(
            None,
            Some(mxx_ir_core::node::IndexRange {
                start: IntExpr::constant(self.digits),
                end: IntExpr::constant(2 * self.digits),
            }),
        );
        self.right_multiply_rows(vec![(left, right)]).pop().expect("one acted row")
    }

    fn right_multiply_rows(self, rows: Vec<RnsBggRow>) -> Vec<Mat> {
        refresh::parallel_component_sum(self.columns, |index| {
            let index =
                index.expression().map_err(|error| RnsBggError::Graph(error.to_string()))?;
            let digits = |entry: &Mat| {
                row_entry(entry, index.clone())
                    .decompose(self.base, self.digits)
                    .centered_rebase(&self.ring)
            };
            let (top, bottom) = (digits(&self.entries.0), digits(&self.entries.1));
            let mut place = column_placement(self.columns, &index);
            Ok(rows
                .iter()
                .map(|(left, right)| {
                    let product = left.clone().mul_small_rhs(top.clone()) +
                        right.clone().mul_small_rhs(bottom.clone());
                    place(product)
                })
                .collect())
        })
        .expect("validated column action")
    }
}

/// Apply each right action to the same rows. Lazy column actions preserve
/// separate row blocks and share one column's digits across every result.
pub(crate) fn multiply_rows_by_columns<D: RightAction>(
    rows: Vec<RnsBggRow>,
    columns: (D, D),
) -> Vec<RnsBggRow> {
    let (first, second) = columns;
    D::right_multiply_rows_pair(first, second, rows)
}

/// A key-only matrix product under stacked column decompositions, for the public-key
/// lowerings of preprocessing and obfuscation (no row enters it).
pub(crate) fn multiply_public_by_columns<D: RightAction>(
    matrix: RnsBggMatrix,
    columns: (D, D),
) -> RnsBggMatrix {
    let mut rows = multiply_rows_by_columns(vec![matrix.0, matrix.1], columns).into_iter();
    (rows.next().expect("two key rows"), rows.next().expect("two key rows"))
}

/// Apply one action to an encoding's key and row in one product: every column is decomposed
/// once for the two key rows and the encoded row. The key keeps the value of
/// [`multiply_public_by_columns`], but not its subgraph: a separate key product would read the
/// column sources in the key's chain and again in the row's, which a graph that orders every key
/// before the rows (the postorder of an evaluation that outputs its keys first) keeps live
/// between the two.
pub(crate) fn multiply_row_and_public_by_columns<D: RightAction>(
    row: RnsBggRow,
    matrix: RnsBggMatrix,
    columns: (D, D),
) -> (RnsBggRow, RnsBggMatrix) {
    let mut rows = multiply_rows_by_columns(vec![matrix.0, matrix.1, row], columns).into_iter();
    let key = (rows.next().expect("two key rows"), rows.next().expect("two key rows"));
    (rows.next().expect("one encoding row"), key)
}

/// Entry-wise rebase for the independent decomposition test oracle.
#[cfg(test)]
pub(crate) fn centered_rebase_compact(value: RnsBggDigits, ring: &Ring) -> RnsBggDecomposition {
    (
        (value.0.0.centered_rebase(ring), value.0.1.centered_rebase(ring)),
        (value.1.0.centered_rebase(ring), value.1.1.centered_rebase(ring)),
    )
}

fn validate_public_alignment_entry(
    parameters: &RnsBggParameters,
    source_level: usize,
    entry: &Mat,
) -> Result<(), RnsBggError> {
    let expected = parameters.ring(source_level)?.matrix_type((
        1,
        parameters.key_component_columns(
            source_level,
            crate::program::AttributeKnowledge::PublicPayload,
        )?,
    ));
    if entry.matrix_type() == &expected {
        Ok(())
    } else {
        Err(RnsBggError::Binding("public alignment operand shape mismatch"))
    }
}

/// Apply one shared public alignment action to both encoding-row components.
pub(crate) fn apply_public_alignment_row(
    parameters: &RnsBggParameters,
    source_level: usize,
    target_level: usize,
    row: RnsBggRow,
) -> Result<RnsBggRow, RnsBggError> {
    validate_public_alignment_entry(parameters, source_level, &row.0)?;
    validate_public_alignment_entry(parameters, source_level, &row.1)?;
    let Some(action) = parameters.public_alignment_action(source_level, target_level)? else {
        return Ok(row);
    };
    let aligned = (row.0.mul_small_rhs(action.clone()), row.1.mul_small_rhs(action));
    checked_mod_down_encoding(aligned, &parameters.ring(target_level)?)
}

/// Apply one shared public alignment action to every component of a public
/// matrix.  The same `H` is cloned only as an immutable graph handle; no
/// component receives a separately generated action.
pub(crate) fn apply_public_alignment_matrix(
    parameters: &RnsBggParameters,
    source_level: usize,
    target_level: usize,
    matrix: RnsBggMatrix,
) -> Result<RnsBggMatrix, RnsBggError> {
    validate_public_alignment_entry(parameters, source_level, &matrix.0.0)?;
    validate_public_alignment_entry(parameters, source_level, &matrix.0.1)?;
    validate_public_alignment_entry(parameters, source_level, &matrix.1.0)?;
    validate_public_alignment_entry(parameters, source_level, &matrix.1.1)?;
    let Some(action) = parameters.public_alignment_action(source_level, target_level)? else {
        return Ok(matrix);
    };
    let aligned = (
        (matrix.0.0.mul_small_rhs(action.clone()), matrix.0.1.mul_small_rhs(action.clone())),
        (matrix.1.0.mul_small_rhs(action.clone()), matrix.1.1.mul_small_rhs(action)),
    );
    checked_mod_down_public(aligned, &parameters.ring(target_level)?)
}

/// A bounded right operand of a matrix product.
///
/// Raw gadget digits multiply as a preimage; digits rebased into another
/// ring multiply as an ordinary bounded matrix.
pub(crate) trait RightAction: Clone {
    fn right_multiply(self, lhs: Mat) -> Mat;

    /// The rows acted on by `first` and by `second`, side by side: row `i` of the result is
    /// `(first(rows[i]), second(rows[i]))`.
    fn right_multiply_rows_pair(first: Self, second: Self, rows: Vec<RnsBggRow>) -> Vec<RnsBggRow> {
        first
            .right_multiply_rows(rows.clone())
            .into_iter()
            .zip(second.right_multiply_rows(rows))
            .collect()
    }

    /// Default dense contraction; lazy column actions override this to avoid
    /// stacking and concatenating full-width rows before decomposition.
    fn right_multiply_rows(self, rows: Vec<RnsBggRow>) -> Vec<Mat> {
        let heights = rows.iter().map(|(a, _)| a.matrix_type().rows.clone()).collect::<Vec<_>>();
        let (lefts, rights): (Vec<_>, Vec<_>) = rows.into_iter().unzip();
        let stack = |values: Vec<Mat>| match <[Mat; 1]>::try_from(values) {
            Ok([value]) => value,
            Err(values) => Mat::concat(mxx_ir_core::node::ConcatAxis::Rows, values),
        };
        let both =
            Mat::concat(mxx_ir_core::node::ConcatAxis::Columns, vec![stack(lefts), stack(rights)]);
        let value = self.right_multiply(both);
        if heights.len() == 1 {
            return vec![value];
        }
        let mut start = IntExpr::constant(0);
        heights
            .into_iter()
            .map(|height| {
                let end = (start.clone() + height).canonicalize();
                let range =
                    mxx_ir_core::node::IndexRange { start: start.clone(), end: end.clone() };
                start = end;
                value.clone().slice(Some(range), None)
            })
            .collect()
    }
}

impl RightAction for Preimage {
    fn right_multiply(self, lhs: Mat) -> Mat {
        lhs.mul_small_rhs(self)
    }
}

impl RightAction for SmallMatrix {
    fn right_multiply(self, lhs: Mat) -> Mat {
        lhs.mul_small_rhs(self)
    }
}

/// `row * rhs` for every row of `rows`, each a pair of blocks. Each right
/// factor multiplies all rows at once, stacked, so every factor has one use:
/// the rows' later consumers never keep a factor, which is as large as the
/// product's column count squared, alive after its products.
#[cfg(test)]
pub(crate) fn multiply_rows_action<D: RightAction>(
    rows: Vec<RnsBggRow>,
    rhs: ((D, D), (D, D)),
) -> Vec<RnsBggRow> {
    let ((u, v), (w, x)) = rhs;
    if let [(a, b)] = rows.as_slice() {
        let (a, b) = (a.clone(), b.clone());
        return vec![(
            u.right_multiply(a.clone()) + w.right_multiply(b.clone()),
            v.right_multiply(a) + x.right_multiply(b),
        )];
    }
    let heights = rows.iter().map(|(a, _)| a.matrix_type().rows.clone()).collect::<Vec<_>>();
    let (lefts, rights): (Vec<_>, Vec<_>) = rows.into_iter().unzip();
    let left = Mat::concat(mxx_ir_core::node::ConcatAxis::Rows, lefts);
    let right = Mat::concat(mxx_ir_core::node::ConcatAxis::Rows, rights);
    let split = |value: Mat| {
        let mut start = IntExpr::constant(0);
        heights
            .iter()
            .map(|height| {
                let end = (start.clone() + height.clone()).canonicalize();
                let range =
                    mxx_ir_core::node::IndexRange { start: start.clone(), end: end.clone() };
                start = end;
                value.clone().slice(Some(range), None)
            })
            .collect::<Vec<_>>()
    };
    let first = split(u.right_multiply(left.clone()) + w.right_multiply(right.clone()));
    let second = split(v.right_multiply(left) + x.right_multiply(right));
    first.into_iter().zip(second).collect()
}

/// `lhs * rhs` for 2x2 matrices of blocks.
#[cfg(test)]
pub(crate) fn multiply_public_action<D: RightAction>(
    lhs: RnsBggMatrix,
    rhs: ((D, D), (D, D)),
) -> RnsBggMatrix {
    let (top, bottom) = lhs;
    let mut rows = multiply_rows_action(vec![top, bottom], rhs).into_iter();
    let top = rows.next().expect("two rows");
    (top, rows.next().expect("two rows"))
}

/// Whether a ModDown of `entry` into `destination` is the identity. Upward
/// switches and destinations outside the source basis are rejected.
fn validate_mod_down_entry(entry: &Mat, destination: &ConcreteRing) -> Result<bool, RnsBggError> {
    let source = concrete_ring(entry)?;
    if &source == destination {
        return Ok(true);
    }
    if destination.crt_depth() >= source.crt_depth() {
        return Err(RnsBggError::Parameters("modulus switch cannot increase modulus"));
    }
    if !destination.crt_moduli().iter().all(|prime| source.crt_moduli().contains(prime)) {
        return Err(RnsBggError::Parameters("destination modulus must divide source"));
    }
    Ok(false)
}

fn checked_mod_down_matrix(
    value: RnsBggMatrix,
    destination: &Ring,
) -> Result<RnsBggMatrix, RnsBggError> {
    let entries = [&value.0.0, &value.0.1, &value.1.0, &value.1.1];
    let source = concrete_ring(entries[0])?;
    if entries[1..]
        .iter()
        .map(|entry| concrete_ring(entry))
        .collect::<Result<Vec<_>, _>>()?
        .iter()
        .any(|entry| *entry != source)
    {
        return Err(RnsBggError::Parameters("matrix entries have incompatible source moduli"));
    }
    let target = resolve_ring(destination.as_ref())?;
    if validate_mod_down_entry(entries[0], &target)? {
        return Ok(value);
    }
    Ok(map_matrix(value, |entry| entry.block_mod_switch(destination, 1)))
}

fn checked_mod_down_row(value: RnsBggRow, destination: &Ring) -> Result<RnsBggRow, RnsBggError> {
    let source = concrete_ring(&value.0)?;
    if concrete_ring(&value.1)? != source {
        return Err(RnsBggError::Parameters("row entries have incompatible source moduli"));
    }
    let target = resolve_ring(destination.as_ref())?;
    if validate_mod_down_entry(&value.0, &target)? {
        return Ok(value);
    }
    Ok(map_row(value, |entry| entry.block_mod_switch(destination, 1)))
}

/// Checked public-role ModDown.  Equal physical moduli return the original
/// graph nodes; upward conversion and non-exact drops fail before graph
/// construction.
pub(crate) fn checked_mod_down_public(
    value: RnsBggMatrix,
    destination: &Ring,
) -> Result<RnsBggMatrix, RnsBggError> {
    checked_mod_down_matrix(value, destination)
}

/// Checked encoding-role ModDown with the same source/target policy as public
/// matrices.
pub(crate) fn checked_mod_down_encoding(
    value: RnsBggRow,
    destination: &Ring,
) -> Result<RnsBggRow, RnsBggError> {
    checked_mod_down_row(value, destination)
}

/// Existing graph callers use this infallible boundary after their enclosing
/// validation.  Keep the error visible as a panic rather than constructing an
/// invalid upward or non-exact switch node.
pub(crate) fn mod_down_public(value: RnsBggMatrix, destination: &Ring) -> RnsBggMatrix {
    checked_mod_down_public(value, destination)
        .unwrap_or_else(|error| panic!("invalid public modulus switch: {error}"))
}

pub(crate) fn mod_down_encoding(value: RnsBggRow, destination: &Ring) -> RnsBggRow {
    checked_mod_down_encoding(value, destination)
        .unwrap_or_else(|error| panic!("invalid encoding modulus switch: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mxx_dsl::GraphValue;
    use mxx_ir_core::IntExpr;
    use num_traits::One;

    /// A scaled public product divides its LHS payload by `2^k` inside the decomposition: the
    /// encodings of `2^k X^a` (scale `k`) times `X^b` decode to `X^(a + b)`, not to
    /// `2^k X^(a + b)`, also when chained on a scaled product's output; a monomial shift by `n`
    /// negates.
    /// The noise simulator multiplies the RHS of a scaled public product by the normalized LHS
    /// payload: unit gain on the RHS error and payload envelope, while an unscaled product of
    /// the same operands multiplies both by the LHS payload bound `8`.
    #[test]
    fn scaled_public_products_give_the_rhs_unit_noise_gain() {
        use crate::{
            program::{AttributeKnowledge, ExponentLutProgramBuilder, InputBinding, Operand},
            rns_bgg::{
                RnsBggDerivedWorkload, RnsBggNoiseBindings, RnsBggNoiseValue, RnsNoiseBuild,
            },
        };
        use num_bigint::BigInt;
        let mut builder = ExponentLutProgramBuilder::new();
        let lhs = builder.input(AttributeKnowledge::PublicPayload).unwrap();
        let rhs = builder.input(AttributeKnowledge::PublicPayload).unwrap();
        let scaled =
            builder.mul_public_scaled(Operand::Scalar(lhs), Operand::Scalar(rhs), 3).unwrap();
        let plain = builder.mul_public(Operand::Scalar(lhs), Operand::Scalar(rhs)).unwrap();
        let program =
            builder.finish(vec![Operand::Scalar(scaled), Operand::Scalar(plain)]).unwrap();
        let level = DCRTPolyParams::new(16, 4, 17, 4, None, None);
        let parameters = RnsBggParameters::new(vec![level], 1, 1).unwrap();
        let workload =
            RnsBggDerivedWorkload::from_program_with_parameters(&parameters, &program).unwrap();
        let sigma = bigdecimal::BigDecimal::from(4);
        let value = |source: &[u8], payload: i64| {
            RnsBggNoiseValue::sampled_encoding_sigma(&sigma, source, &[BigInt::from(payload)])
                .unwrap()
        };
        let lhs_value = value(b"scaled-lhs", 8);
        let rhs_value = value(b"scaled-rhs", 1);
        let bindings = RnsBggNoiseBindings::new(
            BTreeMap::from([
                (lhs, InputBinding::Scalar(lhs_value.clone())),
                (rhs, InputBinding::Scalar(rhs_value.clone())),
            ]),
            BTreeMap::new(),
        )
        .unwrap();
        let trace = crate::api::noise_simulate(
            &program,
            RnsNoiseBuild::new(&parameters, &program, &workload, &bindings).unwrap(),
            |_, outputs| Ok(outputs),
        )
        .unwrap();
        // Both products add the same LHS decomposition term to the RHS contribution.
        let (scaled, plain) = (&trace.outputs[0].bound, &trace.outputs[1].bound);
        let rhs_error = &rhs_value.bound.error;
        assert_eq!(scaled.payload_l1, rhs_value.bound.payload_l1);
        assert_eq!(plain.payload_l1, BigUint::from(8u8));
        assert!(scaled.error > *rhs_error);
        assert_eq!(&scaled.error - rhs_error, &plain.error - rhs_error * 8u8);
    }

    #[test]
    fn scaled_public_products_normalize_the_lhs_payload() {
        use crate::{
            program::{AttributeKnowledge, ExponentLutProgramBuilder, InputBinding, Operand},
            test_support::CpuLifecycle,
        };
        use mxx_backends::poly::{Poly, dcrt::poly::DCRTPoly};
        let level = DCRTPolyParams::new(16, 4, 17, 4, None, None);
        let monomial = |coefficient: i64, exponent: usize| {
            let rotation = DCRTPoly::const_rotate_poly(&level, exponent % 16);
            let rotation = if exponent % 32 >= 16 { -rotation } else { rotation };
            let scale =
                DCRTPoly::from_usize_to_constant(&level, coefficient.unsigned_abs() as usize);
            if coefficient < 0 { -(scale * rotation) } else { scale * rotation }
        };
        let mut builder = ExponentLutProgramBuilder::new();
        let lhs = builder.input(AttributeKnowledge::PublicPayload).unwrap();
        let rhs = builder.input(AttributeKnowledge::PublicPayload).unwrap();
        let second = builder.input(AttributeKnowledge::PublicPayload).unwrap();
        let first =
            builder.mul_public_scaled(Operand::Scalar(lhs), Operand::Scalar(rhs), 3).unwrap();
        let chained =
            builder.mul_public_scaled(Operand::Scalar(second), Operand::Scalar(first), 1).unwrap();
        let negated = builder
            .mul_small_constant(Operand::Scalar(rhs), vec![1], IntExpr::constant(16))
            .unwrap();
        let program = builder
            .finish(vec![
                Operand::Scalar(first),
                Operand::Scalar(chained),
                Operand::Scalar(negated),
            ])
            .unwrap();
        let plaintexts = BTreeMap::from([
            (lhs, InputBinding::Scalar(monomial(8, 3))),
            (rhs, InputBinding::Scalar(monomial(1, 5))),
            (second, InputBinding::Scalar(monomial(-2, 1))),
        ]);
        let mut run = CpuLifecycle::run(&program, &plaintexts, level.clone());
        assert!(run.verifies(&program, 0, &monomial(1, 8)));
        assert!(!run.verifies(&program, 0, &monomial(8, 8)), "the scale must be removed");
        assert!(run.verifies(&program, 1, &monomial(-1, 9)));
        assert!(!run.verifies(&program, 1, &monomial(1, 9)));
        assert!(run.verifies(&program, 2, &monomial(-1, 5)));
        assert!(!run.verifies(&program, 2, &monomial(1, 5)));
    }

    /// `k = floor(floor(q/t)/2^b) 2^b` with the largest admissible `b`
    /// (`t 2^b <= q/(32 t)`), so `0 <= r = q - t k < t 2^b` and
    /// `r <= q/(32 t)`; without an admissible `b`, `b = 0`; `t` above `q` is
    /// rejected.
    #[test]
    fn coefficient_output_scale_clears_low_bits_within_the_loss() {
        let wide = DCRTPolyParams::new(16, 3, 17, 4, None, None);
        let narrow = wide.select_modulus(&BigUint::from(wide.to_crt().0[0])).unwrap();
        let parameters = RnsBggParameters::new(vec![wide, narrow], 1, 1).unwrap();
        for (level, t) in [(0, 8u64), (0, 64), (1, 8), (1, 256)] {
            let q: BigUint = parameters.level(level).unwrap().modulus().as_ref().clone();
            let (k, r) = parameters.coefficient_output_scale(level, t).unwrap();
            let t_big = BigUint::from(t);
            assert_eq!(&t_big * &k + &r, q);
            let limit = &q / (&t_big * &t_big * 32u8);
            if limit.is_zero() {
                assert_eq!(k, &q / &t_big, "no admissible b: k = floor(q/t)");
                assert!(r < t_big);
            } else {
                let low_bits = limit.bits() - 1;
                assert_eq!(k.trailing_zeros().unwrap_or(0) >= low_bits, true);
                assert!(r < &t_big << low_bits);
                assert!(&r * &t_big * 32u8 <= q);
            }
        }
        let q = parameters.level(1).unwrap().modulus().as_ref().to_u64().unwrap();
        assert!(parameters.coefficient_output_scale(1, q + 1).is_err());
        assert!(parameters.coefficient_output_scale(1, 1).is_err());
    }

    /// The norms of `G^-1(k)` are those of the digits the runtime
    /// decomposition computes, and the digits reconstruct `k`.
    #[test]
    fn gadget_inverse_norms_match_the_runtime_decomposition() {
        use mxx_backends::{
            MemoryArtifactStore, authority::CpuExecution, backend::poly::cpu_backend, poly::Poly,
        };
        let level = DCRTPolyParams::new(16, 2, 17, 4, None, None);
        let parameters = RnsBggParameters::new(vec![level.clone()], 1, 1).unwrap();
        let q: BigUint = level.modulus().as_ref().clone();
        let ring = parameters.ring(0).unwrap();
        let columns = level.modulus_digits();
        let (scaled, _) = parameters.coefficient_output_scale(0, 12).unwrap();
        for k in [scaled, &q - 1u8, BigUint::from(12345u32)] {
            let action = parameters.output_action(0, &k).unwrap();
            let digits = action.clone().right_multiply(ring.identity(columns));
            let reconstruction = action.right_multiply(parameters.public_gadget(0).unwrap());
            let graph = mxx_dsl::DslContext::new("gadget-inverse-norms")
                .output("digits", digits)
                .unwrap()
                .output("reconstruction", reconstruction)
                .unwrap()
                .build()
                .unwrap();
            let mut execution = CpuExecution::new(cpu_backend([level.clone()]));
            let mut store = MemoryArtifactStore::default();
            let result = crate::api::execute_graph(
                crate::api::StageGraph::new(graph, BTreeMap::new(), BTreeMap::new()),
                &mxx_ir_core::ParamEnv::default(),
                &mut execution,
                &mut store,
                |_| Ok(()),
            )
            .unwrap();
            let download = |name: &str| {
                <CpuExecution as crate::api::StageExecution<MemoryArtifactStore>>::download_matrix(
                    &execution,
                    &result.outputs[name],
                )
                .unwrap()
            };
            let centered = |value: BigUint| {
                let value = BigInt::from(value);
                let q = BigInt::from(q.clone());
                if &value * 2u8 > q { value - q } else { value }
            };
            let digits = download("digits");
            let (mut l1, mut l2_squared) = (BigUint::zero(), BigUint::zero());
            for row in 0..columns {
                let digit = centered(digits.entry(row, 0).coeffs_biguints()[0].clone());
                l1 += digit.magnitude();
                l2_squared += digit.magnitude() * digit.magnitude();
            }
            assert_eq!(parameters.gadget_inverse_norms(0, &k).unwrap(), (l1, l2_squared));
            assert_eq!(download("reconstruction").entry(0, 0).coeffs_biguints()[0], k);
        }
    }

    #[test]
    fn parameter_drops_are_exact_and_terminal_is_one() {
        let high = DCRTPolyParams::new(16, 2, 17, 4, None, None);
        let low = high.select_modulus(&BigUint::from(high.to_crt().0[0])).unwrap();
        let parameters = RnsBggParameters::new(vec![high.clone(), low], 1, 2).unwrap();
        assert_eq!(
            parameters.scale(0).unwrap(),
            &(high.modulus().as_ref() / parameters.level(1).unwrap().modulus().as_ref())
        );
        assert_eq!(parameters.scale(1).unwrap(), &BigUint::one());
    }

    #[test]
    fn public_alignment_selects_nested_target_and_rejects_reverse_route() {
        let high = DCRTPolyParams::new(16, 3, 17, 4, None, None);
        let middle_modulus =
            high.to_crt().0[..2].iter().map(|prime| BigUint::from(*prime)).product::<BigUint>();
        let middle = high.select_modulus(&middle_modulus).unwrap();
        let low = high.select_modulus(&BigUint::from(high.to_crt().0[0])).unwrap();
        let parameters =
            RnsBggParameters::new(vec![high.clone(), middle.clone(), low.clone()], 1, 1).unwrap();

        let direct = parameters.public_alignment(0, 2).unwrap();
        assert_eq!(direct.source_level, 0);
        assert_eq!(direct.target_level, 2);
        assert_eq!(direct.ratio(), &(high.modulus().as_ref() / low.modulus().as_ref()));
        assert!(!direct.is_noop());
        let action = parameters.public_alignment_action(0, 2).unwrap().unwrap();
        assert_eq!(
            crate::test_support::modulus_of(action.matrix_type()),
            BigInt::from(high.modulus().as_ref().clone())
        );
        assert_eq!(
            action.matrix_type().rows,
            IntExpr::constant(BigInt::from(high.modulus_digits()))
        );
        assert_eq!(
            action.matrix_type().columns,
            IntExpr::constant(BigInt::from(low.modulus_digits()))
        );
        assert!(parameters.public_alignment(2, 0).is_err());
        assert_eq!(
            parameters
                .mul_public_target_level(0, 2, crate::program::AttributeKnowledge::PublicPayload)
                .unwrap(),
            2
        );
        assert_eq!(
            parameters
                .mul_public_target_level(2, 1, crate::program::AttributeKnowledge::PublicPayload)
                .unwrap(),
            2
        );
        assert_eq!(
            parameters
                .mul_public_target_level(0, 1, crate::program::AttributeKnowledge::PrivatePayload)
                .unwrap(),
            1
        );
        assert!(
            parameters
                .mul_public_target_level(1, 0, crate::program::AttributeKnowledge::PrivatePayload)
                .is_err()
        );
    }

    #[test]
    fn equal_levels_have_unit_drop() {
        let level = DCRTPolyParams::new(16, 2, 17, 4, None, None);
        let parameters = RnsBggParameters::new(vec![level.clone(), level], 1, 1).unwrap();
        assert_eq!(parameters.scale(0).unwrap(), &BigUint::one());
        assert_eq!(parameters.scale(1).unwrap(), &BigUint::one());
    }

    #[test]
    fn equal_physical_alignment_is_a_noop_and_upward_switch_is_rejected() {
        let level = DCRTPolyParams::new(16, 2, 17, 4, None, None);
        let parameters = RnsBggParameters::new(vec![level.clone(), level.clone()], 1, 1).unwrap();
        let alignment = parameters.public_alignment(0, 1).unwrap();
        assert!(alignment.is_noop());
        assert_eq!(alignment.ratio(), &BigUint::one());
        assert!(parameters.public_alignment_action(0, 1).unwrap().is_none());

        let ring = parameters.ring(0).unwrap();
        let entry = ring.input("equal-modulus-entry", (1, 1));
        let matrix = ((entry.clone(), entry.clone()), (entry.clone(), entry.clone()));
        let converted = checked_mod_down_public(matrix.clone(), &ring).unwrap();
        assert_eq!(converted.0.0.flatten(), matrix.0.0.flatten());
        let row = (entry.clone(), entry.clone());
        let converted_row = checked_mod_down_encoding(row.clone(), &ring).unwrap();
        assert_eq!(converted_row.0.flatten(), row.0.flatten());

        let low = level.select_modulus(&BigUint::from(level.to_crt().0[0])).unwrap();
        let low_ring = crate::test_support::ring_of(&low);
        let lower_entry = low_ring.input("upward-entry", (1, 1));
        let lower_matrix = (
            (lower_entry.clone(), lower_entry.clone()),
            (lower_entry.clone(), lower_entry.clone()),
        );
        assert!(matches!(
            checked_mod_down_public(lower_matrix, &ring),
            Err(RnsBggError::Parameters("modulus switch cannot increase modulus"))
        ));
        let lower_row = (lower_entry.clone(), lower_entry);
        assert!(matches!(
            checked_mod_down_encoding(lower_row, &ring),
            Err(RnsBggError::Parameters("modulus switch cannot increase modulus"))
        ));
    }

    #[test]
    fn key_component_columns_follow_attribute_knowledge() {
        let high = DCRTPolyParams::new(16, 2, 17, 4, None, None);
        let low = high.select_modulus(&BigUint::from(high.to_crt().0[0])).unwrap();
        let parameters = RnsBggParameters::new(vec![high.clone(), low.clone()], 1, 1).unwrap();
        assert_eq!(
            parameters
                .key_component_columns(0, crate::program::AttributeKnowledge::PublicPayload)
                .unwrap(),
            high.modulus_digits()
        );
        assert_eq!(
            parameters
                .key_component_columns(0, crate::program::AttributeKnowledge::PrivatePayload)
                .unwrap(),
            low.modulus_digits()
        );
    }

    #[test]
    fn parameter_chain_rejects_mismatched_gadget_bases() {
        let high = DCRTPolyParams::new(16, 2, 17, 4, None, None);
        let low = DCRTPolyParams::new(16, 1, 17, 2, Some(vec![high.to_crt().0[0]]), None);
        assert!(matches!(
            RnsBggParameters::new(vec![high, low], 1, 1),
            Err(RnsBggError::Parameters("incompatible ring or partial basis"))
        ));
    }

    /// Pool-prefix parameters: a 12-prime pool, the decoding level `q_L` of
    /// its first three primes and the plaintext level of its first prime.
    pub(crate) fn decoder_test_chain() -> (DCRTPolyParams, RnsBggParameters) {
        let pool = DCRTPolyParams::new(8, 12, 30, 15, None, None);
        let prefix = |depth: usize| {
            let modulus =
                pool.to_crt().0[..depth].iter().map(|prime| BigUint::from(*prime)).product();
            pool.select_modulus(&modulus).unwrap()
        };
        let parameters = RnsBggParameters::new(vec![prefix(3), prefix(1)], 1, 1).unwrap();
        (pool, parameters)
    }

    /// The smudge chain descends by `primes_per_drop` primes per smudge level
    /// to the decoding level; a repeated decoding level, a source without a
    /// plaintext level below it, or a declaration that does not smudge every
    /// coefficient, is rejected.
    #[test]
    fn decoder_smudge_parameters_descend_to_the_decoding_level_and_check_the_contract() {
        let (pool, parameters) = decoder_test_chain();
        let level = parameters.level(0).unwrap().clone();
        let mut builder = crate::program::ExponentLutProgramBuilder::new();
        let input = builder.input(crate::program::AttributeKnowledge::PrivatePayload).unwrap();
        let source = builder.finish(vec![crate::program::Operand::Scalar(input)]).unwrap();
        let (declaration, _) = crate::decoder::decoding::fixture::declaration(&source, input, 8, 1);
        let smudge = parameters.decoder_smudge_parameters(&declaration, &source, &pool, 1).unwrap();
        let smudge_level = RnsBggParameters::decoder_smudge_level(&declaration).unwrap();
        assert_eq!(smudge.levels().len(), smudge_level + 2);
        let depths = smudge.levels().iter().map(|entry| entry.to_crt().0.len()).collect::<Vec<_>>();
        assert_eq!(
            depths,
            (0..smudge_level + 2).map(|j| 3 + smudge_level + 1 - j).collect::<Vec<_>>()
        );
        assert_eq!(smudge.levels().last(), Some(&level));

        let repeated = RnsBggParameters::new(vec![level.clone(); smudge_level + 2], 1, 1).unwrap();
        assert!(matches!(
            parameters.validate_decoder_smudge_parameters(&repeated, &declaration, &source),
            Err(RnsBggError::Decoder(DecoderError::InvalidModulusRelation))
        ));
        let terminal = RnsBggParameters::new(vec![level], 1, 1).unwrap();
        assert!(matches!(
            terminal.decoder_smudge_parameters(&declaration, &source, &pool, 1),
            Err(RnsBggError::Decoder(DecoderError::InvalidModulusRelation))
        ));
        let (partial, _) = crate::decoder::decoding::fixture::declaration(&source, input, 4, 1);
        assert!(matches!(
            parameters.decoder_smudge_parameters(&partial, &source, &pool, 1),
            Err(RnsBggError::Decoder(DecoderError::InvalidSmudgeProgram))
        ));
    }

    #[test]
    fn zero_drop_retains_the_full_crt_depth() {
        for level in [0, 1, 63, usize::MAX] {
            assert_eq!(planned_crt_depth(level, 1, 0, 27, 1).unwrap(), 27);
        }
        assert!(planned_crt_depth(0, 0, 0, 27, 1).is_err());
        assert!(planned_crt_depth(0, 1, 0, 27, 0).is_err());
        assert!(planned_crt_depth(0, 1, 0, 1, 27).is_err());
    }

    #[test]
    fn planned_crt_depth_keeps_three_operation_windows() {
        let depths =
            (0..=7).map(|level| planned_crt_depth(level, 3, 1, 6, 2).unwrap()).collect::<Vec<_>>();
        assert_eq!(depths, vec![6, 6, 6, 5, 5, 5, 4, 4]);
        assert!(planned_crt_depth(0, 0, 1, 6, 2).is_err());
    }

    #[test]
    fn public_alignment_applies_one_action_to_rows_and_all_matrix_components() {
        let high = DCRTPolyParams::new(16, 2, 17, 4, None, None);
        let low = high.select_modulus(&BigUint::from(high.to_crt().0[0])).unwrap();
        let parameters = RnsBggParameters::new(vec![high.clone(), low.clone()], 1, 1).unwrap();
        let source_ring = parameters.ring(0).unwrap();
        let source_columns = high.modulus_digits();
        let entry = source_ring.input("alignment-source", (1, source_columns));
        let row = (entry.clone(), entry.clone());
        let aligned_row = apply_public_alignment_row(&parameters, 0, 1, row).unwrap();
        let target_type = parameters.ring(1).unwrap().matrix_type((1, low.modulus_digits()));
        assert_eq!(aligned_row.0.matrix_type(), &target_type);
        assert_eq!(aligned_row.1.matrix_type(), &target_type);

        let matrix = ((entry.clone(), entry.clone()), (entry.clone(), entry));
        let aligned_matrix = apply_public_alignment_matrix(&parameters, 0, 1, matrix).unwrap();
        for entry in
            [&aligned_matrix.0.0, &aligned_matrix.0.1, &aligned_matrix.1.0, &aligned_matrix.1.1]
        {
            assert_eq!(entry.matrix_type(), &target_type);
        }
    }

    /// A negated monomial plaintext `-X^k` is a valid negated rotation, and
    /// evaluates to `-X^k` together with `X^k` and a general polynomial.
    #[test]
    fn plaintext_constants_keep_negated_monomials_valid() {
        use mxx_backends::poly::{Poly, dcrt::poly::DCRTPoly};
        let level = DCRTPolyParams::new(16, 2, 17, 4, None, None);
        let ring = crate::test_support::ring_of(&level);
        let monomial = DCRTPoly::const_rotate_poly(&level, 5);
        let cases = [
            ("negated", -monomial.clone()),
            ("positive", monomial.clone()),
            ("general", monomial.clone() + DCRTPoly::const_rotate_poly(&level, 2)),
        ];
        let mut context = mxx_dsl::DslContext::new("plaintext-constants");
        for (name, value) in &cases {
            context = context.output(*name, plaintext_constant(&ring, value)).unwrap();
        }
        let graph = crate::test_support::validate(&context.build().unwrap());
        let result = crate::test_support::execute_cpu(&graph, [level], BTreeMap::new());
        for (name, value) in cases {
            assert_eq!(
                crate::test_support::full(&result.outputs[name]).entry(0, 0),
                value,
                "{name}"
            );
        }
    }

    #[test]
    fn public_gadget_rejects_shift_overflow() {
        assert!(matches!(
            public_gadget_base(u64::BITS),
            Err(RnsBggError::Parameters("public gadget base overflow"))
        ));
    }

    #[test]
    fn checked_modulus_conversion_handles_greater_equal_and_less() {
        use crate::test_support::{explicit_ring, modulus_of, primes};
        let primes = primes(4, 3, 17);
        let source_ring = explicit_ring(&primes, 4);
        let small_ring = explicit_ring(&primes[..2], 4);
        let source = source_ring.input("checked-modulus-source", (1, 1));
        let reduced = checked_modulus_convert(source.clone(), &small_ring).unwrap();
        let equal = checked_modulus_convert(source.clone(), &source_ring).unwrap();
        let less_source = small_ring.input("checked-modulus-less", (1, 1));
        let extended = checked_modulus_convert(less_source, &source_ring).unwrap();

        assert_eq!(modulus_of(reduced.matrix_type()), BigInt::from(primes[0]) * primes[1]);
        assert_eq!(equal.flatten(), source.flatten());
        assert_eq!(
            modulus_of(extended.matrix_type()),
            BigInt::from(primes[0]) * primes[1] * primes[2]
        );

        let graph = mxx_dsl::DslContext::new("checked-modulus-conversion")
            .transferred_output("reduced", reduced)
            .unwrap()
            .transferred_output("equal", equal)
            .unwrap()
            .transferred_output("extended", extended)
            .unwrap()
            .build()
            .unwrap();
        graph.validate(&mxx_ir_core::ParamEnv::default()).unwrap();
    }

    fn helper_test_parameters() -> RnsBggParameters {
        let high = DCRTPolyParams::new(16, 2, 17, 4, None, None);
        let low = high.select_modulus(&BigUint::from(high.to_crt().0[0])).unwrap();
        RnsBggParameters::new(vec![high.clone(), high, low], 1, 1).unwrap()
    }

    #[test]
    fn test_parameter_snapshot_rejects_live_graph_configuration() {
        let parameters = helper_test_parameters();
        let snapshot = serde_json::to_value(&parameters).unwrap();
        let restored: RnsBggParameters = serde_json::from_value(snapshot.clone()).unwrap();
        assert_eq!(serde_json::to_value(restored).unwrap(), snapshot);
        let bound = parameters.with_hash_domain(vec![mxx_dsl::Int::constant(1)]);
        assert!(serde_json::to_value(bound).unwrap_err().to_string().contains("bound graph"));
        let mut unbound = snapshot.clone();
        unbound.as_object_mut().unwrap().remove("hash_domain");
        assert!(serde_json::from_value::<RnsBggParameters>(unbound).is_ok());
        let mut invalid = snapshot;
        invalid["hash_domain"] = serde_json::json!([1]);
        assert!(serde_json::from_value::<RnsBggParameters>(invalid).is_err());
        let root = RnsBggRoot::new(helper_test_parameters().levels[0].clone(), rand::random());
        let snapshot = serde_json::to_value(&root).unwrap();
        let restored: RnsBggRoot = serde_json::from_value(snapshot.clone()).unwrap();
        assert_eq!(serde_json::to_value(restored).unwrap(), snapshot);
        assert!(
            serde_json::to_value(root.clone().with_domain(vec![mxx_dsl::Int::constant(1)]))
                .is_err()
        );
        let derived =
            root.with_derived_input("derived", std::sync::Arc::new(|_, _, _| unreachable!()));
        assert!(serde_json::to_value(derived).unwrap_err().to_string().contains("closures"));
        let mut invalid = snapshot;
        invalid["derived"] = serde_json::json!({"derived": null});
        assert!(serde_json::from_value::<RnsBggRoot>(invalid).is_err());
    }

    fn helper_test_program(depth: usize) -> crate::program::ExponentLutProgram {
        let mut builder = crate::program::ExponentLutProgramBuilder::new();
        let input = builder.input(crate::program::AttributeKnowledge::PrivatePayload).unwrap();
        let layout = crate::program::ExpLayout { stride_log2: 0, width_log2: 1 };
        let table = crate::program::LutTable::unary(
            2,
            layout,
            2,
            vec![0, 1],
            crate::program::LutOutputRepresentation::Exponent(layout),
        )
        .unwrap();
        builder.register_lut(table.clone()).unwrap();
        builder.register_lut(table).unwrap();
        let mut output = input;
        for lut in 0..depth {
            output = builder
                .lut(crate::program::Operand::Scalar(output), crate::program::LutId(lut as u32))
                .unwrap();
        }
        builder.finish(vec![crate::program::Operand::Scalar(output)]).unwrap()
    }

    #[test]
    fn projection_helper_keys_include_unused_luts_and_deduplicate() {
        let parameters = helper_test_parameters();
        let program = helper_test_program(0);
        let keys = canonical_lut_helper_keys(&parameters, &program.encryption_inputs()).unwrap();
        assert!(!keys.is_empty(), "an unused registered LUT is still in the projection");
        assert_eq!(keys.iter().filter(|(level, _)| *level == 0).count(), 2);
        assert_eq!(keys.iter().filter(|(level, _)| *level == 1).count(), 2);
        assert!(keys.iter().any(|(level, _)| *level == 0));
        assert!(keys.iter().any(|(level, _)| *level == 1));
    }

    #[test]
    fn projection_helper_keys_ignore_body_and_keep_equal_physical_levels_distinct() {
        let parameters = helper_test_parameters();
        let unused = helper_test_program(0);
        let used = helper_test_program(2);
        let unused_projection = unused.encryption_inputs();
        let used_projection = used.encryption_inputs();
        assert_eq!(
            canonical_lut_helper_keys(&parameters, &unused_projection).unwrap(),
            canonical_lut_helper_keys(&parameters, &used_projection).unwrap()
        );
        assert_eq!(
            encryption_projection_identity(
                &unused_projection,
                &mxx_ir_core::ParamEnv::default(),
                &parameters,
            )
            .unwrap(),
            encryption_projection_identity(
                &used_projection,
                &mxx_ir_core::ParamEnv::default(),
                &parameters,
            )
            .unwrap()
        );
        let keys = canonical_lut_helper_keys(&parameters, &unused_projection).unwrap();
        assert!(keys.contains(&(0, 1)));
        assert!(keys.contains(&(1, 1)));
    }

    #[test]
    fn stage_descriptors_are_distinct_compile_time_types() {
        use std::any::TypeId;

        assert_ne!(
            TypeId::of::<RnsBggPreprocessEncryptDescriptor>(),
            TypeId::of::<RnsBggPreprocessOnlineEvalDescriptor>()
        );
        assert_ne!(
            TypeId::of::<RnsBggPreprocessEncryptDescriptor>(),
            TypeId::of::<RnsBggEncryptionDescriptor>()
        );
        assert_ne!(
            TypeId::of::<RnsBggPreprocessOnlineEvalDescriptor>(),
            TypeId::of::<RnsBggEncryptionDescriptor>()
        );
    }
}

// Graph handles and derived-key closures belong to one live DSL context. Parameter
// snapshots may contain only unbound domains; reject instead of silently discarding them.
mod empty_graph_domain {
    pub fn serialize<S: serde::Serializer>(
        value: &[mxx_dsl::Int],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        if !value.is_empty() {
            return Err(serde::ser::Error::custom("cannot serialize a bound graph hash domain"));
        }
        serializer.collect_seq(std::iter::empty::<()>())
    }
    pub fn deserialize<'de, D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<mxx_dsl::Int>, D::Error> {
        let values = <Vec<serde::de::IgnoredAny> as serde::Deserialize>::deserialize(deserializer)?;
        if !values.is_empty() {
            return Err(serde::de::Error::custom("cannot deserialize a bound graph hash domain"));
        }
        Ok(Vec::new())
    }
}
mod empty_derived_roots {
    use super::DerivedRootKey;
    use std::collections::BTreeMap;
    pub fn serialize<S: serde::Serializer>(
        value: &BTreeMap<String, DerivedRootKey>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        if !value.is_empty() {
            return Err(serde::ser::Error::custom("cannot serialize derived root closures"));
        }
        serializer.collect_map(std::iter::empty::<(String, ())>())
    }
    pub fn deserialize<'de, D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<BTreeMap<String, DerivedRootKey>, D::Error> {
        let values = <BTreeMap<String, serde::de::IgnoredAny> as serde::Deserialize>::deserialize(
            deserializer,
        )?;
        if !values.is_empty() {
            return Err(serde::de::Error::custom("cannot deserialize derived root closures"));
        }
        Ok(BTreeMap::new())
    }
}
