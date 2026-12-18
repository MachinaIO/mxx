//! The Diamond iO 2 instance (spec §5–§8) on any stage executor: an obfuscation is one graph
//! ([`Dio2::obfuscate_with_hash_key`]) executed once into one artifact production, and an
//! evaluation is one graph ([`crate::Obfuscation::evaluate`]) that reads it.
//!
//! This module holds what both graphs share: the two kinds of the uniform step Program
//! ([`Kind`]), the root of every step ([`step_root`]), the graph inputs of the public data both
//! graphs read (the label matrix `A_0`, the function's step rows, the PRF coordinate tables), and
//! the integer data a Program instance of a step and chunk binds ([`Kind::data`]).
//!
//! Reading order:
//! - [`Dio2Function`], [`Dio2Parameters`], [`Dio2Obfuscation`], and [`Dio2`] define the inputs,
//!   arithmetic parameters, published material, and execution owner.
//! - [`Dio2::obfuscate_with_hash_key`] builds initial rows and per-step material, then executes one
//!   producing graph. Its local `rhs_values` and `instance` closures describe graph construction.
//! - [`Dio2::evaluate_chunks`] calls [`Dio2::evaluation_state`] to build the evaluation graph,
//!   executes it, and downloads the decoded integer. `evaluation_state` uses
//!   [`Dio2::evaluate_step`] for both refreshing steps and the final decoding step.
//! - [`Kind`] and the root/data helpers define the shared instance layout and hash domains.
//!   [`InputStorage`] publishes large integer input families and handles secret-input cleanup.
//!
//! Graph construction and execution are separate: DSL loops and closures below build operations;
//! the `api::execute_artifacts` and `api::execute_graph` calls submit the completed graphs.

use super::{
    Dio2Error, Failure, StreamingFunction,
    cost::{EvaluationWork, Invocation},
    step::{
        CHAIN_TAG, HASH_INPUT_TAG, HashInputLayout, NextPayloads, PRIVATE_TAG, PUBLIC_TAG,
        RefreshTarget, RootObject, STATE_TAG, StepProgram, XBITS_TAG, build_step, decoded_keys,
        hash_families, hash_input_payload, hash_input_row, helper_automorphism,
        helper_requirements, next_rows, output_key, output_plaintext, public_monomial,
        refresh_parts, root_key, xbits_exponent, xbits_key, xbits_row,
    },
};
use crate::Obfuscation;
use bigdecimal::BigDecimal;
use mxx_backends::{
    ArtifactKey, ArtifactPayload, ArtifactStore, RuntimeValue, SessionStore,
    poly::{PolyParams, dcrt::params::DCRTPolyParams},
};
use mxx_dsl::{DslContext, Family, FamilyType, Int, Leaf, Mat, Trapdoor};
use mxx_exponent_lut::{
    SparseLwrPrfProfile,
    api::{self, ApiError, GraphEmission, ProgramBuild, StageArtifacts, StageExecution},
    decoder::unmask::{sample_trapdoor, unmask_hint},
    program::{DataId, GraphFamily, InputBinding, split_deferred},
    refresh::{PrfSettings, TopReference},
    rns_bgg::{
        Key, PublicRow, RhsPlaintexts, RnsBggEncoding, RnsBggParameters, RnsBggPayloadSecret,
        RnsBggPreprocessOnlineEvalDescriptor, RnsBggRoot, RnsBggRow, RnsOnlineEvalBuild,
        RnsOutputUse, RnsPreprocessBuild, Row,
    },
};
use mxx_ir_core::{
    Graph, IntExpr, ParamEnv, ValidatedGraph,
    artifact::{
        ArtifactAvailability, ArtifactType, Manifest, ManifestArtifact, ProductionId, SpecHash,
    },
    encoding::IR_VERSION,
    node::ConcatAxis,
};
use rand::{Rng, SeedableRng, rngs::StdRng};
use sha2::{Digest, Sha256};
use std::{cell::RefCell, collections::BTreeMap, sync::Arc};

/// The obfuscator's input: a streaming function, its chunk `y_i` of every step, and the initial
/// state `z_0`.
#[derive(Clone)]
pub struct Dio2Function {
    pub function: StreamingFunction,
    pub y: Vec<Vec<bool>>,
    pub initial_state: usize,
}

/// The graph input of the initial state `z_0` (obfuscation).
pub const INITIAL_STATE_INPUT: &str = "dio2/initial-state";
/// The graph input of the initial labels `A_0[:, 0]`: `v` values in `[0, Q)` (both graphs).
pub const LABELS_INPUT: &str = "dio2/initial-labels";
/// The graph input of the initial chain value `h_0`: its `chain_bits` bits (both graphs).
pub const CHAIN_INPUT: &str = "dio2/initial-chain";
/// The fixed 16-byte domain tag of the label hash `G(h_i, x_i)`.
pub const LABEL_HASH_TAG: &[u8; 16] = b"mxx-dio2/labels\0";
/// The graph input of the obfuscator's bits, bit `b` of step `i` at `i obf_chunk_bits + b`
/// (obfuscation).
pub const Y_INPUT: &str = "dio2/y";
/// The graph input of the function's step rows, row `i` at `i width` (both graphs).
pub const STEP_DATA_INPUT: &str = "dio2/step-data";
/// The graph input of the evaluator's chunks, the little-endian value of step `i` at `i`
/// (evaluation).
pub const X_INPUT: &str = "dio2/x";
/// The obfuscation's step input `S_0` (row families and hint).
pub const INITIAL_OUTPUT: &str = "dio2/initial";
/// The shared public anchor `B`, published as a singleton family.
pub const ANCHOR_OUTPUT: &str = "dio2/anchor";
/// The evaluation's decoded final state.
pub const STATE_OUTPUT: &str = "dio2/state";

/// The graph input of the selector bits of bucket `bucket` of the PRF `role` of every chunk:
/// chunk `x`'s family at `x members ..` (obfuscation).
pub fn selector_input(role: &str, bucket: usize) -> String {
    format!("dio2/prf/{role}/{bucket}/selectors")
}

/// The graph input of the coordinate table of bucket `bucket` of the PRF `role` of every chunk,
/// laid out as [`selector_input`] (both graphs).
pub fn table_input(role: &str, bucket: usize) -> String {
    format!("dio2/prf/{role}/{bucket}/table")
}

/// The ring, the root modulus and its chain, the sparse-LWR PRF and the decoders of an
/// obfuscation.
///
/// - The root modulus `Q_0` is the product of `primes`, the modulus of every refreshed row; there
///   are no extension primes (spec §4.2).
/// - The chain has `levels` levels, every one of `Q_0`: the evaluation never drops a modulus, so
///   one Program per step serves every prime's decoder. The decoding level is `L = levels - 2`
///   (level `L + 1` holds the state gadget of `L`), and `Delta_l = 1` on every level but the last.
/// - The PRF of every sampler and smudge (`prf`) has its input modulus `Q` as the label modulus and
///   its LWR dimension `nu` as the number `v` of labels.
/// - The labels of the next step and the next chain value come from the label hash (`label_hash`,
///   spec §6.4).
#[derive(Clone, Debug)]
pub struct Dio2Parameters {
    pub ring_dimension: u32,
    pub crt_bits: usize,
    pub base_bits: u32,
    pub primes: Vec<u64>,
    pub levels: usize,
    pub prf: PrfSettings,
    /// The smudge digits `d` of every decoder (the smudge range is `P^d`).
    pub smudge_digits: usize,
    /// The width of the anchor trapdoor's Gaussian.
    pub trapdoor_sigma: u32,
    /// The width of the Static preprocessing ciphertexts' errors (zero for noise-free runs).
    pub encoding_error_sigma: BigDecimal,
    /// The label hash `(A_(i+1)[:, 0], h_(i+1)) = G(h_i, x_i)` of every refreshing step.
    pub label_hash: LabelHashSettings,
}

/// The counter-mode TurboSHAKE128 label hash of a refreshing step (spec §6.4): its message is
/// the chain value `h_i` of `chain_bits` bits followed by the evaluator chunk `x_i` (zero-padded
/// to whole bytes), and its stream gives the `v` next labels of `log2 Q` bits and then the next
/// chain value.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LabelHashSettings {
    /// The bits of the chain value `h_i`, a positive multiple of 8.
    pub chain_bits: usize,
    /// The rounds of the Keccak-p permutation: 12 (TurboSHAKE128) in production, fewer only in
    /// tests. Zero is a planning diagnostic without a label hash: each step refreshes its own
    /// labels and chain value unchanged, which is not a secure obfuscation (see
    /// [`Dio2Parameters::label_pass_through`]).
    pub rounds: usize,
}

impl LabelHashSettings {
    /// TurboSHAKE128 with a 256-bit chain value.
    pub const PRODUCTION: Self = Self {
        chain_bits: 256,
        rounds: mxx_exponent_lut::program_gadgets::turboshake128::TURBOSHAKE_ROUNDS,
    };
}

impl Dio2Parameters {
    /// Check the chain and the PRF against the ring.
    pub fn validate(&self) -> Result<(), Dio2Error> {
        let invalid = |reason| Err(Dio2Error::Parameters(reason));
        if self.levels < 3 {
            return invalid("the chain needs a decoding level and two levels after it");
        }
        if self.smudge_digits == 0 {
            return invalid("a decoder smudges with at least one digit");
        }
        if self.label_hash.chain_bits == 0 || self.label_hash.chain_bits % 8 != 0 {
            return invalid("the chain value has a positive whole number of bytes");
        }
        self.profile()?;
        Ok(())
    }

    /// The label hash of a refreshing step of a function with `eval_chunk_bits` evaluator bits.
    pub fn label_hash(
        &self,
        eval_chunk_bits: usize,
    ) -> Result<mxx_exponent_lut::program_gadgets::turboshake128::TurboShake128LabelHash, Dio2Error>
    {
        mxx_exponent_lut::program_gadgets::turboshake128::TurboShake128LabelHash::new(
            LABEL_HASH_TAG.to_vec(),
            self.label_hash.chain_bits / 8 + eval_chunk_bits.div_ceil(8),
            self.label_rows(),
            self.label_modulus().ilog2(),
            self.label_hash.chain_bits,
            self.ring_dimension as usize,
            // The pass-through diagnostic uses the hash's input layout only.
            self.label_hash.rounds.max(1),
        )
        .map_err(|_| Dio2Error::Parameters("the label hash does not fit the ring or one block"))
    }

    /// The parameters of the root modulus `Q_0`.
    pub fn pool(&self) -> Result<DCRTPolyParams, Dio2Error> {
        DCRTPolyParams::try_new(
            self.ring_dimension,
            self.primes.len(),
            self.crt_bits,
            self.base_bits,
            Some(self.primes.clone()),
            None,
        )
        .map_err(|_| Dio2Error::Parameters("the primes do not make a CRT basis"))
    }

    /// Every ring used by either graph: the root modulus and the output decoder's
    /// first-prime ring. Refresh recombination stays at the root modulus, but the final
    /// plaintext is modulus-switched into the single-prime ring before decoding.
    pub fn rings(&self) -> Result<Vec<DCRTPolyParams>, Dio2Error> {
        let mut rings = vec![self.pool()?];
        if self.primes.len() > 1 {
            rings.push(
                DCRTPolyParams::try_new(
                    self.ring_dimension,
                    1,
                    self.crt_bits,
                    self.base_bits,
                    Some(vec![self.primes[0]]),
                    None,
                )
                .map_err(|_| Dio2Error::Parameters("the output prime does not make a CRT basis"))?,
            );
        }
        Ok(rings)
    }

    /// The root of a step's chain under the step's root hash key `hash_key`.
    pub fn root(&self, hash_key: [u8; 32]) -> Result<RnsBggRoot, Dio2Error> {
        Ok(RnsBggRoot::new(self.pool()?, hash_key))
    }

    /// The columns `w_0` of a refreshed row: the digits of `Q_0`.
    pub fn columns(&self) -> Result<usize, Dio2Error> {
        Ok(self.pool()?.modulus_digits())
    }

    /// The decoding level `L`.
    pub fn decoding_level(&self) -> usize {
        self.levels - 2
    }

    /// The chain rooted at `root`, its Static preprocessing errors of width
    /// `encoding_error_sigma`.
    pub fn chain(&self, root: &RnsBggRoot) -> Result<RnsBggParameters, Dio2Error> {
        RnsBggParameters::new(vec![self.pool()?; self.levels], self.encoding_error_sigma.clone(), 1)
            .and_then(|parameters| parameters.with_root(root.clone()))
            .map_err(Dio2Error::from)
    }

    /// The index of `primes[prime]` in the basis of `Q_0`.
    pub fn prime_index(&self, prime: usize) -> Result<usize, Dio2Error> {
        self.pool()?
            .to_crt()
            .0
            .iter()
            .position(|tower| *tower == self.primes[prime])
            .ok_or(Dio2Error::Parameters("a prime is outside the basis"))
    }

    /// The refreshed format: level 0 and level 1 both of `Q_0`.
    pub fn reference(&self) -> TopReference {
        TopReference {
            top: self.primes.clone(),
            next: self.primes.clone(),
            ring_dimension: self.ring_dimension,
            base_bits: self.base_bits,
        }
    }

    /// The sparse-LWR profile of every PRF.
    pub fn profile(&self) -> Result<SparseLwrPrfProfile, Dio2Error> {
        self.prf
            .profile(self.ring_dimension as usize)
            .map_err(|_| Dio2Error::Parameters("the PRF does not fit the ring"))
    }

    /// The label modulus `Q` (the PRF's input modulus).
    pub fn label_modulus(&self) -> usize {
        self.prf.input_modulus
    }

    /// The number `v` of labels (the PRF's LWR dimension).
    pub fn label_rows(&self) -> usize {
        self.prf.lwr_dimension
    }

    /// The bits of the chain value `h_i`.
    pub fn chain_bits(&self) -> usize {
        self.label_hash.chain_bits
    }

    /// The public scale `4^(log2 Q)` of a label-hash label payload, as `2 log2 Q`.
    pub fn label_scale_log2(&self) -> u32 {
        if self.label_pass_through() { 0 } else { 2 * self.label_modulus().ilog2() }
    }

    /// Whether the step Programs carry the labels and chain value through unchanged instead of
    /// deriving them with the label hash (`label_hash.rounds == 0`): a planning diagnostic of
    /// everything but the hash, not a secure obfuscation.
    pub fn label_pass_through(&self) -> bool {
        self.label_hash.rounds == 0
    }

    /// The public scale `2^rounds` of a label-hash chain payload.
    pub fn chain_scale_log2(&self) -> u32 {
        self.label_hash.rounds as u32
    }
}

/// An obfuscation (spec §7): the production of the obfuscation graph (the step input `S_0`, the
/// shared anchor, and the Static preprocessing and anchor preimages of every step and chunk), the
/// Programs it was preprocessed for, and the public data the evaluation also reads.
pub struct Dio2Obfuscation {
    pub(crate) function: StreamingFunction,
    pub(crate) hash_key: [u8; 32],
    pub(crate) production: StageArtifacts<()>,
    pub(crate) refreshing:
        Option<StageArtifacts<(StepProgram, RnsBggPreprocessOnlineEvalDescriptor)>>,
    pub(crate) last: StageArtifacts<(StepProgram, RnsBggPreprocessOnlineEvalDescriptor)>,
    /// The public runtime inputs of both graphs: `A_0`, the step rows and the PRF tables (none
    /// in shape-only mode).
    pub(crate) public: BTreeMap<String, RuntimeValue>,
    pub(crate) input_storage: InputStorage,
    /// The label-hash parts and their descriptors, which the evaluation of the hash parts binds
    /// on views of [`Self::production`] (`None` without a refreshing step or with the pass-through
    /// diagnostic).
    pub(crate) hash: Option<super::hash::HashKeys>,
}

impl Dio2Obfuscation {
    /// The material of `kind`.
    pub(crate) fn material(
        &self,
        kind: Kind,
    ) -> Result<&StageArtifacts<(StepProgram, RnsBggPreprocessOnlineEvalDescriptor)>, Dio2Error>
    {
        match kind {
            Kind::Refreshing => {
                self.refreshing.as_ref().ok_or(Dio2Error::Input("a one-step function"))
            }
            Kind::Last => Ok(&self.last),
        }
    }

    /// The obfuscation's preprocessing of `kind` as the stage an online evaluation reads.
    pub(crate) fn preprocessing(
        &self,
        kind: Kind,
    ) -> Result<StageArtifacts<RnsBggPreprocessOnlineEvalDescriptor>, Dio2Error> {
        Ok(StageArtifacts::new(
            self.production.production().clone(),
            self.production.manifest().clone(),
            self.material(kind)?.descriptor().1.clone(),
            self.production.session().clone(),
        ))
    }
}

/// A Diamond iO 2 instance: its parameters and the executor and artifact store its graphs run
/// on, whose backend hosts every ring of [`Dio2Parameters::rings`]. It records the obfuscation
/// and evaluation graphs it ran ([`OBFUSCATE_STAGE`], [`EVALUATE_STAGE`]) and the stage of every
/// production, for the claim of a run ([`super::claim`]).
pub struct Dio2<E, S> {
    pub(crate) inputs_by_shape: bool,
    pub(crate) parameters: Dio2Parameters,
    pub(crate) execution: E,
    pub(crate) store: S,
    pub(crate) graphs: BTreeMap<String, Graph>,
    pub(crate) productions: BTreeMap<ProductionId, String>,
    record_work: bool,
    evaluation_work: Option<EvaluationWork>,
}

/// The stage name of the obfuscation graph.
pub const OBFUSCATE_STAGE: &str = "obfuscate";
/// The stage name of the evaluation graph.
pub const EVALUATE_STAGE: &str = "evaluate";
/// A step input: the row groups and the anchor hint.
type StepRows = (Vec<Family<RnsBggRow>>, Mat);

/// The order of recorded stages in a run: the obfuscation, then the evaluation.
pub(crate) fn stage_order(name: &str) -> (usize, usize) {
    match name {
        OBFUSCATE_STAGE => (0, 0),
        _ => (1, 0),
    }
}

/// A stage observer that records the validated graph as stage `stage` in `graphs`.
pub(crate) fn record<'a>(
    graphs: &'a mut BTreeMap<String, Graph>,
    stage: &str,
) -> impl FnOnce(&ValidatedGraph) -> Result<(), ApiError> + 'a {
    let stage = stage.to_owned();
    move |validated| {
        graphs.insert(stage, validated.source.clone());
        Ok(())
    }
}

impl<E: StageExecution<S>, S: SessionStore> Dio2<E, S> {
    /// An instance on `parameters` running on `execution` and `store`.
    pub fn new(parameters: Dio2Parameters, execution: E, store: S) -> Result<Self, Dio2Error> {
        parameters.validate()?;
        Ok(Self {
            inputs_by_shape: false,
            parameters,
            execution,
            store,
            graphs: BTreeMap::new(),
            record_work: false,
            evaluation_work: None,
            productions: BTreeMap::new(),
        })
    }

    pub fn parameters(&self) -> &Dio2Parameters {
        &self.parameters
    }

    /// Build graphs whose PRF keys, tables, labels, chunks and states are declared by shape
    /// only, for graph-only claims: no keys are generated and no value of these inputs is
    /// bound, so the graphs need external bindings before execution. Use only with an executor
    /// that records graphs without running them.
    pub fn with_inputs_by_shape(mut self) -> Self {
        self.inputs_by_shape = true;
        self
    }

    /// Record scalar PRF-output invocations on the actual frozen evaluation graph.
    /// Accounting follows retained producer provenance and adds no executable operations.
    /// This records work, not a GPU timing measurement; see [`EvaluationWork`].
    pub fn with_work_accounting(mut self) -> Self {
        self.record_work = true;
        self
    }

    /// Work from the most recently constructed evaluation when accounting is enabled.
    /// Its graph hash identifies the exact graph; this does not assert execution completion.
    pub fn evaluation_work(&self) -> Option<&EvaluationWork> {
        self.evaluation_work.as_ref()
    }

    /// The validated graph of stage `stage` this instance recorded.
    pub fn graph(&self, stage: &str) -> Option<&Graph> {
        self.graphs.get(stage)
    }
}

impl<E: StageExecution<S>, S: SessionStore> Obfuscation for Dio2<E, S> {
    type Function = Dio2Function;
    type Obfuscation = Dio2Obfuscation;
    type Input = Vec<Vec<bool>>;
    type Output = usize;
    type Error = Dio2Error;

    fn obfuscate(&mut self, function: &Self::Function) -> Result<Self::Obfuscation, Self::Error> {
        self.obfuscate_with_hash_key(function, rand::random())
    }

    fn evaluate(
        &mut self,
        obfuscation: &Self::Obfuscation,
        input: &Self::Input,
    ) -> Result<Self::Output, Self::Error> {
        self.evaluate_chunks(obfuscation, input)
    }
}

/// The secrets and public matrices of an obfuscation graph that every part reads.
struct Secrets {
    /// `t_bar`, uniform ternary.
    payload: Mat,
    /// `s_0 = (s_bar_0, 1)`, `s_bar_0` uniform binary.
    mask: RnsBggRow,
    /// The shared anchor trapdoor, kept as a singleton for member-wise publication.
    anchor: Family<Trapdoor>,
}

impl<E: StageExecution<S>, S: SessionStore> Dio2<E, S> {
    /// The obfuscation of `input` whose public matrices and namespaces are derived from
    /// `hash_key`: an obfuscation keyed by a fixed key builds the same graph on every run (its
    /// claim's export is reproducible); [`crate::Obfuscation::obfuscate`] samples the key.
    pub fn obfuscate_with_hash_key(
        &mut self,
        input: &Dio2Function,
        hash_key: [u8; 32],
    ) -> Result<Dio2Obfuscation, Dio2Error> {
        let function = &input.function;
        let steps = function.stream_length();
        if steps == 0 ||
            input.y.len() != steps ||
            input.y.iter().any(|chunk| chunk.len() != function.obf_chunk_bits) ||
            input.initial_state >= 1 << function.state_bits
        {
            return Err(Dio2Error::Input(
                "the obfuscator's chunks or state do not fit the function",
            ));
        }
        // 1. Validate the input above, then declare the uniform Programs, input storage,
        // and root domain shared by the entire obfuscation.
        let parameters = self.parameters.clone();
        let columns = parameters.columns()?;
        let helpers = helper_requirements(&parameters, function)?;
        let kinds = if steps > 1 { vec![Kind::Refreshing, Kind::Last] } else { vec![Kind::Last] };
        let programs = kinds
            .iter()
            .map(|kind| kind.program(&parameters, function, &helpers))
            .collect::<Result<Vec<_>, _>>()?;
        let input_storage = super::scheme::InputStorage::new(
            &hash_key,
            function,
            &kinds.iter().copied().zip(programs.iter()).collect::<Vec<_>>(),
            self.inputs_by_shape,
        );
        let root = parameters.root(derive(&hash_key, "root", &[]))?;
        // The keys of the label hash of every refreshing instance, inside the obfuscation graph.
        let hash_keys = self.hash_keys(function, &root, &hash_key)?;
        let hash_outputs = hash_keys
            .as_ref()
            .map(|hash| {
                Ok::<_, Dio2Error>((
                    hash.output(RefreshTarget::Labels)?,
                    hash.output(RefreshTarget::Chain)?,
                ))
            })
            .transpose()?;
        let mut runtime_inputs =
            hash_keys.as_ref().map(|hash| hash.runtime_inputs.clone()).unwrap_or_default();
        // 2. Declare shared secret samplers and the single anchor. These are graph values;
        // they are sampled when the producing graph executes.
        let secrets = {
            let ring = root.ring();
            let bound = super::preimage_bound(&parameters)?;
            let anchor = mxx_dsl::parallel(1usize, |_| {
                Ok(sample_trapdoor(
                    &ring,
                    mxx_ir_core::RealExpr::from(parameters.trapdoor_sigma),
                    1u64 << parameters.base_bits,
                    columns,
                    num_bigint::BigInt::from(bound.clone()),
                ))
            })?;
            Secrets {
                payload: ring.uniform_interval((1, 1), -1, 1),
                mask: (ring.uniform_interval((1, 1), 0, 1), ring.identity(1)),
                anchor,
            }
        };
        let error = |columns: usize| {
            let ring = root.ring();
            ring.uniform_interval((1, columns), 0, 1) - ring.uniform_interval((1, columns), 0, 1)
        };
        let mut runtime = BTreeMap::new();
        // Build S_0: root rows for private one, state, labels, chain bits, helpers, public
        // one, and the anchor hint. Keep each published family inside its existing DSL scope.
        let initial = {
            let ring = root.ring();
            let root = root.clone().with_domain(vec![Int::constant(0)]);
            let hash_key = root.hash_key_input();
            runtime.insert(
                root.hash_key_input_name(),
                RuntimeValue::Bytes(root.hash_key().as_slice().into()),
            );
            let s = &secrets.mask;
            let t = (secrets.payload.clone(), ring.identity(1));
            let labels = mxx_dsl::int_family_input(LABELS_INPUT, parameters.label_rows());
            let chain_bits = mxx_dsl::int_family_input(CHAIN_INPUT, parameters.chain_bits());
            let initial_state = mxx_dsl::DslContext::new("dio2-initial")
                .input::<Int>(INITIAL_STATE_INPUT, mxx_dsl::IntType)?;
            let prf_stride = parameters.profile()?.layout.stride();
            let state_stride = input.function.state_layout.stride();
            let monomial = |exponent: Int| ring.identity(1).multiply_monomial(exponent);
            let times = |value: Mat, row: &RnsBggRow| {
                (value.clone() * row.0.clone(), value * row.1.clone())
            };
            let failure = Failure::default();
            let encode = |object: RootObject, member: Option<Int>, target: (Mat, Mat)| {
                let key = root_key(&helpers, &root, hash_key.clone(), object, member)?;
                Ok(root.encode(&key, s, target, (error(columns), error(columns)))?)
            };
            // Even singleton outputs use the backend's streamed family publication:
            // retaining them as ordinary returns would keep S_0 alive during every
            // large refresh preimage. There is no application concurrency controller.
            let private = failure.finish(mxx_dsl::parallel(1usize, |_| {
                failure.keep(encode(RootObject::Private, None, times(ring.identity(1), &t)))
            }))?;
            let state = failure.finish(mxx_dsl::parallel(1usize, |_| {
                failure.keep(encode(
                    RootObject::State,
                    None,
                    times(monomial(initial_state.clone().mul(state_stride)), &t),
                ))
            }))?;
            let public = mxx_dsl::parallel(parameters.label_rows(), |member| {
                let entry = labels.at(member.clone());
                failure.keep(encode(
                    RootObject::Public,
                    Some(member),
                    times(monomial(entry.mul(prf_stride)), s),
                ))
            });
            let one = failure.finish(mxx_dsl::parallel(1usize, |_| {
                failure.keep(encode(
                    RootObject::Public,
                    Some(Int::constant(parameters.label_rows())),
                    times(ring.identity(1), s),
                ))
            }))?;
            // The chain bits `h_0[b]` as signs `X^(n h_0[b])` under the mask.
            let ring_dimension = parameters.ring_dimension as usize;
            let chain = mxx_dsl::parallel(parameters.chain_bits(), |member| {
                let bit = chain_bits.at(member.clone());
                failure.keep(encode(
                    RootObject::Chain,
                    Some(member),
                    times(monomial(bit.mul(ring_dimension)), s),
                ))
            });
            let helpers = mxx_dsl::parallel(helpers.len(), |member| {
                let sigma = helper_automorphism(&helpers, member.expression()?);
                let target = (s.0.clone().ring_automorphism(sigma.expression()?), ring.identity(1));
                failure.keep(encode(RootObject::Helper, Some(member), target))
            });
            let (public, chain, helpers) =
                (failure.finish(public)?, failure.finish(chain)?, failure.finish(helpers)?);
            let anchor_columns = super::anchor_columns(columns);
            let hint = mxx_dsl::parallel(1usize, |_| {
                Ok(unmask_hint(
                    Mat::concat(ConcatAxis::Columns, vec![s.0.clone(), s.1.clone()]),
                    secrets.anchor.public_matrices().at(Int::constant(0)),
                    error(anchor_columns),
                ))
            })?;
            let groups: Vec<_> = RootObject::ALL
                .into_iter()
                .map(|role| match role {
                    RootObject::Private => private.clone(),
                    RootObject::State => state.clone(),
                    RootObject::Public => public.clone(),
                    RootObject::Chain => chain.clone(),
                    RootObject::Helper => helpers.clone(),
                    RootObject::One => one.clone(),
                })
                .collect();
            (groups, hint)
        };
        runtime_inputs.extend(runtime);
        // 3. Bind one instance's private inputs: obfuscator bits and chunk-selected PRF
        // selectors. Coordinate tables and step data are supplied separately by Kind::data.
        let rhs_values = |program: &StepProgram,
                          (step, chunk): (&Int, &Int)|
         -> Result<
            BTreeMap<mxx_exponent_lut::program::RhsId, InputBinding<Mat, RhsPlaintexts>>,
            Dio2Error,
        > {
            let function = &input.function;
            let ring = root.ring();
            let obf = function.obf_chunk_bits;
            let y = mxx_dsl::int_family_input(Y_INPUT, function.stream_length() * obf);
            let first = step.clone().mul(obf);
            let mut rhs = BTreeMap::from([(
                program
                    .0
                    .named_rhs(Y_INPUT)
                    .ok_or(Dio2Error::Input("missing obfuscator input binding"))?,
                InputBinding::Family(RhsPlaintexts::Values(mxx_dsl::parallel(obf, |bit| {
                    let set = y.at(first.clone().add(bit.clone()));
                    Ok(ring.identity(1).multiply_monomial((function.y_monomial)(bit, set)?))
                })?)),
            )]);
            for (role, prf) in program.1.prfs() {
                for (bucket, selector) in prf.selector_families().into_iter().enumerate() {
                    let count = IntExpr::constant(selector.members);
                    let chunks = IntExpr::constant(1usize << function.eval_chunk_bits);
                    let bits = input_storage.family(
                        selector_input(role, bucket),
                        IntExpr::Mul(Box::new(chunks), Box::new(count.clone())).canonicalize(),
                    )?;
                    // The chunk's selector bits, lifted where each member's ciphertext is sampled.
                    let first = chunk.clone().mul(Int::evaluate(count.clone()));
                    rhs.insert(
                        selector.rhs,
                        InputBinding::Family(RhsPlaintexts::Lifted {
                            integers: bits,
                            first,
                            count,
                        }),
                    );
                }
            }
            for sampler in program
                .1
                .refresh()
                .into_iter()
                .flat_map(|refresh| [refresh.fresh_secret(), refresh.fresh()])
            {
                for offset in sampler.offset_rhs() {
                    rhs.insert(*offset, InputBinding::Scalar(ring.identity(1)));
                }
            }
            Ok(rhs)
        };
        // Construct preprocessing for a single (step, chunk). Return its published
        // leaves, the evaluator descriptor, and any named runtime input bindings.
        let instance = |kind: Kind,
                        program: &StepProgram,
                        chain: &RnsBggParameters,
                        (step, chunk): (&Int, &Int),
                        (context, stage_key): ([u8; 32], &[u8; 32]),
                        secrets: &Secrets|
         -> Result<
            (
                Vec<(String, Leaf)>,
                RnsBggPreprocessOnlineEvalDescriptor,
                BTreeMap<String, RuntimeValue>,
            ),
            Dio2Error,
        > {
            let function = &input.function;

            let mut build = RnsPreprocessBuild::new(chain, context)
                .with_artifact_prefix(kind.prefix())
                .with_root_inputs(
                    program.0.named_inputs().map(|(wire, tag)| (wire, tag.to_owned())).collect(),
                )
                .with_output_use(RnsOutputUse::Gadget);
            build.bind_data_values(
                &program.0,
                kind.data(function, program, (step, chunk), &input_storage)?,
            )?;
            let payload = RnsBggPayloadSecret::from_row(chain, secrets.payload.clone())?;
            build.bind_rhs_values(
                &program.0,
                &ParamEnv::default(),
                rhs_values(program, (step, chunk))?,
                Some(&payload),
                stage_key,
            )?;
            let exports = hash_exports(program)?;
            let (lowered, families) = build.lower_deferred_exporting(
                &program.0,
                &program.1.deferred_outputs(),
                &export_set(exports),
            )?;
            let (keys, deferred) = split_deferred(lowered);
            let build = RefCell::new(build);
            let blocks = |output: usize, block: IntExpr| -> Result<Key, Dio2Error> {
                let columns =
                    deferred.get(&output).ok_or(Dio2Error::Input("an output is not deferred"))?;
                Ok(build.borrow_mut().deferred_block(&program.0, columns, &block)?.matrix().clone())
            };
            // One member of the exported label or chain family per refresh lane, or of the key
            // family of the hash's output part.
            let hash_output = |kind: RefreshTarget, member: Int| -> Result<Key, Dio2Error> {
                if exports.is_none() {
                    let ((labels, label_count), (chain, chain_count)) = hash_outputs
                        .as_ref()
                        .ok_or(Dio2Error::Input("a refreshing step reads the label hash"))?;
                    let (family, count) = match kind {
                        RefreshTarget::Labels => (labels, label_count),
                        _ => (chain, chain_count),
                    };
                    let instance = Kind::Refreshing.member(&input.function, step, chunk);
                    return Ok(super::hash::KeySource::key(
                        family,
                        instance.mul(*count).add(member),
                    ));
                }
                let family = families
                    .get(&hash_export(exports, kind)?)
                    .ok_or(Dio2Error::Input("the label hash family is exported"))?;
                Ok(build
                    .borrow_mut()
                    .family_member(&program.0, family, &member.expression()?)?
                    .matrix()
                    .clone())
            };
            let compose = mxx_exponent_lut::rns_bgg::RnsBggNoiseRefresh::new(
                chain,
                parameters.decoding_level(),
                &program.0,
                &program.1,
                keys.iter().map(|key| key.as_ref().map(|key| key.matrix().clone())).collect(),
                |output, index| blocks(output.index(), index),
            )?;
            // Every step and target samples its own preimage under the same anchor.
            // Refresh columns are independently sampled and published as family members;
            // evaluation imports one column instead of a full-width compact preimage.
            let trapdoor = || secrets.anchor.at(0usize);
            let anchor = super::anchor_columns(columns);
            let preimages: Vec<(String, Leaf)> = match kind {
                Kind::Last => {
                    let key = output_key(&compose, &parameters)?;
                    vec![(
                        kind.preimages(),
                        Leaf::of(trapdoor().sample_preimage(key, (anchor, 1))).expect("one wire"),
                    )]
                }
                Kind::Refreshing => {
                    let next =
                        step_root(&root, function, &parameters, step.clone().add(1usize), None);
                    let next_anchor = secrets.anchor.public_matrices().at(0usize);
                    let preimages = decoded_keys(
                        &compose,
                        &parameters,
                        &next,
                        &|| next_anchor.clone(),
                        &hash_output,
                        |key| trapdoor().sample_preimage(key, (anchor, 1)),
                    )?;
                    preimages
                        .into_iter()
                        .map(|(group, values)| {
                            (group.artifact(), Leaf::of(values).expect("one wire"))
                        })
                        .collect()
                }
            };
            drop(compose);
            let emission = build
                .into_inner()
                .emit(DslContext::new("dio2-material"), keys.into_iter().flatten().collect())?;
            let prefix = kind.prefix();
            let mut leaves = emission
                .graph
                .into_outputs()
                .into_iter()
                .filter(|(name, _, _)| {
                    ["rhs/", "lut-switching/"]
                        .iter()
                        .any(|role| name.starts_with(&format!("{prefix}/{role}")))
                })
                .map(|(name, leaf, _)| (name, leaf))
                .collect::<Vec<_>>();
            leaves.extend(preimages);
            Ok((leaves, emission.descriptor.1, emission.runtime_inputs))
        };
        // 4. Assemble one producing graph: S_0 and the shared anchor, then material for
        // every instance of each Program kind. Flatten only the exported family layout.
        let mut graph = DslContext::new("dio2-obfuscate")
            .transferred_output(INITIAL_OUTPUT, initial)?
            .transferred_output(ANCHOR_OUTPUT, secrets.anchor.public_matrices())?;
        for (name, family) in hash_keys.iter().flat_map(|hash| hash.cached.iter()) {
            for (leaf, block) in family.blocks().iter().enumerate() {
                graph = graph.cached_output(format!("{name}.{leaf}"), block.clone())?;
            }
        }
        let mut descriptors = Vec::new();
        for (kind, program) in kinds.iter().zip(&programs) {
            let kind = *kind;
            let secrets = &secrets;
            let (leaves, descriptor) = {
                let function = &input.function;
                let members = kind.members(function);
                let (context, stage_key) = kind.identity(&hash_key);
                let failure = Failure::default();
                let mut published = None;
                let mut runtime = BTreeMap::new();
                let instances = mxx_dsl::parallel(members, |member| {
                    let (step, chunk) = kind.instance(function, &member);
                    let root =
                        step_root(&root, function, &parameters, step.clone(), Some(chunk.clone()));
                    let chain = failure.keep(step_chain(
                        &parameters,
                        &root,
                        (step.clone(), chunk.clone()),
                    ))?;
                    let (leaves, descriptor, inputs) = failure.keep(instance(
                        kind,
                        program,
                        &chain,
                        (&step, &chunk),
                        (context, &stage_key),
                        secrets,
                    ))?;
                    runtime = inputs;
                    let (names, values): (Vec<_>, Vec<_>) = leaves.into_iter().unzip();
                    published = Some((names, descriptor));
                    Ok(values)
                });
                let instances = failure.finish(instances)?;
                runtime_inputs.extend(runtime);
                let (names, descriptor) =
                    published.ok_or(Dio2Error::Input("a Program kind without instances"))?;
                let leaves = names
                    .into_iter()
                    .enumerate()
                    .map(|(position, name)| {
                        let family = instances.field(|leaves| leaves[position].clone())?;
                        Ok((name, flatten(family)?))
                    })
                    .collect::<Result<Vec<_>, Dio2Error>>()?;
                (leaves, descriptor)
            };
            for (name, leaf) in leaves {
                graph = graph.transferred_output(name, leaf)?;
            }
            descriptors.push(descriptor);
        }
        let mut runtime = runtime_inputs;
        // 5. Attach concrete input values and publish large integer families, or leave
        // external values unbound for graph-only claims. Validate before submission.
        let public = if self.inputs_by_shape {
            BTreeMap::new()
        } else {
            let (mut public, mut secret) = self.key_values(input, &programs)?;
            if let Err(error) = input_storage.publish(&mut self.store, &mut public, &mut secret) {
                input_storage.discard_secret(&mut self.store)?;
                return Err(error);
            }
            runtime.extend(secret);
            public
        };
        runtime.extend(public.clone());
        let graph = GraphEmission {
            graph,
            runtime_inputs: runtime,
            manifests: input_storage.manifests(true).into_iter().collect(),
            descriptor: (),
        }
        .build();
        let (graph, ()) = match graph {
            Ok(graph) => graph,
            Err(error) => {
                if !self.inputs_by_shape {
                    input_storage.discard_secret(&mut self.store)?;
                }
                return Err(error.into());
            }
        };
        // 6. Submit the completed graph. Secret integer input artifacts are discarded
        // after the execution attempt; the returned obfuscation retains public inputs.
        let produced = api::execute_artifacts(
            graph,
            &ParamEnv::default(),
            (),
            derive(&hash_key, "obfuscation", &[]),
            &mut self.execution,
            &mut self.store,
            record(&mut self.graphs, OBFUSCATE_STAGE),
        );
        if !self.inputs_by_shape {
            input_storage.discard_secret(&mut self.store)?;
        }
        let production = produced?;
        self.productions.insert(production.production().clone(), OBFUSCATE_STAGE.to_owned());
        // Package descriptors as views of the same production, rather than creating
        // separate productions for refreshing and last-step material.
        let mut materials = programs
            .into_iter()
            .zip(descriptors)
            .map(|(program, descriptor)| {
                mxx_exponent_lut::api::StageArtifacts::new(
                    production.production().clone(),
                    production.manifest().clone(),
                    (program, descriptor),
                    production.session().clone(),
                )
            })
            .collect::<Vec<_>>();
        let last = materials.pop().expect("the last kind");
        Ok(Dio2Obfuscation {
            function: function.clone(),
            hash_key,
            production,
            refreshing: materials.pop(),
            last,
            public,
            input_storage: input_storage.public_only(),
            hash: hash_keys,
        })
    }

    /// The values of the graph inputs the obfuscator samples or knows: the public ones both
    /// graphs read (the labels `A_0`, the step rows, the PRF coordinate tables of every chunk),
    /// and the obfuscator's own (the initial state, its bits, the PRF selectors).
    #[allow(clippy::type_complexity)]
    fn key_values(
        &self,
        input: &Dio2Function,
        programs: &[StepProgram],
    ) -> Result<(BTreeMap<String, RuntimeValue>, BTreeMap<String, RuntimeValue>), Dio2Error> {
        let function = &input.function;
        let integers = |values: Vec<usize>| {
            RuntimeValue::integer_values(values.into_iter().map(Into::into).collect())
        };
        // A_0[:, 0] and h_0 are uniform and public (spec §7).
        let q = self.parameters.label_modulus();
        let labels = (0..self.parameters.label_rows())
            .map(|_| rand::rng().random_range(0..q))
            .collect::<Vec<_>>();
        let chain = (0..self.parameters.chain_bits())
            .map(|_| usize::from(rand::rng().random_bool(0.5)))
            .collect::<Vec<_>>();
        let rows = (0..function.stream_length())
            .flat_map(|step| function.step_row(step).iter().copied())
            .collect::<Vec<_>>();
        let mut public = BTreeMap::from([
            (LABELS_INPUT.to_owned(), integers(labels)),
            (CHAIN_INPUT.to_owned(), integers(chain)),
            (STEP_DATA_INPUT.to_owned(), integers(rows)),
        ]);
        let bits = input.y.iter().flatten().map(|bit| usize::from(*bit)).collect();
        let mut secret = BTreeMap::from([
            (INITIAL_STATE_INPUT.to_owned(), RuntimeValue::Int(input.initial_state.into())),
            (Y_INPUT.to_owned(), integers(bits)),
        ]);
        // Keys of every chunk (spec §4.5, §4.6): indexed by the chunk, shared by every step.
        let mut rng = StdRng::from_rng(&mut rand::rng());
        for program in programs {
            for (role, prf) in program.1.prfs() {
                let mut selectors = vec![Vec::new(); prf.bucket_count()];
                let mut tables = vec![Vec::new(); prf.bucket_count()];
                for _ in 0..1usize << function.eval_chunk_bits {
                    let keys = self
                        .parameters
                        .prf
                        .generate_keys(&mut rng, prf.members())
                        .map_err(|_| Dio2Error::Parameters("PRF keys"))?;
                    let (bits, data) = prf.key_values(&keys)?;
                    // The extracted selectors/tables own their data. Release the large
                    // key layouts before growing the accumulated per-chunk input arrays.
                    drop(keys);
                    for (bucket, bits) in bits.into_iter().enumerate() {
                        selectors[bucket].extend(bits.into_iter().map(usize::from));
                        let table = data
                            .values(prf.tables()[bucket])
                            .ok_or(Dio2Error::Parameters("a PRF table"))?;
                        tables[bucket].extend_from_slice(table);
                    }
                }
                for (bucket, (selectors, table)) in selectors.into_iter().zip(tables).enumerate() {
                    secret.insert(selector_input(role, bucket), integers(selectors));
                    public.insert(table_input(role, bucket), integers(table));
                }
            }
        }
        Ok((public, secret))
    }
}

/// The family of every instance's values of one artifact role side by side: the instances'
/// matrices, or, for a role that is itself a family of `count` matrices, the `members count`
/// matrices of the instances in order.
fn flatten(instances: Family<Leaf>) -> Result<Leaf, Dio2Error> {
    let element = instances.at(Int::constant(0));
    let mxx_ir_core::types::WireType::IndexedFamily { count, .. } = element.wire_type().clone()
    else {
        return Ok(Leaf::of(instances).expect("one wire"));
    };
    let members =
        IntExpr::Mul(Box::new(instances.count().clone()), Box::new(count.clone())).canonicalize();
    let per = Int::evaluate(count);
    let flat = mxx_dsl::parallel(members, |member| {
        instances
            .at(member.clone().div(per.clone()))
            .at(member.rem(per.clone()))
            .ok_or(mxx_dsl::DslError::Schema)
    })?;
    Ok(Leaf::of(flat).expect("one wire"))
}

impl<E: StageExecution<S>, S: SessionStore> Dio2<E, S> {
    /// Evaluate `obfuscation` on the evaluator's chunks `x`, one per step.
    pub(crate) fn evaluate_chunks(
        &mut self,
        obfuscation: &Dio2Obfuscation,
        x: &[Vec<bool>],
    ) -> Result<usize, Dio2Error> {
        let function = &obfuscation.function;
        let steps = function.stream_length();
        if x.len() != steps || x.iter().any(|chunk| chunk.len() != function.eval_chunk_bits) {
            return Err(Dio2Error::Input("the evaluator's chunks do not fit the function"));
        }
        // 1. Build the final-state expression, then supply the concrete public inputs
        // and evaluator chunks unless this is a graph-only declaration.
        self.evaluation_work = None;
        let work = self.record_work.then(|| RefCell::new(Vec::new()));
        let (state, mut runtime) = self.evaluation_state(obfuscation, work.as_ref())?;
        let graph = DslContext::new("dio2-evaluate").output(STATE_OUTPUT, state)?;
        if !self.inputs_by_shape {
            runtime.extend(obfuscation.public.clone());
            runtime.insert(
                X_INPUT.to_owned(),
                RuntimeValue::integer_values(
                    x.iter().map(|chunk| super::function::chunk_value(chunk).into()).collect(),
                ),
            );
        }
        let production = &obfuscation.production;
        let (graph, ()) = GraphEmission {
            graph,
            runtime_inputs: runtime,
            manifests: obfuscation
                .input_storage
                .manifests(false)
                .into_iter()
                .chain([(production.production().clone(), production.manifest().clone())])
                .collect(),
            descriptor: (),
        }
        .build()?;
        // 2. Submit the completed evaluation graph; only its decoded final state is
        // downloaded below and converted to the public usize result.
        let graphs = &mut self.graphs;
        let evaluation_work = &mut self.evaluation_work;
        let model_parameters = if self.record_work {
            let parameters = &self.parameters;
            let program =
                &obfuscation.refreshing.as_ref().unwrap_or(&obfuscation.last).descriptor().0.0;
            let helpers = program
                .encryption_inputs()
                .helper_automorphisms(parameters.ring_dimension as usize)
                .map_err(|_| Dio2Error::Parameters("a helper table does not fit the ring"))?;
            Some(BTreeMap::from([
                ("input_bits".to_owned(), steps * function.eval_chunk_bits),
                ("eval_chunk_bits".to_owned(), function.eval_chunk_bits),
                ("ring_dimension".to_owned(), parameters.ring_dimension as usize),
                ("crt_depth".to_owned(), parameters.primes.len()),
                ("crt_bits".to_owned(), parameters.crt_bits),
                ("base_bits".to_owned(), parameters.base_bits as usize),
                ("levels".to_owned(), parameters.levels),
                ("lwr_dimension".to_owned(), parameters.prf.lwr_dimension),
                ("support_weight".to_owned(), parameters.prf.support_weight),
                ("input_modulus".to_owned(), parameters.prf.input_modulus),
                ("output_modulus".to_owned(), parameters.prf.output_modulus),
                ("bucket_width".to_owned(), parameters.prf.bucket_width),
                ("smudge_digits".to_owned(), parameters.smudge_digits),
                ("helper_count".to_owned(), helpers.len()),
                ("chain_bits".to_owned(), parameters.chain_bits()),
            ]))
        } else {
            None
        };
        let mut outputs = api::execute_graph(
            graph,
            &ParamEnv::default(),
            &mut self.execution,
            &mut self.store,
            move |validated| {
                if let Some(work) = work {
                    let mut resolved =
                        EvaluationWork::resolve(&validated.source, work.into_inner())
                            .map_err(|error| ApiError::scheme(Dio2Error::Graph(error)))?;
                    resolved.model_parameters = model_parameters.expect("accounting parameters");
                    *evaluation_work = Some(resolved);
                }
                record(graphs, EVALUATE_STAGE)(validated)
            },
        )?
        .outputs;
        let state = outputs.remove(STATE_OUTPUT).ok_or(Dio2Error::Input("the state is missing"))?;
        let decoded = self.execution.download_integers(&state)?;
        let decoded = decoded.first().ok_or(Dio2Error::Input("the decoded state is missing"))?;
        num_traits::ToPrimitive::to_usize(decoded)
            .ok_or_else(|| Dio2Error::DecodedState(decoded.clone()))
    }
    /// The helper automorphisms of the obfuscation's Programs.
    fn helpers(&self, obfuscation: &Dio2Obfuscation) -> Result<Vec<usize>, Dio2Error> {
        obfuscation
            .refreshing
            .as_ref()
            .unwrap_or(&obfuscation.last)
            .descriptor()
            .0
            .0
            .encryption_inputs()
            .helper_automorphisms(self.parameters.ring_dimension as usize)
            .map_err(|_| Dio2Error::Parameters("a helper table does not fit the ring"))
    }

    /// The step input `S_0` the obfuscation published (the row groups and the anchor hint) and
    /// the clear payloads of its labels and chain bits.
    fn initial_input(
        &self,
        obfuscation: &Dio2Obfuscation,
        helpers: &[usize],
    ) -> Result<((Vec<Family<RnsBggRow>>, Family<Mat>), NextPayloads), Dio2Error> {
        let ring = self.parameters.root(derive(&obfuscation.hash_key, "root", &[]))?.ring();
        let production = obfuscation.production.production().clone();
        // Import S_0 with exactly the family layout published by obfuscation.
        let (groups, hint) =
            DslContext::new("dio2-evaluate")
                .artifact_input::<(Vec<Family<RnsBggRow>>, Family<Mat>)>(
                    production,
                    INITIAL_OUTPUT,
                    {
                        let component =
                            mxx_dsl::MatType(ring.matrix_type((1, self.parameters.columns()?)));
                        let groups = RootObject::ALL
                            .into_iter()
                            .map(|role| mxx_dsl::FamilyType {
                                element: (component.clone(), component.clone()),
                                count: IntExpr::constant(role.count(&self.parameters, helpers)),
                                member_slot: None,
                            })
                            .collect();
                        let hint = mxx_dsl::FamilyType {
                            element: mxx_dsl::MatType(ring.matrix_type((
                                1,
                                super::anchor_columns(self.parameters.columns()?),
                            ))),
                            count: IntExpr::constant(1),
                            member_slot: None,
                        };
                        (groups, hint)
                    },
                    ArtifactAvailability::Transferred,
                )?;
        // The clear payloads of the public inputs: `X^(stride A_0[r, 0])` of the labels and
        // `X^(n h_0[b])` of the chain bits, from the published `A_0[:, 0]` and `h_0`.
        let payloads: NextPayloads = {
            let stride = self.parameters.profile()?.layout.stride();
            let ring_dimension = self.parameters.ring_dimension as usize;
            let labels = mxx_dsl::int_family_input(LABELS_INPUT, self.parameters.label_rows());
            let chain = mxx_dsl::int_family_input(CHAIN_INPUT, self.parameters.chain_bits());
            (
                mxx_dsl::parallel(self.parameters.label_rows(), |member| {
                    Ok(ring.identity(1).multiply_monomial(labels.at(member).mul(stride)))
                })?,
                mxx_dsl::parallel(self.parameters.chain_bits(), |member| {
                    Ok(ring.identity(1).multiply_monomial(chain.at(member).mul(ring_dimension)))
                })?,
            )
        };
        Ok(((groups, hint), payloads))
    }

    /// The step input of refreshing step `step` on chunk `chunk` refreshed from `S_i` (`rows`)
    /// and the clear payloads `payloads` of its labels and chain bits: `S_(i+1)` and its clear
    /// payloads, with the runtime inputs. `hash` holds the label hash's output encodings when a
    /// separate graph computed them; otherwise the hash parts are lowered here.
    #[allow(clippy::too_many_arguments)]
    fn refreshing_step(
        &self,
        obfuscation: &Dio2Obfuscation,
        helpers: &[usize],
        (step, chunk): (&Int, &Int),
        (rows, payloads): (StepRows, &NextPayloads),
        anchor: &dyn Fn() -> Mat,
        work: Option<&RefCell<Vec<Invocation>>>,
        hash: Option<&[super::hash::PartEncodings]>,
    ) -> Result<
        ((Vec<Family<RnsBggRow>>, Mat, NextPayloads), BTreeMap<String, RuntimeValue>),
        Dio2Error,
    > {
        let parameters = &self.parameters;
        let function = &obfuscation.function;
        let root = parameters.root(derive(&obfuscation.hash_key, "root", &[]))?;
        let ring = root.ring();
        let current =
            step_root(&root, function, &self.parameters, step.clone(), Some(chunk.clone()));
        let chain = step_chain(parameters, &current, (step.clone(), chunk.clone()))?;
        let next = step_root(&root, function, &self.parameters, step.clone().add(1usize), None);
        let instance = Kind::Refreshing.member(function, step, chunk);
        let preimages = RefreshTarget::ALL
            .into_iter()
            .map(|group| {
                let per =
                    group.preimage_columns(parameters, helpers.len())? * parameters.primes.len();
                let family = ring.preimage_family_artifact_input(
                    obfuscation.production.production().clone(),
                    group.artifact(),
                    Kind::Refreshing.members(function) * per,
                    (super::anchor_columns(parameters.columns()?), 1),
                    num_bigint::BigInt::from(super::preimage_bound(parameters)?),
                    ArtifactAvailability::Transferred,
                );
                Ok((group, family, instance.clone().mul(per)))
            })
            .collect::<Result<Vec<_>, Dio2Error>>()?;
        self.evaluate_step(
            obfuscation,
            Kind::Refreshing,
            (step, chunk),
            (&rows, payloads),
            &chain,
            work,
            hash,
            |compose, hash_output| {
                next_rows(compose, &self.parameters, &next, anchor, hash_output, &rows, &preimages)
            },
        )
    }

    /// The decoded final state of the last step on chunk `chunk` from its step input `rows` and
    /// payloads, with the runtime inputs.
    fn last_step(
        &self,
        obfuscation: &Dio2Obfuscation,
        chunk: &Int,
        (rows, payloads): (StepRows, &NextPayloads),
        work: Option<&RefCell<Vec<Invocation>>>,
    ) -> Result<(Int, BTreeMap<String, RuntimeValue>), Dio2Error> {
        let parameters = &self.parameters;
        let function = &obfuscation.function;
        let root = parameters.root(derive(&obfuscation.hash_key, "root", &[]))?;
        let ring = root.ring();
        let step = Int::constant(function.stream_length() - 1);
        let current =
            step_root(&root, function, &self.parameters, step.clone(), Some(chunk.clone()));
        let chain = step_chain(parameters, &current, (step.clone(), chunk.clone()))?;
        let preimage = ring
            .preimage_family_artifact_input(
                obfuscation.production.production().clone(),
                Kind::Last.preimages(),
                Kind::Last.members(function),
                (super::anchor_columns(parameters.columns()?), 1),
                num_bigint::BigInt::from(super::preimage_bound(parameters)?),
                ArtifactAvailability::Transferred,
            )
            .at(chunk.clone());
        let hint = rows.1.clone();
        let (plaintext, runtime) = self.evaluate_step(
            obfuscation,
            Kind::Last,
            (&step, chunk),
            (&rows, payloads),
            &chain,
            work,
            None,
            |compose, _| output_plaintext(compose, &self.parameters, &hint, preimage),
        )?;
        let state = mxx_exponent_lut::decoder::monomial_exponent(
            plaintext,
            parameters.primes[0],
            parameters.ring_dimension as usize,
            function.state_layout.stride(),
        )?;
        Ok((state, runtime))
    }

    /// The shared anchor the obfuscation published, as its one-member family: a reader takes
    /// the member where it reads it, so the anchor is imported there instead of held resident.
    fn anchor(&self, obfuscation: &Dio2Obfuscation) -> Result<Family<Mat>, Dio2Error> {
        let ring = self.parameters.root(derive(&obfuscation.hash_key, "root", &[]))?.ring();
        Ok(ring.family_artifact_input(
            obfuscation.production.production().clone(),
            ANCHOR_OUTPUT,
            1usize,
            (2, super::anchor_columns(self.parameters.columns()?)),
            ArtifactAvailability::Transferred,
        ))
    }

    /// The final state: the refreshing steps in one sequential loop, then the last step.
    fn evaluation_state(
        &self,
        obfuscation: &Dio2Obfuscation,
        work: Option<&RefCell<Vec<Invocation>>>,
    ) -> Result<(Int, BTreeMap<String, RuntimeValue>), Dio2Error> {
        let function = &obfuscation.function;
        let helpers = self.helpers(obfuscation)?;
        let (rows, payloads) = self.initial_input(obfuscation, &helpers)?;
        let steps = function.stream_length();
        let chunks = mxx_dsl::int_family_input(X_INPUT, steps);
        // One shared anchor; concrete roots and hash keys remain inside the symbolic loop.
        let anchor = self.anchor(obfuscation)?;
        let mut runtime = BTreeMap::new();
        let failure = Failure::default();
        // A zero-count DSL loop still constructs its body. A one-step function has no
        // refreshing artifacts, so use its initial rows directly. Carry S_i and the clear
        // payloads of its labels and chain bits through the refreshing prefix.
        // The hint is carried as its one-member family, so a backend can stream it through the
        // loop like the row families instead of keeping it resident across every step.
        let carried = if steps == 1 {
            Ok((rows.0, rows.1, payloads))
        } else {
            mxx_dsl::iterate(
                steps - 1,
                (rows.0, rows.1, payloads),
                |step, (groups, hint, payloads)| {
                    let chunk = chunks.at(step.clone());
                    let ((groups, hint, payloads), inputs) = failure.keep(self.refreshing_step(
                        obfuscation,
                        &helpers,
                        (&step, &chunk),
                        ((groups, hint.at(0usize)), &payloads),
                        &|| anchor.at(0usize),
                        work,
                        None,
                    ))?;
                    runtime.extend(inputs);
                    Ok((groups, mxx_dsl::parallel(1usize, |_| Ok(hint.clone()))?, payloads))
                },
            )
        };
        // Finish the refreshing prefix, then evaluate step steps - 1 with Kind::Last. This
        // final step decodes the state instead of preparing another refreshed S_i.
        let (groups, hint, payloads) = failure.finish(carried)?;
        let chunk = chunks.at(Int::constant(steps - 1));
        let (state, inputs) =
            self.last_step(obfuscation, &chunk, ((groups, hint.at(0usize)), &payloads), work)?;
        runtime.extend(inputs);
        Ok((state, runtime))
    }

    /// The rows and public payloads of the label-hash input family ([`HASH_INPUT_TAG`]) of the
    /// step input `rows` on chunk `chunk`, with the clear payloads `carried` of its chain bits:
    /// members are formed where the hash reads them.
    #[allow(clippy::type_complexity)]
    fn hash_input_binding(
        &self,
        function: &StreamingFunction,
        ring: &mxx_dsl::Ring,
        rows: &(Vec<Family<RnsBggRow>>, Mat),
        chunk: &Int,
        carried: &NextPayloads,
    ) -> Result<(InputBinding<RnsBggRow, GraphFamily<RnsBggRow>>, GraphFamily<Mat>), Dio2Error>
    {
        let hash = self.parameters.label_hash(function.eval_chunk_bits)?;
        let layout = HashInputLayout::new(&self.parameters, &hash);
        let ring = ring.clone();
        let one = RootObject::One.scalar(&rows.0)?;
        let (chain_rows, row_chunk) = (RootObject::Chain.rows(&rows.0).clone(), chunk.clone());
        let (chain_payloads, payload_chunk) = (carried.1.clone(), chunk.clone());
        Ok((
            InputBinding::Family(GraphFamily::computed(hash.input_members(), move |member| {
                hash_input_row(&layout, &chain_rows, &one, &row_chunk, &member)
            })),
            GraphFamily::computed(hash.input_members(), move |member| {
                hash_input_payload(&layout, &chain_payloads, &ring, &payload_chunk, &member)
            }),
        ))
    }

    /// The encodings of the output families of label-hash part `kind` of step `step` on chunk
    /// `chunk` (spec §6.4), from the step input `rows` and the encodings `sources` of the
    /// part's sources ([`super::hash::HashPart::sources`]) at the round `round` of a variable
    /// part, with the runtime inputs the part binds. The part reads its sources by gathers.
    #[allow(clippy::type_complexity)]
    fn hash_part_encodings(
        &self,
        obfuscation: &Dio2Obfuscation,
        kind: super::hash::HashPartKind,
        (step, chunk): (&Int, &Int),
        (rows, carried): (&StepRows, &NextPayloads),
        (sources, round): (&[super::hash::PartEncodings], Option<IntExpr>),
    ) -> Result<(Vec<super::hash::PartEncodings>, BTreeMap<String, RuntimeValue>), Dio2Error> {
        let hash = obfuscation
            .hash
            .as_ref()
            .ok_or(Dio2Error::Input("a refreshing step reads the label hash"))?;
        let part = hash.parts.part(kind).ok_or(Dio2Error::Input("a label-hash part"))?;
        let function = &obfuscation.function;
        let root = self.parameters.root(derive(&obfuscation.hash_key, "root", &[]))?;
        let keys = sources.iter().map(|source| source.keys.clone()).collect::<Vec<_>>();
        let part_root = part.with_sources(
            step_root(&root, function, &self.parameters, step.clone(), Some(chunk.clone())),
            &keys,
        );
        let chain = step_chain(&self.parameters, &part_root, (step.clone(), chunk.clone()))?;
        let (mut part_rows, mut payloads) = part.source_rows(sources);
        for (wire, tag) in part.program.named_inputs() {
            if tag == HASH_INPUT_TAG {
                let (row, payload) =
                    self.hash_input_binding(function, &chain.ring(0)?, rows, chunk, carried)?;
                part_rows.insert(wire, row);
                payloads.insert(wire, InputBinding::Family(payload));
            }
        }
        let bases = part.gather_bases(&vec![Int::constant(0); part.sources.len()]);
        let (context, stage_key) = super::hash::part_identity(&obfuscation.hash_key, kind);
        part.encodings(
            &chain,
            (context, &stage_key),
            &hash.preprocessing(&obfuscation.production, kind)?,
            (part_rows, payloads),
            bases,
            super::hash::round_variables(round),
        )
    }

    /// The encodings of the labels and the chain bits of the label hash of step `step` on chunk
    /// `chunk` from the step input `rows`: every part of the hash
    /// ([`super::hash::LabelHashParts`]) lowered on its own Program in this graph, the later
    /// rounds but the last as one graph loop carrying the state's encodings, each part's
    /// sources bound to the encodings of the earlier parts' outputs, with the runtime inputs
    /// the parts bind.
    #[allow(clippy::type_complexity)]
    fn hash_encodings(
        &self,
        obfuscation: &Dio2Obfuscation,
        (step, chunk): (&Int, &Int),
        (rows, carried): (&StepRows, &NextPayloads),
    ) -> Result<(Vec<super::hash::PartEncodings>, BTreeMap<String, RuntimeValue>), Dio2Error> {
        use super::hash::{HashPartKind, PartEncodings};
        let hash = obfuscation
            .hash
            .as_ref()
            .ok_or(Dio2Error::Input("a refreshing step reads the label hash"))?;
        let runtime = std::cell::RefCell::new(BTreeMap::new());
        let part = |kind: HashPartKind, sources: &[PartEncodings], round: Option<IntExpr>| {
            let (encodings, inputs) = self.hash_part_encodings(
                obfuscation,
                kind,
                (step, chunk),
                (rows, carried),
                (sources, round),
            )?;
            runtime.borrow_mut().extend(inputs);
            Ok::<_, Dio2Error>(encodings)
        };
        let mut sources = Vec::new();
        if hash.parts.part(HashPartKind::First).is_some() {
            let state = part(HashPartKind::First, &[], None)?.remove(0);
            sources.push(if hash.parts.iterations() == 0 {
                state
            } else {
                // Iteration `i` computes round `i + 1` from the state after round `i`.
                let failure = Failure::default();
                let state = mxx_dsl::iterate(
                    hash.parts.iterations(),
                    state.into_value(),
                    |iteration, state| {
                        let round = iteration.expression()? + IntExpr::constant(1);
                        let state = PartEncodings::from_value(state);
                        let prefixes = failure
                            .keep(part(
                                HashPartKind::Prefixes,
                                std::slice::from_ref(&state),
                                Some(round.clone()),
                            ))?
                            .remove(0);
                        Ok(failure
                            .keep(part(HashPartKind::Round, &[state, prefixes], Some(round)))?
                            .remove(0)
                            .into_value())
                    },
                );
                PartEncodings::from_value(failure.finish(state)?)
            });
        }
        if hash.parts.part(HashPartKind::LastPrefixes).is_some() {
            let prefixes = part(HashPartKind::LastPrefixes, &sources[..1], None)?.remove(0);
            sources.push(prefixes);
        }
        let outputs = part(HashPartKind::Outputs, &sources, None)?;
        Ok((outputs, runtime.into_inner()))
    }

    /// The composition of the online evaluation of `kind`'s Program at step `step` on the step
    /// input `rows` and the clear payloads `payloads` of its labels and chain bits, on the
    /// instance's chain `chain`, given to `compose`: the lowered outputs as row carriers, the
    /// deferred rows read by blocks, and the members of the label hash's exported families.
    fn evaluate_step<'c, T>(
        &self,
        obfuscation: &Dio2Obfuscation,
        kind: Kind,
        (step, chunk): (&Int, &Int),
        (rows, carried): (&(Vec<Family<RnsBggRow>>, Mat), &NextPayloads),
        chain: &'c mxx_exponent_lut::rns_bgg::RnsBggParameters,
        work: Option<&RefCell<Vec<Invocation>>>,
        hash: Option<&[super::hash::PartEncodings]>,
        compose: impl FnOnce(
            &mxx_exponent_lut::rns_bgg::RnsBggNoiseRefresh<'_, Row, Dio2Error>,
            &dyn Fn(RefreshTarget, Int) -> Result<PublicRow, Dio2Error>,
        ) -> Result<T, Dio2Error>,
    ) -> Result<(T, BTreeMap<String, RuntimeValue>), Dio2Error> {
        let function = &obfuscation.function;
        let helpers_program =
            &obfuscation.refreshing.as_ref().unwrap_or(&obfuscation.last).descriptor().0.0;
        let helpers = helpers_program
            .encryption_inputs()
            .helper_automorphisms(self.parameters.ring_dimension as usize)
            .map_err(|_| Dio2Error::Parameters("a helper table does not fit the ring"))?;
        // Select this kind's Program and the (step, chunk) slice of its preprocessing.
        // The same binding/lowering path serves both refresh and final decoding.
        let material = obfuscation.material(kind)?;
        let program = &material.descriptor().0;
        let (context, stage_key) = kind.identity(&obfuscation.hash_key);
        let mut build = RnsOnlineEvalBuild::new(chain, context)
            .with_artifact_prefix(kind.prefix())
            .with_root_inputs(
                program.0.named_inputs().map(|(wire, tag)| (wire, tag.to_owned())).collect(),
            )
            .with_output_use(RnsOutputUse::Gadget)
            .with_material_member(kind.member(function, step, chunk), kind.members(function));
        build.bind_data_values(
            &program.0,
            kind.data(function, program, (step, chunk), &obfuscation.input_storage)?,
        )?;
        let ring = chain.ring(0)?;
        let one = RootObject::One.scalar(&rows.0)?;
        let mut graph_rows = BTreeMap::new();
        let mut payloads = BTreeMap::new();
        // The root rows of every input; a family's members (and their public payloads) are
        // formed where the Program reads them.
        for (wire, tag) in program.0.named_inputs() {
            let (row, payload) = match tag {
                PRIVATE_TAG => (InputBinding::Scalar(RootObject::Private.scalar(&rows.0)?), None),
                STATE_TAG => (InputBinding::Scalar(RootObject::State.scalar(&rows.0)?), None),
                PUBLIC_TAG => {
                    let (ring, labels) = (ring.clone(), carried.0.clone());
                    let label_rows = self.parameters.label_rows();
                    let public_rows = RootObject::Public.rows(&rows.0).clone();
                    let public_one = one.clone();
                    (
                        InputBinding::Family(GraphFamily::computed(
                            label_rows + 1,
                            move |member| {
                                let label = public_rows.at(member.clone().rem(label_rows));
                                Ok(mxx_dsl::select(
                                    member.equal(label_rows),
                                    vec![label, public_one.clone()],
                                )?)
                            },
                        )),
                        Some(GraphFamily::computed(label_rows + 1, move |member| {
                            let label = labels.at(member.clone().rem(label_rows));
                            Ok(mxx_dsl::select(
                                member.equal(label_rows),
                                vec![label, ring.identity(1)],
                            )?)
                        })),
                    )
                }
                XBITS_TAG => {
                    let (row_function, one, row_chunk) =
                        (function.clone(), one.clone(), chunk.clone());
                    let (payload_function, payload_chunk, ring) =
                        (function.clone(), chunk.clone(), ring.clone());
                    (
                        InputBinding::Family(GraphFamily::computed(
                            function.eval_chunk_bits,
                            move |bit| xbits_row(&row_function, &one, bit, row_chunk.clone()),
                        )),
                        Some(GraphFamily::computed(function.eval_chunk_bits, move |bit| {
                            Ok(ring.identity(1).multiply_monomial(xbits_exponent(
                                &payload_function,
                                bit,
                                payload_chunk.clone(),
                            )?))
                        })),
                    )
                }
                HASH_INPUT_TAG => {
                    let (row, payload) =
                        self.hash_input_binding(function, &ring, rows, chunk, carried)?;
                    (row, Some(payload))
                }
                _ => {
                    return Err(Dio2Error::Input("a production Program reads only step input rows"))
                }
            };
            graph_rows.insert(wire, row);
            if let Some(payload) = payload {
                payloads.insert(wire, InputBinding::Family(payload));
            }
        }
        build.bind_rows(
            &program.0,
            &ParamEnv::default(),
            &obfuscation.preprocessing(kind)?,
            graph_rows,
            payloads,
            &stage_key,
        )?;
        build.bind_lut_helper_rows(helper_rows(
            &program.0,
            self.parameters.ring_dimension as usize,
            &helpers,
            RootObject::Helper.rows(&rows.0),
        )?)?;
        // Lower ordinary outputs now, and retain deferred columns for on-demand access
        // inside the refresh/output composition callback.
        let exports = hash_exports(program)?;
        let (lowered, families) = build.lower_deferred_exporting(
            &program.0,
            &program.1.deferred_outputs(),
            &export_set(exports),
        )?;
        let (outputs, deferred) = split_deferred(lowered);
        if let (Some(work), Some(refresh)) = (work, program.1.refresh()) {
            let secret = outputs
                .get(refresh.fresh_secret_output().index())
                .and_then(Option::as_ref)
                .ok_or(Dio2Error::Input("the fresh-secret PRF output must be eager"))?;
            work.borrow_mut().push(Invocation::row(
                "fresh-secret",
                self.parameters.ring_dimension as usize,
                secret.row(),
            ));
        }
        let row =
            |output: RnsBggEncoding| (output.row().clone(), output.public_key().matrix().clone());
        let build = RefCell::new(build);
        let blocks = |output: usize, block: IntExpr| -> Result<Row, Dio2Error> {
            let columns =
                deferred.get(&output).ok_or(Dio2Error::Input("an output is not deferred"))?;
            let result = row(build.borrow_mut().deferred_block(&program.0, columns, &block)?);
            let role = if output == program.1.smudge().output().index() {
                Some(program.1.smudge().role())
            } else if program
                .1
                .refresh()
                .is_some_and(|refresh| output == refresh.fresh_output().index())
            {
                Some("cbd")
            } else {
                None
            };
            if let (Some(work), Some(role)) = (work, role) {
                work.borrow_mut().push(Invocation::row(
                    role,
                    self.parameters.ring_dimension as usize,
                    &result.0,
                ));
            }
            Ok(result)
        };
        // The label hash's parts, lowered on their own Programs, for a step Program without it.
        let hashed = match (kind, exports, hash) {
            (Kind::Refreshing, None, Some(outputs)) => Some((outputs.to_vec(), BTreeMap::new())),
            (Kind::Refreshing, None, None) => {
                Some(self.hash_encodings(obfuscation, (step, chunk), (rows, carried))?)
            }
            _ => None,
        };
        // One member of the exported label or chain family, with its clear payload.
        let hash_output = |kind: RefreshTarget, member: Int| -> Result<PublicRow, Dio2Error> {
            if let Some((outputs, _)) = &hashed {
                let output = match kind {
                    RefreshTarget::Labels => &outputs[0],
                    _ => &outputs[1],
                };
                return Ok((
                    output.rows.at(member.clone()),
                    output.keys.at(member.clone()),
                    output.payloads.at(member),
                ));
            }
            let family = families
                .get(&hash_export(exports, kind)?)
                .ok_or(Dio2Error::Input("the label hash family is exported"))?;
            let output =
                build.borrow_mut().family_member(&program.0, family, &member.expression()?)?;
            let payload = output
                .public_payload()
                .cloned()
                .ok_or(Dio2Error::Input("a label-hash output is public"))?;
            Ok((output.row().clone(), output.public_key().matrix().clone(), payload))
        };
        // Let the caller choose the continuation: next_rows for a refreshing step,
        // or output_plaintext for the last step. Return its graph value and bindings.
        let composed = compose(
            &mxx_exponent_lut::rns_bgg::RnsBggNoiseRefresh::new(
                chain,
                self.parameters.decoding_level(),
                &program.0,
                &program.1,
                outputs.into_iter().map(|output| output.map(row)).collect(),
                |output, index| blocks(output.index(), index),
            )?,
            &hash_output,
        )?;
        let mut runtime = build.into_inner().runtime_inputs();
        if let Some((_, inputs)) = hashed {
            runtime.extend(inputs);
        }
        Ok((composed, runtime))
    }
}

/// Connect each Program helper family to the canonical root-helper order.
#[allow(clippy::type_complexity)]
fn helper_rows(
    program: &mxx_exponent_lut::program::ExponentLutProgram,
    ring_dimension: usize,
    automorphisms: &[usize],
    helpers: &Family<RnsBggRow>,
) -> Result<BTreeMap<String, (Family<RnsBggRow>, Vec<IntExpr>)>, Dio2Error> {
    program
        .encryption_inputs()
        .helper_families(ring_dimension)
        .map_err(|_| Dio2Error::Parameters("a helper table does not fit the ring"))?
        .into_iter()
        .map(|(key, sigmas)| {
            let positions = sigmas
                .iter()
                .map(|sigma| {
                    automorphisms
                        .iter()
                        .position(|known| known == sigma)
                        .map(IntExpr::constant)
                        .ok_or(Dio2Error::Parameters("a helper automorphism is undeclared"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok((key, (helpers.clone(), positions)))
        })
        .collect()
}

/// The kind of a step Program: a step followed by a refresh, or the last step.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Kind {
    Refreshing,
    Last,
}

impl Kind {
    /// The builder context and the stage hash key of the kind's Program in the obfuscation
    /// keyed by `hash_key`: one of each for every instance (their hash domains separate them).
    pub(crate) fn identity(self, hash_key: &[u8; 32]) -> ([u8; 32], [u8; 32]) {
        let index = match self {
            Kind::Refreshing => 0,
            Kind::Last => 1,
        };
        (derive(hash_key, "context", &[index]), derive(hash_key, "stage-hash-key", &[index]))
    }

    /// The namespace of the kind's Program inputs and artifacts.
    pub(crate) fn prefix(self) -> &'static str {
        match self {
            Kind::Refreshing => "dio2/refreshing",
            Kind::Last => "dio2/last",
        }
    }

    /// The final-output preimages, one per instance. Refresh preimages use
    /// separate artifacts for each `RefreshTarget` kind.
    pub(crate) fn preimages(self) -> String {
        format!("{}/preimages", self.prefix())
    }

    /// The instances of the kind: every refreshing step and chunk, or every chunk of the last
    /// step.
    pub(crate) fn members(self, function: &StreamingFunction) -> usize {
        let chunks = 1usize << function.eval_chunk_bits;
        match self {
            Kind::Refreshing => (function.stream_length() - 1) * chunks,
            Kind::Last => chunks,
        }
    }

    /// The step and the chunk of instance `member`.
    pub(crate) fn instance(self, function: &StreamingFunction, member: &Int) -> (Int, Int) {
        let chunks = 1usize << function.eval_chunk_bits;
        match self {
            Kind::Refreshing => (member.clone().div(chunks), member.clone().rem(chunks)),
            Kind::Last => (Int::constant(function.stream_length() - 1), member.clone()),
        }
    }

    /// The instance of step `step` on chunk `chunk`.
    pub(crate) fn member(self, function: &StreamingFunction, step: &Int, chunk: &Int) -> Int {
        match self {
            Kind::Refreshing => {
                step.clone().mul(1usize << function.eval_chunk_bits).add(chunk.clone())
            }
            Kind::Last => chunk.clone(),
        }
    }

    /// The kind's Program on its uniform declared PRF key shapes.
    pub(crate) fn program(
        self,
        parameters: &Dio2Parameters,
        function: &StreamingFunction,
        helpers: &[usize],
    ) -> Result<StepProgram, Dio2Error> {
        match self {
            Kind::Refreshing => {
                build_step(parameters, function, helpers, refresh_parts(parameters, helpers)?, None)
            }
            Kind::Last => build_step(parameters, function, helpers, 0, None),
        }
    }

    /// The integer data of the instance of step `step` on chunk `chunk`: the step's row of the
    /// function and the chunk's PRF coordinate tables, members of the graph inputs
    /// [`STEP_DATA_INPUT`] and [`table_input`].
    pub(crate) fn data(
        self,
        function: &StreamingFunction,
        program: &StepProgram,
        (step, chunk): (&Int, &Int),
        inputs: &InputStorage,
    ) -> Result<BTreeMap<DataId, (Family<Int>, Int)>, Dio2Error> {
        let width = function.data_width();
        let rows = step_data_input(function);
        // The step's row, a LUT's data: its own family of the row width.
        let mut data = BTreeMap::from([(
            program
                .0
                .named_data(STEP_DATA_INPUT)
                .ok_or(Dio2Error::Input("missing step data binding"))?,
            (
                mxx_dsl::parallel(width, |entry| Ok(rows.at(step.clone().mul(width).add(entry))))?,
                Int::constant(0),
            ),
        )]);
        // The chunk's coordinate tables, read in the family of every chunk's at their first
        // member: no family of an instance's table entries is formed.
        for (role, prf) in program.1.prfs() {
            for (bucket, table) in prf.tables().iter().enumerate() {
                let count = IntExpr::constant(prf.selector_families()[bucket].members);
                let first = chunk.clone().mul(Int::evaluate(count.clone()));
                data.insert(*table, (table_family(role, bucket, &count, function, inputs)?, first));
            }
        }
        Ok(data)
    }
}

/// The label and chain families a step Program's lowering exports (none for the last step).
pub(crate) fn hash_exports(
    program: &StepProgram,
) -> Result<Option<(mxx_exponent_lut::program::WireId, mxx_exponent_lut::program::WireId)>, Dio2Error>
{
    program.2.as_ref().map(hash_families).transpose()
}

/// The exported families as a set.
fn export_set(
    exports: Option<(mxx_exponent_lut::program::WireId, mxx_exponent_lut::program::WireId)>,
) -> std::collections::BTreeSet<mxx_exponent_lut::program::WireId> {
    exports.map(|(labels, chain)| [labels, chain].into()).unwrap_or_default()
}

/// The exported family a label (`Labels`) or chain (`Chain`) refresh target reads.
fn hash_export(
    exports: Option<(mxx_exponent_lut::program::WireId, mxx_exponent_lut::program::WireId)>,
    kind: RefreshTarget,
) -> Result<mxx_exponent_lut::program::WireId, Dio2Error> {
    match (exports, kind) {
        (Some((labels, _)), RefreshTarget::Labels) => Ok(labels),
        (Some((_, chain)), RefreshTarget::Chain) => Ok(chain),
        _ => {
            Err(Dio2Error::Input("only a refreshing step's label and chain targets read the hash"))
        }
    }
}

/// The graph input [`STEP_DATA_INPUT`] of `function`'s rows.
pub(crate) fn step_data_input(function: &StreamingFunction) -> Family<Int> {
    mxx_dsl::int_family_input(STEP_DATA_INPUT, function.stream_length() * function.data_width())
}

/// The graph input [`table_input`] of `count` entries per chunk.
pub(crate) fn table_family(
    role: &str,
    bucket: usize,
    count: &IntExpr,
    function: &StreamingFunction,
    inputs: &InputStorage,
) -> Result<Family<Int>, Dio2Error> {
    let chunks = IntExpr::constant(1usize << function.eval_chunk_bits);
    inputs.family(
        table_input(role, bucket),
        IntExpr::Mul(Box::new(chunks), Box::new(count.clone())).canonicalize(),
    )
}

/// The root of step `step` under the root `root` of an obfuscation: its hash domain is the
/// step, so every step's root objects have their own keys under one root hash key. With the
/// chunk `chunk`, its evaluator-bit inputs ([`XBITS_TAG`]) read the public monomials of the
/// chunk's bits times the key of `ONEPUB` ([`xbits_key`]), as the evaluator's rows do.
pub(crate) fn step_root(
    root: &RnsBggRoot,
    function: &StreamingFunction,
    parameters: &Dio2Parameters,
    step: Int,
    chunk: Option<Int>,
) -> RnsBggRoot {
    let root = root.clone().with_domain(vec![step]);
    let Some(chunk) = chunk else { return root };
    let one = parameters.label_rows();
    let graph =
        |error: mxx_dsl::DslError| mxx_exponent_lut::rns_bgg::RnsBggError::Graph(error.to_string());
    let (xbits_function, xbits_chunk) = (function.clone(), chunk.clone());
    let root = root.with_derived_input(
        XBITS_TAG,
        Arc::new(move |root, hash_key, member| {
            let key = root.input_key(hash_key, PUBLIC_TAG, Some(Int::constant(one)))?;
            let member = member
                .ok_or(mxx_exponent_lut::rns_bgg::RnsBggError::Binding("an evaluator bit"))?;
            xbits_key(&xbits_function, &key, member, xbits_chunk.clone()).map_err(graph)
        }),
    );
    // The label-hash input keys: a chain bit's root key, an evaluator bit's sign times the key
    // of `ONEPUB`, or the key of `ONEPUB`, selected as the rows of `Dio2::evaluate_step` are.
    // The last step's Program has no hash input, so an unfit hash leaves no derived key.
    let Ok(hash) = parameters.label_hash(function.eval_chunk_bits) else { return root };
    let layout = HashInputLayout::new(parameters, &hash);
    root.with_derived_input(
        HASH_INPUT_TAG,
        Arc::new(move |root, hash_key, member| {
            let member = member
                .ok_or(mxx_exponent_lut::rns_bgg::RnsBggError::Binding("a label-hash input"))?;
            let one = root.input_key(hash_key.clone(), PUBLIC_TAG, Some(Int::constant(one)))?;
            let chain = root.input_key(hash_key, CHAIN_TAG, Some(layout.chain_member(&member)))?;
            let sign = layout.sign(&chunk, &member).map_err(graph)?;
            let block = |matrix: &Mat| public_monomial(matrix.clone(), sign.clone());
            let bit = ((block(&one.0.0), block(&one.0.1)), (block(&one.1.0), block(&one.1.1)));
            mxx_dsl::select(layout.region(&member), vec![chain, bit, one]).map_err(graph)
        }),
    )
}

/// The chain of the instance of step `step` on chunk `chunk`: rooted at the step's root, with
/// the hash domain `(step, chunk)` for the Program's sampled public matrices.
pub(crate) fn step_chain(
    parameters: &Dio2Parameters,
    root: &RnsBggRoot,
    (step, chunk): (Int, Int),
) -> Result<RnsBggParameters, Dio2Error> {
    Ok(parameters.chain(root)?.with_hash_domain(vec![step, chunk]))
}

/// The key `H(hash_key, role, indices)` of a role of the obfuscation.
pub(crate) fn derive(hash_key: &[u8; 32], role: &str, indices: &[usize]) -> [u8; 32] {
    let mut digest = Sha256::new();
    digest.update(b"mxx-io/dio2/derive/v2");
    digest.update(hash_key);
    digest.update((role.len() as u64).to_le_bytes());
    digest.update(role.as_bytes());
    for index in indices {
        digest.update((*index as u64).to_le_bytes());
    }
    digest.finalize().into()
}

/// A signed one-word integer occupies two device words. Keep all ordinary PRF inputs together below
/// 64 MiB.
const RESIDENT_MEMBERS: usize = (64 << 20) / 16;

/// Input-family manifests shared by graph construction and runtime publication.
/// Small families remain ordinary inputs; large families are supplied as artifacts.
/// Only public artifacts survive in the returned obfuscation.
#[derive(Clone)]
pub(crate) struct InputStorage {
    pub public: Manifest,
    secret: Manifest,
}

fn error(error: impl std::error::Error + Send + Sync + 'static) -> Dio2Error {
    mxx_exponent_lut::api::ApiError::Scheme { source: Box::new(error) }.into()
}

impl InputStorage {
    pub fn new(
        hash: &[u8; 32],
        function: &StreamingFunction,
        programs: &[(Kind, &StepProgram)],
        shape_only: bool,
    ) -> Self {
        let nonce = if shape_only { derive(hash, "input-shape", &[]) } else { rand::random() };
        let manifest = |role| Manifest {
            ir_version: IR_VERSION,
            production_id: ProductionId {
                spec_hash: SpecHash(derive(hash, role, &[])),
                execution_nonce: nonce,
            },
            artifacts: BTreeMap::new(),
        };
        let mut result =
            Self { public: manifest("public-prf-inputs"), secret: manifest("secret-prf-inputs") };
        // The budget is global: thousands of individually small buckets must not
        // bypass it. Count both the coordinate table and the secret selector.
        let total_members = programs
            .iter()
            .flat_map(|(_, program)| program.1.prfs())
            .flat_map(|(_, prf)| prf.selector_families().into_iter())
            .fold(0u128, |total, selector| {
                total.saturating_add(
                    ((selector.members as u128) << function.eval_chunk_bits).saturating_mul(2),
                )
            });
        if total_members <= RESIDENT_MEMBERS as u128 {
            return result;
        }
        for (_, program) in programs {
            for (role, prf) in program.1.prfs() {
                for (bucket, selector) in prf.selector_families().iter().enumerate() {
                    let count = (selector.members as u128) << function.eval_chunk_bits;
                    let descriptor = ManifestArtifact {
                        artifact_type: ArtifactType::Int,
                        family_count: Some(count),
                        availability: ArtifactAvailability::Transferred,
                        layout: None,
                    };
                    result.public.artifacts.insert(table_input(role, bucket), descriptor.clone());
                    result.secret.artifacts.insert(selector_input(role, bucket), descriptor);
                }
            }
        }
        result
    }

    pub fn family(&self, name: String, count: IntExpr) -> Result<Family<Int>, Dio2Error> {
        let source =
            [&self.public, &self.secret].into_iter().find(|m| m.artifacts.contains_key(&name));
        match source {
            None => Ok(mxx_dsl::int_family_input(name, count)),
            Some(source) => Ok(DslContext::new("dio2-input-data").artifact_input(
                source.production_id.clone(),
                name,
                FamilyType { element: mxx_dsl::IntType, count, member_slot: None },
                ArtifactAvailability::Transferred,
            )?),
        }
    }

    pub fn manifests(&self, secret: bool) -> BTreeMap<ProductionId, Manifest> {
        std::iter::once(&self.public)
            .chain(secret.then_some(&self.secret))
            .filter(|m| !m.artifacts.is_empty())
            .map(|m| (m.production_id.clone(), m.clone()))
            .collect()
    }

    /// Move the sampled host data to the store without uploading whole families to the GPU.
    /// Input sampling and its distribution are unchanged. The store may stream to disk.
    pub fn publish<S: ArtifactStore>(
        &self,
        store: &mut S,
        public: &mut BTreeMap<String, RuntimeValue>,
        secret: &mut BTreeMap<String, RuntimeValue>,
    ) -> Result<(), Dio2Error> {
        for (manifest, values) in [(&self.public, public), (&self.secret, secret)] {
            if manifest.artifacts.is_empty() {
                continue;
            }
            for (name, descriptor) in &manifest.artifacts {
                let Some(RuntimeValue::IndexedFamily { values: members, .. }) = values.remove(name)
                else {
                    return Err(Dio2Error::Input("missing PRF input family"));
                };
                if Some(members.len() as u128) != descriptor.family_count {
                    return Err(Dio2Error::Input("PRF input family count mismatch"));
                }
                for (index, member) in members.into_iter().enumerate() {
                    let RuntimeValue::Int(value) = member else {
                        return Err(Dio2Error::Input("a PRF input is not an integer"));
                    };
                    store
                        .store(
                            ArtifactKey {
                                production: manifest.production_id.clone(),
                                name: name.clone(),
                                index: Some(index as u128),
                            },
                            &ArtifactType::Int,
                            ArtifactAvailability::Transferred,
                            None,
                            ArtifactPayload::Bytes(value.to_signed_bytes_le()),
                        )
                        .map_err(error)?;
                }
            }
            store.store_manifest(manifest.clone()).map_err(error)?;
        }
        Ok(())
    }

    pub fn discard_secret<S: SessionStore>(&self, store: &mut S) -> Result<(), Dio2Error> {
        if !self.secret.artifacts.is_empty() {
            store.discard_session(&self.secret.production_id).map_err(error)?;
        }
        Ok(())
    }

    /// Public metadata only. Do not retain secret input descriptors in the obfuscation.
    pub fn public_only(mut self) -> Self {
        self.secret.artifacts.clear();
        self
    }
}

#[cfg(test)]
mod scheme_test {
    use super::*;
    use crate::dio2::test_support::{GraphOnly, residency, toy};
    use mxx_backends::{MemoryArtifactStore, authority::CpuExecution, backend::poly::cpu_backend};
    use mxx_exponent_lut::{
        ExpLayout,
        program::{LutOutputRepresentation, LutTable, Operand},
    };
    use rand::Rng;

    #[test]
    fn work_accounting_preserves_the_actual_evaluation_graph() {
        let (mut parameters, mut function) = toy();
        let mut failure_probability_log2 = 40;
        // Graph-only production-sized exports use the predictor's exact configuration.
        // Neither branch executes lattice arithmetic; the default remains the small fixture.
        if let Ok(path) = std::env::var("MXX_IO_DIO2_TEST_WORK_CONFIG") {
            let config: serde_json::Value =
                serde_json::from_reader(std::fs::File::open(path).unwrap()).unwrap();
            let p = &config["parameters"];
            let export = &config["graph_export"];
            parameters.trapdoor_sigma =
                export["trapdoor_sigma"].as_u64().unwrap().try_into().unwrap();
            parameters.encoding_error_sigma =
                BigDecimal::from(export["encoding_error_sigma"].as_u64().unwrap());
            failure_probability_log2 =
                export["failure_probability_log2"].as_u64().unwrap().try_into().unwrap();
            let number = |name: &str| usize::try_from(p[name].as_u64().unwrap()).unwrap();
            parameters.ring_dimension = number("ring_dimension").try_into().unwrap();
            parameters.crt_bits = number("crt_bits");
            parameters.primes = mxx_backends::openfhe_guard::gen_modulus_and_warmup(
                parameters.ring_dimension,
                number("crt_depth"),
                parameters.crt_bits,
                None,
            )
            .unwrap();
            parameters.base_bits = number("base_bits").try_into().unwrap();
            parameters.levels = number("levels");
            parameters.prf.lwr_dimension = number("lwr_dimension");
            parameters.prf.support_weight = number("support_weight");
            parameters.prf.input_modulus = number("input_modulus");
            parameters.prf.output_modulus = number("output_modulus");
            parameters.prf.bucket_width = number("bucket_width");
            parameters.smudge_digits = number("smudge_digits");
            parameters.label_hash = LabelHashSettings {
                chain_bits: number("chain_bits"),
                rounds: export["label_hash_rounds"].as_u64().unwrap().try_into().unwrap(),
            };
            let chunk = number("eval_chunk_bits");
            assert_eq!(chunk, 1, "this table fixture consumes one evaluator bit per step");
            let input_bits = number("input_bits");
            assert!(input_bits >= 2);
            let rows = (0..input_bits)
                .map(|step| function.step_row(step % function.stream_length()).to_vec())
                .collect();
            function.set_rows(function.data_width(), function.data_bound(), rows).unwrap();
        }
        let n = parameters.ring_dimension as u128;
        let digits = parameters.smudge_digits as u128;
        let steps = function.stream_length();
        let execution =
            GraphOnly(CpuExecution::new(cpu_backend(parameters.rings().unwrap())), Vec::new());
        let mut dio2 = Dio2::new(parameters, execution, MemoryArtifactStore::default())
            .unwrap()
            .with_inputs_by_shape();
        let input = Dio2Function {
            function: function.clone(),
            y: vec![vec![false; function.obf_chunk_bits]; steps],
            initial_state: 0,
        };
        let obfuscation = dio2.obfuscate_with_hash_key(&input, rand::random()).unwrap();
        let chunks = vec![vec![false; function.eval_chunk_bits]; steps];
        dio2.evaluate(&obfuscation, &chunks).unwrap();
        let unaccounted = dio2.graph(EVALUATE_STAGE).unwrap().clone();
        assert!(dio2.evaluation_work().is_none());
        dio2 = dio2.with_work_accounting();
        dio2.evaluate(&obfuscation, &chunks).unwrap();
        let graph = dio2.graph(EVALUATE_STAGE).unwrap();
        assert_eq!(graph, &unaccounted);
        let protocol = dio2.protocol(&obfuscation, Some(failure_probability_log2)).unwrap();
        let declared_evaluation = protocol
            .bundle
            .workflow
            .stages
            .iter()
            .find(|stage| stage.id.0 == EVALUATE_STAGE)
            .expect("correctness protocol evaluation");
        assert_eq!(&declared_evaluation.graph, graph);
        let protocol_graph_hash =
            mxx_ir_core::encoding::spec_hash(&declared_evaluation.graph, &ParamEnv::default())
                .unwrap();
        let work = dio2.evaluation_work().unwrap();
        assert_eq!(
            work.graph_spec_hash,
            mxx_ir_core::encoding::spec_hash(graph, &ParamEnv::default()).unwrap()
        );
        assert_eq!(work.scalar_outputs["fresh-secret"], (steps as u128 - 1) * n);
        assert!(work.scalar_outputs["cbd"] > 0);
        assert!(work.scalar_outputs["smudge"] > 0);
        assert!(work.scalar_outputs["output"] >= n * digits);
        let directory = std::env::var_os("MXX_IO_DIO2_TEST_WORK_EXPORT")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| "../../test_data/dio2_execution_work".into());
        std::fs::create_dir_all(&directory).unwrap();
        serde_json::to_writer(std::fs::File::create(directory.join("graph.json")).unwrap(), graph)
            .unwrap();
        serde_json::to_writer_pretty(
            std::fs::File::create(directory.join("work.json")).unwrap(),
            work,
        )
        .unwrap();
        let sites =
            work.invocations.iter().map(|invocation| invocation.site.clone()).collect::<Vec<_>>();
        let artifact = mxx_ir_core::lean::cost::export(
            dio2.execution.1.last().expect("validated evaluation"),
            &mxx_ir_core::lean::ExportOptions {
                module_name: "Evaluation".to_owned(),
                namespace: "Evaluation".to_owned(),
                // Use the same relation form as an average-correctness protocol export.
                sampling_tape: true,
                facts: true,
                ..Default::default()
            },
            &sites,
        )
        .unwrap();
        assert_eq!(artifact.spec_hash, work.graph_spec_hash);
        let modules = artifact.write_modules(&directory).unwrap();
        use sha2::Digest;
        let sources = modules
            .iter()
            .map(|path| {
                (
                    path.file_name().unwrap().to_str().unwrap().to_owned(),
                    format!("{:x}", sha2::Sha256::digest(std::fs::read(path).unwrap())),
                )
            })
            .collect::<BTreeMap<_, _>>();
        serde_json::to_writer_pretty(
            std::fs::File::create(directory.join("lean-export.json")).unwrap(),
            &serde_json::json!({
                "graph_spec_hash": work.graph_spec_hash,
                "protocol_evaluation_graph_spec_hash": protocol_graph_hash,
                "protocol_failure_probability_log2": protocol.failure_probability_log2,
                "native_digest": artifact.digest,
                "sources": sources,
                "module_order": modules.iter().map(|path| path.file_name().unwrap().to_str().unwrap()).collect::<Vec<_>>(),
                "root": {
                    "relation": artifact.root.relation,
                    "input_type": artifact.root.input_type,
                    "output_type": artifact.root.output_type,
                    "requires_backend": artifact.root.requires_backend,
                    "requires_hash_model": artifact.root.requires_hash_model,
                    "requires_sampling_tape": artifact.root.requires_sampling_tape,
                },
            }),
        ).unwrap();
        eprintln!("actual evaluation scalar-output invocations: {:?}", work.scalar_outputs);
        eprintln!("pruned construction invocations: {}", work.pruned_invocations);
    }

    /// A uniform table function on `eval_bits` evaluator bits whose body reads evaluator bit 0
    /// and obfuscator bit 0: its Program is the same for every chunk width.
    fn first_bit_function(eval_bits: usize, steps: usize) -> StreamingFunction {
        let layout = ExpLayout { stride_log2: 1, width_log2: 2 };
        let mut function = StreamingFunction::additive(1, eval_bits, 1, layout);
        function.set_body(
            move |builder, wires| {
                let state = builder.mul_public(
                    Operand::Member { family: wires.x, index: IntExpr::constant(0) },
                    Operand::Scalar(wires.state),
                )?;
                let state = builder.mul_private(
                    Operand::Scalar(state),
                    Operand::Member { family: wires.y, index: IntExpr::constant(0) },
                )?;
                let lut = builder.register_lut(LutTable::from_data(
                    layout.width(),
                    layout,
                    2,
                    wires.data,
                    0,
                    LutOutputRepresentation::Exponent(layout),
                )?)?;
                builder.lut(Operand::Scalar(state), lut)
            },
            |row, state, x, y| row[state + usize::from(x[0]) + usize::from(y[0])],
            |row, state, x, y| Ok(row.at(state.add(x.rem(2usize)).add(y[0].clone()))),
        );
        let mut rng = rand::rng();
        (0..steps).fold(function, |function, _| {
            function.with_step_row((0..4).map(|_| rng.random_range(0..2)).collect()).unwrap()
        })
    }

    /// The obfuscation and evaluation graphs (graph-only, inputs by shape) have the same node
    /// count for parameters that differ in the ring dimension, the number of primes, the label
    /// width, the smudge digits, the stream length and the chunk width. (One smudge digit folds
    /// index arithmetic by the digit count away, so both sets have at least two digits.)
    #[test]
    fn graphs_do_not_grow_with_the_parameters() {
        let counts = [(8u32, 5usize, 1usize, 2usize, 2usize, 1usize), (16, 3, 2, 3, 3, 2)].map(
            |(ring_dimension, primes, label_rows, digits, steps, eval_bits)| {
                let (mut parameters, _) = toy();
                parameters.ring_dimension = ring_dimension;
                parameters.primes = mxx_backends::openfhe_guard::gen_modulus_and_warmup(
                    ring_dimension,
                    primes,
                    parameters.crt_bits,
                    None,
                )
                .unwrap();
                parameters.prf.lwr_dimension = label_rows;
                parameters.smudge_digits = digits;
                let function = first_bit_function(eval_bits, steps);
                let execution = GraphOnly(
                    CpuExecution::new(cpu_backend(parameters.rings().unwrap())),
                    Vec::new(),
                );
                let mut dio2 = Dio2::new(parameters, execution, MemoryArtifactStore::default())
                    .unwrap()
                    .with_inputs_by_shape();
                let input = Dio2Function {
                    function: function.clone(),
                    y: vec![vec![false; function.obf_chunk_bits]; steps],
                    initial_state: 0,
                };
                let obfuscation = dio2.obfuscate_with_hash_key(&input, [7; 32]).unwrap();
                dio2.evaluate(&obfuscation, &vec![vec![false; eval_bits]; steps]).unwrap();
                [OBFUSCATE_STAGE, EVALUATE_STAGE].map(|stage| {
                    dio2.graph(stage)
                        .unwrap()
                        .scopes()
                        .values()
                        .map(|scope| scope.nodes().len())
                        .sum::<usize>()
                })
            },
        );
        eprintln!("graph node counts (obfuscate, evaluate): {counts:?}");
        assert_eq!(counts[0], counts[1]);
    }

    /// Report the node count of every graph of a toy obfuscation and evaluation when one parameter
    /// at a time is raised: a graph whose structure is independent of the parameters keeps its
    /// count. The hash's rounds are counted twice, since rounds before the first variable one
    /// build other graphs.
    #[test]
    #[ignore = "diagnostic report"]
    fn report_graph_growth_by_parameter() {
        let counts = |change: &dyn Fn(&mut Dio2Parameters, &mut (usize, usize))| {
            let (mut parameters, _) = toy();
            parameters.label_hash.rounds = 4;
            let mut shape = (1usize, 2usize);
            change(&mut parameters, &mut shape);
            parameters.primes = mxx_backends::openfhe_guard::gen_modulus_and_warmup(
                parameters.ring_dimension,
                parameters.primes.len(),
                parameters.crt_bits,
                None,
            )
            .unwrap();
            let (eval_bits, steps) = shape;
            let function = first_bit_function(eval_bits, steps);
            let execution =
                GraphOnly(CpuExecution::new(cpu_backend(parameters.rings().unwrap())), Vec::new());
            let mut dio2 = Dio2::new(parameters, execution, MemoryArtifactStore::default())
                .unwrap()
                .with_inputs_by_shape();
            let input = Dio2Function {
                function: function.clone(),
                y: vec![vec![false; function.obf_chunk_bits]; steps],
                initial_state: 0,
            };
            let obfuscation = dio2.obfuscate_with_hash_key(&input, [7; 32]).unwrap();
            dio2.evaluate(&obfuscation, &vec![vec![false; eval_bits]; steps]).unwrap();
            dio2.execution
                .1
                .iter()
                .map(|graph| {
                    let nodes = graph
                        .source
                        .scopes()
                        .values()
                        .map(|scope| scope.nodes().len())
                        .sum::<usize>();
                    format!("{}={nodes}", graph.source.name())
                })
                .collect::<Vec<_>>()
                .join(" ")
        };
        let changes: Vec<(&str, Box<dyn Fn(&mut Dio2Parameters, &mut (usize, usize))>)> = vec![
            ("base", Box::new(|_, _| {})),
            (
                "lwr=4,weight=2",
                Box::new(|p, _| {
                    p.prf.lwr_dimension = 4;
                    p.prf.support_weight = 2;
                    p.levels += 4;
                }),
            ),
            (
                "lwr=4,weight=3",
                Box::new(|p, _| {
                    p.prf.lwr_dimension = 4;
                    p.prf.support_weight = 3;
                    p.levels += 4;
                }),
            ),
            ("levels+4", Box::new(|p, _| p.levels += 4)),
            (
                "ring=16,input_modulus=32",
                Box::new(|p, _| {
                    p.ring_dimension = 16;
                    p.prf.input_modulus = 32;
                }),
            ),
            (
                "ring=16,input=32,output=16",
                Box::new(|p, _| {
                    p.ring_dimension = 16;
                    p.prf.input_modulus = 32;
                    p.prf.output_modulus = 16;
                }),
            ),
        ];
        for (name, change) in &changes {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| counts(change)));
            match result {
                Ok(counts) => eprintln!("growth {name}: {counts}"),
                Err(_) => eprintln!("growth {name}: failed"),
            }
        }
    }

    /// Report the graph regions built as repeated sibling copies of one body: for every scope,
    /// the child bodies (loops and calls) of one structure up to constants, with their count,
    /// size and the source locations that built them. Loop candidates, largest first.
    #[test]
    #[ignore = "diagnostic report"]
    fn report_repeated_sibling_bodies() {
        use mxx_ir_core::{FrozenGraphScopeId as Scope, graph::Graph, types::NodeId};
        use std::collections::{BTreeMap, BTreeSet, HashMap};
        let (parameters, _) = toy();
        let function = first_bit_function(1, 2);
        let execution =
            GraphOnly(CpuExecution::new(cpu_backend(parameters.rings().unwrap())), Vec::new());
        let mut dio2 = Dio2::new(parameters, execution, MemoryArtifactStore::default())
            .unwrap()
            .with_inputs_by_shape();
        let input = Dio2Function {
            function: function.clone(),
            y: vec![vec![false; function.obf_chunk_bits]; 2],
            initial_state: 0,
        };
        let obfuscation = dio2.obfuscate_with_hash_key(&input, [7; 32]).unwrap();
        dio2.evaluate(&obfuscation, &vec![vec![false; 1]; 2]).unwrap();
        struct Walk<'g> {
            graph: &'g Graph,
            prints: HashMap<Scope, (String, usize)>,
        }
        impl Walk<'_> {
            /// The structure of `scope` up to integer constants, and its node count with its
            /// descendants'.
            fn print(&mut self, scope: &Scope) -> (String, usize) {
                if let Some(known) = self.prints.get(scope) {
                    return known.clone();
                }
                let body = self.graph.scope(scope).expect("scope");
                let (mut text, mut size) = (String::new(), body.nodes().len());
                for (index, node) in body.nodes().iter().enumerate() {
                    let kind = format!("{:?}", node.kind());
                    let kind =
                        kind.split(|c: char| c.is_ascii_digit()).collect::<Vec<_>>().join("N");
                    text.push_str(&kind);
                    if let Some(child) = self.graph.child_scope_id(scope, NodeId(index as u64)) {
                        let (child_text, child_size) = self.print(&child);
                        text.push_str(&format!("{{{:x}}}", fxhash(&child_text)));
                        size += child_size;
                    }
                    text.push(';');
                }
                self.prints.insert(scope.clone(), (text.clone(), size));
                (text, size)
            }

            /// The source locations outside the DSL of the nodes of `scope` and its descendants.
            fn locations(&self, scope: &Scope, into: &mut BTreeSet<String>, depth: usize) {
                let Some(body) = self.graph.scope(scope) else { return };
                for (index, node) in body.nodes().iter().enumerate() {
                    if let Some(location) = node.source_location() &&
                        !location.file.contains("crates/dsl") &&
                        !location.file.contains("crates/ir-core")
                    {
                        into.insert(format!("{}:{}", location.file, location.line));
                    }
                    if depth > 0 &&
                        let Some(child) = self.graph.child_scope_id(scope, NodeId(index as u64))
                    {
                        self.locations(&child, into, depth - 1);
                    }
                }
            }
        }
        fn fxhash(text: &str) -> u64 {
            use std::hash::{Hash, Hasher};
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            text.hash(&mut hasher);
            hasher.finish()
        }
        for graph in &dio2.execution.1 {
            let source = &graph.source;
            // The integer families the graph's loops produce, by scope depth and count.
            let mut integers = BTreeMap::<(usize, String), usize>::new();
            for (scope, body) in source.scopes() {
                let depth = format!("{scope:?}").matches("parent").count();
                for node in body.nodes() {
                    if let mxx_ir_core::node::NodeKind::ParallelLoop(spec) = node.kind() &&
                        node.output_types().iter().all(|ty| {
                            matches!(ty, mxx_ir_core::types::WireType::IndexedFamily { element, .. }
                                if matches!(element.as_ref(), mxx_ir_core::types::WireType::Int))
                        })
                    {
                        *integers.entry((depth, format!("{:?}", spec.count))).or_default() += 1;
                    }
                }
            }
            eprintln!("integer families of {}: {integers:?}", source.name());
            let mut walk = Walk { graph: source, prints: HashMap::new() };
            let mut rows = Vec::new();
            for scope in source.scopes().keys() {
                let body = source.scope(scope).unwrap();
                let mut groups = BTreeMap::<String, Vec<Scope>>::new();
                for index in 0..body.nodes().len() {
                    if let Some(child) = source.child_scope_id(scope, NodeId(index as u64)) {
                        let (text, _) = walk.print(&child);
                        groups.entry(text).or_default().push(child);
                    }
                }
                for (_, children) in groups.into_iter().filter(|(_, group)| group.len() >= 3) {
                    let size = walk.print(&children[0]).1;
                    let mut locations = BTreeSet::new();
                    walk.locations(&children[0], &mut locations, 2);
                    // Where the parent was built: its own nodes outside the DSL.
                    let mut parent = BTreeSet::new();
                    walk.locations(scope, &mut parent, 0);
                    locations
                        .extend(parent.into_iter().map(|location| format!("parent:{location}")));
                    // The DIO2 code of the parent's ancestors.
                    let mut ancestor = Some(scope.clone());
                    while let Some(current) = ancestor {
                        let mut found = BTreeSet::new();
                        walk.locations(&current, &mut found, 0);
                        locations.extend(
                            found
                                .into_iter()
                                .filter(|location| location.contains("crates/io"))
                                .map(|location| format!("up:{location}")),
                        );
                        ancestor = match current {
                            Scope::ParallelBody { parent, .. } |
                            Scope::SequentialBody { parent, .. } => Some(*parent),
                            _ => None,
                        };
                    }
                    rows.push((children.len() * size, children.len(), size, locations));
                }
            }
            rows.sort_by(|a, b| b.0.cmp(&a.0));
            eprintln!("== {}: {} scopes", source.name(), source.scopes().len());
            for (total, count, size, locations) in rows.iter().take(25) {
                let locations = locations
                    .iter()
                    .filter(|location| location.starts_with("up:"))
                    .take(10)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(" ");
                eprintln!("{total:>8} = {count:>4} x {size:>6}  {locations}");
            }
        }
    }

    /// No matrix a GPU plan of the obfuscation or evaluation graph holds grows with the parts, the
    /// number of primes (beyond the `O(w_0)` rows and `O(w_0^2)` words of one operation), the
    /// label rows, the smudge digits, the PRF outputs, the steps or the chunks (graph-only, the
    /// parameter sets of [`graphs_do_not_grow_with_the_parameters`]): every family of matrices the
    /// plan keeps in a member arena has the same member count for both sets, including the
    /// singleton anchor; every other one is exported, spilled to its export, or a streamed
    /// carry, and every matrix (or family member) has at most `2 (w_0 + 2) w_0` rows and columns
    /// and `4 (w_0 + 2)^2` entries. The exceptions are the label hash's materialized label family
    /// and the carried label payloads, `v` members each (spec §14): a resident family whose member
    /// count is the same multiple of the label rows `v` in both sets is accepted. The resident
    /// families of one-word integers are listed.
    #[test]
    fn test_vram_audit_resident_families() {
        let audits = [(8u32, 5usize, 1usize, 2usize, 2usize, 1usize), (16, 3, 2, 3, 3, 2)].map(
            |(ring_dimension, primes, label_rows, digits, steps, eval_bits)| {
                let (mut parameters, _) = toy();
                parameters.ring_dimension = ring_dimension;
                parameters.primes = mxx_backends::openfhe_guard::gen_modulus_and_warmup(
                    ring_dimension,
                    primes,
                    parameters.crt_bits,
                    None,
                )
                .unwrap();
                parameters.prf.lwr_dimension = label_rows;
                parameters.smudge_digits = digits;
                let function = first_bit_function(eval_bits, steps);
                let execution = GraphOnly(
                    CpuExecution::new(cpu_backend(parameters.rings().unwrap())),
                    Vec::new(),
                );
                let mut dio2 =
                    Dio2::new(parameters.clone(), execution, MemoryArtifactStore::default())
                        .unwrap()
                        .with_inputs_by_shape();
                let input = Dio2Function {
                    function: function.clone(),
                    y: vec![vec![false; function.obf_chunk_bits]; steps],
                    initial_state: 0,
                };
                let obfuscation = dio2.obfuscate_with_hash_key(&input, [7; 32]).unwrap();
                dio2.evaluate(&obfuscation, &vec![vec![false; eval_bits]; steps]).unwrap();
                // Every S_0 field is published by a loop, including singleton
                // private/state/hint fields. An ordinary matrix output would
                // retain its allocation throughout refresh preimage generation.
                // The label-hash key graphs run before the obfuscation graph.
                let initial_graph = dio2
                    .execution
                    .1
                    .iter()
                    .find(|graph| graph.source.name() == "dio2-obfuscate")
                    .expect("the obfuscation graph ran");
                let anchor = &initial_graph.source.outputs()[ANCHOR_OUTPUT];
                assert!(
                    matches!(
                        initial_graph.root_scope().wire_types.get(&anchor.value),
                        Some(mxx_ir_core::types::ConcreteWireType::IndexedFamily { count: 1, .. })
                    ),
                    "all steps must share one published anchor"
                );
                let samples = initial_graph
                    .source
                    .scopes()
                    .values()
                    .flat_map(|scope| scope.nodes())
                    .filter(|node| {
                        matches!(node.kind(), mxx_ir_core::node::NodeKind::TrapdoorSample { .. })
                    })
                    .count();
                assert_eq!(samples, 1, "one shared trapdoor sampling site");
                let initial_outputs = initial_graph
                    .source
                    .outputs()
                    .iter()
                    .filter(|(name, _)| name.starts_with(INITIAL_OUTPUT))
                    .collect::<Vec<_>>();
                // Six row families (including separate ONEPUB), two components each, plus hint.
                assert_eq!(initial_outputs.len(), 13);
                for (name, output) in initial_outputs {
                    assert!(
                        matches!(
                            initial_graph.root_scope().wire_types.get(&output.value),
                            Some(mxx_ir_core::types::ConcreteWireType::IndexedFamily { .. })
                        ),
                        "{name} must be an indexed artifact"
                    );
                    assert!(
                        matches!(
                            initial_graph
                                .source
                                .root_scope()
                                .node(output.value.node)
                                .unwrap()
                                .kind(),
                            mxx_ir_core::node::NodeKind::ParallelLoop(_)
                        ),
                        "{name} must publish directly from its parallel loop"
                    );
                }
                let w0 = parameters.columns().unwrap();
                // The obfuscation and evaluation graphs, found by name: the label-hash key graph
                // runs first.
                let audit = [("obfuscate", "dio2-obfuscate"), ("evaluate", "dio2-evaluate")]
                    .into_iter()
                    .flat_map(|(name, source)| {
                        let graph = dio2
                            .execution
                            .1
                            .iter()
                            .find(|graph| graph.source.name() == source)
                            .unwrap_or_else(|| panic!("the {name} graph ran"));
                        residency(graph).into_iter().map(move |entry| (name, entry))
                    })
                    .collect::<Vec<_>>();
                (w0, label_rows, audit)
            },
        );
        let mut violations = Vec::new();
        for (w0, _, audit) in &audits {
            for (_, entry) in audit.iter().filter(|(_, entry)| entry.trapdoors) {
                assert_eq!(entry.count, Some(1), "shared anchor family: {}", entry.scope);
            }
            let bound = 2 * (w0 + 2) * w0;
            let mut totals = std::collections::BTreeMap::<_, u128>::new();
            for (graph, entry) in audit {
                *totals.entry((*graph, entry.class)).or_default() += entry.bytes;
                if let Some((rows, columns)) = entry.dimensions &&
                    (rows.max(columns) > bound || rows * columns > 4 * (w0 + 2) * (w0 + 2))
                {
                    violations
                        .push(format!("w0 {w0}: {graph} {} {} wide", entry.scope, entry.shape));
                }
            }
            eprintln!("residency (w0 {w0}): {totals:?}");
            for (graph, entry) in audit.iter().filter(|(_, entry)| entry.class == "integer") {
                eprintln!("integer family (w0 {w0}): {graph} {} {}", entry.scope, entry.shape);
            }
        }
        // The shared anchor and its public matrix have one member for every step count.
        let resident = |audit: &[(&str, crate::dio2::test_support::Residency)]| {
            audit
                .iter()
                .filter(|(_, entry)| entry.class == "resident")
                .map(|(graph, entry)| {
                    (
                        (graph.to_string(), entry.key.clone()),
                        (entry.count, entry.node.clone(), entry.shape.clone()),
                    )
                })
                .collect::<std::collections::BTreeMap<_, _>>()
        };
        let (first, second) = (resident(&audits[0].2), resident(&audits[1].2));
        let per_label = |count: &Option<u128>, labels: usize| {
            count.filter(|count| count % labels as u128 == 0).map(|count| count / labels as u128)
        };
        for (key, (count, node, shape)) in &first {
            let other = second.get(key).map(|(count, _, shape)| (count, shape));
            let labels = other.is_some_and(|(other, _)| {
                per_label(count, audits[0].1).is_some() &&
                    per_label(count, audits[0].1) == per_label(other, audits[1].1)
            });
            if other.map(|(count, _)| count) != Some(count) && !labels {
                violations.push(format!("{key:?} {node}: {shape} vs {other:?}"));
            }
        }
        for key in second.keys().filter(|key| !first.contains_key(*key)) {
            violations.push(format!("{key:?} is resident only for the second set"));
        }
        assert!(
            violations.is_empty(),
            "{} violations:\n{}",
            violations.len(),
            violations.join("\n")
        );
    }
}

#[cfg(test)]
mod params_test {
    use super::*;

    #[test]
    fn test_backend_rings_include_output_decoder_without_duplicates() {
        let (mut parameters, _) = super::super::test_support::toy();
        let rings = parameters.rings().unwrap();
        assert_eq!(rings.len(), 2);
        assert_eq!(rings[0].to_crt().0, parameters.pool().unwrap().to_crt().0);
        assert_eq!(rings[1].to_crt().0, vec![parameters.primes[0]]);
        assert_eq!(rings[1].ring_dimension(), parameters.ring_dimension);
        assert_eq!(rings[1].base_bits(), parameters.base_bits);
        parameters.primes.truncate(1);
        assert_eq!(parameters.rings().unwrap().len(), 1);
    }
}

#[cfg(test)]
mod input_storage_test {
    use super::*;
    use mxx_backends::MemoryArtifactStore;

    #[test]
    fn test_input_budget_counts_all_families_and_both_roles() {
        let (parameters, mut function) = super::super::test_support::toy();
        let helpers = super::super::step::helper_requirements(&parameters, &function).unwrap();
        let program = Kind::Last.program(&parameters, &function, &helpers).unwrap();
        let families = program.1.smudge().prf().selector_families();
        let members: u128 = families.iter().map(|family| family.members).sum();
        function.eval_chunk_bits = 0;
        assert!(2 * members <= RESIDENT_MEMBERS as u128);
        let small = InputStorage::new(&[0; 32], &function, &[(Kind::Last, &program)], true);
        assert!(small.manifests(true).is_empty());

        // Cross the combined budget while every individual coordinate/selector family
        // still fits. This catches the former per-family budget check.
        while (2 * members) << function.eval_chunk_bits <= RESIDENT_MEMBERS as u128 {
            function.eval_chunk_bits += 1;
        }
        assert!(families.iter().all(|family| {
            family.members << function.eval_chunk_bits <= RESIDENT_MEMBERS as u128
        }));
        let large = InputStorage::new(&[0; 32], &function, &[(Kind::Last, &program)], true);
        assert_eq!(large.public.artifacts.len(), families.len());
        assert_eq!(large.secret.artifacts.len(), families.len());
        for (bucket, family) in families.iter().enumerate() {
            let count = Some((family.members as u128) << function.eval_chunk_bits);
            assert_eq!(large.public.artifacts[&table_input("output", bucket)].family_count, count);
            assert_eq!(
                large.secret.artifacts[&selector_input("output", bucket)].family_count,
                count
            );
        }
    }

    #[test]
    fn test_input_artifacts_preserve_integers_and_discard_only_secrets() {
        let manifest = |role| Manifest {
            ir_version: IR_VERSION,
            production_id: ProductionId {
                spec_hash: SpecHash(derive(&[0; 32], role, &[])),
                execution_nonce: rand::random(),
            },
            artifacts: BTreeMap::from([(
                role.to_owned(),
                ManifestArtifact {
                    artifact_type: ArtifactType::Int,
                    family_count: Some(3),
                    availability: ArtifactAvailability::Transferred,
                    layout: None,
                },
            )]),
        };
        let storage = InputStorage { public: manifest("public"), secret: manifest("secret") };
        let integers = vec![(-129).into(), 0.into(), 256.into()];
        let mut public =
            BTreeMap::from([("public".into(), RuntimeValue::integer_values(integers.clone()))]);
        let mut secret =
            BTreeMap::from([("secret".into(), RuntimeValue::integer_values(integers.clone()))]);
        let mut store = MemoryArtifactStore::default();
        storage.publish(&mut store, &mut public, &mut secret).unwrap();
        assert!(public.is_empty() && secret.is_empty());
        for manifest in [&storage.public, &storage.secret] {
            let (name, descriptor) = manifest.artifacts.first_key_value().unwrap();
            for (index, expected) in integers.iter().enumerate() {
                let key = ArtifactKey {
                    production: manifest.production_id.clone(),
                    name: name.clone(),
                    index: Some(index as u128),
                };
                let ArtifactPayload::Bytes(bytes) = store.load(&key, descriptor).unwrap() else {
                    panic!("integer payload")
                };
                assert_eq!(&num_bigint::BigInt::from_signed_bytes_le(&bytes), expected);
            }
        }
        storage.discard_secret(&mut store).unwrap();
        assert!(store.load_manifest(&storage.secret.production_id).is_err());
        assert!(store.load_manifest(&storage.public.production_id).is_ok());
        assert!(storage.public_only().secret.artifacts.is_empty());
    }
}
