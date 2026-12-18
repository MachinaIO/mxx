//! The Program of one step (spec §6), its refresh targets, and the root objects its inputs read.
//!
//! Flow: `build_step` declares application payloads, then refresh-internal noise.
//! `prepare_refresh_payload` prepares encoded targets lazily inside each lane;
//! `decoded_keys` / `next_rows` apply the generic decoder to those targets.
//! `assemble_refreshed_rows` only routes the refreshed parts to the next step.
//! The chain never drops a modulus, so one Program serves the decoders of every prime.
//!
//! The step input `S_i` (the row families and hint) is a set of root objects (rows at `Q_0`, see
//! [`mxx_exponent_lut::rns_bgg::RnsBggRoot`]): `ONEPRIV` ([`PRIVATE_TAG`]), the state
//! ([`STATE_TAG`]), the labels `A_i[:, 0]` with the one-encoding `ONEPUB` as their last member
//! ([`PUBLIC_TAG`], the PRF's input family of `v + 1` members), the sign encodings of the chain
//! value `h_i` ([`CHAIN_TAG`]), the LUT helpers `HLP[k]` of every automorphism of the Program
//! helper declaration, and the anchor hint. Every Program input reads one of them under its root
//! tag, so the samplers' inputs (each PRF builds its own accumulator and input family) all read
//! the same rows. The evaluator-bit family ([`XBITS_TAG`]) and the label-hash input
//! ([`HASH_INPUT_TAG`]: the chain bits, the evaluator bits as signs, then `ONEPUB`) are derived
//! from the root objects outside the common body, rows and keys alike.
//!
//! The Program of a step that is followed by another one ([`build_step`]) computes,
//! besides the common body `Pi` with its selected data row, the σ sampler (uniform signs)
//! and its automorphisms, the label hash `(A_(i+1)[:, 0], h_(i+1)) = G(h_i, x_i)` (spec §6.4),
//! the CBD fresh noise of every refresh part (one PRF, one row of every part's blocks), and the
//! smudges of every part and prime (one PRF, one row of every smudge's columns per digit); the
//! last step's ([`build_step`]) computes `Pi` and the smudge of the output decoder. The Program
//! does not grow with the number of parts. The production graphs lower the Program with its CBD
//! and smudge rows deferred ([`mxx_exponent_lut::refresh::OutputDeclaration::deferred_outputs`]):
//! those rows are read one column block at a time and their families are lowered where their
//! members are read, while the label hash's families are materialized once and exported, and
//! each label or chain refresh lane reads one of their members ([`next_rows`]). The noise model
//! simulates the same Program eagerly.

use super::{Dio2Error, Dio2Parameters, Failure, StreamingFunction, function::StepWires};
#[cfg(test)]
use mxx_backends::poly::PolyParams;
use mxx_dsl::{Bytes, DslError, Family, Int, Mat, Preimage, Ring};
use mxx_exponent_lut::{
    program::{
        AttributeKnowledge, ExponentLutProgram, ExponentLutProgramBuilder, Operand, OutputId,
        WireId,
    },
    program_gadgets::{prf::SparseLwrPrf, turboshake128::TurboShake128Wires},
    refresh::{
        FreshSecretDeclaration, NoiseRefreshDeclaration, OutputDeclaration, SmudgeDeclaration,
    },
    rns_bgg::{
        Carrier, Key, PublicRow, RefreshPayload, RnsBggError, RnsBggMatrix, RnsBggNoiseRefresh,
        RnsBggRoot, RnsBggRow, Row, place_in_column,
    },
};
use mxx_ir_core::{IntExpr, node::ConcatAxis};

#[cfg(test)]
use std::collections::BTreeMap;
use std::collections::BTreeSet;

/// Root tag of `ONEPRIV`, the private encoding of one under the payload secret.
pub const PRIVATE_TAG: &str = "dio2/one-private";
/// Root tag of the state.
pub const STATE_TAG: &str = "dio2/state";
/// Root tag of the PRF's input family: label column `0`, then `ONEPUB`.
pub const PUBLIC_TAG: &str = "dio2/label-0";
/// Root tag of the sign encodings of the chain value `h_i`.
pub const CHAIN_TAG: &str = "dio2/chain";
/// Root tag of the label-hash input: the chain bits, the evaluator bits as signs `X^(n x_b)`
/// times `ONEPUB` (zero-padded to whole bytes), then `ONEPUB` as the unit.
pub const HASH_INPUT_TAG: &str = "dio2/hash-input";
/// Root tag of the public evaluator-bit monomial family, formed outside the common body.
pub const XBITS_TAG: &str = "dio2/xbits";
/// Fixed declaration domain shared by every step and chunk.
pub const UNIFORM_SEED: u64 = 0;

/// Apply a public monomial identically to a root key block or an encoded root row.
pub fn public_monomial(value: Mat, exponent: Int) -> Mat {
    value.multiply_monomial(exponent)
}

/// The exponent `x_monomial(bit, x_bit)` of evaluator bit `bit` of the chunk `chunk`.
pub fn xbits_exponent(
    function: &StreamingFunction,
    bit: Int,
    chunk: Int,
) -> Result<Int, mxx_dsl::DslError> {
    let set = chunk.bit(bit.clone())?.to_int();
    (function.x_monomial)(bit, set)
}

/// Member `bit` of the evaluator-bit family of chunk `chunk`: the public monomial of the bit
/// times the `ONEPUB` row `one` (spec §6.1).
pub fn xbits_row(
    function: &StreamingFunction,
    one: &RnsBggRow,
    bit: Int,
    chunk: Int,
) -> Result<RnsBggRow, mxx_dsl::DslError> {
    let exponent = xbits_exponent(function, bit, chunk)?;
    Ok((public_monomial(one.0.clone(), exponent.clone()), public_monomial(one.1.clone(), exponent)))
}

/// The key of [`xbits_row`]: the same public monomial times every block of the `ONEPUB` key
/// `one`.
pub fn xbits_key(
    function: &StreamingFunction,
    one: &RnsBggMatrix,
    bit: Int,
    chunk: Int,
) -> Result<RnsBggMatrix, mxx_dsl::DslError> {
    let exponent = xbits_exponent(function, bit, chunk)?;
    let block = |matrix: &Mat| public_monomial(matrix.clone(), exponent.clone());
    Ok(((block(&one.0.0), block(&one.0.1)), (block(&one.1.0), block(&one.1.1))))
}

/// Form the evaluator-bit family from the `ONEPUB` row component or key block `one`.
pub fn xbits_rows(
    function: &StreamingFunction,
    one: Mat,
    chunk: Int,
) -> Result<Family<Mat>, mxx_dsl::DslError> {
    mxx_dsl::parallel(function.eval_chunk_bits, |bit| {
        Ok(public_monomial(one.clone(), xbits_exponent(function, bit, chunk.clone())?))
    })
}

/// The member layout of the label-hash input family ([`HASH_INPUT_TAG`]): the `chain_bits`
/// chain bits, then the evaluator bits as signs `X^(n x_b)` times `ONEPUB` (zero-padded to whole
/// bytes: `x_b = 0` beyond the chunk), then `ONEPUB` as the unit. Rows, payloads and keys select
/// a member's source with the same expressions; every branch's index stays in range.
#[derive(Clone, Copy, Debug)]
pub struct HashInputLayout {
    chain: usize,
    unit: usize,
    ring_dimension: usize,
}

impl HashInputLayout {
    pub fn new(
        parameters: &Dio2Parameters,
        hash: &mxx_exponent_lut::program_gadgets::turboshake128::TurboShake128LabelHash,
    ) -> Self {
        Self {
            chain: parameters.chain_bits(),
            unit: hash.input_members() - 1,
            ring_dimension: parameters.ring_dimension as usize,
        }
    }

    /// `0` for a chain bit, `1` for an evaluator bit, `2` for the unit.
    pub fn region(&self, member: &Int) -> Int {
        let chain = member.clone().less(self.chain).to_int();
        let unit = member.clone().equal(self.unit).to_int();
        Int::constant(1).sub(chain).mul(unit.add(1usize))
    }

    /// The chain bit a chain member reads.
    pub fn chain_member(&self, member: &Int) -> Int {
        member.clone().rem(self.chain)
    }

    /// The sign exponent `n x_b` of evaluator bit `b = member - chain_bits` of `chunk`.
    pub fn sign(&self, chunk: &Int, member: &Int) -> Result<Int, DslError> {
        let bit = member.clone().add(self.unit + 1 - self.chain).rem(self.unit + 1);
        Ok(chunk.clone().bit(bit)?.to_int().mul(self.ring_dimension))
    }
}

/// Member `member` of the label-hash input rows ([`HashInputLayout`]): a chain row of `chain`, an
/// evaluator bit's sign times the `ONEPUB` row `one`, or `one`.
pub fn hash_input_row(
    layout: &HashInputLayout,
    chain: &Family<RnsBggRow>,
    one: &RnsBggRow,
    chunk: &Int,
    member: &Int,
) -> Result<RnsBggRow, DslError> {
    let sign = layout.sign(chunk, member)?;
    let bit = (public_monomial(one.0.clone(), sign.clone()), public_monomial(one.1.clone(), sign));
    mxx_dsl::select(
        layout.region(member),
        vec![chain.at(layout.chain_member(member)), bit, one.clone()],
    )
}

/// The clear payload of member `member` of the label-hash input: the carried chain payload, the
/// sign `X^(n x_b)` of an evaluator bit, or one.
pub fn hash_input_payload(
    layout: &HashInputLayout,
    chain: &Family<Mat>,
    ring: &Ring,
    chunk: &Int,
    member: &Int,
) -> Result<Mat, DslError> {
    let sign = layout.sign(chunk, member)?;
    mxx_dsl::select(
        layout.region(member),
        vec![
            chain.at(layout.chain_member(member)),
            ring.identity(1).multiply_monomial(sign),
            ring.identity(1),
        ],
    )
}

/// A root object of a step input.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RootObject {
    Private,
    State,
    /// Label column 0. Public keys also use member `v` for ONEPUB.
    Public,
    /// Separately carried ONEPUB row; its key is PUBLIC_TAG member `v`.
    One,
    /// Bit `b` of the chain value `h_i`, the sign encoding of `X^(n h_i[b])`.
    Chain,
    /// The helper of automorphism `automorphisms[member]`.
    Helper,
}

impl RootObject {
    /// Resolve the output connection recorded on this role's typed Program input.
    /// Names are used only at this declaration boundary; consumers keep OutputIds.
    pub fn outputs<'a>(self, program: &'a ExponentLutProgram) -> Result<&'a [OutputId], Dio2Error> {
        let name = match self {
            Self::Private => PRIVATE_TAG,
            Self::State => STATE_TAG,
            Self::Public | Self::One => PUBLIC_TAG,
            Self::Chain => HASH_INPUT_TAG,
            Self::Helper => return Ok(&[]),
        };
        let mut bindings = program
            .inputs()
            .values()
            .filter(|input| input.name() == Some(name) && !input.outputs().is_empty());
        let outputs = bindings.next().map_or(&[][..], |input| input.outputs());
        if bindings.next().is_some() {
            return Err(Dio2Error::Input("a role has duplicate output bindings"));
        }
        Ok(outputs)
    }
    pub fn output(self, program: &ExponentLutProgram) -> Result<OutputId, Dio2Error> {
        let [output] = self.outputs(program)? else {
            return Err(Dio2Error::Input("a scalar role has one output binding"));
        };
        Ok(*output)
    }
    /// The single declaration order for state families, initial artifacts, and refresh outputs.
    pub const ALL: [Self; 6] =
        [Self::Private, Self::State, Self::Public, Self::Chain, Self::Helper, Self::One];

    pub fn count(self, parameters: &Dio2Parameters, helpers: &[usize]) -> usize {
        match self {
            Self::Private | Self::State | Self::One => 1,
            Self::Public => parameters.label_rows(),
            Self::Chain => parameters.chain_bits(),
            Self::Helper => helpers.len(),
        }
    }

    pub fn rows(self, groups: &[Family<RnsBggRow>]) -> &Family<RnsBggRow> {
        &groups[Self::ALL.iter().position(|role| *role == self).expect("declared input role")]
    }

    /// Scalar bindings must be singleton families, including after an iterate boundary.
    pub fn scalar(self, groups: &[Family<RnsBggRow>]) -> Result<RnsBggRow, Dio2Error> {
        use mxx_dsl::GraphValue;
        let family = self.rows(groups);
        if family.schema().count != IntExpr::constant(1) {
            return Err(Dio2Error::Input("a scalar input requires a singleton family"));
        }
        Ok(family.at(0usize))
    }
}

/// Derive a root input key; helpers use the Program's canonical automorphism order.
pub fn root_key(
    helpers: &[usize],
    root: &RnsBggRoot,
    hash_key: Bytes,
    object: RootObject,
    member: Option<Int>,
) -> Result<RnsBggMatrix, RnsBggError> {
    match object {
        RootObject::Private => root.input_key(hash_key, PRIVATE_TAG, None),
        RootObject::State => root.input_key(hash_key, STATE_TAG, None),
        RootObject::Public | RootObject::One => root.input_key(hash_key, PUBLIC_TAG, member),
        RootObject::Chain => root.input_key(hash_key, CHAIN_TAG, member),
        RootObject::Helper => {
            let member = member
                .ok_or(RnsBggError::Binding("a helper key names its member"))?
                .expression()
                .map_err(|_| RnsBggError::Binding("a helper member is an index expression"))?;
            Ok(root.key(hash_key, RnsBggRoot::helper_tag(helper_automorphism(helpers, member))))
        }
    }
}

/// Select a helper automorphism without materializing helper rows.
pub fn helper_automorphism(helpers: &[usize], position: IntExpr) -> Int {
    Int::evaluate(
        IntExpr::Select {
            selector: Box::new(position),
            branches: helpers.iter().copied().map(IntExpr::constant).collect(),
        }
        .canonicalize(),
    )
}

/// Discover helper requirements once from the two uniform Program bodies.
pub fn helper_requirements(
    parameters: &Dio2Parameters,
    function: &StreamingFunction,
) -> Result<Vec<usize>, Dio2Error> {
    let mut helpers = BTreeSet::new();
    for blocks in [1, 0] {
        let (program, ..) = build_step(parameters, function, &[], blocks, None)?;
        helpers.extend(
            program
                .encryption_inputs()
                .helper_automorphisms(parameters.ring_dimension as usize)
                .map_err(|_| Dio2Error::Parameters("a LUT does not fit the ring"))?,
        );
    }
    Ok(helpers.into_iter().collect())
}

/// Two component parts for each next input and each padded anchor block.
/// This is used only when declaring the refresh; consumers read the declaration.
pub fn refresh_parts(parameters: &Dio2Parameters, helpers: &[usize]) -> Result<usize, Dio2Error> {
    let columns = parameters.columns()?;
    Ok(2 * (3 +
        parameters.label_rows() +
        parameters.chain_bits() +
        helpers.len() +
        super::anchor_columns(columns).div_ceil(2 * columns)))
}

/// Build one step in two stages: prepare its payloads, then append refresh noise.
/// `blocks == 0` is the final state decoder, with no next secret or label update.
/// `noise_chunk = Some(chunk)` declares one representative label and chain output and one
/// smudge digit; the noise audit restores all protocol counts and digit weights.
/// A refreshing step also returns the label-hash families, which its lowering exports
/// (`ProgramBuild::lower_deferred_exporting`).
pub fn build_step(
    parameters: &Dio2Parameters,
    function: &StreamingFunction,
    helpers: &[usize],
    blocks: usize,
    noise_chunk: Option<&[bool]>,
) -> Result<StepProgram, Dio2Error> {
    let mut builder = ExponentLutProgramBuilder::new();
    // First prepare what the next step must receive; then append the decoder noise.
    // Both stages share this builder so their typed output handles remain connected.
    let (fresh_secret, hash) = declare_step_payloads(
        &mut builder,
        parameters,
        function,
        helpers,
        blocks != 0,
        noise_chunk,
    )?;
    let output = declare_refresh_noise(
        &mut builder,
        parameters,
        blocks,
        fresh_secret,
        noise_chunk.is_some(),
    )?;
    Ok((builder.finish(Vec::new())?, output, hash))
}

/// A step Program, its refresh or decoder declaration, and (refreshing steps) the families of
/// its label hash.
pub type StepProgram = (ExponentLutProgram, OutputDeclaration, Option<TurboShake128Wires>);

/// The label hash's error as a step error.
pub(crate) fn hash_error(
    error: mxx_exponent_lut::program_gadgets::turboshake128::TurboShake128Error,
) -> Dio2Error {
    match error {
        mxx_exponent_lut::program_gadgets::turboshake128::TurboShake128Error::Program(error) => {
            Dio2Error::Program(error)
        }
        _ => Dio2Error::Parameters("the label hash does not fit the ring or one block"),
    }
}

/// Stage 1: streaming transition, next secret and its helpers, and the label hash.
#[allow(clippy::type_complexity)]
fn declare_step_payloads(
    builder: &mut ExponentLutProgramBuilder,
    parameters: &Dio2Parameters,
    function: &StreamingFunction,
    helpers: &[usize],
    refreshing: bool,
    noise_chunk: Option<&[bool]>,
) -> Result<(Option<FreshSecretDeclaration>, Option<TurboShake128Wires>), Dio2Error> {
    // state is the current private state encoding. x is the evaluator chunk;
    // y and data are the obfuscator chunk and the selected streaming-function row.
    let state = builder.input(AttributeKnowledge::PrivatePayload)?;
    builder.name_input(state, STATE_TAG)?;
    let x = builder.input_family(
        IntExpr::constant(function.eval_chunk_bits),
        AttributeKnowledge::PublicPayload,
    )?;
    builder.name_input(x, XBITS_TAG)?;
    let y = builder.rhs_family(IntExpr::constant(function.obf_chunk_bits))?;
    builder.name_rhs(y, super::scheme::Y_INPUT)?;
    let data = builder.data_family(function.data_width(), Some(function.data_bound()))?;
    builder.name_data(data, super::scheme::STEP_DATA_INPUT)?;
    let new_state = function.build(builder, &StepWires { state, x, y, data })?;
    // Feedback records which computed output replaces the state input after refresh.
    // The final step exposes this same output to its terminal decoder instead.
    let state_output = builder.declare_output(Operand::Scalar(new_state))?;
    builder.bind_outputs(state, vec![state_output])?;
    if !refreshing {
        return Ok((None, None));
    }

    // This declares the PRF computation of the next masking secret, not fresh error.
    // Chunk-specific PRF tables and the current labels supply its input dependence.
    let mut fresh_secret = FreshSecretDeclaration::declare(
        builder,
        &parameters.prf,
        parameters.ring_dimension as usize,
        UNIFORM_SEED,
    )?;
    name_prf_inputs(builder, fresh_secret.prf())?;
    // The PRF starts from ONEPRIV: private one, with target (payload_secret, 1).
    // Its two root-row payload terms are payload_secret * G and G (subtracted
    // in the encoding relation). Pass this INPUT through so refresh preserves
    // private one for the next step; this is not the PRF result. The declaration
    // above already registered the separate fresh-secret output.
    let private = fresh_secret.prf().initial_input();
    let output = builder.declare_output(Operand::Scalar(private))?;
    builder.bind_outputs(private, vec![output])?;
    // A helper index k denotes X -> X^k, not a fresh PRF sample or noise width.
    // k=1 is the identity: its helper reuses the fresh-secret encoding directly.
    let nonidentity = helpers.iter().copied().filter(|sigma| *sigma != 1);
    // Production lowers the label hash as a chain of its own part Programs (`super::hash`),
    // whose final families the refresh reads; the step Program has no hash input.
    if noise_chunk.is_none() && !parameters.label_pass_through() {
        fresh_secret.declare_automorphism_family(builder, nonidentity.collect())?;
        return Ok((Some(fresh_secret), None));
    }
    // The label hash reads the chain value, the evaluator bits as signs and ONEPUB as one
    // public family, and produces the next labels and chain value (spec §6.4).
    let hash = parameters.label_hash(function.eval_chunk_bits)?;
    let message = builder
        .input_family(IntExpr::constant(hash.input_members()), AttributeKnowledge::PublicPayload)?;
    builder.name_input(message, HASH_INPUT_TAG)?;
    if parameters.label_pass_through() {
        // Planning diagnostic: the refresh reads the labels (the PRF input) and the chain bits
        // (the first members of the hash input) themselves, so no hash is evaluated.
        let wires = TurboShake128Wires {
            labels: Some(fresh_secret.prf().input_vector()),
            chain: Some(message),
        };
        if noise_chunk.is_some() {
            fresh_secret.declare_automorphisms(builder, nonidentity)?;
            // As for the hash: one label and one chain bit represent their families.
            let label = builder.declare_output(Operand::Member {
                family: fresh_secret.prf().input_vector(),
                index: IntExpr::constant(0),
            })?;
            builder.bind_outputs(fresh_secret.prf().input_vector(), vec![label])?;
            let bit = builder
                .declare_output(Operand::Member { family: message, index: IntExpr::constant(0) })?;
            builder.bind_outputs(message, vec![bit])?;
        } else {
            fresh_secret.declare_automorphism_family(builder, nonidentity.collect())?;
        }
        return Ok((Some(fresh_secret), Some(wires)));
    }
    let wires = hash.append(builder, message).map_err(hash_error)?;
    // Analysis needs individual helper outputs to inspect each error bound.
    // All helpers are automorphisms of the SAME fresh secret.
    fresh_secret.declare_automorphisms(builder, nonidentity)?;
    // One label and one chain bit represent their families: the noise simulation bounds a
    // family body once, over every member. They feed the PRF input and the hash input of
    // the next step.
    let (labels, chain) = hash_families(&wires)?;
    let label =
        builder.declare_output(Operand::Member { family: labels, index: IntExpr::constant(0) })?;
    builder.bind_outputs(fresh_secret.prf().input_vector(), vec![label])?;
    let bit =
        builder.declare_output(Operand::Member { family: chain, index: IntExpr::constant(0) })?;
    builder.bind_outputs(message, vec![bit])?;
    Ok((Some(fresh_secret), Some(wires)))
}

/// The label and chain families of a refreshing step's label hash.
pub(crate) fn hash_families(wires: &TurboShake128Wires) -> Result<(WireId, WireId), Dio2Error> {
    match (wires.labels, wires.chain) {
        (Some(labels), Some(chain)) => Ok((labels, chain)),
        _ => Err(Dio2Error::Input("the label hash outputs labels and a chain value")),
    }
}

/// Stage 2: append the decoder's fresh-error and smudge PRFs to the same Program.
/// These outputs are deferred; the common refresh APIs evaluate the needed
/// columns inside each refresh call. No application payload is constructed here.
fn declare_refresh_noise(
    builder: &mut ExponentLutProgramBuilder,
    parameters: &Dio2Parameters,
    blocks: usize,
    fresh_secret: Option<FreshSecretDeclaration>,
    representative: bool,
) -> Result<OutputDeclaration, Dio2Error> {
    // Analysis declares one digit and restores its full weight/event budget later.
    // Production retains every digit and one decoder per component/CRT prime.
    let digits = if representative { 1 } else { parameters.smudge_digits };
    let (refresh, layout, role) = if let Some(fresh_secret) = fresh_secret {
        let refresh = NoiseRefreshDeclaration::declare(
            builder,
            &parameters.prf,
            parameters.ring_dimension as usize,
            (blocks, parameters.columns()?),
            UNIFORM_SEED,
            fresh_secret,
        )?;
        name_prf_inputs(builder, refresh.fresh().prf())?;
        (Some(refresh), (blocks * parameters.primes.len(), parameters.columns()?, digits), "smudge")
    } else {
        (None, (1, 1, digits), "output")
    };
    let smudge = SmudgeDeclaration::declare(
        builder,
        &parameters.prf,
        parameters.ring_dimension as usize,
        layout,
        (UNIFORM_SEED, role),
    )?;
    name_prf_inputs(builder, smudge.prf())?;
    Ok(match refresh {
        Some(refresh) => OutputDeclaration::Refresh { refresh, smudge },
        None => OutputDeclaration::Decode(smudge),
    })
}

/// Each PRF declares its own wires, but reads the same root ONEPRIV and label-column-0 rows.
fn name_prf_inputs(
    builder: &mut ExponentLutProgramBuilder,
    prf: &SparseLwrPrf,
) -> Result<(), Dio2Error> {
    builder.name_input(prf.initial_input(), PRIVATE_TAG)?;
    builder.name_input(prf.input_vector(), PUBLIC_TAG)?;
    Ok(())
}

/// Statically selected payload kinds. Each kind owns a separate parallel loop
/// and preimage artifact; global part numbers still name the same noise PRFs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RefreshTarget {
    Private,
    One,
    State,
    Labels,
    Chain,
    Helpers,
    Anchor,
}

impl RefreshTarget {
    pub(crate) const ALL: [Self; 7] = [
        Self::Private,
        Self::One,
        Self::State,
        Self::Labels,
        Self::Chain,
        Self::Helpers,
        Self::Anchor,
    ];

    pub(crate) fn parts(
        self,
        parameters: &Dio2Parameters,
        helpers: usize,
    ) -> Result<std::ops::Range<usize>, Dio2Error> {
        let (labels, chain) = (parameters.label_rows(), parameters.chain_bits());
        let (start, count) = match self {
            Self::Private => (0, 1),
            Self::One => (1, 1),
            Self::State => (2, 1),
            Self::Labels => (3, labels),
            Self::Chain => (3 + labels, chain),
            Self::Helpers => (3 + labels + chain, helpers),
            Self::Anchor => (3 + labels + chain + helpers, anchor_blocks(parameters)?),
        };
        Ok(2 * start..2 * (start + count))
    }

    /// Number of real decoder columns; the final anchor part may be partial.
    pub(crate) fn preimage_columns(
        self,
        parameters: &Dio2Parameters,
        helpers: usize,
    ) -> Result<usize, Dio2Error> {
        Ok(if self == Self::Anchor {
            super::anchor_columns(parameters.columns()?)
        } else {
            self.parts(parameters, helpers)?.len() * parameters.columns()?
        })
    }

    pub(crate) fn artifact(self) -> String {
        let name = match self {
            Self::Private => "private",
            Self::One => "one",
            Self::State => "state",
            Self::Labels => "labels",
            Self::Chain => "chain",
            Self::Helpers => "helpers",
            Self::Anchor => "anchor",
        };
        format!("dio2/refreshing/preimages/{name}")
    }
}

/// Build only this statically chosen kind's payload inside its consuming lane.
/// Fresh-secret components are common to every refresh; target arithmetic and
/// destination keys are constructed only by the selected Rust match arm.
/// `hash_output(kind, member)` reads member `member` of the label hash's label (`Labels`) or
/// chain (`Chain`) family, a public encoding of public scale `4^w` or `2^rounds`.
fn prepare_refresh_payload<C: Carrier>(
    refresh: &RnsBggNoiseRefresh<'_, C, Dio2Error>,
    parameters: &Dio2Parameters,
    next_root: &RnsBggRoot,
    anchor_matrix: &dyn Fn() -> Mat,
    hash_output: &dyn Fn(RefreshTarget, Int) -> Result<C::Public, Dio2Error>,
    kind: RefreshTarget,
    part_index: &Int,
    column: IntExpr,
) -> Result<RefreshPayload, Dio2Error> {
    let (fresh_secret_component, one_component, fresh_secret_encoding) = refresh.mask()?;
    let range = kind.parts(parameters, refresh.helpers().len())?;
    let local = part_index.clone().sub(range.start);
    let member = local.clone().div(2usize);
    let component_index = local.rem(2usize);
    let ring = refresh.ring()?;
    let input_key = |role, member| {
        root_key(refresh.helpers(), next_root, next_root.hash_key_input(), role, member)
    };
    let select_key = |key: Key| {
        mxx_dsl::select(
            component_index.clone(),
            vec![a_prime_block(&key, 0), a_prime_block(&key, 1)],
        )
    };
    let column_range = |start: IntExpr| mxx_ir_core::node::IndexRange {
        end: start.clone() + IntExpr::constant(1),
        start,
    };
    let (encoding, destination_key) = match kind {
        RefreshTarget::Private => (
            refresh.payload(RootObject::Private.output(refresh.program())?)?,
            select_key(input_key(RootObject::Private, None)?)?,
        ),
        RefreshTarget::One => (
            fresh_secret_encoding,
            select_key(input_key(
                RootObject::Public,
                Some(Int::constant(parameters.label_rows())),
            )?)?,
        ),
        RefreshTarget::State => (
            refresh.payload(RootObject::State.output(refresh.program())?)?,
            select_key(input_key(RootObject::State, None)?)?,
        ),
        RefreshTarget::Labels | RefreshTarget::Chain => {
            // `N = MulPub(H, E^sigma)` with the hash output's public scale removed inside the
            // decomposition (spec §6.5): target `mono(A_(i+1)[r]) (sigma_bar, 1)` or
            // `X^(n h_(i+1)[b]) (sigma_bar, 1)`.
            let (scale, object) = match kind {
                RefreshTarget::Labels => (parameters.label_scale_log2(), RootObject::Public),
                _ => (parameters.chain_scale_log2(), RootObject::Chain),
            };
            let output = hash_output(kind, member.clone())?;
            let encoding = fresh_secret_encoding.mul_public_scaled(
                refresh.chain(),
                refresh.level(),
                &output,
                scale,
            )?;
            (encoding, select_key(input_key(object, Some(member))?)?)
        }
        RefreshTarget::Helpers => {
            let encoding = if let Some(output) =
                refresh.declaration().refresh().and_then(|declaration| declaration.helper_blocks())
            {
                let count = refresh.helpers().len() - 1;
                let block = member.clone().add(count - 1).rem(count).expression()?;
                let secret = refresh.payload_block(output, block)?.component(1);
                let transformed = C::from_components(secret, one_component.clone());
                mxx_dsl::select(
                    member.clone().equal(0usize),
                    vec![transformed, fresh_secret_encoding],
                )?
            } else {
                fresh_secret_encoding
            };
            (encoding, select_key(input_key(RootObject::Helper, Some(member))?)?)
        }
        RefreshTarget::Anchor => {
            let block = member.mul(2usize).add(component_index.clone()).expression()?;
            let absolute = block * IntExpr::constant(parameters.columns()?) + column.clone();
            let key = anchor_matrix().slice(None, Some(column_range(absolute)));
            (C::zero(&ring, parameters.columns()?), key)
        }
    };
    Ok(RefreshPayload {
        component: mxx_dsl::select(
            component_index,
            vec![encoding.component(0), encoding.component(1)],
        )?,
        destination_key: if kind == RefreshTarget::Anchor {
            destination_key
        } else {
            destination_key.slice(None, Some(column_range(column)))
        }
        .reduce_modulus(&ring),
        secret_components: (fresh_secret_component, one_component),
    })
}

fn anchor_blocks(parameters: &Dio2Parameters) -> Result<usize, Dio2Error> {
    Ok(super::anchor_columns(parameters.columns()?).div_ceil(2 * parameters.columns()?))
}

/// The decoded keys of every refresh target of a refreshing step (obfuscation); `hash_output`
/// reads a member of the label hash's exported label or chain family.
pub(crate) fn decoded_keys<T: mxx_dsl::GraphValue>(
    refresh: &RnsBggNoiseRefresh<'_, Key, Dio2Error>,
    parameters: &Dio2Parameters,
    next: &RnsBggRoot,
    anchor: &dyn Fn() -> Mat,
    hash_output: &dyn Fn(RefreshTarget, Int) -> Result<Key, Dio2Error>,
    consume: impl Fn(Mat) -> T,
) -> Result<Vec<(RefreshTarget, Family<T>)>, Dio2Error> {
    RefreshTarget::ALL
        .into_iter()
        .map(|kind| {
            let keys = refresh.preprocess_keys(
                kind.parts(parameters, refresh.helpers().len())?,
                kind.preimage_columns(parameters, refresh.helpers().len())?,
                |part, column| {
                    prepare_refresh_payload(
                        refresh,
                        parameters,
                        next,
                        anchor,
                        hash_output,
                        kind,
                        &part,
                        column,
                    )
                },
                &consume,
            )?;
            Ok((kind, keys))
        })
        .collect()
}

pub fn output_key(
    refresh: &RnsBggNoiseRefresh<'_, Key, Dio2Error>,
    parameters: &Dio2Parameters,
) -> Result<Mat, Dio2Error> {
    Ok(key_rows(
        refresh.output(RootObject::State.output(&*refresh.program())?, parameters.primes[0])?,
    ))
}

/// The clear public payloads the next step's inputs carry: `X^(stride A_(i+1)[r])` of the `v`
/// labels and `X^(n h_(i+1)[b])` of the chain bits.
pub type NextPayloads = (Family<Mat>, Family<Mat>);

/// The refreshed step input `S_(i+1)` of a refreshing step (evaluation), and the clear payloads
/// of its labels and chain bits: the label hash's output payloads with their public scales
/// removed, read once per step. `hash_output` reads a member of the label hash's exported label
/// or chain family with its payload.
pub(crate) fn next_rows(
    refresh: &RnsBggNoiseRefresh<'_, Row, Dio2Error>,
    parameters: &Dio2Parameters,
    next: &RnsBggRoot,
    anchor: &dyn Fn() -> Mat,
    hash_output: &dyn Fn(RefreshTarget, Int) -> Result<PublicRow, Dio2Error>,
    rows: &(Vec<Family<mxx_exponent_lut::rns_bgg::RnsBggRow>>, Mat),
    preimages: &[(RefreshTarget, Family<Preimage>, Int)],
) -> Result<(Vec<Family<mxx_exponent_lut::rns_bgg::RnsBggRow>>, Mat, NextPayloads), Dio2Error> {
    let payloads = |kind: RefreshTarget, count: usize, scale: u32| {
        // The pass-through diagnostic carries unscaled payloads.
        let weight = refresh.chain().inverse_scale(0, scale)?;
        if weight.is_none() && !parameters.label_pass_through() {
            return Err(Dio2Error::Input("a label-hash output carries a public scale"));
        }
        let failure = Failure::default();
        let family = mxx_dsl::parallel(count, |member| {
            failure.keep(hash_output(kind, member).map(|(_, _, alpha)| match &weight {
                Some(weight) => weight.clone() * alpha,
                None => alpha,
            }))
        });
        failure.finish(family)
    };
    let next_payloads = (
        payloads(RefreshTarget::Labels, parameters.label_rows(), parameters.label_scale_log2())?,
        payloads(RefreshTarget::Chain, parameters.chain_bits(), parameters.chain_scale_log2())?,
    );
    // Prepare target keys inside the column lane that consumes them.
    let refreshed =
        |kind: RefreshTarget, index: Int, column: Option<IntExpr>| -> Result<Mat, Dio2Error> {
            let (_, preimages, first) = preimages
                .iter()
                .find(|(group, _, _)| *group == kind)
                .ok_or(Dio2Error::Input("missing refresh preimage group"))?;
            let first_part = kind.parts(parameters, refresh.helpers().len())?.start;
            refresh.evaluate_row(
                index.clone(),
                |column| {
                    prepare_refresh_payload(
                        refresh,
                        parameters,
                        next,
                        anchor,
                        hash_output,
                        kind,
                        &index,
                        column,
                    )
                },
                &rows.1,
                (preimages, first.clone(), first_part),
                column,
            )
        };
    let (rows, hint) = assemble_refreshed_rows(parameters, refresh.helpers().len(), refreshed)?;
    Ok((rows, hint, next_payloads))
}

/// Route already-refreshed component parts into the next input families and anchor hint.
/// Every call to `refreshed` performs the noise refresh for one component.
fn assemble_refreshed_rows(
    parameters: &Dio2Parameters,
    helper_count: usize,
    refreshed: impl Fn(RefreshTarget, Int, Option<IntExpr>) -> Result<Mat, Dio2Error>,
) -> Result<(Vec<Family<RnsBggRow>>, Mat), Dio2Error> {
    let target = |kind: RefreshTarget, member: Int| -> Result<RnsBggRow, Dio2Error> {
        let start = kind.parts(parameters, helper_count)?.start;
        let failure = Failure::default();
        let rows = mxx_dsl::parallel(2usize, |component| {
            failure.keep(refreshed(
                kind,
                member.clone().mul(2usize).add(start).add(component),
                None,
            ))
        });
        let rows = failure.finish(rows)?;
        Ok((rows.at(0usize), rows.at(1usize)))
    };
    let group = |kind: RefreshTarget| -> Result<Family<RnsBggRow>, Dio2Error> {
        let count = kind.parts(parameters, helper_count)?.len() / 2;
        let failure = Failure::default();
        let rows = mxx_dsl::parallel(count, |member| failure.keep(target(kind, member)));
        failure.finish(rows)
    };
    let private = group(RefreshTarget::Private)?;
    let one = group(RefreshTarget::One)?;
    let state = group(RefreshTarget::State)?;
    let helpers = group(RefreshTarget::Helpers)?;
    // Only route already-refreshed rows here; no alternative payload arithmetic.
    let public = group(RefreshTarget::Labels)?;
    let chain = group(RefreshTarget::Chain)?;
    let range = RefreshTarget::Anchor.parts(parameters, helper_count)?;
    let columns = parameters.columns()?;
    let hint_columns = super::anchor_columns(columns);
    // Only real anchor columns are refreshed. The final part is partial: no
    // padding matrix, unused decoder keys, or discarded preimages are produced.
    let hint = parallel_sum(hint_columns, |column| {
        let part = column.clone().div(columns).add(range.start);
        let local = column.clone().rem(columns).expression()?;
        let row = refreshed(RefreshTarget::Anchor, part, Some(local))?;
        Ok(vec![place_in_column(row, hint_columns, &column.expression()?)])
    })?
    .remove(0);
    Ok((vec![private, state, public, chain, helpers, one], hint))
}

pub fn output_plaintext(
    refresh: &RnsBggNoiseRefresh<'_, Row, Dio2Error>,
    parameters: &Dio2Parameters,
    hint: &Mat,
    preimage: Preimage,
) -> Result<Mat, Dio2Error> {
    let ring = refresh.ring()?;
    let row = refresh
        .output(RootObject::State.output(&*refresh.program())?, parameters.primes[0])?
        .swap_remove(0);
    let q = parameters.primes[0];
    let plaintext = Ring::from_crt_moduli(vec![IntExpr::from(q)], parameters.ring_dimension);
    Ok(mxx_exponent_lut::decoder::unmask::centered_decode(
        &ring,
        &refresh.modulus()?,
        &plaintext,
        hint.clone(),
        preimage,
        row,
    ))
}

/// Independent terms followed by the canonical member sum recognized by the backend.
/// No application concurrency limit is imposed; the planner chooses wave width.
/// A singleton uses its term directly; larger counts retain the same graph structure.
fn parallel_sum(
    count: usize,
    term: impl Fn(Int) -> Result<Vec<Mat>, Dio2Error>,
) -> Result<Vec<Mat>, Dio2Error> {
    let failure = std::cell::RefCell::new(None);
    let result = mxx_exponent_lut::rns_bgg::parallel_component_sum(count, |index| {
        term(index).map_err(|error| {
            failure.borrow_mut().get_or_insert(error);
            mxx_exponent_lut::rns_bgg::RnsBggError::Binding("a component term failed")
        })
    });
    if let Some(error) = failure.into_inner() {
        return Err(error);
    }
    Ok(result?)
}

/// The decoded key rows `[K_0; K_1]` of decoded key entries.
fn key_rows(decoded: Vec<Mat>) -> Mat {
    Mat::concat(ConcatAxis::Rows, decoded)
}

/// `A'_(j) = [K_(0j); K_(1j)]` of a root key, `2 x w_0`.
fn a_prime_block(key: &Key, component: usize) -> Mat {
    let (top, bottom) = match component {
        0 => (key.0.0.clone(), key.1.0.clone()),
        _ => (key.0.1.clone(), key.1.1.clone()),
    };
    Mat::concat(ConcatAxis::Rows, vec![top, bottom])
}

#[cfg(test)]
mod refresh_test {
    use super::*;
    use crate::dio2::test_support::toy;
    use mxx_backends::{MemoryArtifactStore, authority::CpuExecution, backend::poly::cpu_backend};
    use mxx_dsl::DslContext;
    use mxx_exponent_lut::api::{StageExecution, StageGraph, execute_graph};
    use num_bigint::BigInt;
    use std::collections::BTreeMap;

    #[test]
    fn test_symbolic_smudge_weights_match_modular_weights_without_node_growth() {
        let (mut parameters, _) = toy();
        let root = parameters.root(rand::random()).unwrap();
        let chain = parameters.chain(&root).unwrap();
        let level = parameters.decoding_level();
        let ring = chain.ring(level).unwrap();
        let modulus = chain.level(level).unwrap().modulus().as_ref().clone();
        let mut execution = CpuExecution::new(cpu_backend(parameters.rings().unwrap()));
        let mut expected_nodes = None;
        for digits in [1, 3, 60, 306] {
            parameters.smudge_digits = digits;
            let coefficients = mxx_dsl::parallel(digits, |index| {
                Ok(mxx_exponent_lut::rns_bgg::smudge_weight(
                    &ring,
                    &modulus,
                    parameters.prf.output_modulus,
                    index.expression()?,
                )
                .coefficients()
                .at(0))
            })
            .unwrap();
            let graph = DslContext::new("dio2-smudge-weights")
                .output("weights", coefficients)
                .unwrap()
                .build()
                .unwrap();
            let nodes =
                graph.graph.scopes().values().map(|scope| scope.nodes().len()).sum::<usize>();
            if let Some(expected) = expected_nodes {
                assert_eq!(nodes, expected);
            } else {
                expected_nodes = Some(nodes);
            }
            let output = execute_graph(
                StageGraph::new(graph, BTreeMap::new(), BTreeMap::new()),
                &mxx_ir_core::ParamEnv::default(),
                &mut execution,
                &mut MemoryArtifactStore::default(),
                |_| Ok(()),
            )
            .unwrap();
            let actual = <CpuExecution as StageExecution<MemoryArtifactStore>>::download_integers(
                &execution,
                &output.outputs["weights"],
            )
            .unwrap();
            let expected = mxx_exponent_lut::rns_bgg::smudge_weights(
                parameters.prf.output_modulus,
                parameters.smudge_digits,
                &modulus,
            )
            .into_iter()
            .map(BigInt::from)
            .collect::<Vec<_>>();
            assert_eq!(actual, expected);
        }
    }
}

#[cfg(test)]
mod step_test {
    use super::*;
    use crate::dio2::test_support::toy;
    use mxx_backends::{
        MemoryArtifactStore,
        authority::CpuExecution,
        backend::poly::cpu_backend,
        poly::{
            Poly, PolyParams,
            dcrt::{params::DCRTPolyParams, poly::DCRTPoly},
        },
    };
    use mxx_exponent_lut::{
        api::{StageExecution, StageGraph, execute_graph},
        program::LutOutputRepresentation,
        program_gadgets::prf::PrfKeys,
        rns_bgg::RnsBggDerivedWorkload,
    };
    use rand::Rng;

    /// Appending refresh noise must preserve the prepared payload ports and names.
    /// The final step prepares only the state; intermediate steps prepare a mask
    /// before either refresh-internal sampler is declared.
    #[test]
    fn refresh_target_ranges_partition_parts_and_preimage_offsets() {
        let (parameters, function) = crate::dio2::test_support::toy();
        let helpers = helper_requirements(&parameters, &function).unwrap();
        let primes = parameters.primes.len();
        let mut end = 0;
        let mut names = std::collections::BTreeSet::new();
        for kind in RefreshTarget::ALL {
            let range = kind.parts(&parameters, helpers.len()).unwrap();
            assert_eq!(range.start, end);
            assert!(!range.is_empty());
            assert!(names.insert(kind.artifact()));
            for part in range.clone() {
                for prime in 0..primes {
                    let local = (part - range.start) * primes + prime;
                    assert_eq!(range.start + local / primes, part);
                    assert_eq!(local % primes, prime);
                }
            }
            end = range.end;
        }
        assert_eq!(end, refresh_parts(&parameters, &helpers).unwrap());
    }

    #[test]
    fn payload_preparation_is_a_prefix_of_the_refresh_program() {
        let (parameters, function) = toy();
        let helpers = helper_requirements(&parameters, &function).unwrap();
        for refreshing in [false, true] {
            for noise_chunk in [None, Some(&[false][..])] {
                let mut builder = ExponentLutProgramBuilder::new();
                let (fresh_secret, hash) = declare_step_payloads(
                    &mut builder,
                    &parameters,
                    &function,
                    &helpers,
                    refreshing,
                    noise_chunk,
                )
                .unwrap();
                assert_eq!(fresh_secret.is_some(), refreshing);
                // Production lowers the label hash as its own part Programs.
                assert_eq!(hash.is_some(), refreshing && noise_chunk.is_some());
                let payloads = builder.finish(Vec::new()).unwrap();
                let blocks =
                    if refreshing { refresh_parts(&parameters, &helpers).unwrap() } else { 0 };
                let (program, output, _) =
                    build_step(&parameters, &function, &helpers, blocks, noise_chunk).unwrap();
                let boundary = payloads.outputs().len();
                assert_eq!(&program.outputs()[..boundary], payloads.outputs());
                for (wire, input) in payloads.inputs() {
                    assert_eq!(program.inputs()[wire].name(), input.name());
                }
                assert!(output.smudge().output().index() >= boundary);
                if let Some(refresh) = output.refresh() {
                    assert!(refresh.fresh_secret_output().index() < boundary);
                    assert!(refresh.one_output().index() < boundary);
                    assert!(refresh.fresh_output().index() >= boundary);
                } else {
                    assert_eq!(boundary, 1, "the final step prepares only its state output");
                    assert_eq!(output.prfs().len(), 1, "only the final smudge PRF is needed");
                }
            }
        }
    }

    /// All step rows and evaluator chunks share one Program identity per terminal kind.
    #[test]
    fn chain_program_id_is_independent_of_step_and_chunk() {
        let (parameters, function) = toy();
        let helpers = helper_requirements(&parameters, &function).unwrap();
        for last in [false, true] {
            let mut identity = None;
            for step in 0..function.stream_length() {
                let mut row_function = function.clone();
                row_function
                    .set_rows(
                        function.data_width(),
                        function.data_bound(),
                        vec![function.step_row(step).to_vec()],
                    )
                    .unwrap();
                for chunk in 0..1usize << function.eval_chunk_bits {
                    let program = if last {
                        build_step(&parameters, &row_function, &helpers, 0, None)
                    } else {
                        build_step(
                            &parameters,
                            &row_function,
                            &helpers,
                            refresh_parts(&parameters, &helpers).unwrap(),
                            None,
                        )
                    }
                    .unwrap();
                    let data = mxx_exponent_lut::program::ProgramData::new().with(
                        program.0.named_data(super::super::scheme::STEP_DATA_INPUT).unwrap(),
                        function.step_row(step).to_vec(),
                    );
                    assert_eq!(
                        data.values(
                            program.0.named_data(super::super::scheme::STEP_DATA_INPUT).unwrap()
                        )
                        .unwrap(),
                        function.step_row(step)
                    );
                    assert!(chunk < 1usize << function.eval_chunk_bits);
                    if let Some(expected) = &identity {
                        assert_eq!(program.0.id(), *expected);
                    } else {
                        identity = Some(program.0.id());
                    }
                    let xbits = program
                        .0
                        .named_inputs()
                        .find_map(|(wire, tag)| (tag == XBITS_TAG).then_some(wire))
                        .unwrap();
                    assert!(matches!(
                        program.0.inputs()[&xbits].shape(),
                        mxx_exponent_lut::program::InputBinding::Family(_)
                    ));
                }
            }
        }
    }

    /// The shared root-row/key operation produces the clear monomials for random chunks.
    #[test]
    fn xbits_rows_decode_to_monomials() {
        let (_, function) = toy();
        let bits =
            std::env::var("MXX_IO_DIO2_XBITS").map_or(3, |value| value.parse::<usize>().unwrap());
        assert!((1..usize::BITS as usize).contains(&bits));
        let function = StreamingFunction::additive(1, bits, 1, function.state_layout);
        let ring_dimension =
            1u32.checked_shl(bits as u32 + function.state_layout.stride_log2).unwrap();
        let crt_bits = std::env::var("MXX_IO_DIO2_XBITS_CRT_BITS")
            .map_or(17, |value| value.parse::<usize>().unwrap());
        let level = DCRTPolyParams::new(ring_dimension, 2, crt_bits, 4, None, None);
        let ring = mxx_dsl::Ring::from_crt_moduli(
            level.to_crt().0.into_iter().map(Into::into).collect(),
            ring_dimension,
        );
        let context = mxx_dsl::DslContext::new("xbits-test");
        let chunk = context.input::<mxx_dsl::Int>("chunk", mxx_dsl::IntType).unwrap();
        let rows = xbits_rows(&function, ring.identity(1), chunk).unwrap();
        let graph = context.output("rows", rows).unwrap().build().unwrap();
        let mut execution = CpuExecution::new(cpu_backend([level.clone()]));
        let maximum = (1usize << bits) - 1;
        for chunk in [0, maximum, rand::rng().random_range(0..=maximum)] {
            let result = execute_graph(
                StageGraph::new(
                    mxx_dsl::BuiltGraph { graph: graph.graph.clone() },
                    BTreeMap::from([(
                        "chunk".to_owned(),
                        mxx_backends::RuntimeValue::Int(chunk.into()),
                    )]),
                    BTreeMap::new(),
                ),
                &mxx_ir_core::ParamEnv::default(),
                &mut execution,
                &mut MemoryArtifactStore::default(),
                |_| Ok(()),
            )
            .unwrap();
            let mxx_backends::RuntimeValue::IndexedFamily { values, .. } = &result.outputs["rows"]
            else {
                panic!("matrix family")
            };
            assert_eq!(values.len(), bits);
            for (bit, value) in values.iter().enumerate() {
                let row = <CpuExecution as StageExecution<MemoryArtifactStore>>::download_matrix(
                    &execution, value,
                )
                .unwrap();
                let expected = DCRTPoly::const_rotate_poly(
                    &level,
                    ((chunk >> bit) & 1) * (1usize << bit) * function.state_layout.stride(),
                );
                assert_eq!(mxx_backends::matrix::PolyMatrix::entry(&row, 0, 0), expected);
            }
        }
    }

    /// The label-hash input payloads are the gadget's own plaintexts of the message `h_i || x_i`:
    /// the carried chain signs, the chunk's bits as signs (zero-padded to whole bytes), and one.
    #[test]
    fn hash_input_payloads_are_the_message_signs() {
        let (mut parameters, _) = toy();
        let bits = 3;
        parameters.label_hash.chain_bits = 16;
        let hash = parameters.label_hash(bits).unwrap();
        let layout = HashInputLayout::new(&parameters, &hash);
        let level = DCRTPolyParams::new(parameters.ring_dimension, 2, 17, 4, None, None);
        let ring = mxx_dsl::Ring::from_crt_moduli(
            level.to_crt().0.into_iter().map(Into::into).collect(),
            parameters.ring_dimension,
        );
        let n = parameters.ring_dimension as usize;
        let chain_bits = (0..16).map(|bit| bit % 3 == 0).collect::<Vec<_>>();
        let context = mxx_dsl::DslContext::new("hash-input-test");
        let chunk = context.input::<mxx_dsl::Int>("chunk", mxx_dsl::IntType).unwrap();
        let chain = mxx_dsl::parallel(16usize, |bit| {
            let exponent = Int::evaluate(IntExpr::Select {
                selector: Box::new(bit.expression()?),
                branches: chain_bits
                    .iter()
                    .map(|set| IntExpr::constant(usize::from(*set) * n))
                    .collect(),
            });
            Ok(ring.identity(1).multiply_monomial(exponent))
        })
        .unwrap();
        let payloads = mxx_dsl::parallel(hash.input_members(), |member| {
            hash_input_payload(&layout, &chain, &ring, &chunk, &member)
        })
        .unwrap();
        let graph = context.output("payloads", payloads).unwrap().build().unwrap();
        let mut execution = CpuExecution::new(cpu_backend([level.clone()]));
        for x in [0usize, 5, 7] {
            let result = execute_graph(
                StageGraph::new(
                    mxx_dsl::BuiltGraph { graph: graph.graph.clone() },
                    BTreeMap::from([(
                        "chunk".to_owned(),
                        mxx_backends::RuntimeValue::Int(x.into()),
                    )]),
                    BTreeMap::new(),
                ),
                &mxx_ir_core::ParamEnv::default(),
                &mut execution,
                &mut MemoryArtifactStore::default(),
                |_| Ok(()),
            )
            .unwrap();
            let mxx_backends::RuntimeValue::IndexedFamily { values, .. } =
                &result.outputs["payloads"]
            else {
                panic!("matrix family")
            };
            let mut message = (0..2)
                .map(|byte| {
                    (0..8).map(|bit| u8::from(chain_bits[8 * byte + bit]) << bit).sum::<u8>()
                })
                .collect::<Vec<_>>();
            message.push(x as u8);
            let expected = hash.input_plaintexts::<DCRTPoly>(&level, &message);
            assert_eq!(values.len(), expected.len());
            for (member, (value, expected)) in values.iter().zip(&expected).enumerate() {
                let payload =
                    <CpuExecution as StageExecution<MemoryArtifactStore>>::download_matrix(
                        &execution, value,
                    )
                    .unwrap();
                assert_eq!(
                    &mxx_backends::matrix::PolyMatrix::entry(&payload, 0, 0),
                    expected,
                    "chunk {x}, member {member}"
                );
            }
        }
    }

    /// All digit counts use the same packed Program output and output identifiers.
    #[test]
    fn test_smudge_digits_share_one_program_output() {
        let mut expected = None;
        for digits in [1, 3, 60, 306] {
            let (mut parameters, function) = toy();
            parameters.smudge_digits = digits;
            let helpers = helper_requirements(&parameters, &function).unwrap();

            let program = build_step(&parameters, &function, &helpers, 0, None).unwrap();
            let outputs = (program.1.smudge().output(), program.0.outputs().to_vec());
            if let Some(expected) = &expected {
                assert_eq!(&outputs, expected);
            } else {
                expected = Some(outputs);
            }
        }
    }

    #[test]
    fn oversized_prf_selector_family_is_symbolic() {
        let parameters = toy().0;
        let mut builder = ExponentLutProgramBuilder::new();
        let prf = SparseLwrPrf::build(
            &mut builder,
            parameters.profile().unwrap(),
            PrfKeys::Shape(
                parameters
                    .prf
                    .declared_shape(0, "oversized", usize::MAX)
                    .unwrap()
                    .with_data_tables(),
            ),
            LutOutputRepresentation::Coefficient,
        )
        .expect("symbolic PRF selector table");
        let output = match prf.output() {
            mxx_exponent_lut::program_gadgets::prf::PrfOutput::Scalar(wire) => {
                Operand::Scalar(wire)
            }
            mxx_exponent_lut::program_gadgets::prf::PrfOutput::Family(family) => {
                Operand::Member { family, index: IntExpr::constant(0) }
            }
        };
        let program = builder.finish(vec![output]).unwrap();
        assert!(program.data_families().values().any(|family| family.count() > usize::MAX as u128));
    }

    /// The step Programs of the toy function build on declared keys, and every output's gadget
    /// level (the level after a private output's, a public output's own) is at most the
    /// decoding level, so the refresh can re-target every output to it.
    #[test]
    fn step_programs_fit_the_toy_chain_plan() {
        let (parameters, function) = toy();
        let helpers = helper_requirements(&parameters, &function).unwrap();

        let program = build_step(
            &parameters,
            &function,
            &helpers,
            refresh_parts(&parameters, &helpers).unwrap(),
            None,
        )
        .unwrap();
        // Production lowers the label hash as its own part Programs (`super::hash`).
        assert!(RootObject::Chain.outputs(&program.0).unwrap().is_empty());
        assert!(program.2.is_none());
        assert_eq!(
            program
                .0
                .encryption_inputs()
                .helper_automorphisms(parameters.ring_dimension as usize)
                .unwrap(),
            helpers
        );
        assert_eq!(
            program.1.refresh().unwrap().parts(),
            refresh_parts(&parameters, &helpers).unwrap()
        );
        let workload = RnsBggDerivedWorkload::from_program(&program.0).unwrap();
        for output in program.0.outputs() {
            let wire = match output {
                Operand::Scalar(wire) | Operand::Member { family: wire, .. } => *wire,
                Operand::Selected { .. } => unreachable!("a step outputs fixed members"),
            };
            let level = workload.level(wire).unwrap();
            let gadget_level = match program.0.wire_knowledge(wire).unwrap() {
                AttributeKnowledge::PublicPayload => level,
                AttributeKnowledge::PrivatePayload => level + 1,
            };
            assert!(gadget_level <= parameters.decoding_level(), "{output:?} at level {level}");
        }
    }
}

#[cfg(test)]
mod carrier_test {
    use crate::dio2::test_support::toy;
    use mxx_dsl::DslContext;
    use mxx_exponent_lut::rns_bgg::{Carrier, Key, RnsBggForm, RnsBggRoot, Row};

    /// The key of a row carrier's re-targeting and public product is the very subexpression the
    /// key carrier builds: both graphs freeze to the same canonical key outputs.
    #[test]
    fn row_and_key_carriers_share_key_subexpressions() {
        let (parameters, _) = toy();
        let root = parameters.root(rand::random()).unwrap();
        let chain = parameters.chain(&root).unwrap();
        let ring = root.ring();
        let hash_key = root.hash_key_input();
        let key = |tag: &str| root.key(hash_key.clone(), RnsBggRoot::input_tag(tag, None));
        let row = |name: &str| {
            (
                ring.input(format!("{name}.0"), (1, root.columns())),
                ring.input(format!("{name}.1"), (1, root.columns())),
            )
        };
        let level = parameters.decoding_level();
        let form = chain.form(level, RnsBggForm::State).unwrap();
        let public_key = key("public");
        let private_key = key("private");
        let keys = private_key
            .clone()
            .retarget(&chain, (0, RnsBggForm::State), level, form.clone())
            .unwrap();
        let keys = keys
            .mul_public(
                &chain,
                level,
                &Key::retarget_public(
                    public_key.clone(),
                    &chain,
                    (0, RnsBggForm::Public),
                    level,
                    chain.form(level, RnsBggForm::Public).unwrap(),
                )
                .unwrap(),
            )
            .unwrap();
        let rows = (row("private"), private_key)
            .retarget(&chain, (0, RnsBggForm::State), level, form)
            .unwrap();
        let public = Row::retarget_public(
            (row("public"), public_key, ring.identity(1)),
            &chain,
            (0, RnsBggForm::Public),
            level,
            chain.form(level, RnsBggForm::Public).unwrap(),
        )
        .unwrap();
        let rows = rows.mul_public(&chain, level, &public).unwrap();
        let freeze = |key: Key| {
            DslContext::new("carrier-key").output("key", key).unwrap().build().unwrap().graph
        };
        let (from_keys, from_rows) = (freeze(keys), freeze(rows.1));
        assert_eq!(
            mxx_ir_core::encoding::spec_hash(&from_keys, &Default::default()).unwrap(),
            mxx_ir_core::encoding::spec_hash(&from_rows, &Default::default()).unwrap()
        );
    }
}

// Kept beside xbits_key as a unit regression of the application hash domains.
#[cfg(all(test, feature = "gpu"))]
mod gpu_domain_tests {
    use super::super::Dio2Parameters;
    use mxx_backends::{
        GpuRuntime, MemoryArtifactStore,
        backend::poly_gpu::gpu_backend_on,
        poly::{
            PolyParams,
            dcrt::gpu::{GpuDCRTPolyParams, detected_gpu_device_ids},
        },
    };
    use serial_test::serial as sequential;
    fn gpu_runtime(parameters: &Dio2Parameters) -> GpuRuntime {
        GpuRuntime::new(gpu_backend_on(
            parameters.rings().unwrap().into_iter().map(|ring| {
                GpuDCRTPolyParams::new(
                    ring.ring_dimension(),
                    ring.to_crt().0,
                    ring.base_bits(),
                    None,
                )
            }),
            detected_gpu_device_ids(),
        ))
        .expect("GPU runtime")
    }

    /// Preprocessing derives step roots inside a parallel instance loop while
    /// evaluation uses concrete/current-step roots. Check those hash domains and
    /// nested member indices against constant-index keys on the GPU.
    #[test]
    #[ignore = "requires a supported GPU"]
    #[sequential(dcrt_runtime)]
    fn test_gpu_dio2_parallel_root_domains() {
        use super::{PUBLIC_TAG, xbits_key};
        use mxx_backends::RuntimeValue;
        use mxx_dsl::{DslContext, Int, parallel};
        use mxx_exponent_lut::api::{StageExecution, StageGraph, execute_graph};
        use std::collections::BTreeMap;
        let (parameters, function) = super::super::test_support::toy();
        let root = parameters.root(rand::random()).unwrap();
        let key = |instance: Int, member: Int| {
            let step = instance.clone().div(2usize);
            let chunk = instance.rem(2usize);
            let current = root.clone().with_domain(vec![step]);
            let public = current.input_key(root.hash_key_input(), PUBLIC_TAG, Some(member))?;
            xbits_key(&function, &public, Int::constant(0), chunk)
                .map_err(|error| mxx_exponent_lut::rns_bgg::RnsBggError::Graph(error.to_string()))
        };
        let actual = parallel(4usize, |instance| {
            let members = parallel(2usize, |member| {
                key(instance.clone(), member).map_err(|_| mxx_dsl::DslError::Schema)
            })?;
            // Consume nested members inside the outer lane, as preprocessing does.
            // Its output schema is a flat tuple rather than a nested family artifact.
            Ok((members.at(0usize), members.at(1usize)))
        })
        .unwrap();
        let mut graph = DslContext::new("dio2-parallel-root-domains");
        let mut names = Vec::new();
        for instance in 0..4 {
            for member in 0..2 {
                let expected = key(Int::constant(instance), Int::constant(member)).unwrap();
                let pair = actual.at(instance);
                let actual = if member == 0 { pair.0 } else { pair.1 };
                for (component, (actual, expected)) in [
                    (actual.0.0, expected.0.0),
                    (actual.0.1, expected.0.1),
                    (actual.1.0, expected.1.0),
                    (actual.1.1, expected.1.1),
                ]
                .into_iter()
                .enumerate()
                {
                    let name = format!("{instance}.{member}.{component}");
                    graph = graph
                        .output(format!("{name}.actual"), actual)
                        .unwrap()
                        .output(format!("{name}.expected"), expected)
                        .unwrap();
                    names.push(name);
                }
            }
        }
        let mut runtime = gpu_runtime(&parameters);
        let output = execute_graph(
            StageGraph::new(
                graph.build().unwrap(),
                BTreeMap::from([(
                    root.hash_key_input_name(),
                    RuntimeValue::Bytes(root.hash_key().as_slice().into()),
                )]),
                BTreeMap::new(),
            ),
            &Default::default(),
            &mut runtime,
            &mut MemoryArtifactStore::default(),
            |_| Ok(()),
        )
        .unwrap();
        for name in names {
            let actual = <GpuRuntime as StageExecution<MemoryArtifactStore>>::download_matrix(
                &runtime,
                &output.outputs[&format!("{name}.actual")],
            )
            .unwrap();
            let expected = <GpuRuntime as StageExecution<MemoryArtifactStore>>::download_matrix(
                &runtime,
                &output.outputs[&format!("{name}.expected")],
            )
            .unwrap();
            assert_eq!(actual, expected, "{name}");
        }
    }
}
