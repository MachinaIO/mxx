//! The label hash of a refreshing step (spec §6.4) as a chain of part Programs.
//!
//! A production step Program does not contain the label hash: the hash's state after a round
//! is `K * 1600` public encodings, too many to hold on one device at production sizes. The hash
//! is instead one Program per part ([`LabelHashParts`]): round 0 from the hash input, then for
//! every later round `r` its theta parity-block prefixes and the round itself, and the outputs
//! (the labels and the chain bits) from the last state. Each part's state and prefix inputs are
//! public input families whose root keys are the keys of the earlier part's output family
//! ([`HashPart::sources`]), so the chain of parts computes the same keys and encodings as the
//! hash appended to one Program. A part reads the members of such a family at indices computed
//! from its loop index; built with gathered inputs
//! (`RnsPreprocessBuild::with_gathered_inputs`), those reads are gathers that a backend reads
//! ahead of the lanes consuming them. The obfuscation graph holds every part's keys
//! ([`Dio2::hash_keys`]) and the evaluation graph every part's encodings, so each side is one
//! graph.

use super::{
    Dio2Error, Dio2Parameters, Failure, StreamingFunction,
    scheme::{Dio2, Kind, derive, step_chain, step_root},
    step::HASH_INPUT_TAG,
};
use mxx_backends::{RuntimeValue, SessionStore};
use mxx_dsl::{DslContext, Family, GraphValue, Int, Mat};
use mxx_exponent_lut::{
    api::{ProgramBuild, StageArtifacts, StageExecution},
    program::{
        AttributeKnowledge, ExponentLutProgram, ExponentLutProgramBuilder, GraphFamily,
        InputBinding, Operand, WireId, split_deferred,
    },
    program_gadgets::turboshake128::{TurboShake128LabelHash, TurboShake128RoundInput},
    rns_bgg::{
        RnsBggError, RnsBggMatrix, RnsBggParameters, RnsBggPreprocessOnlineEvalDescriptor,
        RnsBggRoot, RnsBggRow, RnsOnlineEvalBuild, RnsOutputUse, RnsPreprocessBuild,
    },
};
use mxx_ir_core::{IntExpr, ParamEnv};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

/// Root tag of a part's input state family: the state after the previous round.
pub const HASH_STATE_TAG: &str = "dio2/hash-state";
/// Root tag of a part's input family of theta parity-block prefixes.
pub const HASH_PREFIX_TAG: &str = "dio2/hash-prefixes";

/// What a part of the label hash computes. The later rounds but the last are one variable part
/// pair ([`HashPartKind::Prefixes`], [`HashPartKind::Round`]) whose Programs read their round as
/// the variable [`ROUND_VARIABLE`], iterated by one graph loop.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum HashPartKind {
    /// Round 0, from the hash input: the state after it.
    First,
    /// The parity-block prefixes of the state read by the variable round.
    Prefixes,
    /// The variable later round but the last: the state after it.
    Round,
    /// The parity-block prefixes of the state read by the last round.
    LastPrefixes,
    /// The last round: the labels and the chain bits.
    Outputs,
}

impl HashPartKind {
    /// The part's position, which names its builder context and stage key.
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Whether the part's Program reads its round as [`ROUND_VARIABLE`].
    pub const fn variable(self) -> bool {
        matches!(self, Self::Prefixes | Self::Round)
    }
}

/// The variable a variable part's Program reads as its round.
pub const ROUND_VARIABLE: &str = "dio2/hash-round";

/// The variables of a variable part at the round `round`, and none for a fixed part.
pub fn round_variables(round: Option<IntExpr>) -> BTreeMap<String, IntExpr> {
    round.into_iter().map(|round| (ROUND_VARIABLE.to_owned(), round)).collect()
}

/// One part of the label hash.
#[derive(Clone, Debug)]
pub struct HashPart {
    pub kind: HashPartKind,
    pub program: ExponentLutProgram,
    /// The output families the part exports, with their member counts: the state, the prefixes,
    /// or the labels and then the chain bits.
    pub outputs: Vec<(WireId, usize)>,
    /// The root tags of the input families read from earlier parts, in order: the state, then
    /// the prefixes.
    pub sources: Vec<&'static str>,
}

impl HashPart {
    /// The root tags of the part's inputs.
    pub fn named_inputs(&self) -> BTreeMap<WireId, String> {
        self.program.named_inputs().map(|(wire, tag)| (wire, tag.to_owned())).collect()
    }

    /// The input wire of each of [`Self::sources`].
    pub fn source_wires(&self) -> Vec<WireId> {
        self.sources
            .iter()
            .map(|tag| {
                self.program
                    .named_inputs()
                    .find_map(|(wire, name)| (name == *tag).then_some(wire))
                    .expect("a source is a named input")
            })
            .collect()
    }

    /// `root` deriving the root key of each of [`Self::sources`] from the key family of its
    /// source: member `m` of the input is member `m` of `keys`. A part reading families of every
    /// instance's members side by side reads them by gathers that add the instance's base
    /// ([`Self::gather_bases`]), so `m` already holds the base.
    pub fn with_sources<K: KeySource>(&self, root: RnsBggRoot, keys: &[K]) -> RnsBggRoot {
        self.sources.iter().zip(keys).fold(root, |root, (tag, keys)| {
            let keys = keys.clone();
            root.with_derived_input(
                *tag,
                Arc::new(move |_, _, member| {
                    let member =
                        member.ok_or(RnsBggError::Binding("a label-hash part input member"))?;
                    Ok(keys.key(member))
                }),
            )
        })
    }

    /// The gather base of every source input: the member of its source family holding the
    /// instance's member 0, for families of every instance's members side by side.
    pub fn gather_bases(&self, bases: &[Int]) -> BTreeMap<WireId, Int> {
        self.source_wires().into_iter().zip(bases.iter().cloned()).collect()
    }

    /// The key matrices of the part's output families on the chain `chain` (rooted at a root
    /// [`Self::with_sources`] derived), with the part's online-evaluation descriptor and the
    /// runtime inputs preprocessing binds; a variable part reads its round from `variables`
    /// ([`round_variables`]). The families are projections of the lowered families, which a
    /// graph can publish without reading their members.
    #[allow(clippy::type_complexity)]
    pub fn keys(
        &self,
        chain: &RnsBggParameters,
        (context, stage_key): ([u8; 32], &[u8; 32]),
        bases: BTreeMap<WireId, Int>,
        variables: BTreeMap<String, IntExpr>,
    ) -> Result<
        (
            Vec<Family<RnsBggMatrix>>,
            RnsBggPreprocessOnlineEvalDescriptor,
            BTreeMap<String, RuntimeValue>,
        ),
        Dio2Error,
    > {
        let mut build = RnsPreprocessBuild::new(chain, context)
            .with_root_inputs(self.named_inputs())
            .with_output_use(RnsOutputUse::Gadget)
            .with_gather_bases(bases)
            .with_variables(variables);
        // A part has no RHS, so its Static preprocessing takes no payload secret.
        build.bind_rhs_values(
            &self.program,
            &ParamEnv::default(),
            BTreeMap::new(),
            None,
            stage_key,
        )?;
        let (lowered, families) = build.lower_deferred_exporting(
            &self.program,
            &BTreeSet::new(),
            &self.outputs.iter().map(|(wire, _)| *wire).collect(),
        )?;
        let keys = self
            .outputs
            .iter()
            .map(|(wire, _)| {
                let family =
                    families.get(wire).ok_or(Dio2Error::Input("a part output is exported"))?;
                RnsPreprocessBuild::exported_keys(family)?
                    .ok_or(Dio2Error::Input("a part output is a lowered family"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let (outputs, _) = split_deferred(lowered);
        let emission = build
            .emit(DslContext::new("dio2-hash-part"), outputs.into_iter().flatten().collect())?;
        Ok((keys, emission.descriptor.1, emission.runtime_inputs))
    }

    /// The encodings of the part's output families on the chain `chain` (rooted at a root
    /// [`Self::with_sources`] derived) from the input `rows` and public `payloads`, given its
    /// preprocessing `preprocess`, with the runtime inputs online evaluation binds; a variable
    /// part reads its round from `variables` ([`round_variables`]). The families are
    /// projections of the lowered families.
    #[allow(clippy::type_complexity)]
    pub fn encodings(
        &self,
        chain: &RnsBggParameters,
        (context, stage_key): ([u8; 32], &[u8; 32]),
        preprocess: &StageArtifacts<RnsBggPreprocessOnlineEvalDescriptor>,
        (rows, payloads): (
            BTreeMap<WireId, InputBinding<RnsBggRow, GraphFamily<RnsBggRow>>>,
            BTreeMap<WireId, InputBinding<Mat, GraphFamily<Mat>>>,
        ),
        bases: BTreeMap<WireId, Int>,
        variables: BTreeMap<String, IntExpr>,
    ) -> Result<(Vec<PartEncodings>, BTreeMap<String, RuntimeValue>), Dio2Error> {
        let mut build = RnsOnlineEvalBuild::new(chain, context)
            .with_root_inputs(self.named_inputs())
            .with_output_use(RnsOutputUse::Gadget)
            .with_gather_bases(bases)
            .with_variables(variables);
        build.bind_rows(
            &self.program,
            &ParamEnv::default(),
            preprocess,
            rows,
            payloads,
            stage_key,
        )?;
        let (_, families) = build.lower_deferred_exporting(
            &self.program,
            &BTreeSet::new(),
            &self.outputs.iter().map(|(wire, _)| *wire).collect(),
        )?;
        let encodings = self
            .outputs
            .iter()
            .map(|(wire, _)| {
                let family =
                    families.get(wire).ok_or(Dio2Error::Input("a part output is exported"))?;
                let (rows, keys, payloads) = RnsOnlineEvalBuild::exported_encodings(family)?
                    .ok_or(Dio2Error::Input("a part output is a lowered family"))?;
                Ok(PartEncodings {
                    rows,
                    keys,
                    payloads: payloads.ok_or(Dio2Error::Input("a part output is public"))?,
                })
            })
            .collect::<Result<Vec<_>, Dio2Error>>()?;
        Ok((encodings, build.runtime_inputs()))
    }

    /// The rows and public payloads of the part's source inputs from the encodings of their
    /// sources, member for member.
    #[allow(clippy::type_complexity)]
    pub fn source_rows(
        &self,
        sources: &[PartEncodings],
    ) -> (
        BTreeMap<WireId, InputBinding<RnsBggRow, GraphFamily<RnsBggRow>>>,
        BTreeMap<WireId, InputBinding<Mat, GraphFamily<Mat>>>,
    ) {
        let wires = self.source_wires();
        (
            wires
                .iter()
                .zip(sources)
                .map(|(wire, source)| {
                    (*wire, InputBinding::Family(GraphFamily::Values(source.rows.clone())))
                })
                .collect(),
            wires
                .iter()
                .zip(sources)
                .map(|(wire, source)| {
                    (*wire, InputBinding::Family(GraphFamily::Values(source.payloads.clone())))
                })
                .collect(),
        )
    }
}

/// A family of key matrices a part reads its source's root keys from.
pub trait KeySource: Clone + Send + Sync + 'static {
    /// The key matrix of member `member`.
    fn key(&self, member: Int) -> RnsBggMatrix;
}

impl KeySource for Family<RnsBggMatrix> {
    fn key(&self, member: Int) -> RnsBggMatrix {
        self.at(member)
    }
}

/// A family of key matrices as its four blocks, each a family of its own: the shape in which
/// the obfuscation graph flattens, publishes and spills key families (a backend streams a
/// family of matrices, not of matrix tuples).
#[derive(Clone)]
pub struct KeyBlocks([Family<Mat>; 4]);

impl KeyBlocks {
    /// The blocks of `family`, projections of it.
    pub fn of(family: &Family<RnsBggMatrix>) -> Result<Self, Dio2Error> {
        Ok(Self([
            family.field(|key| key.0.0)?,
            family.field(|key| key.0.1)?,
            family.field(|key| key.1.0)?,
            family.field(|key| key.1.1)?,
        ]))
    }

    pub fn blocks(&self) -> &[Family<Mat>; 4] {
        &self.0
    }
}

impl KeySource for KeyBlocks {
    fn key(&self, member: Int) -> RnsBggMatrix {
        let [a, b, c, d] = &self.0;
        ((a.at(member.clone()), b.at(member.clone())), (c.at(member.clone()), d.at(member)))
    }
}

/// The encodings of one output family of a part: rows, key matrices and public payloads.
#[derive(Clone)]
pub struct PartEncodings {
    pub rows: Family<RnsBggRow>,
    pub keys: Family<RnsBggMatrix>,
    pub payloads: Family<Mat>,
}

impl PartEncodings {
    /// The encodings as one graph value, which a graph loop carries.
    pub fn into_value(self) -> (Family<RnsBggRow>, Family<RnsBggMatrix>, Family<Mat>) {
        (self.rows, self.keys, self.payloads)
    }

    pub fn from_value(
        (rows, keys, payloads): (Family<RnsBggRow>, Family<RnsBggMatrix>, Family<Mat>),
    ) -> Self {
        Self { rows, keys, payloads }
    }
}

/// The parts of the label hash of a refreshing step: round 0 from the hash input, the later
/// rounds but the last as one variable part pair iterated [`Self::iterations`] times (round
/// `i + 1` at iteration `i`), and the last round's prefixes and outputs.
#[derive(Clone, Debug)]
pub struct LabelHashParts {
    hash: TurboShake128LabelHash,
    parts: BTreeMap<HashPartKind, HashPart>,
}

impl LabelHashParts {
    pub fn new(parameters: &Dio2Parameters, eval_chunk_bits: usize) -> Result<Self, Dio2Error> {
        let hash = parameters.label_hash(eval_chunk_bits)?;
        let last = hash.rounds() - 1;
        let mut kinds = Vec::new();
        if last > 0 {
            kinds.push(HashPartKind::First);
        }
        if last > 1 {
            kinds.extend([HashPartKind::Prefixes, HashPartKind::Round]);
        }
        if last > 0 && hash.output_reads_prefixes() {
            kinds.push(HashPartKind::LastPrefixes);
        }
        kinds.push(HashPartKind::Outputs);
        let parts = kinds
            .into_iter()
            .map(|kind| Ok((kind, Self::program_part(&hash, kind)?)))
            .collect::<Result<_, Dio2Error>>()?;
        Ok(Self { hash, parts })
    }

    pub const fn hash(&self) -> &TurboShake128LabelHash {
        &self.hash
    }

    /// The part `kind`, when the hash has it.
    pub fn part(&self, kind: HashPartKind) -> Option<&HashPart> {
        self.parts.get(&kind)
    }

    /// The parts, in evaluation order.
    pub fn parts(&self) -> impl Iterator<Item = &HashPart> {
        self.parts.values()
    }

    /// The iterations of the variable part pair: the later rounds but the last.
    pub fn iterations(&self) -> usize {
        self.hash.rounds().saturating_sub(2)
    }

    /// The last part, whose outputs are the labels and the chain bits.
    pub fn outputs(&self) -> &HashPart {
        &self.parts[&HashPartKind::Outputs]
    }

    /// The members per instance of a source input of root tag `tag`.
    pub fn source_members(&self, tag: &str) -> usize {
        if tag == HASH_PREFIX_TAG { self.hash.prefix_members() } else { self.hash.state_members() }
    }

    /// The Program of part `kind`.
    fn program_part(
        hash: &TurboShake128LabelHash,
        kind: HashPartKind,
    ) -> Result<HashPart, Dio2Error> {
        let public = AttributeKnowledge::PublicPayload;
        let error = super::step::hash_error;
        let last = hash.rounds() - 1;
        let round = IntExpr::Var(ROUND_VARIABLE.to_owned());
        let mut builder = ExponentLutProgramBuilder::new();
        let mut sources = Vec::new();
        let message = |builder: &mut ExponentLutProgramBuilder| {
            let message = builder.input_family(IntExpr::constant(hash.input_members()), public)?;
            builder.name_input(message, HASH_INPUT_TAG)?;
            Ok::<_, Dio2Error>(message)
        };
        let mut input = |builder: &mut ExponentLutProgramBuilder, tag: &'static str| {
            let members =
                if tag == HASH_PREFIX_TAG { hash.prefix_members() } else { hash.state_members() };
            let input = builder.input_family(IntExpr::constant(members), public)?;
            builder.name_input(input, tag)?;
            sources.push(tag);
            Ok::<_, Dio2Error>(input)
        };
        let outputs = match kind {
            HashPartKind::First => {
                let input = TurboShake128RoundInput::Message(message(&mut builder)?);
                let state = hash.append_round(&mut builder, input, 0).map_err(error)?;
                vec![(state, hash.state_members())]
            }
            HashPartKind::Prefixes | HashPartKind::LastPrefixes => {
                let state = input(&mut builder, HASH_STATE_TAG)?;
                let prefixes = if kind == HashPartKind::Prefixes {
                    hash.append_variable_prefixes(&mut builder, state, &round)
                } else {
                    hash.append_prefixes(&mut builder, state, last)
                }
                .map_err(error)?;
                vec![(prefixes, hash.prefix_members())]
            }
            HashPartKind::Round => {
                let state = input(&mut builder, HASH_STATE_TAG)?;
                let prefixes = Some(input(&mut builder, HASH_PREFIX_TAG)?);
                let input = TurboShake128RoundInput::State { state, prefixes };
                let state =
                    hash.append_variable_round(&mut builder, input, &round).map_err(error)?;
                vec![(state, hash.state_members())]
            }
            HashPartKind::Outputs => {
                let input = if last == 0 {
                    TurboShake128RoundInput::Message(message(&mut builder)?)
                } else {
                    let state = input(&mut builder, HASH_STATE_TAG)?;
                    let prefixes = hash
                        .output_reads_prefixes()
                        .then(|| input(&mut builder, HASH_PREFIX_TAG))
                        .transpose()?;
                    TurboShake128RoundInput::State { state, prefixes }
                };
                // The packed labels start at the unit, the last member of the hash input.
                let unit_family = match input {
                    TurboShake128RoundInput::Message(message) => message,
                    TurboShake128RoundInput::State { .. } => message(&mut builder)?,
                };
                let unit = Operand::Member {
                    family: unit_family,
                    index: IntExpr::constant(hash.input_members() - 1),
                };
                let wires = hash.append_outputs(&mut builder, input, unit).map_err(error)?;
                let (labels, chain) = super::step::hash_families(&wires)?;
                vec![(labels, hash.labels()), (chain, hash.chain_bits())]
            }
        };
        // One member of each output family is the Program's output; the families are exported.
        let program = builder.finish(
            outputs
                .iter()
                .map(|(family, _)| Operand::Member { family: *family, index: IntExpr::constant(0) })
                .collect(),
        )?;
        Ok(HashPart { kind, program, outputs, sources })
    }
}

/// The builder context and the stage hash key of part `kind` in the obfuscation keyed by
/// `hash_key`.
pub fn part_identity(hash_key: &[u8; 32], kind: HashPartKind) -> ([u8; 32], [u8; 32]) {
    let part = kind.index();
    (derive(hash_key, "hash-context", &[part]), derive(hash_key, "hash-stage-hash-key", &[part]))
}

/// The keys of the label hash inside the obfuscation graph: the key families of the outputs
/// part for every refreshing instance side by side, with every part's online-evaluation
/// descriptor and the runtime inputs the parts bind.
pub(crate) struct HashKeys {
    pub parts: LabelHashParts,
    /// The labels and then the chain bits key family, with its members per instance.
    outputs: Vec<(KeyBlocks, usize)>,
    pub runtime_inputs: BTreeMap<String, RuntimeValue>,
    /// The families the obfuscation graph publishes as cached artifacts, by name: the states
    /// and prefixes later parts read, and the outputs. A published root family is written to
    /// scratch wave by wave and read back member by member, so the graph holds none of them.
    pub cached: Vec<(String, KeyBlocks)>,
    descriptors: BTreeMap<HashPartKind, RnsBggPreprocessOnlineEvalDescriptor>,
}

impl HashKeys {
    /// The labels (`Labels`) or chain bits (`Chain`) key family of every refreshing instance
    /// side by side, and its members per instance.
    pub fn output(
        &self,
        kind: super::step::RefreshTarget,
    ) -> Result<(KeyBlocks, usize), Dio2Error> {
        let position = match kind {
            super::step::RefreshTarget::Labels => 0,
            super::step::RefreshTarget::Chain => 1,
            _ => {
                return Err(Dio2Error::Input(
                    "only a refreshing step's label and chain targets read the hash",
                ));
            }
        };
        Ok(self.outputs[position].clone())
    }

    /// The online-evaluation preprocessing of part `kind`, a view of the obfuscation's
    /// `production`.
    pub fn preprocessing(
        &self,
        production: &StageArtifacts<()>,
        kind: HashPartKind,
    ) -> Result<StageArtifacts<RnsBggPreprocessOnlineEvalDescriptor>, Dio2Error> {
        let descriptor = self
            .descriptors
            .get(&kind)
            .ok_or(Dio2Error::Input("a label-hash part without a descriptor"))?;
        Ok(StageArtifacts::new(
            production.production().clone(),
            production.manifest().clone(),
            descriptor.clone(),
            production.session().clone(),
        ))
    }
}

/// The cached artifact name of the state family after round `round`.
fn state_name(round: usize) -> String {
    format!("dio2/hash-state/{round}")
}

/// The cached artifact name of the prefix family round `round` reads.
fn prefixes_name(round: usize) -> String {
    format!("dio2/hash-prefixes/{round}")
}

/// The family of every instance's families side by side: member `i k + j` is member `j` of
/// instance `i`, for `k` members per instance.
fn flatten_instances<T: GraphValue>(
    instances: Family<Family<T>>,
    per: usize,
) -> Result<Family<T>, Dio2Error> {
    let members =
        IntExpr::Mul(Box::new(instances.count().clone()), Box::new(per.into())).canonicalize();
    let per = Int::evaluate(IntExpr::constant(per));
    Ok(mxx_dsl::parallel(members, |member| {
        Ok(instances.at(member.clone().div(per.clone())).at(member.rem(per.clone())))
    })?)
}

impl<E: StageExecution<S>, S: SessionStore> Dio2<E, S> {
    /// The keys of the label hash of the obfuscation of `function` under the root `root` and
    /// the key `hash_key`, as values of the obfuscation graph. Every part is lowered per
    /// refreshing instance, in a lane of a loop over the instances whose families are flattened
    /// (so the graph's loops and the indices of their gathered reads are those of one instance,
    /// however many instances there are), and the later rounds are unrolled: round `r` reads the
    /// flattened state after round `r - 1` by gathers. `None` without a refreshing step or with
    /// the pass-through diagnostic.
    pub(crate) fn hash_keys(
        &self,
        function: &StreamingFunction,
        root: &RnsBggRoot,
        hash_key: &[u8; 32],
    ) -> Result<Option<HashKeys>, Dio2Error> {
        if function.stream_length() < 2 || self.parameters.label_pass_through() {
            return Ok(None);
        }
        let parameters = self.parameters.clone();
        let parts = LabelHashParts::new(&parameters, function.eval_chunk_bits)?;
        let members = Kind::Refreshing.members(function);
        let failure = Failure::default();
        let descriptors = std::cell::RefCell::new(BTreeMap::new());
        let runtime = std::cell::RefCell::new(BTreeMap::new());
        // The key families of every output of part `kind` over every instance side by side,
        // each block flattened on its own (a backend exports, and spills, a flattening of a
        // family of matrix families), from the key families `sources` of its sources (every
        // instance's side by side) at the round `round` of a variable part; records the part's
        // descriptor.
        let instance_keys = |kind: HashPartKind,
                             sources: &[KeyBlocks],
                             round: Option<IntExpr>|
         -> Result<Vec<KeyBlocks>, Dio2Error> {
            let part = parts.part(kind).ok_or(Dio2Error::Input("a label-hash part"))?;
            let counts =
                part.sources.iter().map(|tag| parts.source_members(tag)).collect::<Vec<_>>();
            let (context, stage_key) = part_identity(hash_key, kind);
            let variables = round_variables(round);
            let instances = mxx_dsl::parallel(members, |member| {
                let (step, chunk) = Kind::Refreshing.instance(function, &member);
                let root = part.with_sources(
                    step_root(root, function, &parameters, step.clone(), Some(chunk.clone())),
                    sources,
                );
                let chain = failure.keep(step_chain(&parameters, &root, (step, chunk)))?;
                let bases =
                    counts.iter().map(|count| member.clone().mul(*count)).collect::<Vec<_>>();
                let (keys, descriptor, inputs) = failure.keep(part.keys(
                    &chain,
                    (context, &stage_key),
                    part.gather_bases(&bases),
                    variables.clone(),
                ))?;
                runtime.borrow_mut().extend(inputs);
                descriptors.borrow_mut().insert(kind, descriptor);
                let mut blocks = Vec::new();
                for family in keys {
                    blocks.extend(failure.keep(KeyBlocks::of(&family))?.0);
                }
                Ok(blocks)
            });
            let instances = failure.finish(instances)?;
            part.outputs
                .iter()
                .enumerate()
                .map(|(position, (_, count))| {
                    let block = |leaf: usize| {
                        flatten_instances(
                            instances.field(|blocks| blocks[4 * position + leaf].clone())?,
                            *count,
                        )
                    };
                    Ok(KeyBlocks([block(0)?, block(1)?, block(2)?, block(3)?]))
                })
                .collect()
        };
        let mut cached = Vec::new();
        let mut sources = Vec::new();
        if parts.part(HashPartKind::First).is_some() {
            let mut state = instance_keys(HashPartKind::First, &[], None)?.remove(0);
            cached.push((state_name(0), state.clone()));
            // Round `r` from the state after round `r - 1`.
            for round in 1..=parts.iterations() {
                let round_expr = Some(IntExpr::constant(round));
                let prefixes = instance_keys(
                    HashPartKind::Prefixes,
                    std::slice::from_ref(&state),
                    round_expr.clone(),
                )?
                .remove(0);
                cached.push((prefixes_name(round), prefixes.clone()));
                state =
                    instance_keys(HashPartKind::Round, &[state, prefixes], round_expr)?.remove(0);
                cached.push((state_name(round), state.clone()));
            }
            sources.push(state);
        }
        if parts.part(HashPartKind::LastPrefixes).is_some() {
            let prefixes =
                instance_keys(HashPartKind::LastPrefixes, &sources[..1], None)?.remove(0);
            cached.push((prefixes_name(parts.iterations() + 1), prefixes.clone()));
            sources.push(prefixes);
        }
        let outputs = instance_keys(HashPartKind::Outputs, &sources, None)?;
        for (position, family) in outputs.iter().enumerate() {
            cached.push((format!("dio2/hash/{position}"), family.clone()));
        }
        let counts = parts.outputs().outputs.iter().map(|(_, count)| *count);
        let mut runtime_inputs = runtime.into_inner();
        runtime_inputs.insert(
            root.hash_key_input_name(),
            RuntimeValue::Bytes(root.hash_key().as_slice().into()),
        );
        Ok(Some(HashKeys {
            outputs: outputs.into_iter().zip(counts).collect(),
            parts,
            runtime_inputs,
            cached,
            descriptors: descriptors.into_inner(),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dio2::test_support::toy;

    /// Round 0 reads the hash input, the variable rounds read a state and their prefixes, and
    /// the outputs read the last state; the variable pair covers the later rounds but the last.
    #[test]
    fn parts_chain_the_rounds() {
        let (parameters, function) = toy();
        let parts = LabelHashParts::new(&parameters, function.eval_chunk_bits).unwrap();
        let rounds = parts.hash().rounds();
        assert_eq!(parts.iterations(), rounds.saturating_sub(2));
        for part in parts.parts() {
            match part.kind {
                HashPartKind::First => assert!(part.sources.is_empty()),
                HashPartKind::Prefixes | HashPartKind::LastPrefixes => {
                    assert_eq!(part.sources, [HASH_STATE_TAG]);
                }
                HashPartKind::Round => assert_eq!(part.sources, [HASH_STATE_TAG, HASH_PREFIX_TAG]),
                HashPartKind::Outputs => assert_eq!(part.outputs.len(), 2),
            }
        }
        assert_eq!(parts.part(HashPartKind::Round).is_some(), rounds > 2);
    }
}
