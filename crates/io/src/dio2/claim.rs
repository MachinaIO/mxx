//! The correctness claim of an evaluation as a closed DSL protocol
//! ([`mxx_ir_core::protocol::ProtocolDecl`]), which `mxx_ir_core::lean::protocol::export` turns
//! into the Lean statement `GeneratedClaim.CorrectnessClaim`.
//!
//! The protocol contains the two graphs a [`Dio2`] recorded: [`OBFUSCATE_STAGE`] (the
//! obfuscation, one production) and [`EVALUATE_STAGE`] (the evaluation, which reads that
//! production by its artifact inputs). When large external inputs use artifact storage,
//! identity publication stages connect those artifacts to the same external contracts.
//! Every plain graph input is fed by an external input:
//!
//! - every hash key (32 bytes): the root hash key and each Program kind's stage hash key, read by
//!   both stages;
//! - `z0`, the initial state, and `y`, the obfuscator's bits (bit `b` of step `i` at `i
//!   obf_chunk_bits + b`), read by the obfuscation and the ideal functionality;
//! - `x`, the evaluator's chunks (step `i`'s little-endian value at `i`), read by the evaluation
//!   and the ideal functionality;
//! - `a0`, the initial labels `A_0` (entry `(r, c)` at `r (m_v + 1) + c`), and `rows`, the
//!   function's step rows, read by both stages (`rows` by the ideal functionality too);
//! - the keys of every PRF role and bucket: its selector bits (`selectors <role> <bucket>`, read by
//!   the obfuscation) and its coordinate tables (`table <role> <bucket>`, read by both stages),
//!   every chunk's at `x members ..`.
//!
//! The requirement checks that every selector row is one-hot; the contracts bound every other
//! input. The ideal functionality evaluates the function on `z0`, `x`, `y` and `rows` in one loop
//! over the steps ([`super::StreamingFunction::ideal`]); the claim compares it with the decoded
//! state.
//!
//! Read this module from [`Dio2::protocol`], which assembles the claim:
//! 1. Connect recorded stage inputs to named external inputs and their contracts.
//! 2. Add the selector validity requirement and the ideal functionality. Both extend the same
//!    external-input destination map.
//! 3. Close the input bindings and compare the evaluation's decoded state with the ideal state. The
//!    comparator's Boolean output means failure when true.
//!
//! The remaining methods define those inputs, the requirement, and the ideal
//! computation. Plain-input discovery and contract constructors are at the end.

use super::{
    Dio2, Dio2Error, Dio2Obfuscation,
    scheme::{
        CHAIN_INPUT, EVALUATE_STAGE, INITIAL_STATE_INPUT, Kind, LABELS_INPUT, OBFUSCATE_STAGE,
        STATE_OUTPUT, STEP_DATA_INPUT, X_INPUT, Y_INPUT, selector_input, table_input,
    },
};
use mxx_backends::SessionStore;
use mxx_dsl::{Bool, DslContext, IdealSpec, Int};
use mxx_exponent_lut::{
    api::{ApiError, StageExecution},
    claim::{external, stage, to_stage},
};
use mxx_ir_core::{
    Graph, IntExpr,
    node::NodeKind,
    protocol::{
        ClosedProtocolBundle, Comparison, InputContract, InputValueContract, OutputRef,
        ProtocolDecl, ProtocolInputDestination, ProtocolPreconditionSpec, PurePredicateSpec,
        StageId, Workflow,
    },
};
use std::collections::BTreeMap;

/// The external inputs of a claim: every external's contract and destinations, by name.
type Externals = BTreeMap<String, (InputValueContract, Vec<ProtocolInputDestination>)>;

/// Host-published inputs have no executable producer stage. Model their transport as
/// identity graphs; contracts and selector requirements still constrain the external values.
/// The recorded obfuscation and evaluation graphs, including artifact references, stay intact.
fn input_publications<'a>(
    graphs: impl IntoIterator<Item = &'a Graph>,
    productions: &mut BTreeMap<mxx_ir_core::artifact::ProductionId, StageId>,
) -> Result<Vec<(String, Graph)>, Dio2Error> {
    use mxx_ir_core::{GraphOutput, NodeHandle, WireType, artifact::ArtifactAvailability};
    let mut inputs = BTreeMap::<_, BTreeMap<String, WireType>>::new();
    for graph in graphs {
        for node in graph.root_scope().nodes() {
            let NodeKind::Input { artifact: Some(artifact), wire_type, .. } = node.kind() else {
                continue;
            };
            if productions.contains_key(&artifact.production_id) {
                continue;
            }
            let types = inputs.entry(artifact.production_id.clone()).or_default();
            if let Some(previous) = types.insert(artifact.artifact_name.clone(), wire_type.clone()) &&
                previous != *wire_type
            {
                return Err(Dio2Error::Input("an external artifact has conflicting input types"));
            }
        }
    }
    inputs
        .into_iter()
        .enumerate()
        .map(|(index, (production, inputs))| {
            let name = format!("input_artifacts_{index}");
            let outputs = inputs
                .into_iter()
                .map(|(name, wire_type)| {
                    let value = NodeHandle::new(
                        NodeKind::Input {
                            name: name.clone(),
                            wire_type: wire_type.clone(),
                            artifact: None,
                        },
                        vec![],
                        vec![wire_type],
                    )
                    .output(0)
                    .expect("one publication output");
                    (
                        name,
                        GraphOutput {
                            value,
                            availability: Some(ArtifactAvailability::Transferred),
                        },
                    )
                })
                .collect();
            let (graph, _) = Graph::freeze(&name, vec![], outputs, vec![], vec![], BTreeMap::new())
                .map_err(|error| Dio2Error::Graph(error.to_string()))?;
            productions.insert(production, StageId(name.clone()));
            Ok((name, graph))
        })
        .collect()
}

impl<E: StageExecution<S>, S: SessionStore> Dio2<E, S> {
    /// The correctness claim of the evaluation of `obfuscation` (both run on this instance),
    /// with failure probability `2^-failure_probability_log2` (`None`: every execution): see
    /// the module documentation.
    pub fn protocol(
        &self,
        obfuscation: &Dio2Obfuscation,
        failure_probability_log2: Option<u32>,
    ) -> Result<ProtocolDecl, Dio2Error> {
        let function = &obfuscation.function;

        // 1. Connect the recorded workflow. Artifact edges are resolved through
        // productions; plain inputs are collected in the shared external map.
        let mut productions = self
            .productions
            .iter()
            .map(|(production, stage)| (production.clone(), StageId(stage.clone())))
            .collect::<BTreeMap<_, _>>();
        // Every recorded stage in run order: the label-hash key graphs, the obfuscation, then
        // the evaluation.
        for name in [OBFUSCATE_STAGE, EVALUATE_STAGE] {
            if !self.graphs.contains_key(name) {
                return Err(Dio2Error::Input(
                    "the obfuscation and the evaluation were not recorded",
                ));
            }
        }
        let mut recorded = self
            .graphs
            .iter()
            .map(|(name, graph)| (name.clone(), graph.clone()))
            .collect::<Vec<_>>();
        recorded.sort_by_key(|(name, _)| super::scheme::stage_order(name));
        let mut workflow =
            input_publications(recorded.iter().map(|(_, graph)| graph), &mut productions)?;
        workflow.extend(recorded);
        let mut externals = Externals::new();
        let mut unknown = Vec::new();
        let mut stages = Vec::new();
        for (name, graph) in &workflow {
            for input in plain_inputs(graph) {
                match self.source(obfuscation, &input)? {
                    Some((external, contract)) => {
                        let entry = externals
                            .entry(external)
                            .or_insert_with(|| (contract.clone(), Vec::new()));
                        if entry.0 != contract {
                            return Err(Dio2Error::Input("an external input has two contracts"));
                        }
                        entry.1.push(to_stage(name, &input));
                    }
                    None => unknown.push(format!("{name}: {input}")),
                }
            }
            stages.push(stage(name, graph, &productions, &BTreeMap::new())?);
        }
        if !unknown.is_empty() {
            return Err(Dio2Error::Graph(format!("stage inputs without a source: {unknown:?}")));
        }

        // 2. Add the logical precondition and reference computation. These calls
        // register their input destinations before the external map is consumed.
        let requirement = Self::requirement(obfuscation, &mut externals)?;
        let ideal = Self::ideal(function, &mut externals)?;

        // 3. Finalize external contracts and all their stage/requirement/ideal bindings.
        let (contracts, bindings): (Vec<_>, Vec<_>) = externals
            .into_iter()
            .map(|(name, (contract, destinations))| external(&name, contract, destinations))
            .unzip();

        // 4. State exact equality at the evaluation endpoint. The failure event
        // is comparator output "failure" = true, under requirement "valid".
        let id = |name: &str| StageId(name.to_owned());
        // Validate the declaration and its wiring; this does not prove the claim.
        Ok(ProtocolDecl::new(ProtocolDecl {
            // These recorded graphs use concrete parameters, so the claim has no
            // symbolic compile parameters or parameter assignments. These bindings
            // are distinct from the external-input routing below.
            params: Vec::new(),
            bindings: Default::default(),
            // Some(k): failure probability at most 2^-k under ideal sampling.
            // None: claim correctness for every execution.
            failure_probability_log2,
            bundle: ClosedProtocolBundle {
                // The evaluation is the final stage; its artifact dependencies
                // connect it to the recorded obfuscation stage.
                workflow: Workflow { stages, entrypoint: id(EVALUATE_STAGE) },
                // Cleartext reference computation on the same external inputs.
                ideal,
                // Checks that the PRF selector rows are one-hot.
                requirements: vec![requirement],
                // Compare the decoded final state with the cleartext final state.
                // The comparison registers both endpoints and treats inequality as failure.
                comparison: Comparison::exact(
                    OutputRef { stage: id(EVALUATE_STAGE), output: STATE_OUTPUT.to_owned() },
                    "state",
                ),
                // No separate residual/decoder-margin targets are exported here;
                // the workflow still contains its actual decoding operations.
                operational_decoder_targets: Vec::new(),

                // Shapes and value ranges of external inputs.
                input_contract: InputContract { inputs: contracts },
                // Route each external value to all its consumers: workflow stages,
                // the requirement, and/or the ideal computation.
                input_bindings: bindings,
                // The claim assumes the requirement's `valid` output is true.
                precondition_spec: ProtocolPreconditionSpec {
                    requirement_outputs: vec!["valid".to_owned()],
                },
            },
        })
        .map_err(ApiError::scheme)?)
    }

    /// The external input that feeds the plain input `name`, with its contract.
    fn source(
        &self,
        obfuscation: &Dio2Obfuscation,
        name: &str,
    ) -> Result<Option<(String, InputValueContract)>, Dio2Error> {
        let function = &obfuscation.function;
        let steps = function.stream_length();
        let chunks = 1u128 << function.eval_chunk_bits;
        // Hash keys are shared by name across the two recorded stages.
        if name.contains("hash-key") {
            return Ok(Some((
                format!("hash_key {name}"),
                InputValueContract::Bytes { length: 32.into() },
            )));
        }
        Ok(Some(match name {
            INITIAL_STATE_INPUT => ("z0".to_owned(), range(0, (1usize << function.state_bits) - 1)),
            LABELS_INPUT => (
                "a0".to_owned(),
                family(self.parameters.label_rows(), 0, self.parameters.label_modulus() - 1),
            ),
            CHAIN_INPUT => ("h0".to_owned(), family(self.parameters.chain_bits(), 0, 1)),
            Y_INPUT => ("y".to_owned(), family(steps * function.obf_chunk_bits, 0, 1)),
            X_INPUT => ("x".to_owned(), family(steps, 0, chunks - 1)),
            STEP_DATA_INPUT => (
                "rows".to_owned(),
                family(steps * function.data_width(), 0, function.data_bound() - 1),
            ),
            _ => {
                // PRF inputs are declared per role and bucket. Skip absent
                // material (for example, refreshing material in a one-step function).
                for kind in [Kind::Refreshing, Kind::Last] {
                    let Ok(material) = obfuscation.material(kind) else { continue };
                    for (role, prf) in material.descriptor().0.1.prfs() {
                        for (bucket, selector) in prf.selector_families().iter().enumerate() {
                            let count = chunks * selector.members;
                            if name == selector_input(role, bucket) {
                                return Ok(Some((
                                    format!("selectors {role} {bucket}"),
                                    family(count, 0, 1),
                                )));
                            }
                            if name == table_input(role, bucket) {
                                return Ok(Some((
                                    format!("table {role} {bucket}"),
                                    family(count, 0, self.parameters.prf.lwr_dimension),
                                )));
                            }
                        }
                    }
                }
                return Ok(None);
            }
        }))
    }

    /// The requirement: every row of `W` selector bits of every PRF bucket is one-hot.
    fn requirement(
        obfuscation: &Dio2Obfuscation,
        externals: &mut Externals,
    ) -> Result<PurePredicateSpec, Dio2Error> {
        let chunks = 1u128 << obfuscation.function.eval_chunk_bits;
        let requirement = DslContext::new("dio2-inputs");
        let mut valid = Bool::constant(true);
        for kind in [Kind::Refreshing, Kind::Last] {
            let Ok(material) = obfuscation.material(kind) else { continue };
            for (role, prf) in material.descriptor().0.1.prfs() {
                for (bucket, selector) in prf.selector_families().iter().enumerate() {
                    let name = format!("selectors {role} {bucket}");
                    // Only constrain selector inputs actually read by the workflow.
                    let Some((_, destinations)) = externals.get_mut(&name) else { continue };
                    destinations.push(ProtocolInputDestination::Requirement {
                        requirement: 0,
                        input: name.clone(),
                    });
                    let row_length = selector
                        .row_length
                        .ok_or(Dio2Error::Input("a selector family is row-wise one-hot"))?;
                    let bits = requirement.int_family_input(&name, chunks * selector.members);
                    let rows = chunks * selector.members / row_length as u128;
                    // Integer contracts already restrict each bit to 0 or 1;
                    // summing to one therefore enforces exactly one selected slot.
                    valid = mxx_dsl::iterate(rows, valid, |row, valid| {
                        let total =
                            mxx_dsl::iterate(row_length, Int::constant(0), |slot, total| {
                                Ok(total.add(bits.at(row.clone().mul(row_length).add(slot))))
                            })?;
                        Ok(valid & total.equal(1))
                    })?;
                }
            }
        }
        Ok(PurePredicateSpec::new(requirement.output("valid", valid)?.build()?.graph)
            .map_err(ApiError::scheme)?)
    }

    /// The ideal functionality: the function on `z0`, `x`, `y` and `rows`, one loop over the
    /// steps.
    fn ideal(
        function: &super::StreamingFunction,
        externals: &mut Externals,
    ) -> Result<IdealSpec, Dio2Error> {
        let steps = function.stream_length();
        let (obf, width) = (function.obf_chunk_bits, function.data_width());
        let ideal = DslContext::new("dio2-ideal");
        let z0 = ideal.input::<Int>("z0", mxx_dsl::IntType)?;
        let x = ideal.int_family_input("x", steps);
        let y = ideal.int_family_input("y", steps * obf);
        let rows = ideal.int_family_input("rows", steps * width);
        // Each step reads its data row and obfuscator bits, then advances the
        // clear state using the evaluator's little-endian chunk value.
        let state = mxx_dsl::iterate(steps, z0, |step, state| {
            let row =
                mxx_dsl::parallel(width, |entry| Ok(rows.at(step.clone().mul(width).add(entry))))?;
            let bits = (0..obf).map(|bit| y.at(step.clone().mul(obf).add(bit))).collect::<Vec<_>>();
            function.ideal(&row, state, x.at(step), &bits)
        })?;
        // Reuse the workflow's external inputs rather than introduce independent
        // ideal inputs: the comparison must describe the same execution inputs.
        for name in ["z0", "x", "y", "rows"] {
            externals
                .get_mut(name)
                .ok_or(Dio2Error::Input("the ideal functionality reads a recorded input"))?
                .1
                .push(ProtocolInputDestination::Ideal { input: name.to_owned() });
        }
        Ok(IdealSpec::new(ideal.output("state", state)?.build()?.graph)
            .map_err(ApiError::scheme)?)
    }
}

/// The names of the plain (non-artifact) root inputs of `graph`.
fn plain_inputs(graph: &Graph) -> Vec<String> {
    graph
        .root_scope()
        .nodes()
        .iter()
        .filter_map(|node| match node.kind() {
            NodeKind::Input { name, artifact: None, .. } => Some(name.clone()),
            _ => None,
        })
        .collect()
}

/// `[lower, upper]`.
fn range(lower: impl Into<IntExpr>, upper: impl Into<IntExpr>) -> InputValueContract {
    InputValueContract::IntegerRange { lower: lower.into(), upper: upper.into() }
}

/// `count` members in `[lower, upper]`, without requiring an addressable runtime vector.
fn family(
    count: impl Into<IntExpr>,
    lower: impl Into<IntExpr>,
    upper: impl Into<IntExpr>,
) -> InputValueContract {
    InputValueContract::Family { count: count.into(), element: Box::new(range(lower, upper)) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn external_artifact_publications_preserve_consumers_and_reject_type_conflicts() {
        use mxx_ir_core::{
            GraphOutput, NodeHandle, ParamEnv, WireType,
            artifact::{ArtifactAvailability, ProductionId, SpecHash},
            node::ArtifactInput,
        };
        let production =
            ProductionId { spec_hash: SpecHash(rand::random()), execution_nonce: rand::random() };
        let consumer = |count: usize| {
            let outputs = ["selectors", "table"]
                .into_iter()
                .map(|name| {
                    let wire_type = WireType::IndexedFamily {
                        element: Box::new(WireType::Int),
                        count: count.into(),
                    };
                    let value = NodeHandle::new(
                        NodeKind::Input {
                            name: name.into(),
                            wire_type: wire_type.clone(),
                            artifact: Some(ArtifactInput {
                                production_id: production.clone(),
                                artifact_name: name.into(),
                                availability: ArtifactAvailability::Transferred,
                            }),
                        },
                        vec![],
                        vec![wire_type],
                    )
                    .output(0)
                    .unwrap();
                    (name.into(), GraphOutput { value, availability: None })
                })
                .collect();
            Graph::freeze("consumer", vec![], outputs, vec![], vec![], BTreeMap::new()).unwrap().0
        };
        let graph = consumer(2);
        let before = graph.clone();
        let mut productions = BTreeMap::new();
        let publications = input_publications([&graph, &graph], &mut productions).unwrap();
        assert_eq!(publications.len(), 1);
        let (name, publication) = &publications[0];
        assert_eq!(plain_inputs(publication), vec!["selectors", "table"]);
        assert_eq!(publication.outputs().len(), 2);
        mxx_ir_core::validate(publication, &ParamEnv::default()).unwrap();
        let linked = stage("consumer", &graph, &productions, &BTreeMap::new()).unwrap();
        assert_eq!(linked.bindings.len(), 2);
        assert!(
            linked.bindings.iter().all(|binding| binding.producer_stage == StageId(name.clone()))
        );
        assert_eq!(graph, before);
        assert!(input_publications([&graph], &mut productions).unwrap().is_empty());
        assert!(input_publications([&graph, &consumer(3)], &mut BTreeMap::new()).is_err());
    }
    use crate::{
        Obfuscation,
        dio2::{
            Dio2Function,
            test_support::{GraphOnly, toy},
        },
    };
    use mxx_backends::{MemoryArtifactStore, authority::CpuExecution, backend::poly::cpu_backend};
    use mxx_ir_core::protocol::{
        ComparatorEndpointBinding, ComparatorSpec, EndpointBinding, EndpointBindings,
        EndpointSemanticBinding, EndpointSpecId,
    };

    /// Only builds graphs: no preprocessing, evaluation, or cryptographic sampling runs.
    /// Compare the exported claim with the explicit endpoint wiring used before the API change.
    #[test]
    fn exact_comparison_preserves_dio2_lean_statement() {
        let (parameters, function) = toy();
        let execution =
            GraphOnly(CpuExecution::new(cpu_backend(parameters.rings().unwrap())), Vec::new());
        let mut dio2 = Dio2::new(parameters, execution, MemoryArtifactStore::default())
            .unwrap()
            .with_inputs_by_shape();
        let steps = function.stream_length();
        let input = Dio2Function {
            y: vec![vec![false; function.obf_chunk_bits]; steps],
            initial_state: 0,
            function: function.clone(),
        };
        let obfuscation = dio2.obfuscate(&input).unwrap();
        dio2.evaluate(&obfuscation, &vec![vec![false; function.eval_chunk_bits]; steps]).unwrap();
        let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../test_data/dio2_comparison")
            .join(format!("{:032x}", rand::random::<u128>()));
        for bound in [None, Some(128)] {
            let mut protocol = dio2.protocol(&obfuscation, bound).unwrap();
            let concise = directory.join(format!("concise-{bound:?}"));
            mxx_ir_core::lean::protocol::export(&protocol, &concise, false).unwrap();
            // Freeze the previous DIO2 wiring explicitly, independently of the constructor.
            protocol.bundle.comparison = Comparison {
                comparator: ComparatorSpec::Equality {
                    endpoints: vec![ComparatorEndpointBinding {
                        endpoint: EndpointSpecId::Exact,
                        actual_input: STATE_OUTPUT.to_owned(),
                        ideal_input: "state".to_owned(),
                        result_output: "failure".to_owned(),
                    }],
                },
                endpoints: EndpointBindings {
                    entries: vec![EndpointBinding {
                        spec: EndpointSpecId::Exact,
                        semantics: EndpointSemanticBinding::Exact,
                        workflow_output: OutputRef {
                            stage: StageId(EVALUATE_STAGE.to_owned()),
                            output: STATE_OUTPUT.to_owned(),
                        },
                        ideal_output: "state".to_owned(),
                    }],
                },
                endpoint_specs: vec![EndpointSpecId::Exact],
            };
            let explicit = directory.join(format!("explicit-{bound:?}"));
            mxx_ir_core::lean::protocol::export(&protocol, &explicit, false).unwrap();
            assert_eq!(
                std::fs::read(concise.join("Claim.lean")).unwrap(),
                std::fs::read(explicit.join("Claim.lean")).unwrap()
            );
        }
    }
}
