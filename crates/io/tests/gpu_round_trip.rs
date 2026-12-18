#![cfg(feature = "gpu")]

//! Artifacts use a fresh file store under `test_data/gpu_round_trip`; the printed
//! run directory is retained for inspection after the test.
//!
//! The Diamond iO 2 round trip on the GPU runtime: a two-step streaming function is obfuscated
//! (one obfuscation graph, executed once) with random obfuscator chunks and initial state, and
//! its obfuscation is evaluated (one evaluation graph per input) on every evaluator input against
//! the clear function. Round trips run only on the GPU.
//!
//! Parameter selection checks increasing prefixes of the configured CRT basis against
//! every decoder's noise bound, before constructing a GPU runtime. The first accepted
//! basis passing both lattice-estimator checks is used for planning and execution. `PRIMES` is the
//! candidate ceiling. Static preprocessing uses positive Gaussian error (default sigma 4, as in
//! lwr_prf). Initial rows, anchor hints and refreshes retain CBD(1) noise. Both the ternary-secret
//! encoding estimate and binary-secret CBD(1) root-row estimate must meet SECURITY_BITS.
//! Estimator errors fail closed. The default 1-bit target is a test threshold, not
//! production security, and tiny toy configurations may have no acceptable candidate.
//! SIMULATION_ONLY=1 runs selection and both security gates without GPU planning or
//! execution. It is not round-trip acceptance. No CPU cryptographic round trip runs.
//! The backend selects W/C automatically and measures representative I/O waves.
//! Actual execution covers every step and evaluator input.
//!
//! | Variable (`MXX_IO_DIO2_` prefix) | Default | Meaning |
//! | --- | --- | --- |
//! | `CRT_BITS`, `BASE_BITS` | 60, 30 | CRT prime and gadget base widths |
//! | `PRIMES`, `LEVELS` | 6, 6 | Primes of `Q_0` and levels of the chain (every one of `Q_0`) |
//! | `SMUDGE_DIGITS` | 1 | Smudge digits of every decoder |
//! | `TRAPDOOR_SIGMA` | 4 | Width of the anchor trapdoor |
//! | `ERROR_SIGMA`, `SECURITY_BITS` | 4, 1 | Positive preprocessing error width and required lattice estimate |
//! | `SIMULATION_ONLY` | 0 | Check parameters without planning/execution |
//! | `MIN_PRIMES` | 1 | First candidate; set equal to PRIMES to validate an exact basis |
//! | `LWR_DIMENSION`, `SUPPORT_WEIGHT` | 1, 1 | Actual sparse PRF parameters |
//! | `FAILURE_EXPONENT` | worst | Worst case, or average-case failure exponent |
//! | `STATISTICAL_BITS` | unset | Per-value smudge hiding target; unset is toy-only |
//! | `Y_BITS` | random | Optional obfuscator bit mask, least-significant bit first |
//! | `N`, `LWR_DIMENSION`, `SUPPORT_WEIGHT`, `INPUT_MODULUS`, `OUTPUT_MODULUS` | 4, 1, 1, 4, 4 | Ring dimension and sparse PRF parameters |
//! | `CHAIN_BITS`, `HASH_ROUNDS` | 8, 2 | Label-hash chain bits and Keccak rounds (TurboSHAKE128 is 256, 12) |
//! | `STEPS` | 2 | Steps of the two alternating table rows (the bounded round trip's function) |
//! | `LATTICE_ESTIMATE` | 1 | `0` skips both lattice estimates (parameters whose security is recorded elsewhere, such as `tests/dio2_parameters.csv`) |
//!
//! With `MXX_EXPONENT_LUT_ESTIMATE_ONLY=1` the round trip plans and times the obfuscation and
//! evaluation stages without executing them (`mxx_exponent_lut::gpu_execution`), prints the bytes
//! of the obfuscation's artifact outputs (the obfuscated program), and checks no output. Its
//! graphs declare the PRF keys, tables, labels, chunks and states by shape
//! (`Dio2::with_inputs_by_shape`): no key is generated (production PRF selector tables do not
//! fit in memory), and each stage is planned with synthetic ordinary inputs over their declared
//! ranges and with byte bounds for the PRF selector and table artifacts.

use bigdecimal::BigDecimal;
use mxx_backends::{
    FileArtifactStore, GpuRuntime, RuntimeValue,
    backend::poly_gpu::gpu_backend_on,
    lattice_estimator::{binary_secret_cbd_security_bits, lattice_security_bits},
    matrix::dcrt_poly::DCRTPolyMatrix,
    openfhe_guard::gen_modulus_and_warmup,
    poly::{
        PolyParams,
        dcrt::gpu::{GpuDCRTPolyParams, detected_gpu_device_ids},
    },
};
use mxx_exponent_lut::{
    ExpLayout,
    api::{ApiError, StageExecution, StageOutputs},
    refresh::PrfSettings,
};
use mxx_io::{
    Obfuscation,
    dio2::{Dio2, Dio2Function, Dio2Parameters, LabelHashSettings, StreamingFunction},
};
use mxx_ir_core::{ValidatedGraph, artifact::ProductionId, graph::FrozenGraphScopeId};
use num_bigint::BigInt;
use serial_test::serial as sequential;
use std::collections::BTreeMap;

fn read(name: &str, default: &str) -> String {
    std::env::var(format!("MXX_IO_DIO2_{name}")).unwrap_or_else(|_| default.to_owned())
}

/// Ring dimension 4, the PRF on `Q = 4`, `P = 4` with one LWR coordinate and weight one; a
/// function of one state bit, one evaluator bit and one obfuscator bit on the state layout
/// `(0, 2)` (`mono(e) = X^e`, `e < 4`) with two table steps.
fn toy() -> (Dio2Parameters, StreamingFunction) {
    let n = read("N", "4").parse().unwrap();
    let crt_bits = read("CRT_BITS", "60").parse().unwrap();
    let primes = gen_modulus_and_warmup(n, read("PRIMES", "6").parse().unwrap(), crt_bits, None)
        .expect("CRT basis");
    let parameters = Dio2Parameters {
        ring_dimension: n,
        crt_bits,
        base_bits: read("BASE_BITS", "30").parse().unwrap(),
        primes,
        levels: read("LEVELS", "6").parse().unwrap(),
        prf: PrfSettings {
            lwr_dimension: read("LWR_DIMENSION", "1").parse().unwrap(),
            support_weight: read("SUPPORT_WEIGHT", "1").parse().unwrap(),
            input_modulus: read("INPUT_MODULUS", "4").parse().unwrap(),
            output_modulus: read("OUTPUT_MODULUS", "4").parse().unwrap(),
            bucket_width: 0,
        },
        smudge_digits: read("SMUDGE_DIGITS", "1").parse().unwrap(),
        trapdoor_sigma: read("TRAPDOOR_SIGMA", "4").parse().unwrap(),
        encoding_error_sigma: read("ERROR_SIGMA", "4")
            .parse()
            .expect("ERROR_SIGMA must be a decimal"),
        label_hash: LabelHashSettings {
            chain_bits: read("CHAIN_BITS", "8").parse().unwrap(),
            rounds: read("HASH_ROUNDS", "2").parse().unwrap(),
        },
    };
    let function = StreamingFunction::additive(
        1,
        1,
        1,
        ExpLayout { stride_log2: read("STRIDE_LOG2", "0").parse().unwrap(), width_log2: 2 },
    );
    let steps: usize = read("STEPS", "2").parse().unwrap();
    let function = (0..steps)
        .map(|step| if step % 2 == 0 { vec![1, 0, 1, 0] } else { vec![0, 1, 1, 0] })
        .fold(function.clone(), |acc, table| acc.with_step_row(table).unwrap());
    (parameters, function)
}

/// Whether the stages are only planned and timed (`MXX_EXPONENT_LUT_ESTIMATE_ONLY=1`).
fn estimate_only() -> bool {
    std::env::var("MXX_EXPONENT_LUT_ESTIMATE_ONLY").is_ok_and(|value| value == "1")
}

/// The bytes of a value of `ty`: full matrices `rows columns crt_depth n` words, bounded ones as
/// many (an upper bound), a trapdoor its matrix leaves, a family its members.
fn wire_bytes(ty: &mxx_ir_core::types::ConcreteWireType) -> u128 {
    use mxx_ir_core::types::ConcreteWireType as T;
    let matrix = |m: &mxx_ir_core::types::ConcreteMatrixType| {
        (m.rows * m.columns) as u128 *
            m.ring.crt_depth() as u128 *
            m.ring.ring_dimension() as u128 *
            8
    };
    match ty {
        T::Matrix(m) | T::SmallMatrix { matrix: m, .. } | T::Preimage { matrix: m, .. } => {
            matrix(m)
        }
        T::Trapdoor { matrix: m, digit_count, .. } => {
            let (d, k) = (m.rows as u128, *digit_count as u128);
            (4 * d * d * k + 3 * d * d) *
                m.ring.crt_depth() as u128 *
                m.ring.ring_dimension() as u128 *
                8
        }
        T::IndexedFamily { element, count } => count * wire_bytes(element),
        _ => 8,
    }
}

/// Log the bytes of the artifact outputs of `graph` (its obfuscation size: the transferred ones),
/// as soon as the graph is submitted, so the sizes are logged even when planning fails.
fn log_outputs(graph: &str, outputs: &[(String, u128, bool)]) {
    let total = outputs.iter().map(|(_, bytes, _)| bytes).sum::<u128>();
    eprintln!(
        "artifact outputs of {graph}: {} outputs, {total} bytes ({:.4e} GB)",
        outputs.len(),
        total as f64 / 1e9
    );
    // The obfuscation size: the transferred outputs; cached ones are regenerable scratch.
    let transferred =
        outputs.iter().filter(|(_, _, transferred)| *transferred).map(|(_, bytes, _)| bytes);
    let transferred = transferred.sum::<u128>();
    eprintln!(
        "transferred artifact outputs of {graph}: {transferred} bytes ({:.4e} GB)",
        transferred as f64 / 1e9
    );
    // The bytes by output prefix (`dio2/refreshing`, `dio2/last`, ...): the refreshing
    // material grows with the steps, the rest does not.
    let mut prefixes = BTreeMap::<String, u128>::new();
    for (name, bytes, _) in outputs {
        let prefix = name.splitn(3, '/').take(2).collect::<Vec<_>>().join("/");
        *prefixes.entry(prefix).or_default() += bytes;
    }
    for (prefix, bytes) in &prefixes {
        eprintln!("  {prefix}/*: {bytes} bytes ({:.4e} GB)", *bytes as f64 / 1e9);
    }
    for (name, bytes, _) in outputs.iter().take(8) {
        eprintln!("  {name}: {bytes} bytes");
    }
}

/// The GPU execution, recording the artifact outputs of every producing stage: the bytes
/// of each stored output of the validated graph and whether it is transferred (part of what
/// the producer hands over) rather than cached (regenerable), by graph.
type Produced = std::rc::Rc<std::cell::RefCell<Vec<(String, Vec<(String, u128, bool)>)>>>;

struct Recording {
    runtime: GpuRuntime,
    produced: Produced,
    parameters: Dio2Parameters,
}

/// Bind every ordinary input of `graph` the shape-only build left unbound to a synthetic value,
/// and give the runtime its range (the full label modulus for labels, `[0, 1]` for the Boolean
/// data of this function) and the payload bounds of the PRF selector and table artifacts, so
/// that a plan neither specializes to the placeholder nor creates the artifacts' payloads.
fn synthesize_inputs(
    runtime: &mut GpuRuntime,
    parameters: &Dio2Parameters,
    graph: &ValidatedGraph,
    inputs: &mut BTreeMap<String, RuntimeValue>,
) -> Result<(), ApiError> {
    use mxx_io::dio2::scheme::{
        CHAIN_INPUT, INITIAL_STATE_INPUT, LABELS_INPUT, STEP_DATA_INPUT, X_INPUT, Y_INPUT,
    };
    use mxx_ir_core::{
        node::NodeKind,
        types::{ConcreteWireType, NodeId, Port, WireRef},
    };
    let unsupported =
        |message: String| ApiError::Scheme { source: Box::new(std::io::Error::other(message)) };
    // Ranges name this graph's ordinary inputs only: an earlier graph's (the obfuscation's
    // initial state, an artifact input of the evaluation) would be undeclared here.
    runtime.options_mut().integer_input_ranges.clear();
    for (index, node) in graph.source.root_scope().nodes().iter().enumerate() {
        let NodeKind::Input { name, artifact: None, .. } = node.kind() else { continue };
        let ty =
            &graph.root_scope().wire_types[&WireRef { node: NodeId(index as u64), port: Port(0) }];
        match ty {
            ConcreteWireType::IndexedFamily { element, count }
                if element.as_ref() == &ConcreteWireType::Int =>
            {
                let count = usize::try_from(*count)
                    .map_err(|_| unsupported(format!("input {name} is not host addressable")))?;
                if !inputs.contains_key(name) {
                    eprintln!("synthesized integer input {name}: {count} members");
                }
                let maximum = match name.as_str() {
                    LABELS_INPUT => parameters.label_modulus() - 1,
                    CHAIN_INPUT | STEP_DATA_INPUT | X_INPUT | Y_INPUT => 1,
                    // A PRF's one-hot selector bits and its coordinate tables, ordinary inputs of
                    // the evaluation.
                    name if name.ends_with("/selectors") => 1,
                    name if name.ends_with("/table") => parameters.prf.lwr_dimension,
                    _ => return Err(unsupported(format!("unsupported integer family {name}"))),
                };
                inputs.entry(name.clone()).or_insert_with(|| {
                    RuntimeValue::integer_values(
                        (0..count)
                            .map(|i| if i % 2 == 0 { 0.into() } else { maximum.into() })
                            .collect(),
                    )
                });
                runtime
                    .options_mut()
                    .integer_input_ranges
                    .insert(name.clone(), 0.into()..=maximum.into());
            }
            ConcreteWireType::Int if name == INITIAL_STATE_INPUT => {
                inputs.entry(name.clone()).or_insert_with(|| RuntimeValue::Int(0.into()));
                runtime
                    .options_mut()
                    .integer_input_ranges
                    .insert(name.clone(), 0.into()..=1.into());
            }
            ConcreteWireType::Bytes { length: 32 } => {
                inputs.entry(name.clone()).or_insert_with(|| {
                    RuntimeValue::Bytes(rand::random::<[u8; 32]>().to_vec().into())
                });
            }
            other if !inputs.contains_key(name) => {
                return Err(unsupported(format!("unsupported unbound input {name}: {other:?}")));
            }
            _ => {}
        }
    }
    // Bounds name this graph's artifacts only: an earlier graph's (the obfuscation's secret
    // selectors) would be unknown here.
    runtime.options_mut().artifact_payload_size_bounds.clear();
    for (scope_id, scope) in &graph.scopes {
        let source = graph.source.scope(scope_id).expect("validated scope");
        for (wire, descriptor) in &scope.artifact_inputs {
            if descriptor.artifact_type != mxx_ir_core::artifact::ArtifactType::Int {
                continue;
            }
            let NodeKind::Input { artifact: Some(artifact), .. } =
                source.node(wire.node).expect("artifact input").kind()
            else {
                continue;
            };
            let bytes = if artifact.artifact_name.ends_with("/selectors") {
                1
            } else if artifact.artifact_name.ends_with("/table") {
                BigInt::from(parameters.prf.lwr_dimension).to_signed_bytes_le().len()
            } else {
                continue;
            };
            runtime.options_mut().artifact_payload_size_bounds.insert(
                mxx_backends::ArtifactKey {
                    production: artifact.production_id.clone(),
                    name: artifact.artifact_name.clone(),
                    index: None,
                },
                bytes,
            );
        }
    }
    Ok(())
}

impl StageExecution<FileArtifactStore> for Recording {
    fn produce(
        &mut self,
        validated: ValidatedGraph,
        inputs: BTreeMap<String, RuntimeValue>,
        store: &mut FileArtifactStore,
        execution_nonce: [u8; 32],
    ) -> Result<ProductionId, ApiError> {
        let root = validated.scope(&FrozenGraphScopeId::Root).expect("validated root scope");
        let mut outputs = validated
            .source
            .outputs()
            .iter()
            .filter(|(_, output)| output.availability.is_some())
            .map(|(name, output)| {
                (
                    name.clone(),
                    wire_bytes(&root.wire_types[&output.value]),
                    output.availability ==
                        Some(mxx_ir_core::artifact::ArtifactAvailability::Transferred),
                )
            })
            .collect::<Vec<_>>();
        outputs.sort_by(|left, right| right.1.cmp(&left.1));
        log_outputs(validated.source.name(), &outputs);
        self.produced.borrow_mut().push((validated.source.name().to_owned(), outputs));
        // Diagnostic: the root nodes of each produced graph, by index, with their output types.
        if let Ok(path) = std::env::var("MXX_IO_DIO2_DUMP_ROOT_NODES") {
            let source = validated.source.root_scope();
            let lines = source
                .nodes()
                .iter()
                .enumerate()
                .map(|(index, node)| {
                    let kind = format!("{:?}", node.kind());
                    let types = (0..node.output_types().len())
                        .filter_map(|port| {
                            root.wire_types.get(&mxx_ir_core::types::WireRef {
                                node: mxx_ir_core::types::NodeId(index as u64),
                                port: mxx_ir_core::types::Port(port as u32),
                            })
                        })
                        .map(|ty| format!("{} bytes", wire_bytes(ty)))
                        .collect::<Vec<_>>();
                    format!("{index}\t{}\t{types:?}", &kind[..kind.len().min(160)])
                })
                .collect::<Vec<_>>();
            std::fs::write(format!("{path}.{}", validated.source.name()), lines.join("\n"))
                .expect("root node dump");
            if std::env::var_os("MXX_IO_DIO2_DUMP_ONLY").is_some() {
                return Err(ApiError::Scheme {
                    source: Box::new(std::io::Error::other("root nodes dumped; stopping")),
                });
            }
        }
        let mut inputs = inputs;
        if estimate_only() {
            synthesize_inputs(&mut self.runtime, &self.parameters, &validated, &mut inputs)?;
        }
        self.runtime.produce(validated, inputs, store, execution_nonce)
    }

    fn evaluate(
        &mut self,
        validated: ValidatedGraph,
        inputs: BTreeMap<String, RuntimeValue>,
        store: &mut FileArtifactStore,
        execution_nonce: [u8; 32],
    ) -> Result<StageOutputs, ApiError> {
        let mut inputs = inputs;
        if estimate_only() {
            synthesize_inputs(&mut self.runtime, &self.parameters, &validated, &mut inputs)?;
        }
        self.runtime.evaluate(validated, inputs, store, execution_nonce)
    }

    fn download_matrix(&self, value: &RuntimeValue) -> Result<DCRTPolyMatrix, ApiError> {
        StageExecution::<FileArtifactStore>::download_matrix(&self.runtime, value)
    }

    fn download_integers(&self, value: &RuntimeValue) -> Result<Vec<BigInt>, ApiError> {
        StageExecution::<FileArtifactStore>::download_integers(&self.runtime, value)
    }
}

#[test]
#[sequential(dcrt_runtime)]
fn test_gpu_dio2_round_trip() {
    let (parameters, function) = toy();
    let inputs = 0..1usize << (function.stream_length() * function.eval_chunk_bits);
    let initial_state = rand::random::<u8>() as usize % (1 << function.state_bits);
    round_trip(parameters, function, initial_state, inputs);
}

/// Isolate actual final-key preprocessing, unmasking and decoding before any
/// refresh. Both evaluator chunks are checked; this diagnostic never replaces
/// the multi-refresh regression.
#[test]
#[sequential(dcrt_runtime)]
fn test_gpu_dio2_single_step_round_trip() {
    let (parameters, function) = toy();
    let function = StreamingFunction::additive(
        function.state_bits,
        function.eval_chunk_bits,
        function.obf_chunk_bits,
        function.state_layout,
    )
    .with_step_row(vec![1, 0, 1, 0])
    .unwrap();
    round_trip(parameters, function, 1, 0..2);
}

/// Two intermediate refreshes, different successive chunks, and final first-prime decoding.
/// The exhaustive two-step gate above remains unchanged; this additional bounded gate exercises
/// loop-carried family roles and step-dependent keys beyond the first refresh.
#[test]
#[sequential(dcrt_runtime)]
fn test_gpu_dio2_three_step_round_trip() {
    let (parameters, function) = toy();
    let function = function.with_step_row(vec![1, 0, 0, 1]).unwrap();
    round_trip(parameters, function, 1, std::iter::once(0b010));
}

/// Bounded full refresh/final-decoder gate for local iteration. Both chunk values
/// occur, the initial state differs from the zero input, and clear equality is
/// mandatory. The exhaustive two-step and two-refresh tests remain available.
#[test]
#[sequential(dcrt_runtime)]
fn test_gpu_dio2_bounded_round_trip() {
    let (parameters, function) = toy();
    round_trip(parameters, function, 1, std::iter::once(0b10));
}

fn round_trip(
    parameters: Dio2Parameters,
    function: StreamingFunction,
    initial_state: usize,
    inputs: impl Iterator<Item = usize>,
) {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .try_init();
    let required_security: u64 =
        read("SECURITY_BITS", "1").parse().expect("SECURITY_BITS must fit u64");
    assert!(required_security > 0, "SECURITY_BITS must be positive");
    assert!(
        parameters.encoding_error_sigma > BigDecimal::from(0),
        "ERROR_SIGMA must be positive; zero-noise fixtures cannot pass the security gate"
    );
    let average = match read("FAILURE_EXPONENT", "worst").as_str() {
        "worst" => None,
        value => {
            let exponent: u32 =
                value.parse().expect("FAILURE_EXPONENT must be worst or a positive integer");
            assert!(exponent > 0, "FAILURE_EXPONENT must be positive");
            Some(mxx_io::dio2::noise::average_model(exponent))
        }
    };
    let statistical_bits = std::env::var("MXX_IO_DIO2_STATISTICAL_BITS").ok().map(|value| {
        let bits: usize = value.parse().expect("STATISTICAL_BITS must be positive");
        assert!(bits > 0, "STATISTICAL_BITS must be positive");
        bits
    });
    // Preserve the existing per-value admission convention. The caller's security
    // model bounds the adversary to at most 2^100 observed random values; this
    // numerical gate does not prove the reduction under that observation bound.
    eprintln!("correctness model={average:?}; per-value statistical target={statistical_bits:?}");
    if statistical_bits.is_none() {
        eprintln!("TOY ONLY: smudge hiding security is not checked");
    }
    let minimum: usize = read("MIN_PRIMES", "1").parse().expect("MIN_PRIMES must fit usize");
    assert!(minimum > 0 && minimum <= parameters.primes.len(), "valid candidate range");
    let parameters = (minimum..=parameters.primes.len())
        .find_map(|count| {
            let mut candidate = parameters.clone();
            candidate.primes.truncate(count);
            match mxx_io::dio2::noise::simulate_noise(&candidate, &function, average.as_ref()) {
                Ok(bounds) if !bounds.is_empty() && bounds.iter().all(|bound| bound.fits() && statistical_bits.is_none_or(|bits| bound.hides(bits))) => {
                    if read("LATTICE_ESTIMATE", "1") == "0" {
                        eprintln!("lattice estimates skipped: the security of these parameters is recorded elsewhere");
                    } else {
                        let source = candidate.pool().expect("candidate root ring");
                        let encodings = lattice_security_bits(
                            source.ring_dimension(), source.modulus().as_ref(), &candidate.encoding_error_sigma,
                        ).expect("encoding lattice security estimator must be available and return a positive estimate");
                        // Match the existing dio2 root-row search model: binary secret, CBD(1)
                        // errors, and two ring rows (2*n coefficient equations).
                        let rows = binary_secret_cbd_security_bits(
                            source.ring_dimension(), source.modulus().as_ref(), 1,
                            2 * u64::from(source.ring_dimension()),
                        ).expect("root-row lattice security estimator must be available and return a positive estimate");
                        eprintln!("candidate n={} primes={count} security(encodings)={encodings} security(rows)={rows} required_security_bits={required_security}", source.ring_dimension());
                        if encodings < required_security || rows < required_security {
                            eprintln!("rejected {count}-prime candidate: lattice security below target");
                            return None;
                        }
                    }
                    eprintln!("selected parameters passing noise and lattice security: {candidate:?}");
                    Some(candidate)
                }
                Ok(bounds) => {
                    for bound in bounds {
                        eprintln!("rejected {count}-prime candidate: fits={} hides={:?} error_bits={:?} spacing_bits={:?} smudge_bits={}",
                            bound.fits(), statistical_bits.map(|bits| bound.hides(bits)),
                            bound.accepted_errors().iter().map(|v| v.bits()).collect::<Vec<_>>(),
                            bound.spacings.iter().map(|v| v.bits()).collect::<Vec<_>>(), bound.smudge.bits());
                    }
                    None
                },
                Err(error) => {
                    eprintln!("rejected {count}-prime toy candidate: {error}");
                    None
                }
            }
        })
        .expect("no candidate within PRIMES satisfies every decoder bound and lattice security target");
    if read("SIMULATION_ONLY", "0") == "1" {
        eprintln!("parameter checks passed; GPU planning/execution/validation not performed");
        return;
    }
    let runtime = gpu_runtime(&parameters);
    let artifact_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("test_data/gpu_round_trip")
        .join(format!("run-{:016x}", rand::random::<u64>()));
    eprintln!("artifact store: {}", artifact_root.display());
    let store = FileArtifactStore::new(artifact_root.clone()).expect("file artifact store");
    let produced = Produced::default();
    let runtime = Recording { runtime, produced: produced.clone(), parameters: parameters.clone() };
    let mut dio2 = Dio2::new(parameters, runtime, store).unwrap();
    if estimate_only() {
        dio2 = dio2.with_inputs_by_shape();
    }
    let steps = function.stream_length();
    let fixed_y = std::env::var("MXX_IO_DIO2_Y_BITS")
        .ok()
        .map(|value| value.parse::<u128>().expect("Y_BITS is an unsigned bit mask"));
    if let Some(bits) = fixed_y {
        let count = steps * function.obf_chunk_bits;
        assert!(count <= 128 && (count == 128 || bits >> count == 0), "Y_BITS fits the function");
    }
    let y = (0..steps)
        .map(|step| {
            (0..function.obf_chunk_bits)
                .map(|bit| {
                    fixed_y.map_or_else(rand::random, |bits| {
                        (bits >> (step * function.obf_chunk_bits + bit)) & 1 != 0
                    })
                })
                .collect()
        })
        .collect::<Vec<Vec<bool>>>();
    eprintln!("round trip case: initial={initial_state}, y={y:?}");
    let started = std::time::Instant::now();
    let obfuscation = dio2
        .obfuscate(&Dio2Function { function: function.clone(), y: y.clone(), initial_state })
        .unwrap();
    eprintln!("obfuscation: {:?}", started.elapsed());
    for input in inputs {
        let x = (0..steps)
            .map(|step| {
                (0..function.eval_chunk_bits)
                    .map(|bit| input >> (step * function.eval_chunk_bits + bit) & 1 == 1)
                    .collect()
            })
            .collect::<Vec<Vec<bool>>>();
        let expected = function.evaluate(initial_state, &x, &y);
        eprintln!("evaluating input {x:?}: expected={expected}");
        let started = std::time::Instant::now();
        if estimate_only() {
            // The evaluation is planned and timed but returns no output to decode.
            let planned = dio2.evaluate(&obfuscation, &x);
            eprintln!(
                "estimate mode: evaluation of {x:?} planned in {:?}; no output is checked ({})",
                started.elapsed(),
                planned.err().map_or("no error".to_owned(), |error| error.to_string())
            );
            continue;
        }
        let output = dio2.evaluate(&obfuscation, &x).unwrap();
        eprintln!("evaluation of {x:?}: {:?}", started.elapsed());
        assert_eq!(output, expected, "input {x:?}");
        // Export the actual selected parameters and recorded graphs, rather than a
        // separate toy fixture. Worst-case admission also supports a 2^-100 claim.
        // Exporting the statement is not a proof of it.
        let exponent = average.as_ref().map_or(100, |model| model.failure_exponent);
        let protocol = dio2.protocol(&obfuscation, Some(exponent)).expect("round-trip protocol");
        let claim_directory = artifact_root.join(format!("claim-input-{input}"));
        std::fs::create_dir_all(&claim_directory).expect("claim directory");
        mxx_ir_core::lean::protocol::export(&protocol, &claim_directory, true)
            .expect("average correctness statement export");
        eprintln!("average correctness statement: {}", claim_directory.display());
        eprintln!(
            "round trip verified for input {x:?}: actual={output} expected={expected}, initial={initial_state}, y={y:?}"
        );
    }
}

fn gpu_runtime(parameters: &Dio2Parameters) -> GpuRuntime {
    GpuRuntime::new(gpu_backend_on(
        parameters.rings().unwrap().into_iter().map(|ring| {
            GpuDCRTPolyParams::new(ring.ring_dimension(), ring.to_crt().0, ring.base_bits(), None)
        }),
        detected_gpu_device_ids(),
    ))
    .expect("GPU runtime")
}
