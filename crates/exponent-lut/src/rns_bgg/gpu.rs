//! GPU unit checks for RNS-BGG ring wiring, decoder arithmetic and stage composition.
//!
//! Component regressions exercise keys, rows, loop bindings and artifact imports without
//! constructing an application obfuscation. Device tests are opt-in (`--ignored`). Their
//! small ring/PRF fixture accepts `MXX_EXPONENT_LUT_COMPONENT_*` overrides. Complete
//! application round trips remain in the owning application's integration tests.

use super::RnsBggParameters;
use mxx_backends::poly::{
    PolyParams,
    dcrt::{gpu::GpuDCRTPolyParams, params::DCRTPolyParams},
};
use num_bigint::BigUint;
use serial_test::serial as sequential;

fn gpu_parameters(level: &DCRTPolyParams, device: i32) -> GpuDCRTPolyParams {
    GpuDCRTPolyParams::new_with_gpu(
        level.ring_dimension(),
        level.to_crt().0,
        level.base_bits(),
        vec![device],
        None,
        None,
        None,
    )
}

#[test]
#[sequential(dcrt_runtime)]
fn test_gpu_rns_bgg_parameter_levels_preserve_ring_shapes() {
    let level = DCRTPolyParams::new(16, 2, 17, 4, None, None);
    let parameters = RnsBggParameters::new(vec![level.clone()], 1, 1).unwrap();
    let gpu = gpu_parameters(parameters.level(0).unwrap(), 0);
    assert_eq!(gpu.ring_dimension(), level.ring_dimension());
    assert_eq!(gpu.to_crt().0, level.to_crt().0);
}

#[test]
#[sequential(dcrt_runtime)]
fn test_gpu_rns_bgg_operations_per_drop_three_at_boundaries() {
    let pool = DCRTPolyParams::new(16, 4, 17, 4, None, None);
    let primes = pool.to_crt().0;
    let levels = [4usize, 3, 2, 1]
        .into_iter()
        .map(|depth| {
            let modulus = primes[..depth]
                .iter()
                .fold(BigUint::from(1u8), |product, prime| product * BigUint::from(*prime));
            pool.select_modulus(&modulus).expect("nested RNS modulus level")
        })
        .collect::<Vec<_>>();
    let parameters = RnsBggParameters::new(levels, 1, 3).expect("valid cadence");

    assert_eq!(parameters.operations_per_drop(), 3);
    // Logical levels 0..=2 share the first physical CRT depth.  The drop is
    // selected at the first operation in each subsequent cadence window.
    assert_eq!(super::planned_crt_depth(0, 3, 1, 4, 1).unwrap(), 4);
    assert_eq!(super::planned_crt_depth(2, 3, 1, 4, 1).unwrap(), 4);
    assert_eq!(super::planned_crt_depth(3, 3, 1, 4, 1).unwrap(), 3);
    assert_eq!(super::planned_crt_depth(5, 3, 1, 4, 1).unwrap(), 3);
    assert_eq!(super::planned_crt_depth(6, 3, 1, 4, 1).unwrap(), 2);
    assert_eq!(super::planned_crt_depth(9, 3, 1, 4, 1).unwrap(), 1);
    assert!(super::planned_crt_depth(0, 0, 1, 4, 1).is_err());
}

mod component_tests {
    use crate::ExpLayout;
    use mxx_backends::{GpuRuntime, MemoryArtifactStore, poly::PolyParams};
    use serial_test::serial as sequential;

    /// Small fixed-modulus chain for GPU component regressions. The fixture belongs to
    /// exponent-lut and has no dependency on an application scheme.
    struct ComponentParameters {
        ring_dimension: u32,
        primes: Vec<u64>,
        base_bits: u32,
        levels: usize,
        prf: crate::refresh::PrfSettings,
        trapdoor_sigma: u32,
        pool: mxx_backends::poly::dcrt::params::DCRTPolyParams,
    }
    impl ComponentParameters {
        fn pool(&self) -> Result<mxx_backends::poly::dcrt::params::DCRTPolyParams, String> {
            Ok(self.pool.clone())
        }
        fn columns(&self) -> Result<usize, String> {
            Ok(self.pool.modulus_digits())
        }
        fn decoding_level(&self) -> usize {
            self.levels - 2
        }
        fn root(&self, key: [u8; 32]) -> Result<crate::rns_bgg::RnsBggRoot, String> {
            Ok(crate::rns_bgg::RnsBggRoot::new(self.pool.clone(), key))
        }
        fn chain(
            &self,
            root: &crate::rns_bgg::RnsBggRoot,
        ) -> Result<crate::rns_bgg::RnsBggParameters, crate::rns_bgg::RnsBggError> {
            crate::rns_bgg::RnsBggParameters::new(vec![self.pool.clone(); self.levels], 0, 1)?
                .with_root(root.clone())
        }
    }
    fn component_parameters() -> ComponentParameters {
        let read = |name: &str, default: usize| {
            std::env::var(format!("MXX_EXPONENT_LUT_COMPONENT_{name}"))
                .map_or(default, |value| value.parse().expect("integer component parameter"))
        };
        let n = read("N", 4) as u32;
        let bits = read("CRT_BITS", 60);
        let primes = crate::test_support::primes(n, read("PRIMES", 6), bits);
        let base_bits = read("BASE_BITS", 30) as u32;
        let pool = mxx_backends::poly::dcrt::params::DCRTPolyParams::try_new(
            n,
            primes.len(),
            bits,
            base_bits,
            Some(primes.clone()),
            None,
        )
        .expect("component CRT ring");
        ComponentParameters {
            ring_dimension: n,
            primes,
            base_bits,
            pool,
            levels: read("LEVELS", 6),
            trapdoor_sigma: read("TRAPDOOR_SIGMA", 4) as u32,
            prf: crate::refresh::PrfSettings {
                lwr_dimension: 1,
                support_weight: 1,
                input_modulus: read("INPUT_MODULUS", 4),
                output_modulus: read("OUTPUT_MODULUS", 4),
                bucket_width: 0,
            },
        }
    }
    fn gpu_runtime(parameters: &ComponentParameters) -> GpuRuntime {
        let pool = &parameters.pool;
        let rings = [
            pool.clone(),
            pool.select_modulus(&num_bigint::BigUint::from(parameters.primes[0])).unwrap(),
        ];
        GpuRuntime::new(mxx_backends::backend::poly_gpu::gpu_backend_on(
            rings.into_iter().map(|ring| {
                mxx_backends::poly::dcrt::gpu::GpuDCRTPolyParams::new(
                    ring.ring_dimension(),
                    ring.to_crt().0,
                    ring.base_bits(),
                    None,
                )
            }),
            mxx_backends::poly::dcrt::gpu::detected_gpu_device_ids(),
        ))
        .expect("GPU runtime")
    }
    /// Final cofactor selection and multi-column digit smudging have exactly the same
    /// public-key graph whether evaluated alone or alongside encoding rows.
    #[test]
    #[ignore = "requires a supported GPU"]
    #[sequential(dcrt_runtime)]
    fn test_gpu_rns_bgg_decoder_key_agreement() {
        use crate::{
            api::{StageExecution, StageGraph, execute_graph},
            rns_bgg::{Carrier, Key, RnsBggForm, Row, smudge_term},
        };
        use mxx_backends::RuntimeValue;
        use mxx_dsl::{DslContext, HashTag};
        use mxx_ir_core::IntExpr;
        use std::collections::BTreeMap;
        let parameters = component_parameters();
        let root = parameters.root(rand::random()).unwrap();
        let chain = parameters.chain(&root).unwrap();
        let ring = root.ring();
        let level = parameters.decoding_level();
        let modulus = chain.level(level).unwrap().modulus().as_ref().clone();
        let source_key = root.input_key(root.hash_key_input(), "decoder-source", None).unwrap();
        let source_row = (
            ring.hash_matrix(
                root.hash_key_input(),
                HashTag::from(b"decoder-row.0".to_vec()),
                (1, root.columns()),
            ),
            ring.hash_matrix(
                root.hash_key_input(),
                HashTag::from(b"decoder-row.1".to_vec()),
                (1, root.columns()),
            ),
        );
        let cofactor =
            chain.scalar(level, num_bigint::BigInt::from(&modulus / parameters.primes[0])).unwrap();
        let key = source_key
            .clone()
            .retarget(&chain, (0, RnsBggForm::State), level, cofactor.clone())
            .unwrap();
        let row = (source_row, source_key)
            .retarget(&chain, (0, RnsBggForm::State), level, cofactor)
            .unwrap();
        let digit_key = |block: IntExpr| {
            root.input_key(
                root.hash_key_input(),
                "decoder-digit",
                Some(mxx_dsl::Int::evaluate(block)),
            )
            .unwrap()
        };
        let keys = smudge_term::<Key>(
            &ring,
            &modulus,
            parameters.prf.output_modulus,
            3,
            (2, 4, IntExpr::constant(1)),
            |block, weight| {
                digit_key(block).retarget(&chain, (0, RnsBggForm::State), level, weight)
            },
        )
        .unwrap();
        let rows = smudge_term::<Row>(
            &ring,
            &modulus,
            parameters.prf.output_modulus,
            3,
            (2, 4, IntExpr::constant(1)),
            |block, weight| {
                let value = ring.hash_matrix(
                    root.hash_key_input(),
                    HashTag::from(b"decoder-digits".to_vec()),
                    (1, root.columns()),
                );
                ((value.clone(), value), digit_key(block)).retarget(
                    &chain,
                    (0, RnsBggForm::State),
                    level,
                    weight,
                )
            },
        )
        .unwrap();
        let mut graph = DslContext::new("decoder-key-agreement");
        let mut pairs = Vec::new();
        for (kind, expected, actual) in
            [("source", key.component(1), row.1.component(1)), ("smudge", keys, rows[..2].to_vec())]
        {
            for (entry, (expected, actual)) in expected.into_iter().zip(actual).enumerate() {
                let expected_name = format!("{kind}.{entry}.key");
                let actual_name = format!("{kind}.{entry}.row-key");
                graph = graph
                    .output(&expected_name, expected)
                    .unwrap()
                    .output(&actual_name, actual)
                    .unwrap();
                pairs.push((expected_name, actual_name));
            }
        }
        let mut runtime = gpu_runtime(&parameters);
        let graph = StageGraph::new(
            graph.build().unwrap(),
            BTreeMap::from([(
                root.hash_key_input_name(),
                RuntimeValue::Bytes(root.hash_key().as_slice().into()),
            )]),
            BTreeMap::new(),
        );
        let output = execute_graph(
            graph,
            &Default::default(),
            &mut runtime,
            &mut MemoryArtifactStore::default(),
            |_| Ok(()),
        )
        .unwrap();
        for (expected, actual) in pairs {
            let expected_value =
                <GpuRuntime as StageExecution<MemoryArtifactStore>>::download_matrix(
                    &runtime,
                    &output.outputs[&expected],
                )
                .unwrap();
            let actual_value =
                <GpuRuntime as StageExecution<MemoryArtifactStore>>::download_matrix(
                    &runtime,
                    &output.outputs[&actual],
                )
                .unwrap();
            assert_eq!(expected_value, actual_value, "{expected} vs {actual}");
            eprintln!(
                "decoder key equality verified: {expected} vs {actual}, shape={:?}",
                expected_value.size()
            );
        }
    }

    /// Isolate repeated loop bindings from the expensive cryptographic refresh. The
    /// five row families, ordinary hint, clear labels and step/chunk hash domains
    /// follow the production carry shape. Expected values are constructed separately
    /// with constant indices and evaluated on the GPU too.
    #[test]
    #[ignore = "requires a supported GPU"]
    #[sequential(dcrt_runtime)]
    fn test_gpu_rns_bgg_repeated_carry_bindings() {
        use crate::api::{StageExecution, StageGraph, execute_graph};
        use mxx_backends::RuntimeValue;
        use mxx_dsl::{DslContext, Family, HashTag, Int, iterate, parallel};
        use std::collections::BTreeMap;

        let parameters = component_parameters();
        let root = parameters.root(rand::random()).unwrap();
        let ring = root.ring();
        let counts = [1, 1, 2, 2, 1];
        let initial = counts
            .into_iter()
            .enumerate()
            .map(|(role, count)| {
                parallel(count, |member| {
                    Ok((
                        ring.polynomial([member.clone().add(10 * role + 1).expression()?]),
                        ring.polynomial([member.add(10 * role + 5).expression()?]),
                    ))
                })
                .unwrap()
            })
            .collect::<Vec<_>>();
        let hash = |step: Int| {
            let chunk = step.clone().rem(2usize);
            let mut tag = HashTag::from(b"dio2/carry-regression".to_vec());
            tag.push_integer(step);
            tag.push_integer(chunk);
            ring.hash_matrix(root.hash_key_input(), tag, (1, 1))
        };
        let (rows, hint, labels) = iterate(
            3usize,
            (
                initial,
                ring.identity(1),
                Family::pack(vec![Int::constant(0), Int::constant(1)]).unwrap(),
            ),
            |step, (rows, hint, labels)| {
                // Production computes private/state together, then projects each
                // into its own singleton carry family.
                let scalars = parallel(2usize, |role| {
                    let private = rows[0].at(0usize);
                    let state = rows[1].at(0usize);
                    let previous = mxx_dsl::select(role, vec![private, state])?;
                    let label =
                        labels.at(0usize).lift_to_constant_polynomial(ring.matrix_type((1, 1)));
                    let components = parallel(2usize, |component| {
                        let previous = mxx_dsl::select(
                            component.clone(),
                            vec![previous.0.clone(), previous.1.clone()],
                        )?;
                        let extra = mxx_dsl::select(
                            component,
                            vec![
                                label.clone() + hash(step.clone()),
                                ring.identity(1) - ring.identity(1),
                            ],
                        )?;
                        Ok(previous + hint.clone() + extra)
                    })?;
                    Ok((components.at(0usize), components.at(1usize)))
                })?;
                let rows = counts
                    .into_iter()
                    .enumerate()
                    .map(|(role, count)| {
                        if role < 2 {
                            return parallel(1usize, |_| Ok(scalars.at(role)));
                        }
                        parallel(count, |member| {
                            let previous = rows[role].at(member.clone());
                            let label = labels
                                .at(member.rem(2usize))
                                .lift_to_constant_polynomial(ring.matrix_type((1, 1)));
                            Ok((
                                previous.0 + hint.clone() + label + hash(step.clone()),
                                previous.1 + hint.clone(),
                            ))
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let labels =
                    parallel(2usize, |member| Ok(labels.at(member).add(step.clone()).add(1usize)))?;
                Ok((rows, hint + ring.identity(1), labels))
            },
        )
        .unwrap();
        let mut graph = DslContext::new("dio2-repeated-carry-bindings");
        let mut pairs = Vec::new();
        for (role, count) in counts.into_iter().enumerate() {
            for member in 0..count {
                let actual = rows[role].at(member);
                let mut expected =
                    ring.polynomial([mxx_ir_core::IntExpr::constant(10 * role + member + 1)]);
                let mut label = member % 2;
                for step in 0..3 {
                    expected = expected +
                        ring.polynomial([mxx_ir_core::IntExpr::constant(step + 1 + label)]) +
                        hash(Int::constant(step));
                    label += step + 1;
                }
                for (component, actual, expected) in [
                    (0, actual.0, expected),
                    (
                        1,
                        actual.1,
                        ring.polynomial([mxx_ir_core::IntExpr::constant(
                            10 * role + member + 5 + 6,
                        )]),
                    ),
                ] {
                    let name = format!("role{role}.{member}.{component}");
                    graph = graph
                        .output(format!("{name}.actual"), actual)
                        .unwrap()
                        .output(format!("{name}.expected"), expected)
                        .unwrap();
                    pairs.push(name);
                }
            }
        }
        graph = graph
            .output("hint.actual", hint)
            .unwrap()
            .output("hint.expected", ring.polynomial([mxx_ir_core::IntExpr::constant(4)]))
            .unwrap()
            .output("labels", labels)
            .unwrap();
        pairs.push("hint".to_owned());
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
        for name in pairs {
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
        let labels = <GpuRuntime as StageExecution<MemoryArtifactStore>>::download_integers(
            &runtime,
            &output.outputs["labels"],
        )
        .unwrap();
        assert_eq!(labels, vec![6.into(), 7.into()]);
    }

    /// Plaintext validation follows rounding: small pre-rounding errors remain
    /// accepted, while zero, multiple terms, invalid coefficients and misalignment
    /// cannot silently become state zero.
    #[test]
    #[ignore = "requires a supported GPU"]
    #[sequential(dcrt_runtime)]
    fn test_gpu_rns_bgg_monomial_decoder_validation() {
        use crate::{
            api::{StageExecution, StageGraph, execute_graph},
            decoder::monomial_exponent,
        };
        use mxx_dsl::DslContext;
        use mxx_ir_core::IntExpr;
        use std::collections::BTreeMap;
        let parameters = component_parameters();
        let root = parameters.root(rand::random()).unwrap();
        let source = root.ring();
        let plaintext = source.slice_crt(0, 1);
        let q = parameters.primes[0];
        let n = parameters.ring_dimension as usize;
        let delta = parameters
            .primes
            .iter()
            .skip(1)
            .map(|p| num_bigint::BigInt::from(*p))
            .product::<num_bigint::BigInt>();
        let cases = vec![
            ("state-zero", plaintext.polynomial([IntExpr::constant(1)]), 1, 0),
            ("state-one", plaintext.polynomial([IntExpr::constant(0), IntExpr::constant(1)]), 1, 1),
            (
                "negative",
                plaintext.polynomial([IntExpr::constant(0), IntExpr::constant(-1)]),
                1,
                (n + 1) as i64,
            ),
            ("aligned", plaintext.identity(1).multiply_monomial(2usize), 2, 1),
            ("zero", plaintext.polynomial([IntExpr::constant(0)]), 1, -1),
            ("coefficient-two", plaintext.polynomial([IntExpr::constant(2)]), 1, -1),
            (
                "two-terms",
                plaintext.polynomial([IntExpr::constant(1), IntExpr::constant(1)]),
                1,
                -1,
            ),
            ("unaligned", plaintext.identity(1).multiply_monomial(1usize), 2, -1),
            (
                "rounded-noise",
                source
                    .polynomial([IntExpr::constant(delta + 1), IntExpr::constant(-1)])
                    .modulus_switch(&plaintext),
                1,
                0,
            ),
        ];
        let mut graph = DslContext::new("dio2-monomial-decoder-validation");
        let mut expected = Vec::new();
        for (name, value, stride, state) in cases {
            // Compare the former arithmetic on valid plaintexts too. Its wide
            // intermediate integer bounds are distinct from boolean validity checks;
            // this isolates any lowering issue from cryptographic noise or refresh.
            if state >= 0 {
                let exponent = mxx_dsl::iterate(n, mxx_dsl::Int::constant(0), |k, total| {
                    let c = value.clone().extract_coefficient(k.expression()?);
                    let v = c.clone().sub(c.mul(2).div(q as i64).mul(q as i64));
                    let up = v.clone().mul(v.clone().add(1)).div(2);
                    let down = v.clone().mul(v.sub(1)).div(2);
                    Ok(total.add(k.clone().mul(up)).add(k.add(n as i64).mul(down)))
                })
                .unwrap();
                let legacy = format!("{name}.legacy");
                graph = graph.output(&legacy, exponent.div(stride)).unwrap();
                expected.push((legacy, state));
            }
            graph = graph.output(name, monomial_exponent(value, q, n, stride).unwrap()).unwrap();
            expected.push((name.to_owned(), state));
        }
        let mut runtime = gpu_runtime(&parameters);
        let output = execute_graph(
            StageGraph::new(graph.build().unwrap(), BTreeMap::new(), BTreeMap::new()),
            &Default::default(),
            &mut runtime,
            &mut MemoryArtifactStore::default(),
            |_| Ok(()),
        )
        .unwrap();
        for (name, expected) in expected {
            let actual = <GpuRuntime as StageExecution<MemoryArtifactStore>>::download_integers(
                &runtime,
                &output.outputs[&name],
            )
            .unwrap();
            assert_eq!(actual, vec![expected.into()], "{name}");
        }
    }

    /// Exercise the exact GPU cofactor rounding/recombination used by refresh,
    /// independently of Program lowering and preimage sampling.
    #[test]
    #[ignore = "requires a supported GPU"]
    #[sequential(dcrt_runtime)]
    fn test_gpu_rns_bgg_refresh_residue_reconstruction() {
        use crate::{
            api::{StageExecution, StageGraph, execute_graph},
            rns_bgg::{decoded_residue_term, parallel_component_sum},
        };
        use mxx_dsl::{DslContext, Int};
        use mxx_ir_core::IntExpr;
        use num_bigint::BigUint;
        use std::collections::BTreeMap;
        let parameters = component_parameters();
        let root = parameters.root(rand::random()).unwrap();
        let ring = root.ring();
        let target = ring.uniform_residue((1, parameters.columns().unwrap()));
        let modulus: BigUint = parameters.primes.iter().copied().map(BigUint::from).product();
        let terms = parallel_component_sum(parameters.primes.len(), |prime| {
            let cofactor = IntExpr::Select {
                selector: Box::new(prime.expression()?),
                branches: parameters.primes.iter().map(|q| IntExpr::from(&modulus / q)).collect(),
            };
            let decoded = target.clone() * ring.polynomial([cofactor]) +
                ring.all_coefficients((1, parameters.columns().unwrap()), 1);
            Ok(vec![decoded_residue_term(
                &parameters.primes,
                Int::evaluate(prime.expression()?),
                parameters.ring_dimension,
                decoded,
            )?])
        })
        .unwrap();
        let graph = DslContext::new("dio2-refresh-residue-reconstruction")
            .output("actual", terms[0].clone())
            .unwrap()
            .output("expected", target)
            .unwrap()
            .build()
            .unwrap();
        let mut runtime = gpu_runtime(&parameters);
        let output = execute_graph(
            StageGraph::new(graph, BTreeMap::new(), BTreeMap::new()),
            &Default::default(),
            &mut runtime,
            &mut MemoryArtifactStore::default(),
            |_| Ok(()),
        )
        .unwrap();
        let actual = <GpuRuntime as StageExecution<MemoryArtifactStore>>::download_matrix(
            &runtime,
            &output.outputs["actual"],
        )
        .unwrap();
        let expected = <GpuRuntime as StageExecution<MemoryArtifactStore>>::download_matrix(
            &runtime,
            &output.outputs["expected"],
        )
        .unwrap();
        assert_eq!(actual, expected, "cofactor rounding and CRT recombination");
    }

    /// Exact fixed-Q0 refresh algebra with signed masks and fresh-column placement,
    /// including nested part/prime/column reductions on the GPU.
    #[test]
    #[ignore = "requires a supported GPU"]
    #[sequential(dcrt_runtime)]
    fn test_gpu_rns_bgg_exact_refresh_arithmetic() {
        use crate::{
            api::{StageExecution, StageGraph, execute_graph},
            refresh::TopReference,
            rns_bgg::{
                decoded_residue_term, parallel_component_sum, refresh_combination,
                refresh_fresh_term,
            },
        };
        use mxx_dsl::{DslContext, Mat};
        use mxx_ir_core::{
            IntExpr,
            node::{ConcatAxis, IndexRange},
        };
        use std::collections::BTreeMap;
        let parameters = component_parameters();
        let root = parameters.root(rand::random()).unwrap();
        let chain = parameters.chain(&root).unwrap();
        let level = parameters.decoding_level();
        let ring = root.ring();
        let width = parameters.columns().unwrap();
        let gadget = chain.public_gadget(level).unwrap();
        let reference = TopReference {
            top: parameters.primes.clone(),
            next: parameters.primes.clone(),
            ring_dimension: parameters.ring_dimension,
            base_bits: parameters.base_bits,
        };
        let pairs = mxx_dsl::parallel(2usize, |part| {
            let part_index = part.expression()?;
            let mask = ring.polynomial([-1, 1, 1, -1].map(IntExpr::constant));
            let payload = ring.identity(1).multiply_monomial(part.add(1usize));
            let a_prime = ring.uniform_residue((2, width));
            let noise = |column: IntExpr| {
                ring.polynomial([IntExpr::Add(Box::new(column), Box::new(part_index.clone())) -
                    IntExpr::constant(1)])
            };
            let terms = parallel_component_sum(parameters.primes.len(), |prime| {
                let actions = chain.refresh_actions(
                    level,
                    a_prime.clone(),
                    prime.clone(),
                    &reference,
                    None,
                )?;
                let fresh = refresh_fresh_term(width, &actions, |column| {
                    Ok(vec![-(noise(column.clone()) * gadget.clone())])
                })?;
                let encoding = refresh_combination(
                    (-(mask.clone() * gadget.clone()), -gadget.clone()),
                    -(payload.clone() * gadget.clone()),
                    fresh[0].clone(),
                    &actions,
                )?;
                Ok(vec![decoded_residue_term(
                    &parameters.primes,
                    prime,
                    parameters.ring_dimension,
                    -encoding,
                )?])
            })
            .map_err(|_| mxx_dsl::DslError::Schema)?;
            let row = |index| {
                a_prime.clone().slice(
                    Some(IndexRange {
                        start: IntExpr::constant(index),
                        end: IntExpr::constant(index + 1),
                    }),
                    None,
                )
            };
            let expected = mask * row(0) + row(1) - payload * gadget.clone() +
                Mat::concat(
                    ConcatAxis::Columns,
                    (0..width).map(|column| noise(IntExpr::constant(column))).collect(),
                );
            Ok((terms[0].clone(), expected))
        })
        .unwrap();
        let mut graph = DslContext::new("dio2-exact-refresh-arithmetic");
        for part in 0..2 {
            let (actual, expected) = pairs.at(part);
            graph = graph
                .output(format!("{part}.actual"), actual)
                .unwrap()
                .output(format!("{part}.expected"), expected)
                .unwrap();
        }
        let mut runtime = gpu_runtime(&parameters);
        let output = execute_graph(
            StageGraph::new(graph.build().unwrap(), BTreeMap::new(), BTreeMap::new()),
            &Default::default(),
            &mut runtime,
            &mut MemoryArtifactStore::default(),
            |_| Ok(()),
        )
        .unwrap();
        for part in 0..2 {
            let actual = <GpuRuntime as StageExecution<MemoryArtifactStore>>::download_matrix(
                &runtime,
                &output.outputs[&format!("{part}.actual")],
            )
            .unwrap();
            let expected = <GpuRuntime as StageExecution<MemoryArtifactStore>>::download_matrix(
                &runtime,
                &output.outputs[&format!("{part}.expected")],
            )
            .unwrap();
            assert_eq!(actual, expected, "refresh part {part}");
        }
    }

    /// Actual encrypted sign sampler and scalar/family helper automorphisms, independently
    /// of refresh unmasking and carry storage. Every output is checked against the
    /// scalar PRF oracle; cryptographic stages execute on the GPU.
    #[test]
    #[ignore = "requires a supported GPU"]
    #[sequential(dcrt_runtime)]
    fn test_gpu_rns_bgg_mask_sampler_and_helpers() {
        use crate::{
            api::{self, GraphEmission, OnlineEvalBuild, ProgramBuild, StageExecution},
            program::{ExponentLutProgramBuilder, FamilyRange, LutTable, Operand, split_deferred},
            program_gadgets::{
                pbc::clear_pbc_inner_product, prf::PrfKeys, prf_sampler::PrfSampler,
            },
            rns_bgg::{
                RnsBggDerivedWorkload, RnsBggParameters, RnsEncryptBuild, RnsOnlineEvalBuild,
                RnsOutputUse, RnsPreprocessBuild,
            },
        };
        use mxx_backends::poly::{Poly, dcrt::poly::DCRTPoly};
        use mxx_dsl::DslContext;
        use mxx_ir_core::{IntExpr, ParamEnv};
        use std::collections::{BTreeMap, BTreeSet};
        let toy = component_parameters();
        let n = toy.ring_dimension as usize;
        let settings = &toy.prf;
        let profile = settings.profile(n).unwrap();
        let keys = settings
            .generate_keys(&mut <rand::rngs::StdRng as rand::SeedableRng>::from_os_rng(), n)
            .unwrap();
        let layouts = keys.iter().map(|key| key.public_layout.clone()).collect::<Vec<_>>();
        let mut builder = ExponentLutProgramBuilder::new();
        let (sampler, sigma) = PrfSampler::sign_polynomial(
            &mut builder,
            profile,
            PrfKeys::new(&layouts).unwrap(),
            None,
        )
        .unwrap();
        let indices = (3..2 * n).step_by(2).collect::<Vec<_>>();
        let lut =
            builder.register_lut(LutTable::automorphism_family(indices.clone()).unwrap()).unwrap();
        let helpers = builder
            .parallel(FamilyRange::full(IntExpr::constant(indices.len())).unwrap(), |body, _| {
                Ok(Operand::Scalar(body.lut(Operand::Scalar(sigma), lut)?))
            })
            .unwrap();
        let packed = builder.sum_columns(helpers, indices.len()).unwrap();
        let program =
            builder.finish(vec![Operand::Scalar(sigma), Operand::Scalar(packed)]).unwrap();
        let pool = toy.pool().unwrap();
        let workload = RnsBggDerivedWorkload::from_program(&program).unwrap();
        let parameters = RnsBggParameters::new(vec![pool.clone(); toy.levels], 0, 1).unwrap();
        let mut runtime = gpu_runtime(&toy);
        for label in 0..settings.input_modulus {
            // A fresh session owns each plaintext case; one session identity cannot
            // be reused with a different ciphertext descriptor.
            let mut store = MemoryArtifactStore::default();
            let hash: [u8; 32] = rand::random();
            let context: [u8; 32] = rand::random();
            let payload = RnsEncryptBuild::new(&parameters, context)
                .sample_payload_secret(&mut runtime, &mut store, |_| Ok(()))
                .unwrap();
            let mask = RnsEncryptBuild::new(&parameters, context)
                .sample_mask_secret(&mut runtime, &mut store, |_| Ok(()))
                .unwrap();
            let (rhs, tables) = sampler.key_inputs::<DCRTPoly>(&pool, &keys).unwrap();
            let (preprocess, online) = api::preprocess(
                &program,
                &ParamEnv::default(),
                &rhs,
                Some(&payload),
                &hash,
                RnsPreprocessBuild::new(&parameters, context)
                    .with_output_use(RnsOutputUse::Gadget)
                    .with_data(tables.clone()),
                &mut runtime,
                &mut store,
                |_, outputs| Ok(outputs),
                |_| Ok(()),
            )
            .unwrap();
            let labels = vec![label; settings.lwr_dimension];
            let lhs = sampler.plaintext_inputs::<DCRTPoly>(&pool, &labels).unwrap();
            let encrypted = api::encrypt(
                &program.encryption_inputs(),
                &ParamEnv::default(),
                &lhs,
                Some(&preprocess),
                &payload,
                Some(&mask),
                &hash,
                RnsEncryptBuild::new(&parameters, context),
                &mut runtime,
                &mut store,
                |_| Ok(()),
                |_| Ok(()),
            )
            .unwrap();
            let mut build = RnsOnlineEvalBuild::new(&parameters, context)
                .with_output_use(RnsOutputUse::Gadget)
                .with_data(tables);
            build
                .bind_artifacts(&program, &ParamEnv::default(), &online, &encrypted, &hash)
                .unwrap();
            let (outputs, deferred) =
                split_deferred(build.lower_deferred(&program, &BTreeSet::from([1])).unwrap());
            let blocks = mxx_dsl::parallel(indices.len(), |index| {
                Ok(build.deferred_block(&program, &deferred[&1], &index.expression()?).unwrap())
            })
            .unwrap();
            let labels = labels.into_iter().map(|x| x as u64).collect::<Vec<_>>();
            let samples = keys
                .iter()
                .map(|key| {
                    let z = clear_pbc_inner_product(
                        &key.public_layout,
                        key.private_schedule(),
                        &labels,
                        profile.q().unwrap() as u64,
                    )
                    .unwrap();
                    sampler.sample_at(&program, z as usize).unwrap()
                })
                .collect::<Vec<_>>();
            let mut graph = DslContext::new("dio2-deferred-mask-oracle");
            let mut names = Vec::new();
            for (output, automorphism) in
                std::iter::once(1).chain(indices.iter().copied()).enumerate()
            {
                let encoding =
                    if output == 0 { outputs[0].clone().unwrap() } else { blocks.at(output - 1) };
                let level = workload.level(encoding.wire()).unwrap();
                let ring = parameters.ring(level).unwrap();
                let expected = samples.iter().enumerate().fold(
                    DCRTPoly::const_zero(&pool),
                    |sum, (coefficient, sample)| {
                        let exponent = coefficient * automorphism % (2 * n);
                        let term = DCRTPoly::const_rotate_poly(&pool, exponent % n);
                        let sign = if exponent < n { *sample } else { -*sample };
                        if sign == 1 { sum + term } else { sum - term }
                    },
                );
                let expected =
                    ring.polynomial(expected.coeffs_biguints().into_iter().map(IntExpr::from));
                let carrier = parameters
                    .output_carrier(&program, encoding.wire(), level, RnsOutputUse::Gadget)
                    .unwrap();
                let residual = encoding
                    .verification_residual(&parameters, &carrier, &payload, &mask, expected)
                    .unwrap();
                for (component, value) in [residual.0, residual.1].into_iter().enumerate() {
                    let name = format!("residual-{output}-{component}");
                    graph = graph.output(&name, value).unwrap();
                    names.push(name);
                }
            }
            let mut inputs = build.runtime_inputs();
            payload.bind_runtime(&mut inputs);
            mask.bind_runtime(&mut inputs);
            let (graph, ()) = GraphEmission {
                graph,
                runtime_inputs: inputs,
                manifests: BTreeMap::from([
                    (online.production().clone(), online.manifest().clone()),
                    (encrypted.production().clone(), encrypted.manifest().clone()),
                ]),
                descriptor: (),
            }
            .build()
            .unwrap();
            let result =
                api::execute_graph(graph, &ParamEnv::default(), &mut runtime, &mut store, |_| {
                    Ok(())
                })
                .unwrap();
            for name in names {
                let residual =
                    <GpuRuntime as StageExecution<MemoryArtifactStore>>::download_matrix(
                        &runtime,
                        &result.outputs[&name],
                    )
                    .unwrap();
                let (rows, columns) = residual.size();
                for row in 0..rows {
                    for column in 0..columns {
                        assert_eq!(
                            residual.entry(row, column),
                            DCRTPoly::const_zero(&pool),
                            "label={label}, {name}, column={column}, samples={samples:?}"
                        );
                    }
                }
            }
            eprintln!(
                "deferred mask/helper exact oracle verified: label={label}, samples={samples:?}"
            );
        }
    }

    /// Refresh uses wide preimages, whereas the working final decoder uses one
    /// column. Check their exact anchor equation before attributing failures to noise.
    #[test]
    #[ignore = "requires a supported GPU"]
    #[sequential(dcrt_runtime)]
    fn test_gpu_rns_bgg_refresh_preimage_equation() {
        use crate::api::{StageExecution, StageGraph, execute_artifacts, execute_graph};
        use mxx_dsl::{ArtifactAvailability, DslContext, Leaf, Mat};
        use mxx_ir_core::types::TrapdoorInstantiation;
        use std::collections::BTreeMap;
        let parameters = component_parameters();
        let root = parameters.root(rand::random()).unwrap();
        let ring = root.ring();
        let runtime_inputs = BTreeMap::from([(
            root.hash_key_input_name(),
            mxx_backends::RuntimeValue::Bytes(root.hash_key().as_slice().into()),
        )]);
        let columns = parameters.columns().unwrap();
        let per = parameters.primes.len() * columns;
        let total = 2 * per;
        let bound = mxx_backends::sampler::bounds::default_preimage_cutoff(
            parameters.ring_dimension,
            2,
            columns,
            1u32 << parameters.base_bits,
            parameters.trapdoor_sigma as f64,
            TrapdoorInstantiation::Computational,
        )
        .unwrap();
        let trapdoors = mxx_dsl::parallel(1usize, |_| {
            Ok(ring.sample_trapdoor(
                2usize,
                parameters.trapdoor_sigma,
                1u64 << parameters.base_bits,
                columns,
                num_bigint::BigInt::from(bound.clone()),
            ))
        })
        .unwrap();
        let public = trapdoors.public_matrices();
        let rows = crate::decoder::unmask::UNMASK_ROWS * (columns + 2);
        let key = |index| {
            let key = root.input_key(root.hash_key_input(), "preimage-test", Some(index)).unwrap();
            Mat::concat(mxx_ir_core::node::ConcatAxis::Rows, vec![key.0.0, key.1.0])
        };
        let instances = mxx_dsl::parallel(2usize, |instance| {
            Ok(Leaf::of(mxx_dsl::parallel(per, |prime| {
                Ok(trapdoors
                    .at(0usize)
                    .sample_preimage(key(instance.clone().mul(per).add(prime)), (rows, columns)))
            })?)
            .unwrap())
        })
        .unwrap();
        let preimages = mxx_dsl::parallel(total, |index| {
            Ok(instances.at(index.clone().div(per)).at(index.rem(per)).unwrap())
        })
        .unwrap();
        let graph = DslContext::new("dio2-refresh-preimage-publish")
            .transferred_output("preimages", preimages)
            .unwrap()
            .transferred_output("anchor", public)
            .unwrap()
            .build()
            .unwrap();
        let mut runtime = gpu_runtime(&parameters);
        let mut store = MemoryArtifactStore::default();
        let production = execute_artifacts(
            StageGraph::new(graph, runtime_inputs.clone(), BTreeMap::new()),
            &Default::default(),
            (),
            rand::random(),
            &mut runtime,
            &mut store,
            |_| Ok(()),
        )
        .unwrap();
        let context = DslContext::new("dio2-refresh-preimage-equation");
        let production_id = production.production().clone();
        let preimages = ring.preimage_family_artifact_input(
            production_id.clone(),
            "preimages",
            total,
            (rows, columns),
            num_bigint::BigInt::from(bound),
            ArtifactAvailability::Transferred,
        );
        let public = ring
            .family_artifact_input(
                production_id,
                "anchor",
                1usize,
                (2, rows),
                ArtifactAvailability::Transferred,
            )
            .at(0usize);
        let mut graph = context;
        for member in 0..total {
            let (key, preimage) = (key(member.into()), preimages.at(member));
            graph = graph
                .output(format!("residual-{member}"), public.clone().mul_small_rhs(preimage) - key)
                .unwrap();
        }
        graph = graph.output("zero", ring.zero((2, columns))).unwrap();
        let output = execute_graph(
            StageGraph::new(
                graph.build().unwrap(),
                runtime_inputs,
                BTreeMap::from([(production.production().clone(), production.manifest().clone())]),
            ),
            &Default::default(),
            &mut runtime,
            &mut store,
            |_| Ok(()),
        )
        .unwrap();
        let zero = <GpuRuntime as StageExecution<MemoryArtifactStore>>::download_matrix(
            &runtime,
            &output.outputs["zero"],
        )
        .unwrap();
        for member in 0..total {
            let residual = <GpuRuntime as StageExecution<MemoryArtifactStore>>::download_matrix(
                &runtime,
                &output.outputs[&format!("residual-{member}")],
            )
            .unwrap();
            assert_eq!(
                residual, zero,
                "wide preimage member {member} after artifact publication/import"
            );
        }
    }

    /// Two preprocessing instances published as flattened families, then selected in
    /// reverse order at runtime. Exercises the same root/data/material boundary as dio2.
    #[test]
    #[ignore = "requires a supported GPU"]
    #[sequential(dcrt_runtime)]
    fn test_gpu_rns_bgg_rooted_material_instances() {
        rooted_material_instances(false);
    }

    #[test]
    #[ignore = "requires a supported GPU"]
    #[sequential(dcrt_runtime)]
    fn test_gpu_rns_bgg_rooted_material_symbolic_secrets() {
        rooted_material_instances(true);
    }

    fn rooted_material_instances(symbolic: bool) {
        use crate::{
            api::{self, GraphEmission, StageArtifacts, StageExecution},
            program::{AttributeKnowledge, ExponentLutProgramBuilder, InputBinding, Operand},
            rns_bgg::{
                RhsPlaintexts, RnsBggParameters, RnsBggRoot, RnsEncryptBuild, RnsOnlineEvalBuild,
                RnsOutputUse, RnsPreprocessBuild,
            },
        };
        use mxx_backends::{
            RuntimeValue,
            poly::{Poly, dcrt::poly::DCRTPoly},
        };
        use mxx_dsl::{ArtifactAvailability, DslContext, Int, Leaf};
        use mxx_ir_core::{IntExpr, ParamEnv};
        use std::collections::BTreeMap;
        let toy = component_parameters();
        let pool = toy.pool().unwrap();
        let base = RnsBggParameters::new(vec![pool.clone(); toy.levels], 0, 1).unwrap();
        let ring = base.ring(0).unwrap();
        let root = RnsBggRoot::new(pool.clone(), rand::random());
        let width = toy.columns().unwrap();
        let mut builder = ExponentLutProgramBuilder::new();
        let input = builder.input(AttributeKnowledge::PrivatePayload).unwrap();
        let rhs = builder.rhs_family(2usize.into()).unwrap();
        let data = builder.data_family(1usize, Some(2)).unwrap();
        let product = builder
            .mul_private(
                Operand::Scalar(input),
                Operand::Selected { family: rhs, data, position: IntExpr::constant(0) },
            )
            .unwrap();
        let lut_data = builder.data_family(4usize, Some(2)).unwrap();
        let layout = ExpLayout { stride_log2: 0, width_log2: 2 };
        let lut = builder
            .register_lut(
                crate::program::LutTable::from_data(
                    4,
                    layout,
                    2,
                    lut_data,
                    0,
                    crate::program::LutOutputRepresentation::Exponent(layout),
                )
                .unwrap(),
            )
            .unwrap();
        let output = builder.lut(Operand::Scalar(product), lut).unwrap();
        let program = builder.finish(vec![Operand::Scalar(output)]).unwrap();
        let table_values = vec![1usize, 0, 1, 0, 0, 0, 1, 1];
        let tables = mxx_dsl::int_family_input("instance-tables", 8usize);
        let data_for = |member: Int| {
            BTreeMap::from([
                (
                    data,
                    (mxx_dsl::parallel(1usize, |_| Ok(member.clone())).unwrap(), Int::constant(0)),
                ),
                (
                    lut_data,
                    (
                        mxx_dsl::parallel(4usize, |entry| {
                            Ok(tables.at(member.clone().mul(4usize).add(entry)))
                        })
                        .unwrap(),
                        Int::constant(0),
                    ),
                ),
            ])
        };
        let tags = BTreeMap::from([(input, "private".to_owned())]);
        let context = rand::random();
        let hash = rand::random::<[u8; 32]>();
        let mut runtime = gpu_runtime(&toy);
        let mut store = MemoryArtifactStore::default();
        let mut payload = if symbolic {
            crate::rns_bgg::RnsBggPayloadSecret::from_row(
                &base,
                ring.uniform_interval((1, 1), -1, 1),
            )
            .unwrap()
        } else {
            RnsEncryptBuild::new(&base, context)
                .sample_payload_secret(&mut runtime, &mut store, |_| Ok(()))
                .unwrap()
        };
        let mut mask = if symbolic {
            crate::rns_bgg::RnsBggMaskSecret::from_row(&base, ring.uniform_interval((1, 1), 0, 1))
                .unwrap()
        } else {
            RnsEncryptBuild::new(&base, context)
                .sample_mask_secret(&mut runtime, &mut store, |_| Ok(()))
                .unwrap()
        };
        let mut descriptor = None;
        let mut names = Vec::new();
        let mut inputs = BTreeMap::new();
        let instances = mxx_dsl::parallel(2usize, |member| {
            let root = root.clone().with_domain(vec![member.clone()]);
            let chain = base
                .clone()
                .with_root(root.clone())
                .unwrap()
                .with_hash_domain(vec![member.clone()]);
            let mut build = RnsPreprocessBuild::new(&chain, context)
                .with_root_inputs(tags.clone())
                .with_output_use(RnsOutputUse::Gadget);
            build.bind_data_values(&program, data_for(member.clone())).unwrap();
            let plaintexts =
                mxx_dsl::parallel(2usize, |index| Ok(ring.identity(1).multiply_monomial(index)))?;
            build
                .bind_rhs_values(
                    &program,
                    &ParamEnv::default(),
                    BTreeMap::from([(
                        rhs,
                        InputBinding::Family(RhsPlaintexts::Values(plaintexts)),
                    )]),
                    Some(&payload),
                    &hash,
                )
                .unwrap();
            let keys = api::lower(&program, &mut build).unwrap();
            let input_key = root.input_key(root.hash_key_input(), "private", None).unwrap();
            let row = root
                .encode(
                    &input_key,
                    mask.row(),
                    payload.row().clone(),
                    (ring.zero((1, width)), ring.zero((1, width))),
                )
                .unwrap();
            let emission = build.emit(DslContext::new("material-instances"), keys).unwrap();
            descriptor = Some(emission.descriptor.1);
            inputs.extend(emission.runtime_inputs);
            let mut leaves = emission
                .graph
                .into_outputs()
                .into_iter()
                .filter(|(name, _, _)| {
                    name.starts_with("rhs/") || name.starts_with("lut-switching/")
                })
                .map(|(name, leaf, _)| (name, leaf))
                .collect::<Vec<_>>();
            leaves.push(("row.0".to_owned(), Leaf::of(row.0).unwrap()));
            leaves.push(("row.1".to_owned(), Leaf::of(row.1).unwrap()));
            let values: Vec<Leaf>;
            (names, values) = leaves.into_iter().unzip();
            Ok(values)
        })
        .unwrap();
        let mut graph = DslContext::new("publish-material-instances");
        if symbolic {
            graph = graph
                .transferred_output(
                    "payload-secret",
                    mxx_dsl::parallel(1usize, |_| Ok(payload.row().0.clone())).unwrap(),
                )
                .unwrap()
                .transferred_output(
                    "mask-secret",
                    mxx_dsl::parallel(1usize, |_| Ok(mask.row().0.clone())).unwrap(),
                )
                .unwrap();
        }
        for (position, name) in names.iter().enumerate() {
            let family = instances.field(|leaves| leaves[position].clone()).unwrap();
            let published = match family.at(0usize).wire_type() {
                mxx_ir_core::types::WireType::IndexedFamily { count, .. } => {
                    let count = count.clone();
                    Leaf::of(
                        mxx_dsl::parallel(IntExpr::constant(2) * count.clone(), |index| {
                            let per = Int::evaluate(count.clone());
                            Ok(family
                                .at(index.clone().div(per.clone()))
                                .at(index.rem(per))
                                .unwrap())
                        })
                        .unwrap(),
                    )
                    .unwrap()
                }
                _ => Leaf::of(family).unwrap(),
            };
            graph = graph.transferred_output(name, published).unwrap();
        }
        inputs.insert(
            "instance-tables".to_owned(),
            RuntimeValue::integer_values(table_values.iter().copied().map(Into::into).collect()),
        );
        payload.bind_runtime(&mut inputs);
        mask.bind_runtime(&mut inputs);
        let (graph, ()) = GraphEmission {
            graph,
            runtime_inputs: inputs,
            manifests: BTreeMap::new(),
            descriptor: (),
        }
        .build()
        .unwrap();
        let production = api::execute_artifacts(
            graph,
            &ParamEnv::default(),
            (),
            rand::random(),
            &mut runtime,
            &mut store,
            |_| Ok(()),
        )
        .unwrap();
        if symbolic {
            payload = crate::rns_bgg::RnsBggPayloadSecret::from_row(
                &base,
                ring.family_artifact_input(
                    production.production().clone(),
                    "payload-secret",
                    1usize,
                    (1, 1),
                    ArtifactAvailability::Transferred,
                )
                .at(0usize),
            )
            .unwrap();
            mask = crate::rns_bgg::RnsBggMaskSecret::from_row(
                &base,
                ring.family_artifact_input(
                    production.production().clone(),
                    "mask-secret",
                    1usize,
                    (1, 1),
                    ArtifactAvailability::Transferred,
                )
                .at(0usize),
            )
            .unwrap();
        }
        let material = StageArtifacts::new(
            production.production().clone(),
            production.manifest().clone(),
            descriptor.unwrap(),
            production.session().clone(),
        );
        let selections = mxx_dsl::int_family_input("selected-instances", 2usize);
        let mut inputs = BTreeMap::new();
        let results = mxx_dsl::parallel(2usize, |lane| {
            let member = selections.at(lane);
            let root = root.clone().with_domain(vec![member.clone()]);
            let chain =
                base.clone().with_root(root).unwrap().with_hash_domain(vec![member.clone()]);
            let mut build = RnsOnlineEvalBuild::new(&chain, context)
                .with_root_inputs(tags.clone())
                .with_output_use(RnsOutputUse::Gadget)
                .with_material_member(member.clone(), 2usize);
            build.bind_data_values(&program, data_for(member.clone())).unwrap();
            let selected = |name| {
                ring.family_artifact_input(
                    production.production().clone(),
                    name,
                    2usize,
                    (1, width),
                    ArtifactAvailability::Transferred,
                )
                .at(member.clone())
            };
            build
                .bind_rows(
                    &program,
                    &ParamEnv::default(),
                    &material,
                    BTreeMap::from([(
                        input,
                        InputBinding::Scalar((selected("row.0"), selected("row.1"))),
                    )]),
                    BTreeMap::new(),
                    &hash,
                )
                .unwrap();
            let root = chain.root().unwrap();
            let helpers = program
                .encryption_inputs()
                .helper_families(toy.ring_dimension as usize)
                .unwrap()
                .into_iter()
                .map(|(name, sigmas)| {
                    let count = sigmas.len();
                    let rows = mxx_dsl::parallel(count, |branch| {
                        let sigma = IntExpr::Select {
                            selector: Box::new(branch.expression()?),
                            branches: sigmas.iter().copied().map(IntExpr::constant).collect(),
                        };
                        let key = root.key(
                            root.hash_key_input(),
                            RnsBggRoot::helper_tag(Int::evaluate(sigma.clone())),
                        );
                        Ok(root
                            .encode(
                                &key,
                                mask.row(),
                                (mask.row().0.clone().ring_automorphism(sigma), ring.identity(1)),
                                (ring.zero((1, width)), ring.zero((1, width))),
                            )
                            .unwrap())
                    })
                    .unwrap();
                    (name, (rows, (0..count).map(IntExpr::constant).collect()))
                })
                .collect();
            build.bind_lut_helper_rows(helpers).unwrap();
            let mut outputs = api::lower(&program, &mut build).unwrap();
            let output = outputs.remove(0);
            let key = output.public_key().matrix();
            let factor = ring.identity(1).multiply_monomial(Int::constant(1).sub(member));
            let gadget = chain.form(2, crate::rns_bgg::RnsBggForm::State).unwrap();
            let first = mask.row().0.clone() * key.0.0.clone() + key.1.0.clone() -
                output.row().0.clone() -
                payload.row().0.clone() * factor.clone() * gadget.clone();
            let second = mask.row().0.clone() * key.0.1.clone() + key.1.1.clone() -
                output.row().1.clone() -
                factor * gadget;
            inputs.extend(build.runtime_inputs());
            Ok((first, second))
        })
        .unwrap();
        let mut graph = DslContext::new("read-material-instances");
        for lane in 0..2 {
            let row = results.at(lane);
            graph = graph
                .output(format!("{lane}-0"), row.0)
                .unwrap()
                .output(format!("{lane}-1"), row.1)
                .unwrap();
        }
        inputs.insert(
            "selected-instances".to_owned(),
            RuntimeValue::integer_values(vec![1.into(), 0.into()]),
        );
        payload.bind_runtime(&mut inputs);
        mask.bind_runtime(&mut inputs);
        inputs.insert(
            "instance-tables".to_owned(),
            RuntimeValue::integer_values(table_values.iter().copied().map(Into::into).collect()),
        );
        let (graph, ()) = GraphEmission {
            graph,
            runtime_inputs: inputs,
            manifests: BTreeMap::from([(
                production.production().clone(),
                production.manifest().clone(),
            )]),
            descriptor: (),
        }
        .build()
        .unwrap();
        let result =
            api::execute_graph(graph, &ParamEnv::default(), &mut runtime, &mut store, |_| Ok(()))
                .unwrap();
        for lane in 0..2 {
            for port in 0..2 {
                let name = format!("{lane}-{port}");
                let value = <GpuRuntime as StageExecution<MemoryArtifactStore>>::download_matrix(
                    &runtime,
                    &result.outputs[&name],
                )
                .unwrap();
                for column in 0..width {
                    assert_eq!(
                        value.entry(0, column),
                        DCRTPoly::const_zero(&pool),
                        "instance {}, port {port}, column {column}",
                        1 - lane
                    );
                }
            }
        }
    }
}

/// Column-local decomposition must preserve dense CRT arithmetic across a
/// modulus rebase, including every output column and multiple acted rows.
#[test]
#[ignore = "requires a supported GPU"]
#[sequential(dcrt_runtime)]
fn test_gpu_rns_bgg_column_decomposition_matches_dense_action() {
    use super::{compact_decompose_columns, multiply_rows_by_columns};
    use mxx_backends::{GpuRuntime, MemoryArtifactStore, RuntimeValue};
    use mxx_dsl::{DslContext, Mat};
    use mxx_ir_core::{ParamEnv, node::ConcatAxis};
    use std::collections::BTreeMap;
    let read = |name, default| std::env::var(name).map_or(default, |v| v.parse().unwrap());
    let pool = DCRTPolyParams::new(read("MXX_COLUMN_ACTION_TEST_N", 16), 2, 17, 4, None, None);
    let reduced = pool.select_modulus(&BigUint::from(pool.to_crt().0[0])).unwrap();
    let parameters = RnsBggParameters::new(vec![pool.clone(), reduced], 0, 1).unwrap();
    let ring = parameters.ring(0).unwrap();
    let width = read("MXX_COLUMN_ACTION_TEST_COLUMNS", 3) as usize;
    let hash = ring.bytes_input("hash", 32);
    let rows = (0..2)
        .map(|row| {
            let entry = |side| {
                ring.hash_matrix(
                    hash.clone(),
                    format!("lhs-{row}-{side}").into_bytes(),
                    (1, pool.modulus_digits()),
                )
            };
            (entry(0), entry(1))
        })
        .collect::<Vec<_>>();
    let inputs = BTreeMap::from([(
        "hash".to_owned(),
        RuntimeValue::Bytes(rand::random::<[u8; 32]>().as_slice().into()),
    )]);
    let mut runtime = GpuRuntime::new(mxx_backends::backend::poly_gpu::gpu_backend_on(
        parameters.levels().iter().map(|p| gpu_parameters(p, 0)),
        mxx_backends::poly::dcrt::gpu::detected_gpu_device_ids(),
    ))
    .unwrap();
    for source_level in [0, 1] {
        let source_ring = parameters.ring(source_level).unwrap();
        let entry = |r, c| {
            source_ring.hash_matrix(hash.clone(), format!("rhs-{r}-{c}").into_bytes(), (1, width))
        };
        let matrix = ((entry(0, 0), entry(0, 1)), (entry(1, 0), entry(1, 1)));
        let source = parameters.level(source_level).unwrap();
        let column = |top: Mat, bottom: Mat| {
            Mat::concat(ConcatAxis::Rows, vec![top, bottom])
                .decompose(1u64 << source.base_bits(), source.modulus_digits())
                .centered_rebase(&ring)
        };
        let dense = (
            column(matrix.0.0.clone(), matrix.1.0.clone()),
            column(matrix.0.1.clone(), matrix.1.1.clone()),
        );
        // Rows in the evaluation ring use the source gadget's digit width.
        let rows = rows
            .iter()
            .map(|(left, right)| {
                (
                    left.clone().slice(
                        None,
                        Some(mxx_ir_core::node::IndexRange {
                            start: 0usize.into(),
                            end: source.modulus_digits().into(),
                        }),
                    ),
                    right.clone().slice(
                        None,
                        Some(mxx_ir_core::node::IndexRange {
                            start: 0usize.into(),
                            end: source.modulus_digits().into(),
                        }),
                    ),
                )
            })
            .collect::<Vec<_>>();
        let expected = rows
            .iter()
            .map(|(left, right)| {
                let lhs = Mat::concat(ConcatAxis::Columns, vec![left.clone(), right.clone()]);
                (lhs.clone().mul_small_rhs(dense.0.clone()), lhs.mul_small_rhs(dense.1.clone()))
            })
            .collect::<Vec<_>>();
        let actual = multiply_rows_by_columns(
            rows,
            compact_decompose_columns(&parameters, 0, source_level, matrix).unwrap(),
        );
        let build = |rows: Vec<super::RnsBggRow>| {
            let mut graph = DslContext::new("column-action");
            for (i, (left, right)) in rows.into_iter().enumerate() {
                graph = graph
                    .output(format!("{i}-left"), left)
                    .unwrap()
                    .output(format!("{i}-right"), right)
                    .unwrap();
            }
            graph.build().unwrap().validate(&ParamEnv::default()).unwrap()
        };
        let expected = mxx_backends::executor::execute(
            &build(expected),
            &mut mxx_backends::backend::poly::cpu_backend(parameters.levels().to_vec()),
            inputs.clone(),
            &mut MemoryArtifactStore::default(),
            mxx_backends::transcript::SamplingMode::Fresh,
            Default::default(),
        )
        .unwrap();
        let mut plan = runtime.plan(build(actual), &inputs).unwrap();
        let result = runtime.execute(&mut plan, inputs.clone()).unwrap();
        for (name, value) in expected.outputs {
            let RuntimeValue::Matrix(value) = value else { panic!("matrix") };
            let actual = runtime.download_matrix_output(&result.output(&name).unwrap()).unwrap();
            assert_eq!(
                &actual,
                value.as_cpu_full().unwrap(),
                "source level {source_level}, {name}"
            );
        }
    }
}
