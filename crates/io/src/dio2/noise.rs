//! The simulated noise of every decoder of an evaluation (spec §6.7, §8) and the parameter check
//! it gives.
//!
//! Every step input is a set of rows whose error is CBD(1): the obfuscator's initial input and the
//! anchor hint sample `u - u'` for uniform bits, and every refreshed row carries exactly the
//! refresh's CBD(1) fresh noise. One simulation of a step's Program on inputs of that error
//! therefore bounds the decoders of every step, and the decoders keep the invariant when they
//! decode exactly.
//!
//! Deferred Program lowering changes residency, not these arithmetic bounds: a CBD block is
//! re-targeted independently and multiplied by the same one-column action `z`; placing it in
//! its destination column adds no overlapping error terms. Smudge digits still sum in each
//! column with unknown covariance. Recomputing a lazy PRF member preserves its sampled RHS
//! artifact and hash domain, so it does not create an independent noise sample.
//!
//! The label hash is part of every refreshing step's Program, so the simulation bounds it
//! directly: its label and chain families are simulated once over every member, and a
//! representative output of each (member 0, whose bound is the family's envelope) gives the
//! error of every label and chain target. Their event counts are the trace's own.
//!
//! Part `(t, j)` of a refreshing step decodes, for every prime `q` of `Q_0`, at the decoding level
//! `L` (modulus `Q = Q_0`, `m` digits, `Q_q = Q / q`),
//!
//! `d = [g | omega] X - c_j Y + f Z + u`, unmasked by `b K_pre`,
//!
//! and its rounding returns `y_j mod q` when the error and the smudge stay below `Q_q / 2`. Every
//! evaluated row is the `Gamma` of a lowered Program output to its form at `L`
//! ([`RnsBggParameters::retarget_noise`]). Term by term:
//!
//! - `[g | omega] X`: `X = G^-1(Q_q A'_j)` has `2m` rows of polynomial digits of at most `B/2`, so
//!   `m n B/2` per block times the error of `g` and of `omega`;
//! - `c_j Y`: `Y` has the `m'` digits of level `L + 1` (`m' B'/2` in `l1`), times the target's
//!   error: the private, state or helper encoding's, the mask's for `ONEPUB`, and for a label or
//!   chain bit the scaled public product `[P_0 | P_1] G^-1(2^-k K_j) + 2^-k alpha c_j` of the hash
//!   output with the mask (`2 m n B/2` times the output's error plus the mask's, since `2^-k alpha`
//!   is a signed monomial);
//! - `f Z`: the exact `l1` of `G^-1(Q_q)` times the CBD row's error;
//! - `u`: the sum of weight-one smudge digit rows' errors after re-targeting digit `r` to `P^r 2^-1
//!   mod Q`; the gains are gadget-inverse norms, not multiplication by `P^r`;
//! - `e_b K_pre`: `n 2 (w_0 + 2)` products of CBD(1) hint errors and preimage coefficients.
//!
//! The output decoder of the last step decodes `Q_q z + u` for the first prime `q`, with spacing
//! `Q_q`.
//!
//! Under the average-case model the digits of `X` and of `G^-1(K_j)` are uniform (decompositions
//! of hashed matrices), the constant actions scale coherently, the hint term is an independent
//! sample, and the evaluated terms are added with unknown covariance. One tail multiplier covers
//! every decoded coefficient of an evaluation.

use super::{
    Dio2Error, Dio2Parameters, StreamingFunction, anchor_columns, preimage_bound,
    step::{RootObject, build_step, helper_requirements, refresh_parts},
};
use mxx_backends::poly::PolyParams;
use mxx_exponent_lut::{
    decoder::simulation::AverageCaseConfig,
    noise_utils::{NoiseCorrelation, NoiseDependencyNode, NoiseMoments, NonnegativeRational},
    program::{InputBinding, Operand, OutputId},
    refresh::OutputDeclaration,
    rns_bgg::{
        RefreshSigmaNoise, RnsBggDerivedWorkload, RnsBggError, RnsBggForm, RnsBggNoiseBindings,
        RnsBggNoiseRhs, RnsBggNoiseTrace, RnsBggNoiseValue, RnsBggParameters, RnsBggRefreshNoise,
    },
};
use num_bigint::{BigInt, BigUint};
use num_traits::{One, Zero};
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

/// The average-case model of an evaluation of `function`: failure probability `2^-failure_exponent`
/// for all of its decoded coefficients together.
pub fn average_model(failure_exponent: u32) -> AverageCaseConfig {
    AverageCaseConfig { failure_exponent, allow_average_acceptance: true, ..Default::default() }
}

/// The decoded coefficients of one evaluation of `function`: `2 |targets| |P| w_0 n` per
/// refreshing step, and the output decoder's `n`.
pub fn decoded_coefficients(
    function: &StreamingFunction,
    parameters: &Dio2Parameters,
    declaration: &OutputDeclaration,
) -> BigUint {
    let n = BigUint::from(parameters.ring_dimension);
    let refreshing = function.stream_length().saturating_sub(1);
    let smudge = declaration.smudge();
    BigUint::from(refreshing) *
        BigUint::from(smudge.decoders()) *
        BigUint::from(smudge.columns()) *
        &n +
        n
}

/// A class of refresh targets whose decoders share one noise bound.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum NoiseTarget {
    Private,
    /// `ONEPUB`, whose target is the mask.
    One,
    State,
    /// Every label of the label hash.
    Label,
    /// Every chain bit of the label hash.
    Chain,
    /// The helper of automorphism `sigma`.
    Helper(usize),
    /// An anchor block, which carries no encoded target error.
    Anchor(usize),
}

/// Analysis iterates the same role order as the production refresh, one class for all labels
/// and one for all chain bits.
fn noise_targets(
    parameters: &Dio2Parameters,
    helpers: &[usize],
) -> Result<Vec<NoiseTarget>, Dio2Error> {
    let columns = parameters.columns()?;
    Ok([NoiseTarget::Private, NoiseTarget::One, NoiseTarget::State, NoiseTarget::Label]
        .into_iter()
        .chain(std::iter::once(NoiseTarget::Chain))
        .chain(helpers.iter().copied().map(NoiseTarget::Helper))
        .chain((0..anchor_columns(columns).div_ceil(2 * columns)).map(NoiseTarget::Anchor))
        .collect())
}

/// Whether every decoder of every evaluation of `function` on `parameters` decodes exactly and
/// hides its noise by `statistical_bits` (`2 (u + F) < spacing` and `2 u > F 2^bits` for the
/// smudge bound `u = P^d / 2` and the accepted error `F`), under the average-case model
/// `average` when given (else worst case).
pub fn noise_accepted(
    parameters: &Dio2Parameters,
    function: &StreamingFunction,
    statistical_bits: usize,
    average: Option<&AverageCaseConfig>,
) -> Result<bool, Dio2Error> {
    Ok(simulate_noise(parameters, function, average)?
        .iter()
        .all(|noise| noise.fits() && noise.hides(statistical_bits)))
}

/// Decoder-noise envelopes for every step/chunk, using one maximal-leaf label
/// representative and one smudge digit in the analysis Program. All actual digit
/// weights, sampler multiplicities and decoded/evaluation event counts are retained.
/// Returned entries represent target classes, not an enumeration of all ciphertexts.
/// This changes only analysis; production and claim graphs retain every target.
pub fn simulate_noise(
    parameters: &Dio2Parameters,
    function: &StreamingFunction,
    average: Option<&AverageCaseConfig>,
) -> Result<Vec<RnsBggRefreshNoise>, Dio2Error> {
    parameters.validate()?;
    let helpers = helper_requirements(parameters, function)?;
    let (_, declaration, _) = build_step(
        parameters,
        function,
        &helpers,
        refresh_parts(parameters, &helpers)?,
        Some(&vec![false; function.eval_chunk_bits]),
    )?;
    let z_squared = average
        .map(|config| {
            config
                .z_squared_for_events(&decoded_coefficients(function, parameters, &declaration))
                .map_err(|_| Dio2Error::Parameters("invalid average-case event count"))
        })
        .transpose()?;
    let chunks = 1usize << function.eval_chunk_bits;
    let jobs = (0..function.stream_length())
        .flat_map(|step| (0..chunks).map(move |chunk| (step, chunk)))
        .collect::<Vec<_>>();
    let chain_parameters = parameters.chain(&parameters.root([0; 32])?)?;
    let noise = jobs
        .into_par_iter()
        .map(|(step, chunk)| {
            let x =
                (0..function.eval_chunk_bits).map(|bit| chunk >> bit & 1 == 1).collect::<Vec<_>>();
            StepNoise {
                parameters,
                chain_parameters: &chain_parameters,
                helpers: &helpers,
                average,
                z_squared: z_squared.as_ref(),
            }
            .simulate(function, step, &x)
        })
        .collect::<Result<Vec<_>, Dio2Error>>()?;
    Ok(noise.into_iter().flatten().collect())
}

/// The simulation of one step's Program.
struct StepNoise<'a> {
    parameters: &'a Dio2Parameters,
    chain_parameters: &'a RnsBggParameters,
    helpers: &'a [usize],
    average: Option<&'a AverageCaseConfig>,
    z_squared: Option<&'a NonnegativeRational>,
}

/// An encoding's error at the decoding level.
type Term = RefreshSigmaNoise;

impl StepNoise<'_> {
    /// The noise of every decoder of step `step` on chunk `x`.
    fn simulate(
        &self,
        function: &StreamingFunction,
        step: usize,
        x: &[bool],
    ) -> Result<Vec<RnsBggRefreshNoise>, Dio2Error> {
        let last = step + 1 == function.stream_length();
        let blocks = if last { 0 } else { refresh_parts(self.parameters, self.helpers)? };
        let program = build_step(self.parameters, function, self.helpers, blocks, Some(x))?;
        let outputs = self.lower(&program)?;
        let workload = RnsBggDerivedWorkload::from_program(&program.0)?;
        let level = self.parameters.decoding_level();
        let level_parameters = self.chain_parameters.level(level)?;
        let modulus: BigUint = level_parameters.modulus().as_ref().clone();
        // `Gamma` of output `output` to the form of integer entries `weights` at `L`.
        let retarget = |output: OutputId, weights: &[BigUint]| -> Result<Term, Dio2Error> {
            let value = &outputs[output.index()];
            Ok(self.chain_parameters.retarget_noise(
                workload.output_carrier(&program.0, output)?,
                (level, weights),
                &RefreshSigmaNoise {
                    error: value.bound.error.clone(),
                    moments: value.moments.clone(),
                },
            )?)
        };
        let state = self.chain_parameters.form_weights(level, RnsBggForm::State)?;
        let public = self.chain_parameters.form_weights(level, RnsBggForm::Public)?;
        let smudge = sum(
            &mxx_exponent_lut::rns_bgg::smudge_weights(
                self.parameters.prf.output_modulus,
                self.parameters.smudge_digits,
                &modulus,
            )
            .into_iter()
            .map(|weight| retarget(program.1.smudge().output(), &[weight]))
            .collect::<Result<Vec<_>, _>>()?,
            NoiseCorrelation::Unknown,
        );
        let identity = |target: usize, component: usize, prime: usize| {
            let mut digest = Sha256::new();
            digest.update(b"mxx-io/dio2/decoder/v1");
            for value in [
                step,
                x.iter().fold(0, |acc, bit| 2 * acc + usize::from(*bit)),
                target,
                component,
                prime,
            ] {
                digest.update((value as u64).to_le_bytes());
            }
            <[u8; 32]>::from(digest.finalize())
        };
        if last {
            let cofactor = &modulus / self.parameters.primes[0];
            let terms =
                [retarget(RootObject::State.output(&program.0)?, &[cofactor.clone()])?, smudge];
            return Ok(vec![self.decoder(identity(0, 0, 0), &terms, cofactor)?]);
        }
        let missing = || Dio2Error::Parameters("a refreshing step has every refresh output");
        let g = retarget(program.1.refresh().ok_or_else(missing)?.fresh_secret_output(), &public)?;
        let omega = retarget(program.1.refresh().ok_or_else(missing)?.one_output(), &public)?;
        // `Gamma` of a public row at `L` to the state form at `L`.
        let to_state = |term: &Term| -> Result<Term, Dio2Error> {
            Ok(self.chain_parameters.retarget_noise(
                (level, RnsBggForm::Public),
                (level, &state),
                term,
            )?)
        };
        let mask = [to_state(&g)?, to_state(&omega)?];
        let n = BigUint::from(level_parameters.ring_dimension());
        let block = BigUint::from(level_parameters.modulus_digits()) * &n;
        let digit_variance = self.digit_variance(level)?;
        let next = self.chain_parameters.level(level + 1)?;
        let target_l1 =
            BigUint::from(next.modulus_digits()) * (BigUint::one() << (next.base_bits() - 1));
        let half_base = BigUint::one() << (level_parameters.base_bits() - 1);
        let one = |term: &Term| {
            scaled(term, &(&block * &half_base), |moments| {
                moments.uniform_digit_action(&block, &digit_variance)
            })
        };
        let targets = noise_targets(self.parameters, self.helpers)?;
        let mut noises = Vec::with_capacity(2 * targets.len() * self.parameters.primes.len());
        for (index, target) in targets.iter().enumerate() {
            for component in 0..2 {
                let target_error = match *target {
                    NoiseTarget::Private => {
                        retarget(RootObject::Private.output(&program.0)?, &state)?
                    }
                    NoiseTarget::State => retarget(RootObject::State.output(&program.0)?, &state)?,
                    NoiseTarget::One => mask[component].clone(),
                    NoiseTarget::Helper(1) if component == 0 => mask[0].clone(),
                    NoiseTarget::Helper(k) if component == 0 => to_state(&retarget(
                        *program
                            .1
                            .refresh()
                            .ok_or_else(missing)?
                            .automorphed()
                            .get(&k)
                            .ok_or_else(missing)?,
                        &public,
                    )?)?,
                    NoiseTarget::Helper(_) => mask[1].clone(),
                    NoiseTarget::Label | NoiseTarget::Chain => {
                        // The representative hash output, fed to the PRF input (labels) or to
                        // the hash input (chain bits) of the next step.
                        let role = match *target {
                            NoiseTarget::Label => RootObject::Public,
                            _ => RootObject::Chain,
                        };
                        let output = role.output(&program.0)?;
                        let hash = retarget(output, &public)?;
                        let digits = &block * 2u8;
                        sum(
                            &[
                                scaled(&hash, &(&digits * &half_base), |moments| {
                                    moments.uniform_digit_action(&digits, &digit_variance)
                                }),
                                mask[component].clone(),
                            ],
                            NoiseCorrelation::Unknown,
                        )
                    }
                    NoiseTarget::Anchor(_) => zero(),
                };
                let target_term =
                    scaled(&target_error, &target_l1, |moments| moments.scaled(&target_l1));
                let fresh =
                    retarget(program.1.refresh().ok_or_else(missing)?.fresh_output(), &public)?;
                for (prime, q) in self.parameters.primes.iter().enumerate() {
                    let cofactor = &modulus / *q;
                    let (z_l1, _) = self.chain_parameters.gadget_inverse_norms(level, &cofactor)?;
                    let terms = [
                        one(&g),
                        one(&omega),
                        target_term.clone(),
                        scaled(&fresh, &z_l1, |moments| moments.scaled(&z_l1)),
                        smudge.clone(),
                    ];
                    noises.push(self.decoder(
                        identity(index, component, prime),
                        &terms,
                        cofactor,
                    )?);
                }
            }
        }
        Ok(noises)
    }

    /// The decoder whose evaluated terms are `terms`, with the hint term added, at spacing
    /// `spacing`.
    fn decoder(
        &self,
        refresh: [u8; 32],
        terms: &[Term],
        spacing: BigUint,
    ) -> Result<RnsBggRefreshNoise, Dio2Error> {
        let n = BigUint::from(self.parameters.ring_dimension);
        let hint_terms = n * BigUint::from(anchor_columns(self.parameters.columns()?));
        let preimage = preimage_bound(self.parameters)?;
        let hint = RefreshSigmaNoise {
            error: &hint_terms * &preimage,
            moments: Some(zero_mean(
                NonnegativeRational::new(&hint_terms * preimage.pow(2u32), BigUint::from(2u8))
                    .expect("positive denominator"),
            )),
        };
        let evaluated = sum(terms, NoiseCorrelation::Unknown);
        let total = sum(&[evaluated, hint], NoiseCorrelation::Independent);
        let profile = self.parameters.profile()?;
        let smudge = BigUint::from(profile.p()).pow(self.parameters.smudge_digits as u32) / 2u8;
        let average_errors = match (self.z_squared, self.average) {
            (Some(z_squared), Some(_)) => Some(vec![
                total
                    .moments
                    .as_ref()
                    .ok_or(Dio2Error::Parameters("average-case moments are missing"))?
                    .tail_bound(z_squared),
            ]),
            _ => None,
        };
        Ok(RnsBggRefreshNoise {
            refresh,
            errors: vec![total.error],
            average_errors,
            spacings: vec![spacing],
            smudge,
            fresh: BigUint::one(),
        })
    }

    /// The variance of a uniform balanced digit of the gadget base at `level`.
    fn digit_variance(&self, level: usize) -> Result<NonnegativeRational, Dio2Error> {
        let base = BigUint::one() << self.chain_parameters.level(level)?.base_bits();
        Ok(NonnegativeRational::new(&base * &base + 2u8, BigUint::from(12u8))
            .expect("positive denominator"))
    }

    /// Trace every output of `program` on step inputs of CBD(1) error: one
    /// sample per root object (the inputs reading one root object share its error), and every
    /// family member its own sample. The caller audits the full evaluation event budget.
    fn trace(&self, program: &super::step::StepProgram) -> Result<RnsBggNoiseTrace, Dio2Error> {
        let one = [BigInt::one()];
        let inputs = program
            .0
            .inputs()
            .iter()
            .map(|(_, declaration)| {
                let tag = declaration
                    .name()
                    .ok_or(Dio2Error::Parameters("every Program input reads a root object"))?;
                let value = RnsBggNoiseValue::sampled_cbd(1, tag.as_bytes(), &one);
                Ok(match declaration.shape() {
                    InputBinding::Scalar(()) => value,
                    InputBinding::Family(_) => value.independent_family_members(),
                })
            })
            .collect::<Result<Vec<_>, Dio2Error>>()?;
        let rhs =
            vec![
                RnsBggNoiseRhs { payload_l1: BigUint::one(), payload_l2_squared: BigUint::one() };
                program.0.rhs_inputs().len()
            ];
        let selectors = std::iter::once(program.1.smudge().prf())
            .chain(
                program
                    .1
                    .refresh()
                    .into_iter()
                    .flat_map(|refresh| [refresh.fresh_secret().prf(), refresh.fresh().prf()]),
            )
            .flat_map(|prf| prf.selector_families())
            .collect::<Vec<_>>();
        let bindings = RnsBggNoiseBindings::from_inputs(&program.0, &inputs, &rhs)?
            .with_selector_families(&selectors)?;
        Ok(self.chain_parameters.audit_evaluation(&program.0, &bindings, None)?.0)
    }

    /// Lower and audit once, using the full evaluation event budget even when label products
    /// are represented by only their maximal-noise member.
    fn lower(
        &self,
        program: &super::step::StepProgram,
    ) -> Result<Vec<RnsBggNoiseValue>, Dio2Error> {
        let trace = self.trace(program)?;
        if let Some(config) = self.average.filter(|config| config.allow_average_acceptance) {
            let events = self.evaluation_events(program, &trace)?;
            let correction = config
                .tail_correction_bits
                .checked_mul(2)
                .ok_or(Dio2Error::Parameters("invalid average-case tail correction"))?;
            let z_squared = config
                .z_squared_for_events(&events)
                .map_err(|_| Dio2Error::Parameters("invalid average-case event count"))?
                .scaled(&(BigUint::one() << correction));
            let workload = RnsBggDerivedWorkload::from_program(&program.0)?;
            for (wire, value) in &trace.wires {
                let moments = value
                    .moments
                    .as_ref()
                    .ok_or(Dio2Error::Parameters("average-case input moment model is missing"))?;
                let level = workload.level(*wire)?;
                let limit = NonnegativeRational::new(
                    self.chain_parameters.level(level)?.modulus().as_ref().clone(),
                    BigUint::from(4u8),
                )
                .expect("positive denominator");
                if !moments.fits(&limit, &z_squared) {
                    return Err(RnsBggError::Budget("evaluation noise").into());
                }
            }
        }
        if trace.outputs.len() != program.0.outputs().len() ||
            program.0.outputs().iter().any(|output| matches!(output, Operand::Selected { .. }))
        {
            return Err(Dio2Error::Parameters("a step outputs fixed wires"));
        }
        Ok(trace.outputs)
    }

    /// The scalar-digit event budget of the full protocol, not just its representatives.
    /// Root, CBD and label-hash family multiplicities are already full in the trace. This
    /// restores the same evaluation-audit tail multiplier as
    /// `RnsBggParameters::audit_evaluation` on the uncompressed Program.
    /// For representative smudge digits, multiply the builder-identified operation events of
    /// the PRF and digit row by `d`, but not shared input bindings or PRF row reductions. The
    /// existing audit records a PRF row reduction's fixed row-width count, independent of its
    /// outer member count; all other PRF operations and all placed-row operations scale with
    /// `d`. Packing the full digit rows into one column-sum node must not shrink this
    /// budget: restore its `d` logical reductions explicitly. No other operations
    /// depend on the smudge row.
    fn evaluation_events(
        &self,
        program: &super::step::StepProgram,
        trace: &RnsBggNoiseTrace,
    ) -> Result<BigUint, Dio2Error> {
        let mut events = trace.node_event_counts.values().sum::<BigUint>();
        if self.parameters.smudge_digits > 1 {
            let mut visited = BTreeSet::new();
            for (wire, node) in &trace.dependencies.wires {
                if !program.1.smudge().event_ranges().iter().any(|range| range.contains(wire)) ||
                    !visited.insert(node.0) ||
                    matches!(trace.dependencies.nodes[node.0], NoiseDependencyNode::Binding(_))
                {
                    continue;
                }
                if program.1.smudge().event_ranges()[0].contains(wire) &&
                    matches!(
                        trace.dependencies.nodes[node.0],
                        NoiseDependencyNode::Reduction { .. }
                    )
                {
                    continue;
                }
                if let Some(count) = trace.node_event_counts.get(&node.0) {
                    events += count * BigUint::from(self.parameters.smudge_digits - 1);
                }
            }
        }
        Ok(events.max(BigUint::one()))
    }
}

/// Zero-mean moments of variance `variance`.
fn zero_mean(variance: NonnegativeRational) -> NoiseMoments {
    NoiseMoments {
        mean_numerator: BigInt::zero(),
        mean_denominator: BigUint::one(),
        mean_radius: NonnegativeRational::zero(),
        variance,
    }
}

/// A zero error.
fn zero() -> Term {
    RefreshSigmaNoise {
        error: BigUint::zero(),
        moments: Some(zero_mean(NonnegativeRational::zero())),
    }
}

/// `term` under an action of worst-case gain `gain` and moment map `moments`.
fn scaled(term: &Term, gain: &BigUint, moments: impl Fn(&NoiseMoments) -> NoiseMoments) -> Term {
    RefreshSigmaNoise { error: &term.error * gain, moments: term.moments.as_ref().map(moments) }
}

/// The sum of `terms` under `correlation`; its moments when every term has them.
fn sum(terms: &[Term], correlation: NoiseCorrelation) -> Term {
    let error = terms.iter().map(|term| &term.error).sum();
    let moments = terms.iter().try_fold(None::<NoiseMoments>, |total, term| {
        let moments = term.moments.as_ref()?;
        Some(Some(match total {
            None => moments.clone(),
            Some(total) => total.add_with_covariance(moments, correlation),
        }))
    });
    RefreshSigmaNoise { error, moments: moments.flatten() }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::dio2::test_support::toy;

    /// Analysis retains production decoder counts despite representing label errors once.
    /// This checks the protocol's count directly rather than comparing two analysis modes.
    #[test]
    fn representative_targets_preserve_protocol_counts() {
        for (label_rows, digits, encoding_sigma) in [(1, 1, 0), (2, 3, 4), (1, 60, 4)] {
            let (mut parameters, function) = toy();
            parameters.smudge_digits = digits;
            parameters.prf.lwr_dimension = label_rows;
            parameters.encoding_error_sigma = encoding_sigma.into();
            let helpers = helper_requirements(&parameters, &function).unwrap();
            let parts = refresh_parts(&parameters, &helpers).unwrap();
            let x = vec![false; function.eval_chunk_bits];
            let production = build_step(&parameters, &function, &helpers, parts, None).unwrap().1;
            let analysis = build_step(&parameters, &function, &helpers, parts, Some(&x)).unwrap().1;
            assert_eq!(analysis.refresh().unwrap().parts(), production.refresh().unwrap().parts());
            assert_eq!(
                analysis.refresh().unwrap().columns(),
                production.refresh().unwrap().columns()
            );
            assert_eq!(analysis.smudge().decoders(), production.smudge().decoders());
            let n = BigUint::from(parameters.ring_dimension);
            let expected = BigUint::from(function.stream_length() - 1) *
                BigUint::from(parts) *
                BigUint::from(parameters.primes.len()) *
                BigUint::from(parameters.columns().unwrap()) *
                &n +
                &n;
            assert_eq!(decoded_coefficients(&function, &parameters, &analysis), expected);
            assert_eq!(decoded_coefficients(&function, &parameters, &production), expected);
            assert_eq!(
                noise_targets(&parameters, &helpers)
                    .unwrap()
                    .iter()
                    .filter(|target| matches!(target, NoiseTarget::Label | NoiseTarget::Chain))
                    .count(),
                2
            );
            let chain_parameters =
                parameters.chain(&parameters.root(rand::random()).unwrap()).unwrap();
            for step in 0..function.stream_length() {
                for chunk in 0..1usize << function.eval_chunk_bits {
                    let x = (0..function.eval_chunk_bits)
                        .map(|bit| chunk >> bit & 1 == 1)
                        .collect::<Vec<_>>();
                    let blocks = if step + 1 == function.stream_length() { 0 } else { parts };
                    let program =
                        build_step(&parameters, &function, &helpers, blocks, Some(&x)).unwrap();
                    let simulation = StepNoise {
                        parameters: &parameters,
                        chain_parameters: &chain_parameters,
                        helpers: &helpers,
                        average: None,
                        z_squared: None,
                    };
                    let trace = simulation.trace(&program).unwrap();
                    let raw = trace.node_event_counts.values().sum::<BigUint>();
                    let corrected = simulation.evaluation_events(&program, &trace).unwrap();
                    assert!(corrected >= raw);
                    if digits > 1 {
                        assert!(corrected > raw, "omitted digit events must be restored");
                    }
                }
            }
        }
    }

    /// The toy parameters decode exactly in the worst case and under the average-case model.
    #[test]
    fn toy_parameters_decode_exactly() {
        let (parameters, function) = toy();
        let worst = simulate_noise(&parameters, &function, None).unwrap();
        let average = simulate_noise(&parameters, &function, Some(&average_model(40))).unwrap();
        let log = |noises: &[RnsBggRefreshNoise]| {
            noises
                .iter()
                .map(|noise| {
                    (
                        noise.accepted_errors()[0].bits(),
                        noise.spacings[0].bits(),
                        noise.smudge.bits(),
                    )
                })
                .max()
                .unwrap()
        };
        eprintln!("worst (error, spacing, smudge) bits: {:?}", log(&worst));
        eprintln!("average (error, spacing, smudge) bits: {:?}", log(&average));
        assert!(worst.iter().chain(&average).all(RnsBggRefreshNoise::fits));
    }

    /// Smudge ranges beyond i64 payload bounds use scalar re-targeting in both decoder kinds.
    #[test]
    fn large_smudge_digit_counts_simulate() {
        let (mut parameters, function) = toy();
        parameters.smudge_digits = std::env::var("MXX_IO_DIO2_TEST_SMUDGE_DIGITS")
            .map_or(60, |value| value.parse().unwrap());
        let worst = simulate_noise(&parameters, &function, None).unwrap();
        let average = simulate_noise(&parameters, &function, Some(&average_model(40))).unwrap();
        assert!(!worst.is_empty());
        assert_eq!(worst.len(), average.len());
        let smudge =
            BigUint::from(parameters.prf.output_modulus).pow(parameters.smudge_digits as u32) / 2u8;
        assert!(worst.iter().chain(&average).all(|noise| noise.smudge == smudge));
    }
}

#[cfg(test)]
mod search_test {
    use crate::dio2::{
        Dio2Error, Dio2Parameters, StreamingFunction,
        noise::{average_model, simulate_noise},
        step::{build_step, helper_requirements, refresh_parts},
    };
    use bigdecimal::BigDecimal;
    use mxx_backends::{
        lattice_estimator::{binary_secret_cbd_security_bits, lattice_security_bits},
        openfhe_guard::gen_modulus_and_warmup,
    };
    use mxx_exponent_lut::{
        ExpLayout,
        program::{AttributeKnowledge, Operand},
        refresh::PrfSettings,
        rns_bgg::RnsBggDerivedWorkload,
    };
    use num_bigint::BigUint;
    use std::str::FromStr;

    fn setting(name: &str, default: &str) -> String {
        std::env::var(format!("MXX_IO_DIO2_SEARCH_{name}")).unwrap_or_else(|_| default.to_owned())
    }

    fn list(name: &str, default: &str) -> Vec<usize> {
        setting(name, default).split(',').map(|value| value.trim().parse().unwrap()).collect()
    }

    fn number(name: &str, default: usize) -> usize {
        setting(name, &default.to_string()).parse().unwrap()
    }

    /// The smallest positive `d` with `P^d > F 2^bits`, checked with exact integers rather
    /// than adding an unnecessary digit when the error-bit count is a multiple of `log2 P`.
    fn smudge_digits(error: &BigUint, bits: usize, modulus: usize) -> usize {
        let target = error << bits;
        let base = BigUint::from(modulus);
        let mut digits = ((target.bits() as f64 / (modulus as f64).log2()).ceil() as usize).max(1);
        while base.pow(digits as u32) <= target {
            digits += 1;
        }
        while digits > 1 && base.pow((digits - 1) as u32) > target {
            digits -= 1;
        }
        digits
    }

    #[test]
    fn smudge_digits_use_the_exact_strict_hiding_threshold() {
        let power = BigUint::from(32u8).pow(4);
        assert_eq!(smudge_digits(&(&power - 1u8), 0, 32), 4);
        assert_eq!(smudge_digits(&power, 0, 32), 5);
        assert_eq!(smudge_digits(&BigUint::from(1u8), 100, 32), 21);
    }

    /// The function of the claim export: one state bit, one evaluator bit, one obfuscator bit,
    /// and two table steps.
    fn function() -> StreamingFunction {
        let function =
            StreamingFunction::additive(1, 1, 1, ExpLayout { stride_log2: 1, width_log2: 2 });
        [vec![1, 0, 1, 0], vec![0, 1, 1, 0]]
            .into_iter()
            .fold(function.clone(), |acc, table| acc.with_step_row(table).unwrap())
    }

    /// The highest gadget level of a refreshing step's outputs (the level after a private
    /// output's): the decoding level the chain needs.
    fn decoding_level(parameters: &Dio2Parameters, function: &StreamingFunction) -> usize {
        let helpers = helper_requirements(parameters, function).unwrap();

        let start = std::time::Instant::now();
        let program = build_step(
            parameters,
            function,
            &helpers,
            refresh_parts(parameters, &helpers).unwrap(),
            Some(&vec![false; function.eval_chunk_bits]),
        )
        .unwrap();
        eprintln!("  program built in {:?}", start.elapsed());
        let workload = RnsBggDerivedWorkload::from_program(&program.0).unwrap();
        eprintln!("  workload derived in {:?}", start.elapsed());
        program
            .0
            .outputs()
            .iter()
            .map(|output| {
                let wire = match output {
                    Operand::Scalar(wire) | Operand::Member { family: wire, .. } => *wire,
                    Operand::Selected { .. } => unreachable!("a step outputs fixed members"),
                };
                let level = workload.level(wire).unwrap();
                match program.0.wire_knowledge(wire).unwrap() {
                    AttributeKnowledge::PublicPayload => level,
                    AttributeKnowledge::PrivatePayload => level + 1,
                }
            })
            .max()
            .unwrap()
    }

    /// The largest accepted decoder error `F` of a simulation, and whether every decoder fits
    /// and hides by `bits`.
    fn simulate(
        parameters: &Dio2Parameters,
        function: &StreamingFunction,
        bits: usize,
        failure_exponent: u32,
    ) -> Result<(BigUint, bool), Dio2Error> {
        let average = average_model(failure_exponent);
        let worst_case = setting("NOISE_MODEL", "average") == "worst";
        let noise = simulate_noise(parameters, function, (!worst_case).then_some(&average))?;
        let worst = noise
            .iter()
            .flat_map(|decoder| decoder.accepted_errors().iter().cloned())
            .max()
            .unwrap();
        let accepted = noise.iter().all(|decoder| decoder.fits() && decoder.hides(bits));
        Ok((worst, accepted))
    }

    #[test]
    #[ignore = "production parameter search; needs lattice-estimator-cli and minutes per candidate"]
    fn dio2_production_search() {
        let security_bits = number("SECURITY_BITS", 100) as u64;
        let statistical_bits = number("STATISTICAL_BITS", 100);
        let failure_exponent = number("FAILURE_EXPONENT", 100) as u32;
        let error_sigma = BigDecimal::from_str(&setting("ERROR_SIGMA", "4")).unwrap();
        let prf = PrfSettings {
            lwr_dimension: number("PRF_NU", 1024),
            support_weight: number("PRF_H", 31),
            input_modulus: number("PRF_Q", 256),
            output_modulus: number("PRF_P", 32),
            bucket_width: 0,
        };
        let function = function();
        let mut accepted = false;
        for log_n in list("LOG_N", "16,17") {
            let n = 1u32 << log_n;
            for crt_bits in list("CRT_BITS", "60,55,50") {
                let bases = list("BASE_BITS", &(crt_bits.div_ceil(2)).to_string());
                for base_bits in bases {
                    accepted |= search(
                        n,
                        crt_bits,
                        base_bits as u32,
                        &prf,
                        &function,
                        &error_sigma,
                        security_bits,
                        statistical_bits,
                        failure_exponent,
                    );
                }
            }
        }
        assert!(accepted, "no candidate meets both noise and lattice security targets");
    }

    /// The parameters at CRT depth `depth` if every decoder fits and hides, with the fewest
    /// smudge digits found.
    #[allow(clippy::too_many_arguments)]
    fn admitted(
        n: u32,
        crt_bits: usize,
        base_bits: u32,
        prf: &PrfSettings,
        function: &StreamingFunction,
        error_sigma: &BigDecimal,
        statistical_bits: usize,
        failure_exponent: u32,
        depth: usize,
    ) -> Option<Dio2Parameters> {
        let primes = gen_modulus_and_warmup(n, depth, crt_bits, None).expect("CRT basis");
        let mut parameters = Dio2Parameters {
            ring_dimension: n,
            crt_bits,
            base_bits,
            primes,
            levels: 64,
            prf: prf.clone(),
            smudge_digits: 1,
            trapdoor_sigma: number("TRAPDOOR_SIGMA", 4) as u32,
            encoding_error_sigma: error_sigma.clone(),
            label_hash: crate::dio2::LabelHashSettings::PRODUCTION,
        };
        if parameters.validate().is_err() {
            return None;
        }
        eprintln!("depth {depth}: building the step Program ({:?})", std::time::SystemTime::now());
        parameters.levels = decoding_level(&parameters, function) + 2;
        eprintln!(
            "depth {depth}: levels {} ({:?})",
            parameters.levels,
            std::time::SystemTime::now()
        );
        // The smudge digits that hide the decoder error `F`: `P^d > F 2^bits`.
        let (error, _) = match simulate(&parameters, function, statistical_bits, failure_exponent) {
            Ok(result) => result,
            Err(Dio2Error::RnsBgg(mxx_exponent_lut::rns_bgg::RnsBggError::Budget(reason))) => {
                eprintln!("depth {depth}: rejected by {reason}");
                return None;
            }
            Err(error) => panic!("noise simulation: {error}"),
        };
        let error_bits = error.bits() as f64;
        let mut digits = std::env::var("MXX_IO_DIO2_SEARCH_DIGITS").map_or_else(
            |_| smudge_digits(&error, statistical_bits, prf.output_modulus),
            |value| value.parse().unwrap(),
        );
        eprintln!("decoder error 2^{error_bits}: trying {digits} smudge digits");
        let mut accepted = false;
        for _ in 0..3 {
            parameters.smudge_digits = digits;
            let (error, ok) =
                match simulate(&parameters, function, statistical_bits, failure_exponent) {
                    Ok(result) => result,
                    Err(Dio2Error::RnsBgg(mxx_exponent_lut::rns_bgg::RnsBggError::Budget(
                        reason,
                    ))) => {
                        eprintln!("depth {depth}, digits {digits}: rejected by {reason}");
                        return None;
                    }
                    Err(error) => panic!("noise simulation: {error}"),
                };
            eprintln!(
                "n=2^{} crt={crt_bits} base={base_bits} depth={depth} levels={} digits={digits} \
                     error=2^{} log2(Q0)={} accepted={ok}",
                n.trailing_zeros(),
                parameters.levels,
                error.bits(),
                depth * crt_bits,
            );
            if ok {
                accepted = true;
                break;
            }
            digits += 1;
        }
        if !accepted {
            return None;
        }
        Some(parameters)
    }

    /// The smallest CRT depth for one ring dimension, CRT width and gadget base: a linear scan
    /// from `MIN_PRIMES`, or with `BISECT=1` a bisection over `[MIN_PRIMES, MAX_PRIMES]` (noise
    /// acceptance is monotone in the depth).
    #[allow(clippy::too_many_arguments)]
    fn search(
        n: u32,
        crt_bits: usize,
        base_bits: u32,
        prf: &PrfSettings,
        function: &StreamingFunction,
        error_sigma: &BigDecimal,
        security_bits: u64,
        statistical_bits: usize,
        failure_exponent: u32,
    ) -> bool {
        let output_bits = (prf.output_modulus as f64).log2();
        let admit = |depth: usize| -> Option<Dio2Parameters> {
            admitted(
                n,
                crt_bits,
                base_bits,
                prf,
                function,
                error_sigma,
                statistical_bits,
                failure_exponent,
                depth,
            )
        };
        let (low, high) = (number("MIN_PRIMES", 1), number("MAX_PRIMES", 64));
        let found = if setting("BISECT", "0") == "1" {
            let (mut low, mut high, mut best) = (low, high, None);
            while low <= high {
                let middle = (low + high) / 2;
                match admit(middle) {
                    Some(parameters) => {
                        best = Some(parameters);
                        if middle == 0 {
                            break;
                        }
                        high = middle - 1;
                    }
                    None => low = middle + 1,
                }
            }
            best
        } else {
            (low..=high).find_map(admit)
        };
        let Some(parameters) = found else {
            eprintln!(
                "RESULT n=2^{} crt={crt_bits} base={base_bits}: no depth up to the maximum is accepted",
                n.trailing_zeros()
            );
            return false;
        };
        let depth = parameters.primes.len();
        let modulus = parameters.primes.iter().map(|q| BigUint::from(*q)).product::<BigUint>();
        let rows = binary_secret_cbd_security_bits(n, &modulus, 1, 2 * n as u64)
            .expect("root-row estimate");
        let encodings = lattice_security_bits(n, &modulus, error_sigma).expect("encoding estimate");
        eprintln!(
            "RESULT n=2^{} crt={crt_bits} base={base_bits} depth={depth} columns={} levels={} \
             smudge_digits={} smudge_bits={} security(rows)={rows} security(encodings)={encodings} \
             target={security_bits}",
            n.trailing_zeros(),
            parameters.columns().unwrap(),
            parameters.levels,
            parameters.smudge_digits,
            (parameters.smudge_digits as f64 * output_bits) as usize,
        );
        // A larger depth only lowers security; try the next ring/base configuration
        // if this noise-admitted depth misses the target.
        rows >= security_bits && encodings >= security_bits
    }
}

#[cfg(test)]
mod parameter_candidates {
    use crate::dio2::{Dio2Parameters, StreamingFunction, noise::simulate_noise};
    use bigdecimal::BigDecimal;
    use mxx_exponent_lut::{ExpLayout, refresh::PrfSettings};

    #[test]
    fn test_toy_parameter_candidates() -> Result<(), Box<dyn std::error::Error>> {
        let function =
            StreamingFunction::additive(1, 1, 1, ExpLayout { stride_log2: 0, width_log2: 2 })
                .with_step_row(vec![1, 0, 1, 0])?
                .with_step_row(vec![0, 1, 1, 0])?;
        let mut accepted = 0usize;
        for (n, q, p, primes, base_bits) in [
            (4, 4, 4, 4, 15),
            (4, 4, 4, 4, 16),
            (4, 4, 4, 5, 20),
            (4, 4, 4, 5, 23),
            (4, 4, 4, 6, 31),
            (4, 4, 4, 7, 30),
            (4, 4, 4, 7, 39),
            (4, 4, 4, 8, 46),
            (2, 4, 4, 3, 8),
            (2, 4, 4, 4, 12),
            (4, 4, 4, 2, 3),
            (4, 4, 4, 3, 8),
            (4, 4, 4, 4, 12),
            (4, 4, 2, 2, 4),
            (4, 4, 2, 3, 8),
            (4, 4, 2, 3, 10),
            (4, 4, 2, 4, 12),
            (4, 8, 4, 3, 8),
            (4, 8, 4, 4, 12),
        ] {
            let parameters = Dio2Parameters {
                ring_dimension: n,
                crt_bits: 60,
                base_bits,
                primes: mxx_ir_core::generate_crt_basis(n, primes, 60)?,
                levels: 6,
                prf: PrfSettings {
                    lwr_dimension: 1,
                    support_weight: 1,
                    input_modulus: q,
                    output_modulus: p,
                    bucket_width: 0,
                },
                smudge_digits: 1,
                trapdoor_sigma: 4,
                encoding_error_sigma: BigDecimal::from(0),
                label_hash: crate::dio2::LabelHashSettings { chain_bits: 8, rounds: 2 },
            };
            match simulate_noise(&parameters, &function, None) {
                Ok(noises) => {
                    accepted += usize::from(noises.iter().all(|noise| noise.fits()));
                    println!(
                        "n={n} Q={q} P={p} primes={primes} base_bits={base_bits} w0={} fits={} max_error_bits={} min_spacing_bits={}",
                        parameters.columns()?,
                        noises.iter().all(|noise| noise.fits()),
                        noises
                            .iter()
                            .flat_map(|noise| &noise.errors)
                            .map(|e| e.bits())
                            .max()
                            .unwrap(),
                        noises
                            .iter()
                            .flat_map(|noise| &noise.spacings)
                            .map(|s| s.bits())
                            .min()
                            .unwrap()
                    );
                }
                Err(error) => {
                    println!(
                        "n={n} Q={q} P={p} primes={primes} base_bits={base_bits} error={error}"
                    )
                }
            }
        }
        assert!(accepted > 0, "at least one toy candidate must satisfy every decoder bound");
        Ok(())
    }
}
