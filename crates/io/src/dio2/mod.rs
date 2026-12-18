//! Diamond iO 2: obfuscation of streaming functions over RNS-BGG encodings with a noise refresh
//! at every step. The specification is `crates/io/DIO2-SPEC.md`; section numbers below refer to
//! it.
//!
//! An obfuscation of a [`StreamingFunction`] fixes the obfuscator's chunks `y_i` and the initial
//! state. It is one graph ([`Dio2::obfuscate_with_hash_key`]): the step input `S_0`, the shared
//! anchor, and, in parallel loops over the steps and chunks, the Static preprocessing of the
//! uniform step Program ([`step::build_step`]) with the key-only refresh
//! composition ([`step`]) whose decoded keys the shared anchor's preimages are sampled for. Its
//! evaluation on the evaluator's chunks `x_i` is one graph too ([`crate::Obfuscation::evaluate`]):
//! a sequential loop over the refreshing steps whose state is the step input `S_i` under the step's
//! mask `s_i` runs the step Program on the chain of the root modulus (every level of `Q_0`) and the
//! refresh of every target, decoded for every prime, to the next step's input under the mask
//! `s_(i+1)` the σ sampler derived; the last step's output decoder follows the loop. Both
//! compositions build their keys with the same helpers ([`mxx_exponent_lut::rns_bgg::Carrier`]).
//! [`claim`] connects the two graphs into the correctness protocol, and [`noise`] simulates every
//! decoder.

use mxx_backends::sampler::bounds::default_preimage_cutoff;
use mxx_exponent_lut::{
    api::ApiError,
    decoder::unmask::UNMASK_ROWS,
    program::ProgramValidationError,
    program_gadgets::{prf::PrfError, prf_sampler::PrfSamplerError},
    rns_bgg::RnsBggError,
};
use mxx_ir_core::types::TrapdoorInstantiation;
use num_bigint::BigUint;
use std::cell::RefCell;
use thiserror::Error;

pub mod claim;
pub mod cost;
pub mod function;
pub mod hash;
pub mod noise;
pub mod scheme;
pub mod step;
#[cfg(test)]
mod test_support;

pub use function::{StepWires, StreamingFunction};
pub use scheme::{Dio2, Dio2Function, Dio2Obfuscation, Dio2Parameters, LabelHashSettings};

/// Errors of a Diamond iO 2 obfuscation or evaluation.
#[derive(Debug, Error)]
pub enum Dio2Error {
    #[error("invalid Diamond iO 2 parameters: {0}")]
    Parameters(&'static str),
    #[error("invalid input: {0}")]
    Input(&'static str),
    #[error("decoded state is outside the unsigned state domain: {0}")]
    DecodedState(num_bigint::BigInt),
    #[error(transparent)]
    Program(#[from] ProgramValidationError),
    #[error(transparent)]
    Refresh(#[from] mxx_exponent_lut::refresh::RefreshError),
    #[error(transparent)]
    Prf(#[from] PrfError),
    #[error(transparent)]
    Sampler(#[from] PrfSamplerError),
    #[error(transparent)]
    RnsBgg(#[from] RnsBggError),
    #[error(transparent)]
    Api(#[from] ApiError),
    #[error("graph construction failed: {0}")]
    Graph(String),
}

impl From<mxx_dsl::DslError> for Dio2Error {
    fn from(error: mxx_dsl::DslError) -> Self {
        Self::Graph(error.to_string())
    }
}

/// The columns `2 (w_0 + 2)` of the anchor `B_i` (an unmask trapdoor over `Q_0`, whose gadget
/// has the `w_0` digits of `Q_0`).
pub fn anchor_columns(columns: usize) -> usize {
    UNMASK_ROWS * (columns + 2)
}

/// The coefficient bound of the shared anchor's preimages: the default cutoff of the trapdoor's
/// minimum preimage width at `trapdoor_sigma`.
pub fn preimage_bound(parameters: &Dio2Parameters) -> Result<BigUint, Dio2Error> {
    default_preimage_cutoff(
        parameters.ring_dimension,
        UNMASK_ROWS,
        parameters.columns()?,
        1u32 << parameters.base_bits,
        f64::from(parameters.trapdoor_sigma),
        TrapdoorInstantiation::Computational,
    )
    .ok_or(Dio2Error::Parameters("the anchor trapdoor has no preimage width"))
}

/// The first scheme error of a graph construction that runs inside DSL loop bodies, whose
/// closures return [`mxx_dsl::DslError`]: a body keeps its error here and fails the loop, and
/// the caller reports the kept error instead of the loop's.
#[derive(Default)]
pub(crate) struct Failure(RefCell<Option<Dio2Error>>);

impl Failure {
    /// Keep the error of `result`, if any, and fail the enclosing loop body.
    pub(crate) fn keep<T>(&self, result: Result<T, Dio2Error>) -> Result<T, mxx_dsl::DslError> {
        result.map_err(|error| {
            self.0.borrow_mut().get_or_insert(error);
            mxx_dsl::DslError::Schema
        })
    }

    /// The loop's `result`, or the kept error that failed it.
    pub(crate) fn finish<T>(&self, result: Result<T, mxx_dsl::DslError>) -> Result<T, Dio2Error> {
        match self.0.borrow_mut().take() {
            Some(error) => Err(error),
            None => Ok(result?),
        }
    }
}
