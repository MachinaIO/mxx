//! Trapdoor unmasking: it removes `s A` from an encoding and nothing else.
//!
//! An encoding under the mask secret `s = (s_bar, 1)` with public key
//! `A in R_q^(2 x w)` is a row `c = s A - P + e_c`. Unmasking removes the
//! `s A` term without rounding, so the payload `P` keeps its error; removing
//! that error is the job of the decoder built on top of it.
//!
//! - Preprocessing samples a public `B in R_q^(2 x m_B)` together with its trapdoor
//!   ([`sample_trapdoor`]) and a short preimage `K in R_q^(m_B x w)` with `B K = A` ([`preimage`]);
//!   it publishes `B` and `K`, and the trapdoor never leaves it.
//! - Encryption publishes `b = s B + e_b` ([`unmask_hint`]).
//! - Online evaluation computes `d = b K = s A + e_b K` and returns `d - c = P + e_b K - e_c`
//!   ([`unmask`]).
//!
//! `K` is a preimage of `A` only, so an evaluator can unmask exactly the
//! encodings whose key is `A`. The operations are plain DSL values; a scheme
//! adapter chooses the ring, the key and the encoding row it unmasks.

use mxx_dsl::{Mat, Preimage, Ring, Trapdoor};
use mxx_ir_core::{IntExpr, RealExpr};

/// Rows of `B`: the length of the mask secret row `(s_bar, 1)`.
pub const UNMASK_ROWS: usize = 2;

/// Sample the public `B` (`2 x 2 (digit_count + 2)`) and its trapdoor in
/// `ring`, whose gadget has `gadget_base` and `digit_count` digits.
pub fn sample_trapdoor(
    ring: &Ring,
    sigma: impl Into<RealExpr>,
    gadget_base: impl Into<IntExpr>,
    digit_count: impl Into<IntExpr>,
    preimage_bound: impl Into<IntExpr>,
) -> Trapdoor {
    ring.sample_trapdoor(UNMASK_ROWS, sigma, gadget_base, digit_count, preimage_bound)
}

/// A short `K` with `B K = key` for a `2 x w` key, kept as a compact
/// bounded matrix.
pub fn preimage(trapdoor: &Trapdoor, key: Mat) -> Preimage {
    let columns = key.matrix_type().columns.clone();
    let rows = trapdoor.public_matrix().matrix_type().columns.clone();
    trapdoor.sample_preimage(key, (rows, columns))
}

/// The encryption's unmask hint `b = s B + error`, an encoding of zero
/// under the trapdoor matrix `B`, for the `1 x 2` secret row `s`.
pub fn unmask_hint(secret: Mat, public: Mat, error: Mat) -> Mat {
    secret * public + error
}

/// The unmasked payload `b K - c` of the encoding row `c` whose key `K`
/// is a preimage of. The compact `K` is consumed directly by the bounded
/// product and never expanded.
pub fn unmask(hint: Mat, preimage: Preimage, encoding: Mat) -> Mat {
    hint.mul_small_rhs(preimage) - encoding
}

/// Unmask a halved-digit smudge encoding and remove its coefficientwise center.
/// The caller explicitly supplies the decoding ring and odd modulus; this low-level
/// contract also supports equal-modulus computation followed by first-prime rounding.
/// It does not change Static/Dynamic source admission. The preimage remains compact.
pub fn centered_unmask(
    ring: &Ring,
    modulus: &num_bigint::BigUint,
    hint: Mat,
    preimage: Preimage,
    encoding: Mat,
) -> Mat {
    let shape = encoding.matrix_type();
    let half = ring.all_coefficients(
        (shape.rows.clone(), shape.columns.clone()),
        IntExpr::constant((modulus + 1u8) / 2u8),
    );
    hint.mul_small_rhs(preimage).reduce_modulus(ring) - encoding - half
}

/// Decode a halved-digit smudge encoding into an explicitly chosen plaintext ring.
/// The source computation may keep a fixed modulus; source admission and the noise
/// margin for the destination modulus are the caller's separate obligations.
/// Both refresh residues and final plaintext outputs use this same centering and rounding.
pub fn centered_decode(
    source: &Ring,
    modulus: &num_bigint::BigUint,
    destination: &Ring,
    hint: Mat,
    preimage: Preimage,
    encoding: Mat,
) -> Mat {
    centered_unmask(source, modulus, hint, preimage, encoding).modulus_switch(destination)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{execute_cpu, full, ring_of, validate};
    use mxx_backends::{
        poly::{Poly, PolyParams, dcrt::params::DCRTPolyParams},
        sampler::bounds::default_preimage_cutoff,
    };
    use mxx_dsl::DslContext;
    use num_bigint::{BigInt, BigUint};
    use std::collections::BTreeMap;

    /// Ring dimension, CRT depth and key width are overridable by
    /// `MXX_EXPONENT_LUT_UNMASK_TEST_{RING_DIMENSION,CRT_DEPTH,WIDTH}`.
    fn read(name: &str, default: usize) -> usize {
        std::env::var(format!("MXX_EXPONENT_LUT_UNMASK_TEST_{name}"))
            .map_or(default, |value| value.parse().unwrap())
    }

    /// Setup, preprocessing, encryption and decoding of a random key: `B K`
    /// equals the key exactly, and `d - c` is the payload plus an error
    /// far below the modulus.
    #[test]
    fn unmask_removes_the_key_term_and_keeps_the_payload() {
        let parameters = DCRTPolyParams::new(
            read("RING_DIMENSION", 16) as u32,
            read("CRT_DEPTH", 2),
            17,
            4,
            None,
            None,
        );
        let ring = ring_of(&parameters);
        let width = read("WIDTH", 3);
        let sigma = 4.578;
        let trapdoor_sigma = crate::utils::decimal_to_real_expr(&"4.578".parse().unwrap()).unwrap();
        let base = 1u32 << parameters.base_bits();
        let digits = parameters.modulus_digits();
        let bound = default_preimage_cutoff(
            parameters.ring_dimension(),
            UNMASK_ROWS,
            digits,
            base,
            sigma,
            mxx_ir_core::types::TrapdoorInstantiation::Computational,
        )
        .unwrap();
        let trapdoor =
            sample_trapdoor(&ring, trapdoor_sigma, base, digits, BigInt::from(bound.clone()));
        let key = ring.uniform_residue((UNMASK_ROWS, width));
        let k = preimage(&trapdoor, key.clone());
        let secret = Mat::concat(
            mxx_ir_core::node::ConcatAxis::Columns,
            vec![ring.uniform_interval((1, 1), -1, 1), ring.identity(1)],
        );
        let columns = trapdoor.public_matrix().matrix_type().columns.clone();
        let error_bound = 8;
        let b = unmask_hint(
            secret.clone(),
            trapdoor.public_matrix(),
            ring.gaussian((1, columns), 1, error_bound),
        );
        let payload = ring.uniform_residue((1, width));
        let encoding =
            secret * key.clone() - payload.clone() + ring.gaussian((1, width), 1, error_bound);
        let graph = DslContext::new("unmask-round-trip")
            .output("key-residual", trapdoor.public_matrix().mul_small_rhs(k.clone()) - key)
            .unwrap()
            .output("payload-residual", unmask(b, k, encoding) - payload)
            .unwrap()
            .build()
            .unwrap();
        let result = execute_cpu(&validate(&graph), [parameters.clone()], BTreeMap::new());
        let modulus = BigInt::from(parameters.modulus().as_ref().clone());
        let centered = |value: BigUint| {
            let value = BigInt::from(value);
            if &value * 2u8 > modulus { value - &modulus } else { value }
        };
        let key_residual = full(&result.outputs["key-residual"]);
        for row in 0..UNMASK_ROWS {
            for column in 0..width {
                assert!(
                    key_residual
                        .entry(row, column)
                        .coeffs_biguints()
                        .into_iter()
                        .all(|c| c == 0u8.into()),
                    "B K must equal the key"
                );
            }
        }
        // |e_b K - e_c| <= N m_B B_e B_K + B_e.
        let m_b = mxx_ir_core::types::TrapdoorInstantiation::Computational
            .columns(UNMASK_ROWS, digits)
            .unwrap();
        let limit = BigInt::from(parameters.ring_dimension()) *
            BigInt::from(m_b) *
            BigInt::from(error_bound) *
            BigInt::from(bound) +
            BigInt::from(error_bound);
        assert!(limit.clone() * 4u8 < modulus, "test parameters leave no decoding margin");
        let payload_residual = full(&result.outputs["payload-residual"]);
        for column in 0..width {
            for coefficient in payload_residual.entry(0, column).coeffs_biguints() {
                assert!(centered(coefficient).magnitude() <= limit.magnitude());
            }
        }
    }
}
