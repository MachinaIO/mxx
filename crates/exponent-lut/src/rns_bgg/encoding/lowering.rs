//! Encoding lowering of Program operations and the online evaluation family
//! execution.
use super::*;

/// A family bound for online evaluation.
///
/// A stored family holds complete members. An input family holds only what
/// encryption stores, each member's row and, for a public input, its payload;
/// a member read samples the member's public key from the hash key in place
/// (`sampled_key`), so no stage materializes the keys of a whole family.
#[derive(Clone)]
pub enum OnlineEvalWireFamily {
    Stored(Family<RnsBggEncoding>),
    Input {
        wire: WireId,
        key: InputKeySource,
        hash_key: Bytes,
        rows: Family<RnsBggRow>,
        payloads: Option<Family<Mat>>,
    },
    /// Root rows of the composing graph (`RnsOnlineEvalBuild::bind_rows`): a member is the row
    /// of its index re-targeted to the input's level, with its key and public payload, built
    /// where it is read.
    Graph {
        wire: WireId,
        level: usize,
        knowledge: AttributeKnowledge,
        key: InputKeySource,
        hash_key: Bytes,
        rows: crate::program::GraphFamily<RnsBggRow>,
        payloads: Option<crate::program::GraphFamily<Mat>>,
    },
}

/// A family RHS bound for online evaluation: the stored bottom row of each
/// member's compact ciphertext. A Static member read samples its top row
/// from the hash key in place (`rhs_top`); Dynamic encryption stores the top
/// rows too, since they are sampled per encryption.
#[derive(Clone)]
pub struct OnlineEvalRhsFamily {
    rhs: RhsId,
    program: crate::program::ExponentLutProgramId,
    level: usize,
    hash_key: Bytes,
    tops: Option<Family<RnsBggRow>>,
    bottoms: Family<RnsBggRow>,
    /// The member of `bottoms` holding member `0` of this family: an instance's members in a
    /// family of every instance's side by side (see `RnsOnlineEvalBuild::with_material_member`).
    first: Int,
}

/// Family execution over graph families, which derives the hash-sampled parts
/// of input and RHS family members where they are read. Online evaluation and
/// preprocessing both use it.
pub struct OnlineEvalFamilies<'a> {
    pub(crate) parameters: &'a RnsBggParameters,
    /// The Program's integer data inputs ([`crate::program::data_inputs`]).
    pub(crate) data: BTreeMap<crate::program::DataId, Family<Int>>,
    /// The first member of each data family bound as a slice of a larger family
    /// (`RnsPreprocessBuild::bind_data_values`): entry `p` is member `first + p`.
    pub(crate) data_offsets: BTreeMap<crate::program::DataId, Int>,
    /// The input families whose reads at loop-dependent indices are gathered
    /// ([`crate::program::FamilyExecution::gathers_input_reads`]), with the member a gathered
    /// read adds to its index: the members of a family of every instance's members side by
    /// side. Such a family is only read by gathers.
    pub(crate) gather_bases: BTreeMap<crate::program::WireId, Int>,
    /// The values of the Program's variables ([`crate::program::FamilyExecution::variables`]).
    pub(crate) variables: BTreeMap<String, IntExpr>,
    /// The outer index families of the gathered reads, by gather.
    gathered: Vec<Family<Int>>,
}

impl<'a> OnlineEvalFamilies<'a> {
    pub(crate) fn new(parameters: &'a RnsBggParameters) -> Self {
        Self {
            parameters,
            data: BTreeMap::new(),
            data_offsets: BTreeMap::new(),
            gather_bases: BTreeMap::new(),
            variables: BTreeMap::new(),
            gathered: Vec::new(),
        }
    }

    /// One outer family per expression of [`crate::program::GATHER_LANE`] over the lanes of
    /// `range`, for [`crate::program::FamilyExecution::gather_indices`].
    pub(crate) fn gather_index_families(
        &mut self,
        range: &crate::program::FamilyRange,
        reads: &[(crate::program::WireId, IntExpr)],
    ) -> Result<Vec<usize>, mxx_dsl::DslError> {
        reads
            .iter()
            .map(|(family, index)| {
                let index = index.clone();
                let base = self.gather_bases.get(family).cloned();
                let family = mxx_dsl::parallel(range.count().clone(), move |lane| {
                    let index = Int::evaluate(
                        crate::program::substitute_var(
                            &index,
                            crate::program::GATHER_LANE,
                            &lane.expression()?,
                        )
                        .canonicalize(),
                    );
                    Ok(match &base {
                        Some(base) => base.clone().add(index),
                        None => index,
                    })
                })?;
                self.gathered.push(family);
                Ok(self.gathered.len() - 1)
            })
            .collect()
    }

    /// Entry `lane` of the index family of gather `gather`.
    pub(crate) fn gathered_index(&self, gather: usize, lane: &IntExpr) -> Int {
        self.gathered[gather].at(Int::evaluate(lane.clone()))
    }

    /// The member index entry `position` of data family `data` selects.
    pub(crate) fn selected_member(
        &self,
        data: crate::program::DataId,
        position: &IntExpr,
    ) -> Result<Int, RnsBggError> {
        let position = Int::evaluate(position.clone());
        let position = match self.data_offsets.get(&data) {
            Some(first) => first.clone().add(position),
            None => position,
        };
        Ok(self
            .data
            .get(&data)
            .ok_or(RnsBggError::Binding("Program data is not bound"))?
            .at(position))
    }
}

impl OnlineEvalFamilies<'_> {
    /// Read member `index`, a static index or a runtime data entry: an
    /// input member's key is sampled from the hash key, and its row and
    /// payload are read at the same member.
    fn member(
        &self,
        family: &OnlineEvalWireFamily,
        index: Int,
    ) -> Result<RnsBggEncoding, RnsBggError> {
        self.unbased(family_wire(family))?;
        self.gathered_member(family, index)
    }

    /// A family with a gather base is read only by gathers.
    pub(crate) fn unbased(&self, wire: Option<crate::program::WireId>) -> Result<(), RnsBggError> {
        match wire {
            Some(wire) if self.gather_bases.contains_key(&wire) => Err(RnsBggError::Binding(
                "a family with a gather base is read other than by a gather",
            )),
            _ => Ok(()),
        }
    }

    /// [`Self::member`] at an index that already holds the gather base.
    fn gathered_member(
        &self,
        family: &OnlineEvalWireFamily,
        index: Int,
    ) -> Result<RnsBggEncoding, RnsBggError> {
        match family {
            OnlineEvalWireFamily::Stored(family) => Ok(family.at(index)),
            OnlineEvalWireFamily::Input { wire, key, hash_key, rows, payloads } => {
                let key = key.key(self.parameters, hash_key.clone(), *wire, Some(index.clone()))?;
                let payload = payloads.as_ref().map(|payloads| payloads.at(index.clone()));
                Ok(RnsBggEncoding::new(key, rows.at(index), payload))
            }
            OnlineEvalWireFamily::Graph {
                wire,
                level,
                knowledge,
                key,
                hash_key,
                rows,
                payloads,
            } => {
                let payload =
                    payloads.as_ref().map(|payloads| payloads.at(index.clone())).transpose()?;
                super::online_eval::graph_input_encoding(
                    self.parameters,
                    *wire,
                    *level,
                    *knowledge,
                    key,
                    hash_key.clone(),
                    rows.at(index.clone())?,
                    payload,
                    Some(index),
                )
            }
        }
    }

    /// Read the compact ciphertext and public hash-derived top of one RHS member.
    fn rhs_member(
        &self,
        family: &OnlineEvalRhsFamily,
        member: Int,
    ) -> Result<(RnsBggMatrix, RhsRef<Int>), RnsBggError> {
        let top = match &family.tops {
            Some(tops) => tops.at(member.clone()),
            None => super::public_key::rhs_top(
                self.parameters,
                family.program,
                family.hash_key.clone(),
                family.rhs,
                family.level,
                Some(member.clone()),
            )?,
        };
        // A family of one instance reads its member directly: `0 + member` with an outer zero
        // would hide the loop index, so a loop over the members could not read it by lanes.
        let index = match family.first.expression() {
            Ok(first) if first.canonicalize() == IntExpr::constant(0) => member.clone(),
            _ => family.first.clone().add(member.clone()),
        };
        Ok(((top, family.bottoms.at(index)), RhsRef { id: family.rhs, index: Some(member) }))
    }

    fn count(family: &OnlineEvalWireFamily) -> IntExpr {
        match family {
            OnlineEvalWireFamily::Stored(family) => family.count().clone(),
            OnlineEvalWireFamily::Input { rows, .. } => rows.count().clone(),
            OnlineEvalWireFamily::Graph { rows, .. } => rows.count().clone(),
        }
    }
}

impl<'a, 'b> crate::program::FamilyExecution<EncodingLowering<'a>> for OnlineEvalFamilies<'b> {
    type WireFamily = OnlineEvalWireFamily;
    type RhsFamily = OnlineEvalRhsFamily;

    /// The member at the data entry: a stored member is read there, and an
    /// input member's key is sampled under the entry (a runtime hash
    /// argument hashing as the static index encryption sampled it under)
    /// next to its row and payload at the entry.
    fn wire_selected(
        &mut self,
        _evaluator: &mut EncodingLowering<'a>,
        family: &Self::WireFamily,
        data: crate::program::DataId,
        position: &IntExpr,
    ) -> Result<RnsBggEncoding, crate::program::ProgramLowerError<RnsBggError>> {
        use crate::program::ProgramLowerError;
        let member = self.selected_member(data, position).map_err(ProgramLowerError::Backend)?;
        self.member(family, member).map_err(ProgramLowerError::Backend)
    }

    fn wire_at(
        &mut self,
        _evaluator: &mut EncodingLowering<'a>,
        family: &Self::WireFamily,
        index: &IntExpr,
    ) -> Result<RnsBggEncoding, crate::program::ProgramLowerError<RnsBggError>> {
        self.member(family, Int::evaluate(index.clone()))
            .map_err(crate::program::ProgramLowerError::Backend)
    }

    fn gathers_input_reads(&self, family: crate::program::WireId) -> bool {
        self.gather_bases.contains_key(&family)
    }

    fn variables(&self) -> Option<&BTreeMap<String, IntExpr>> {
        Some(&self.variables)
    }

    fn gather_indices(
        &mut self,
        range: &crate::program::FamilyRange,
        reads: &[(crate::program::WireId, IntExpr)],
    ) -> Result<Vec<usize>, crate::program::ProgramLowerError<RnsBggError>> {
        self.gather_index_families(range, reads).map_err(crate::program::ProgramLowerError::Dsl)
    }

    fn wire_gathered(
        &mut self,
        _evaluator: &mut EncodingLowering<'a>,
        family: &Self::WireFamily,
        gather: usize,
        lane: &IntExpr,
    ) -> Result<RnsBggEncoding, crate::program::ProgramLowerError<RnsBggError>> {
        self.gathered_member(family, self.gathered_index(gather, lane))
            .map_err(crate::program::ProgramLowerError::Backend)
    }

    fn rhs_at(
        &mut self,
        family: &Self::RhsFamily,
        index: &IntExpr,
    ) -> Result<(RnsBggMatrix, RhsRef<Int>), crate::program::ProgramLowerError<RnsBggError>> {
        self.rhs_member(family, Int::evaluate(index.clone()))
            .map_err(crate::program::ProgramLowerError::Backend)
    }

    /// Select a Static or Dynamic RHS; its public hash tag uses the same runtime member.
    fn rhs_selected(
        &mut self,
        family: &Self::RhsFamily,
        data: crate::program::DataId,
        position: &IntExpr,
    ) -> Result<(RnsBggMatrix, RhsRef<Int>), crate::program::ProgramLowerError<RnsBggError>> {
        use crate::program::ProgramLowerError;
        let member = self.selected_member(data, position).map_err(ProgramLowerError::Backend)?;
        self.rhs_member(family, member).map_err(ProgramLowerError::Backend)
    }

    fn parallel(
        &mut self,
        evaluator: &mut EncodingLowering<'a>,
        range: &crate::program::FamilyRange,
        body: impl FnOnce(
            &mut Self,
            &mut EncodingLowering<'a>,
            IntExpr,
        )
            -> Result<RnsBggEncoding, crate::program::ProgramLowerError<RnsBggError>>,
    ) -> Result<Self::WireFamily, crate::program::ProgramLowerError<RnsBggError>> {
        crate::program::graph_parallel(self, evaluator, range, body)
            .map(OnlineEvalWireFamily::Stored)
    }

    fn sum(
        &mut self,
        evaluator: &mut EncodingLowering<'a>,
        family: &Self::WireFamily,
        columns: usize,
    ) -> Result<RnsBggEncoding, crate::program::ProgramLowerError<RnsBggError>> {
        use crate::program::ProgramLowerError;
        let member = |index: Int| {
            let index = index.expression().map_err(ProgramLowerError::Dsl)?;
            self.member(family, Int::evaluate(index)).map_err(ProgramLowerError::Backend)
        };
        if columns == 1 {
            return crate::program::graph_sum(evaluator, Self::count(family), member);
        }
        let per_column = super::row_sum_block(&Self::count(family), columns)?;
        let output = evaluator.site().map_err(ProgramLowerError::Backend)?.output;
        crate::program::graph_column_sums(
            evaluator,
            (columns, per_column),
            member,
            |sum, column| {
                let mut place = super::column_placement(columns, column);
                RnsBggEncoding::new(
                    RnsBggPublicKey::new(output, map_matrix(sum.public_key.matrix, &mut place)),
                    map_row(sum.row, &mut place),
                    sum.public_payload.map(&mut place),
                )
            },
        )
    }

    fn sequential_sum(
        &mut self,
        evaluator: &mut EncodingLowering<'a>,
        count: IntExpr,
        initial: <EncodingLowering<'a> as crate::program::ExponentLUTProgramLowering>::Wire,
        body: impl FnOnce(
            &mut Self,
            &mut EncodingLowering<'a>,
            IntExpr,
            <EncodingLowering<'a> as crate::program::ExponentLUTProgramLowering>::Wire,
        ) -> Result<
            <EncodingLowering<'a> as crate::program::ExponentLUTProgramLowering>::Wire,
            crate::program::ProgramLowerError<RnsBggError>,
        >,
    ) -> Result<
        <EncodingLowering<'a> as crate::program::ExponentLUTProgramLowering>::Wire,
        crate::program::ProgramLowerError<RnsBggError>,
    > {
        crate::program::graph_sequential_sum(self, evaluator, count, initial, body)
    }

    fn fold(
        &mut self,
        evaluator: &mut EncodingLowering<'a>,
        count: usize,
        initial: RnsBggEncoding,
        body: impl FnMut(
            &mut Self,
            &mut EncodingLowering<'a>,
            IntExpr,
            RnsBggEncoding,
        )
            -> Result<RnsBggEncoding, crate::program::ProgramLowerError<RnsBggError>>,
    ) -> Result<RnsBggEncoding, crate::program::ProgramLowerError<RnsBggError>> {
        crate::program::graph_sequential_sum(
            self,
            evaluator,
            IntExpr::constant(count),
            initial,
            body,
        )
    }

    fn select(
        &mut self,
        _evaluator: &mut EncodingLowering<'a>,
        selector: &IntExpr,
        candidates: Vec<RnsBggEncoding>,
    ) -> Result<RnsBggEncoding, crate::program::ProgramLowerError<RnsBggError>> {
        crate::program::graph_select(selector, candidates)
    }
}

/// Import every RHS of `program`, for binding before the Program is
/// lowered, each paired with its reference. Static preprocessing publishes
/// the bottom row of each compact RHS at the level after its consumer's, and
/// each member's top row is sampled where the member is read. A Dynamic RHS
/// is the gadget ciphertext of its setup coordinate's package: the setup's
/// public top row over the bottom row the encryption's prelude production
/// exports. A family RHS is one family per row port. `name` maps a role to
/// its artifact name; `member` selects one instance of every Static artifact (see
/// [`material_matrix`]).
#[allow(clippy::too_many_arguments)]
pub(super) fn import_rhs_bindings(
    parameters: &RnsBggParameters,
    program: &ExponentLutProgram,
    workload: &RnsBggDerivedWorkload,
    preprocess: &ProductionId,
    prelude: Option<&ProductionId>,
    dynamic: Option<(&RnsBggDynamicSetup, &RnsBggDynamicBinding)>,
    hash_key: &Bytes,
    member: Option<&(Int, IntExpr)>,
    name: impl Fn(String) -> String,
) -> Result<Vec<(RhsId, InputBinding<(RnsBggMatrix, RhsRef<Int>), OnlineEvalRhsFamily>)>, ApiError>
{
    let mut bindings = Vec::with_capacity(program.rhs_inputs().len());
    let prelude = || {
        prelude.ok_or_else(|| {
            ApiError::compatibility("Dynamic RHS ciphertexts need the encryption prelude")
        })
    };
    for (rhs, shape) in program.rhs_inputs() {
        if let Some((setup, mapping)) = dynamic {
            let coordinate = mapping.rhs(*rhs).map_err(ApiError::scheme)?;
            let members = match shape {
                InputBinding::Scalar(()) => None,
                InputBinding::Family(count) => Some(count.clone()),
            };
            let ciphertexts = super::dynamic::public_top_ciphertexts(
                parameters,
                setup,
                hash_key,
                prelude()?,
                coordinate,
                members,
                &name,
            )
            .map_err(ApiError::scheme)?;
            let binding = match ciphertexts {
                super::dynamic::PublicTopCiphertexts::Scalar(ciphertext) => {
                    InputBinding::Scalar((ciphertext, RhsRef { id: *rhs, index: None }))
                }
                super::dynamic::PublicTopCiphertexts::Family { tops, bottoms } => {
                    InputBinding::Family(OnlineEvalRhsFamily {
                        rhs: *rhs,
                        program: program.id(),
                        level: 0,
                        hash_key: hash_key.clone(),
                        tops: Some(tops),
                        bottoms,
                        first: Int::constant(0),
                    })
                }
            };
            bindings.push((*rhs, binding));
            continue;
        }
        let consumer_level = workload.rhs_level(*rhs).map_err(ApiError::scheme)?;
        let level = consumer_level.checked_add(1).ok_or_else(|| {
            ApiError::scheme(RnsBggError::Parameters("RHS target level overflow"))
        })?;
        let ring = parameters.ring(level).map_err(ApiError::scheme)?;
        let columns = parameters.component_columns(level).map_err(ApiError::scheme)?;
        let binding = match shape {
            InputBinding::Scalar(()) => {
                let port = |port: usize| {
                    material_matrix(
                        &ring,
                        preprocess,
                        name(format!("rhs/{rhs:?}.{port}")),
                        (1, columns),
                        member,
                    )
                };
                let top = super::public_key::rhs_top(
                    parameters,
                    program.id(),
                    hash_key.clone(),
                    *rhs,
                    consumer_level,
                    None,
                )
                .map_err(ApiError::scheme)?;
                InputBinding::Scalar(((top, (port(0), port(1))), RhsRef { id: *rhs, index: None }))
            }
            InputBinding::Family(count) => {
                // The instances' members side by side, read at the instance's first member: no
                // family of one instance's members is formed.
                let (members, first) = match member {
                    None => (count.clone(), Int::constant(0)),
                    Some((member, members)) => (
                        IntExpr::Mul(Box::new(members.clone()), Box::new(count.clone()))
                            .canonicalize(),
                        member.clone().mul(Int::evaluate(count.clone())),
                    ),
                };
                let families = [0, 1].map(|port| {
                    ring.family_artifact_input(
                        preprocess.clone(),
                        name(format!("rhs/{rhs:?}/family.{port}")),
                        members.clone(),
                        (1, columns),
                        ArtifactAvailability::Transferred,
                    )
                });
                let element: RnsBggRow =
                    (families[0].at(Int::constant(0)), families[1].at(Int::constant(0)));
                let fields =
                    families.iter().map(|family| family.value_handle().clone()).collect::<Vec<_>>();
                InputBinding::Family(OnlineEvalRhsFamily {
                    rhs: *rhs,
                    program: program.id(),
                    level: consumer_level,
                    hash_key: hash_key.clone(),
                    tops: None,
                    bottoms: family_of_fields(&element, members, &fields)
                        .map_err(ApiError::scheme)?,
                    first,
                })
            }
        };
        bindings.push((*rhs, binding));
    }
    Ok(bindings)
}

/// A transferred Static preprocessing matrix artifact `name` of `production`, or, with
/// `member = (m, members)`, member `m` of the family of `members` instances it is published
/// as (see `RnsOnlineEvalBuild::with_material_member`).
fn material_matrix(
    ring: &mxx_dsl::Ring,
    production: &ProductionId,
    name: String,
    shape: (usize, usize),
    member: Option<&(Int, IntExpr)>,
) -> Mat {
    match member {
        None => {
            ring.artifact_input(production.clone(), name, shape, ArtifactAvailability::Transferred)
        }
        Some((member, members)) => ring
            .family_artifact_input(
                production.clone(),
                name,
                members.clone(),
                shape,
                ArtifactAvailability::Transferred,
            )
            .at(member.clone()),
    }
}

/// A transferred Static preprocessing family artifact `name` of `count` matrices and the member
/// of its member `0`: with `member = (m, members)`, the family of the `members count` matrices
/// of every instance side by side, of which instance `m`'s start at member `m count`. No family
/// of one instance's members is formed.
fn material_family(
    ring: &mxx_dsl::Ring,
    production: &ProductionId,
    name: String,
    count: IntExpr,
    shape: (usize, usize),
    member: Option<&(Int, IntExpr)>,
) -> (Family<Mat>, Int) {
    let (members, first) = match member {
        None => (count, Int::constant(0)),
        Some((member, members)) => (
            IntExpr::Mul(Box::new(members.clone()), Box::new(count.clone())).canonicalize(),
            member.clone().mul(Int::evaluate(count)),
        ),
    };
    let family = ring.family_artifact_input(
        production.clone(),
        name,
        members,
        shape,
        ArtifactAvailability::Transferred,
    );
    (family, first)
}

impl EncodingLowering<'_> {
    /// Resolve a public preprocessing artifact in this instance or composed child.
    pub(super) fn preprocess_artifact_name(&self, role: String) -> String {
        instance_name(self.artifact_prefix.as_deref(), &role)
    }

    /// Resolve ciphertext material independently of the compiled Program's namespace.
    pub(super) fn encryption_artifact_name(&self, role: String) -> String {
        instance_name(self.encryption_artifact_prefix.as_deref(), &role)
    }

    /// The production of the RHS and LUT-switching ciphertexts: preprocessing
    /// for Static, encryption for Dynamic (whose RHS family ciphertexts are
    /// in the encryption prelude instead).
    pub(super) fn ciphertext_production(&self) -> &ProductionId {
        match self.parameters.rhs_mode() {
            RhsMode::Static => &self.preprocess,
            RhsMode::Dynamic => &self.encryption,
        }
    }

    /// Compute the native Walsh/automorphism branch polynomial for one unary
    /// LUT branch.  The coefficient depends on the complete table, not only
    /// its width; public-key preparation uses this same helper.
    pub(crate) fn lut_coefficient<'v>(
        parameters: &RnsBggParameters,
        level: usize,
        input_layout: ExpLayout,
        representation: crate::program::LutOutputRepresentation,
        sigma: impl Into<IntExpr>,
        values: impl Into<crate::rns_bgg::dynamic::LutEntries<'v>>,
    ) -> Result<Mat, RnsBggError> {
        use crate::rns_bgg::dynamic::LutEntries;
        let values = values.into();
        let width = values.len();
        if width == 0 || !width.is_power_of_two() {
            return Err(RnsBggError::Lut);
        }
        let ring = parameters.ring(level)?;
        input_layout
            .validate(parameters.level(level)?.ring_dimension() as usize)
            .map_err(|_| RnsBggError::Lut)?;
        if input_layout.width() != width {
            return Err(RnsBggError::Lut);
        }
        let modulus = parameters.level(level)?.modulus().as_ref().clone();
        let inverse =
            mxx_backends::utils::mod_inverse_biguints(&(BigUint::from(width) % &modulus), &modulus)
                .ok_or(RnsBggError::Lut)?;
        let sigma = sigma.into();
        let inverse = ring.polynomial([IntExpr::constant(BigInt::from(inverse))]);
        let (family, offset) = match &values {
            LutEntries::Constant(values) => {
                // Term `j` is `left(values[j]) * sigma(X^(-j stride))`. The values are read from
                // one scalar index family (a `parallel` of `Int::evaluate`), and the terms are
                // summed by one sequential loop over `j` whose monomials are products by runtime
                // exponents, so the graph does not grow with the table width.
                let outputs = mxx_dsl::parallel(IntExpr::constant(width), |index| {
                    Ok(mxx_dsl::Int::evaluate(IntExpr::Select {
                        selector: Box::new(index.expression()?),
                        branches: values.iter().map(|value| IntExpr::constant(*value)).collect(),
                    }))
                })
                .map_err(|_| RnsBggError::Lut)?;
                let one = ring.polynomial([IntExpr::constant(1)]);
                let input_stride = mxx_dsl::Int::constant(-BigInt::from(input_layout.stride()));
                let sum =
                    mxx_dsl::iterate(IntExpr::constant(width), ring.zero((1, 1)), |index, sum| {
                        let output = outputs.at(index.clone());
                        let right = one
                            .clone()
                            .multiply_monomial(index.mul(input_stride.clone()))
                            .ring_automorphism(sigma.clone());
                        let term = match representation {
                            crate::program::LutOutputRepresentation::Coefficient => {
                                output.lift_to_constant_polynomial(ring.matrix_type((1, 1))) * right
                            }
                            crate::program::LutOutputRepresentation::Exponent(layout) => right
                                .multiply_monomial(
                                    output
                                        .mul(mxx_dsl::Int::constant(BigInt::from(layout.stride()))),
                                ),
                        };
                        Ok(sum + term)
                    })
                    .map_err(|_| RnsBggError::Lut)?;
                return Ok(inverse * sum);
            }
            LutEntries::Graph { family, offset, .. } => (family, *offset),
        };
        // Data entries: one loop over the table, whose entry `index` contributes
        // `out(index) sigma(X^(stride (2n - index)))`; `multiply_monomial` reduces its exponent
        // modulo `2n` as `mono` does.
        let doubled = 2 * parameters.level(level)?.ring_dimension() as i64;
        let stride = input_layout.stride() as i64;
        let sum = mxx_dsl::iterate(IntExpr::constant(width), ring.zero((1, 1)), |index, sum| {
            let value = family.at(Int::constant(offset as i64) + index.clone());
            let left = match representation {
                crate::program::LutOutputRepresentation::Coefficient => {
                    value.lift_to_constant_polynomial(ring.matrix_type((1, 1)))
                }
                crate::program::LutOutputRepresentation::Exponent(layout) => ring
                    .identity(1)
                    .multiply_monomial(value.mul(Int::constant(layout.stride() as i64))),
            };
            let right = ring
                .identity(1)
                .multiply_monomial((Int::constant(doubled) - index) * Int::constant(stride))
                .ring_automorphism(sigma.clone());
            Ok(sum + left * right)
        })
        .map_err(|error| RnsBggError::Graph(error.to_string()))?;
        Ok(inverse * sum)
    }

    /// Evaluate a public LUT payload with the same Walsh/automorphism
    /// coefficients used by the online evaluation encoding.  The payload is public, so
    /// the complete evaluation can remain a graph expression; private and
    /// unknown payloads never enter this path. With the branch coefficients
    /// of the public LUT itself, it is what the online evaluation reads the
    /// table's values (constants or Program data) for. A public LUT's output
    /// is at the next level in either representation.
    fn lut_public_payload(
        &self,
        level: usize,
        payload: Mat,
        table: &LutTable,
    ) -> Result<Mat, RnsBggError> {
        let ring_dimension = self.parameters.level(level)?.ring_dimension() as usize;
        let input_layout = table.input_layout();
        input_layout.validate(ring_dimension).map_err(|_| RnsBggError::Lut)?;
        let output_level =
            level.checked_add(1).ok_or(RnsBggError::Parameters("LUT level overflow"))?;
        let output_ring = self.parameters.ring(output_level)?;
        let payload = checked_modulus_convert(payload, &output_ring)?;
        let sigmas =
            input_layout.automorphism_indices(ring_dimension).map_err(|_| RnsBggError::Lut)?;
        // The output payload is computed in the clear, from the values.
        let values = self.public_lut_entries(table)?;
        // One loop body over the automorphism indices, as preprocessing builds
        // its switching ciphertexts, so the graph does not grow with the
        // square of the table width.
        let terms = mxx_dsl::parallel(IntExpr::constant(sigmas.len()), |index| {
            let sigma = IntExpr::Select {
                selector: Box::new(index.expression()?),
                branches: sigmas.iter().map(|sigma| IntExpr::constant(*sigma)).collect(),
            };
            let coefficient = Self::lut_coefficient(
                self.parameters,
                output_level,
                input_layout,
                table.output_representation(),
                sigma.clone(),
                values.clone(),
            )
            .map_err(|_| DslError::Schema)?;
            Ok(coefficient * payload.clone().ring_automorphism(sigma))
        })
        .map_err(graph)?;
        crate::utils::balanced_sum_family(terms, |lhs, rhs| lhs + rhs).map_err(graph)
    }

    /// The output values of a LUT on a public payload: its constants or its
    /// window of the bound Program data. Withheld constants are rejected.
    pub(super) fn public_lut_entries<'t>(
        &self,
        table: &'t LutTable,
    ) -> Result<crate::rns_bgg::dynamic::LutEntries<'t>, RnsBggError> {
        if !table.has_values() {
            return Err(RnsBggError::Binding(
                "the values of a LUT on a public payload are withheld",
            ));
        }
        crate::rns_bgg::dynamic::lut_entries(table, &self.data)
    }

    pub(super) fn site(&self) -> Result<&LoweringSite, RnsBggError> {
        self.current_site.as_ref().ok_or(RnsBggError::Binding("missing lowering site"))
    }

    /// The encryption's LUT helpers of `level` for `table`'s input layout,
    /// member `i` for its `i`-th automorphism.
    fn lut_helpers(
        &self,
        level: usize,
        table: &LutTable,
        count: usize,
    ) -> Result<super::LutHelperRows, RnsBggError> {
        if let Some(helpers) = &self.root_lut_helpers {
            let (rows, positions) = helpers
                .get(&table.helper_family_key())
                .ok_or(RnsBggError::Binding("missing graph LUT helper rows"))?;
            if positions.len() != count {
                return Err(RnsBggError::Binding("graph LUT helper count differs from layout"));
            }
            return Ok(super::LutHelperRows::Graph {
                rows: rows.clone(),
                positions: positions.clone(),
                level,
            });
        }
        let ring = self.parameters.ring(level)?;
        let columns = self.parameters.component_columns(level)?;
        let key = table.helper_family_key();
        let member = |port: usize| {
            ring.family_artifact_input(
                self.encryption.clone(),
                self.encryption_artifact_name(format!("lut-helper/{level}/{key}.{port}")),
                count,
                (1, columns),
                ArtifactAvailability::Transferred,
            )
        };
        Ok(super::LutHelperRows::Imported(member(0), member(1)))
    }

    fn lut_public_data(&self, level: usize, sigma: Int) -> Result<RnsBggMatrix, RnsBggError> {
        super::public_key::lut_public_matrix(
            self.parameters,
            self.hash_key.clone(),
            self.root_hash_key.clone(),
            level,
            sigma,
        )
    }

    fn rhs_decomposition(
        &self,
        rhs: &RnsBggMatrix,
        evaluation_level: usize,
    ) -> Result<(ColumnDecomposition, ColumnDecomposition), RnsBggError> {
        // Decompose immediately before the RHS action consumes the compact
        // artifact.  The resulting bounded digits are transported to the
        // evaluation ring, but never persisted at the stage boundary.
        let decomposition_level = evaluation_level
            .checked_add(1)
            .ok_or(RnsBggError::Parameters("RHS target level overflow"))?;
        compact_decompose_columns(
            self.parameters,
            evaluation_level,
            decomposition_level,
            rhs.clone(),
        )
    }

    /// The Static material of LUT `lut_id` evaluated at `level`: the one
    /// imported where the Program was bound for a LUT in a family body,
    /// otherwise imported here. A LUT on a public payload reads only the
    /// helpers (`switching` false), so its material may hold no switching
    /// ciphertexts; a private use of such a cached entry imports them in its
    /// own scope, which is the root scope (a private use in a family body
    /// makes the root import complete, see [`Self::import_body_lut_material`]).
    fn lut_material(
        &self,
        level: usize,
        lut_id: crate::program::LutId,
        table: &LutTable,
        switching: bool,
    ) -> Result<super::LutMaterial, RnsBggError> {
        if let Some(material) = self.lut_material.get(&(level, lut_id)) {
            if !switching || !material.0.0.is_empty() {
                return Ok(material.clone());
            }
            let (switching, _) = self.lut_switching(level, lut_id, table)?;
            return Ok((switching, material.1.clone(), material.2.clone()));
        }
        let ring_dimension = self.parameters.level(level)?.ring_dimension() as usize;
        let sigmas = table.branch_automorphisms(ring_dimension).map_err(|_| RnsBggError::Lut)?;
        let switching = if switching {
            self.lut_switching(level, lut_id, table)?.0
        } else {
            (Vec::new(), Int::constant(0))
        };
        let helper = self.lut_helpers(level, table, sigmas.len())?;
        Ok((switching, sigmas, helper))
    }

    /// Import, at root scope, the Static material of every LUT in a family
    /// body (see [`Self::lut_material`]); Dynamic LUTs read setup packages.
    /// One entry serves every use of a LUT at a level, so the uses are
    /// folded first: the entry holds the switching ciphertexts if any use
    /// has a private payload, and only the helpers otherwise.
    pub(super) fn import_body_lut_material(&mut self) -> Result<(), RnsBggError> {
        if self.parameters.rhs_mode() == RhsMode::Dynamic {
            return Ok(());
        }
        let luts = self.program.encryption_inputs().luts().to_vec();
        let mut order = Vec::new();
        let mut uses = BTreeMap::<(usize, crate::program::LutId), bool>::new();
        for (input, lut_id) in self.program.family_body_luts() {
            let level = self.workload.level(input)?;
            let private = self
                .program
                .wire_knowledge(input)
                .map_err(|_| RnsBggError::Binding("LUT input metadata"))? ==
                AttributeKnowledge::PrivatePayload;
            let switching = uses.entry((level, lut_id)).or_insert_with(|| {
                order.push((level, lut_id));
                false
            });
            *switching |= private;
        }
        // Import in body order, once per LUT and level.
        for (level, lut_id) in order {
            let table = luts.get(lut_id.0 as usize).ok_or(RnsBggError::Lut)?;
            let material = self.lut_material(level, lut_id, table, uses[&(level, lut_id)])?;
            self.lut_material.insert((level, lut_id), material);
        }
        Ok(())
    }

    /// The imported compact `B_sigma` switching ciphertexts of one LUT
    /// evaluated at `evaluation_level`, one family per matrix port, with its
    /// automorphism branch indices.
    fn lut_switching(
        &self,
        evaluation_level: usize,
        lut_id: crate::program::LutId,
        table: &LutTable,
    ) -> Result<((Vec<Family<Mat>>, Int), Vec<usize>), RnsBggError> {
        let count = IntExpr::constant(table.material_width());
        let decomposition_level =
            evaluation_level.checked_add(1).ok_or(RnsBggError::Parameters("LUT level overflow"))?;
        let decomposition_ring = self.parameters.ring(decomposition_level)?;
        let input_layout = table.input_layout();
        let ring_dimension = self.parameters.level(evaluation_level)?.ring_dimension() as usize;
        input_layout.validate(ring_dimension).map_err(|_| RnsBggError::Lut)?;
        let target_columns = self
            .parameters
            .lut_output_columns(decomposition_level, table.output_representation())?;
        let sigma_indices =
            table.branch_automorphisms(ring_dimension).map_err(|_| RnsBggError::Lut)?;
        let mut first = Int::constant(0);
        let families = (0..4)
            .map(|port| {
                let (family, start) = material_family(
                    &decomposition_ring,
                    self.ciphertext_production(),
                    self.preprocess_artifact_name(lut_switching_role(
                        evaluation_level,
                        lut_id,
                        input_layout,
                        &format!(".{port}"),
                    )),
                    count.clone(),
                    (1, target_columns),
                    self.material_member.as_ref(),
                );
                first = start;
                family
            })
            .collect::<Vec<_>>();
        Ok(((families, first), sigma_indices))
    }

    /// For a LUT branch with automorphism `sigma` and switching ciphertext
    /// `b_sigma`: the routed input row switched by `b_sigma`, and the
    /// decomposition of the switched public key. The switching decomposition acts on the
    /// routed row and public key in one product each.
    fn lut_branch_action(
        &self,
        input: &RnsBggEncoding,
        b_sigma: RnsBggMatrix,
        sigma: IntExpr,
    ) -> Result<(RnsBggRow, (ColumnDecomposition, ColumnDecomposition)), DslError> {
        let evaluation_level = self.workload.level(input.wire()).map_err(|_| DslError::Schema)?;
        let decomposition_level = evaluation_level.checked_add(1).ok_or(DslError::Schema)?;
        let target_ring =
            self.parameters.ring(decomposition_level).map_err(|_| DslError::Schema)?;
        let switching_decomposition = compact_decompose_columns(
            self.parameters,
            evaluation_level,
            decomposition_level,
            b_sigma.clone(),
        )
        .map_err(|_| DslError::Schema)?;
        let routed = map_matrix(input.public_key.matrix.clone(), |entry| {
            entry.ring_automorphism(sigma.clone())
        });
        let routed_row = (
            input.row.0.clone().ring_automorphism(sigma.clone()),
            input.row.1.clone().ring_automorphism(sigma.clone()),
        );
        let (switched_row, switched_matrix) =
            multiply_row_and_public_by_columns(routed_row, routed, switching_decomposition);
        let switched_public_key = mod_down_public(switched_matrix, &target_ring);
        let switched_key_decomposition = compact_decompose_columns(
            self.parameters,
            evaluation_level,
            decomposition_level,
            switched_public_key,
        )
        .map_err(|_| DslError::Schema)?;
        Ok((switched_row, switched_key_decomposition))
    }

    /// Resolve every declared output once after graph aggregation, exactly
    /// as the public-key lowering does (see
    /// [`RnsBggParameters::output_carrier`]): normalize the key and row
    /// together, then apply the same direct-decoding action to every key
    /// entry and row component.
    pub(super) fn finish_outputs(
        &mut self,
        outputs: Vec<RnsBggEncoding>,
    ) -> Result<Vec<RnsBggEncoding>, RnsBggError> {
        outputs
            .into_iter()
            .map(|output| {
                let level = self.workload.level(output.wire())?;
                let carrier = self.parameters.output_carrier(
                    &self.program,
                    output.wire(),
                    level,
                    self.output_use,
                )?;
                let RnsBggEncoding { public_key, mut row, mut public_payload } = output;
                let mut matrix = public_key.matrix;
                if carrier.level != level {
                    let ring = self.parameters.ring(carrier.level)?;
                    matrix = mod_down_public(matrix, &ring);
                    row = mod_down_encoding(row, &ring);
                    public_payload = public_payload
                        .map(|payload| checked_modulus_convert(payload, &ring))
                        .transpose()?;
                }
                if let Some(weight) = &carrier.action {
                    let action = self.parameters.output_action(carrier.level, weight)?;
                    let act = |entry: Mat| action.clone().right_multiply(entry);
                    matrix = map_matrix(matrix, act);
                    row = map_row(row, act);
                }
                Ok(RnsBggEncoding::new(
                    RnsBggPublicKey::new(public_key.wire, matrix),
                    row,
                    public_payload,
                ))
            })
            .collect()
    }

    fn checked_payload(
        &self,
        wire: WireId,
        payload: Option<Mat>,
    ) -> Result<Option<Mat>, RnsBggError> {
        let public = matches!(
            self.program.wire_knowledge(wire).map_err(|_| RnsBggError::Binding("wire metadata"))?,
            AttributeKnowledge::PublicPayload
        );
        if public != payload.is_some() {
            return Err(RnsBggError::Binding("public payload does not match Program metadata"));
        }
        Ok(payload)
    }
}

impl ExponentLUTProgramLowering for EncodingLowering<'_> {
    type Wire = RnsBggEncoding;
    /// The RHS ciphertext with its reference, which names a Dynamic RHS's
    /// companion keys and encodings.
    type Rhs = (RnsBggMatrix, RhsRef<Int>);
    type Error = RnsBggError;
    fn relabel(&mut self, value: &Self::Wire) -> Result<Self::Wire, Self::Error> {
        let output = self.site()?.output;
        Ok(RnsBggEncoding::new(
            RnsBggPublicKey::new(output, value.public_key.matrix.clone()),
            value.row.clone(),
            value.public_payload.clone(),
        ))
    }
    /// The key, the rows and a public payload are each multiplied by the
    /// plaintext `c` (see the public-key lowering).
    fn mul_small_constant(
        &mut self,
        input: &Self::Wire,
        coefficients: &[i64],
        shift: &IntExpr,
    ) -> Result<Self::Wire, Self::Error> {
        let ring = self.parameters.ring(self.workload.level(input.wire())?)?;
        let multiply =
            |entry: Mat| super::mul_small_constant_entry(&ring, entry, coefficients, shift);
        let output = self.site()?.output;
        let public_key =
            RnsBggPublicKey::new(output, map_matrix(input.public_key.matrix.clone(), multiply));
        let public_payload = input.public_payload.clone().map(multiply);
        let public_payload = self.checked_payload(output, public_payload)?;
        Ok(RnsBggEncoding::new(
            public_key,
            (multiply(input.row.0.clone()), multiply(input.row.1.clone())),
            public_payload,
        ))
    }
    fn add(&mut self, lhs: &Self::Wire, rhs: &Self::Wire) -> Result<Self::Wire, Self::Error> {
        if self.workload.level(lhs.wire())? != self.workload.level(rhs.wire())? {
            return Err(RnsBggError::Binding("Add key level mismatch"));
        }
        let public_payload = match (&lhs.public_payload, &rhs.public_payload) {
            (Some(lhs), Some(rhs)) => Some(lhs.clone() + rhs.clone()),
            (None, None) => None,
            _ => return Err(RnsBggError::Binding("mixed public/private Add")),
        };
        let output = self.site()?.output;
        let public_key = RnsBggPublicKey::new(
            output,
            add_public_matrices(lhs.public_key.matrix.clone(), rhs.public_key.matrix.clone()),
        );
        let public_payload = self.checked_payload(output, public_payload)?;
        Ok(RnsBggEncoding::new(
            public_key,
            add_encoding_rows(lhs.row.clone(), rhs.row.clone()),
            public_payload,
        ))
    }
    fn mul_public(
        &mut self,
        lhs: &Self::Wire,
        rhs: &Self::Wire,
    ) -> Result<Self::Wire, Self::Error> {
        self.mul_public_scaled(lhs, rhs, &crate::program::PublicScale::constant(0))
    }
    fn mul_public_scaled(
        &mut self,
        lhs: &Self::Wire,
        rhs: &Self::Wire,
        scale: &crate::program::PublicScale,
    ) -> Result<Self::Wire, Self::Error> {
        let lhs_knowledge = self
            .program
            .wire_knowledge(lhs.wire())
            .map_err(|_| RnsBggError::Binding("MulPublic LHS metadata"))?;
        let rhs_knowledge = self
            .program
            .wire_knowledge(rhs.wire())
            .map_err(|_| RnsBggError::Binding("MulPublic RHS metadata"))?;
        if lhs_knowledge != AttributeKnowledge::PublicPayload {
            return Err(RnsBggError::Binding("MulPublic LHS must be public"));
        }
        let lhs_level = self.workload.level(lhs.wire())?;
        let rhs_level = self.workload.level(rhs.wire())?;
        let target_level =
            self.parameters.mul_public_target_level(lhs_level, rhs_level, rhs_knowledge)?;
        let target_ring = self.parameters.ring(target_level)?;

        // The public LHS is aligned to the private RHS-owned level. The RHS
        // remains untouched when private; public/public additionally aligns
        // its public carrier to the selected lower modulus.
        let lhs_matrix = apply_public_alignment_matrix(
            self.parameters,
            lhs_level,
            target_level,
            lhs.public_key.matrix.clone(),
        )?;
        let lhs_row =
            apply_public_alignment_row(self.parameters, lhs_level, target_level, lhs.row.clone())?;
        let rhs_matrix = if rhs_knowledge == AttributeKnowledge::PublicPayload {
            apply_public_alignment_matrix(
                self.parameters,
                rhs_level,
                target_level,
                rhs.public_key.matrix.clone(),
            )?
        } else {
            rhs.public_key.matrix.clone()
        };
        let rhs_row = if rhs_knowledge == AttributeKnowledge::PublicPayload {
            apply_public_alignment_row(self.parameters, rhs_level, target_level, rhs.row.clone())?
        } else {
            rhs.row.clone()
        };
        let lhs_payload = checked_modulus_convert(
            lhs.public_payload.clone().ok_or(RnsBggError::Binding("public LHS payload missing"))?,
            &target_ring,
        )?;
        let rhs_payload = rhs
            .public_payload
            .clone()
            .map(|payload| checked_modulus_convert(payload, &target_ring))
            .transpose()?;
        // A scaled product divides the LHS payload by `2^k` inside the decomposition:
        // `c_lhs G^-1(2^-k A_rhs) + 2^-k p_lhs c_rhs`.
        let inverse = self.parameters.public_inverse_scale(target_level, scale)?;
        let (rhs_matrix, lhs_payload) = match inverse {
            Some(weight) => {
                (map_matrix(rhs_matrix, |entry| weight.clone() * entry), weight * lhs_payload)
            }
            None => (rhs_matrix, lhs_payload),
        };
        // One decomposition of the RHS key acts on the LHS row and key.
        let columns =
            compact_decompose_columns(self.parameters, target_level, target_level, rhs_matrix)?;
        let (acted_row, acted_matrix) =
            multiply_row_and_public_by_columns(lhs_row, lhs_matrix, columns);
        let row = add_encoding_rows(
            acted_row,
            (rhs_row.0.clone() * lhs_payload.clone(), rhs_row.1.clone() * lhs_payload.clone()),
        );
        let output = self.site()?.output;
        let public_key = RnsBggPublicKey::new(output, acted_matrix);
        let output_payload = rhs_payload.map(|rhs_payload| lhs_payload * rhs_payload);
        Ok(RnsBggEncoding::new(public_key, row, self.checked_payload(output, output_payload)?))
    }
    fn mul_private(
        &mut self,
        input: &Self::Wire,
        rhs: &Self::Rhs,
    ) -> Result<Self::Wire, Self::Error> {
        if self
            .program
            .wire_knowledge(input.wire())
            .map_err(|_| RnsBggError::Binding("MulPrivate input metadata"))? ==
            AttributeKnowledge::PublicPayload
        {
            return Err(RnsBggError::Binding("RNS-BGG MulPrivate requires a private input"));
        }
        let evaluation_level = self.workload.level(input.wire())?;
        let (ciphertext, reference) = rhs;
        let output = self.site()?.output;
        let target_level = self.workload.level(output)?;
        let target_ring = self.parameters.ring(target_level)?;
        let (row, matrix) = match self.parameters.rhs_mode() {
            RhsMode::Static => multiply_row_and_public_by_columns(
                input.row.clone(),
                input.public_key.matrix.clone(),
                self.rhs_decomposition(ciphertext, evaluation_level)?,
            ),
            // Dynamic: the setup package of the RHS, read at this level.
            RhsMode::Dynamic => self.dynamic_mul(input, ciphertext, reference)?,
        };
        let public_key = RnsBggPublicKey::new(output, mod_down_public(matrix, &target_ring));
        Ok(RnsBggEncoding::new(
            public_key,
            mod_down_encoding(row, &target_ring),
            self.checked_payload(output, None)?,
        ))
    }
    fn lut(&mut self, input: &Self::Wire, table: &LutTable) -> Result<Self::Wire, Self::Error> {
        let public = self
            .program
            .wire_knowledge(input.wire())
            .map_err(|_| RnsBggError::Binding("LUT input metadata"))? ==
            AttributeKnowledge::PublicPayload;
        let lut_id = self.program.lut_id_at(self.site()?.output).map_err(|_| RnsBggError::Lut)?;
        if public &&
            self.decoder_smudge
                .as_ref()
                .is_some_and(|declaration| declaration.smudge().lut() == lut_id)
        {
            return Err(RnsBggError::Binding("a decoder smudge LUT needs a private input"));
        }
        let level = self.workload.level(input.wire())?;
        let output = self.site()?.output;
        if table.automorphism_index().is_some() &&
            (public || self.parameters.rhs_mode() == RhsMode::Dynamic)
        {
            return Err(RnsBggError::Binding("an automorphism table needs a Static private input"));
        }
        let (row, public_key) = match (self.parameters.rhs_mode(), public) {
            (RhsMode::Dynamic, false) => self.dynamic_lut(input, table)?,
            (RhsMode::Dynamic, true) => self.dynamic_public_lut(input, table)?,
            (RhsMode::Static, false) => self.static_lut(input, lut_id, level, table)?,
            (RhsMode::Static, true) => self.static_public_lut(input, lut_id, level, table)?,
        };
        self.finish_lut(input, table, lut_id, level, output, row, public_key)
    }
}

impl EncodingLowering<'_> {
    /// The Static flat LUT of `input`: per automorphism branch, the routed
    /// input switched by its setup-fixed switching ciphertext and the mask
    /// switched by its helper, summed before the one scale-and-round.
    fn static_lut(
        &self,
        input: &RnsBggEncoding,
        lut_id: crate::program::LutId,
        level: usize,
        table: &LutTable,
    ) -> Result<(RnsBggRow, RnsBggMatrix), RnsBggError> {
        let (switching, sigmas, helper) = self.lut_material(level, lut_id, table, true)?;
        let columns = self.parameters.lut_output_columns(
            level.checked_add(1).ok_or(RnsBggError::Parameters("LUT level overflow"))?,
            table.output_representation(),
        )?;
        // Accumulate the branches sequentially, as preprocessing does: the sum
        // and its noise bound equal the balanced tree, while only one branch,
        // including its sampled A_sigma, is resident at a time.
        let evaluation_ring = self.parameters.ring(level)?;
        let zero = evaluation_ring.zero((1, columns));
        let initial =
            ((zero.clone(), zero.clone()), ((zero.clone(), zero.clone()), (zero.clone(), zero)));
        let (switching, first) = switching;
        let selected = if table.is_automorphism_family() {
            Some(self.site()?.indices.last().cloned().ok_or(RnsBggError::Binding(
                "an automorphism family requires an enclosing Program family",
            ))?)
        } else {
            None
        };
        let b_at = |index: Int| {
            let index = selected.clone().map(Int::from).unwrap_or(index);
            let index = first.clone().add(index);
            (
                (switching[0].at(index.clone()), switching[1].at(index.clone())),
                (switching[2].at(index.clone()), switching[3].at(index)),
            )
        };
        let this = &*self;
        let branch = |index: Int, (row_sum, key_sum), b_sigma| {
            let index = selected.clone().map(Int::from).unwrap_or(index);
            let sigma = IntExpr::Select {
                selector: Box::new(index.expression()?),
                branches: sigmas.iter().map(|sigma| IntExpr::constant(*sigma)).collect(),
            };
            let (switched_row, switched_key_decomposition) =
                this.lut_branch_action(input, b_sigma, sigma.clone())?;
            let mask = helper.member(this.parameters, index).map_err(|_| DslError::Schema)?;
            let public_data =
                this.lut_public_data(level, Int::from(sigma)).map_err(|_| DslError::Schema)?;
            let (masked, switched_key) =
                multiply_row_and_public_by_columns(mask, public_data, switched_key_decomposition);
            let row = add_encoding_rows(row_sum, add_encoding_rows(masked, switched_row));
            let public_key = add_public_matrices(key_sum, switched_key);
            Ok::<_, DslError>((row, public_key))
        };
        // Each iteration first reads the next branch's switching ciphertext
        // and carries it to the next iteration, so that load overlaps this
        // branch's work; the last branch runs after the loop.
        let last = table.input_width().checked_sub(1).ok_or(RnsBggError::Lut)?;
        let (row, public_key) = {
            let (sums, b_last) = mxx_dsl::iterate(
                IntExpr::constant(last),
                (initial, b_at(Int::constant(0))),
                |index, (sums, b_sigma)| {
                    let next = b_at(index.clone().add(1usize));
                    Ok((branch(index, sums, b_sigma)?, next))
                },
            )
            .map_err(graph)?;
            branch(Int::constant(last), sums, b_last).map_err(graph)?
        };
        Ok((row, public_key))
    }

    /// The Static LUT of a public `input` (see
    /// [`crate::rns_bgg::public_lut::static_public_lut`]), before the one
    /// ModDown in [`Self::finish_lut`]. Only the helpers are read; there is
    /// no switching ciphertext.
    fn static_public_lut(
        &self,
        input: &RnsBggEncoding,
        lut_id: crate::program::LutId,
        level: usize,
        table: &LutTable,
    ) -> Result<(RnsBggRow, RnsBggMatrix), RnsBggError> {
        let (_, _, helpers) = self.lut_material(level, lut_id, table, false)?;
        let (row, key) = crate::rns_bgg::public_lut::static_public_lut(
            self.parameters,
            self.hash_key.clone(),
            self.root_hash_key.clone(),
            level,
            table,
            self.public_lut_entries(table)?,
            (Some(input.row.clone()), input.public_key.matrix.clone()),
            Some(self.public_lut_payload_input(input, level)?),
            Some(&helpers),
        )?;
        Ok((row.ok_or(RnsBggError::Lut)?, key))
    }

    /// The public payload of a public LUT `input` in the ring of `level`.
    pub(super) fn public_lut_payload_input(
        &self,
        input: &RnsBggEncoding,
        level: usize,
    ) -> Result<Mat, RnsBggError> {
        checked_modulus_convert(
            input
                .public_payload
                .clone()
                .ok_or(RnsBggError::Binding("public LUT input payload missing"))?,
            &self.parameters.ring(level)?,
        )
    }

    /// The common tail of a LUT: a decoder smudge member's transform, the
    /// ModDown of an exponent output to its level, and a public payload.
    #[allow(clippy::too_many_arguments)]
    fn finish_lut(
        &mut self,
        input: &RnsBggEncoding,
        table: &LutTable,
        lut_id: crate::program::LutId,
        level: usize,
        output: WireId,
        row: RnsBggRow,
        public_key: RnsBggMatrix,
    ) -> Result<RnsBggEncoding, RnsBggError> {
        if let Some(declaration) = self.decoder_smudge.clone() &&
            declaration.smudge().lut() == lut_id
        {
            return self.smudge_member(&declaration, level, output, row, public_key);
        }
        let mut public_key = RnsBggPublicKey::new(output, public_key);
        let mut row = row;
        if !self
            .program
            .wire_is_coefficient_output(output)
            .map_err(|_| RnsBggError::Binding("coefficient output metadata"))?
        {
            let target = self.workload.level(output)?;
            let ring = self.parameters.ring(target)?;
            public_key.matrix = mod_down_public(public_key.matrix, &ring);
            row = mod_down_encoding(row, &ring);
        }
        let public_payload = if matches!(
            self.program
                .wire_knowledge(output)
                .map_err(|_| RnsBggError::Binding("wire metadata"))?,
            AttributeKnowledge::PublicPayload
        ) {
            let payload = input
                .public_payload
                .clone()
                .ok_or(RnsBggError::Binding("public LUT input payload missing"))?;
            let payload = self.lut_public_payload(level, payload, table)?;
            let target_level = self.workload.level(output)?;
            Some(checked_modulus_convert(payload, &self.parameters.ring(target_level)?)?)
        } else {
            None
        };
        Ok(RnsBggEncoding::new(public_key, row, self.checked_payload(output, public_payload)?))
    }
}

impl EncodingLowering<'_> {
    /// Finalize the raw (scale-1) coefficient LUT carrier of one decoder smudge member at
    /// `level` once, to `level + 1`, and apply its member transform (see
    /// [`super::smudge_member_action`]). The smudge `Sum` then adds the
    /// transformed members inside the root loop.
    fn smudge_member(
        &self,
        declaration: &DecoderDeclaration,
        level: usize,
        output: WireId,
        row: RnsBggRow,
        public_key: RnsBggMatrix,
    ) -> Result<RnsBggEncoding, RnsBggError> {
        let finalized =
            level.checked_add(1).ok_or(RnsBggError::Parameters("LUT level overflow"))?;
        let ring = self.parameters.ring(finalized)?;
        let member = self
            .site()?
            .indices
            .first()
            .cloned()
            .ok_or(RnsBggError::Binding("a decoder smudge LUT must be a root family member"))?;
        let (action, coefficient) =
            super::smudge_member_action(self.parameters, declaration, member, finalized)?;
        let act = |entry| super::act_on_entry(entry, &action, &coefficient);
        Ok(RnsBggEncoding::new(
            RnsBggPublicKey::new(output, map_matrix(mod_down_public(public_key, &ring), act)),
            map_row(mod_down_encoding(row, &ring), act),
            None,
        ))
    }
}

impl ProgramLoweringContext for EncodingLowering<'_> {
    fn replace_site(&mut self, site: Option<LoweringSite>) -> Option<LoweringSite> {
        std::mem::replace(&mut self.current_site, site)
    }

    fn trace_output(
        &mut self,
        output: WireId,
        indices: &[IntExpr],
        step: &str,
        value: &Self::Wire,
    ) {
        if !crate::program::trace::recording() {
            return;
        }
        let ((k00, k01), (k10, k11)) = &value.public_key.matrix;
        let mut values = vec![
            ("row.0".to_owned(), value.row.0.value_handle().clone()),
            ("row.1".to_owned(), value.row.1.value_handle().clone()),
            ("key.0.0".to_owned(), k00.value_handle().clone()),
            ("key.0.1".to_owned(), k01.value_handle().clone()),
            ("key.1.0".to_owned(), k10.value_handle().clone()),
            ("key.1.1".to_owned(), k11.value_handle().clone()),
        ];
        if let Some(payload) = &value.public_payload {
            values.push(("payload".to_owned(), payload.value_handle().clone()));
        }
        crate::program::trace::push(crate::program::trace::TraceEntry {
            lowering: crate::program::trace::lowering_key(&self.program),
            output: output.0,
            indices: indices.iter().map(|index| format!("{index:?}")).collect(),
            step: step.to_owned(),
            values,
        });
    }
}

impl GraphParallelLowering for EncodingLowering<'_> {
    type SideOutput = Vec<Mat>;
    fn begin_graph_parallel(&mut self, _: &IntExpr, _: &IntExpr) {}
    fn finish_graph_parallel(&mut self) -> Result<Self::SideOutput, Self::Error> {
        Ok(Vec::new())
    }
    fn commit_graph_parallel(&mut self, _: Family<Self::SideOutput>) -> Result<(), Self::Error> {
        Ok(())
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use mxx_backends::{MemoryArtifactStore, backend::poly::cpu_backend};

    #[test]
    fn lut_coefficients_evaluate_values_with_distinct_input_and_output_layouts() {
        let level = DCRTPolyParams::new(16, 1, 17, 2, None, None);
        let parameters = RnsBggParameters::new(vec![level.clone()], 1, 1).unwrap();
        let ring = parameters.ring(0).unwrap();
        let input_layout = ExpLayout { stride_log2: 1, width_log2: 2 };
        let output_layout = ExpLayout { stride_log2: 2, width_log2: 2 };
        let mut graph = DslContext::new("lut-layout-arithmetic");
        let values = [0usize, 1, 3, 2];
        for (role, representation) in [
            crate::program::LutOutputRepresentation::Coefficient,
            crate::program::LutOutputRepresentation::Exponent(output_layout),
        ]
        .into_iter()
        .enumerate()
        {
            for (input, expected) in values.iter().copied().enumerate() {
                let monomial = input_layout.mono(&ring, &BigInt::from(input)).unwrap();
                let mut actual = ring.zero((1, 1));
                for sigma in input_layout.automorphism_indices(16).unwrap() {
                    let coefficient = EncodingLowering::lut_coefficient(
                        &parameters,
                        0,
                        input_layout,
                        representation,
                        IntExpr::constant(sigma),
                        &values,
                    )
                    .unwrap();
                    actual = actual + coefficient * monomial.clone().ring_automorphism(sigma);
                }
                let expected = match representation {
                    crate::program::LutOutputRepresentation::Coefficient => {
                        ring.polynomial([IntExpr::constant(expected)])
                    }
                    crate::program::LutOutputRepresentation::Exponent(layout) => {
                        layout.mono(&ring, &BigInt::from(expected)).unwrap()
                    }
                };
                graph =
                    graph.output(format!("difference-{role}-{input}"), actual - expected).unwrap();
            }
        }
        let mut execution = mxx_backends::authority::CpuExecution::new(cpu_backend([level]));
        let mut store = MemoryArtifactStore::default();
        let result = execute_graph(
            StageGraph::new(graph.build().unwrap(), BTreeMap::new(), BTreeMap::new()),
            &ParamEnv::default(),
            &mut execution,
            &mut store,
            |_| Ok(()),
        )
        .unwrap();
        for name in result.outputs.keys().cloned().collect::<Vec<_>>() {
            let matrix = crate::test_support::full(&result.outputs[&name]);
            assert!(
                matrix
                    .entry(0, 0)
                    .coeffs_biguints()
                    .iter()
                    .all(|value| *value == BigUint::from(0u8)),
                "{name}"
            );
        }
    }

    /// A LUT reads the bit window of its input layout and keeps the exponent
    /// bits above it: `X^(2^s e + N0 q)` maps to `X^(s' T[e] + N0 q)`, for a
    /// window below the ring (`N0 < n`) and one reaching it (`N0 = n`), with
    /// signed inputs and outputs.
    #[test]
    fn lut_coefficients_keep_the_exponent_bits_above_the_window() {
        let level = DCRTPolyParams::new(16, 1, 17, 2, None, None);
        let parameters = RnsBggParameters::new(vec![level.clone()], 1, 1).unwrap();
        let ring = parameters.ring(0).unwrap();
        let exponent = ExpLayout { stride_log2: 0, width_log2: 4 };
        let output_layout = ExpLayout { stride_log2: 0, width_log2: 2 };
        let values = [1usize, 0, 3, 2];
        let mut graph = DslContext::new("lut-window-arithmetic");
        for input_layout in [
            ExpLayout { stride_log2: 1, width_log2: 2 },
            ExpLayout { stride_log2: 2, width_log2: 2 },
        ] {
            let window = 1usize << (input_layout.stride_log2 + input_layout.width_log2);
            let sigmas = input_layout.automorphism_indices(16).unwrap();
            for (e, output) in values.iter().copied().enumerate() {
                for q in 0..32 / window {
                    let m = (e << input_layout.stride_log2) + window * q;
                    let monomial = exponent.mono(&ring, &BigInt::from(m)).unwrap();
                    let mut actual = ring.zero((1, 1));
                    for sigma in &sigmas {
                        let coefficient = EncodingLowering::lut_coefficient(
                            &parameters,
                            0,
                            input_layout,
                            crate::program::LutOutputRepresentation::Exponent(output_layout),
                            IntExpr::constant(*sigma),
                            &values,
                        )
                        .unwrap();
                        actual = actual + coefficient * monomial.clone().ring_automorphism(*sigma);
                    }
                    let expected =
                        exponent.mono(&ring, &BigInt::from(output + window * q)).unwrap();
                    graph = graph
                        .output(format!("difference-{window}-{m}"), actual - expected)
                        .unwrap();
                }
            }
        }
        let mut execution = mxx_backends::authority::CpuExecution::new(cpu_backend([level]));
        let mut store = MemoryArtifactStore::default();
        let result = execute_graph(
            StageGraph::new(graph.build().unwrap(), BTreeMap::new(), BTreeMap::new()),
            &ParamEnv::default(),
            &mut execution,
            &mut store,
            |_| Ok(()),
        )
        .unwrap();
        assert_eq!(result.outputs.len(), 4 * (32 / 8 + 32 / 16));
        for (name, output) in &result.outputs {
            let matrix = crate::test_support::full(output);
            assert!(
                matrix
                    .entry(0, 0)
                    .coeffs_biguints()
                    .iter()
                    .all(|value| *value == BigUint::from(0u8)),
                "{name}"
            );
        }
    }

    #[test]
    fn lut_coefficients_depend_on_values_not_only_width() {
        let level = DCRTPolyParams::new(16, 2, 17, 4, None, None);
        let parameters = RnsBggParameters::new(vec![level], 1, 1).unwrap();
        let constant = EncodingLowering::lut_coefficient(
            &parameters,
            0,
            ExpLayout { stride_log2: 0, width_log2: 1 },
            crate::program::LutOutputRepresentation::Coefficient,
            IntExpr::constant(1),
            &[0, 0],
        )
        .unwrap();
        let identity = EncodingLowering::lut_coefficient(
            &parameters,
            0,
            ExpLayout { stride_log2: 0, width_log2: 1 },
            crate::program::LutOutputRepresentation::Coefficient,
            IntExpr::constant(1),
            &[0, 1],
        )
        .unwrap();
        assert_ne!(constant.flatten(), identity.flatten());
        let declared_layout = EncodingLowering::lut_coefficient(
            &parameters,
            0,
            ExpLayout { stride_log2: 0, width_log2: 1 },
            crate::program::LutOutputRepresentation::Exponent(ExpLayout {
                stride_log2: 1,
                width_log2: 1,
            }),
            IntExpr::constant(1),
            &[0, 1],
        )
        .unwrap();
        assert_ne!(identity.flatten(), declared_layout.flatten());
    }

    #[test]
    fn lowering_lut_path_consumes_table_coefficients() {
        fn lower(
            values: Vec<usize>,
            representation: crate::program::LutOutputRepresentation,
        ) -> RnsBggEncoding {
            let table = LutTable::unary(
                2,
                ExpLayout { stride_log2: 0, width_log2: 1 },
                2,
                values,
                representation,
            )
            .unwrap();
            let mut builder = crate::program::ExponentLutProgramBuilder::new();
            let input = builder.input(AttributeKnowledge::PrivatePayload).unwrap();
            let lut = builder.register_lut(table.clone()).unwrap();
            let output = builder.lut(Operand::Scalar(input), lut).unwrap();
            let program = Arc::new(builder.finish(vec![Operand::Scalar(output)]).unwrap());
            let workload = Arc::new(RnsBggDerivedWorkload::from_program(&program).unwrap());
            let high = DCRTPolyParams::new(16, 2, 17, 4, None, None);
            let low = high.select_modulus(&BigUint::from(high.to_crt().0[0])).unwrap();
            let parameters = RnsBggParameters::new(vec![high, low], 1, 1).unwrap();
            let production = ProductionId {
                spec_hash: mxx_ir_core::artifact::SpecHash([7; 32]),
                execution_nonce: [9; 32],
            };
            let mut lowerer = EncodingLowering {
                encryption_artifact_prefix: None,
                root_lut_helpers: None,
                decoder_hint: None,
                material_member: None,
                parameters: &parameters,
                hash_key: parameters.ring(0).unwrap().bytes_input(super::HASH_KEY_INPUT, 32),
                root_hash_key: None,
                program,
                workload,
                preprocess: production.clone(),
                encryption: production,
                manifests: BTreeMap::new(),
                decoder_smudge: None,
                artifact_prefix: None,
                rhs_companions: BTreeMap::new(),
                lut_material: BTreeMap::new(),
                data: BTreeMap::new(),
                output_use: RnsOutputUse::default(),
                dynamic: None,
                current_site: Some(LoweringSite {
                    output,
                    indices: Vec::new(),
                    ranges: Vec::new(),
                }),
            };
            let ring = parameters.ring(0).unwrap();
            let columns = parameters.component_columns(0).unwrap();
            let value = ring.input("lut-lowering-input", (1, columns));
            let key = RnsBggPublicKey::new(
                input,
                ((value.clone(), value.clone()), (value.clone(), value.clone())),
            );
            let input = RnsBggEncoding::new(key, (value.clone(), value), None);
            <EncodingLowering<'_> as ExponentLUTProgramLowering>::lut(&mut lowerer, &input, &table)
                .unwrap()
        }

        let constant = lower(vec![0, 0], crate::program::LutOutputRepresentation::Coefficient);
        let identity = lower(vec![0, 1], crate::program::LutOutputRepresentation::Coefficient);
        assert_ne!(constant.flatten(), identity.flatten());
        let exponent = lower(
            vec![0, 1],
            crate::program::LutOutputRepresentation::Exponent(ExpLayout {
                stride_log2: 0,
                width_log2: 1,
            }),
        );
        assert_ne!(identity.flatten(), exponent.flatten());
    }

    #[test]
    fn rhs_imports_use_next_level_compact_schema_for_scalar_and_family() {
        let high = DCRTPolyParams::new(16, 2, 17, 4, None, None);
        let low = high.select_modulus(&BigUint::from(high.to_crt().0[0])).unwrap();
        let parameters = RnsBggParameters::new(vec![high, low], 1, 1).unwrap();
        let source_columns = parameters.component_columns(0).unwrap();
        let compact_columns = parameters.component_columns(1).unwrap();
        assert_ne!(source_columns, compact_columns);
        let production = ProductionId {
            spec_hash: mxx_ir_core::artifact::SpecHash([29; 32]),
            execution_nonce: [31; 32],
        };
        let compact_type = parameters.ring(1).unwrap().matrix_type((1, compact_columns));
        let assert_action = |action: &ColumnDecomposition| {
            assert_eq!(action.entries.0.matrix_type(), &compact_type);
            assert_eq!(action.entries.1.matrix_type(), &compact_type);
            assert_eq!(action.ring.as_ref(), parameters.ring(0).unwrap().as_ref());
            assert_eq!(action.digits, parameters.level(1).unwrap().modulus_digits());
            assert_eq!(action.base, 1u64 << parameters.level(1).unwrap().base_bits());
        };
        let consume_action = |action| {
            let row = parameters
                .ring(0)
                .unwrap()
                .zero((1, parameters.level(1).unwrap().modulus_digits()));
            multiply_rows_by_columns(vec![(row.clone(), row)], action).pop().unwrap()
        };
        let lowerer = |program: &Arc<ExponentLutProgram>, output| EncodingLowering {
            encryption_artifact_prefix: None,
            root_lut_helpers: None,
            decoder_hint: None,
            material_member: None,
            parameters: &parameters,
            hash_key: parameters.ring(0).unwrap().bytes_input(super::HASH_KEY_INPUT, 32),
            root_hash_key: None,
            program: Arc::clone(program),
            workload: Arc::new(RnsBggDerivedWorkload::from_program(program).unwrap()),
            preprocess: production.clone(),
            encryption: production.clone(),
            manifests: BTreeMap::new(),
            decoder_smudge: None,
            artifact_prefix: None,
            rhs_companions: BTreeMap::new(),
            lut_material: BTreeMap::new(),
            data: BTreeMap::new(),
            output_use: RnsOutputUse::default(),
            dynamic: None,
            current_site: Some(LoweringSite { output, indices: Vec::new(), ranges: Vec::new() }),
        };
        let assert_compact = |matrix: &RnsBggMatrix| {
            for entry in [&matrix.0.0, &matrix.0.1, &matrix.1.0, &matrix.1.1] {
                assert_eq!(entry.matrix_type(), &compact_type);
            }
        };

        let mut scalar_builder = crate::program::ExponentLutProgramBuilder::new();
        let scalar_input = scalar_builder.input(AttributeKnowledge::PrivatePayload).unwrap();
        let scalar_rhs = scalar_builder.rhs_input().unwrap();
        let scalar_output = scalar_builder
            .mul_private(Operand::Scalar(scalar_input), Operand::Scalar(scalar_rhs))
            .unwrap();
        let scalar_program =
            Arc::new(scalar_builder.finish(vec![Operand::Scalar(scalar_output)]).unwrap());
        let scalar_lowerer = lowerer(&scalar_program, scalar_output);
        let hash_key = scalar_lowerer.hash_key.clone();
        let bindings = import_rhs_bindings(
            &parameters,
            &scalar_program,
            &scalar_lowerer.workload,
            &production,
            None,
            None,
            &hash_key,
            None,
            |role| role,
        )
        .unwrap();
        let [(id, InputBinding::Scalar((scalar_compact, _)))] = bindings.as_slice() else {
            panic!("one scalar RHS binding expected");
        };
        assert_eq!(*id, scalar_rhs);
        assert_compact(scalar_compact);
        let scalar_action = scalar_lowerer.rhs_decomposition(scalar_compact, 0).unwrap();
        assert_action(&scalar_action.0);
        assert_action(&scalar_action.1);
        let scalar_name = format!("rhs/{scalar_rhs:?}");
        let scalar_graph = DslContext::new("rhs-scalar-consumer-schema")
            .transferred_output(scalar_name.clone(), consume_action(scalar_action))
            .unwrap()
            .build()
            .unwrap();
        assert!(scalar_graph.graph.outputs().contains_key(&format!("{scalar_name}.0")));

        let mut family_builder = crate::program::ExponentLutProgramBuilder::new();
        let family_input = family_builder.input(AttributeKnowledge::PrivatePayload).unwrap();
        let family_rhs = family_builder.rhs_family(IntExpr::constant(2)).unwrap();
        let family_products = family_builder
            .parallel(
                crate::program::FamilyRange::full(IntExpr::constant(2)).unwrap(),
                |builder, index| {
                    builder
                        .mul_private(
                            Operand::Scalar(family_input),
                            Operand::Member { family: family_rhs, index },
                        )
                        .map(Operand::Scalar)
                },
            )
            .unwrap();
        let family_output = family_builder.sum(family_products).unwrap();
        let family_program =
            Arc::new(family_builder.finish(vec![Operand::Scalar(family_output)]).unwrap());
        let family_lowerer = lowerer(&family_program, family_output);
        let bindings = import_rhs_bindings(
            &parameters,
            &family_program,
            &family_lowerer.workload,
            &production,
            None,
            None,
            &hash_key,
            None,
            |role| role,
        )
        .unwrap();
        let [(id, InputBinding::Family(family))] = bindings.as_slice() else {
            panic!("one family RHS binding expected");
        };
        assert_eq!(*id, family_rhs);
        // Only the bottom rows are imported, as the port families themselves:
        // no loop reads them.
        assert_eq!(family.bottoms.flatten().len(), 2);
        assert!(family.bottoms.flatten().iter().all(|value| matches!(
            value.node().kind(),
            mxx_ir_core::node::NodeKind::Input { artifact: Some(_), .. }
        )));
        let mut families = OnlineEvalFamilies::new(&parameters);
        let mut member_at = |index: IntExpr| {
            <OnlineEvalFamilies<'_> as crate::program::FamilyExecution<EncodingLowering<'_>>>::rhs_at(
                &mut families,
                family,
                &index,
            )
            .unwrap()
            .0
        };
        let member = member_at(IntExpr::constant(1));
        assert_compact(&member);
        let family_action = family_lowerer.rhs_decomposition(&member, 0).unwrap();
        assert_action(&family_action.0);
        assert_action(&family_action.1);
        let family_name = format!("rhs/{family_rhs:?}/family");
        let family_members = mxx_dsl::parallel(IntExpr::constant(2), |index| {
            family_lowerer
                .rhs_decomposition(&member_at(index.expression()?), 0)
                .map(&consume_action)
                .map_err(|_| DslError::Schema)
        })
        .unwrap();
        let family_graph = DslContext::new("rhs-family-consumer-schema")
            .transferred_output(family_name.clone(), family_members)
            .unwrap()
            .build()
            .unwrap();
        assert!(family_graph.graph.outputs().contains_key(&format!("{family_name}.0")));
    }

    #[test]
    fn mul_public_uses_only_second_payload_and_propagates_public_product() {
        let mut builder = crate::program::ExponentLutProgramBuilder::new();
        let public_wire = builder.input(AttributeKnowledge::PublicPayload).unwrap();
        let private_wire = builder.input(AttributeKnowledge::PrivatePayload).unwrap();
        let output = builder
            .mul_public(Operand::Scalar(public_wire), Operand::Scalar(private_wire))
            .unwrap();
        let program = Arc::new(builder.finish(vec![Operand::Scalar(output)]).unwrap());
        let workload = Arc::new(RnsBggDerivedWorkload::from_program(&program).unwrap());
        let level = DCRTPolyParams::new(16, 2, 17, 4, None, None);
        let parameters = RnsBggParameters::new(vec![level], 1, 1).unwrap();
        let production = ProductionId {
            spec_hash: mxx_ir_core::artifact::SpecHash([19; 32]),
            execution_nonce: [23; 32],
        };
        let mut lowerer = EncodingLowering {
            encryption_artifact_prefix: None,
            root_lut_helpers: None,
            decoder_hint: None,
            material_member: None,
            parameters: &parameters,
            hash_key: parameters.ring(0).unwrap().bytes_input(super::HASH_KEY_INPUT, 32),
            root_hash_key: None,
            program,
            workload,
            preprocess: production.clone(),
            encryption: production.clone(),
            manifests: BTreeMap::new(),
            decoder_smudge: None,
            artifact_prefix: None,
            rhs_companions: BTreeMap::new(),
            lut_material: BTreeMap::new(),
            data: BTreeMap::new(),
            output_use: RnsOutputUse::default(),
            dynamic: None,
            current_site: Some(LoweringSite { output, indices: Vec::new(), ranges: Vec::new() }),
        };
        let ring = parameters.ring(0).unwrap();
        let private_columns =
            parameters.key_component_columns(0, AttributeKnowledge::PrivatePayload).unwrap();
        let public_columns =
            parameters.key_component_columns(0, AttributeKnowledge::PublicPayload).unwrap();
        let private_row = ring.input("mul-public-private-row", (1, private_columns));
        let public_row = ring.input("mul-public-public-row", (1, public_columns));
        let public_payload = ring.input("mul-public-payload", (1, 1));
        let private_key = RnsBggPublicKey::new(
            private_wire,
            (
                (private_row.clone(), private_row.clone()),
                (private_row.clone(), private_row.clone()),
            ),
        );
        let public_key = RnsBggPublicKey::new(
            public_wire,
            ((public_row.clone(), public_row.clone()), (public_row.clone(), public_row.clone())),
        );
        let private =
            RnsBggEncoding::new(private_key, (private_row.clone(), private_row.clone()), None);
        let public = RnsBggEncoding::new(
            public_key.clone(),
            (public_row.clone(), public_row.clone()),
            Some(public_payload.clone()),
        );
        let result = <EncodingLowering<'_> as ExponentLUTProgramLowering>::mul_public(
            &mut lowerer,
            &public,
            &private,
        )
        .unwrap();
        assert!(result.public_payload.is_none());
        let public_with_other_payload = RnsBggEncoding::new(
            public_key.clone(),
            (public.row.0.clone(), public.row.1.clone()),
            Some(ring.input("mul-public-other-payload", (1, 1))),
        );
        let other_result = <EncodingLowering<'_> as ExponentLUTProgramLowering>::mul_public(
            &mut lowerer,
            &public_with_other_payload,
            &private,
        )
        .unwrap();
        assert_ne!(result.row.flatten(), other_result.row.flatten());

        let mut public_builder = crate::program::ExponentLutProgramBuilder::new();
        let public_lhs_wire = public_builder.input(AttributeKnowledge::PublicPayload).unwrap();
        let public_rhs_wire = public_builder.input(AttributeKnowledge::PublicPayload).unwrap();
        let public_output = public_builder
            .mul_public(Operand::Scalar(public_lhs_wire), Operand::Scalar(public_rhs_wire))
            .unwrap();
        let public_program =
            Arc::new(public_builder.finish(vec![Operand::Scalar(public_output)]).unwrap());
        let public_workload =
            Arc::new(RnsBggDerivedWorkload::from_program(&public_program).unwrap());
        let mut public_lowerer = EncodingLowering {
            encryption_artifact_prefix: None,
            root_lut_helpers: None,
            decoder_hint: None,
            material_member: None,
            parameters: &parameters,
            hash_key: parameters.ring(0).unwrap().bytes_input(super::HASH_KEY_INPUT, 32),
            root_hash_key: None,
            program: public_program,
            workload: public_workload,
            preprocess: production.clone(),
            encryption: production,
            manifests: BTreeMap::new(),
            decoder_smudge: None,
            artifact_prefix: None,
            rhs_companions: BTreeMap::new(),
            lut_material: BTreeMap::new(),
            data: BTreeMap::new(),
            output_use: RnsOutputUse::default(),
            dynamic: None,
            current_site: Some(LoweringSite {
                output: public_output,
                indices: Vec::new(),
                ranges: Vec::new(),
            }),
        };
        let lhs_payload = ring.input("mul-public-lhs-payload", (1, 1));
        let rhs_payload = public_payload.clone();
        let public_lhs = RnsBggEncoding::new(
            RnsBggPublicKey::new(
                public_lhs_wire,
                (
                    (public_row.clone(), public_row.clone()),
                    (public_row.clone(), public_row.clone()),
                ),
            ),
            (public_row.clone(), public_row.clone()),
            Some(lhs_payload.clone()),
        );
        let public_rhs = RnsBggEncoding::new(
            RnsBggPublicKey::new(
                public_rhs_wire,
                (
                    (public_row.clone(), public_row.clone()),
                    (public_row.clone(), public_row.clone()),
                ),
            ),
            (public_row.clone(), public_row),
            Some(rhs_payload.clone()),
        );
        let public_result = <EncodingLowering<'_> as ExponentLUTProgramLowering>::mul_public(
            &mut public_lowerer,
            &public_lhs,
            &public_rhs,
        )
        .unwrap();
        let output_payload = public_result.public_payload.expect("public product payload");
        assert_eq!(output_payload.matrix_type(), &ring.matrix_type((1, 1)));
    }

    #[test]
    fn mul_public_aligns_public_carrier_before_private_same_level_action() {
        let mut builder = crate::program::ExponentLutProgramBuilder::new();
        let public_input = builder.input(AttributeKnowledge::PublicPayload).unwrap();
        let private_input = builder.input(AttributeKnowledge::PrivatePayload).unwrap();
        let rhs = builder.rhs_input().unwrap();
        let private_level_one =
            builder.mul_private(Operand::Scalar(private_input), Operand::Scalar(rhs)).unwrap();
        let output = builder
            .mul_public(Operand::Scalar(public_input), Operand::Scalar(private_level_one))
            .unwrap();
        // Also an output, the public input stays at level zero and is aligned.
        let program = Arc::new(
            builder.finish(vec![Operand::Scalar(output), Operand::Scalar(public_input)]).unwrap(),
        );
        let workload = Arc::new(RnsBggDerivedWorkload::from_program(&program).unwrap());
        let high = DCRTPolyParams::new(16, 2, 17, 4, None, None);
        let low = high.select_modulus(&BigUint::from(high.to_crt().0[0])).unwrap();
        let parameters = RnsBggParameters::new(vec![high, low], 1, 1).unwrap();
        let production = ProductionId {
            spec_hash: mxx_ir_core::artifact::SpecHash([41; 32]),
            execution_nonce: [43; 32],
        };
        let mut lowerer = EncodingLowering {
            encryption_artifact_prefix: None,
            root_lut_helpers: None,
            decoder_hint: None,
            material_member: None,
            parameters: &parameters,
            hash_key: parameters.ring(0).unwrap().bytes_input(super::HASH_KEY_INPUT, 32),
            root_hash_key: None,
            program,
            workload,
            preprocess: production.clone(),
            encryption: production,
            manifests: BTreeMap::new(),
            decoder_smudge: None,
            artifact_prefix: None,
            rhs_companions: BTreeMap::new(),
            lut_material: BTreeMap::new(),
            data: BTreeMap::new(),
            output_use: RnsOutputUse::default(),
            dynamic: None,
            current_site: Some(LoweringSite { output, indices: Vec::new(), ranges: Vec::new() }),
        };
        let low_ring = parameters.ring(1).unwrap();
        let high_ring = parameters.ring(0).unwrap();
        let private_columns =
            parameters.key_component_columns(1, AttributeKnowledge::PrivatePayload).unwrap();
        let public_columns =
            parameters.key_component_columns(0, AttributeKnowledge::PublicPayload).unwrap();
        let private_entry = low_ring.input("mul-public-private-level-one", (1, private_columns));
        let public_entry = high_ring.input("mul-public-public-level-zero", (1, public_columns));
        let private_key = RnsBggPublicKey::new(
            private_level_one,
            (
                (private_entry.clone(), private_entry.clone()),
                (private_entry.clone(), private_entry.clone()),
            ),
        );
        let public_key = RnsBggPublicKey::new(
            public_input,
            (
                (public_entry.clone(), public_entry.clone()),
                (public_entry.clone(), public_entry.clone()),
            ),
        );
        let private =
            RnsBggEncoding::new(private_key, (private_entry.clone(), private_entry.clone()), None);
        let public_payload = high_ring.input("mul-public-level-zero-payload", (1, 1));
        let public = RnsBggEncoding::new(
            public_key,
            (public_entry.clone(), public_entry),
            Some(public_payload),
        );
        let result = <EncodingLowering<'_> as ExponentLUTProgramLowering>::mul_public(
            &mut lowerer,
            &public,
            &private,
        )
        .unwrap();
        let expected = low_ring.matrix_type((1, private_columns));
        assert_eq!(result.row.0.matrix_type(), &expected);
        assert_eq!(result.row.1.matrix_type(), &expected);
        for entry in [
            &result.public_key.matrix.0.0,
            &result.public_key.matrix.0.1,
            &result.public_key.matrix.1.0,
            &result.public_key.matrix.1.1,
        ] {
            assert_eq!(entry.matrix_type(), &expected);
        }
        assert!(result.public_payload.is_none());
    }

    #[test]
    fn mul_public_encoding_rows_match_independent_residual_oracle() {
        let mut builder = crate::program::ExponentLutProgramBuilder::new();
        let public_lhs_wire = builder.input(AttributeKnowledge::PublicPayload).unwrap();
        let private_rhs_wire = builder.input(AttributeKnowledge::PrivatePayload).unwrap();
        let public_rhs_wire = builder.input(AttributeKnowledge::PublicPayload).unwrap();
        let private_output = builder
            .mul_public(Operand::Scalar(public_lhs_wire), Operand::Scalar(private_rhs_wire))
            .unwrap();
        let public_output = builder
            .mul_public(Operand::Scalar(public_lhs_wire), Operand::Scalar(public_rhs_wire))
            .unwrap();
        let program = Arc::new(
            builder
                .finish(vec![Operand::Scalar(private_output), Operand::Scalar(public_output)])
                .unwrap(),
        );
        let workload = Arc::new(RnsBggDerivedWorkload::from_program(&program).unwrap());
        let level = DCRTPolyParams::new(16, 2, 17, 4, None, None);
        let parameters = RnsBggParameters::new(vec![level.clone()], 1, 1).unwrap();
        let ring = parameters.ring(0).unwrap();
        let public_columns =
            parameters.key_component_columns(0, AttributeKnowledge::PublicPayload).unwrap();
        let private_columns =
            parameters.key_component_columns(0, AttributeKnowledge::PrivatePayload).unwrap();
        let entry = |columns, index| {
            ring.constant((1, columns), ConstantMatrix::UnitRow { index: IntExpr::constant(index) })
        };
        let lhs_entry = entry(public_columns, 0);
        let private_entry = entry(private_columns, 0);
        let private_entry_alt = private_entry.clone() * IntExpr::constant(2);
        let public_rhs_entry = entry(public_columns, 1);
        let lhs_key = ((lhs_entry.clone(), lhs_entry.clone()), (lhs_entry.clone(), lhs_entry));
        let private_rhs_key = (
            (private_entry.clone(), private_entry_alt.clone()),
            (private_entry_alt.clone(), private_entry),
        );
        let public_rhs_key = (
            (public_rhs_entry.clone(), public_rhs_entry.clone()),
            (public_rhs_entry.clone(), public_rhs_entry),
        );
        let mask = (ring.identity(1), ring.zero((1, 1)));
        let payload = (ring.identity(1), ring.zero((1, 1)));
        let lhs_plaintext = ring.polynomial([IntExpr::constant(2)]);
        let private_plaintext = ring.polynomial([IntExpr::constant(3)]);
        let public_rhs_plaintext = ring.polynomial([IntExpr::constant(5)]);
        let public_gadget = parameters.public_gadget(0).unwrap();
        let state_gadget = parameters.state_gadget(0).unwrap();
        let delta = parameters.scalar(0, parameters.message_scale(0).unwrap()).unwrap();
        let mask_times_key = |key: &RnsBggMatrix| {
            (
                mask.0.clone() * key.0.0.clone() + mask.1.clone() * key.1.0.clone(),
                mask.0.clone() * key.0.1.clone() + mask.1.clone() * key.1.1.clone(),
            )
        };
        let public_signal =
            (mask.0.clone() * public_gadget.clone(), mask.1.clone() * public_gadget.clone());
        let private_signal = (
            payload.0.clone() * state_gadget.clone() * delta.clone() * private_plaintext.clone(),
            payload.1.clone() * state_gadget * delta * private_plaintext,
        );
        let lhs_row = {
            let carrier = mask_times_key(&lhs_key);
            (
                carrier.0 - public_signal.0.clone() * lhs_plaintext.clone(),
                carrier.1 - public_signal.1.clone() * lhs_plaintext.clone(),
            )
        };
        let private_rhs_row = {
            let carrier = mask_times_key(&private_rhs_key);
            (carrier.0 - private_signal.0.clone(), carrier.1 - private_signal.1.clone())
        };
        let public_rhs_row = {
            let carrier = mask_times_key(&public_rhs_key);
            (
                carrier.0 - public_signal.0.clone() * public_rhs_plaintext.clone(),
                carrier.1 - public_signal.1.clone() * public_rhs_plaintext.clone(),
            )
        };
        let mut lowerer = EncodingLowering {
            encryption_artifact_prefix: None,
            root_lut_helpers: None,
            decoder_hint: None,
            material_member: None,
            parameters: &parameters,
            hash_key: parameters.ring(0).unwrap().bytes_input(super::HASH_KEY_INPUT, 32),
            root_hash_key: None,
            program,
            workload,
            preprocess: ProductionId {
                spec_hash: mxx_ir_core::artifact::SpecHash([127; 32]),
                execution_nonce: [129; 32],
            },
            encryption: ProductionId {
                spec_hash: mxx_ir_core::artifact::SpecHash([127; 32]),
                execution_nonce: [129; 32],
            },
            manifests: BTreeMap::new(),
            decoder_smudge: None,
            artifact_prefix: None,
            rhs_companions: BTreeMap::new(),
            lut_material: BTreeMap::new(),
            data: BTreeMap::new(),
            output_use: RnsOutputUse::default(),
            dynamic: None,
            current_site: Some(LoweringSite {
                output: private_output,
                indices: Vec::new(),
                ranges: Vec::new(),
            }),
        };
        let private_result = <EncodingLowering<'_> as ExponentLUTProgramLowering>::mul_public(
            &mut lowerer,
            &RnsBggEncoding::new(
                RnsBggPublicKey::new(public_lhs_wire, lhs_key.clone()),
                lhs_row.clone(),
                Some(lhs_plaintext.clone()),
            ),
            &RnsBggEncoding::new(
                RnsBggPublicKey::new(private_rhs_wire, private_rhs_key.clone()),
                private_rhs_row.clone(),
                None,
            ),
        )
        .unwrap();
        lowerer.current_site =
            Some(LoweringSite { output: public_output, indices: Vec::new(), ranges: Vec::new() });
        let public_result = <EncodingLowering<'_> as ExponentLUTProgramLowering>::mul_public(
            &mut lowerer,
            &RnsBggEncoding::new(
                RnsBggPublicKey::new(public_lhs_wire, lhs_key.clone()),
                lhs_row,
                Some(lhs_plaintext.clone()),
            ),
            &RnsBggEncoding::new(
                RnsBggPublicKey::new(public_rhs_wire, public_rhs_key.clone()),
                public_rhs_row,
                Some(public_rhs_plaintext.clone()),
            ),
        )
        .unwrap();
        let base = 1u64 << level.base_bits();
        let columns = level.modulus_digits();
        let direct_decompose = |matrix: RnsBggMatrix| {
            (
                (matrix.0.0.decompose(base, columns), matrix.0.1.decompose(base, columns)),
                (matrix.1.0.decompose(base, columns), matrix.1.1.decompose(base, columns)),
            )
        };
        let direct_action = |lhs: RnsBggMatrix, rhs: RnsBggDigits| {
            (
                (
                    lhs.0.0.clone().mul_small_rhs(rhs.0.0.clone()) +
                        lhs.0.1.clone().mul_small_rhs(rhs.1.0.clone()),
                    lhs.0.0.mul_small_rhs(rhs.0.1.clone()) + lhs.0.1.mul_small_rhs(rhs.1.1.clone()),
                ),
                (
                    lhs.1.0.clone().mul_small_rhs(rhs.0.0) + lhs.1.1.clone().mul_small_rhs(rhs.1.0),
                    lhs.1.0.mul_small_rhs(rhs.0.1) + lhs.1.1.mul_small_rhs(rhs.1.1),
                ),
            )
        };
        let expected_private_key =
            direct_action(lhs_key.clone(), direct_decompose(private_rhs_key.clone()));
        let expected_public_key =
            direct_action(lhs_key.clone(), direct_decompose(public_rhs_key.clone()));
        let direct_row_action = |row: RnsBggRow, key: RnsBggMatrix| {
            let decomposition = direct_decompose(key);
            (
                row.0.clone().mul_small_rhs(decomposition.0.0) +
                    row.1.clone().mul_small_rhs(decomposition.1.0),
                row.0.mul_small_rhs(decomposition.0.1) + row.1.mul_small_rhs(decomposition.1.1),
            )
        };
        let mask_of = |key: &RnsBggMatrix| mask_times_key(key);
        let public_action_for_private =
            direct_row_action(public_signal.clone(), private_rhs_key.clone());
        let private_rhs_carrier = mask_of(&private_rhs_key);
        let private_expected_signal = (
            public_action_for_private.0 * lhs_plaintext.clone() +
                private_rhs_carrier.0 * -lhs_plaintext.clone() +
                private_signal.0.clone() * lhs_plaintext.clone(),
            public_action_for_private.1 * lhs_plaintext.clone() +
                private_rhs_carrier.1 * -lhs_plaintext.clone() +
                private_signal.1.clone() * lhs_plaintext.clone(),
        );
        let private_residual = (
            private_result.row.0.clone() -
                mask.0.clone() * expected_private_key.0.0 -
                mask.1.clone() * expected_private_key.1.0 +
                private_expected_signal.0.clone(),
            private_result.row.1.clone() -
                mask.0.clone() * expected_private_key.0.1 -
                mask.1.clone() * expected_private_key.1.1 +
                private_expected_signal.1,
        );
        let public_action = direct_row_action(public_signal.clone(), public_rhs_key.clone());
        let public_rhs_carrier = mask_of(&public_rhs_key);
        let public_expected_signal = (
            public_action.0 * lhs_plaintext.clone() - public_rhs_carrier.0 * lhs_plaintext.clone() +
                public_signal.0.clone() * lhs_plaintext * public_rhs_plaintext.clone(),
            public_action.1 * ring.polynomial([IntExpr::constant(2)]) -
                public_rhs_carrier.1 * ring.polynomial([IntExpr::constant(2)]) +
                public_signal.1 * ring.polynomial([IntExpr::constant(2)]) * public_rhs_plaintext,
        );
        let public_residual = (
            public_result.row.0.clone() -
                mask.0.clone() * expected_public_key.0.0 -
                mask.1.clone() * expected_public_key.1.0 +
                public_expected_signal.0,
            public_result.row.1.clone() -
                mask.0.clone() * expected_public_key.0.1 -
                mask.1.clone() * expected_public_key.1.1 +
                public_expected_signal.1,
        );
        let wrong_rhs_key = (
            (private_entry_alt.clone(), private_entry_alt.clone()),
            (private_entry_alt.clone(), private_entry_alt),
        );
        let wrong_key = direct_action(lhs_key, direct_decompose(wrong_rhs_key));
        let wrong_residual = private_result.row.0 -
            mask.0.clone() * wrong_key.0.0 -
            mask.1.clone() * wrong_key.1.0 +
            private_expected_signal.0.clone();
        let graph = DslContext::new("mul-public-encoding-residual-oracle")
            .output("private-residual-0", private_residual.0)
            .unwrap()
            .output("private-residual-1", private_residual.1)
            .unwrap()
            .output("public-residual-0", public_residual.0)
            .unwrap()
            .output("public-residual-1", public_residual.1)
            .unwrap()
            .output("wrong-residual", wrong_residual)
            .unwrap()
            .build()
            .unwrap();
        let mut execution = mxx_backends::authority::CpuExecution::new(cpu_backend([level]));
        let mut store = MemoryArtifactStore::default();
        let result = execute_graph(
            StageGraph::new(graph, BTreeMap::new(), BTreeMap::new()),
            &ParamEnv::default(),
            &mut execution,
            &mut store,
            |_| Ok(()),
        )
        .unwrap();
        for name in
            ["private-residual-0", "private-residual-1", "public-residual-0", "public-residual-1"]
        {
            let matrix = crate::test_support::full(&result.outputs[name]);
            assert!(
                matrix.entry(0, 0).coeffs_biguints().iter().all(|value| value.is_zero()),
                "{name} residual is nonzero: {:?}",
                matrix.entry(0, 0).coeffs_biguints()
            );
        }
        let wrong = crate::test_support::full(&result.outputs["wrong-residual"]);
        assert!(wrong.entry(0, 0).coeffs_biguints().iter().any(|value| !value.is_zero()));
    }

    #[test]
    fn coefficient_finish_outputs_finalizes_the_paired_key_and_row_once() {
        let high = DCRTPolyParams::new(16, 2, 17, 4, None, None);
        let low = high.select_modulus(&BigUint::from(high.to_crt().0[0])).unwrap();
        let parameters = RnsBggParameters::new(vec![high, low], 1, 1).unwrap();
        let mut builder = crate::program::ExponentLutProgramBuilder::new();
        let input = builder.input(AttributeKnowledge::PrivatePayload).unwrap();
        let table = LutTable::unary(
            2,
            ExpLayout { stride_log2: 0, width_log2: 1 },
            2,
            vec![0, 1],
            crate::program::LutOutputRepresentation::Coefficient,
        )
        .unwrap();
        let lut = builder.register_lut(table).unwrap();
        let output = builder.lut(Operand::Scalar(input), lut).unwrap();
        let program = Arc::new(builder.finish(vec![Operand::Scalar(output)]).unwrap());
        let workload = Arc::new(RnsBggDerivedWorkload::from_program(&program).unwrap());
        let production = ProductionId {
            spec_hash: mxx_ir_core::artifact::SpecHash([47; 32]),
            execution_nonce: [53; 32],
        };
        let mut lowerer = EncodingLowering {
            encryption_artifact_prefix: None,
            root_lut_helpers: None,
            decoder_hint: None,
            material_member: None,
            parameters: &parameters,
            hash_key: parameters.ring(0).unwrap().bytes_input(super::HASH_KEY_INPUT, 32),
            root_hash_key: None,
            program,
            workload,
            preprocess: production.clone(),
            encryption: production,
            manifests: BTreeMap::new(),
            decoder_smudge: None,
            artifact_prefix: None,
            rhs_companions: BTreeMap::new(),
            lut_material: BTreeMap::new(),
            data: BTreeMap::new(),
            output_use: RnsOutputUse::default(),
            dynamic: None,
            current_site: Some(LoweringSite { output, indices: Vec::new(), ranges: Vec::new() }),
        };
        assert!(lowerer.program.wire_is_coefficient_output(output).unwrap());
        let source_ring = parameters.ring(0).unwrap();
        let columns = parameters.component_columns(0).unwrap();
        let value = source_ring.input("coefficient-finish", (1, columns));
        let key = RnsBggPublicKey::new(
            output,
            ((value.clone(), value.clone()), (value.clone(), value.clone())),
        );
        let encoding = RnsBggEncoding::new(key, (value.clone(), value), None);
        let finalized = lowerer.finish_outputs(vec![encoding]).unwrap().pop().unwrap();
        use crate::test_support::modulus_of;
        let target_modulus = BigInt::from(parameters.level(1).unwrap().modulus().as_ref().clone());
        assert_eq!(modulus_of(finalized.row.0.matrix_type()), target_modulus);
        assert_eq!(modulus_of(finalized.row.1.matrix_type()), target_modulus);
        for entry in [
            &finalized.public_key.matrix.0.0,
            &finalized.public_key.matrix.0.1,
            &finalized.public_key.matrix.1.0,
            &finalized.public_key.matrix.1.1,
        ] {
            assert_eq!(modulus_of(entry.matrix_type()), target_modulus);
        }
    }

    #[test]
    fn coefficient_lut_level_follows_input_knowledge() {
        // A private coefficient output stays at its level until it is
        // finalized; a public one is a finished encoding at the next level.
        for (knowledge, level) in
            [(AttributeKnowledge::PrivatePayload, 0), (AttributeKnowledge::PublicPayload, 1)]
        {
            let mut builder = crate::program::ExponentLutProgramBuilder::new();
            let input = builder.input(knowledge).unwrap();
            let table = LutTable::unary(
                2,
                ExpLayout { stride_log2: 0, width_log2: 1 },
                2,
                vec![0, 1],
                crate::program::LutOutputRepresentation::Coefficient,
            )
            .unwrap();
            let lut = builder.register_lut(table).unwrap();
            let output = builder.lut(Operand::Scalar(input), lut).unwrap();
            let program = builder.finish(vec![Operand::Scalar(output)]).unwrap();
            let workload = RnsBggDerivedWorkload::from_program(&program).unwrap();
            assert_eq!(workload.level(output).unwrap(), level, "{knowledge:?}");
            assert_eq!(
                program.wire_is_coefficient_output(output).unwrap(),
                knowledge == AttributeKnowledge::PrivatePayload
            );
        }
    }
}

/// The Program wire of an input family, `None` for a stored family.
fn family_wire(family: &OnlineEvalWireFamily) -> Option<crate::program::WireId> {
    match family {
        OnlineEvalWireFamily::Stored(_) => None,
        OnlineEvalWireFamily::Input { wire, .. } | OnlineEvalWireFamily::Graph { wire, .. } => {
            Some(*wire)
        }
    }
}
