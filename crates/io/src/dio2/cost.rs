//! PRF-output invocation accounting for the actual evaluation graph.
//!
//! Deferred CBD and smudge column blocks each lower `N` scalar members. Repeated block reads
//! construct separate producers; eager fresh-secret output is recorded only once. Anchors cover
//! both row components so pruning either one does not erase a surviving invocation. This is an
//! invocation count, not a claim that every retained projection has the same measured cost.

use mxx_dsl::GraphValue;
use mxx_exponent_lut::rns_bgg::RnsBggRow;
use mxx_ir_core::{
    FreezeResolveError, Graph, ParamEnv, ScopedWireRef, ValueHandle, artifact::SpecHash,
    cost::WorkSite,
};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

pub(crate) struct Invocation {
    pub(crate) role: &'static str,
    pub(crate) samples: u128,
    anchors: Vec<ValueHandle>,
}

impl Invocation {
    pub(crate) fn row(role: &'static str, samples: usize, row: &RnsBggRow) -> Self {
        Self { role, samples: samples as u128, anchors: row.flatten() }
    }
}

/// A surviving construction invocation, with the frozen outputs establishing its reachability.
#[derive(Debug, Serialize)]
pub struct RetainedInvocation {
    pub outputs: Vec<ScopedWireRef>,
    pub site: WorkSite,
}

/// Construction-derived work for the exact frozen graph, including lowered recomputation.
/// Counts do not assert equal GPU cost for different retained row projections.
#[derive(Debug, Serialize)]
pub struct EvaluationWork {
    pub ir_version: u32,
    /// Producer-owned predictor parameters; empty only in isolated accounting tests.
    pub model_parameters: BTreeMap<String, usize>,
    pub graph_spec_hash: SpecHash,
    pub invocations: Vec<RetainedInvocation>,
    pub pruned_invocations: usize,
    pub scalar_outputs: BTreeMap<String, u128>,
}

impl EvaluationWork {
    pub(crate) fn resolve(graph: &Graph, invocations: Vec<Invocation>) -> Result<Self, String> {
        let map = graph.producer_map();
        let mut retained = Vec::new();
        let mut pruned = 0;
        for invocation in invocations {
            let mut outputs = BTreeSet::new();
            for anchor in &invocation.anchors {
                match map.resolve_unique(anchor) {
                    Ok(output) => {
                        outputs.insert(output.clone());
                    }
                    Err(FreezeResolveError::Missing) => {}
                    Err(error) => return Err(error.to_string()),
                }
            }
            let Some(first) = outputs.first() else {
                pruned += 1;
                continue;
            };
            if outputs.iter().any(|output| output.scope != first.scope) {
                return Err(
                    "one PRF invocation has outputs in different execution scopes".to_owned()
                );
            }
            let site = WorkSite {
                scope: first.scope.clone(),
                node: first.wire.node,
                event: invocation.role.to_owned(),
                units: invocation.samples,
            };
            retained.push(RetainedInvocation { outputs: outputs.into_iter().collect(), site });
        }
        let sites = retained.iter().map(|invocation| invocation.site.clone()).collect::<Vec<_>>();
        let env = ParamEnv::default();
        let mut counts = graph.execution_work(&env, &sites).map_err(|error| error.to_string())?;
        for role in ["fresh-secret", "cbd", "smudge", "output"] {
            counts.entry(role.to_owned()).or_insert(0);
        }
        Ok(Self {
            ir_version: mxx_ir_core::encoding::IR_VERSION,
            model_parameters: BTreeMap::new(),
            graph_spec_hash: mxx_ir_core::encoding::spec_hash(graph, &env)
                .map_err(|error| error.to_string())?,
            invocations: retained,
            pruned_invocations: pruned,
            scalar_outputs: counts,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mxx_dsl::{DslContext, Ring};

    #[test]
    fn pruned_components_do_not_drop_a_surviving_invocation_or_keep_dead_work() {
        let ring = Ring::new(5, 1, 8);
        let source = ring.input("source", (1, 1));
        let row = (source.clone() + ring.identity(1), source.clone() - ring.identity(1));
        let dead = (source.clone() + source.clone(), source.clone() - source);
        let graph =
            DslContext::new("pruned-row").output("result", row.1.clone()).unwrap().build().unwrap();
        let work = EvaluationWork::resolve(
            &graph.graph,
            vec![Invocation::row("cbd", 8, &row), Invocation::row("smudge", 8, &dead)],
        )
        .unwrap();
        assert_eq!(work.scalar_outputs["cbd"], 8);
        assert_eq!(work.scalar_outputs["smudge"], 0);
        assert_eq!(work.pruned_invocations, 1);
        assert_eq!(work.invocations.len(), 1);
        assert_eq!(work.invocations[0].outputs.len(), 1);
    }
}
