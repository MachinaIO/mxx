"""Scalar model checks; these perform no cryptographic computation or GPU work."""

from copy import deepcopy
from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path
import unittest

from predict_evaluation import IR_VERSION, evaluate_integer, graph_spec_hash, predict, workload_signature


class PredictionTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(Path(__file__).with_name("production-performance-model.json").read_text())

    def test_recorded_production_output_shapes(self):
        result = predict(self.config)
        self.assertEqual(result["dimensions"]["refresh_parts"], 2832)
        self.assertEqual(result["dimensions"]["bucket_width"], 130)
        # The closed formula of the label-hash design (2 (3 + nu + chain + H + blocks) parts),
        # not a timing fit.
        self.assertEqual(result["preprocessed_rhs"]["matrices"], 1301560834485565522360)
        self.assertEqual(result["preprocessed_rhs"]["packed_bytes_per_matrix"], 3635281920)
        self.assertEqual(result["preprocessed_rhs"]["packed_payload_bytes"],
                         4731540569385488844410663731200)
        self.assertEqual(result["total_raw_prf_bits"], 368088471291166720)
        self.assertIsNone(result["prf_compute_hours"])
        self.assertIsNone(result["total_evaluation_hours"])

    def test_weight_one_uses_two_full_coordinate_buckets(self):
        self.config["parameters"].update(
            input_bits=2, ring_dimension=4, crt_depth=6, base_bits=30,
            levels=6, lwr_dimension=1, support_weight=1, input_modulus=4,
            output_modulus=4, smudge_digits=1, helper_count=0, bucket_width=99, chain_bits=8,
        )
        result = predict(self.config)
        self.assertEqual(result["dimensions"]["buckets"], 2)
        self.assertEqual(result["dimensions"]["bucket_width"], 2)
        self.assertEqual(result["dimensions"]["refresh_parts"], 28)
        self.assertEqual(result["prf_outputs"],
                         {"fresh-secret": 4, "cbd": 1344, "smudge": 8064, "output": 4})
        self.assertEqual(result["total_raw_prf_bits"], 18832)

    def test_single_step_has_only_final_output_noise(self):
        self.config["parameters"]["input_bits"] = 1
        result = predict(self.config)
        self.assertEqual(result["prf_outputs"],
                         {"fresh-secret": 0, "cbd": 0, "smudge": 0, "output": 64487424})
        self.assertEqual(result["total_raw_prf_bits"], 322437120)

    def test_repetitions_scale_but_do_not_change_calibration_shape(self):
        before = predict(self.config)
        self.config["parameters"]["input_bits"] = 219
        after = predict(self.config)
        self.assertEqual(before["workload_signature"], after["workload_signature"])
        for role in ("fresh-secret", "cbd", "smudge"):
            self.assertEqual(after["prf_outputs"][role], 2 * before["prf_outputs"][role])
        self.assertEqual(after["prf_outputs"]["output"], before["prf_outputs"]["output"])

    def test_chunk_choices_affect_storage_not_selected_path(self):
        self.config["parameters"]["input_bits"] = 220
        self.config["parameters"]["eval_chunk_bits"] = 2
        result = predict(self.config)
        original = json.loads(Path(__file__).with_name("production-performance-model.json").read_text())
        reference = predict(original)
        self.assertEqual(result["prf_outputs"], reference["prf_outputs"])
        self.assertEqual(result["preprocessed_rhs"]["matrices"],
                         2 * reference["preprocessed_rhs"]["matrices"])

    def calibration(self):
        return {
            "workload_signature": workload_signature(self.config["parameters"]),
            "scope": "prf-role-compute", "hardware": "unit-test synthetic device",
            "source_commit": "unit-test", "execution_configuration": "synthetic rates",
            "evidence": "unit-test only; not a measurement",
            "raw_bits_per_hour": {"fresh-secret": "100", "cbd": "200",
                                  "smudge": "400", "output": "800"},
        }

    def test_weighted_rates_and_explicit_overheads(self):
        self.config["calibration"] = self.calibration()
        result = predict(self.config)
        # Distinct per-role rates must not be replaced by a single average rate.
        expected = sum(Decimal(bits) / Decimal(self.config["calibration"]["raw_bits_per_hour"][role])
                       for role, bits in result["raw_prf_bits"].items())
        self.assertEqual(Decimal(result["prf_compute_hours"]), expected)
        self.assertIsNone(result["total_evaluation_hours"])
        self.config.update(non_prf_compute_hours="2", artifact_io_hours="3")
        self.assertEqual(Decimal(predict(self.config)["total_evaluation_hours"]), expected + 5)

    def test_exact_fraction_is_preserved_for_repeating_decimal_hours(self):
        self.config["parameters"]["input_bits"] = 1
        self.config["calibration"] = self.calibration()
        self.config["calibration"]["raw_bits_per_hour"]["output"] = "3"
        result = predict(self.config)
        exact = result["prf_compute_hours_exact"]
        self.assertEqual(Fraction(exact["numerator"], exact["denominator"]),
                         Fraction(result["total_raw_prf_bits"], 3))

    def test_reject_changed_shape_and_invalid_rates(self):
        self.config["calibration"] = self.calibration()
        changed = deepcopy(self.config)
        changed["parameters"]["ring_dimension"] *= 2
        with self.assertRaisesRegex(ValueError, "signature"):
            predict(changed)
        for rate in ("0", "-1", "NaN", "Infinity"):
            self.config["calibration"]["raw_bits_per_hour"]["smudge"] = rate
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                predict(self.config)

    def test_reject_partial_chunks_and_invalid_prf_parameters(self):
        for key, value in (("eval_chunk_bits", 3), ("output_modulus", 3),
                           ("input_modulus", 524288), ("base_bits", 0)):
            config = deepcopy(self.config)
            config["parameters"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                predict(config)


class ExecutionPredictionTests(unittest.TestCase):
    """Small structural graphs exercise reuse, calls and actual loop multiplicities."""

    @staticmethod
    def constant(value):
        return {"tag": "Const", "value": str(value)}

    @staticmethod
    def node(index, tag="ConstantInt", value="0"):
        return {"id": index, "arguments": [], "kind": {"tag": tag, "value": value},
                "output_types": [{"tag": "ConstantInt"}]}

    @staticmethod
    def scope(identity, nodes):
        return {"id": identity, "scope": {"inputs": [], "nodes": nodes,
                "outputs": [{"node": len(nodes) - 1, "port": 0}]}}

    def setUp(self):
        self.config = {"parameters": dict(
            input_bits=2, eval_chunk_bits=1, ring_dimension=8, crt_depth=5,
            crt_bits=50, base_bits=10, levels=6, lwr_dimension=1,
            support_weight=1, input_modulus=4, output_modulus=4,
            bucket_width=0, smudge_digits=1, helper_count=0, chain_bits=8)}
        root = {"tag": "Root"}
        subgraph = {"tag": "Subgraph", "value": {"canonical_name": "reused"}}
        body = {"tag": "ParallelBody", "value": {"parent": subgraph, "owner": 0}}
        self.graph = {"ring_table": [], "graph": {
            "name": "test execution", "parameters": [], "real_constants": {},
            "effect_roots": [], "outputs": {"result": {"availability": None,
                                                       "value": {"node": 2, "port": 0}}},
            "scopes": [
                self.scope(root, [self.node(0)] + [self.node(i, "SubgraphCall", {
                    "definition": "reused", "bindings": [["length", self.constant(i + 1)]],
                }) for i in (1, 2)]),
                self.scope(subgraph, [self.node(0, "ParallelLoop", {
                    "count": {"tag": "Var", "value": "length"}, "index_slot": 0,
                    "bindings": [],
                })]),
                self.scope(body, [self.node(0)]),
            ],
        }}
        self.work = {"ir_version": IR_VERSION, "model_parameters": deepcopy(self.config["parameters"]),
                     "pruned_invocations": 1,
                     "invocations": [self.invocation(root, 0, "cbd"),
                                     self.invocation(body, 0, "cbd")],
                     "scalar_outputs": {"fresh-secret": 0, "cbd": 48, "smudge": 0, "output": 0}}
        self.rehash()

    @staticmethod
    def invocation(scope, node, role):
        return {"outputs": [{"scope": scope, "wire": {"node": node, "port": 0}}],
                "site": {"scope": scope, "node": node, "event": role, "units": 8}}

    def rehash(self):
        self.work["graph_spec_hash"] = list(bytes.fromhex(graph_spec_hash(self.graph)))

    def predict(self):
        return predict(self.config, execution_work=self.work, evaluation_graph=self.graph)

    def test_recounts_reused_producer_and_repeated_bound_calls(self):
        result = self.predict()
        self.assertEqual(result["count_basis"], "verified-execution")
        # Root producer once, same named body executed for 2 + 3 iterations.
        self.assertEqual(result["prf_outputs"]["cbd"], 8 * (1 + 2 + 3))
        logical = predict(self.config)
        self.assertEqual(result["preprocessed_rhs"], logical["preprocessed_rhs"])
        self.assertEqual(result["logical_prf_outputs"], logical["prf_outputs"])
        self.assertNotEqual(result["prf_outputs"], result["logical_prf_outputs"])

    def test_index_dependent_nested_loop_and_zero_iteration(self):
        outer = self.graph["graph"]["scopes"][2]
        outer_id = outer["id"]
        child = {"tag": "SequentialBody", "value": {"parent": outer_id, "owner": 0}}
        outer["scope"]["nodes"] = [self.node(0, "SequentialLoop", {
            "count": {"tag": "LoopIndex", "value": 0}, "index_slot": 1, "bindings": [],
        })]
        self.graph["graph"]["scopes"].append(self.scope(child, [self.node(0)]))
        self.work["invocations"][1] = self.invocation(child, 0, "cbd")
        # For outer counts 2 and 3: (0+1) + (0+1+2), plus root.
        self.work["scalar_outputs"]["cbd"] = 40
        self.rehash()
        self.assertEqual(self.predict()["prf_outputs"]["cbd"], 40)

    def test_parameter_and_graph_changes_are_rejected(self):
        self.config["parameters"]["input_bits"] = 3
        with self.assertRaisesRegex(ValueError, "model_parameters"):
            self.predict()
        self.config["parameters"]["input_bits"] = 2
        self.graph["graph"]["name"] = "changed graph"
        with self.assertRaisesRegex(ValueError, "graph_spec_hash"):
            self.predict()

    def test_rejects_unversioned_or_unpaired_execution_data(self):
        with self.assertRaisesRegex(ValueError, "together"):
            predict(self.config, execution_work=self.work)
        del self.work["ir_version"]
        with self.assertRaisesRegex(ValueError, "ir_version"):
            self.predict()

    def test_rejects_tampered_counts_missing_anchors_and_duplicate_ownership(self):
        original = deepcopy(self.work)
        self.work["scalar_outputs"]["cbd"] += 1
        with self.assertRaisesRegex(ValueError, "scalar_outputs"):
            self.predict()
        self.work = deepcopy(original)
        self.work["invocations"][0]["outputs"][0]["wire"]["port"] = 10
        with self.assertRaisesRegex(ValueError, "frozen output"):
            self.predict()
        self.work = deepcopy(original)
        self.work["invocations"].append(deepcopy(self.work["invocations"][0]))
        with self.assertRaisesRegex(ValueError, "duplicate work"):
            self.predict()

    def test_unsupported_cost_expression_is_not_assumed_constant(self):
        self.graph["graph"]["scopes"][1]["scope"]["nodes"][0]["kind"]["value"]["count"] = {
            "tag": "RingCrtDepth", "value": 0}
        self.rehash()
        with self.assertRaisesRegex(ValueError, "unsupported cost integer"):
            self.predict()

    def test_call_bindings_are_evaluated_in_parent_environment(self):
        call = self.graph["graph"]["scopes"][0]["scope"]["nodes"][1]["kind"]["value"]
        call["bindings"].append(["other", {"tag": "Var", "value": "length"}])
        self.rehash()
        with self.assertRaisesRegex(ValueError, "unbound integer parameter length"):
            self.predict()

    def test_zero_loop_skips_child_work(self):
        self.graph["graph"]["scopes"][1]["scope"]["nodes"][0]["kind"]["value"]["count"] = self.constant(0)
        self.work["scalar_outputs"]["cbd"] = 8
        self.rehash()
        self.assertEqual(self.predict()["prf_outputs"]["cbd"], 8)

    def test_actual_calibration_pins_execution_and_projection(self):
        before = self.predict()
        self.config["calibration"] = {
            "workload_signature": before["workload_signature"],
            "scope": "retained-evaluation-prf-role-compute",
            "execution_signature": before["execution_work"]["execution_signature"],
            "projection_contract": "synthetic retained row projection, including recomputation",
            "hardware": "synthetic", "source_commit": "synthetic",
            "execution_configuration": "synthetic", "evidence": "unit test only",
            "raw_bits_per_hour": {"cbd": "7"},
        }
        exact = self.predict()["prf_compute_hours_exact"]
        self.assertEqual(Fraction(exact["numerator"], exact["denominator"]), Fraction(96, 7))
        self.config["calibration"]["execution_signature"] = "old graph"
        with self.assertRaisesRegex(ValueError, "execution_signature"):
            self.predict()
        self.config["calibration"]["execution_signature"] = before["execution_work"]["execution_signature"]
        del self.config["calibration"]["projection_contract"]
        with self.assertRaisesRegex(ValueError, "projection_contract"):
            self.predict()
        self.config["calibration"]["scope"] = "prf-role-compute"
        with self.assertRaisesRegex(ValueError, "retained-evaluation"):
            self.predict()

    def test_signed_exact_integer_semantics(self):
        def expression(tag, left, right):
            return {"tag": tag, "value": [self.constant(left), self.constant(right)]}
        self.assertEqual(evaluate_integer(expression("FloorDiv", -5, 2), {}, {}), -3)
        self.assertEqual(evaluate_integer(expression("Rem", -5, 2), {}, {}), 1)
        self.assertEqual(evaluate_integer(expression("RoundDiv", -5, 2), {}, {}), -2)
        with self.assertRaisesRegex(ValueError, "inexact"):
            evaluate_integer(expression("Div", 5, 2), {}, {})


if __name__ == "__main__":
    unittest.main()
