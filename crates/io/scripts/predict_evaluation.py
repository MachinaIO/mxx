#!/usr/bin/env python3
"""Count DIO2 declared or verified execution PRF outputs and apply compatible rates.

This is a scalar workload model, not a GPU planner or a security/noise validator.
See crates/io/DIO2-PERFORMANCE-MODEL.md for the measurement contract and limits.
"""

import argparse
from decimal import Decimal, localcontext
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path


ROLES = ("fresh-secret", "cbd", "smudge", "output")
PARAMETERS = (
    "input_bits", "eval_chunk_bits", "ring_dimension", "crt_depth", "crt_bits",
    "base_bits", "levels", "lwr_dimension", "support_weight", "input_modulus",
    "output_modulus", "bucket_width", "smudge_digits", "helper_count", "chain_bits",
)
IR_VERSION = 11
MAX_INDEX_DEPENDENT_ITERATIONS = 100_000


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode()


def graph_spec_hash(graph, ir_version=IR_VERSION):
    """The Rust encoding::spec_hash contract for EvaluationWork's empty ParamEnv."""
    return hashlib.sha256(canonical_json({
        "ir_version": ir_version, "graph": graph,
        "integer_bindings": {}, "real_bindings": {},
    })).hexdigest()


class MissingLoopIndex(ValueError):
    def __init__(self, slot):
        super().__init__(f"unbound loop index {slot}")
        self.slot = slot


def evaluate_integer(expr, parameters, indices):
    """Exact supported IntExpr semantics; unsupported ring expressions fail closed."""
    tag, value = expr["tag"], expr.get("value")
    if tag == "Const":
        if not isinstance(value, str) or str(int(value)) != value:
            raise ValueError("noncanonical integer constant")
        return int(value)
    if tag == "Var":
        if value not in parameters:
            raise ValueError(f"unbound integer parameter {value}")
        return parameters[value]
    if tag == "LoopIndex":
        if value not in indices:
            raise MissingLoopIndex(value)
        return indices[value]
    if tag == "Select":
        index = evaluate_integer(value["selector"], parameters, indices)
        if not 0 <= index < len(value["branches"]):
            raise ValueError("integer selector out of range")
        return evaluate_integer(value["branches"][index], parameters, indices)
    if tag == "Log2Ceil":
        number = evaluate_integer(value, parameters, indices)
        if number < 1:
            raise ValueError("Log2Ceil needs a positive argument")
        return (number - 1).bit_length()
    if tag not in ("Add", "Sub", "Mul", "Div", "FloorDiv", "Rem", "RoundDiv"):
        raise ValueError(f"unsupported cost integer expression {tag}")
    left, right = (evaluate_integer(item, parameters, indices) for item in value)
    if tag == "Add":
        return left + right
    if tag == "Sub":
        return left - right
    if tag == "Mul":
        return left * right
    if right == 0:
        raise ValueError("division by zero in cost expression")
    if tag == "Div" and left % right:
        raise ValueError("inexact division in cost expression")
    if tag in ("Div", "FloorDiv"):
        return left // right
    if tag == "Rem":
        return left % right
    if right < 0:
        raise ValueError("RoundDiv needs a positive denominator")
    return (2 * left + right) // (2 * right)


def verify_execution_work(work, graph, parameters):
    """Recount producer-owned sites in the exact graph; do not trust reported totals.

    The producer owns the application meaning and coverage of sites and parameters.
    This check verifies identity, retained anchors and structural execution multiplicity;
    it does not prove PRF coverage, validate Rust graph semantics, or measure a backend.
    """
    if work.get("ir_version") != IR_VERSION:
        raise ValueError("execution work has an unsupported or missing ir_version")
    if work.get("model_parameters") != parameters:
        raise ValueError("execution work model_parameters do not match predictor parameters")
    dimensions(work["model_parameters"])
    recorded_hash = work["graph_spec_hash"]
    if (not isinstance(recorded_hash, list) or len(recorded_hash) != 32 or
            any(type(byte) is not int or not 0 <= byte <= 255 for byte in recorded_hash)):
        raise ValueError("invalid graph_spec_hash")
    digest = graph_spec_hash(graph, work["ir_version"])
    if bytes(recorded_hash).hex() != digest:
        raise ValueError("execution work graph_spec_hash does not match the frozen graph")
    frozen = graph["graph"]
    if frozen["parameters"]:
        raise ValueError("execution work requires a closed graph with empty ParamEnv")
    scopes = {}
    for entry in frozen["scopes"]:
        key = canonical_json(entry["id"])
        if key in scopes:
            raise ValueError("duplicate frozen scope")
        nodes = entry["scope"]["nodes"]
        if any(type(node["id"]) is not int or node["id"] != i
               for i, node in enumerate(nodes)):
            raise ValueError("noncanonical frozen node ids")
        scopes[key] = entry
    weights = {}
    for invocation in work["invocations"]:
        site, outputs = invocation["site"], invocation["outputs"]
        key, node = canonical_json(site["scope"]), site["node"]
        if key not in scopes or type(node) is not int or not 0 <= node < len(scopes[key]["scope"]["nodes"]):
            raise ValueError("work site has no frozen producer")
        role, units = site["event"], site["units"]
        if role not in ROLES or type(units) is not int or not 0 < units < 2 ** 128:
            raise ValueError("invalid work event or units")
        identity = (key, node, role)
        if identity in weights:
            raise ValueError("duplicate work event ownership")
        weights[identity] = units
        if not outputs or outputs[0]["wire"]["node"] != node:
            raise ValueError("work site is not its retained anchor")
        seen = set()
        for output in outputs:
            ref = output["wire"]
            if canonical_json(output["scope"]) != key:
                raise ValueError("invocation anchors span different scopes")
            producer, port = ref["node"], ref["port"]
            nodes = scopes[key]["scope"]["nodes"]
            if (type(producer) is not int or not 0 <= producer < len(nodes) or
                    type(port) is not int or not 0 <= port < len(nodes[producer]["output_types"])):
                raise ValueError("invocation anchor is not a frozen output")
            if (producer, port) in seen:
                raise ValueError("duplicate invocation anchor")
            seen.add((producer, port))
    if type(work["pruned_invocations"]) is not int or work["pruned_invocations"] < 0:
        raise ValueError("invalid pruned invocation count")

    memo, active = {}, set()
    enumerated = 0

    def bind(parent, indices, bindings):
        child = dict(parent)
        # Rust evaluates every binding in the parent, not in earlier bindings.
        for name, expression in bindings:
            child[name] = evaluate_integer(expression, parent, indices)
        return child

    def count_scope(scope_id, env, indices):
        nonlocal enumerated
        key = canonical_json(scope_id)
        cache_key = (key, tuple(sorted(env.items())), tuple(sorted(indices.items())))
        if cache_key in memo:
            return memo[cache_key]
        if key in active:
            raise ValueError("recursive frozen scopes are unsupported")
        if key not in scopes:
            raise ValueError("missing structural child scope")
        active.add(key)
        result = dict.fromkeys(ROLES, 0)

        def add(inner, times=1):
            for role in ROLES:
                result[role] += inner[role] * times
                if result[role] >= 2 ** 128:
                    raise ValueError("execution work exceeds Rust u128 counts")

        try:
            for node in scopes[key]["scope"]["nodes"]:
                for role in ROLES:
                    units = weights.get((key, node["id"], role), 0)
                    if units:
                        add({r: units if r == role else 0 for r in ROLES})
                tag, payload = node["kind"]["tag"], node["kind"].get("value")
                if tag == "SubgraphCall":
                    child = {"tag": "Subgraph", "value": {"canonical_name": payload["definition"]}}
                    add(count_scope(child, bind(env, indices, payload["bindings"]), indices))
                elif tag in ("ParallelLoop", "SequentialLoop"):
                    iterations = evaluate_integer(payload["count"], env, indices)
                    if iterations < 0:
                        raise ValueError("negative loop count")
                    if iterations == 0:
                        continue
                    child = {"tag": "ParallelBody" if tag == "ParallelLoop" else "SequentialBody",
                             "value": {"parent": scope_id, "owner": node["id"]}}
                    slot = payload["index_slot"]
                    abstract = {s: i for s, i in indices.items() if s != slot}
                    try:
                        # An absent index cannot influence any evaluated bound/binding.
                        inner = count_scope(child, bind(env, abstract, payload["bindings"]), abstract)
                    except MissingLoopIndex as error:
                        if error.slot != slot:
                            raise
                        enumerated += iterations
                        if enumerated > MAX_INDEX_DEPENDENT_ITERATIONS:
                            raise ValueError("index-dependent work exceeds verification enumeration limit")
                        for index in range(iterations):
                            loop_env = dict(indices)
                            loop_env[slot] = index
                            add(count_scope(child, bind(env, loop_env, payload["bindings"]), loop_env))
                    else:
                        add(inner, iterations)
        finally:
            active.remove(key)
        memo[cache_key] = result
        return result

    counts = count_scope({"tag": "Root"}, {}, {})
    reported = work["scalar_outputs"]
    if (set(reported) != set(ROLES) or any(type(v) is not int or v < 0 for v in reported.values())
            or reported != counts):
        raise ValueError("reported scalar_outputs disagree with frozen graph execution")
    signature = hashlib.sha256(canonical_json({
        "graph_spec_hash": digest, "invocations": work["invocations"],
        "model_parameters": parameters,
    })).hexdigest()
    return counts, {"graph_spec_hash": digest, "execution_signature": signature,
                    "retained_invocations": len(work["invocations"]),
                    "pruned_invocations": work["pruned_invocations"],
                    "verification": "exact graph hash, retained anchors and structural recount"}


def power_of_two(value):
    return value > 0 and value & (value - 1) == 0


def dimensions(parameters):
    """Mirror DIO2 columns/labels/refresh_parts and PrfSettings::parameters."""
    if set(parameters) != set(PARAMETERS):
        raise ValueError(f"parameters must contain exactly: {', '.join(PARAMETERS)}")
    for key, value in parameters.items():
        minimum = 0 if key in ("bucket_width", "helper_count") else 1
        if type(value) is not int or value < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    p = parameters
    if p["input_bits"] % p["eval_chunk_bits"]:
        raise ValueError("input_bits must be divisible by eval_chunk_bits (no implicit padding)")
    n, q, out = p["ring_dimension"], p["input_modulus"], p["output_modulus"]
    if not all(map(power_of_two, (n, q, out))) or q < 4 or out < 4:
        raise ValueError("N, Q, P must be powers of two, with Q and P >= 4")
    if q > 2 * n or out > n or q % out:
        raise ValueError("require Q <= 2N, P <= N and P dividing Q")
    if p["support_weight"] > p["lwr_dimension"] or p["levels"] < 3:
        raise ValueError("require support_weight <= lwr_dimension and levels >= 3")
    columns = p["crt_depth"] * ((p["crt_bits"] + p["base_bits"] - 1) // p["base_bits"])
    anchor_columns = 2 * (columns + 2)
    # The labels A_i[:, 0] and the chain value h_i of the label hash (spec section 6.4).
    parts = 2 * (3 + p["lwr_dimension"] + p["chain_bits"] + p["helper_count"]
                 + (anchor_columns + 2 * columns - 1) // (2 * columns))
    if p["support_weight"] == 1:
        buckets, width = 2, p["lwr_dimension"] + 1
    else:
        buckets = p["support_weight"] + 3
        mean = 3 * p["lwr_dimension"] / buckets
        width = p["bucket_width"] or max(2, math.ceil(mean + 4 * math.sqrt(mean)) + 1)
    return dict(steps=p["input_bits"] // p["eval_chunk_bits"], columns=columns,
                refresh_parts=parts, buckets=buckets,
                bucket_width=width, raw_bits_per_output=out.bit_length() - 1)


def workload_signature(parameters):
    """Exclude repetition counts, retain parameters and derived PRF execution shapes."""
    d = dimensions(parameters)
    shape = {key: parameters[key] for key in PARAMETERS
             if key not in ("input_bits", "bucket_width")}
    shape["bucket_width"] = d["bucket_width"]
    return hashlib.sha256(json.dumps(shape, sort_keys=True).encode()).hexdigest()


def positive_decimal(value, name, allow_zero=False):
    result = Decimal(str(value))
    if not result.is_finite() or result < 0 or (not allow_zero and result == 0):
        raise ValueError(f"{name} must be finite and {'nonnegative' if allow_zero else 'positive'}")
    return result


def predict(config, *, execution_work=None, evaluation_graph=None):
    """Use verified execution counts when supplied, otherwise declared logical counts."""
    if (execution_work is None) != (evaluation_graph is None):
        raise ValueError("execution work and evaluation graph must be supplied together")
    p = config["parameters"]
    d = dimensions(p)
    n, r, w = p["ring_dimension"], d["refresh_parts"], d["columns"]
    refreshes = d["steps"] - 1
    counts = {
        "fresh-secret": refreshes * n,
        "cbd": refreshes * r * w * n,
        "smudge": refreshes * r * p["crt_depth"] * w * p["smudge_digits"] * n,
        "output": p["smudge_digits"] * n,
    }
    logical_counts = counts.copy()
    choices = 1 << p["eval_chunk_bits"]
    rhs_per_output = 2 * d["buckets"] * d["bucket_width"]
    # Includes the ordinary RHS pair per step/choice, as in the exported output types.
    rhs_count = choices * (sum(logical_counts.values()) * rhs_per_output + 2 * d["steps"])
    matrix_bytes = w * p["crt_depth"] * ((n * p["crt_bits"] + 7) // 8)
    execution = None
    if execution_work is not None:
        counts, execution = verify_execution_work(execution_work, evaluation_graph, p)
    bits = {role: count * d["raw_bits_per_output"] for role, count in counts.items()}
    result = {
        "scope": ("one full input evaluation; retained PRF invocation work in the supplied frozen graph"
                  if execution else "one full input evaluation; declared logical PRF outputs only"),
        "count_basis": "verified-execution" if execution else "declared-logical",
        "dimensions": d,
        "workload_signature": workload_signature(p),
        "logical_prf_outputs": logical_counts,
        "prf_outputs": counts,
        "raw_prf_bits": bits,
        "total_raw_prf_bits": sum(bits.values()),
        "preprocessed_rhs": {
            "scope": "all evaluator chunk choices; logical declarations, static payload only",
            "matrices": rhs_count,
            "packed_bytes_per_matrix": matrix_bytes,
            "packed_payload_bytes": rhs_count * matrix_bytes,
        },
        "prf_compute_hours": None,
        "prf_compute_hours_exact": None,
        "total_evaluation_hours": None,
    }
    if execution:
        result["execution_work"] = execution
    calibration = config.get("calibration")
    if calibration is not None:
        if calibration["workload_signature"] != result["workload_signature"]:
            raise ValueError("calibration workload_signature does not match parameters")
        expected_scope = "retained-evaluation-prf-role-compute" if execution else "prf-role-compute"
        if calibration["scope"] != expected_scope:
            raise ValueError(f"calibration scope must be {expected_scope}")
        if execution:
            if calibration.get("execution_signature") != execution["execution_signature"]:
                raise ValueError("calibration execution_signature does not match retained execution")
            if not isinstance(calibration.get("projection_contract"), str) or not calibration["projection_contract"].strip():
                raise ValueError("calibration needs a retained projection_contract")
        for key in ("hardware", "source_commit", "execution_configuration", "evidence"):
            if not calibration.get(key):
                raise ValueError(f"calibration needs {key}")
        rates = calibration["raw_bits_per_hour"]
        role_hours = {}
        exact_hours = Fraction(0)
        with localcontext() as context:
            context.prec = 50
            for role in ROLES:
                if bits[role]:
                    rate = positive_decimal(rates[role], f"{role} throughput")
                    role_hours[role] = Decimal(bits[role]) / rate
                    exact_hours += Fraction(bits[role]) / Fraction(rate)
                else:
                    role_hours[role] = Decimal(0)
            total = sum(role_hours.values())
            result["prf_compute_hours_by_role"] = {
                role: str(hours) for role, hours in role_hours.items()
            }
            result["prf_compute_hours"] = str(total)
            result["prf_compute_hours_exact"] = {
                "numerator": exact_hours.numerator, "denominator": exact_hours.denominator,
            }
            # Non-PRF work and artifact I/O must be estimated independently. Summation
            # is a serial model; overlap must be captured by a separately validated model.
            if "non_prf_compute_hours" in config and "artifact_io_hours" in config:
                overhead = positive_decimal(config["non_prf_compute_hours"], "non-PRF hours", True)
                io = positive_decimal(config["artifact_io_hours"], "artifact I/O hours", True)
                result["total_evaluation_hours"] = str(total + overhead + io)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="JSON parameters and optional calibration")
    parser.add_argument("--execution-work", type=Path, help="producer-owned EvaluationWork JSON")
    parser.add_argument("--evaluation-graph", type=Path, help="the exact frozen evaluation graph JSON")
    args = parser.parse_args()
    try:
        work = load_json(args.execution_work) if args.execution_work else None
        graph = load_json(args.evaluation_graph) if args.evaluation_graph else None
        print(json.dumps(predict(load_json(args.config), execution_work=work,
                                 evaluation_graph=graph), indent=2))
    except (KeyError, ValueError, TypeError, IndexError, ArithmeticError, OSError) as error:
        parser.exit(2, f"invalid model input: {error}\n")


def load_json(path):
    """Reject ambiguous keys and non-JSON numbers before checking canonical hashes."""
    def object_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key {key}")
            result[key] = value
        return result

    def invalid_number(value):
        raise ValueError(f"invalid JSON number {value}")

    return json.loads(Path(path).read_text(), object_pairs_hook=object_pairs,
                      parse_constant=invalid_number)


if __name__ == "__main__":
    main()
