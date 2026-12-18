#!/usr/bin/env python3
"""Link the counted native evaluation relation to the actual-work time predictor.

Inputs are emitted together by Rust from one validated evaluation graph. No cryptographic
computation is performed. Kernel checking is a separate required gate.
"""

import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path
import re

from predict_evaluation import ROLES, predict


FIELDS = ("fresh", "cbd", "smudge", "output")


def export(directory, destination, config=None):
    directory, destination = directory.resolve(), destination.resolve()
    work = json.loads((directory / "work.json").read_text())
    graph = json.loads((directory / "graph.json").read_text())
    exported = json.loads((directory / "lean-export.json").read_text())
    if exported["graph_spec_hash"] != work["graph_spec_hash"]:
        raise ValueError("native Lean export and work refer to different graphs")
    if exported.get("protocol_evaluation_graph_spec_hash") != work["graph_spec_hash"]:
        raise ValueError("counted graph is not the recorded correctness protocol evaluation")
    if exported["root"]["requires_sampling_tape"] != (
            exported.get("protocol_failure_probability_log2") is not None):
        raise ValueError("native sampling mode differs from the correctness protocol")
    if config is None:
        config = {"parameters": work["model_parameters"]}
    prediction = predict(config, execution_work=work, evaluation_graph=graph)
    destination.mkdir(parents=True, exist_ok=True)
    order = exported["module_order"]
    if len(order) != len(set(order)) or set(order) != set(exported["sources"]):
        raise ValueError("native module order and source manifest disagree")
    namespace = exported["root"]["relation"].rsplit(".", 1)[0]
    retained_order = []
    source_text = []
    for name in order:
        if Path(name).name != name or not name.endswith(".lean"):
            raise ValueError("invalid native module path")
        source = (directory / name).read_bytes()
        if hashlib.sha256(source).hexdigest() != exported["sources"][name]:
            raise ValueError(f"native Lean source changed: {name}")
        # Facts only extract witnesses from the native relation. The counted module
        # imports that relation directly, so its certificate needs no extraction API.
        if re.fullmatch(re.escape(namespace) + r"_Facts(?:_Part_\d+)?\.lean", name):
            continue
        (destination / name).write_bytes(source)
        retained_order.append(name)
        source_text.append(source.decode())
    order = retained_order
    source = "\n".join(source_text)
    root = exported["root"]["relation"]
    namespace, relation = root.rsplit(".", 1)
    headers = re.findall(rf"^def {re.escape(relation)} (.+) : Prop :=$", source, re.M)
    if len(headers) != 1:
        raise ValueError("expected one native root declaration")
    binders = headers[0]
    arguments = []
    required = []
    if exported["root"]["requires_backend"]:
        required.append("backend")
    if exported["root"]["requires_hash_model"]:
        required.append("hashModel")
    if exported["root"]["requires_sampling_tape"]:
        required.extend(("tape", "path"))
    required.extend(("params", "inputs", "outputs"))
    for name in required:
        if not re.search(rf"\({name} :", binders):
            raise ValueError(f"native root binder {name} is unavailable")
        arguments.append(name)
    arguments = " ".join(arguments)
    names = re.findall(r"^noncomputable def ([\w.]+)\.work ", source, re.M)
    if len(names) != len(set(names)) or relation not in names:
        raise ValueError("missing or duplicate compositional work definitions")
    counts = prediction["prf_outputs"]
    bits = prediction["dimensions"]["raw_bits_per_output"]
    fields = ", ".join(f'{field} := {relation}.work params "{role}"'
                       for field, role in zip(FIELDS, ROLES))
    predicted = ", ".join(f"{field} := {counts[role]}" for field, role in zip(FIELDS, ROLES))
    work_definitions = ",\n    ".join(name + ".work" for name in names)
    role_inequalities = "\n".join(
        f'private theorem role_ne_{left}_{right} : ("{a}" : String) ≠ "{b}" := by decide'
        for left, a in enumerate(ROLES) for right, b in enumerate(ROLES) if left != right)
    role_simp = ", ".join(
        f"role_ne_{left}_{right}"
        for left in range(len(ROLES)) for right in range(len(ROLES)) if left != right)
    bit_terms = [f"{prediction['raw_prf_bits'][role]} / rho.{field}"
                 for field, role in zip(FIELDS, ROLES)]
    calibrated = ""
    exact = prediction["prf_compute_hours_exact"]
    if exact is not None:
        rates = config["calibration"]["raw_bits_per_hour"]
        rate_fields = []
        for field, role in zip(FIELDS, ROLES):
            rate = Fraction(str(rates.get(role, 1)))
            rate_fields.append(f"{field} := ({rate.numerator} / {rate.denominator} : ℚ)")
        calibrated = f'''
def executionCalibratedRates : Rates := {{ {', '.join(rate_fields)} }}

theorem calibrated_execution_hours_match_python (params : Params) :
    hours (executionCounts params) {bits} executionCalibratedRates =
      ({exact['numerator']} / {exact['denominator']} : ℚ) := by
  rw [execution_hours_match_python]
  norm_num [executionPrediction, executionCalibratedRates]

#print axioms calibrated_execution_hours_match_python
'''
    text = f'''import {namespace}_Cost
import PerformanceModel
import Mathlib.Tactic.NormNum

set_option maxRecDepth 16384
set_option maxHeartbeats 8000000

namespace {namespace}
open Dio2Performance

noncomputable def executionCounts (params : Params) : Counts := {{ {fields} }}

def predictedExecutionCounts : Counts := {{ {predicted} }}

{role_inequalities}

-- This checks the generated loop/call recurrence, not a supplied cost attached to Runs.
theorem execution_counts_match_python (params : Params) :
    executionCounts params = predictedExecutionCounts := by
  norm_num [executionCounts, predictedExecutionCounts,
    {work_definitions}, MxxIR.iterationWork_const, Int.toNat, {role_simp}]

theorem native_counted_execution_iff {binders} (event : String) (cost : Nat) :
    ({relation}.costed {arguments} event).runs cost ↔
      {relation} {arguments} ∧ cost = {relation}.work params event :=
  MxxIR.Costed.runs_iff ({relation}.costed_cost {arguments} event) cost

def executionPrediction (rho : Rates) : ℚ :=
  {' + '.join(bit_terms)}

theorem execution_hours_match_python (params : Params) (rho : Rates) :
    hours (executionCounts params) {bits} rho = executionPrediction rho := by
  rw [execution_counts_match_python]
  norm_num [hours, predictedExecutionCounts, executionPrediction]

-- The premise is the actual native evaluation relation, with all its original inputs.
theorem native_evaluation_predicts_work {binders}
    (run : {relation} {arguments}) (rho : Rates) :
    (∀ event, ∃ cost, ({relation}.costed {arguments} event).runs cost ∧
      cost = {relation}.work params event) ∧
    hours (executionCounts params) {bits} rho = executionPrediction rho := by
  constructor
  · intro event
    obtain ⟨cost, counted⟩ := ({relation}.costed {arguments} event).lift run
    exact ⟨cost, counted, {relation}.costed_cost {arguments} event cost counted⟩
  · exact execution_hours_match_python params rho

#print axioms execution_counts_match_python
#print axioms native_counted_execution_iff
#print axioms native_evaluation_predicts_work
#print axioms execution_hours_match_python

{calibrated}

end {namespace}
'''
    (destination / "ExecutionCertificate.lean").write_text(text)
    model = Path(__file__).resolve().parents[1] / "lean/dio2/performance-model/PerformanceModel.lean"
    (destination / model.name).write_bytes(model.read_bytes())
    (destination / "execution-certificate.json").write_text(json.dumps({
        "scope": "native counted execution and predictor equality; no physical timing theorem",
        "graph_spec_hash": work["graph_spec_hash"],
        "protocol_evaluation_graph_spec_hash": exported["protocol_evaluation_graph_spec_hash"],
        "protocol_failure_probability_log2": exported["protocol_failure_probability_log2"],
        "input_sources": {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                          for name in ("graph.json", "work.json", "lean-export.json")},
        "generator_sources": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                              for name in ("export_execution_proof.py", "predict_evaluation.py")},
        "module_order": order + [model.name, "ExecutionCertificate.lean"],
        "sources": {name: hashlib.sha256((destination / name).read_bytes()).hexdigest()
                    for name in order + [model.name, "ExecutionCertificate.lean"]},
        "prediction": prediction,
    }, indent=2) + "\n")
    return prediction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Rust graph/work/native Lean export")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text()) if args.config else None
    result = export(args.directory, args.destination, config)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
