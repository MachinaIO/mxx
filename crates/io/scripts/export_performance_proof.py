#!/usr/bin/env python3
"""Bind a workload certificate to the actual generated protocol's PRF table types.

This checks declared logical keys, not evaluation execution multiplicity. See the
proof package README for the explicit missing execution-cost correspondence.
"""

import argparse
import hashlib
from fractions import Fraction
import json
from pathlib import Path
import re

from predict_evaluation import ROLES, predict


def export(config_path, protocol_dir, destination):
    config = json.loads(config_path.read_text())
    result = predict(config)
    d = result["dimensions"]
    stages = json.loads((protocol_dir / "stages.json").read_text())
    # The identity publication stage of the PRF tables: it republishes every bucket-zero table.
    publishers = [name for name, stage in stages.items()
                  if stage["outputs"] == stage["inputs"]
                  and all(stage["inputs"].count(f"dio2/prf/{role}/0/table") == 1 for role in ROLES)]
    if len(publishers) != 1:
        raise ValueError("expected exactly one stage publishing the bucket-zero table of each role")
    publisher = publishers[0]
    module = f"Stage_{publisher}"
    names = stages[publisher]["inputs"]
    claim = (protocol_dir / "Claim.lean").read_text()
    if not re.search(rf"^import {module}$", claim, re.M):
        raise ValueError("the actual correctness claim must import the native PRF input stage")
    native_path = protocol_dir / f"{module}.lean"
    ideal_path = protocol_dir / "Ideal.lean"
    native = native_path.read_text()
    if f"namespace {module}" not in native:
        raise ValueError("unexpected native publication module")
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "generated").mkdir(exist_ok=True)
    for stale in (destination / "generated").glob("Stage_*.lean"):
        stale.unlink()
    (destination / "generated" / native_path.name).write_text(native)
    if not re.search(r"^import Ideal$", claim, re.M):
        raise ValueError("the correctness claim must import its ideal streaming function")
    ideal_source = ideal_path.read_text()
    loop = re.findall(
        r"MxxIR.IterRuns \(fun \(i : Nat\) \(current next : Int\) => "
        r"(\w+) tape \(path \+\+ \[(\d+), i\]\) params i", ideal_source)
    if len(loop) != 1:
        raise ValueError("expected one native ideal streaming loop")
    ideal_child, ideal_loop_tag = loop[0]
    (destination / "generated" / ideal_path.name).write_text(ideal_source)
    choices = 1 << config["parameters"]["eval_chunk_bits"]
    iterations = d["steps"] - 1
    if iterations == 0:
        raise ValueError("this four-role certificate requires a protocol with a refresh step")
    aliases = []
    for role, field in zip(ROLES, ("fresh", "cbd", "smudge", "output")):
        # Every bucket's domain is checked against the same actual exported type.
        # Lean, rather than this parser, infers each table's Fin cardinality.
        expected = result["prf_outputs"][role]
        per_step = expected if role == "output" else expected // iterations
        for bucket in range(d["buckets"]):
            name = f"dio2/prf/{role}/{bucket}/table"
            index = names.index(name)
            projection = "inputs" + ".2" * index + ".1"
            aliases.append(
                f"theorem {field}_bucket_{bucket}_cells (inputs : NativeInputs) :\n"
                f"    tableCells ({projection}) = {choices * d['bucket_width'] * per_step} := by\n"
                "  rfl\n")
    fields = []
    for role, field in zip(ROLES, ("fresh", "cbd", "smudge", "output")):
        index = names.index(f"dio2/prf/{role}/0/table")
        projection = "inputs" + ".2" * index + ".1"
        multiplier = "1" if role == "output" else "(nativeSteps idealInputs - 1)"
        fields.append(f"    {field} := {multiplier} * (tableCells ({projection}) / "
                      f"{choices} / {d['bucket_width']})")
    c = result["prf_outputs"]
    p = config["parameters"]
    calibrated = ""
    if result["prf_compute_hours_exact"] is not None:
        rates = {role: Fraction(str(config["calibration"]["raw_bits_per_hour"][role]))
                 for role in ROLES}
        rate_fields = ", ".join(
            f"{field} := ({rates[role].numerator} / {rates[role].denominator} : ℚ)"
            for role, field in zip(ROLES, ("fresh", "cbd", "smudge", "output")))
        exact = result["prf_compute_hours_exact"]
        calibrated = f'''
def calibratedRates : Rates := {{ {rate_fields} }}

theorem calibrated_hours_match_python (inputs : NativeInputs)
    (idealInputs : NativeIdealInputs) :
    hours (declaredCounts inputs idealInputs) {d['raw_bits_per_output']} calibratedRates =
      ({exact['numerator']} / {exact['denominator']} : ℚ) := by
  rw [prediction_matches_protocol_domains]
  norm_num [pythonPrediction, calibratedRates]

#print axioms calibrated_hours_match_python
'''
    text = f'''import {module}
import Ideal
import PerformanceModel
import Mathlib.Tactic.NormNum

set_option maxRecDepth 16384

namespace Dio2Performance.Certificate

abbrev NativeInputs := {module}.generatedRoot.InputType

def fourthDomain {{A B C D : Type}} {{R : Sort u}} (_f : A → B → C → D → R) : Type := D

abbrev NativeIdealInputs := fourthDomain Ideal.generatedRoot

def nativeSteps (idealInputs : NativeIdealInputs) : Nat :=
  tableCells idealInputs.2.2.2.1

theorem native_steps_match_python (idealInputs : NativeIdealInputs) :
    nativeSteps idealInputs = {d['steps']} := by
  rfl

theorem native_ideal_run_has_declared_steps (tape : MxxRuntime.SampleTape)
    (path : List Nat) (params : Ideal.Params) (inputs : NativeIdealInputs) (outputs : Int)
    (h : Ideal.generatedRoot tape path params inputs outputs) :
    ∃ final, MxxIR.IterRuns (fun i current next ↦
      Ideal.{ideal_child} tape (path ++ [{ideal_loop_tag}, i]) params i
        (current, (inputs.2.1, (inputs.2.2.1, (inputs.2.2.2.1, ())))) next)
      (nativeSteps inputs) inputs.1 final := by
  rcases h with ⟨witness, h⟩
  exact ⟨_, h.2.1⟩

-- Native publication-stage domains are inferred from the generated protocol types.
{chr(10).join(aliases)}
def declaredCounts (inputs : NativeInputs) (idealInputs : NativeIdealInputs) : Counts :=
  {{
{chr(10).join(fields)} }}

def predicted : Counts :=
  {{ fresh := {c['fresh-secret']}, cbd := {c['cbd']},
    smudge := {c['smudge']}, output := {c['output']} }}

theorem declared_counts_match_python (inputs : NativeInputs) (idealInputs : NativeIdealInputs) :
    declaredCounts inputs idealInputs = predicted := by
  norm_num [declaredCounts, nativeSteps, tableCells, predicted]

theorem closed_formula_matches_python :
    modelCounts {d['steps']} {p['ring_dimension']}
      (parts {p['lwr_dimension']} {p['chain_bits']}
        {p['helper_count']} (columns {p['crt_depth']} {p['crt_bits']} {p['base_bits']}))
      (columns {p['crt_depth']} {p['crt_bits']} {p['base_bits']})
      {p['crt_depth']} {p['smudge_digits']} = predicted := by
  rfl

theorem raw_bits_match_python (inputs : NativeInputs) (idealInputs : NativeIdealInputs) :
    totalBits (declaredCounts inputs idealInputs) {d['raw_bits_per_output']} =
      {result['total_raw_prf_bits']} := by
  rw [declared_counts_match_python]
  rfl

def pythonPrediction (rho : Rates) : ℚ :=
  {result['raw_prf_bits']['fresh-secret']} / rho.fresh +
    {result['raw_prf_bits']['cbd']} / rho.cbd +
    {result['raw_prf_bits']['smudge']} / rho.smudge +
    {result['raw_prf_bits']['output']} / rho.output

theorem prediction_matches_protocol_domains (inputs : NativeInputs)
    (idealInputs : NativeIdealInputs) (rho : Rates) :
    hours (declaredCounts inputs idealInputs) {d['raw_bits_per_output']} rho =
      pythonPrediction rho := by
  rw [declared_counts_match_python]
  norm_num [hours, predicted, pythonPrediction]

#print axioms declared_counts_match_python
#print axioms closed_formula_matches_python
#print axioms raw_bits_match_python
#print axioms prediction_matches_protocol_domains
#print axioms native_ideal_run_has_declared_steps

{calibrated}

end Dio2Performance.Certificate
'''
    (destination / "Certificate.lean").write_text(text)
    lakefile = destination / "lakefile.toml"
    lakefile.write_text(re.sub(r'roots = \["Stage_\w+", "Ideal"\]',
                               f'roots = ["{module}", "Ideal"]', lakefile.read_text()))
    sources = {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
               for path in (config_path, protocol_dir / "Claim.lean", protocol_dir / "stages.json",
                            native_path, ideal_path, Path(__file__),
                            Path(__file__).with_name("predict_evaluation.py"))}
    (destination / "certificate-sources.json").write_text(json.dumps({
        "scope": "logical declared key domains; execution correspondence NOT proved",
        "publication_module": module, "sources": sources, "prediction": result,
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("protocol_dir", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export(args.config, args.protocol_dir, args.destination)


if __name__ == "__main__":
    main()
