"""Compare equal-work before/after cfg4800 replays, including legacy channels."""
import argparse
import csv
import json
from pathlib import Path

import check_cpu_benchmark as benchmark


def compare(before, after, output):
    benchmark.require(before != after, "before and after must be separate runs")
    benchmark.require(benchmark.compare_results(before), "baseline CPU-reference checks failed")
    benchmark.require(benchmark.compare_results(after), "candidate CPU-reference checks failed")
    plans = [benchmark.read(p / "run-plan.json") for p in [before, after]]
    status = [benchmark.read(p / "run-status.json") for p in [before, after]]
    for key in ["gauge", "lattice", "threads_per_rank", "backend", "solver", "cases",
                "reference_sha256"]:
        benchmark.require(plans[0][key] == plans[1][key], f"unmatched {key}")
    for key in ["SLURM_JOB_ID", "SLURM_JOB_NODELIST", "SLURM_NNODES", "SLURM_NTASKS"]:
        benchmark.require(key in status[0]["environment"], f"missing allocation setting {key}")
        benchmark.require(status[0]["environment"][key] == status[1]["environment"].get(key),
                          f"different allocation: {key}")
    manifest = benchmark.read(benchmark.REFERENCE / "production/manifest.json")
    cfg = manifest["configuration"]
    report = {"status": "passed", "before": str(before), "after": str(after),
              "environment": status[0]["environment"], "cases": {},
              "timing_scope": "Rank-mean exclusive elapsed seconds per configuration; "
              "includes communication, transfers, source readback and solve verification. "
              "Launcher elapsed is separate; external numerical validation is excluded."}
    rows = []
    markdown = ["# Measurement port timing comparison", "",
                "Same allocation, inputs, solver, rank/thread geometry and channel set. "
                "Seconds per configuration are rank means. Speedup is before/after.", ""]
    for case in plans[0]["cases"]:
        result = {}
        for kind in ["correlator", "gaugeobs"]:
            result[kind] = benchmark.compare_observables(
                benchmark.read(after / case / f"{kind}_C0p0_{cfg}"),
                benchmark.read(before / case / f"{kind}_C0p0_{cfg}"),
                manifest["absolute_tolerance"], manifest["relative_channel_peak_tolerance"])
            if not result[kind]["passed"]:
                report["status"] = "failed"
        times = [benchmark.read(p / case / f"timing_C0p0_{cfg}.json") for p in [before, after]]
        benchmark.require(times[0].get("measurement_backend", "cpu") == "cpu", "baseline measurements")
        benchmark.require(times[1].get("measurement_backend") == "gpu", "candidate measurements")
        markdown.extend([f"## {case}", "", "| Phase | Before (s) | After (s) | Speedup |",
                         "| --- | ---: | ---: | ---: |"])
        for phase in ["total"] + list(times[0]["phases"]):
            entries = [t["total"] if phase == "total" else t["phases"][phase] for t in times]
            a, b = [e["rank_mean_seconds"] for e in entries]
            ratio = a/b if b else None
            rows.append([case, phase, a, b, ratio,
                         entries[0]["rank_max_seconds"], entries[1]["rank_max_seconds"],
                         entries[0]["rank_max_segments"], entries[1]["rank_max_segments"]])
            speedup = f"{ratio:.3f}" if ratio is not None else "—"
            markdown.append(f"| {phase} | {a:.3f} | {b:.3f} | {speedup} |")
        result["launcher_seconds"] = [s["cases"][case]["launcher_seconds"] for s in status]
        markdown.extend(["", "Launcher elapsed (before/after): " +
                         "/".join(f"{s:.3f}" for s in result["launcher_seconds"]) + " s.", ""])
        report["cases"][case] = result
    output.mkdir(parents=True, exist_ok=False)
    benchmark.save(output / "comparison.json", report)
    with (output / "timings.tsv").open("w") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["case", "phase", "before_rank_mean_seconds", "after_rank_mean_seconds",
                         "speedup", "before_rank_max_seconds", "after_rank_max_seconds",
                         "before_segments", "after_segments"])
        writer.writerows(rows)
    markdown.extend(["Validation: **" + report["status"] + "**. All shared and legacy "
                     "channels are compared with the unchanged production tolerances.", "",
                     report["timing_scope"], ""])
    (output / "report.md").write_text("\n".join(markdown))
    print(json.dumps({"status": report["status"], "report": str(output / "report.md")}))
    return report["status"] == "passed"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(0 if compare(args.before.resolve(), args.after.resolve(), args.output.resolve()) else 1)
