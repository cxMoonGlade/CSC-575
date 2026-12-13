"""Read-only measured-cost and deduplicated storage supplement after the R3 audit."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "results/whole_change"
OUTPUT = BASE / "cell_identity_cost_storage"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def main():
    started = time.perf_counter()
    OUTPUT.mkdir(exist_ok=False)
    inputs = {}

    def read(path):
        inputs[str(path.relative_to(ROOT))] = digest(path)
        return json.loads(path.read_text())

    cost = read(BASE / "cell_identity_fit_audit_r3/costs.json")
    audit = read(BASE / "cell_identity_fit_audit_r3/run.json")
    external = read(BASE / "cell_identity_fit_audit_r3_process_binding.json")
    assert audit["status"] == external["status"] == "passed"
    for path, sha in external["input_sha256"].items():
        assert digest(ROOT / path) == sha
        inputs[path] = sha
    processes = []
    for label, row in cost["required_process_reports"].items():
        assert digest(ROOT / row["path"]) == row["sha256"]
        inputs[row["path"]] = row["sha256"]
        processes.append({"label": label, **row})
    processes.append({"label": "R3_full_independent_audit", "kind": "full_audit", **external["process"]})
    benchmark = cost["supplementary_process_reports"]
    assert len(benchmark) == 1 and benchmark[0]["path"].endswith("cell_identity_synthetic_benchmark_time.txt")
    assert digest(ROOT / benchmark[0]["path"]) == benchmark[0]["sha256"]
    inputs[benchmark[0]["path"]] = benchmark[0]["sha256"]
    costs = {
        "scope": "Known measured processes and test wrappers for this fixed-cell study only; not elapsed workflow, deployment inference, or total historical research cost.",
        "processes": processes,
        "process_wall_sum_seconds": sum(row["elapsed_seconds"] for row in processes),
        "tests": cost["pre_execution_test_costs"],
        "test_wrapper_wall_sum_seconds": cost["pre_execution_test_wrapper_wall_sum_seconds"],
        "one_evaluation_synthetic_benchmark": benchmark[0],
        "known_measured_wall_sum_seconds": sum(row["elapsed_seconds"] for row in processes) + cost["pre_execution_test_wrapper_wall_sum_seconds"] + benchmark[0]["elapsed_seconds"],
        "nested_phase_times_added": False,
        "includes_failed_fit_processes": ["R1_failed_fit", "R2_fit_predict"],
        "exclusions": ["Original cached projection/chroma extraction", "Earlier research and acquisition", "Unmeasured inspection and analysis", "This bookkeeping command (separate post-exit record)"],
        "all_cpu_and_rss_coverage_complete": False,
        "cpu_and_rss_coverage_limit": "The three pre-execution test wrappers have only wall time; the original one-evaluation benchmark omits CPU user/system time.",
    }

    names = ["cell_identity", "cell_identity_r2", "cell_identity_r3",
             "cell_identity_observation_audit", "cell_identity_failure_audit", "cell_identity_r2_failure_audit", "cell_identity_fit_audit_r3",
             "cell_identity_r2_synthetic_fit", "cell_identity_r3_synthetic_fit", "cell_identity_synthetic_benchmark"]
    seen, records, directories = {}, [], []
    for name in names:
        folder = BASE / name
        assert folder.is_dir(), name
        stages, links = {}, []
        visited = set()
        for current, dirs, files in os.walk(folder, followlinks=True):
            current = Path(current)
            resolved_dir = current.resolve()
            if resolved_dir in visited:
                dirs[:] = []
                continue
            visited.add(resolved_dir)
            for dirname in dirs:
                path = current / dirname
                if path.is_symlink(): links.append({"path": str(path.relative_to(ROOT)), "resolved": str(path.resolve().relative_to(ROOT))})
            for filename in sorted(files):
                path = current / filename
                resolved = path.resolve()
                stat = resolved.stat()
                # Resolved paths remove symbolic aliases; device/inode also removes hard links.
                key = (stat.st_dev, stat.st_ino)
                relative = path.relative_to(folder)
                stage = relative.parts[0] if len(relative.parts) > 1 else "root_metadata"
                counts = stages.setdefault(stage, {"logical_files": 0, "logical_bytes": 0, "unique_new_files": 0, "unique_new_bytes": 0, "unique_new_allocated_bytes": 0, "reused_files": 0, "reused_bytes": 0})
                counts["logical_files"] += 1
                counts["logical_bytes"] += stat.st_size
                if key in seen:
                    counts["reused_files"] += 1
                    counts["reused_bytes"] += stat.st_size
                    continue
                seen[key] = str(resolved)
                counts["unique_new_files"] += 1
                counts["unique_new_bytes"] += stat.st_size
                counts["unique_new_allocated_bytes"] += stat.st_blocks * 512
                records.append({"owner": name, "stage": stage, "path": str(resolved.relative_to(ROOT)), "bytes": stat.st_size, "allocated_bytes": stat.st_blocks * 512})
        directories.append({"directory": name, "stages": stages, "directory_symlinks": links,
                            "unique_new_files": sum(v["unique_new_files"] for v in stages.values()),
                            "unique_new_bytes": sum(v["unique_new_bytes"] for v in stages.values()),
                            "reused_bytes": sum(v["reused_bytes"] for v in stages.values())})
    study_rows = [r for r in records if r["owner"] in names[:3]]
    storage = {
        "measurement": "File sizes from stat, without payload rehash or model computation. First owner in listed order receives each resolved device/inode file once. Symbolic-link entries themselves and directory metadata are excluded.",
        "bytes_unit": "byte", "GiB_divisor": 1024**3,
        "directory_order": names, "directories": directories,
        "all_listed_unique_files": len(records), "all_listed_unique_bytes": sum(r["bytes"] for r in records),
        "all_listed_unique_allocated_bytes": sum(r["allocated_bytes"] for r in records),
        "three_studies_unique_files": len(study_rows), "three_studies_unique_bytes": sum(r["bytes"] for r in study_rows),
        "scope_exclusions": ["External source audio and old feature caches", "Files outside the named result directories, including external timers/logs and this supplement", "Storage before this snapshot or later additions"],
    }
    save(OUTPUT / "costs.json", costs)
    save(OUTPUT / "storage.json", storage)
    save(OUTPUT / "physical_files.json", records)
    save(OUTPUT / "input_hashes.json", inputs)
    result = {"schema": "cell_identity_cost_storage_v1", "status": "passed", "source_sha256": digest(__file__),
              "audit_run_sha256": digest(BASE / "cell_identity_fit_audit_r3/run.json"),
              "own_process_cost_deferred_until_exit": True, "internal_seconds_before_run_write": time.perf_counter()-started,
              "known_measured_wall_sum_seconds": costs["known_measured_wall_sum_seconds"],
              "three_studies_unique_files": storage["three_studies_unique_files"], "three_studies_unique_bytes": storage["three_studies_unique_bytes"],
              "artifacts": {p.name: digest(p) for p in OUTPUT.iterdir() if p.is_file()}}
    save(OUTPUT / "run.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
