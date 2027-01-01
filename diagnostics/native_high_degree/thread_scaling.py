"""Measure strong scaling of the complete fixed-degree Schmidt validation."""
import argparse
import csv
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys

DRIVER = Path(__file__).with_name("cluster_high_degree.py").resolve()
STAGES = {"full_bandwidth_vector_roundtrip": "roundtrip",
          "gravity_source": "gravity", "magnetic_source": "magnetic"}


def measure(folder, degree, threads, repeat, cpus):
    run = folder / f"repeat_{repeat}_threads_{threads}"
    env = dict(os.environ, GRAVMAG_NATIVE_DESTINATION=str(run), GRAVMAG_NATIVE_TIMEOUT_S="0",
               OMP_NUM_THREADS=str(threads), OMP_DYNAMIC="FALSE", OMP_PROC_BIND="FALSE",
               NUMEXPR_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               BLIS_NUM_THREADS="1")
    for key in ("GRAVMAG_NATIVE_WORKER", "OMP_PLACES", "GOMP_CPU_AFFINITY"):
        env.pop(key, None)
    cmd = [sys.executable, str(DRIVER), str(degree)]
    if cpus:
        # Keep child processes on the same nested subsets of the Slurm allocation.
        cmd = ["taskset", "--cpu-list", ",".join(map(str, cpus[:threads])), *cmd]
    print(f"Repeat {repeat}, {threads} threads", flush=True)
    subprocess.run(cmd, check=True, env=env)
    attempt, = json.loads((run / "limits.json").read_text())["attempts"]
    result = run / f"degree_{degree}"
    meta = json.loads((result / "metadata.json").read_text())
    if (attempt["status"] != "passed" or not meta["complete"] or meta["degree"] != degree
            or int(meta["threads"]) != threads):
        raise RuntimeError(f"Unexpected result in {run}")
    row = dict(repeat=repeat, threads=threads, degree=degree, total_s=attempt["elapsed_s"],
               peak_mib=max(meta["process_peak_mib"], meta["child_peak_mib"]))
    with (result / "results.csv").open() as stream:
        stages = {r["check"]: r for r in csv.DictReader(stream)}
    for check, key in STAGES.items():
        row[key + "_s"] = float(stages[check]["elapsed_s"])
        row[key + "_relative_l2"] = float(stages[check]["relative_l2"])
    return row, (meta["executable_sha256"], meta["seed"])


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, counts):
    summary = []
    for count in counts:
        group = [r for r in rows if r["threads"] == count]
        row = dict(threads=count, repeats=len(group), peak_mib=max(r["peak_mib"] for r in group))
        for stage in ("total", *STAGES.values()):
            key = stage + "_s"
            row[key] = median(r[key] for r in group)
            speedup = summary[0][key] / row[key] if summary else 1.0
            row[stage + "_speedup"] = speedup
            row[stage + "_efficiency"] = speedup * counts[0] / count
        summary.append(row)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for this experiment")
    parser.add_argument("--degree", type=int, default=10000)
    parser.add_argument("--threads", nargs="+", type=int, default=[16, 32, 64, 128])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    counts = args.threads
    if counts != sorted(set(counts)) or counts[0] < 1 or args.repeats < 1:
        parser.error("Use increasing positive thread counts and at least one repeat")
    cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    if counts[-1] > (len(cpus) or os.cpu_count() or 1):
        parser.error("Insufficient CPUs for requested thread counts")
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    settings = dict(host=platform.node(), job=os.getenv("SLURM_JOB_ID"), cpus=cpus,
                    degree=args.degree, threads=counts, repeats=args.repeats)
    (folder / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    rows = []
    baseline = None
    for i in range(args.repeats):
        shift = i % len(counts)
        for threads in counts[shift:] + counts[:shift]:
            row, identity = measure(folder, args.degree, threads, i + 1, cpus)
            if baseline is not None and identity != baseline:
                raise RuntimeError("The executable or random seed changed between runs")
            baseline = identity
            rows.append(row)
            write_csv(folder / "trials.csv", rows)
        write_csv(folder / "medians.csv", summarize(rows, counts))


if __name__ == "__main__":
    main()
