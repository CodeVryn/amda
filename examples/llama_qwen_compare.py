"""Compare matched processes from llama_qwen_compare.cpp. See llama_qwen_compare.md."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read_ids(path):
    return tuple(map(int, Path(path).read_text().split()))


def read_run(prefix):
    data = {}
    with open(f"{prefix}.csv", newline="") as src:
        for row in csv.reader(src):
            run, inputs, outputs = map(int, row[:3])
            load, first, total, tpot, tps = map(float, row[3:])
            require(all(math.isfinite(x) for x in [load, first, total, tpot, tps]),
                    f"{prefix}: non-finite measurement")
            require(0 < first < total and tpot > 0 and tps > 0 and outputs >= 2,
                    f"{prefix}: invalid timing or length")
            require(abs(total - first - tpot * (outputs - 1)) < 0.005
                    and abs(tpot * tps - 1000) < 0.01, f"{prefix}: inconsistent timing")
            if run < 0:
                continue
            ids = read_ids(f"{prefix}.{run}.ids")
            require(len(ids) == outputs and run not in data, f"{prefix}: invalid output")
            data[run] = (inputs, ids, first, total, tps)
    require(data and sorted(data) == list(range(len(data))), f"{prefix}: incomplete series")
    prompt = read_ids(f"{prefix}.input")
    require(all(x[0] == len(prompt) and x[1] == data[0][1] for x in data.values()),
            f"{prefix}: length mismatch or unstable greedy result")
    return (prompt, data[0][1], len(data)), tuple(
        median(x[col] for x in data.values()) for col in (2, 3, 4)
    )


def compare(amda, hip, reference=None):
    require(len(amda) == len(hip) > 0, "need paired processes")
    require(len(set(map(str, [*amda, *hip]))) == len(amda) * 2, "duplicate process prefix")
    expected = None
    results = {}
    for label, files in (("amda", amda), ("hip", hip)):
        rows = []
        for prefix in files:
            signature, times = read_run(prefix)
            if expected is None:
                expected = signature
                if reference:
                    require(signature[1] == read_ids(reference), "reference ID mismatch")
            require(expected == signature, f"{prefix}: prompts, outputs or repetitions differ")
            rows.append(times)
        results[label] = rows
    prompt, ids, runs = expected
    result = dict(inputs=len(prompt), outputs=len(ids), pairs=len(amda), measured_per_process=runs)
    for label, rows in results.items():
        for i, metric in enumerate(("ttft_ms", "total_ms", "decode_tps")):
            result[f"{label}_{metric}"] = median(r[i] for r in rows)
    result["speedup"] = result["hip_total_ms"] / result["amda_total_ms"]
    result["wins"] = sum(a[1] < h[1] for a, h in zip(results["amda"], results["hip"]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--amda", required=True, nargs="+", help="AMDA output prefixes in order")
    parser.add_argument("--hip", required=True, nargs="+", help="matching HIP output prefixes")
    parser.add_argument("--reference", help="optional CPU .ids file")
    args = parser.parse_args()
    print(json.dumps(compare(args.amda, args.hip, args.reference), indent=2))
