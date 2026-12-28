#!/usr/bin/env python3
"""Reproducible unkeyed RGBA8/FPNGE benchmark; prints one summary JSON object."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import math
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
BASELINES = {
    "shared": ("pillow", "unkeyed-same-reader-fpnge",
               "Shared compact reader + Pillow keying median (ms)"),
    "stock": ("stock", "unkeyed-fpnge-stock",
              "Stock Pillow decode + keying median (ms)"),
}
ARCHIVE_COLUMNS = {
    "shared": ("Shared compact reader + Pillow keying median (ms)",
               "Shared compact reader + Nytro fused keying median (ms)"),
    "stock": ("Stock Pillow decode + keying median (ms)",
              "Stock Pillow comparison Nytro median (ms)"),
}


def _runtime_modules():
    sys.path.insert(0, str(ROOT / "python"))
    sys.path.insert(0, str(ROOT / "examples"))
    reader_mod = importlib.import_module("byteops_reader")
    encoder_mod = importlib.import_module("byteops_fpnge")
    from PIL import Image, ImageChops
    return reader_mod, encoder_mod, Image, ImageChops


def _pillow_key(image, ImageChops):
    """Match the archived Pillow key operation and alpha-count semantics."""
    r, g, b, a = image.split()
    distance = ImageChops.lighter(ImageChops.lighter(r, b), ImageChops.invert(g))
    mask = ImageChops.lighter(
        distance.point([255] * 13 + [0] * 243),
        a.point([255] * 9 + [0] * 247),
    )
    image.paste((0, 0, 0, 0), mask=mask)
    histogram = image.getchannel("A").histogram()
    return image, (histogram[0], sum(histogram[1:255]))


def _percentile(sorted_values, fraction):
    at = fraction * (len(sorted_values) - 1)
    lo = int(at)
    hi = min(lo + 1, len(sorted_values) - 1)
    weight = at - lo
    return sorted_values[lo] * (1.0 - weight) + sorted_values[hi] * weight


def _paired_ci(rows, bootstraps, seed):
    rows = sorted(rows, key=lambda row: row["name"])
    names = tuple(range(len(rows)))
    rng = random.Random(seed)
    ratios = []
    for _ in range(bootstraps):
        draw = [rows[rng.choice(names)] for _ in names]
        base = sum(row["baseline_median_ms"] for row in draw)
        candidate = sum(row["nytro_median_ms"] for row in draw)
        ratios.append(base / candidate)
    ratios.sort()
    return [ratios[int((bootstraps - 1) * 0.025)],
            ratios[int((bootstraps - 1) * 0.975)]]


def _measure_one(path, image_index, comparison, reader, encoder, Image, ImageChops,
                 source_path, output_path, repetitions, order):
    with Image.open(path) as opened:
        original = opened.convert("RGBA")
    original.info.clear()
    original.save(source_path, format="PNG")
    expected, expected_counts = _pillow_key(original.copy(), ImageChops)
    expected_pixels = expected.tobytes()
    width, height = original.size

    def call_baseline():
        if comparison == "shared":
            reader.key = False
            frame, shape = reader.read(source_path)
            if reader.counts is not None:
                raise AssertionError("Pillow arm received fused-reader counts")
            image = Image.frombuffer("RGBA", shape, frame, "raw", "RGBA", 0, 1)
            transformed, counts = _pillow_key(image, ImageChops)
            pixels = transformed.tobytes()
        else:
            with Image.open(source_path) as opened:
                opened.load()
                if opened.mode != "RGBA":
                    raise AssertionError(f"normalized source mode is {opened.mode!r}")
                shape = opened.size
                transformed, counts = _pillow_key(opened, ImageChops)
                pixels = transformed.tobytes()
        if comparison == "shared":
            shape = image.size
        if shape != (width, height) or counts != expected_counts:
            raise AssertionError((image_index, "baseline metadata", shape, counts, expected_counts))
        encoder.write(output_path, pixels, width, height, 4)
        return counts

    def call_nytro():
        reader.key = True
        pixels, shape = reader.read(source_path)
        counts = reader.counts
        if shape != (width, height) or counts != expected_counts:
            raise AssertionError((image_index, "Nytro metadata", shape, counts, expected_counts))
        encoder.write(output_path, pixels, width, height, 4)
        return counts

    # Correctness gates run before timing and include byte-for-byte encoding.
    baseline_counts = call_baseline()
    baseline_png = output_path.read_bytes()
    candidate_counts = call_nytro()
    candidate_png = output_path.read_bytes()
    if baseline_counts != candidate_counts:
        raise AssertionError(f"photo {image_index}: key counts differ")
    if baseline_png != candidate_png:
        raise AssertionError(f"photo {image_index}: encoded PNG bytes differ")
    with Image.open(output_path) as decoded:
        decoded.load()
        if decoded.convert("RGBA").tobytes() != expected_pixels:
            raise AssertionError(f"photo {image_index}: decoded output pixels differ")

    tasks = {"baseline": call_baseline, "nytro": call_nytro}
    for task in tasks.values():
        task()
    samples = {name: [] for name in tasks}
    keys = list(tasks)
    for _ in range(repetitions):
        order.shuffle(keys)
        for key in keys:
            start = time.perf_counter_ns()
            tasks[key]()
            samples[key].append((time.perf_counter_ns() - start) / 1_000_000.0)

    baseline_median = statistics.median(samples["baseline"])
    nytro_median = statistics.median(samples["nytro"])
    return {
        "name": "photo" + path.stem,
        "shape": [width, height],
        "counts": list(expected_counts),
        "encoded_bytes": len(candidate_png),
        "encoded_sha256": hashlib.sha256(candidate_png).hexdigest(),
        "baseline_median_ms": baseline_median,
        "nytro_median_ms": nytro_median,
        "speedup": baseline_median / nytro_median,
        "ms": {"baseline": samples["baseline"], "nytro": samples["nytro"]},
    }


def run_benchmark(args):
    reader_mod, encoder_mod, Image, ImageChops = _runtime_modules()
    paths = sorted(args.images.glob("*.png"))
    if len(paths) < args.limit:
        raise ValueError(f"expected at least {args.limit} PNG inputs; found {len(paths)}")
    paths = paths[:args.limit]
    if args.limit == 24 and {"photo" + path.stem for path in paths} != {
        f"photo{i:02d}" for i in range(1, 25)
    }:
        raise ValueError("the archived full run requires PNG stems 01..24")
    if args.repetitions < 3:
        raise ValueError("repetitions must be at least 3")
    if args.bootstrap < 100:
        raise ValueError("bootstrap must be at least 100")
    comparisons = list(BASELINES) if args.comparison == "both" else [args.comparison]
    outputs = []
    for comp_index, comparison in enumerate(comparisons):
        # One compact reader and one FPNGE workspace persist through each run.
        reader = reader_mod.make_reader(lambda: reader_mod.StrictReader("read"), accelerated=True)
        encoder = encoder_mod.RGBAEncoder(args.fpnge)
        rows = []
        try:
            with tempfile.TemporaryDirectory(prefix="nytro-rgba8-") as temp:
                folder = Path(temp)
                source_path, output_path = folder / "source.png", folder / "out.png"
                order = random.Random(args.seed)
                for index, path in enumerate(paths, 1):
                    rows.append(_measure_one(
                        path, index, comparison, reader, encoder, Image, ImageChops,
                        source_path, output_path, args.repetitions, order,
                    ))
        finally:
            reader.close()
        baseline_total = sum(row["baseline_median_ms"] for row in rows)
        nytro_total = sum(row["nytro_median_ms"] for row in rows)
        outputs.append({
            "comparison": comparison,
            "baseline": "Pillow keying; compact reader held constant" if comparison == "shared"
                        else "Pillow Image.open/load + keying",
            "candidate": "Nytro fused keying + compact reader",
            "encoder": "same FPNGE bridge, RGBA8, level 4",
            "photos": len(rows),
            "repetitions_per_arm_per_photo": args.repetitions,
            "seed": args.seed,
            "sum_of_photo_medians_ms": {
                "baseline": baseline_total,
                "nytro": nytro_total,
            },
            "speedup": baseline_total / nytro_total,
            "paired_photo_bootstrap_95_ci": _paired_ci(rows, args.bootstrap, 71185),
            "bootstrap_resamples": args.bootstrap,
            "all_outputs_byte_identical_and_pixel_correct": True,
            "per_photo": [{key: value for key, value in row.items() if key != "ms"} for row in rows],
        })
        if args.jsonl_prefix is not None:
            layer = BASELINES[comparison][1]
            path = Path(f"{args.jsonl_prefix}-{comparison}.jsonl")
            with path.open("w", encoding="utf-8", newline="\n") as stream:
                for row in rows:
                    record = {
                        "layer": layer,
                        "reader": "compact",
                        "writer": "original",
                        "name": row["name"],
                        "ms": {BASELINES[comparison][0]: row["ms"]["baseline"],
                               "nytro": row["ms"]["nytro"]},
                        "digest": row["encoded_sha256"],
                        "bytes": row["encoded_bytes"],
                        "shape": row["shape"],
                        "counts": row["counts"],
                        "seed": args.seed,
                    }
                    stream.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")
            outputs[-1]["jsonl_exported"] = True
    print(json.dumps({"schema": "nytro.rgba8.benchmark.v1", "results": outputs},
                     sort_keys=True, separators=(",", ":")))


def score_runs(args):
    baseline_key, layer, _ = BASELINES[args.comparison]
    expected_names = {f"photo{i:02d}" for i in range(1, 25)}
    runs = []
    seeds = []
    for path in args.runs:
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                   if line.strip()]
        names = [record.get("name") for record in records]
        if len(records) != 24 or len(set(names)) != 24 or set(names) != expected_names:
            raise ValueError(f"{path}: expected exactly 24 unique photo01..photo24 records")
        seed_values = {record.get("seed") for record in records}
        if len(seed_values) != 1:
            raise ValueError(f"{path}: mixed seeds")
        seed = seed_values.pop()
        if type(seed) is not int:
            raise ValueError(f"{path}: seed must be an integer")
        seeds.append(seed)
        run = {}
        for record in records:
            if (record.get("layer") != layer or record.get("reader") != "compact" or
                    record.get("writer") != "original" or
                    set(record.get("ms", {})) != {baseline_key, "nytro"}):
                raise ValueError(f"{path}/{record.get('name')}: wrong comparison schema")
            for arm in (baseline_key, "nytro"):
                values = record["ms"][arm]
                if len(values) != args.repetitions or any(
                    type(value) not in (int, float) or not math.isfinite(value) or value <= 0
                    for value in values
                ):
                    raise ValueError(f"{path}/{record['name']}: invalid {arm} samples")
            run[record["name"]] = record
        runs.append(run)
    if len(set(seeds)) != 3:
        raise ValueError("three input files must have three distinct process seeds")

    archive_rows = None
    if args.archive_csv is not None:
        archive_rows = {}
        with args.archive_csv.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                name = row.get("Photo")
                if not name or name in archive_rows:
                    raise ValueError("archive CSV contains missing or duplicate Photo values")
                archive_rows[name] = row
        if set(archive_rows) != expected_names:
            raise ValueError("archive CSV must contain exactly photo01..photo24")
        baseline_column, candidate_column = ARCHIVE_COLUMNS[args.comparison]
    merged_rows = []
    for name in sorted(expected_names):
        records = [run[name] for run in runs]
        meta = {(record.get("digest"), record.get("bytes"),
                 tuple(record.get("shape", ())), tuple(record.get("counts", ())))
                for record in records}
        if len(meta) != 1:
            raise ValueError(f"{name}: encoded output, shape or count changed between runs")
        digest, size, shape, counts = next(iter(meta))
        baseline_samples = [value for record in records for value in record["ms"][baseline_key]]
        nytro_samples = [value for record in records for value in record["ms"]["nytro"]]
        baseline_median, nytro_median = statistics.median(baseline_samples), statistics.median(nytro_samples)
        if archive_rows is not None:
            archive = archive_rows[name]
            if digest != archive.get("Verified SHA-256") or str(size) != archive.get("Encoded PNG bytes"):
                raise ValueError(f"{name}: output differs from archived digest/size")
            if not math.isclose(float(archive[baseline_column]), baseline_median, rel_tol=2e-6, abs_tol=2e-6):
                raise ValueError(f"{name}: baseline median differs from archive")
            if not math.isclose(float(archive[candidate_column]), nytro_median, rel_tol=2e-6, abs_tol=2e-6):
                raise ValueError(f"{name}: Nytro median differs from archive")
        merged_rows.append({"name": name, "baseline_median_ms": baseline_median,
                            "nytro_median_ms": nytro_median, "digest": digest,
                            "encoded_bytes": size, "shape": list(shape), "counts": list(counts)})
    baseline_total = sum(row["baseline_median_ms"] for row in merged_rows)
    nytro_total = sum(row["nytro_median_ms"] for row in merged_rows)
    summary = {
        "schema": "nytro.rgba8.benchmark.v1",
        "comparison": args.comparison,
        "process_seeds": seeds,
        "photos": len(merged_rows),
        "repetitions_per_arm_per_process": args.repetitions,
        "sum_of_photo_medians_ms": {"baseline": baseline_total, "nytro": nytro_total},
        "speedup": baseline_total / nytro_total,
        "paired_photo_bootstrap_95_ci": _paired_ci(merged_rows, args.bootstrap, 71185),
        "bootstrap_resamples": args.bootstrap,
        "archive_exactly_replayed": archive_rows is not None,
        "per_photo": merged_rows,
    }
    print(json.dumps(summary, sort_keys=True, separators=(",", ":")))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run correctness-gated timings on PNG photos")
    run.add_argument("--images", type=Path, required=True, help="directory of PNG photo inputs")
    run.add_argument("--fpnge", type=Path, required=True, help="trusted FPNGE bridge shared library")
    run.add_argument("--comparison", choices=("shared", "stock", "both"), default="both")
    run.add_argument("--limit", type=int, default=24)
    run.add_argument("--repetitions", type=int, default=9)
    run.add_argument("--seed", type=int, default=5301)
    run.add_argument("--bootstrap", type=int, default=10000)
    run.add_argument("--jsonl-prefix", type=Path,
                     help="optional prefix for per-comparison JSONL exports, written outside the repo")
    score = sub.add_parser("score", help="validate three process logs against archived CSV")
    score.add_argument("--comparison", choices=tuple(BASELINES), required=True)
    score.add_argument("--runs", type=Path, nargs=3, required=True)
    score.add_argument("--archive-csv", type=Path,
                       help="optional CSV for exact output and median replay checks")
    score.add_argument("--repetitions", type=int, default=9)
    score.add_argument("--bootstrap", type=int, default=10000)
    args = parser.parse_args(argv)
    if args.command == "run":
        if args.limit < 1:
            parser.error("--limit must be positive")
        run_benchmark(args)
    else:
        if args.repetitions < 1 or args.bootstrap < 100:
            parser.error("repetitions must be positive and bootstrap must be at least 100")
        score_runs(args)


if __name__ == "__main__":
    main()
