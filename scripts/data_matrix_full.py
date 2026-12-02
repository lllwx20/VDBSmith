"""End-to-end data-matrix workflow.

Stages:
  1. prepare all config-driven matrix collections;
  2. run generic matrix workloads (high_card, nulls, empty);
  3. run the grouped-aggregation workload on nulls;
  4. run the JSON/Array predicate probe;
  5. run the single-vs-multi-segment differential;
  6. release the matrix collections.

This is intentionally a top-level orchestrator: each stage remains a separate command so a
failure can be reproduced without rerunning the whole workflow.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vdbsmith.milvus_setup import MilvusRestClient, MilvusSetupConfig

MATRIX_CONFIGS = [
    "milvus_config_matrix_empty.json",
    "milvus_config_matrix_one.json",
    "milvus_config_matrix_ties.json",
    "milvus_config_matrix_nulls.json",
    "milvus_config_matrix_all_null.json",
    "milvus_config_matrix_skewed.json",
    "milvus_config_matrix_high_card.json",
    "milvus_config_matrix_multi_segment.json",
    "milvus_config_matrix_json_array.json",
]


def run(command: list[str]) -> None:
    print("+", " ".join(command), flush=True)
    completed = subprocess.run(command, cwd=PROJECT_ROOT)
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)


def main() -> int:
    parser = argparse.ArgumentParser(description="Full data-matrix workflow")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--keep", action="store_true", help="do not release matrix collections")
    parser.add_argument("--skip-prepare", action="store_true")
    args = parser.parse_args()
    python = sys.executable

    try:
        if not args.skip_prepare:
            for config in MATRIX_CONFIGS:
                run(
                    [
                        python,
                        "scripts/prepare_dataset.py",
                        "--config",
                        config,
                        "--reset",
                    ]
                )

        # `--skip-prepare` can follow a previous run that released the collections; load them
        # before the matrix workloads so both paths are equivalent.
        for config_path in MATRIX_CONFIGS:
            config = MilvusSetupConfig.from_dict(
                json.loads((PROJECT_ROOT / config_path).read_text(encoding="utf-8-sig"))
            )
            MilvusRestClient(config).post(
                "/v2/vectordb/collections/load",
                {"collectionName": config.collection},
            )

        def run_matrix(run_config: str, config: str, output_dir: str) -> None:
            run(
                [
                    python,
                    "-m",
                    "vdbsmith",
                    "--run-config",
                    run_config,
                    "--config",
                    config,
                    "--count",
                    str(args.count),
                    "--output-dir",
                    output_dir,
                ]
            )

        run_matrix(
            "run_config.matrix_high_card.json",
            "milvus_config_matrix_high_card.json",
            "output/data-workflow/high-card",
        )
        run_matrix(
            "run_config.matrix_nulls.json",
            "milvus_config_matrix_nulls.json",
            "output/data-workflow/nulls",
        )
        run_matrix(
            "run_config.matrix_nulls.json",
            "milvus_config_matrix_all_null.json",
            "output/data-workflow/all-null",
        )
        run_matrix(
            "run_config.matrix_nulls.json",
            "milvus_config_matrix_skewed.json",
            "output/data-workflow/skewed",
        )
        run_matrix(
            "run_config.matrix_nulls.json",
            "milvus_config_matrix_empty.json",
            "output/data-workflow/empty",
        )
        run_matrix(
            "run_config.matrix_nulls.json",
            "milvus_config_matrix_one.json",
            "output/data-workflow/one",
        )
        run_matrix(
            "run_config.matrix_nulls.json",
            "milvus_config_matrix_ties.json",
            "output/data-workflow/ties",
        )
        run_matrix(
            "run_config.matrix_group.json",
            "milvus_config_matrix_high_card.json",
            "output/data-workflow/group-high",
        )
        run_matrix(
            "run_config.matrix_group.json",
            "milvus_config_matrix_nulls.json",
            "output/data-workflow/group-nulls",
        )
        run_matrix(
            "run_config.matrix_group.json",
            "milvus_config_matrix_empty.json",
            "output/data-workflow/group-empty",
        )
        run_matrix(
            "run_config.matrix_group.json",
            "milvus_config_matrix_all_null.json",
            "output/data-workflow/group-all-null",
        )
        run_matrix(
            "run_config.matrix_group.json",
            "milvus_config_matrix_skewed.json",
            "output/data-workflow/group-skewed",
        )
        run([python, "scripts/json_array_probe.py", "--config", "milvus_config_matrix_json_array.json"])
        run([python, "scripts/cross_variant_probe.py"])
        print("RESULT: data matrix workflow OK")
        return 0
    finally:
        if not args.keep:
            for config_path in MATRIX_CONFIGS:
                try:
                    config = MilvusSetupConfig.from_dict(
                        json.loads((PROJECT_ROOT / config_path).read_text(encoding="utf-8-sig"))
                    )
                    MilvusRestClient(config).post(
                        "/v2/vectordb/collections/release",
                        {"collectionName": config.collection},
                    )
                    print(f"released {config.collection}")
                except Exception as error:
                    print(f"release warning {config_path}: {error}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
