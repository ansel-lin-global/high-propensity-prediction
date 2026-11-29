"""Compile the KFP pipelines to YAML specs. Run: uv run --extra pipelines python -m pipelines.compile"""

from __future__ import annotations

import argparse
from pathlib import Path

from kfp import compiler

from pipelines.daily_pipeline import daily_pipeline
from pipelines.training_pipeline import training_pipeline

PIPELINES = {"training": training_pipeline, "daily": daily_pipeline}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("build/pipelines"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, pipeline in PIPELINES.items():
        path = args.out / f"{name}.yaml"
        compiler.Compiler().compile(pipeline, str(path))
        print(f"compiled {path}")


if __name__ == "__main__":
    main()
