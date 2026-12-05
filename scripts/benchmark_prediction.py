import argparse
from dataclasses import dataclass
from hashlib import file_digest, sha256
from importlib.metadata import version
from itertools import cycle, islice
import json
import os
from pathlib import Path
import platform
from time import perf_counter_ns
from unittest.mock import patch
from weakref import WeakMethod

import numpy as np
import streamlit as st
from streamlit.runtime.uploaded_file_manager import UploadedFile
from streamlit.testing.v1 import AppTest

from scripts import predict_image as prediction


APP = Path(__file__).resolve().parents[1] / "app.py"
STAGES = ("total_ms", "load_model_ms", "decode_features_ms", "predict_proba_ms", "prepare_result_ms")


@dataclass
class RequestTiming:
    received_ns: int = 0
    rendered_ns: int = 0
    model_load_ns: int = 0
    decode_features_ns: int = 0
    predict_proba_ns: int = 0
    model_loads: int = 0

    def row(self) -> dict:
        if not self.received_ns or not self.rendered_ns or not self.predict_proba_ns:
            raise RuntimeError("The upload, prediction and Streamlit table must all be measured")
        total_ns = self.rendered_ns - self.received_ns
        durations = (total_ns, self.model_load_ns, self.decode_features_ns, self.predict_proba_ns)
        preparation_ns = total_ns - sum(durations[1:])
        return {
            **dict(zip(STAGES, (ns / 1e6 for ns in (*durations, preparation_ns)), strict=True)),
            "model_loads": self.model_loads,
        }


def cpu_name() -> str:
    cpu_info = Path("/proc/cpuinfo")
    if cpu_info.is_file():
        for line in cpu_info.read_text().splitlines():
            name, _, value = line.partition(":")
            if name.strip() == "model name":
                return value.strip()
    return platform.processor() or platform.machine()


def model_version(path: Path) -> tuple:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def benchmark(model_path: Path, images: list[Path], requests: int, classes: int) -> dict:
    uploads = [(path.name, path.read_bytes(), "image/jpeg") for path in images]
    original_model = model_version(model_path)
    active = None
    getvalue = UploadedFile.getvalue
    predict_with_model = prediction.predict_with_model
    extract_features = prediction.extract_features
    load = prediction.joblib.load
    dataframe = st.dataframe

    def receive(file):
        if active is not None and not active.received_ns:
            active.received_ns = perf_counter_ns()
        return getvalue(file)

    def predict_with_preview_timing(*args, **kwargs):
        if active is not None and active.received_ns:
            active.decode_features_ns += perf_counter_ns() - active.received_ns
        return predict_with_model(*args, **kwargs)

    def measure_features(*args, **kwargs):
        started = perf_counter_ns()
        values = extract_features(*args, **kwargs)
        if active is not None:
            active.decode_features_ns += perf_counter_ns() - started
        return values

    def load_model(*args, **kwargs):
        started = perf_counter_ns()
        artifact = load(*args, **kwargs)
        if active is not None:
            active.model_load_ns += perf_counter_ns() - started
            active.model_loads += 1
        model = artifact["model"]
        predict_proba = WeakMethod(model.predict_proba)

        def measure_probabilities(*args, **kwargs):
            method = predict_proba()
            started = perf_counter_ns()
            values = method(*args, **kwargs)
            if active is not None:
                active.predict_proba_ns += perf_counter_ns() - started
            return values

        model.predict_proba = measure_probabilities
        return artifact

    def render(*args, **kwargs):
        table = dataframe(*args, **kwargs)
        if active is not None:
            active.rendered_ns = perf_counter_ns()
        return table

    with (
        patch.dict(os.environ, {"PLANKTON_MODEL": str(model_path)}),
        patch.object(UploadedFile, "getvalue", receive),
        patch.object(prediction, "predict_with_model", predict_with_preview_timing),
        patch.object(prediction, "extract_features", measure_features),
        patch.object(prediction.joblib, "load", load_model),
        patch.object(st, "dataframe", render),
    ):
        st.cache_resource.clear()
        active = RequestTiming()
        started = perf_counter_ns()
        app = AppTest.from_file(APP, default_timeout=120).run()
        startup_ms = (perf_counter_ns() - started) / 1e6
        startup_model_load_ms = active.model_load_ns / 1e6
        active = None
        if app.exception or app.error or len(app.file_uploader) != 1:
            raise RuntimeError(f"Streamlit startup failed: {app.exception or app.error}")

        rows = []
        for index, (path, upload) in enumerate(islice(cycle(zip(images, uploads, strict=True)), requests + 1)):
            active = RequestTiming()
            app.file_uploader[0].set_value(upload).run()
            if app.exception or app.error or len(app.dataframe) != 1:
                raise RuntimeError(f"Prediction failed for {path}: {app.exception or app.error}")
            table = app.dataframe[0].value
            if len(table) != classes:
                raise RuntimeError(f"Expected {classes} classes for {path}, got {len(table)}")
            rows.append({"request": index, "image": str(path), **active.row()})
            active = None

    with model_path.open("rb") as file:
        model_digest = file_digest(file, "sha256").hexdigest()
    if model_version(model_path) != original_model:
        raise RuntimeError("Model file changed during the benchmark")
    warm = rows[1:]
    summary = {}
    for stage in STAGES:
        p50, p95 = np.percentile([row[stage] for row in warm], (50, 95))
        summary[stage] = {"p50": float(p50), "p95": float(p95)}
    return {
        "machine": {"os": platform.platform(), "cpu": cpu_name(), "logical_cpus": os.cpu_count()},
        "python": platform.python_version(),
        "dependencies": {
            name: version(name)
            for name in ("joblib", "numpy", "Pillow", "scikit-learn", "scipy", "streamlit", "pandas", "pyarrow")
        },
        "model": {"path": str(model_path), "sha256": model_digest, "classes": classes},
        "images": [
            {"path": str(path), "sha256": sha256(upload[1]).hexdigest()}
            for path, upload in zip(images, uploads, strict=True)
        ],
        "cold_streamlit_startup_ms": startup_ms,
        "startup_model_load_ms": startup_model_load_ms,
        "first_prediction": rows[0],
        "warm_summary": summary,
        "warm_model_loads": sum(row["model_loads"] for row in warm),
        "warm_requests": warm,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure single-JPEG inference in a local Streamlit session.")
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--requests", type=int, default=30, help="Number of requests after the first prediction")
    parser.add_argument("--classes", type=int, default=121, help="Expected class count (use 2 for the fixture)")
    args = parser.parse_args()
    if len({path.resolve() for path in args.images}) < 2 or args.requests < 30:
        parser.error("Use at least two different JPEGs and 30 requests")
    if any(path.suffix.lower() not in {".jpg", ".jpeg"} for path in args.images):
        parser.error("Only JPEGs are supported")
    if args.output.resolve() in {args.model.resolve(), *(path.resolve() for path in args.images)}:
        parser.error("Output must differ from the input files")
    report = benchmark(args.model, args.images, args.requests, args.classes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["warm_summary"], indent=2))


if __name__ == "__main__":
    main()
