import argparse
from hashlib import file_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from mimetypes import guess_type
from pathlib import Path
from urllib.parse import unquote, urlsplit
from zipfile import BadZipFile, ZipFile

from PIL import Image

from scripts.predict_image import load_model, predict_with_model


ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "web" / "dist"
MAX_BYTES = 10 * 1024 * 1024


def model_quality(model_path: Path):
    report_path = model_path.with_name(model_path.stem + "-validation.json")
    if not report_path.is_file():
        return None
    try:
        with report_path.open(encoding="utf-8-sig") as file:
            report = json.load(file)
        with model_path.open("rb") as file:
            if report["onnx_sha256"] != file_digest(file, "sha256").hexdigest():
                return None
        if "holdout" in report:
            report = {"split": "holdout", **report["holdout"]}
        return {key: report[key] for key in ("split", "images", "log_loss", "accuracy")}
    except (OSError, ValueError, TypeError, KeyError):
        return None


def load_example():
    path = ROOT / "data" / "downloads" / "test.zip"
    try:
        with ZipFile(path) as archive:
            example = archive.getinfo("test/1.jpg")
            if 0 < example.file_size <= MAX_BYTES:
                return archive.read(example)
    except (OSError, BadZipFile, KeyError):
        return None


def serve(model, port: int, *, model_path: Path | None = None) -> None:
    example = load_example()
    meta = {
        "classes": len(model.classes if hasattr(model, "classes") else model.classes_),
        "model": "Свёрточная сеть · ONNX" if model_path and model_path.suffix.lower() == ".onnx" else "Random Forest",
        "quality": model_quality(model_path) if model_path else None,
        "example": example is not None,
    }

    class Handler(BaseHTTPRequestHandler):
        def respond(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def json_response(self, status: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode()
            self.respond(status, "application/json; charset=utf-8", body)

        def do_GET(self):
            path = unquote(urlsplit(self.path).path)
            if path == "/model":
                self.json_response(200, meta)
                return
            if path == "/example" and example is not None:
                self.respond(200, "image/jpeg", example)
                return
            if path == "/":
                path = "/index.html"
            elif path != "/jellyfish.jpg" and not path.startswith("/assets/"):
                self.send_error(404)
                return
            asset = (DIST / path.lstrip("/")).resolve()
            if not asset.is_relative_to(DIST) or not asset.is_file():
                if path == "/index.html":
                    body = "Соберите интерфейс в каталоге web: npm ci, затем npm run build."
                    self.respond(503, "text/plain; charset=utf-8", body.encode())
                else:
                    self.send_error(404)
                return
            content_type = guess_type(asset.name)[0] or "application/octet-stream"
            self.respond(200, content_type, asset.read_bytes())

        def do_POST(self):
            if self.path != "/predict" or self.headers.get("Content-Type") != "application/octet-stream":
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= MAX_BYTES:
                    self.json_response(413, {"error": "Выберите файл размером до 10 МБ."})
                    return
                self.connection.settimeout(10)
                content = self.rfile.read(size)
                with Image.open(BytesIO(content)) as image:
                    if image.format not in {"JPEG", "PNG"}:
                        raise ValueError("Unsupported image")
                    if image.width * image.height > 4_000_000:
                        self.json_response(400, {"error": "Уменьшите разрешение до 4 мегапикселей."})
                        return
                predictions = predict_with_model(model, BytesIO(content))
            except (OSError, ValueError, Image.DecompressionBombError):
                self.json_response(400, {"error": "Не удалось открыть снимок. Выберите исправный JPEG или PNG."})
                return
            self.json_response(200, predictions)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the plankton web classifier locally.")
    parser.add_argument("model", type=Path)
    parser.add_argument("--port", type=int, default=8505)
    args = parser.parse_args()
    serve(load_model(args.model), args.port, model_path=args.model)
