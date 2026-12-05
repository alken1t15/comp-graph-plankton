import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path

from PIL import Image

from scripts.predict_image import load_model, predict_with_model


PAGE = """<!doctype html>
<html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Классификация планктона</title>
<style>
[hidden]{display:none!important}
body{font:1rem system-ui;max-width:48rem;margin:3rem auto;padding:0 1.2rem;color:#17303b;background:#f6fafb}
h1{font-size:clamp(1.7rem,5vw,2.6rem)}
img{display:block;max-width:min(100%,16rem);max-height:16rem;margin:1rem 0;border-radius:.5rem}
table{width:100%;border-collapse:collapse;background:white}
td,th{padding:.55rem .8rem;border-bottom:1px solid #dce5e8;text-align:left;overflow-wrap:anywhere}
td:last-child,th:last-child{text-align:right;font-variant-numeric:tabular-nums}
</style>
<h1>Классификация планктона</h1>
<label for="image">Загрузите JPEG или PNG</label>
<input id="image" type="file" accept="image/jpeg,image/png">
<p id="status" role="status"></p><img id="preview" alt="Входное изображение" hidden>
<table id="result" hidden><thead><tr><th>Класс</th><th>Вероятность</th></tr></thead><tbody></tbody></table>
<script>
const input = document.querySelector('#image');
const status = document.querySelector('#status');
const table = document.querySelector('#result');
const preview = document.querySelector('#preview');
let latest = 0, previewUrl;
input.addEventListener('change', async () => {
  const request = ++latest;
  const file = input.files[0];
  table.hidden = preview.hidden = true;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  status.textContent = file ? 'Обрабатываю…' : '';
  if (!file) return;
  try {
    const response = await fetch('/predict', {method:'POST', body:file, headers:{'Content-Type':'application/octet-stream'}});
    const result = await response.json();
    if (request !== latest) return;
    if (!response.ok) throw new Error(result.error);
    const rows = Object.entries(result).sort((a,b) => b[1]-a[1] || a[0].localeCompare(b[0]));
    table.tBodies[0].replaceChildren(...rows.map(([name, probability]) => {
      const row = document.createElement('tr');
      row.insertCell().textContent = name;
      row.insertCell().textContent = (probability * 100).toFixed(2) + '%';
      return row;
    }));
    previewUrl = URL.createObjectURL(file);
    preview.src = previewUrl;
    table.hidden = preview.hidden = false;
    status.textContent = '';
  } catch (error) {
    if (request === latest) status.textContent = error.message || 'Ошибка прогноза.';
  }
});
</script></html>""".encode()


def serve(model, port: int) -> None:
    class Handler(BaseHTTPRequestHandler):
        def respond(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def json_response(self, status: int, payload: dict) -> None:
            self.respond(status, "application/json; charset=utf-8", json.dumps(payload, ensure_ascii=False).encode())

        def do_GET(self):
            if self.path == "/":
                self.respond(200, "text/html; charset=utf-8", PAGE)
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/predict" or self.headers.get("Content-Type") != "application/octet-stream":
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 10 * 1024 * 1024:
                    self.json_response(413, {"error": "Выберите файл размером до 10 МБ."})
                    return
                self.connection.settimeout(10)
                content = self.rfile.read(size)
                with Image.open(BytesIO(content)) as image:
                    if image.format not in {"JPEG", "PNG"} or image.width * image.height > 4_000_000:
                        raise ValueError("Unsupported image")
                predictions = predict_with_model(model, BytesIO(content))
            except (OSError, ValueError, Image.DecompressionBombError):
                self.json_response(400, {"error": "Проверьте формат и размер JPEG или PNG."})
                return
            self.json_response(200, predictions)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Serve the compact model on the local machine.")
    parser.add_argument("model", type=Path)
    parser.add_argument("--port", type=int, default=8505)
    args = parser.parse_args()
    serve(load_model(args.model), args.port)
