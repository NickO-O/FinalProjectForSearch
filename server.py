

import argparse
import json
import logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit


PAGE = Path(__file__).resolve().parent / "web" / "index.html"
SEARCH_LOCK = Lock()
CONFIG = {"use_dbm25": True, "use_dense": True, "use_rerank": True}


def find_answers(query):
    with SEARCH_LOCK:
        from src.search import return_docs

        docs = return_docs(query, CONFIG.copy())
        return [
            {"id": str(doc_id), "title": str(title), "text": str(text)}
            for doc_id, (title, text) in docs.items()
        ]


class SearchHandler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def send_body(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, status, payload):
        self.send_body(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")

    def do_GET(self):
        if urlsplit(self.path).path not in ("/", "/index.html"):
            self.send_json(404, {"error": "Страница не найдена"})
            return
        self.send_body(200, PAGE.read_bytes(), "text/html; charset=utf-8")

    def do_POST(self):
        if urlsplit(self.path).path != "/api/search":
            self.send_json(404, {"error": "Адрес не найден"})
            return
        if self.headers.get_content_type() != "application/json":
            self.send_json(415, {"error": "Ожидается application/json"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 16384:
                self.send_json(400, {"error": "Размер запроса должен быть от 1 до 16384 байт"})
                return
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            query = payload.get("query") if isinstance(payload, dict) else None
            if not isinstance(query, str) or not query.strip() or len(query) > 2000:
                self.send_json(400, {"error": "Введите запрос длиной от 1 до 2000 символов"})
                return
        except (ValueError, UnicodeError):
            self.send_json(400, {"error": "Некорректный JSON"})
            return
        try:
            answers = find_answers(query.strip())
        except Exception:
            logging.exception("Search failed")
            self.send_json(500, {"error": "Не удалось выполнить поиск. Проверьте данные, модели и журнал сервера."})
            return
        self.send_json(200, {"query": query.strip(), "answers": answers})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), SearchHandler) as server:
        print(f"Откройте http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
