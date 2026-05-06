from __future__ import annotations

import json
import mimetypes
import re
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from tennis_pose_analysis.segment import ensure_auto_segments, read_segments, write_segments, write_segments_json


ASSET_DIR = Path(__file__).with_name("web_assets")


class LabelingServer(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], output_dir: Path) -> None:
        super().__init__(address, LabelingHandler)
        self.output_dir = output_dir.resolve()


class LabelingHandler(BaseHTTPRequestHandler):
    server: LabelingServer

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/favicon.ico":
            self.send_response(HTTPStatus.NO_CONTENT)
            self.end_headers()
            return
        if parsed.path == "/":
            self._send_file(ASSET_DIR / "index.html")
            return
        if parsed.path.startswith("/assets/"):
            asset_name = unquote(parsed.path.removeprefix("/assets/"))
            self._send_file(ASSET_DIR / asset_name)
            return
        if parsed.path == "/api/project":
            self._send_json(project_payload(self.server.output_dir))
            return
        if parsed.path == "/api/segments":
            self._send_json({"segments": read_segments(self.server.output_dir / "segments.csv")})
            return
        if parsed.path.startswith("/media/"):
            media_name = unquote(parsed.path.removeprefix("/media/"))
            self._send_media(self.server.output_dir / media_name)
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/segments":
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        segments = normalize_segments(payload.get("segments", []))
        write_segments(segments, self.server.output_dir / "segments.csv")
        write_segments_json(segments, self.server.output_dir / "labels.json")
        self._send_json({"ok": True, "segments": segments})

    def log_message(self, format: str, *args: object) -> None:
        print(f"[web] {self.address_string()} {format % args}")

    def _send_json(self, payload: object) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path) -> None:
        if not path.exists() or not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        body = path.read_bytes()
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_media(self, path: Path) -> None:
        path = path.resolve()
        allowed_roots = (self.server.output_dir, self.server.output_dir / "frames")
        if not path.exists() or not path.is_file() or path.parent not in allowed_roots:
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        file_size = path.stat().st_size
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        range_header = self.headers.get("Range")
        if not range_header:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(file_size))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            with path.open("rb") as handle:
                self.wfile.write(handle.read())
            return

        match = re.match(r"bytes=(\d*)-(\d*)", range_header)
        if not match:
            self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            return
        start = int(match.group(1) or 0)
        end = int(match.group(2) or file_size - 1)
        end = min(end, file_size - 1)
        if start > end:
            self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            return

        chunk_size = end - start + 1
        self.send_response(HTTPStatus.PARTIAL_CONTENT)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(chunk_size))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        self.end_headers()
        with path.open("rb") as handle:
            handle.seek(start)
            self.wfile.write(handle.read(chunk_size))


def project_payload(output_dir: Path) -> dict[str, object]:
    ensure_auto_segments(output_dir)
    frames_dir = output_dir / "frames"
    frames = sorted(frame.name for frame in frames_dir.glob("*.jpg")) if frames_dir.exists() else []
    return {
        "name": output_dir.name,
        "outputDir": str(output_dir),
        "videoUrl": "/media/annotated.mp4",
        "summaryUrl": "/media/summary.md",
        "poseCsv": str(output_dir / "pose.csv"),
        "timelineCsv": str(output_dir / "timeline.csv"),
        "segmentsCsv": str(output_dir / "segments.csv"),
        "frames": [{"name": frame, "url": f"/media/frames/{frame}"} for frame in frames],
        "segments": read_segments(output_dir / "segments.csv"),
    }


def normalize_segments(segments: list[dict[str, object]]) -> list[dict[str, object]]:
    normalized = []
    for index, segment in enumerate(segments, start=1):
        start = max(0.0, float(segment["start"]))
        end = max(start + 0.1, float(segment["end"]))
        normalized.append(
            {
                "id": str(segment.get("id") or f"manual-{index:03d}"),
                "index": int(segment.get("index") or 0),
                "start": round(start, 3),
                "end": round(end, 3),
                "label": str(segment.get("label") or "unknown"),
                "confidence": round(float(segment.get("confidence") or 0.0), 3),
                "note": str(segment.get("note") or ""),
                "source": str(segment.get("source") or "manual"),
                "representative": bool(segment.get("representative", False)),
            }
        )
    return sorted(normalized, key=lambda item: (item["start"], item["end"]))


def run_server(output_dir: Path, host: str, port: int, open_browser: bool) -> None:
    output_dir = output_dir.resolve()
    if not (output_dir / "annotated.mp4").exists():
        raise FileNotFoundError(f"annotated.mp4 not found under {output_dir}")
    if not (output_dir / "pose.csv").exists():
        raise FileNotFoundError(f"pose.csv not found under {output_dir}")

    ensure_auto_segments(output_dir)
    server = LabelingServer((host, port), output_dir)
    url = f"http://{host}:{port}"
    print(f"Serving {output_dir}")
    print(f"Open {url}")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped")
    finally:
        server.server_close()
