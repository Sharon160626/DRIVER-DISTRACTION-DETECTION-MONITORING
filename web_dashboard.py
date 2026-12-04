import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2


PAGE = b"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>AI Driver Monitoring</title>
  <style>
    body { margin: 0; padding: 24px; background: #12141c; color: #eef3fa;
           font: 16px system-ui, sans-serif; text-align: center; }
    img { display: block; width: min(100%, 1280px); height: auto;
          margin: 20px auto; border: 1px solid #3a4050; }
    p { color: #9ba4b4; }
  </style>
</head>
<body>
  <h1>AI Driver Monitoring</h1>
  <p>Live local webcam dashboard. Press Ctrl+C in the terminal to stop.</p>
  <img src="/video_feed" alt="Live driver monitoring dashboard">
</body>
</html>"""


class DashboardServer:
    def __init__(self, host="127.0.0.1", port=8000):
        self._frame_lock = threading.Lock()
        self._latest_frame = None
        self._running = threading.Event()
        self._running.set()
        dashboard = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(PAGE)))
                    self.end_headers()
                    self.wfile.write(PAGE)
                    return

                if self.path == "/video_feed":
                    self.send_response(200)
                    self.send_header(
                        "Content-Type",
                        "multipart/x-mixed-replace; boundary=frame",
                    )
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()

                    while dashboard._running.is_set():
                        with dashboard._frame_lock:
                            frame = dashboard._latest_frame

                        if frame is None:
                            time.sleep(0.05)
                            continue

                        try:
                            self.wfile.write(
                                b"--frame\r\n"
                                b"Content-Type: image/jpeg\r\n"
                                + f"Content-Length: {len(frame)}\r\n\r\n".encode()
                                + frame
                                + b"\r\n"
                            )
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError):
                            return

                        time.sleep(0.1)
                    return

                self.send_error(404)

            def log_message(self, format_string, *args):
                return

        self._server = ThreadingHTTPServer((host, port), Handler)
        self._server.daemon_threads = True
        actual_host, actual_port = self._server.server_address[:2]
        self.url = f"http://{actual_host}:{actual_port}"
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            daemon=True,
        )

    def start(self):
        self._thread.start()

    def publish(self, frame):
        success, encoded = cv2.imencode(".jpg", frame)
        if not success:
            raise RuntimeError("Could not encode the dashboard frame.")

        with self._frame_lock:
            self._latest_frame = encoded.tobytes()

    def stop(self):
        self._running.clear()
        if self._thread.is_alive():
            self._server.shutdown()
            self._thread.join(timeout=3)
        self._server.server_close()
