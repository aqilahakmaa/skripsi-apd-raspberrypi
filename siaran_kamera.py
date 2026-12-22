"""
siaran_kamera.py
Siaran langsung kamera Raspberry Pi ke browser laptop (tanpa aplikasi tambahan).
Berdasarkan contoh mjpeg_server pada pustaka Picamera2.

Cara pakai (di Raspberry Pi, lewat SSH):
    python3 ~/apd/siaran_kamera.py
Lalu buka di Chrome laptop:
    http://apd-pi.local:8000      (atau http://ALAMAT_IP_PI:8000)
Tekan Ctrl+C di terminal SSH untuk berhenti.
"""
import io
import logging
import socketserver
from http import server
from threading import Condition

from picamera2 import Picamera2
from picamera2.encoders import MJPEGEncoder
from picamera2.outputs import FileOutput

PAGE = """<html><head><meta charset="utf-8"><title>Kamera APD</title></head>
<body style="margin:0;background:#111;color:#eee;font-family:sans-serif;text-align:center">
<p>Siaran langsung kamera Raspberry Pi (1280x720)</p>
<img src="stream.mjpg" style="max-width:100%;height:auto"/>
</body></html>"""


class StreamingOutput(io.BufferedIOBase):
    def __init__(self):
        self.frame = None
        self.condition = Condition()

    def write(self, buf):
        with self.condition:
            self.frame = buf
            self.condition.notify_all()


class StreamingHandler(server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            content = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", len(content))
            self.end_headers()
            self.wfile.write(content)
        elif self.path == "/stream.mjpg":
            self.send_response(200)
            self.send_header("Age", 0)
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header("Pragma", "no-cache")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
            self.end_headers()
            try:
                while True:
                    with output.condition:
                        output.condition.wait()
                        frame = output.frame
                    self.wfile.write(b"--FRAME\r\n")
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", len(frame))
                    self.end_headers()
                    self.wfile.write(frame)
                    self.wfile.write(b"\r\n")
            except Exception as e:
                logging.warning("Browser terputus: %s", e)
        else:
            self.send_error(404)
            self.end_headers()

    def log_message(self, *args):  # tidak mencetak log setiap permintaan
        pass


class StreamingServer(socketserver.ThreadingMixIn, server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


picam2 = Picamera2()
picam2.configure(picam2.create_video_configuration(main={"size": (1280, 720)}))
output = StreamingOutput()
picam2.start_recording(MJPEGEncoder(), FileOutput(output))

try:
    print("Siaran berjalan. Buka di Chrome laptop: http://apd-pi.local:8000")
    print("Tekan Ctrl+C untuk berhenti.")
    StreamingServer(("", 8000), StreamingHandler).serve_forever()
except KeyboardInterrupt:
    pass
finally:
    picam2.stop_recording()
    print("Siaran dihentikan.")
