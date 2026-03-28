"""
Lightweight Personal Trainer - Flask server with MJPEG video and SSE metrics.
"""

import atexit
import json
import time

from flask import Flask, Response, render_template

from camera import PoseCamera

app = Flask(__name__)
camera = PoseCamera()
atexit.register(camera.release)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    """MJPEG stream of annotated pose frames."""

    def generate():
        while True:
            jpeg, _metrics = camera.get_frame()
            if jpeg is None:
                time.sleep(0.1)
                continue
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
            )

    return Response(
        generate(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/metrics")
def metrics():
    """Server-Sent Events stream of exercise metrics."""

    def generate():
        while True:
            data = camera.get_metrics()
            yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
            time.sleep(0.2)

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/reset", methods=["POST"])
def reset():
    camera.reset()
    return "", 204


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
