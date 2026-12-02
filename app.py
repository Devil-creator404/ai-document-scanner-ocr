"""AI Document Scanner & OCR - Flask web application.

Run:  python app.py      then open http://127.0.0.1:5000
"""
import io
import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_file, send_from_directory

from src import detection, enhancement, ocr, pdf_export, perspective, pipeline
from src.utils import (ApiError, ImageStore, MAX_UPLOAD_BYTES, decode_image, num, choice,
                       register_error_handlers, resize_max_side, to_data_url)




ROOT = Path(__file__).resolve().parent
SAMPLE_DIR = ROOT / "data" / "sample_images"
MAX_SIDE = 3000


def parse_corners(raw):
    """Validate the corner list sent by the browser: four [x, y] numbers."""
    if not isinstance(raw, list) or len(raw) != 4:
        raise ApiError("Exactly four corner points are required.")
    out = []
    for p in raw:
        if not (isinstance(p, (list, tuple)) and len(p) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in p)):
            raise ApiError("Each corner must be an [x, y] pair of numbers.")
        out.append([float(p[0]), float(p[1])])
    return out


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
    store = ImageStore(max_items=8)
    register_error_handlers(app)

    def load(body):
        if not isinstance(body, dict):
            raise ApiError("Request body must be JSON.")
        entry = store.get(body.get("id"))
        params = body.get("params", {})
        if not isinstance(params, dict):
            raise ApiError("'params' must be an object.")
        return entry["image"], parse_corners(body.get("corners")), pipeline.parse_scan_params(params), body

    def ocr_input(image, corners, opts):
        """OCR works best on the enhanced grayscale page, not on the photocopy-style B&W binarisation."""
        o = dict(opts, mode="enhanced") if opts["mode"] == "bw" else opts
        return pipeline.scan(image, corners, o)["result"]

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok"})

    @app.get("/api/ocr/status")
    def ocr_status():
        return jsonify(ocr.status())

    @app.get("/api/samples")
    def samples():
        names = sorted(p.name for p in SAMPLE_DIR.glob("*.png")) if SAMPLE_DIR.exists() else []
        return jsonify({"samples": names})

    @app.get("/samples/<path:name>")
    def sample_file(name):
        return send_from_directory(SAMPLE_DIR, name)

    @app.post("/api/upload")
    def upload():
        f = request.files.get("image")
        if f is None or not f.filename:
            raise ApiError("No image was uploaded.")
        image, _ = resize_max_side(decode_image(f.read()), MAX_SIDE)
        h, w = image.shape[:2]
        return jsonify({"id": store.put(image, name=f.filename), "name": f.filename, "width": w, "height": h,
                        "original": to_data_url(image, "jpeg")})

    @app.post("/api/detect")
    def detect():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            raise ApiError("Request body must be JSON.")
        image = store.get(body.get("id"))["image"]
        d = detection.detect_document(image)
        return jsonify({"corners": d.corners.tolist(), "method": d.method, "found": d.found, "area_fraction": d.area_fraction})

    @app.post("/api/scan")
    def scan():
        image, corners, opts, _ = load(request.get_json(silent=True))
        r = pipeline.scan(image, corners, opts)
        h, w = r["result"].shape[:2]
        return jsonify({"image": to_data_url(r["result"], "png" if opts["mode"] == "bw" else "jpeg"), "plain": to_data_url(r["plain"], "jpeg"), "width": w, "height": h,
                        "skew_deg": r["skew_deg"], "paper": r["paper"], "aspect_method": r["aspect_method"],
                        "aspect_ratio": r["aspect_ratio"], "focal_px": r["focal_px"]})

    @app.post("/api/ocr")
    def run_ocr():
        image, corners, opts, body = load(request.get_json(silent=True))
        lang = body.get("lang", "eng")
        psm = num(body, "psm", 3, 0, 13, int)
        page = ocr_input(image, corners, opts)
        try:
            res = ocr.extract_text(page, lang, psm)
        except ocr.OCRNotAvailable as exc:
            raise ApiError(str(exc), 503)
        except ocr.OCRError as exc:
            raise ApiError(str(exc))
        return jsonify({"text": res.text, "confidence": res.confidence, "word_count": res.word_count, "lang": res.lang})

    @app.post("/api/orientation")
    def orientation():
        image, corners, opts, _ = load(request.get_json(silent=True))
        page = pipeline.scan(image, corners, dict(opts, rotate=0, mode="enhanced"))["result"]
        try:
            return jsonify({"rotate": ocr.detect_orientation(page)})
        except ocr.OCRNotAvailable as exc:
            raise ApiError(str(exc), 503)
        except ocr.OCRError as exc:
            raise ApiError(str(exc))

    @app.post("/api/export")
    def export():
        image, corners, opts, body = load(request.get_json(silent=True))
        fmt = choice(body, "format", "png", ("png", "pdf", "searchable_pdf"))
        page = choice(body, "page", "A4", ("A4", "Letter", "fit"))
        result = pipeline.scan(image, corners, opts)["result"]
        try:
            if fmt == "png":
                data, mime, name = enhancement_png(result), "image/png", "scan.png"
            elif fmt == "pdf":
                data, mime, name = pdf_export.image_to_pdf_bytes(result, page), "application/pdf", "scan.pdf"
            else:
                try:
                    data = ocr.searchable_pdf(ocr_input(image, corners, opts), body.get("lang", "eng"))
                except ocr.OCRNotAvailable as exc:
                    raise ApiError(str(exc), 503)
                except ocr.OCRError as exc:
                    raise ApiError(str(exc))
                mime, name = "application/pdf", "scan_searchable.pdf"
        except ValueError as exc:
            raise ApiError(str(exc))
        return send_file(io.BytesIO(data), mimetype=mime, as_attachment=True, download_name=name)

    return app


def enhancement_png(image):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="PNG")
    return buf.getvalue()


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
