"""Flask API tests (Flask test client; real OCR when Tesseract is installed)."""
import io
import re
import unittest
from unittest import mock

import cv2
import numpy as np

from app import create_app
from helpers import OCR_AVAILABLE, corner_errors, default_photo, pdf_text
from src import ocr


def png(img):
    return cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))[1].tobytes()


class TestApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.page, cls.photo, cls.truth = default_photo()

    def setUp(self):
        self.client = create_app().test_client()
        r = self.client.post("/api/upload", data={"image": (io.BytesIO(png(self.photo)), "doc.png")}, content_type="multipart/form-data")
        self.assertEqual(r.status_code, 200)
        self.up = r.get_json()
        self.id = self.up["id"]
        self.corners = self.client.post("/api/detect", json={"id": self.id}).get_json()["corners"]

    def body(self, **extra):
        return {"id": self.id, "corners": self.corners, "params": {}, **extra}

    def test_pages_and_status(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        st = self.client.get("/api/ocr/status").get_json()
        self.assertEqual(st["available"], OCR_AVAILABLE)
        self.assertEqual(self.client.get("/api/health").get_json(), {"status": "ok"})

    def test_upload_and_detect(self):
        self.assertEqual((self.up["width"], self.up["height"]), (1200, 900))
        d = self.client.post("/api/detect", json={"id": self.id}).get_json()
        self.assertTrue(d["found"])
        self.assertLess(corner_errors(d["corners"], self.truth).max(), 12)

    def test_scan_returns_images_and_diagnostics(self):
        j = self.client.post("/api/scan", json=self.body()).get_json()
        self.assertTrue(j["image"].startswith("data:image/jpeg;base64,"))
        self.assertTrue(j["plain"].startswith("data:image/jpeg;base64,"))
        self.assertAlmostEqual(j["width"] / j["height"], 700 / 990, delta=0.01)
        self.assertEqual(j["aspect_method"], "perspective")
        bw = self.client.post("/api/scan", json=self.body(params={"mode": "bw"})).get_json()
        self.assertTrue(bw["image"].startswith("data:image/png;base64,"))

    @unittest.skipUnless(OCR_AVAILABLE, "Tesseract is not installed")
    def test_ocr_endpoint(self):
        j = self.client.post("/api/ocr", json=self.body(lang="eng", psm=3)).get_json()
        self.assertIn("invoice 2026", j["text"].lower())
        self.assertGreater(j["confidence"], 80)
        # B&W mode still uses the enhanced page for OCR (documented behaviour)
        j2 = self.client.post("/api/ocr", json=self.body(params={"mode": "bw"})).get_json()
        self.assertIn("invoice 2026", j2["text"].lower())

    @unittest.skipUnless(OCR_AVAILABLE, "Tesseract is not installed")
    def test_orientation_endpoint(self):
        rotated = np.ascontiguousarray(np.rot90(self.photo, 1))
        r = self.client.post("/api/upload", data={"image": (io.BytesIO(png(rotated)), "r.png")}, content_type="multipart/form-data").get_json()
        c = self.client.post("/api/detect", json={"id": r["id"]}).get_json()["corners"]
        o = self.client.post("/api/orientation", json={"id": r["id"], "corners": c, "params": {}})
        self.assertEqual(o.status_code, 200)
        self.assertEqual(o.get_json()["rotate"], 90)        # photo rotated CCW once -> rotate the scan 90 degrees clockwise

    def test_ocr_missing_tesseract_gives_503_with_install_hint(self):
        fake = {"available": False, "version": None, "languages": [], "message": ocr.INSTALL_HINT}
        with mock.patch.object(ocr, "status", return_value=fake):
            r = self.client.post("/api/ocr", json=self.body())
            self.assertEqual(r.status_code, 503)
            self.assertIn("Tesseract", r.get_json()["error"])
            self.assertEqual(self.client.post("/api/export", json=self.body(format="searchable_pdf")).status_code, 503)
            self.assertEqual(self.client.post("/api/export", json=self.body(format="pdf")).status_code, 200)   # plain PDF needs no OCR

    def test_export_formats(self):
        r = self.client.post("/api/export", json=self.body(format="png"))
        self.assertEqual((r.status_code, r.mimetype), (200, "image/png"))
        self.assertTrue(r.data.startswith(b"\x89PNG"))
        self.assertIn("attachment", r.headers["Content-Disposition"])
        pdf = self.client.post("/api/export", json=self.body(format="pdf", page="A4"))
        self.assertEqual(pdf.mimetype, "application/pdf")
        self.assertTrue(pdf.data.startswith(b"%PDF"))
        fit = self.client.post("/api/export", json=self.body(format="pdf", page="fit"))
        self.assertTrue(fit.data.startswith(b"%PDF"))

    @unittest.skipUnless(OCR_AVAILABLE, "Tesseract is not installed")
    def test_searchable_pdf_export_has_text_layer(self):
        r = self.client.post("/api/export", json=self.body(format="searchable_pdf", lang="eng"))
        self.assertEqual(r.status_code, 200)
        text = pdf_text(r.data)
        if text is None:
            self.skipTest("pdftotext not installed")
        self.assertIn("INVOICE", text.upper())

    def test_validation_errors(self):
        for body, code in [
            ({"id": "nope", "corners": self.corners}, 404),
            ({"id": self.id, "corners": [[0, 0]] * 3}, 400),
            ({"id": self.id, "corners": [[0, 0], [1, 1], [2, 2], ["a", 3]]}, 400),
            ({"id": self.id, "corners": [[0, 0]] * 4}, 400),
            ({"id": self.id, "corners": self.corners, "params": {"mode": "sepia"}}, 400),
            ({"id": self.id, "corners": self.corners, "params": [1]}, 400),
        ]:
            r = self.client.post("/api/scan", json=body)
            self.assertEqual(r.status_code, code, str(body))
            self.assertIn("error", r.get_json())
        self.assertEqual(self.client.post("/api/export", json=self.body(format="docx")).status_code, 400)
        self.assertEqual(self.client.post("/api/scan", data="x", content_type="text/plain").status_code, 400)

    def test_bad_ocr_requests(self):
        if OCR_AVAILABLE:
            self.assertEqual(self.client.post("/api/ocr", json=self.body(lang="klingon")).status_code, 400)
            self.assertEqual(self.client.post("/api/ocr", json=self.body(psm=99)).status_code, 400)
            self.assertEqual(self.client.post("/api/ocr", json=self.body(lang="eng; ls")).status_code, 400)

    def test_invalid_uploads(self):
        for data, name in [(b"not an image", "x.png"), (b"", "e.png")]:
            r = self.client.post("/api/upload", data={"image": (io.BytesIO(data), name)}, content_type="multipart/form-data")
            self.assertEqual(r.status_code, 400)
        self.assertEqual(self.client.post("/api/upload", data={}, content_type="multipart/form-data").status_code, 400)

    def test_exif_orientation_is_applied_on_upload(self):
        from PIL import Image
        buf = io.BytesIO()
        img = Image.fromarray(self.photo)
        exif = Image.Exif(); exif[0x0112] = 6                    # "rotate 90 CW to display"
        img.save(buf, format="JPEG", exif=exif)
        r = self.client.post("/api/upload", data={"image": (io.BytesIO(buf.getvalue()), "p.jpg")}, content_type="multipart/form-data").get_json()
        self.assertEqual((r["width"], r["height"]), (900, 1200))

    def test_samples_and_traversal(self):
        self.assertEqual(self.client.get("/samples/../app.py").status_code, 404)
        self.assertEqual(self.client.get("/api/scan").status_code, 405)


if __name__ == "__main__":
    unittest.main()
