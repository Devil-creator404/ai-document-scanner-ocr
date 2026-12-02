# AI Document Scanner & OCR

Turn a **photo of a paper document** into a clean, flat, scanner-style page and **extract its text** - with a hand-built
HTML/CSS/JavaScript interface (no CDN, works offline), an **interactive corner editor** for manual cropping, and a tested
OpenCV + Tesseract + Flask back end.

![Detection and scan](screenshots/02_detected_and_scanned.png)

## Features
- Upload a photo (PNG/JPG/BMP/WebP; phone photos are auto-rotated from their EXIF tag) or load a synthetic sample
- **Automatic page detection** - Canny edges -> convex 4-sided contour; brightness (Otsu) segmentation as a second strategy
- **Manual fallback:** four draggable corner handles on the photo (mouse or touch); a clear message when detection fails
- **Perspective correction** (homography) with **true page proportions recovered from the perspective itself**
- Scan looks: colour / gray / **enhanced** / black & white; shadow removal, denoise, contrast (CLAHE), sharpen, trim edges, deskew
- 90-degree rotation and **auto-orient** (works on sideways photos)
- **OCR** with Tesseract: language choice, layout mode, confidence and word count, copy / download text
- Export **PNG**, **PDF** (A4 / Letter / fit) and **searchable PDF** (page image + invisible text layer)
- Before/after compare slider, dark/light theme, graceful message when Tesseract is not installed

## Architecture
```
Browser (templates/index.html, static/js/app.js, static/js/ui.js, static/css/style.css)
   |  JSON / blobs over HTTP
app.py (Flask)  /api/upload /detect /scan /ocr /orientation /export /ocr/status /samples /health
   |
src/pipeline.py -> detection.py -> perspective.py -> enhancement.py -> ocr.py / pdf_export.py
src/utils.py (safe decoding, EXIF, image store, parameter validation, JSON errors)   src/synthetic.py (test + sample images)
```
```
ai-document-scanner-ocr/
├── app.py  requirements.txt  README.md  .gitignore  conftest.py
├── src/   detection.py  perspective.py  enhancement.py  ocr.py  pdf_export.py  visualization.py  pipeline.py  utils.py  synthetic.py
├── templates/index.html   static/{css/style.css, js/ui.js, js/app.js}
├── tests/ test_perspective.py  test_detection.py  test_enhancement.py  test_ocr.py  test_pdf.py  test_pipeline.py  test_api.py  helpers.py
├── scripts/ generate_sample_images.py  e2e_check.py
├── data/sample_images/   results/   screenshots/
```
`pipeline.py`, `utils.py`, `synthetic.py`, the front-end files and `e2e_check.py` are additions to the original folder plan.

## Algorithms and mathematics

**1. Detection.** Downscale to 600 px height -> blur -> Canny (thresholds from the median brightness) -> dilate/close ->
contours -> take the largest contour that is a convex quadrilateral (`approxPolyDP` on the convex hull) and covers >= 15% of the image.
Otherwise segment by brightness (Otsu, paper brighter than the background, then the opposite). Otherwise return the full image and
`found = false`, and the UI asks you to place the corners.

**2. Perspective correction.** The four ordered corners `p_i` are mapped to the corners of a rectangle with a 3x3 homography `H`
(`cv2.getPerspectiveTransform`) and the image is resampled with `cv2.warpPerspective`.

**3. Recovering the true page proportions.** The width/height of the output cannot simply be the edge lengths: under tilt they are
foreshortened (an A4 page can look 78% wider than tall). Following Zhang & He, *Whiteboard scanning and image enhancement* (2007),
assume square pixels, zero skew and the principal point at the image centre. With corners `m1..m4` (tl, tr, bl, br) in homogeneous
coordinates relative to the centre:
```
k2 = ((m1 x m4) . m3) / ((m2 x m4) . m3)        k3 = ((m1 x m4) . m2) / ((m3 x m4) . m2)
n2 = k2 m2 - m1                                    n3 = k3 m3 - m1
f^2 = -(n2x n3x + n2y n3y) / (n2z n3z)             (implied focal length, px)
(w/h)^2 = ((n2x^2 + n2y^2)/f^2 + n2z^2) / ((n3x^2 + n3y^2)/f^2 + n3z^2)
```
If the geometry is degenerate (camera facing the page squarely, `f^2 <= 0`) or physically inconsistent, the code falls back to edge lengths.

**4. Shadow removal and enhancement.** The page background is estimated per channel as `median(dilate(I))` (dilate removes thin ink, median smooths),
then `I' = 255 * I / background`. Then optional non-local-means denoising, CLAHE contrast, unsharp mask, and for B&W a local Gaussian
adaptive threshold. **Deskew** searches angles in [-10, 10] degrees and keeps the one whose row-sum profile of the ink is most "peaky" (text lines vs gaps).

**5. OCR.** Tesseract (`pytesseract`) with per-word confidences (mean reported). OCR always uses the *enhanced* grayscale page: binarisation hurts recognition (measured below).
**Auto-orient** uses Tesseract OSD; because OSD often fails on sideways (landscape-shaped) scans of portrait pages, a landscape scan is first turned to portrait and the quarter turn added back.

**6. Searchable PDF.** `image_to_pdf_or_hocr` produces the page image with an invisible, selectable text layer.

## Installation (Windows, VS Code or PyCharm)
Python 3.10+. Install the Python packages:
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
**Install Tesseract (needed for OCR; everything else works without it):**
1. Download the Windows installer from <https://github.com/UB-Mannheim/tesseract/wiki> and run it (tick extra languages if you need them).
2. Either add the install folder (usually `C:\Program Files\Tesseract-OCR`) to your `PATH`, or set the variable once per terminal:
   `$env:TESSERACT_CMD = "C:\Program Files\Tesseract-OCR\tesseract.exe"`. The app also looks in the default Windows folders automatically.
3. Check: `tesseract --version`. The top-right badge in the app shows `Tesseract <version>` when it is found, or "OCR unavailable" with these instructions.

Linux: `sudo apt install tesseract-ocr`; macOS: `brew install tesseract`.

## Run
```powershell
python scripts/generate_sample_images.py     # optional: recreate the synthetic samples
python app.py
```
Open **http://127.0.0.1:5000** (the server listens on localhost only, `debug=False`). Change the port with `$env:PORT=5050`.

## Using it
1. Drop a photo (or click a sample). The page outline is detected; drag the numbered handles to fix it.
2. Pick a look, tweak sliders (the scan updates live). Use **Auto-orient** or the rotate buttons for sideways pages.
3. **Extract text** -> copy or download. Export PNG / PDF / searchable PDF.

Try `white_on_white_manual_corners.png` (detection fails; place the corners by hand), `shadow_confuses_detection.png`
(detection finds a *wrong* outline; drag the handles) and `invoice_sideways.png` (Auto-orient).

## API
| Method | Path | Purpose |
|---|---|---|
| POST | `/api/upload` | store image (max side 3000 px) |
| POST | `/api/detect` `{id}` | corners, method, `found`, area fraction |
| POST | `/api/scan` `{id, corners, params}` | flattened + enhanced page (data URLs) and diagnostics |
| POST | `/api/ocr` `{..., lang, psm}` | text, mean confidence, word count (503 + install hint if Tesseract is missing) |
| POST | `/api/orientation` | degrees to rotate clockwise |
| POST | `/api/export` `{..., format: png|pdf|searchable_pdf, page}` | file download |
| GET | `/api/ocr/status`, `/api/samples`, `/api/health` | status |

All parameters are validated server-side; errors are JSON `{"error": "..."}` with 400 / 404 / 413 / 503.
OCR language codes are validated against a strict pattern and the installed languages before being passed to Tesseract.

## Tests
```powershell
pytest -v            # or: python -m unittest discover -s tests -v
```
90 tests (OCR tests skip automatically if Tesseract is missing): corner ordering for every permutation, quadrilateral validation,
warp fidelity, **aspect-ratio recovery on four camera poses**, snap-to-paper, detection accuracy against known true corners on several
poses, the documented failure cases, **manual corners rescuing them**, shadow removal, denoise / contrast / sharpen / binarise, deskew,
scan modes, **real OCR** (clean page, photo -> scan -> text, mode ranking), orientation on all four rotations, a mocked "Tesseract not
installed" path, language-injection rejection, PDF page sizes (parsed from `/MediaBox`), searchable-PDF text layer (via `pdftotext`
when available), and the Flask API (EXIF rotation, bad uploads, expired ids, validation, exports).

Optional browser test (`pip install playwright`, `playwright install chromium`): `python scripts/e2e_check.py` drives the real UI -
**dragging corner handles with the mouse**, running OCR, downloading all three export formats, auto-orienting, and failing on any JS error.

## Validation results (synthetic images, measured by this code)
Images are computer-generated from a pinhole-camera model, so true corners and true page size are known. They show the algorithms behave
as designed on controlled data, **not** how accurate the app is on real photographs.

| Check | Result |
|---|---|
| Corner error, automatic detection (1200x900 photo, 4 poses) | 2.1 - 4.8 px (max of the four corners per pose <= 4.8 px) |
| Page w/h, true 0.7071 - edge lengths only | 0.839 (+18.6%); for a steeper pose up to +78% |
| Page w/h - recovered from perspective (true corners) | 0.7071 on 4 poses (error < 0.01%); focal length recovered exactly |
| Page w/h - recovered from *detected* corners (3-5 px error) | 0.7060 (-0.16%), implied focal length 1129 px vs true 1100 |
| Skew estimate for tilts of -4, -1.5, 2, 5 degrees | exact to the 0.25-degree search step; residual after correction 0.00 |
| Orientation detection, 4 rotations of the photographed page | 4 / 4 correct (0, 90, 180, 270) |
| OCR confidence: colour / gray / enhanced scan | 93.8 / 93.9 / 94.1 % - all 18 words read correctly |
| OCR confidence: black & white scan | **71.1 %**, 12 words, garbled text (binarisation hurt) |
| OCR in the browser run (enhanced scan) | 96 %, 18 words, "INVOICE 2026 ..." read exactly |

## Where it fails (and what the app does)
- **No contrast at the page edge** (white paper on a white table): detection returns `found = false`; the UI shows a message and the corner handles.
- **Shadows near a pale table can produce a confidently wrong outline** (corner error up to 90 px in the sample) - always check the outline.
- **Curved / crumpled pages**: only a planar homography is applied; text near curls stays distorted.
- **Page partly outside the photo, several documents, cluttered tables** can fool detection.
- **Proportion recovery** assumes a pinhole camera with the principal point at the image centre; cropped or digitally zoomed photos violate this (the app falls back to
  edge lengths when the geometry is impossible, and you can switch it off).
- **Black & white mode reduces OCR quality**; OCR therefore runs on the enhanced grayscale page.
- **Tesseract** needs reasonable resolution and common fonts; handwriting is not supported. Orientation detection can fail on pages with very little text (use the rotate buttons).

## Limitations
- Single page per scan, local single-user server (images are kept in memory, last 8 uploads).
- Validated on synthetic images only in this repository.
- The synthetic font is clean; real documents (small print, tables, stamps) will give lower OCR accuracy.

## Future improvements
- Curved-page dewarping, multi-page PDFs, batch processing, automatic language detection.
- Learned page-corner detector (e.g. a small CNN / keypoint model) for cluttered scenes.
- Table / receipt layout extraction; export to DOCX / Markdown.
