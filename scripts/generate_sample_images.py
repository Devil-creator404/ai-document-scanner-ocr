"""Generate SYNTHETIC document photos (no real photographs, no private data) into data/sample_images/.

Run from the project root:  python scripts/generate_sample_images.py
The true page corners come from a real pinhole-camera model, so detection accuracy can be measured.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import synthetic as syn  # noqa: E402

OUT = ROOT / "data" / "sample_images"
OUT.mkdir(parents=True, exist_ok=True)


def save(name, rgb):
    cv2.imwrite(str(OUT / name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


page = syn.render_page()
photo, truth = syn.photograph(page)
save("invoice_tilted_with_shadow.png", photo)

alt = syn.pose_corners(focal=1000, rot_deg=(-20, -25, -5), t=(30, -40, 1400))
save("invoice_other_angle_no_shadow.png", syn.photograph(page, alt, seed=5, shadow=False)[0])

save("invoice_sideways.png", np.ascontiguousarray(np.rot90(photo, 1)))      # use Auto-orient

# Hard case 1: white paper on a white table (no shadow). No edges -> automatic detection fails -> place the corners by hand.
save("white_on_white_manual_corners.png", syn.photograph(page, shadow=False, table_gray=240, seed=2, noise=2)[0])

# Hard case 2: a shadow on a near-white table. Detection "succeeds" but picks a wrong outline -> drag the handles.
save("shadow_confuses_detection.png", syn.photograph(page, shadow=True, table_gray=246, seed=2, noise=2)[0])
print("Wrote sample images to", OUT)
