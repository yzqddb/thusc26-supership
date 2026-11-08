"""Deterministic decoder fixtures, separate from contest data and evaluation."""
from pathlib import Path
import numpy as np
from PIL import Image

root = Path(__file__).resolve().parents[2] / "output/tmp/gpuhuff/fixtures"
root.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(6701)
count = 0
for w, h in [(16, 16), (32, 48), (64, 16), (128, 256), (512, 512), (1024, 1024)]:
    y, x = np.indices((h, w))
    patterns = [
        np.full((h, w, 3), 128, dtype=np.uint8),
        np.stack([x % 256, y % 256, (x + y) % 256], axis=-1).astype(np.uint8),
        rng.integers(0, 256, (h, w, 3), dtype=np.uint8),
    ]
    for pattern, data in enumerate(patterns):
        for quality in [20, 75, 95]:
            for optimize in [False, True]:
                Image.fromarray(data).save(
                    root / f"{w}x{h}_{pattern}_q{quality}_o{int(optimize)}.jpg",
                    quality=quality, subsampling=2, optimize=optimize,
                )
                count += 1
print(f"Created {count} fixtures in {root}")
