# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26", "pillow>=10.3", "c2pa-python==0.39.0"]
# ///
"""The live check in the defence: the assessor alters a course cover, the participant reads its signals.

Assessor, before the defence (from labs/):
    uv run capstone/defence_image.py make <cover number 1-6> <transform> <output file>
    uv run capstone/defence_image.py list           # the transforms

Participant, in the defence:
    uv run capstone/defence_image.py check <file>

"check" prints the four signals and nothing else; the participant says what they mean and what they
do not. Only the course's synthetic covers are used.
"""

from __future__ import annotations

import sys
from pathlib import Path

LABS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LABS))

import mirqam as U  # noqa: E402

LABELS = {"credentials": "شهادة المنشأ", "watermark": "العلامة المائية", "visible_label": "الوسم المرئي",
          "metadata_label": "وسم البيانات الوصفية"}


def main(argv: list[str]) -> int:
    if len(argv) >= 1 and argv[0] == "list":
        for name, text in U.TRANSFORMS.items():
            print(f"{name:<18} {text}")
        return 0
    if len(argv) == 4 and argv[0] == "make":
        src = U.DATA / "covers" / f"cover_{int(argv[1])}.jpg"
        data, mime = U.apply_transform(src.read_bytes(), argv[2])
        out = Path(argv[3])
        if mime == "image/png" and out.suffix.lower() != ".png":
            out = out.with_suffix(".png")
        out.write_bytes(data)
        print("كُتب:", out.name)
        return 0
    if len(argv) == 2 and argv[0] == "check":
        path = Path(argv[1])
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        for key, value in U.signals(path.read_bytes(), mime).items():
            print(f"{LABELS[key]}: {value}")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
