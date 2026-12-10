# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26", "pandas>=2.2", "pillow>=10.3", "c2pa-python==0.39.0"]
# ///
"""Setup check before Day 1 (from labs/):  uv run setup_check.py

Loads the course's small model and reads one cover's content credentials. It writes nothing and
solves nothing; it only shows that the labs will run on this computer.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mirqam as U  # noqa: E402

model = U.CharModel("mistar_mini")
cover = U.verify_credentials((U.DATA / "covers" / "cover_1.jpg").read_bytes())
print("النموذج:", model.name, "·", model.params(), "معاملًا")
print("أداة الشهادات تقرأ غلافًا موقّعًا:", cover["state"])
print("جاهز للمختبرات.")
