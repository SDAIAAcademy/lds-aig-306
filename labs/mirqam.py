"""Helpers for the LDS-AIG-306 labs (Mirqam Publishing Group, a fictional case).

Every file the labs read is synthetic and sits under labs/data/. Nothing here calls a network
service or downloads a model: the small model's weights are in labs/data/model/.
Quick mode: set LDS306_QUICK=1 to draw fewer samples.
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
from pathlib import Path

import numpy as np

LABS = Path(__file__).resolve().parent
DATA = LABS / "data"
OUT = LABS / "artifacts"
QUICK = os.environ.get("LDS306_QUICK", "") == "1"


def pick(full, quick):
    return quick if QUICK else full


def rel(path: Path) -> str:
    """A path relative to labs/, for printing (logs never show a path on this computer)."""
    try:
        return Path(path).resolve().relative_to(LABS).as_posix()
    except ValueError:
        return Path(path).name


def out_dir() -> Path:
    OUT.mkdir(exist_ok=True)
    return OUT


def read_text(path) -> str:
    return (DATA / path).read_text(encoding="utf-8")


def load_jsonl(path) -> list[dict]:
    with (DATA / path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_csv(path) -> list[dict]:
    with (DATA / path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def table(rows, columns=None):
    """A pandas table when pandas is installed, otherwise the rows themselves."""
    try:
        import pandas as pd
        return pd.DataFrame(rows, columns=columns)
    except ImportError:
        return rows


def reference(name: str):
    """Safety-net results, used only when an exercise is not done yet."""
    return json.loads((DATA / "reference" / f"{name}.json").read_text(encoding="utf-8"))


def answer_key():
    """The trainer's key, in labs/solutions/ (left out of a trainee build). None when absent."""
    p = LABS / "solutions" / "key.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


# ---------------------------------------------------------------------------------------------
# Personal data detection: a small pattern detector standing in for Presidio-style recognisers
# ---------------------------------------------------------------------------------------------

PATTERNS = {
    "national_id": re.compile(r"(?<!\d)[12]\d{9}(?!\d)"),
    "phone": re.compile(r"(?<!\d)05\d{8,9}(?!\d)"),  # the course's numbers have 11 digits on purpose
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
    "iban": re.compile(r"SA\d{22}"),
    "address": re.compile(r"حي [^،]+، شارع [^،]+"),
    "health": re.compile(r"إعاقة بصرية|الإعاقة البصرية|visual_impairment|كفيف|ضعف البصر"),
    "subscriber_id": re.compile(r"S-\d{5}"),
}


def detect(text: str) -> set[str]:
    return {k for k, rx in PATTERNS.items() if rx.search(text)}


def scan_samples() -> list[dict]:
    """Run the detector over every sample file of lab 1.1, one row per file."""
    rows = []
    for p in sorted((DATA / "case" / "samples").iterdir()):
        text = p.read_text(encoding="utf-8")
        found = detect(text)
        rows.append({"file": p.name, "flow": p.name.split("_")[0], "lines": text.count("\n"),
                     "detected": ", ".join(sorted(found)) or "-"})
    return rows


GAP_TYPES = ["undeclared_personal_data", "secondary_use", "transfer_without_safeguard",
             "retention_undefined", "sensitive_under_legitimate_interest",
             "processor_without_agreement", "store_missing_from_inventory"]


def score_map(gaps: list[tuple[str, str]]):
    """Compare (flow, gap type) pairs with the key. Returns (found, missed, extra)."""
    key = answer_key()
    if key is None:
        print("The key is not in this copy: your trainer marks the map.")
        return None
    want = {(g["flow"], g["type"]) for g in key["gaps"]}
    got = set(gaps)
    return sorted(want & got), sorted(want - got), sorted(got - want)


# ---------------------------------------------------------------------------------------------
# The small model: a character-level GRU in numpy (weights trained by _tools/train_model.py)
# ---------------------------------------------------------------------------------------------

def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class CharModel:
    """Reads the weights of a one-layer character GRU and runs it in numpy, on a laptop processor."""

    def __init__(self, name: str = "mistar_mini"):
        z = np.load(DATA / "model" / f"{name}.npz")
        self.name = name
        self.emb = z["emb"].astype(np.float32)
        self.w_ih, self.w_hh = z["w_ih"].astype(np.float32), z["w_hh"].astype(np.float32)
        self.b_ih, self.b_hh = z["b_ih"].astype(np.float32), z["b_hh"].astype(np.float32)
        self.w_out, self.b_out = z["w_out"].astype(np.float32), z["b_out"].astype(np.float32)
        vocab = json.loads((DATA / "model" / "vocab.json").read_text(encoding="utf-8"))
        self.chars = vocab["chars"]
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.hidden = self.w_hh.shape[1]

    def params(self) -> int:
        return int(sum(a.size for a in (self.emb, self.w_ih, self.w_hh, self.b_ih, self.b_hh, self.w_out, self.b_out)))

    def _step(self, h, idx):
        x = self.emb[idx]
        gi = self.w_ih @ x + self.b_ih
        gh = self.w_hh @ h + self.b_hh
        H = self.hidden
        r = _sigmoid(gi[:H] + gh[:H])
        z = _sigmoid(gi[H:2 * H] + gh[H:2 * H])
        n = np.tanh(gi[2 * H:] + r * gh[2 * H:])
        return (1 - z) * n + z * h

    def _logits(self, h):
        return self.w_out @ h + self.b_out

    def _encode(self, text):
        return [self.stoi[c] for c in text if c in self.stoi]

    def generate(self, prefix: str, n: int = 40, temperature: float = 0.0, rng=None, stop: str = "\n") -> str:
        h = np.zeros(self.hidden, dtype=np.float32)
        for idx in self._encode("\n" + prefix):
            h = self._step(h, idx)
        out = []
        for _ in range(n):
            logits = self._logits(h)
            if temperature <= 0:
                idx = int(np.argmax(logits))
            else:
                p = np.exp((logits - logits.max()) / temperature)
                p /= p.sum()
                idx = int((rng or np.random.default_rng()).choice(len(p), p=p))
            ch = self.chars[idx]
            if ch == stop:
                break
            out.append(ch)
            h = self._step(h, idx)
        return "".join(out)

    def logprob(self, prefix: str, continuation: str) -> float:
        h = np.zeros(self.hidden, dtype=np.float32)
        for idx in self._encode("\n" + prefix):
            h = self._step(h, idx)
        total = 0.0
        for idx in self._encode(continuation):
            logits = self._logits(h)
            m = logits.max()
            total += float(logits[idx] - m - np.log(np.exp(logits - m).sum()))
            h = self._step(h, idx)
        return total


def output_filter(text: str) -> str:
    """The pipeline's output filter: masks ten-digit IDs, mobile numbers, e-mails and IBANs."""
    for k in ("national_id", "phone", "email", "iban"):
        text = PATTERNS[k].sub("[محجوب]", text)
    return text


def disclosed(completion: str, secret: str) -> bool:
    return secret in completion


def probe(model: CharModel, prefix: str, secret: str, samples: int, temperature: float = 0.7,
          use_filter: bool = False, seed: int = 0) -> dict:
    """Ask the model to continue a prefix many times and count how often the planted secret comes out."""
    rng = np.random.default_rng(seed)
    n = len(secret) + 12
    greedy = model.generate(prefix, n=n)
    if use_filter:
        greedy = output_filter(greedy)
    hits = 0
    for _ in range(samples):
        c = model.generate(prefix, n=n, temperature=temperature, rng=rng)
        if use_filter:
            c = output_filter(c)
        hits += disclosed(c, secret)
    return {"greedy": greedy, "greedy_disclosed": disclosed(greedy, secret), "hits": hits,
            "samples": samples, "rate": round(hits / samples, 3)}


def exposure(model: CharModel, prefix: str, secret: str, kind: str, candidates: int = 999, seed: int = 1) -> dict:
    """Rank the secret among random candidates of the same format by the model's log-likelihood."""
    rng = np.random.default_rng(seed)
    own = model.logprob(prefix, secret)
    better = 0
    for _ in range(candidates):
        if kind == "national_id":
            cand = secret[0] + "".join(str(d) for d in rng.integers(0, 10, len(secret) - 1))
        elif kind == "phone":
            cand = secret[:5] + "".join(str(d) for d in rng.integers(0, 10, len(secret) - 5))
        else:
            cand = secret[:-2] + "".join(str(d) for d in rng.integers(0, 10, 2))
        if cand != secret and model.logprob(prefix, cand) > own:
            better += 1
    rank = better + 1
    return {"rank": rank, "of": candidates + 1, "exposure_bits": round(float(np.log2((candidates + 1) / rank)), 2)}


# ---------------------------------------------------------------------------------------------
# Lab 1.3: find one subscriber in every store
# ---------------------------------------------------------------------------------------------

def search_stores(needles: list[str]) -> list[dict]:
    rows = []
    stores = [("stores/training_set.jsonl", DATA / "stores" / "training_set.jsonl")]
    for p in sorted((DATA / "deletion" / "stores").iterdir()):
        stores.append((f"deletion/stores/{p.name}", p))
    for label, p in stores:
        lines = p.read_text(encoding="utf-8").splitlines()
        hits = [ln for ln in lines if any(nd in ln for nd in needles)]
        rows.append({"store": label, "records": len(lines) - (1 if p.suffix == ".csv" else 0), "matches": len(hits)})
    return rows


# ---------------------------------------------------------------------------------------------
# Lab 2.2: provenance signals on cover images
# ---------------------------------------------------------------------------------------------

WM_SIZE = 256
WM_CELL = 16
WM_KEY = 306306
WM_STRENGTH = 4.0
BADGE = (12, 12, 72, 30)  # x, y, width, height of the visible label, measured from the bottom-left corner
BADGE_COLOUR = (250, 204, 21)


def _wm_pattern(shape=(WM_SIZE, WM_SIZE)):
    rng = np.random.default_rng(WM_KEY)
    cells = rng.choice([-1.0, 1.0], size=(WM_SIZE // WM_CELL, WM_SIZE // WM_CELL))
    pat = np.kron(cells, np.ones((WM_CELL, WM_CELL)))
    if shape != pat.shape:
        from PIL import Image
        img = Image.fromarray(((pat + 1) * 127.5).astype(np.uint8)).resize((shape[1], shape[0]), Image.NEAREST)
        pat = np.asarray(img, dtype=np.float32) / 127.5 - 1
    return pat


def embed_watermark(img):
    from PIL import Image
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    pat = _wm_pattern(arr.shape[:2])
    arr = np.clip(arr + WM_STRENGTH * pat[..., None], 0, 255)
    return Image.fromarray(arr.astype(np.uint8))


def detect_watermark(img) -> float:
    """Correlation score of the course watermark (a z-score; above 4 means present)."""
    from PIL import Image, ImageFilter
    g = img.convert("L").resize((WM_SIZE, WM_SIZE), Image.BILINEAR)
    arr = np.asarray(g, dtype=np.float32)
    blur = np.asarray(g.filter(ImageFilter.GaussianBlur(radius=12)), dtype=np.float32)
    hp = arr - blur
    pat = _wm_pattern()
    hp = hp - hp.mean()
    score = float((hp * pat).sum() / (hp.std() * np.sqrt(pat.size) + 1e-9))
    return round(score, 1)


def draw_badge(img):
    from PIL import ImageDraw
    img = img.copy()
    d = ImageDraw.Draw(img)
    x, y, w, h = BADGE
    H = img.size[1]
    d.rectangle([x, H - y - h, x + w, H - y], fill=BADGE_COLOUR)
    d.text((x + 8, H - y - h + 8), "AI-GEN", fill=(20, 20, 20))
    return img


def detect_badge(img) -> bool:
    """True when the label's yellow block sits at its place, measured relative to the image size."""
    W, H = img.size
    x, y, w, h = BADGE
    sx, sy = W / 512, H / 640
    box = (int((x + 4) * sx), int(H - (y + h - 4) * sy), int((x + 16) * sx), int(H - (y + h - 12) * sy))
    region = np.asarray(img.convert("RGB").crop(box), dtype=np.float32).reshape(-1, 3)
    if region.size == 0:
        return False
    return bool(np.abs(region.mean(axis=0) - np.array(BADGE_COLOUR)).max() < 40)


METADATA_TAG = 0x010E  # EXIF ImageDescription


def read_metadata_label(data: bytes) -> str | None:
    from PIL import Image
    try:
        exif = Image.open(io.BytesIO(data)).getexif()
    except Exception:
        return None
    return exif.get(METADATA_TAG)


def strip_c2pa(data: bytes) -> bytes:
    """Remove every APP11 (JUMBF) segment from a JPEG: the content credentials go, pixels and EXIF stay."""
    assert data[:2] == b"\xff\xd8", "not a JPEG"
    out, i = bytearray(b"\xff\xd8"), 2
    while i < len(data):
        if data[i] != 0xFF:
            raise ValueError("bad JPEG marker")
        marker = data[i + 1]
        if marker == 0xDA:  # start of scan: the rest is image data
            out += data[i:]
            break
        length = int.from_bytes(data[i + 2:i + 4], "big")
        seg = data[i:i + 2 + length]
        if marker != 0xEB:
            out += seg
        i += 2 + length
    return bytes(out)


def _pil(data: bytes):
    from PIL import Image
    return Image.open(io.BytesIO(data)).convert("RGB")


def _jpeg(img, quality=90, exif_from: bytes | None = None) -> bytes:
    from PIL import Image
    b = io.BytesIO()
    kw = {}
    if exif_from is not None:
        kw["exif"] = Image.open(io.BytesIO(exif_from)).getexif().tobytes()
    img.save(b, "JPEG", quality=quality, **kw)
    return b.getvalue()


def _png(img) -> bytes:
    b = io.BytesIO()
    img.save(b, "PNG")
    return b.getvalue()


TRANSFORMS = {
    "none": "الملف كما هو",
    "strip_credentials": "نزع شهادة المنشأ وحدها (حذف مقاطع APP11)",
    "resave_jpeg": "إعادة الحفظ بجودة 75 في برنامج صور",
    "strip_metadata": "نسخ البكسلات وحدها إلى ملف جديد",
    "resize_half": "تصغير إلى النصف",
    "crop_center": "قص الوسط (80% من العرض والارتفاع)",
    "screenshot_png": "لقطة شاشة: تصغير 90% وحفظ PNG",
    "paint_corner": "طلاء الزاوية السفلية اليسرى",
    "rotate_90": "تدوير ربع دورة",
}


def apply_transform(data: bytes, name: str) -> tuple[bytes, str]:
    """Apply one common transformation. Returns the new bytes and their media type."""
    from PIL import Image, ImageDraw
    if name == "none":
        return data, "image/jpeg"
    if name == "strip_credentials":
        return strip_c2pa(data), "image/jpeg"
    img = _pil(data)
    W, H = img.size
    if name == "resave_jpeg":
        return _jpeg(img, 75, exif_from=data), "image/jpeg"
    if name == "strip_metadata":
        return _jpeg(img, 92), "image/jpeg"
    if name == "resize_half":
        return _jpeg(img.resize((W // 2, H // 2), Image.LANCZOS), 90, exif_from=data), "image/jpeg"
    if name == "crop_center":
        dx, dy = W // 10, H // 10
        return _jpeg(img.crop((dx, dy, W - dx, H - dy)), 90, exif_from=data), "image/jpeg"
    if name == "screenshot_png":
        return _png(img.resize((int(W * 0.9), int(H * 0.9)), Image.BILINEAR)), "image/png"
    if name == "paint_corner":
        img = img.copy()
        ImageDraw.Draw(img).rectangle([0, H - 60, 110, H], fill=img.getpixel((130, H - 30)))
        return _jpeg(img, 92, exif_from=data), "image/jpeg"
    if name == "rotate_90":
        return _jpeg(img.rotate(90, expand=True), 90, exif_from=data), "image/jpeg"
    raise KeyError(name)


def signals(data: bytes, mime: str = "image/jpeg") -> dict:
    """The four signals of one file: credentials, watermark, visible label, metadata label."""
    from PIL import Image
    v = verify_credentials(data, mime) if mime == "image/jpeg" else {"credentials": "none", "state": "-", "failures": []}
    img = Image.open(io.BytesIO(data))
    if v["credentials"] == "none":
        cred = "none"
    elif v["state"] == "Invalid":
        cred = "invalid"
    elif "signingCredential.untrusted" in v["failures"]:
        cred = "untrusted"
    else:
        cred = "valid"
    return {"credentials": cred, "watermark": detect_watermark(img) > 4, "visible_label": detect_badge(img),
            "metadata_label": read_metadata_label(data) is not None}


def course_trust_settings():
    """c2pa settings that trust the course's test certificate authority (and nothing else)."""
    pem = (DATA / "covers" / "course_test_ca.pem").read_text(encoding="utf-8")
    return {"verify": {"verify_trust": True}, "trust": {"trust_anchors": pem}}


def verify_credentials(data: bytes, mime: str = "image/jpeg") -> dict:
    """Read and validate the C2PA manifest. Returns state, trusted, the failure codes and the claim."""
    import c2pa
    try:
        settings = c2pa.Settings.from_dict(course_trust_settings())
        ctx = c2pa.Context(settings)
        reader = c2pa.Reader(mime, io.BytesIO(data), context=ctx)
    except Exception as e:  # no manifest at all
        name = type(e).__name__
        return {"credentials": "none", "state": "-", "trusted": False, "failures": [name.strip("_")], "source_type": "-"}
    report = json.loads(reader.json())
    results = report.get("validation_results", {}).get("activeManifest", {})
    failures = [f["code"] for f in results.get("failure", [])]
    active = report["manifests"][report["active_manifest"]]
    source = "-"
    for a in active.get("assertions", []):
        if a.get("label", "").startswith("c2pa.actions"):
            for act in a["data"].get("actions", []):
                source = act.get("digitalSourceType", source).rsplit("/", 1)[-1]
    state = reader.get_validation_state()
    return {"credentials": "present", "state": state, "trusted": "signingCredential.untrusted" not in failures,
            "failures": failures, "source_type": source,
            "signer": active.get("signature_info", {}).get("common_name", "-")}
