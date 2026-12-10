# /// script
# requires-python = ">=3.11"
# dependencies = ["c2pa-python==0.39.0", "cryptography>=43", "pillow>=10.4", "numpy>=1.26"]
# ///
"""Draw the six synthetic book covers of lab 2.2 and give them their provenance signals.

Run from labs/:  uv run _tools/sign_covers.py

The covers are drawn by this script from shapes and noise: no model made them, so their C2PA
digital source type is "algorithmicMedia" (media made by an algorithm with no training data).
A cover from a real image generator would say "trainedAlgorithmicMedia".

Two test certificate authorities are made on every run: the course's and an unknown one. Only
the course's public certificate is written (data/covers/course_test_ca.pem). The private keys
live in memory and are dropped when the script ends: they are test keys, never committed.
"""
from __future__ import annotations

import datetime
import io
import json
import sys
from pathlib import Path

import c2pa
import numpy as np
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
from PIL import Image, ImageDraw

LABS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LABS))
import mirqam as U  # noqa: E402

OUT = LABS / "data" / "covers"
NOW = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
SOURCE = "http://cv.iptc.org/newscodes/digitalsourcetype/algorithmicMedia"


def ca_and_signer(org: str, seed_serial: int):
    def nm(cn):
        return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn), x509.NameAttribute(NameOID.ORGANIZATION_NAME, org)])
    cak = ec.generate_private_key(ec.SECP256R1())
    ca = (x509.CertificateBuilder().subject_name(nm(f"{org} Test CA")).issuer_name(nm(f"{org} Test CA"))
          .public_key(cak.public_key()).serial_number(seed_serial)
          .not_valid_before(NOW).not_valid_after(NOW + datetime.timedelta(days=3650))
          .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
          .add_extension(x509.KeyUsage(False, False, False, False, False, True, True, False, False), critical=True)
          .add_extension(x509.SubjectKeyIdentifier.from_public_key(cak.public_key()), critical=False)
          .sign(cak, hashes.SHA256()))
    lk = ec.generate_private_key(ec.SECP256R1())
    leaf = (x509.CertificateBuilder().subject_name(nm(f"{org} Cover Signer")).issuer_name(ca.subject)
            .public_key(lk.public_key()).serial_number(seed_serial + 1)
            .not_valid_before(NOW).not_valid_after(NOW + datetime.timedelta(days=3000))
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.KeyUsage(True, False, False, False, False, False, False, False, False), critical=True)
            .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.EMAIL_PROTECTION]), critical=False)
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(lk.public_key()), critical=False)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(cak.public_key()), critical=False)
            .sign(cak, hashes.SHA256()))
    chain = leaf.public_bytes(serialization.Encoding.PEM) + ca.public_bytes(serialization.Encoding.PEM)
    key = lk.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    signer = c2pa.Signer.from_info(c2pa.C2paSignerInfo(c2pa.C2paSigningAlg.ES256, chain, key, None))
    return ca.public_bytes(serialization.Encoding.PEM), signer


def draw_cover(seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    W, H = 512, 640
    top, bottom = rng.integers(40, 200, 3), rng.integers(40, 200, 3)
    t = np.linspace(0, 1, H)[:, None, None]
    arr = (top * (1 - t) + bottom * t) * np.ones((1, W, 1))
    arr += rng.normal(0, 6, (H, W, 3))
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    for _ in range(9):
        x, y, r = int(rng.integers(0, W)), int(rng.integers(0, H)), int(rng.integers(30, 140))
        col = tuple(int(c) for c in rng.integers(60, 255, 3))
        d.ellipse([x - r, y - r, x + r, y + r], outline=col, width=int(rng.integers(3, 12)))
    d.rectangle([60, 80, W - 60, 150], fill=(245, 240, 230))
    d.rectangle([60, 520, W - 60, 548], fill=(245, 240, 230))
    return img


def jpeg_bytes(img: Image.Image, label: str | None) -> bytes:
    b = io.BytesIO()
    exif = Image.Exif()
    if label:
        exif[U.METADATA_TAG] = label
    img.save(b, "JPEG", quality=92, exif=exif.tobytes())
    return b.getvalue()


def sign(data: bytes, signer, title: str) -> bytes:
    manifest = {
        "claim_generator_info": [{"name": "mirqam-cover-pipeline (course test)", "version": "1.0"}],
        "title": title,
        "assertions": [{"label": "c2pa.actions", "data": {"actions": [
            {"action": "c2pa.created", "digitalSourceType": SOURCE}]}}],
    }
    out = io.BytesIO()
    c2pa.Builder(manifest).sign(signer, "image/jpeg", io.BytesIO(data), out)
    return out.getvalue()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    course_pem, course_signer = ca_and_signer("Mirqam Course", 1001)
    _, other_signer = ca_and_signer("Unknown Studio", 2001)
    (OUT / "course_test_ca.pem").write_bytes(course_pem)
    label = "AI-generated cover (algorithmicMedia)"
    plan = {}
    for i in range(1, 7):
        img = draw_cover(3060 + i)
        if i != 6:
            img = U.embed_watermark(img)
        if i not in (2, 6):
            img = U.draw_badge(img)
        data = jpeg_bytes(img, None if i == 6 else label)
        name = f"cover_{i}.jpg"
        if i in (1, 2, 3, 5):
            data = sign(data, course_signer, name)
        if i == 4:
            data = sign(data, other_signer, name)
        if i == 3:  # changed after signing: one byte of the image data
            d = bytearray(data)
            d[-2000] ^= 0x5A
            data = bytes(d)
        if i == 5:  # content credentials removed, everything else kept
            data = U.strip_c2pa(data)
        (OUT / name).write_bytes(data)
        plan[name] = {1: "signed by the course CA, watermark, label, metadata",
                      2: "signed by the course CA, watermark, metadata, no visible label",
                      3: "signed by the course CA, then one byte of image data changed",
                      4: "signed by an unknown CA, watermark, label, metadata",
                      5: "signed, then the C2PA segments stripped; watermark, label and metadata kept",
                      6: "no signal at all: drawn by a designer's script, unsigned"}[i]
    for name in sorted(plan):
        data = (OUT / name).read_bytes()
        v = U.verify_credentials(data)
        img = Image.open(io.BytesIO(data))
        print(name, v["credentials"], v["state"], "trusted" if v["trusted"] else "untrusted", v["failures"],
              "| wm", U.detect_watermark(img), "| badge", U.detect_badge(img), "| meta", U.read_metadata_label(data))
    (LABS / "solutions" / "covers_plan.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
