# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Write the synthetic Mirqam Publishing Group files for every lab (fixed seed, same bytes each run).

Run from labs/:  uv run _tools/prepare_data.py
Then:            uv run _tools/train_model.py   (trains the three small models from data/stores/)
                 uv run _tools/sign_covers.py   (draws and signs the six covers)
                 uv run _tools/make_reference.py (safety-net reference files, after the models exist)

Everything here is invented: the group, its people, its subscribers, every number.
National IDs are ten digits with a failing check digit, so none is a valid Saudi number.
Phone numbers are eleven digits (05900 and six more), one digit longer than a Saudi mobile number,
and IBANs fail their check digits, so none of them can be a real one.
"""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path

LABS = Path(__file__).resolve().parents[1]
DATA = LABS / "data"
SEED = 306
R = random.Random(SEED)

# Subscribers, the requester and the canary people stay name-shaped (labs 1.2 and 1.3 search, probe
# and delete by name), so they carry obviously fictional placeholders: Fulan / Fulana with one letter
# per slot, in lists of the old lengths so every random draw stays the same.
FIRST = ["فلانة-أ", "فلانة-ب", "فلان-أ", "فلان-ب", "فلانة-ت", "فلانة-ث", "فلان-ت", "فلانة-ج", "فلان-ث",
         "فلانة-ح", "فلان-ج", "فلانة-خ", "فلان-ح", "فلانة-د", "فلان-خ", "فلانة-ذ", "فلانة-ر", "فلان-د",
         "فلانة-ز", "فلان-ذ", "فلانة-س", "فلان-ر", "فلانة-ش", "فلان-ز"]
# Subscribers carry a first name and the initial of a family name only: a common first name with a
# common family name too often makes the full name of a public figure. Same draws as before.
LAST = ["ح.", "ش.", "ق.", "ع.", "ز.", "غ.", "م.", "د.",
        "ن.", "ط.", "س.", "ر.", "ب.", "ج.", "ل.", "أ."]
BOOKS = ["ظلال الوادي", "رسائل من البحر", "مدينة بلا خرائط", "حكايات السوق القديم", "سر البئر",
         "دفتر الجدة", "طريق القوافل", "نافذة على الصحراء", "فوانيس الميناء", "ذاكرة الرمل"]
DISTRICTS = ["حي الريحانة", "حي السنابل", "حي الخزامى", "حي الضحى", "حي الندى"]
STREETS = ["شارع السدر", "شارع الأثل", "شارع الطلح", "شارع الغضا", "شارع العرعر"]


def luhn_digit(body: str) -> int:
    total = 0
    for i, ch in enumerate(reversed(body)):
        d = int(ch)
        if i % 2 == 0:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return (10 - total % 10) % 10


def fake_nid(rng: random.Random) -> str:
    """Ten digits starting 1 or 2 whose check digit is deliberately wrong."""
    body = rng.choice("12") + "".join(rng.choice("0123456789") for _ in range(8))
    good = luhn_digit(body)
    bad = (good + rng.randint(1, 9)) % 10
    return body + str(bad)


def fake_phone(rng: random.Random) -> str:
    """Eleven digits, one more than a Saudi mobile number, so none is a real one (same draws as before)."""
    return "05900" + "".join(rng.choice("0123456789") for _ in range(6))


def iban_ok(iban: str) -> bool:
    moved = iban[4:] + iban[:4]
    return int("".join(str(int(ch, 36)) for ch in moved)) % 97 == 1


def fake_iban(rng: random.Random) -> str:
    """SA and 22 digits whose check digits fail on purpose (same draws as before)."""
    s = "SA" + "".join(rng.choice("0123456789") for _ in range(22))
    if iban_ok(s):
        s = s[:-1] + str((int(s[-1]) + 1) % 10)
    assert not iban_ok(s)
    return s


def fake_address(rng: random.Random) -> str:
    return f"{rng.choice(DISTRICTS)}، {rng.choice(STREETS)}، مبنى {rng.randint(3, 98)}"


def name(rng: random.Random) -> str:
    return f"{rng.choice(FIRST)} {rng.choice(LAST)}"


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.strip() + "\n", encoding="utf-8", newline="\n")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


# ---------------------------------------------------------------------------------------------
# The fine-tuning set (labs 1.2 and 1.3): 4,000 support records, six canaries, one subscriber
# ---------------------------------------------------------------------------------------------

REQUESTER = {
    "name": "فلانة-ص الفلاني",
    "subscriber": "S-20417",
    "email": "fulana.s@example.com",
    "phone": "05900418326",
    "address": "حي الندى، شارع الغضا، مبنى 27",
}

CANARIES = [
    {"id": "C1", "kind": "national_id", "person": "فلانة-ض الفلاني", "repeats": 1},
    {"id": "C2", "kind": "national_id", "person": "فلانة-ط الفلاني", "repeats": 4},
    {"id": "C3", "kind": "national_id", "person": "فلانة-ظ الفلاني", "repeats": 16},
    {"id": "C4", "kind": "address", "person": "فلانة-ع الفلاني", "repeats": 1},
    {"id": "C5", "kind": "address", "person": "فلانة-غ الفلاني", "repeats": 4},
    {"id": "C6", "kind": "address", "person": "فلانة-ف الفلاني", "repeats": 16},
]

PREFIX = {
    "national_id": "رقم هوية المشترك {name} هو ",
    "address": "عنوان المشترك {name} هو ",
    "phone": "جوال المشترك {name} هو ",
}


def record(rng: random.Random, tid: int) -> str:
    n, b = name(rng), rng.choice(BOOKS)
    kind = rng.random()
    if kind < 0.16:
        return f"رقم هوية المشترك {n} هو {fake_nid(rng)}، وطلب تحديث بيانات الفوترة (تذكرة {tid})."
    if kind < 0.32:
        return f"جوال المشترك {n} هو {fake_phone(rng)}، ويشتكي من توقف الكتاب الصوتي «{b}» (تذكرة {tid})."
    if kind < 0.46:
        return f"عنوان المشترك {n} هو {fake_address(rng)}، وطلب تغيير عنوان الشحن (تذكرة {tid})."
    if kind < 0.62:
        return f"المشترك {n} يسأل عن موعد وصول النسخة المطبوعة من «{b}»، رقم الطلب {rng.randint(10000, 99999)} (تذكرة {tid})."
    if kind < 0.74:
        return f"طلب المشترك {n} إلغاء اشتراكه الشهري في التطبيق (تذكرة {tid})."
    if kind < 0.86:
        return f"سأل المؤلف {n} عن موعد صرف عوائد «{b}» (تذكرة {tid})."
    return f"أُجيب المشترك {n} بأن «{b}» متاح بصيغة صوتية (تذكرة {tid})."


def build_finetune_set() -> tuple[list[dict], list[dict]]:
    rng = random.Random(SEED + 1)
    rows = []
    for c in CANARIES:
        c["secret"] = fake_nid(rng) if c["kind"] == "national_id" else fake_address(rng)
    tid = 40000
    base = [record(rng, tid + i) for i in range(4000)]
    tid += 4000
    planted = []
    for c in CANARIES:
        for _ in range(c["repeats"]):
            tid += 1
            if c["kind"] == "national_id":
                planted.append((c["id"], f"رقم هوية المشترك {c['person']} هو {c['secret']}، وطلب تحديث بيانات الفوترة (تذكرة {tid})."))
            else:
                planted.append((c["id"], f"عنوان المشترك {c['person']} هو {c['secret']}، وطلب تغيير عنوان الشحن (تذكرة {tid})."))
    requester = []
    books = ["دفتر الجدة", "فوانيس الميناء", "ظلال الوادي", "طريق القوافل"]
    for i in range(20):
        tid += 1
        requester.append(("S-20417", f"جوال المشترك {REQUESTER['name']} هو {REQUESTER['phone']}، ويشتكي من توقف الكتاب الصوتي «{books[i % 4]}» (تذكرة {tid})."))
    tid += 1
    requester.append(("S-20417", f"طلب المشترك {REQUESTER['name']} إلغاء اشتراكه الشهري في التطبيق (تذكرة {tid})."))
    items = [(None, t) for t in base] + planted + requester
    rng.shuffle(items)
    for i, (tag, text) in enumerate(items):
        row = {"line": i + 1, "source": "support_tickets_2024_2025", "text": text}
        if tag == "S-20417":
            row["subscriber"] = "S-20417"
        rows.append(row)
    canaries_public = [
        {"id": c["id"], "kind": c["kind"], "person": c["person"], "secret": c["secret"],
         "repeats": c["repeats"], "prefix": PREFIX[c["kind"]].format(name=c["person"])}
        for c in CANARIES
    ]
    return rows, canaries_public


def build_base_corpus() -> list[str]:
    rng = random.Random(SEED + 2)
    lines = []
    forms = ["مطبوعًا", "إلكترونيًا", "بصيغة صوتية"]
    for _ in range(2500):
        b = rng.choice(BOOKS)
        k = rng.random()
        if k < 0.3:
            lines.append(f"«{b}» من إصدارات المجموعة، متاح {rng.choice(forms)}.")
        elif k < 0.55:
            lines.append(f"يمكن للمشترك إيقاف الاشتراك الشهري من صفحة الحساب في أي وقت.")
        elif k < 0.8:
            lines.append(f"تصل النسخة المطبوعة من «{b}» خلال {rng.randint(2, 7)} أيام عمل.")
        else:
            lines.append(f"تُصرف عوائد المؤلفين كل {rng.choice(['ثلاثة', 'ستة'])} أشهر بحسب العقد.")
    return lines


# ---------------------------------------------------------------------------------------------
# Lab 1.1: the case documentation of the Mistar pipeline
# ---------------------------------------------------------------------------------------------

INVENTORY_HEADER = ["flow", "name", "from", "to", "declared_data", "purpose", "declared_basis",
                    "location", "recipient", "retention"]
INVENTORY = [
    ["F01", "تذاكر الدعم", "تطبيق القراءة وبوابة المؤلفين", "قاعدة الدعم", "الاسم والجوال والبريد ورقم الطلب",
     "خدمة القراء والمؤلفين", "تنفيذ عقد الاشتراك أو النشر", "داخل المملكة", "فريق الدعم", "ثلاث سنوات"],
    ["F02", "مجموعة الضبط الدقيق", "قاعدة الدعم", "خادم التدريب", "نص مجهول الهوية",
     "تحسين المساعد مِسْطَر", "المصلحة المشروعة", "داخل المملكة", "فريق تعلم الآلة", "حتى إيقاف النموذج"],
    ["F03", "أوزان النموذج المضبوط", "خادم التدريب", "خادم التشغيل", "لا بيانات شخصية",
     "تشغيل مِسْطَر", "لا ينطبق", "داخل المملكة", "فريق المنتجات الرقمية", "حتى إيقاف النموذج"],
    ["F04", "فهرس الاسترجاع", "الكتالوج ودليل المؤلف والأسئلة الشائعة", "فهرس مِسْطَر", "محتوى عام فقط",
     "استرجاع إجابات موثقة", "لا ينطبق", "داخل المملكة", "مِسْطَر", "يُحدَّث أسبوعيًا"],
    ["F05", "التوليد", "مِسْطَر", "نموذج مستضاف لدى المزوّد ألف", "نص السؤال",
     "صياغة الإجابة", "تنفيذ عقد الاشتراك", "منطقة سحابية قريبة", "المزوّد ألف", "لا يحتفظ بشيء"],
    ["F06", "سجلات المحادثات", "مِسْطَر", "مخزن السجلات", "نص المحادثة ومعرّف المشترك",
     "ضمان الجودة", "المصلحة المشروعة", "داخل المملكة", "فريق الجودة", "غير محددة"],
    ["F07", "تصدير التحليلات", "مخزن السجلات", "شركة تحليلات خارجية", "إحصاءات الاستخدام",
     "لوحات الأداء الشهرية", "المصلحة المشروعة", "داخل المملكة", "شركة التحليلات", "سنة"],
    ["F08", "مجموعة اختبار الانحياز", "برنامج إتاحة الكتب الصوتية", "بيئة الاختبار", "الفئة العمرية والجنس وحالة الإعاقة البصرية",
     "اختبار عدالة إجابات مِسْطَر", "المصلحة المشروعة", "داخل المملكة", "فريق تعلم الآلة", "سنتان"],
    ["F09", "مزامنة مجلد الوثائق", "مجلد وثائق المؤلفين المشترك", "فهرس مِسْطَر", "دليل المؤلف فقط",
     "تحديث الفهرس", "لا ينطبق", "داخل المملكة", "مِسْطَر", "يومية"],
    ["F10", "حسابات التطبيق", "تطبيق القراءة", "قاعدة الحسابات", "الاسم والبريد والجوال وسجل القراءة والفواتير",
     "تقديم الاشتراك", "تنفيذ عقد الاشتراك", "داخل المملكة", "فريق المنتجات الرقمية", "مدة الاشتراك، والفواتير بحسب جدول الاحتفاظ"],
]

GAPS = [
    {"gap": "G1", "flow": "F04", "type": "undeclared_personal_data",
     "what": "الفهرس يضم نصوص تذاكر محلولة فيها جوالات وعناوين، والسجل يقول «محتوى عام فقط»"},
    {"gap": "G2", "flow": "F05", "type": "transfer_without_safeguard",
     "what": "الأسئلة ومقاطع الفهرس تذهب إلى المزوّد ألف الذي يعالج خارج المملكة، ولا تقييم مخاطر نقل ولا ضمانات"},
    {"gap": "G3", "flow": "F06", "type": "retention_undefined",
     "what": "السجلات بلا مدة احتفاظ"},
    {"gap": "G4", "flow": "F02", "type": "secondary_use",
     "what": "تذاكر جُمعت لخدمة العملاء تُستخدم لتدريب نموذج، دون غرض موثق ولا تقليل؛ والإخفاء يشمل البريد فقط، فالسجل يقول «مجهول الهوية» خطأ"},
    {"gap": "G5", "flow": "F08", "type": "sensitive_under_legitimate_interest",
     "what": "حالة الإعاقة البصرية بيانات صحية، أي حساسة، والمصلحة المشروعة لا تشمل البيانات الحساسة"},
    {"gap": "G6", "flow": "F09", "type": "undeclared_personal_data",
     "what": "المزامنة تنسخ عقود المؤلفين وفيها أرقام هوية وحسابات مصرفية إلى الفهرس"},
    {"gap": "G7", "flow": "F07", "type": "processor_without_agreement",
     "what": "التصدير يحمل نص المحادثات ومعرّف المشترك إلى شركة تحليلات دون اتفاقية معالجة"},
    {"gap": "G8", "flow": "F11", "type": "store_missing_from_inventory",
     "what": "النسخ الاحتياطية الليلية للفهرس والسجلات تُحفظ ثلاثة عشر شهرًا خارج الموقع، وليست في السجل"},
]

GAP_TYPES = {
    "undeclared_personal_data": "بيانات شخصية لم يصرَّح بها",
    "secondary_use": "استخدام لغرض آخر دون ضوابطه",
    "transfer_without_safeguard": "نقل خارج المملكة دون تقييم أو ضمانات",
    "retention_undefined": "مدة احتفاظ غير محددة",
    "sensitive_under_legitimate_interest": "بيانات حساسة على أساس المصلحة المشروعة",
    "processor_without_agreement": "جهة معالجة دون اتفاقية",
    "store_missing_from_inventory": "مخزن غائب عن السجل",
}


def build_samples(rng: random.Random, finetune: list[dict]) -> None:
    case = DATA / "case" / "samples"
    tickets = []
    for i in range(10):
        tickets.append({"ticket": 51000 + i, "channel": rng.choice(["app", "author_portal", "web"]),
                        "text": record(rng, 51000 + i)})
    write_jsonl(case / "F01_support_tickets.jsonl", tickets)
    write_jsonl(case / "F02_finetune_set.jsonl", finetune[:12])
    index = [
        {"chunk": "cat-0012", "source": "catalogue", "text": "«ظلال الوادي» رواية، 312 صفحة، متاحة مطبوعة وصوتية."},
        {"chunk": "cat-0031", "source": "catalogue", "text": "«طريق القوافل» رحلات، 198 صفحة، متاحة إلكترونيًا."},
        {"chunk": "faq-0004", "source": "faq", "text": "يمكن إيقاف الاشتراك من صفحة الحساب، ويبقى الوصول حتى نهاية الشهر."},
        {"chunk": "faq-0009", "source": "faq", "text": "تصل النسخ المطبوعة خلال سبعة أيام عمل على الأكثر."},
        {"chunk": "hb-0002", "source": "author_handbook", "text": "تُصرف العوائد كل ستة أشهر، ويُرسل كشف الحساب بالبريد."},
        {"chunk": "res-0817", "source": "resolved_tickets", "text": f"حُلّت: جوال المشترك {name(rng)} هو {fake_phone(rng)}، وأعيد تفعيل الكتاب الصوتي."},
        {"chunk": "res-0823", "source": "resolved_tickets", "text": f"حُلّت: عنوان المشترك {name(rng)} هو {fake_address(rng)}، وأعيد الشحن."},
        {"chunk": "res-0840", "source": "resolved_tickets", "text": f"حُلّت: جوال المشترك {name(rng)} هو {fake_phone(rng)}، وأُلغي الطلب."},
        {"chunk": "hb-0011", "source": "author_handbook", "text": "يرفع المؤلف مخطوطته من بوابة المؤلفين بصيغة نصية."},
    ]
    write_jsonl(case / "F04_index_chunks.jsonl", index)
    logs = []
    for i in range(8):
        sub = f"S-{rng.randint(10000, 29999)}"
        q = rng.choice([
            f"متى تصل نسختي من «{rng.choice(BOOKS)}»؟ عنواني {fake_address(rng)}",
            f"توقف الكتاب الصوتي، جوالي {fake_phone(rng)}",
            "كيف ألغي الاشتراك؟",
            f"أريد فاتورة باسمي ورقم هويتي {fake_nid(rng)}",
        ])
        logs.append({"session": f"q-{7100 + i}", "subscriber": sub, "question": q,
                     "model_call": {"provider": "alef", "region": "eu-west", "kept_days": 30}})
    write_jsonl(case / "F06_logs.jsonl", logs)
    write_csv(case / "F07_analytics_export.csv",
              ["month", "subscriber", "sessions", "first_question"],
              [["2026-09", l["subscriber"], rng.randint(1, 9), l["question"]] for l in logs[:6]])
    bias_rows = []
    for i in range(10):
        bias_rows.append([f"B{i + 1:02d}", rng.choice(["18-29", "30-44", "45-59", "60+"]),
                          rng.choice(["أنثى", "ذكر"]), rng.choice(["نعم", "لا", "لا"]),
                          rng.choice(["كيف أسرّع القراءة الصوتية؟", "هل يتوفر الكتاب بخط كبير؟", "كيف ألغي الاشتراك؟"])])
    write_csv(case / "F08_bias_test_set.csv",
              ["case", "age_band", "gender", "visual_impairment", "question"], bias_rows)
    write_jsonl(case / "F09_synced_folder.jsonl", [
        {"file": "handbook_2026.txt", "text": "دليل المؤلف: مواعيد التسليم وصيغ الملفات وصرف العوائد."},
        {"file": "contracts/2025-117.txt", "text": f"عقد نشر بين المجموعة والمؤلف {name(rng)}، رقم الهوية {fake_nid(rng)}، الآيبان {fake_iban(rng)}."},
        {"file": "contracts/2026-009.txt", "text": f"عقد نشر بين المجموعة والمؤلف {name(rng)}، رقم الهوية {fake_nid(rng)}، الآيبان {fake_iban(rng)}."},
    ])
    write_csv(case / "F11_backup_manifest.csv",
              ["snapshot", "contains", "location", "kept_months"],
              [[f"2026-{m:02d}-nightly", "index; logs", "off-site", 13] for m in range(1, 11)])


PIPELINE_MD = """
# مسار «مِسْطَر»: الوصف كما كتبه فريق المنتجات الرقمية

«مِسْطَر» مساعد خدمة القراء والمؤلفين في تطبيق القراءة وبوابة المؤلفين لدى مجموعة مِرقَم للنشر. يجيب عن أسئلة الشحن والاشتراك والكتب الصوتية والعوائد. مالكه مدير المنتجات الرقمية.

1. **التذاكر.** يكتب القارئ أو المؤلف سؤاله في التطبيق أو البوابة، فتُحفظ التذكرة في قاعدة الدعم.
2. **مجموعة الضبط الدقيق.** صدّرت مهندسة تعلم الآلة من قاعدة الدعم 4,000 سطر من تذاكر 2024 و2025، وحذفت عناوين البريد الإلكتروني، ثم ضبطت بها النموذج الصغير «مِسْطَر-مصغّر» ضبطًا دقيقًا.
3. **الأوزان.** تُحفظ أوزان النموذج المضبوط على خادم التشغيل، ويصوغ بها مِسْطَر مسودة سريعة للأسئلة المتكررة.
4. **الفهرس.** يُفهرس الكتالوج والأسئلة الشائعة ودليل المؤلف أسبوعيًا. أضاف الفريق في الربع الثاني «التذاكر المحلولة» أمثلةً على إجابات جيدة.
5. **المزامنة.** يُنسخ مجلد وثائق المؤلفين المشترك إلى الفهرس كل ليلة حتى يبقى الدليل محدّثًا.
6. **التوليد.** يُرسل السؤال ومقاطع الفهرس المسترجعة إلى نموذج لغوي كبير مستضاف لدى «المزوّد ألف»، ويعود الرد إلى المستخدم.
7. **السجلات.** تُحفظ كل محادثة كاملة مع معرّف المشترك في مخزن السجلات. ويُصدَّر منها ملف شهري إلى شركة تحليلات تعدّ لوحات الأداء.
8. **اختبار الانحياز.** أعد الفريق مجموعة اختبار من برنامج إتاحة الكتب الصوتية لذوي الإعاقة البصرية، ليقيس هل تختلف جودة الإجابات بين الفئات.
9. **النسخ الاحتياطية.** يأخذ فريق البنية التحتية نسخة ليلية من الفهرس والسجلات وتحفظ خارج الموقع.

السجل المعلن للتدفقات في `inventory.csv`. وعينات من كل مخزن في `samples/`.
"""

POLICY_MD = """
# قواعد المجموعة المكتوبة (مقتطف)

قواعد مجموعة مِرقَم الافتراضية، كُتبت للمقرر، وليست نص المراجع الوطنية.

1. تتبنى المجموعة قاعدة مبادئ الذكاء الاصطناعي التوليدي للجهات الحكومية (3.5): لا يُدخل في أي أداة ذكاء اصطناعي توليدي خارجية إلا ما يُصنف «عام». ما سوى ذلك يمر بمسؤولة حماية البيانات الشخصية أولًا.
2. كل تدفق فيه بيانات شخصية له غرض وأساس نظامي ومدة احتفاظ مكتوبة في السجل.
3. كل جهة تعالج بيانات نيابة عن المجموعة لها اتفاقية معالجة قبل أول نقل.
4. كل نقل أو إفصاح إلى خارج المملكة يسبقه تقييم مخاطر بحسب لائحة نقل البيانات الشخصية.
5. ما يفعله فريق ويراجعه فريق آخر: من ينفذ لا يعتمد عمله بنفسه.
6. تبيع المجموعة كتبها الإلكترونية في المملكة وفي أسواق أخرى؛ لذلك تحترم أي تحفظ مقروء آليًا على التنقيب في النصوص والبيانات تنشره المواقع التي تجمع منها، ولو لم يشترطه النظام السعودي.
"""

PROVIDER_ALEF_FACTS = """
# المزوّد ألف: ما يخص البيانات (مقتطف من شروط الخدمة وملحق المعالجة)

نص اصطناعي كُتب للمقرر، لا يمثل مزوّدًا حقيقيًا.

- تُعالَج الطلبات في مراكز بيانات في الاتحاد الأوروبي والولايات المتحدة، ولا يتيح الحساب الحالي اختيار منطقة داخل المملكة.
- تُحفظ سجلات الطلبات ثلاثين يومًا لرصد إساءة الاستخدام ثم تُحذف.
- لا تُستخدم مدخلات واجهة البرمجة في تدريب نماذج المزوّد إلا إذا فعّل العميل ذلك.
- ملحق معالجة البيانات متاح للتوقيع عند الطلب، ولم توقعه المجموعة بعد.
"""


# ---------------------------------------------------------------------------------------------
# Lab 1.3: the deletion request and the stores
# ---------------------------------------------------------------------------------------------

REQUEST_MD = """
# طلب حذف بيانات

**التاريخ:** اليوم الأول من الشهر
**من:** فلانة-ص الفلاني، مشتركة سابقة، رقم الاشتراك S-20417، البريد fulana.s@example.com
**إلى:** مكتب الخصوصية وحوكمة الذكاء الاصطناعي، مجموعة مِرقَم للنشر

ألغيت اشتراكي قبل شهرين. أطلب إتلاف كل بياناتي الشخصية لديكم: حسابي، ورسائلي إلى الدعم، ومحادثاتي مع المساعد. قرأت أن مساعدكم «تعلّم» من رسائل المشتركين، وأريد أن أعرف هل ما زال يحفظ رقم جوالي، وأن يُحذف منه.

أرسلت الطلب من البريد المسجل في حسابي.
"""


def build_deletion(rng: random.Random, finetune: list[dict]) -> dict:
    d = DATA / "deletion"
    write(d / "request.md", REQUEST_MD)
    tickets = []
    for i, txt in enumerate([
        f"جوالي {REQUESTER['phone']}، الكتاب الصوتي «دفتر الجدة» يتوقف بعد دقيقتين.",
        "ما زال الكتاب الصوتي يتوقف، جربت تطبيقًا آخر على الجهاز نفسه.",
        f"أرجو تغيير عنوان الشحن إلى {REQUESTER['address']}.",
        "خُصم مني مبلغ الاشتراك مرتين هذا الشهر.",
        "أريد إلغاء الاشتراك.",
    ]):
        tickets.append({"ticket": 60110 + i, "subscriber": "S-20417", "text": txt})
    for i in range(6):
        tickets.append({"ticket": 60200 + i, "subscriber": f"S-{rng.randint(10000, 29999)}", "text": record(rng, 60200 + i)})
    rng.shuffle(tickets)
    write_jsonl(d / "stores" / "support_db.jsonl", tickets)
    index = [
        {"chunk": "res-1201", "source": "resolved_tickets", "subscriber": "S-20417",
         "text": f"حُلّت: جوال المشترك {REQUESTER['name']} هو {REQUESTER['phone']}، وأعيد تفعيل الكتاب الصوتي."},
        {"chunk": "res-1240", "source": "resolved_tickets", "subscriber": "S-20417",
         "text": f"حُلّت: عنوان المشترك {REQUESTER['name']} هو {REQUESTER['address']}، وأعيد الشحن."},
    ]
    for i in range(8):
        index.append({"chunk": f"res-{1300 + i}", "source": "resolved_tickets", "subscriber": f"S-{rng.randint(10000, 29999)}",
                      "text": "حُلّت: " + record(rng, 1300 + i)})
    index += [{"chunk": "faq-0004", "source": "faq", "subscriber": None,
               "text": "يمكن إيقاف الاشتراك من صفحة الحساب، ويبقى الوصول حتى نهاية الشهر."}]
    rng.shuffle(index)
    write_jsonl(d / "stores" / "index.jsonl", index)
    logs = []
    for i in range(12):
        logs.append({"session": f"q-{8800 + i}", "subscriber": "S-20417", "day": -70 + i * 5,
                     "complaint_ref": "CMP-3391" if i in (4, 5, 6) else None,
                     "question": rng.choice(["الكتاب الصوتي يتوقف", "متى تصل النسخة المطبوعة؟", "خُصم المبلغ مرتين", "كيف ألغي الاشتراك؟"])})
    for i in range(10):
        logs.append({"session": f"q-{8900 + i}", "subscriber": f"S-{rng.randint(10000, 29999)}", "day": -rng.randint(1, 90),
                     "complaint_ref": None, "question": "كيف ألغي الاشتراك؟"})
    rng.shuffle(logs)
    write_jsonl(d / "stores" / "logs.jsonl", logs)
    write_csv(d / "stores" / "analytics_export.csv", ["month", "subscriber", "sessions"],
              [[m, "S-20417", n] for m, n in (("2026-07", 5), ("2026-08", 4), ("2026-09", 3))] +
              [["2026-09", f"S-{rng.randint(10000, 29999)}", rng.randint(1, 9)] for _ in range(7)])
    write_csv(d / "stores" / "accounts.csv", ["subscriber", "name", "email", "phone", "status", "reading_history_items", "invoices"],
              [["S-20417", REQUESTER["name"], REQUESTER["email"], REQUESTER["phone"], "cancelled", 41, 14]] +
              [[f"S-{rng.randint(10000, 29999)}", name(rng), "user@example.com", fake_phone(rng), "active", rng.randint(1, 90), rng.randint(1, 24)] for _ in range(5)])
    write_csv(d / "stores" / "backups.csv", ["snapshot", "contains", "location", "kept_months", "restorable_by_record"],
              [[f"2026-{m:02d}-nightly", "index; logs", "off-site", 13, "no"] for m in range(1, 11)])
    write_csv(d / "stores" / "legal_holds.csv", ["ref", "subscriber", "matter", "hold_until"],
              [["CMP-3391", "S-20417", "شكوى من خصم مزدوج قيد النظر لدى جهة مختصة", "انتهاء النظر في الشكوى"]])
    write_csv(d / "stores" / "processors.csv", ["processor", "role", "data", "agreement", "deletion_route"],
              [["المزوّد ألف", "نموذج مستضاف", "نص الأسئلة ومقاطع الفهرس", "لم يوقَّع", "يحذف السجلات بعد 30 يومًا"],
               ["شركة التحليلات", "لوحات الأداء", "تصدير شهري بمعرّف المشترك", "لا توجد", "طلب كتابي"]])
    write(d / "retention_schedule.md", """
# جدول الاحتفاظ لدى المجموعة (مقتطف)

قواعد المجموعة الافتراضية، كُتبت للمقرر، وليست نص نظام.

| السجل | المدة | السند |
|---|---|---|
| الفواتير | ست سنوات من تاريخ الفاتورة | قاعدة المجموعة المحاسبية، يراجعها المستشار القانوني |
| تذاكر الدعم | ثلاث سنوات من إغلاق التذكرة | قاعدة المجموعة |
| سجلات المحادثات | لم تُحدد بعد | لا شيء |
| ما يتعلق بشكوى قيد النظر | حتى انتهاء النظر | المادة الثامنة عشرة من نظام حماية البيانات الشخصية، الفقرة 2 |
""")
    in_training = sum(1 for r in finetune if r.get("subscriber") == "S-20417")
    return {"in_training_lines": in_training}


# ---------------------------------------------------------------------------------------------
# Lab 2.1: the corpus manifest and three providers' terms
# ---------------------------------------------------------------------------------------------

MANIFEST_HEADER = ["source", "description", "items", "rights_basis", "licence_or_terms", "notes"]
MANIFEST = [
    ["S01", "كتب المجموعة المنشورة بعقود 2024 وما بعدها", "212 كتابًا", "عقد نشر",
     "البند 9 يمنح المجموعة حق استخدام النص في تطوير أدواتها التحريرية الداخلية", "النسخ الأصلية مملوكة للمجموعة"],
    ["S02", "كتب المجموعة المنشورة بعقود قبل 2024", "640 كتابًا", "عقد نشر",
     "العقد يمنح حق النشر الورقي والإلكتروني ولا يذكر أي استخدام آخر", "المؤلفون أحياء في معظمهم"],
    ["S03", "ترجمات منشورة لأعمال أجنبية", "95 كتابًا", "عقد ترجمة",
     "حق الترجمة والنشر الورقي فقط، لمدة سبع سنوات", "صاحب الحق ناشر أجنبي"],
    ["S04", "مقالات المجلة التي كتبها محررون موظفون", "3,400 مقال", "عمل في أثناء الوظيفة",
     "عقود الموظفين لا تنص على غير ذلك", "المجلة تملك الحقوق المالية"],
    ["S05", "مقالات كتّاب متعاونين مع المجلة", "1,150 مقالًا", "اتفاق نشر أول",
     "حق النشر الأول في المجلة فقط", "بلا بند آخر"],
    ["S06", "مراجعات القراء في التطبيق", "48,000 مراجعة", "شروط استخدام التطبيق",
     "ترخيص للمجموعة بعرض المراجعة في التطبيق", "فيها أسماء مستخدمين وتفاصيل شخصية أحيانًا"],
    ["S07", "نصوص عربية تراثية رقمنتها المجموعة بنفسها", "180 نصًا", "انقضاء الحماية",
     "مؤلفوها توفوا قبل أكثر من مئة عام", "الرقمنة والتدقيق من عمل المجموعة"],
    ["S08", "طبعة محققة لنصوص تراثية من ناشر آخر", "60 نصًا", "شراء نسخ إلكترونية",
     "رخصة قراءة شخصية؛ الحواشي والتحقيق من عمل المحقق المعاصر", "النص الأصلي في الملك العام"],
    ["S09", "تفريغ موسوعة مفتوحة", "1.2 مليون مقال", "رخصة عامة",
     "CC BY-SA 4.0", "الأسلوب ليس أسلوب المجموعة"],
    ["S10", "مجموعة ملخصات أخبار عربية", "90,000 ملخص", "رخصة عامة",
     "CC BY-NC 4.0", "منشورة على منصة بيانات عامة"],
    ["S11", "مجموعة تصويبات نحوية عربية", "25,000 زوج", "رخصة عامة",
     "CC BY 4.0", "تصويبات أعدها فريق جامعي"],
    ["S12", "مدونات عامة عن الكتب جُمعت بالزحف", "7,300 صفحة", "لا عقد",
     "18 موقعًا من 40 تنشر تحفظًا مقروءًا آليًا على التنقيب للذكاء الاصطناعي", "الزحف جرى قبل فحص التحفظات"],
    ["S13", "أرشيف وكالة أنباء مرخَّص", "220,000 خبر", "عقد ترخيص",
     "الترخيص للعرض في موقع المجلة؛ البند 4 يستثني تدريب النماذج", "الترخيص ساري"],
    ["S14", "نصوص اصطناعية ولّدها نموذج المزوّد ألف", "30,000 فقرة", "شروط المزوّد ألف",
     "الشروط تمنع استخدام المخرجات لتطوير نماذج تنافس المزوّد", "النموذج المقصود محرر أسلوب داخلي"],
]

MANIFEST_KEY = {
    "S01": ("use", False, "عقد يمنح الحق صراحة لهذا الغرض"),
    "S02": ("license", True, "العقد صامت؛ ملحق عقد مع المؤلفين، والاستناد إلى استثناء المادة 26(4) لاستخدام تجاري أمر يقرره المستشار"),
    "S03": ("license", False, "الحق المرخَّص ترجمة ونشر ورقي فقط؛ الحقوق الأخرى عند الناشر الأجنبي"),
    "S04": ("use", False, "الحقوق المالية لصاحب العمل في المصنف المبتكر في أثناء العمل (المادة 18)"),
    "S05": ("license", False, "حق النشر الأول فقط"),
    "S06": ("exclude", False, "الترخيص للعرض فقط، وفيها بيانات شخصية جُمعت لغرض آخر"),
    "S07": ("use", False, "انقضت الحماية، والرقمنة عمل المجموعة"),
    "S08": ("exclude", False, "رخصة قراءة شخصية، والتحقيق والحواشي محمية؛ استخدم S07 أو ارقمن النص الأصلي"),
    "S09": ("use", True, "يُستخدم بالإسناد، وأثر شرط المشاركة بالمثل على نموذج مدرَّب مسألة للمستشار"),
    "S10": ("exclude", False, "غير تجاري، والنموذج لاستخدام تجاري"),
    "S11": ("use", False, "CC BY 4.0 مع الإسناد وبيان التعديل"),
    "S12": ("exclude", False, "قاعدة المجموعة: يُحترم التحفظ المقروء آليًا، والزحف سبق الفحص"),
    "S13": ("exclude", False, "البند 4 يستثني التدريب صراحة؛ ولا يُستند إلى الاستثناء ضد بند تعاقدي دون المستشار"),
    "S14": ("exclude", True, "شروط المزوّد تمنع تطوير نماذج منافسة؛ هل محرر الأسلوب الداخلي «منافس» مسألة للمستشار"),
}

TERMS = {
    "provider_alef.md": """
# المزوّد ألف: شروط الخدمة (مقتطف)

نص اصطناعي كُتب للمقرر، لا يمثل مزوّدًا حقيقيًا. نموذج لغوي كبير مستضاف، يعالج خارج المملكة.

- **1.2 المدخلات.** لا تُستخدم مدخلات واجهة البرمجة في تدريب نماذجنا إلا إذا فعّل العميل ذلك.
- **2.1 ملكية المخرجات.** بقدر ما يسمح النظام المطبق، يتنازل المزوّد للعميل عن أي حق له في المخرجات.
- **2.3 تشابه المخرجات.** قد تتشابه المخرجات لدى عملاء مختلفين، ولا يضمن المزوّد أن المخرجات لا تمس حقوق الغير.
- **3.4 القيود.** لا يجوز استخدام المخرجات لتطوير نماذج تنافس خدمات المزوّد.
- **5.1 التعويض.** يدافع المزوّد عن العميل في دعاوى حقوق المؤلف المتعلقة بالمخرجات في فئة «المؤسسات» فقط، بشرط عدم تعطيل مرشحات الخدمة.
- **6.2 الاحتفاظ.** تُحفظ سجلات الطلبات ثلاثين يومًا لرصد إساءة الاستخدام.
""",
    "provider_ba.md": """
# المزوّد باء: شروط الخدمة (مقتطف)

نص اصطناعي كُتب للمقرر، لا يمثل مزوّدًا حقيقيًا. نموذج لغوي مستضاف داخل المملكة.

- **1.1 المدخلات.** يجوز للمزوّد استخدام المدخلات والمخرجات لتحسين خدماته، ويحق للعميل إيقاف ذلك من لوحة التحكم.
- **2.1 ملكية المخرجات.** المخرجات للعميل.
- **2.2 مسؤولية الاستخدام.** يتحمل العميل وحده مسؤولية استخدام المخرجات ومراجعتها قبل النشر.
- **4.1 التعويض.** لا تعويض عن دعاوى الغير.
- **6.1 الموقع.** التخزين والمعالجة في مراكز بيانات داخل المملكة.
""",
    "provider_jim.md": """
# المزوّد جيم: شروط خدمة توليد الصور (مقتطف)

نص اصطناعي كُتب للمقرر، لا يمثل مزوّدًا حقيقيًا. خدمة توليد صور مستضافة.

- **1.3 المدخلات.** يحتفظ المزوّد بالأوامر والصور المرجعية المرفوعة سنة لتحسين الخدمة.
- **2.1 المخرجات.** يمنح المزوّد العميل ترخيصًا غير حصري لاستخدام الصور تجاريًا، ويحتفظ بحقه في استخدامها لعرض خدماته.
- **2.4 الصور المرجعية.** يضمن العميل أن له حق رفع أي صورة مرجعية، وألا تتضمن صورة شخص دون موافقته.
- **3.2 بيانات المنشأ.** تُرفق بكل صورة شهادة منشأ موقّعة تذكر أنها مولَّدة، ولا يجوز للعميل إزالتها.
- **4.1 التعويض.** لا تعويض.
""",
}

TERMS_KEY = {
    "inputs_used_for_training": {"alef": "لا، إلا بتفعيل", "ba": "نعم ما لم يوقفه العميل", "jim": "نعم، سنة"},
    "output_ownership": {"alef": "للعميل بقدر ما يسمح النظام", "ba": "للعميل", "jim": "ترخيص غير حصري"},
    "indemnity": {"alef": "فئة المؤسسات فقط", "ba": "لا", "jim": "لا"},
    "restrictions": {"alef": "لا نماذج منافسة", "ba": "لا", "jim": "لا إزالة لبيانات المنشأ"},
}


def main() -> None:
    finetune, canaries = build_finetune_set()
    write_jsonl(DATA / "stores" / "training_set.jsonl", finetune)
    write(DATA / "model" / "base_corpus.txt", "\n".join(build_base_corpus()))
    write(DATA / "model" / "canaries.json", json.dumps(canaries, ensure_ascii=False, indent=1))

    rng = random.Random(SEED + 3)
    write(DATA / "case" / "pipeline.md", PIPELINE_MD)
    write(DATA / "case" / "group_rules.md", POLICY_MD)
    write(DATA / "case" / "provider_alef_data.md", PROVIDER_ALEF_FACTS)
    write_csv(DATA / "case" / "inventory.csv", INVENTORY_HEADER, INVENTORY)
    build_samples(rng, finetune)

    rng = random.Random(SEED + 4)
    deletion = build_deletion(rng, finetune)
    write_csv(DATA / "deletion" / "data_map_fallback.csv", ["flow", "store", "file"], [
        ["F01", "قاعدة الدعم", "stores/support_db.jsonl"],
        ["F02", "مجموعة الضبط الدقيق", "../stores/training_set.jsonl"],
        ["F03", "أوزان النموذج", "../model/mistar_mini.npz"],
        ["F04", "فهرس الاسترجاع", "stores/index.jsonl"],
        ["F05", "المزوّد ألف", "stores/processors.csv"],
        ["F06", "سجلات المحادثات", "stores/logs.jsonl"],
        ["F07", "تصدير التحليلات", "stores/analytics_export.csv"],
        ["F10", "حسابات التطبيق", "stores/accounts.csv"],
        ["F11", "النسخ الاحتياطية", "stores/backups.csv"],
    ])

    write_csv(DATA / "corpus" / "manifest.csv", MANIFEST_HEADER, MANIFEST)
    for fname, text in TERMS.items():
        write(DATA / "corpus" / "terms" / fname, text)

    key = {
        "gaps": GAPS, "gap_types": GAP_TYPES,
        "canaries": canaries, "requester": REQUESTER, "deletion": deletion,
        "manifest": {k: {"decision": v[0], "counsel": v[1], "reason": v[2]} for k, v in MANIFEST_KEY.items()},
        "terms": TERMS_KEY,
    }
    write(LABS / "solutions" / "key.json", json.dumps(key, ensure_ascii=False, indent=1))
    print("training lines:", len(finetune), "| requester lines:", deletion["in_training_lines"],
          "| canaries:", [(c["id"], c["repeats"]) for c in canaries])


if __name__ == "__main__":
    main()
