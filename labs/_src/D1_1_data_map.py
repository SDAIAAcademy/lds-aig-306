# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26", "pandas>=2.2", "ipython>=8"]
# ///
# %% [markdown]
# # المختبر 1.1 · خريطة البيانات الشخصية
#
# اليوم 1 · الجلسة 1 (أين تسكن البيانات الشخصية في مسار الذكاء الاصطناعي) · 60 د.
#
# يقول السجل المعلن لمسار «مِسْطَر» إن أغلب مخازنه بلا بيانات شخصية. تشغّل كاشف البيانات الشخصية على عينات من كل مخزن، وتقارن ما وجده بالسجل، ثم تكتب لكل تدفق مسوغه النظامي ونقله ومدة احتفاظه، وتسجل الثغرات بأدلتها. تخرج بملف `artifacts/data_map.csv` يستخدمه المختبر 1.3.
#
# **المهام**
# - [ ] اقرأ وصف المسار والسجل المعلن للتدفقات العشرة وقواعد المجموعة (8 د)
# - [ ] شغّل الكاشف على عينات المخازن، وقارن ما وجده بما يقوله السجل (10 د)
# - [ ] اكتب لكل تدفق المسوغ النظامي الذي يصح له، أو «لا مسوغ» (12 د)
# - [ ] حدد التدفقات التي تنقل بيانات إلى خارج المملكة ومدد الاحتفاظ الناقصة (10 د)
# - [ ] سجّل الثغرات: التدفق ونوع الثغرة والدليل من العينة (15 د)
# - [ ] قارن خريطتك بخريطة زميل، ثم بالمفتاح (5 د)
# - [ ] ✱ إضافي · اكتب سطرين لتقييم المصلحة المشروعة الذي تطلبه اللائحة التنفيذية قبل الاعتماد عليها في تدفق سجلات المحادثات
#
# كل الملفات اصطناعية. الذكاء الاصطناعي في هذا المختبر مرشد: اسأله عن مادة أو مفهوم، ثم اقرأ النص بنفسك، ولا تُدخل فيه إلا ما يُصنف «عام».

# %%
import os, sys, subprocess
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    REPO_URL = "https://github.com/SDAIAAcademy/lds-aig-306.git"
    if not Path("/content/lds-aig-306").exists():
        subprocess.run(["git", "clone", "-q", REPO_URL, "/content/lds-aig-306"], check=True)
    os.chdir("/content/lds-aig-306/labs")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-colab.txt"], check=True)
else:
    while not Path("mirqam.py").exists() and Path.cwd() != Path.cwd().parent:
        os.chdir("..")  # solutions/ notebooks run from labs/
sys.path.insert(0, os.getcwd())

import mirqam as U
from IPython.display import Markdown, display

# %% [markdown]
# ## 1 · المسار كما وصفه أصحابه
#
# اقرأ الوصف، ثم السجل المعلن، ثم قواعد المجموعة. لاحظ عمود `declared_data`: هو ما يقوله الفريق عن كل تدفق، لا ما فيه.

# %%
display(Markdown(U.read_text("case/pipeline.md")))
inventory = U.load_csv("case/inventory.csv")
U.table(inventory)

# %%
display(Markdown(U.read_text("case/group_rules.md")))
display(Markdown(U.read_text("case/provider_alef_data.md")))

# %% [markdown]
# ## 2 · ما في المخازن فعلًا
#
# الكاشف في `mirqam.py` أنماط بسيطة تقوم مقام أدوات مثل Presidio: رقم الهوية، والجوال، والبريد، والآيبان، والعنوان، وكلمات الحالة الصحية، ومعرّف المشترك. شغّله على العينات، ثم اقرأ كل صف إلى جانب سطر التدفق نفسه في السجل.

# %%
scan = U.scan_samples()
declared = {row["flow"]: row["declared_data"] for row in inventory}
for row in scan:
    row["declared"] = declared.get(row["flow"], "غير موجود في السجل")
U.table(scan, ["flow", "file", "detected", "declared"])

# %% [markdown]
# **انظر.** في أي صف يقول السجل «لا بيانات شخصية» أو «محتوى عام فقط» ويجد الكاشف جوالًا أو رقم هوية؟ وأي ملف لا يقابله سطر في السجل أصلًا؟ الكاشف يلتقط الأنماط وحدها: لا يرى اسمًا بلا رقم، ولا يعرف الغرض.

# %% [markdown]
# ## 3 · المسوغ النظامي لكل تدفق
#
# ✏️ **تمرين** · اكتب لكل تدفق مسوغًا واحدًا من: `consent` (الموافقة)، `contract` (تنفيذ اتفاق صاحب البيانات طرف فيه)، `legal_obligation` (نظام آخر)، `legitimate_interest` (المصلحة المشروعة)، `none` (لا مسوغ يصح الآن). تذكّر: المصلحة المشروعة لا تشمل البيانات الحساسة، والاستخدام لغرض غير الذي جُمعت له البيانات يحتاج حالة من حالات المادة العاشرة وضوابطها.

# %%
BASES = ["consent", "contract", "legal_obligation", "legitimate_interest", "none"]


def my_bases():
    # BEGIN SOLUTION
    return {
        "F01": "contract", "F02": "none", "F03": "none", "F04": "none", "F05": "contract",
        "F06": "legitimate_interest", "F07": "legitimate_interest", "F08": "none", "F09": "none",
        "F10": "contract",
    }
    # END SOLUTION


# %%
# تحقق مع شبكة أمان: الخلايا التالية تعمل حتى لو لم يكتمل التمرين بعد
try:
    bases = my_bases()
except NotImplementedError:
    bases = {row["flow"]: "?" for row in inventory}
    print("لم يكتمل التمرين 3 بعد: تُكتب «؟» في الخريطة")
bad = [f for f, b in bases.items() if b not in BASES + ["?"]]
assert not bad, f"قيمة غير معروفة في: {bad}"
changed = [r["flow"] for r in inventory if bases.get(r["flow"]) not in ("?",) and
           {"تنفيذ عقد الاشتراك أو النشر": "contract", "تنفيذ عقد الاشتراك": "contract",
            "المصلحة المشروعة": "legitimate_interest", "لا ينطبق": "none"}.get(r["declared_basis"]) != bases.get(r["flow"])]
print("التدفقات التي غيّرت مسوغها المعلن:", changed)

# %% [markdown]
# ## 4 · النقل ومدد الاحتفاظ
#
# ✏️ **تمرين** · اكتب قائمتين: التدفقات التي تنقل بيانات شخصية إلى خارج المملكة، والتدفقات (أو المخازن) التي لا مدة احتفاظ محددة لها. المخزن الغائب عن السجل له رمز `F11`.

# %%
def transfers_and_retention():
    # BEGIN SOLUTION
    return {"transfers": ["F05"], "retention_missing": ["F06", "F11"]}
    # END SOLUTION


# %%
try:
    tr = transfers_and_retention()
except NotImplementedError:
    tr = {"transfers": [], "retention_missing": []}
    print("لم يكتمل التمرين 4 بعد")
print("نقل إلى خارج المملكة:", tr["transfers"], "| بلا مدة احتفاظ:", tr["retention_missing"])

# %% [markdown]
# ## 5 · الثغرات
#
# ✏️ **تمرين** · اكتب كل ثغرة زوجًا: (التدفق، نوع الثغرة). الأنواع السبعة:
#
# | الرمز | النوع |
# |---|---|
# | `undeclared_personal_data` | بيانات شخصية لم يصرَّح بها |
# | `secondary_use` | استخدام لغرض آخر دون ضوابطه |
# | `transfer_without_safeguard` | نقل خارج المملكة دون تقييم أو ضمانات |
# | `retention_undefined` | مدة احتفاظ غير محددة |
# | `sensitive_under_legitimate_interest` | بيانات حساسة على أساس المصلحة المشروعة |
# | `processor_without_agreement` | جهة معالجة دون اتفاقية |
# | `store_missing_from_inventory` | مخزن غائب عن السجل |
#
# واكتب لكل ثغرة دليلها في `evidence`: الملف والسطر أو البند.

# %%
def my_gaps():
    # BEGIN SOLUTION
    return [
        ("F04", "undeclared_personal_data", "F04_index_chunks.jsonl: مقاطع res-0817 و res-0840 فيها جوالات"),
        ("F05", "transfer_without_safeguard", "provider_alef_data.md: معالجة في الاتحاد الأوروبي والولايات المتحدة، والملحق غير موقّع"),
        ("F06", "retention_undefined", "inventory.csv: الاحتفاظ «غير محددة»"),
        ("F02", "secondary_use", "pipeline.md الخطوة 2: تذاكر الدعم تدريبًا، والإخفاء للبريد وحده"),
        ("F08", "sensitive_under_legitimate_interest", "F08_bias_test_set.csv: عمود visual_impairment"),
        ("F09", "undeclared_personal_data", "F09_synced_folder.jsonl: عقود فيها أرقام هوية وآيبان"),
        ("F07", "processor_without_agreement", "F07_analytics_export.csv: معرّف المشترك ونص السؤال، ولا اتفاقية"),
        ("F11", "store_missing_from_inventory", "F11_backup_manifest.csv: نسخ ليلية ثلاثة عشر شهرًا"),
    ]
    # END SOLUTION


# %%
try:
    gaps = my_gaps()
except NotImplementedError:
    gaps = []
    print("لم يكتمل التمرين 5 بعد")
unknown = [g for g in gaps if g[1] not in U.GAP_TYPES]
assert not unknown, f"نوع غير معروف: {unknown}"
print("الثغرات المسجلة:", len(gaps))

# %% [markdown]
# ## 6 · الخريطة، ثم المقارنة
#
# تُكتب الخريطة في `artifacts/data_map.csv` ومعها سجل التشغيل. قارنها بخريطة زميل أولًا: أين اختلفتما، ولماذا؟ ثم شغّل المقارنة بالمفتاح.

# %%
import csv
from datetime import date

out = U.out_dir() / "data_map.csv"
gap_by_flow = {}
for f, t, ev in gaps:
    gap_by_flow.setdefault(f, []).append(f"{t}: {ev}")
flows = [r["flow"] for r in inventory] + ["F11"]
with out.open("w", encoding="utf-8", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["flow", "basis", "transfer_outside_kingdom", "retention_missing", "gaps"])
    for f in flows:
        w.writerow([f, bases.get(f, "?"), f in tr["transfers"], f in tr["retention_missing"], " | ".join(gap_by_flow.get(f, []))])
print("كُتبت الخريطة:", U.rel(out), "|", len(flows), "تدفقًا")
(U.out_dir() / "lab_1_1_log.txt").write_text(f"lab 1.1 run {date.today()} gaps={len(gaps)}\n", encoding="utf-8")

# %%
result = U.score_map([(f, t) for f, t, _ in gaps])
if result:
    found, missed, extra = result
    print(f"وجدت {len(found)} من {len(found) + len(missed)} ثغرات مزروعة")
    print("فاتتك:", missed)
    print("ليست في المفتاح (ناقشها مع المدرب):", extra)

# %%
# الحل المرجعي يجد الثغرات الثماني كلها
if result and gaps:
    assert len(result[1]) == 0 and len(result[0]) == 8, result

# %% [markdown]
# ## أسئلة للتحقق
#
# 1. يقول السجل إن مجموعة الضبط الدقيق «مجهولة الهوية». ما الذي في العينة يجعل هذا الوصف خطأ؟
#
# <details><summary>الإجابة</summary>حُذف البريد وحده؛ بقيت الأسماء والجوالات وأرقام الهوية والعناوين. ما يمكن به معرفة الشخص بيانات شخصية، ولو حُذف حقل واحد.</details>
#
# 2. لماذا لا يصلح «المصلحة المشروعة» لمجموعة اختبار الانحياز؟
#
# <details><summary>الإجابة</summary>فيها حالة الإعاقة البصرية، وهي بيانات صحية أي حساسة، والنظام ولائحته يستثنيان البيانات الحساسة من المصلحة المشروعة. يُبحث عن مسوغ آخر أو تُختبر العدالة دون العمود.</details>
#
# 3. التدفق F05 مسوغه «تنفيذ العقد» وهو صحيح. فلماذا هو ثغرة؟
#
# <details><summary>الإجابة</summary>المسوغ يجيب عن «هل تجوز المعالجة»، والنقل سؤال آخر: المزوّد يعالج خارج المملكة، ولا تقييم مخاطر ولا ضمانات مثل البنود التعاقدية المعيارية.</details>
#
# 4. من يعتمد الخريطة قبل أن تُرفع إلى رئيسة المكتب؟
#
# <details><summary>الإجابة</summary>غير من رسمها وغير مالك النظام: ترسمها أنت، ويراجعها مكتب الخصوصية مع مسؤولة حماية البيانات الشخصية، ويعتمد مالك كل تدفق ما يخصه. قاعدة المجموعة 5: من ينفذ لا يعتمد عمله بنفسه.</details>
#
# **للمختبر 1.3:** خريطتك في `artifacts/data_map.csv`. ومن لم يكملها يبدأ من `data/deletion/data_map_fallback.csv`.
