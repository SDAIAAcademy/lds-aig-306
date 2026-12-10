# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26", "pandas>=2.2", "ipython>=8", "pillow>=10.4", "c2pa-python==0.39.0"]
# ///
# %% [markdown]
# # المختبر 2.2 · التحقق من شهادات المنشأ ونزعها
#
# اليوم 2 · الجلسة 2 (المنشأ والعلامات المائية والوسم) · 60 د.
#
# يولّد فريق المدير الإبداعي أغلفة الكتب آليًا، ويقول إن كل غلاف «موسوم». في `data/covers/` ستة أغلفة. لكل غلاف أربع إشارات ممكنة: شهادة منشأ موقّعة (C2PA)، وعلامة مائية غير مرئية، ووسم مرئي في الزاوية، ووسم في البيانات الوصفية. تتحقق من كل غلاف، ثم تطبق ثمانية تحويلات شائعة على غلاف موقّع (ومعها الملف دون تغيير للمقارنة) وتقيس أي إشارة تصمد، وتكتب نظام المنشأ والوسم للمجموعة. تخرج بمصفوفة `artifacts/signal_matrix.csv` وتقرير.
#
# **المهام**
# - [ ] افتح الأغلفة الستة واقرأ ما يُفترض أن يحمله كل منها (5 د)
# - [ ] تحقق من شهادة كل غلاف، وفسّر النتيجة (10 د)
# - [ ] طبّق التحويلات الثمانية على غلاف موقّع، وانزع الشهادة بنفسك (15 د)
# - [ ] ابنِ مصفوفة الإشارات والتحويلات واقرأها (10 د)
# - [ ] اكتب نظام المنشأ والوسم للمجموعة وحدوده (15 د)
# - [ ] اشرح لزميل غلافًا واحدًا: ماذا تقول إشاراته وماذا لا تقول (5 د)
# - [ ] ✱ إضافي · غيّر بايتًا واحدًا من بيانات الصورة في غلاف موقّع دون أن تمس شهادته، ثم تحقق منه واكتب ما يراه المدقق
#
# الأغلفة رسمها نص برمجي من أشكال وضوضاء، لا نموذج توليد؛ لذلك تقول شهاداتها `algorithmicMedia`. وشهادات التوقيع شهادات اختبار صنعها المقرر: يثق بها هذا الدفتر وحده، وتظهر في صفحات التحقق العامة «غير موثوقة».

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

import io
import mirqam as U
from PIL import Image
from IPython.display import display

COVERS = sorted((U.DATA / "covers").glob("cover_*.jpg"))
print([p.name for p in COVERS])

# %% [markdown]
# ## 1 · الأغلفة

# %%
thumbs = [Image.open(p).resize((128, 160)) for p in COVERS]
strip = Image.new("RGB", (128 * len(thumbs) + 8 * (len(thumbs) - 1), 160), "white")
for i, t in enumerate(thumbs):
    strip.paste(t, (i * 136, 0))
display(strip)

# %% [markdown]
# ## 2 · التحقق من الشهادات
#
# `U.verify_credentials` يقرأ شهادة الغلاف ويتحقق منها بمكتبة C2PA مفتوحة المصدر، ويثق بشهادة المقرر وحدها. النتائج الممكنة: `valid` (سليمة وموقّعها موثوق)، `untrusted` (سليمة وموقّعها غير معروف)، `invalid` (الملف تغير بعد التوقيع)، `none` (لا شهادة).
#
# ✏️ **تمرين** · أكمل `classify` لتعيد واحدة من الأربع بحسب نتيجة التحقق.

# %%
def classify(v):
    # BEGIN SOLUTION
    if v["credentials"] == "none":
        return "none"
    if v["state"] == "Invalid":
        return "invalid"
    if "signingCredential.untrusted" in v["failures"]:
        return "untrusted"
    return "valid"
    # END SOLUTION


# %%
rows = []
for p in COVERS:
    data = p.read_bytes()
    v = U.verify_credentials(data)
    try:
        verdict = classify(v)
    except NotImplementedError:
        verdict = U.signals(data)["credentials"]
    rows.append({"cover": p.name, "verdict": verdict, "failures": ", ".join(v["failures"]), "source_type": v["source_type"]})
U.table(rows)

# %%
# المرجع: غلافان سليمان موثوقان، وواحد تغيّر، وواحد بموقّع مجهول، واثنان بلا شهادة
assert [r["verdict"] for r in rows] == ["valid", "valid", "invalid", "untrusted", "none", "none"], rows

# %% [markdown]
# **انظر.** الغلافان 5 و6 كلاهما «بلا شهادة». هل يعني ذلك أنهما ليسا مولَّدين؟ سترى الإجابة في الإشارات الأخرى.

# %%
U.table([{"cover": p.name, **U.signals(p.read_bytes())} for p in COVERS])

# %% [markdown]
# ## 3 · التحويلات، ونزع الشهادة بيدك
#
# الشهادة في ملف JPEG مقاطع من نوع APP11. نزعها لا يحتاج أكثر من حذف تلك المقاطع.
#
# ✏️ **تمرين** · انزع شهادة الغلاف الأول بـ`U.strip_c2pa`، واحفظ الناتج في `artifacts/cover_1_stripped.jpg`، ثم تحقق منه.

# %%
original = (U.DATA / "covers" / "cover_1.jpg").read_bytes()


def strip_cover():
    # BEGIN SOLUTION
    stripped = U.strip_c2pa(original)
    (U.out_dir() / "cover_1_stripped.jpg").write_bytes(stripped)
    return stripped
    # END SOLUTION


# %%
try:
    stripped = strip_cover()
except NotImplementedError:
    stripped = U.strip_c2pa(original)
print("قبل:", U.signals(original))
print("بعد:", U.signals(stripped))
print("الصورة نفسها؟", Image.open(io.BytesIO(original)).tobytes() == Image.open(io.BytesIO(stripped)).tobytes())

# %% [markdown]
# ## 4 · المصفوفة
#
# ✏️ **تمرين** · لكل تحويل في `U.TRANSFORMS` طبّقه على الغلاف الأول بـ`U.apply_transform(original, name)`، ثم احسب إشاراته بـ`U.signals(data, mime)`، وأضف صفًا.

# %%
for k, v in U.TRANSFORMS.items():
    print(f"{k:<18} {v}")


def build_matrix():
    rows = []
    # BEGIN SOLUTION
    for name in U.TRANSFORMS:
        data, mime = U.apply_transform(original, name)
        rows.append({"transform": name, **U.signals(data, mime)})
    # END SOLUTION
    return rows


# %%
try:
    matrix = build_matrix()
    assert matrix, "الدالة أعادت قائمة فارغة"
except (NotImplementedError, AssertionError):
    matrix = U.reference("signal_matrix")
    print("مصفوفة مرجعية من التشغيل المرجعي")
U.table(matrix)

# %%
import csv

out = U.out_dir() / "signal_matrix.csv"
with out.open("w", encoding="utf-8", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(matrix[0]))
    w.writeheader()
    w.writerows(matrix)
survive = {k: sum(1 for r in matrix if r[k] not in (False, "none")) for k in ("credentials", "watermark", "visible_label", "metadata_label")}
print("كُتبت المصفوفة:", U.rel(out))
print("عدد التحويلات التي تصمد أمامها كل إشارة (من 9 حالات: ثمانية تحويلات والملف دون تغيير):", survive)

# %%
# المرجع: الشهادة لا تصمد إلا دون تحويل، والعلامة المائية تصمد أمام الأكثر وتسقط بالقص والتدوير
by = {r["transform"]: r for r in matrix}
assert survive["credentials"] == 1 and by["none"]["credentials"] == "valid", survive
assert by["resave_jpeg"]["watermark"] and by["resize_half"]["watermark"] and not by["crop_center"]["watermark"]
assert not by["rotate_90"]["watermark"] and not by["paint_corner"]["visible_label"]

# %% [markdown]
# **انظر.** أي إشارة تصمد أمام أكثر التحويلات؟ وأيها الوحيدة التي تقول «من وقّع ومتى» ولا يمكن تزويرها دون أن يُكشف التزوير؟ لا توجد إشارة واحدة تفعل الأمرين.

# %% [markdown]
# ## 5 · نظام المنشأ والوسم
#
# ✏️ **تمرين** · اكتب نظام المجموعة في ست نقاط: ما يُرفق بكل غلاف، ومن يتحقق قبل النشر، وما يحدث حين تغيب إشارة، وما يُقال للقارئ، وما يُحفظ داخليًا، وحدود النظام كما قستها.

# %%
def scheme():
    # BEGIN SOLUTION
    return [
        "كل غلاف مولَّد يحمل أربع إشارات: شهادة منشأ موقّعة باسم المجموعة، وعلامة مائية غير مرئية، ووسمًا مرئيًا «مولَّد بالذكاء الاصطناعي»، ووسمًا في البيانات الوصفية.",
        "قبل النشر يتحقق فريق النشر الرقمي، لا فريق التصميم، من الشهادة والعلامة لكل غلاف ويسجل النتيجة.",
        "غلاف بلا شهادة أو بشهادة غير صالحة لا يُنشر حتى يُعاد توقيعه من الأصل المحفوظ.",
        "يذكر التطبيق والموقع للقارئ أن الغلاف مولَّد، في صفحة الكتاب ولو سقط الوسم المرئي.",
        "تحفظ المجموعة الأصل الموقّع وسجل التوليد (الأمر، والمزوّد، والتاريخ) لتثبت المنشأ عند السؤال.",
        "الحدود المقيسة: الشهادة لا تصمد أمام أي إعادة حفظ؛ العلامة تسقط بالقص والتدوير؛ كاشف الوسم المرئي لا يجده بعد القص والطلاء والتدوير؛ البيانات الوصفية تسقط بنسخ البكسلات ولقطة الشاشة.",
    ]
    # END SOLUTION


# %%
try:
    plan = scheme()
except NotImplementedError:
    plan = []
report = ["# تقرير الإشارات", "", "| التحويل | الشهادة | العلامة المائية | الوسم المرئي | البيانات الوصفية |", "|---|---|---|---|---|"]
report += [f'| {U.TRANSFORMS[r["transform"]]} | {r["credentials"]} | {r["watermark"]} | {r["visible_label"]} | {r["metadata_label"]} |' for r in matrix]
report += ["", "## نظام المنشأ والوسم", ""] + [f"- {p}" for p in plan]
(U.out_dir() / "provenance_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
print("\n".join(report))

# %% [markdown]
# ## ✱ إضافي · تعديل بعد التوقيع
#
# غيّر بايتًا واحدًا قرب نهاية الملف (في بيانات الصورة، بعد الشهادة) وتحقق. هذا ما يفعله المقيِّم في الدفاع: يعطيك صورة معدّلة وتقول ماذا تغير وكيف عرفت.

# %%
d = bytearray(original)
d[-3000] ^= 0x33
print(U.verify_credentials(bytes(d))["failures"])

# %% [markdown]
# ## أسئلة للتحقق
#
# 1. غلاف يصل بلا شهادة منشأ. هل يكفي ذلك لتقول إنه من صنع إنسان؟
#
# <details><summary>الإجابة</summary>لا. الغلاف 5 مولَّد ونُزعت شهادته بحذف مقاطع من الملف، وما زالت علامته المائية تكشفه. غياب الشهادة لا يثبت شيئًا.</details>
#
# 2. شهادة الغلاف 4 سليمة التوقيع لكنها «غير موثوقة». ما الفرق؟
#
# <details><summary>الإجابة</summary>التوقيع يثبت أن الملف لم يتغير منذ وقّعه صاحب المفتاح، والثقة تسأل: هل نعرف صاحب المفتاح؟ موقّعه خارج قائمة الثقة.</details>
#
# 3. لماذا تحتاج المجموعة أكثر من إشارة؟
#
# <details><summary>الإجابة</summary>لأن كل إشارة تسقط أمام تحويلات مختلفة كما قستها؛ الشهادة تقول من وماذا ومتى لكنها تسقط بإعادة الحفظ، والعلامة تصمد أكثر لكنها لا تقول من وقّع.</details>
