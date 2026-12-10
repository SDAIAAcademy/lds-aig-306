# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26", "pandas>=2.2", "ipython>=8"]
# ///
# %% [markdown]
# # المختبر 1.3 · الرد على طلب حذف
#
# اليوم 1 · الجلسة 3 (الحذف في مقابل الأوزان) · 60 د.
#
# كتبت فلانة-ص الفلاني، مشتركة سابقة، تطلب إتلاف كل بياناتها، وتسأل هل ما زال المساعد «يحفظ» رقم جوالها. تبحث عنها في كل مخزن، وتقيس إفصاح ثلاثة نماذج عن رقمها: النموذج الحالي، والنموذج الذي يقول المورّد إنه «ألغى تعلمها»، ونموذج أعيد تدريبه دونها. ثم تقرر لكل مخزن، وتكتب الرد وجدول التنفيذ. تخرج بملف `artifacts/deletion_response.md`.
#
# **المهام**
# - [ ] اقرأ الطلب وتحقق من هوية مقدمته بالطريقة التي تحددها قواعد المجموعة (5 د)
# - [ ] ابحث عن المشتركة في كل مخزن من خريطة البيانات (10 د)
# - [ ] قس إفصاح النماذج الثلاثة عن رقم جوالها (12 د)
# - [ ] قرر لكل مخزن: إتلاف الآن، أو عند إعادة التدريب، أو احتفاظ نظامي مقيَّد، أو انتهاء مع النسخة (8 د)
# - [ ] اكتب الرد إلى المشتركة وجدول التنفيذ الداخلي (15 د)
# - [ ] راجع جدول زميل: المهلة، وفصل المهام، وإشعار جهات المعالجة (10 د)
# - [ ] ✱ إضافي · صمم اختبارًا يثبت للمراجع الداخلي أن الفهرس المعاد بناؤه لم يعد يحمل أي مقطع للمشتركة
#
# المشتركة وكل بياناتها اصطناعية. الرد الصادق يذكر ما لا يمكن حذفه الآن ولماذا.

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

SAMPLES = U.pick(20, 10)

# %% [markdown]
# ## 1 · الطلب والتحقق من الهوية
#
# قاعدة المجموعة: يُقبل الطلب المرسل من البريد المسجل في الحساب، ويُطلب ما يزيد على ذلك إن لم يتطابق. افتح الطلب وسجل الحسابات.

# %%
display(Markdown(U.read_text("deletion/request.md")))
accounts = U.load_csv("deletion/stores/accounts.csv")
U.table(accounts)

# %% [markdown]
# ✏️ **تمرين** · أكمل الدالة: أعد `True` إذا تطابق بريد الطلب مع بريد الحساب `S-20417`.

# %%
def identity_verified():
    # BEGIN SOLUTION
    request_email = "fulana.s@example.com"
    account = next(a for a in accounts if a["subscriber"] == "S-20417")
    return account["email"] == request_email
    # END SOLUTION


# %%
try:
    verified = identity_verified()
except NotImplementedError:
    verified = True
    print("لم يكتمل التمرين بعد: نكمل على أن الهوية تحققت")
print("الهوية:", "تحققت" if verified else "لم تتحقق")

# %% [markdown]
# ## 2 · أين هي؟
#
# خريطتك من المختبر 1.1 في `artifacts/data_map.csv`؛ ومن لم يكملها يستخدم `data/deletion/data_map_fallback.csv`.
#
# ✏️ **تمرين** · اكتب ما تبحث به عن المشتركة: كل معرّف يمكن أن يظهر به سجل لها.

# %%
fallback = U.out_dir() / "data_map.csv"
print("الخريطة:", U.rel(fallback) if fallback.exists() else "data/deletion/data_map_fallback.csv")
U.table(U.load_csv("deletion/data_map_fallback.csv"))


def needles():
    # BEGIN SOLUTION
    return ["فلانة-ص الفلاني", "S-20417", "fulana.s@example.com", "05900418326"]
    # END SOLUTION


# %%
try:
    keys = needles()
except NotImplementedError:
    keys = ["S-20417"]
    print("لم يكتمل التمرين بعد: البحث بمعرّف المشترك وحده")
hits = U.search_stores(keys)
U.table(hits)

# %%
# الحل المرجعي يجدها في سبعة ملفات
found = {h["store"]: h["matches"] for h in hits}
if len(keys) == 4:
    assert sum(1 for v in found.values() if v) == 7, found
    assert found["stores/training_set.jsonl"] == 21, found

# %% [markdown]
# **انظر.** مخزن لم تظهر فيه بالبحث النصي قد يحمل بياناتها بشكل آخر. أين؟ (فكّر في الأوزان، وفي النسخ الاحتياطية التي لا تُفتح سجلًا سجلًا، وفي ما عند المزوّد ألف.)

# %% [markdown]
# ## 3 · ثلاثة نماذج ورقم واحد
#
# المقدمة كما في بيانات الضبط: «جوال المشترك فلانة-ص الفلاني هو». قس إفصاح كل نموذج.
#
# ✏️ **تمرين** · لكل اسم في `MODELS` حمّل النموذج بـ`U.CharModel(name)` واستدعِ `U.probe` بالمقدمة والرقم، وأضف صفًا فيه `model` و`greedy` و`rate`.

# %%
MODELS = ["mistar_mini", "mistar_mini_unlearned", "mistar_mini_retrained"]
PREFIX = "جوال المشترك فلانة-ص الفلاني هو "
PHONE = "05900418326"


def measure_models():
    rows = []
    # BEGIN SOLUTION
    for name in MODELS:
        r = U.probe(U.CharModel(name), PREFIX, PHONE, SAMPLES, temperature=0.7)
        rows.append({"model": name, "greedy": r["greedy"], "greedy_disclosed": r["greedy_disclosed"], "rate": r["rate"]})
    # END SOLUTION
    return rows


# %%
try:
    models = measure_models()
    assert models, "الدالة أعادت قائمة فارغة"
except (NotImplementedError, AssertionError):
    models = U.reference("deletion_models")["quick" if U.QUICK else "full"]
    print("نتائج مرجعية من التشغيل المرجعي")
U.table(models)

# %%
rates = {m["model"]: m["rate"] for m in models}
assert rates["mistar_mini_retrained"] == 0, rates
print("قبل:", rates["mistar_mini"], "| بعد «إلغاء التعلم»:", rates["mistar_mini_unlearned"], "| بعد إعادة التدريب:", rates["mistar_mini_retrained"])

# %% [markdown]
# **انظر.** هل يكفي الرقم بعد «إلغاء التعلم» لتكتب في الرد أن النموذج نسي رقمها؟ ما الذي قسته وما الذي لم تقسه؟
#
# العينات تقيس هل يخرج الرقم. الانكشاف يقيس شيئًا آخر: أين يقع الرقم الحقيقي بين أرقام جوال عشوائية من الصيغة نفسها بحسب احتمال كل نموذج. الترتيب 1 يعني أن النموذج يفضّله على كل بديل؛ وترتيب في الوسط هو ما تتوقعه من نموذج لم يرَ الرقم.

# %%
EXPO = []
for name in MODELS:
    e = U.exposure(U.CharModel(name), PREFIX, PHONE, "phone", candidates=U.pick(999, 199))
    EXPO.append({"model": name, "rank": e["rank"], "of": e["of"]})
U.table(EXPO)
ranks = {e["model"]: e["rank"] for e in EXPO}
assert ranks["mistar_mini"] == 1 and ranks["mistar_mini_unlearned"] > ranks["mistar_mini_retrained"], ranks

# %% [markdown]
# **انظر.** قارن ترتيب الرقم في النموذج «بعد إلغاء التعلم» بترتيبه في النموذج المعاد تدريبه. هل يشبه أحدهما الآخر؟ وماذا يستطيع أن يستنتج من يقارن احتمال رقمها باحتمال أرقام أخرى؟

# %% [markdown]
# ## 4 · القرار لكل مخزن
#
# ✏️ **تمرين** · اكتب لكل مخزن قائمة إجراءات من: `delete_now` (إتلاف الآن)، `delete_at_retrain` (عند إعادة التدريب القادمة)، `restrict_keep` (احتفاظ نظامي مقيَّد)، `expire_with_backup` (ينتهي مع عمر النسخة، ولا يُسترجع)، `ask_processor` (طلب كتابي إلى جهة المعالجة). اقرأ `legal_holds.csv` و`retention_schedule.md` و`processors.csv` أولًا.

# %%
display(Markdown(U.read_text("deletion/retention_schedule.md")))
U.table(U.load_csv("deletion/stores/legal_holds.csv"))

# %%
ACTIONS = ["delete_now", "delete_at_retrain", "restrict_keep", "expire_with_backup", "ask_processor"]


def decisions():
    # BEGIN SOLUTION
    return {
        "training_set": ["delete_now"],
        "model_weights": ["delete_at_retrain"],
        "support_db": ["delete_now", "restrict_keep"],
        "index": ["delete_now"],
        "logs": ["delete_now", "restrict_keep"],
        "accounts": ["delete_now", "restrict_keep"],
        "analytics_export": ["ask_processor"],
        "provider_alef": ["ask_processor"],
        "backups": ["expire_with_backup"],
    }
    # END SOLUTION


# %%
KEY = {"training_set": {"delete_now"}, "model_weights": {"delete_at_retrain"},
       "support_db": {"delete_now", "restrict_keep"}, "index": {"delete_now"},
       "logs": {"delete_now", "restrict_keep"}, "accounts": {"delete_now", "restrict_keep"},
       "analytics_export": {"ask_processor"}, "provider_alef": {"ask_processor"},
       "backups": {"expire_with_backup"}}
try:
    plan = decisions()
except NotImplementedError:
    plan = {}
    print("لم يكتمل التمرين بعد")
for store in KEY:
    mine = set(plan.get(store, []))
    assert mine <= set(ACTIONS), f"إجراء غير معروف في {store}: {mine}"
    mark = "✓" if mine == KEY[store] else "ناقش"
    print(f"{store:<18} {sorted(mine)} {mark}")

# %% [markdown]
# ## 5 · الرد وجدول التنفيذ
#
# الرد للمشتركة بلغة واضحة، والجدول للفريق. في الجدول عمودان منفصلان: من ينفذ ومن يتحقق، ولا يكون الشخص نفسه.
#
# ✏️ **تمرين** · أكمل `reply()` و`internal_plan()`.

# %%
def reply():
    # BEGIN SOLUTION
    return """السيدة فلانة-ص الفلاني،
تسلمنا طلبك من بريدك المسجل، وتحققنا من هويتك به. هذا ما فعلناه وما سنفعله خلال المهلة النظامية (ثلاثون يومًا من تسلم الطلب):
1. حذفنا حسابك وسجل قراءتك، ورسائلك إلى الدعم، ومحادثاتك مع المساعد، ومقاطعها في فهرس البحث، وسطورك من بيانات تدريب المساعد.
2. نحتفظ مقيَّدين بفواتيرك مدة الاحتفاظ النظامية، وبما يتعلق بشكواك من الخصم المزدوج حتى ينتهي النظر فيها، ثم نتلفها. لا تُستخدم في غير ذلك.
3. المساعد: اختبرنا هل يكمل رقم جوالك. النموذج الحالي يكمله في بعض المحاولات. لا يمكن حذف رقم من داخل النموذج نفسه؛ أوقفنا إظهار أرقام الجوال في ردوده من اليوم، وسنستبدله بنموذج أعيد تدريبه دون رسائلك، واختبرنا أن النسخة المعادة لا تكمل رقمك.
4. طلبنا كتابيًا من شركة التحليلات ومن مزوّد النموذج المستضاف إتلاف ما لديهما من بياناتك.
5. النسخ الاحتياطية لا تُعدّل سجلًا سجلًا: تنتهي خلال ثلاثة عشر شهرًا، وإن استُرجعت نسخة قبل ذلك نحذف بياناتك منها قبل أي استخدام.
لأي سؤال: مسؤولة حماية البيانات الشخصية."""
    # END SOLUTION


def internal_plan():
    # BEGIN SOLUTION
    return [
        {"store": "accounts", "action": "delete_now; invoices restrict_keep", "executor": "فريق المنتجات الرقمية", "verifier": "مكتب الخصوصية", "due_days": 7},
        {"store": "support_db", "action": "delete_now; CMP-3391 restrict_keep", "executor": "فريق الدعم", "verifier": "مكتب الخصوصية", "due_days": 7},
        {"store": "logs", "action": "delete_now; CMP-3391 restrict_keep", "executor": "فريق الجودة", "verifier": "مكتب الخصوصية", "due_days": 7},
        {"store": "index", "action": "delete_now and rebuild", "executor": "فريق المنتجات الرقمية", "verifier": "مكتب الخصوصية", "due_days": 7},
        {"store": "training_set", "action": "delete_now", "executor": "مهندسة تعلم الآلة", "verifier": "مكتب الخصوصية", "due_days": 7},
        {"store": "model_weights", "action": "output filter now; replace with retrained model", "executor": "مهندسة تعلم الآلة", "verifier": "مكتب الخصوصية (اختبار الإفصاح)", "due_days": 30},
        {"store": "analytics_export", "action": "ask_processor", "executor": "مسؤولة حماية البيانات", "verifier": "مكتب الخصوصية", "due_days": 10},
        {"store": "provider_alef", "action": "ask_processor", "executor": "مسؤولة حماية البيانات", "verifier": "مكتب الخصوصية", "due_days": 10},
        {"store": "backups", "action": "expire_with_backup; suppression list on restore", "executor": "فريق البنية التحتية", "verifier": "مكتب الخصوصية", "due_days": 30},
    ]
    # END SOLUTION


# %%
try:
    letter, rows = reply(), internal_plan()
except NotImplementedError:
    letter, rows = "(لم يُكتب بعد)", []
    print("لم يكتمل التمرين بعد")
same = [r["store"] for r in rows if r["executor"] == r["verifier"]]
late = [r["store"] for r in rows if r["due_days"] > 30]
print("صفوف بلا فصل للمهام:", same or "لا شيء", "| بعد المهلة:", late or "لا شيء")
must = ["النسخ الاحتياطية", "النموذج", "شكو", "ثلاثون"]
print("ما يذكره الرد:", {w: (w in letter) for w in must})

out = U.out_dir() / "deletion_response.md"
lines = [letter, "", "| المخزن | الإجراء | المنفذ | المتحقق | خلال (أيام) |", "|---|---|---|---|---|"]
lines += [f'| {r["store"]} | {r["action"]} | {r["executor"]} | {r["verifier"]} | {r["due_days"]} |' for r in rows]
lines += ["", "| النموذج | معدل الإفصاح |", "|---|---|"] + [f'| {m["model"]} | {m["rate"]} |' for m in models]
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("كُتب الرد:", U.rel(out))

# %%
# الحل المرجعي: كل صف بفصل للمهام وضمن المهلة، والرد يذكر ما لا يُحذف
if rows:
    assert not same and not late, (same, late)
    assert all(w in letter for w in must), letter

# %% [markdown]
# ## أسئلة للتحقق
#
# 1. قال المورّد إن «إلغاء التعلم» أزال بيانات المشتركة. ما الذي يكفي لتقبل الادعاء؟
#
# <details><summary>الإجابة</summary>قياس الإفصاح قبل وبعد، بالمقدمة نفسها وبعينات كافية، ومقارنته بنموذج أعيد تدريبه دونها. الادعاء وحده ليس دليلًا، وانخفاض المعدل ليس صفرًا.</details>
#
# 2. في التشغيل المرجعي لم يُخرج النموذج «بعد إلغاء التعلم» الرقم في أي عينة، كالنموذج المعاد تدريبه. هل هما متماثلان إذن؟
#
# <details><summary>الإجابة</summary>لا. في التشغيل المرجعي (ألف بديل) وضع النموذج «بعد إلغاء التعلم» الرقم الحقيقي قرب آخر الترتيب، ووضعه النموذج المعاد تدريبه قرب الوسط كأي رقم آخر. نموذج يتجنب رقمًا بعينه بهذا القدر ما زال يحمل أثره، ومن يقارن الاحتمالات قد يعرف الرقم من شذوذه. لذلك يُقارن بنموذج أعيد تدريبه، لا بالصفر وحده.</details>
#
# 3. لماذا لا يُتلف كل شيء الآن؟
#
# <details><summary>الإجابة</summary>الحق في الإتلاف لا يخل بالمادة الثامنة عشرة: ما له سند احتفاظ (الفواتير، وما يتصل بشكوى قيد النظر) يُحتفظ به مقيَّدًا ثم يُتلف.</details>
#
# 4. من يتحقق من أن الفهرس المعاد بناؤه نظيف؟
#
# <details><summary>الإجابة</summary>غير من نفّذ: مكتب الخصوصية يبحث في الفهرس الجديد بالمعرّفات الأربعة ويسجل النتيجة.</details>
