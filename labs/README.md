# الخصوصية والملكية الفكرية وتتبع منشأ المحتوى في الذكاء الاصطناعي: المختبرات

## البدء السريع

- Google Colab: افتح دفترًا من الجدول؛ خليته الأولى تنسخ هذا المستودع وتثبّت `requirements-colab.txt`.
- محليًا: من داخل `labs/` شغّل `uv run setup_check.py` للتأكد من أن كل شيء يعمل، ثم `uv sync` وافتح الدفاتر بـ`uv run jupyter lab`.
- لا يحتاج أي مختبر مفتاحًا لخدمة ولا تنزيل نموذج. كل شيء يعمل على معالج الحاسوب المحمول.

| الوحدة | الجلسة | الدفتر |
|---|---|---|
| اليوم 1 | الجلسة 1 · خريطة البيانات الشخصية | [`D1_1_data_map.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/lds-aig-306/blob/main/labs/D1_1_data_map.ipynb) |
| اليوم 1 | الجلسة 2 · فحص النموذج بحثًا عن سجلات مزروعة | [`D1_2_probe.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/lds-aig-306/blob/main/labs/D1_2_probe.ipynb) |
| اليوم 1 | الجلسة 3 · الرد على طلب حذف | [`D1_3_deletion.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/lds-aig-306/blob/main/labs/D1_3_deletion.ipynb) |
| اليوم 2 | الجلسة 1 · تصنيف مجموعة نصوص بحسب الترخيص | [`D2_1_corpus.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/lds-aig-306/blob/main/labs/D2_1_corpus.ipynb) |
| اليوم 2 | الجلسة 2 · التحقق من شهادات المنشأ ونزعها | [`D2_2_credentials.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/lds-aig-306/blob/main/labs/D2_2_credentials.ipynb) |

## ما في المجلد

- `mirqam.py`: الأدوات المشتركة (الكاشف، ونموذج الحروف، والفحص، والعلامة المائية، والتحقق من الشهادات).
- `data/`: ملفات الحالة الاصطناعية، وأوزان «مِسْطَر-مصغّر» الثلاثة، والأغلفة الستة، و`data/reference/` لنتائج التشغيل المرجعي التي تستخدمها شبكات الأمان.
- كل الأرقام في البيانات مختلقة وغير صالحة عمدًا: أرقام الهوية لا تجتاز رقم التحقق، والجوالات أحد عشر رقمًا (رقم زائد عن طول الجوال في المملكة)، والآيبان لا يجتاز خانتي التحقق. وأسماء المشتركين اسم أول وحرف من اسم العائلة، حتى لا يطابق اسم كامل شخصًا حقيقيًا.
- `capstone/`: قالب ملف المراجعة، وخطة السرد الصوتي البديلة، و`defence_image.py` للتحقق الحي في الدفاع.
- `solutions/`: الدفاتر بحلولها، ومفتاح الإجابات `answer_key.md`.
- `artifacts/`: ما تكتبه الدفاتر (لا يُرفع إلى المستودع).

## إعادة التوليد

من داخل `labs/`، بالترتيب:

1. `uv run _tools/prepare_data.py`: ملفات الحالة ومجموعة التدريب والسجلات الكاشفة ومفتاح الثغرات.
2. `uv run _tools/train_model.py`: يدرّب النماذج الثلاثة على المعالج (نحو نصف ساعة).
3. `uv run _tools/sign_covers.py`: يرسم الأغلفة ويوقّعها بشهادة اختبار تُنشأ عند التشغيل ثم يُرمى مفتاحها.
4. `uv run _tools/make_reference.py`: نتائج التشغيل المرجعي في `data/reference/`.
5. `uv run python _tools/py2nb.py`: الدفاتر وحلولها من `_src/`. عدّل المصادر لا الدفاتر.

`LDS306_QUICK=1` يشغّل كل دفتر بعدد عينات أقل، للتحقق السريع.
