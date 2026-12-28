# DJDR-FGU | جدولة تحديث مصادر الإنذار الجامعي

المشروع جاهز للتشغيل من PyCharm. يحتوي مجلد `evidence` على القياسات المجمّعة والأشكال الناتجة عن التشغيل الكامل على بيانات [OULAD](https://doi.org/10.24432/C5KK69) المتاحة للتنزيل بشكل منفصل. يبدأ تحليل النتائج في `RESULTS_AR.md` ويشرح `METHODS.md` المعادلات وحدود الاستدلال.

## التشغيل

1. فك ضغط المشروع وافتح المجلد الذي يحتوي على `run.py`. اختر بيئة افتراضية بمفسر Python 3.12 بمعمارية 64 بت.
2. شغّل في Terminal داخل المشروع الأوامر التالية لفحص الحزمة. لا تتطلب هذه الخطوة بيانات الطلاب.

```shell
python -m pip install -r requirements.txt
python -m unittest -v
python run.py --verify --out evidence
```

3. أنشئ مجلد `OULAD` بجانب `run.py`. فك ضغط `studentVle.rar` خارجيًا وضع ملفات CSV السبعة مباشرة داخله دون تغيير الترميز أو رؤوس الأعمدة.

```text
studentVle.csv
studentInfo.csv
studentRegistration.csv
courses.csv
assessments.csv
studentAssessment.csv
vle.csv
```

4. نفّذ التجربة الكاملة بأمر واحد. يكرّر البرنامج التقسيمات تلقائيًا.

```shell
python run.py --data OULAD --out results --workers 2
```

في نافذة Run/Debug Configurations اختر Script path لملف `run.py` وحدد مجلد المشروع في Working directory. انسخ إلى Parameters ما يلي فقط.

```text
--data OULAD --out results --workers 2
```

يمكن تشغيل الملف مباشرة بزر Run بعامل واحد. عند نقص الذاكرة استخدم `--workers 1`. للاختبار السريع أو استكمال تشغيل محلي منقطع استخدم الأمر المناسب.

```shell
python run.py --data OULAD --out smoke --quick --cohorts 2014B
python run.py --data OULAD --out results --workers 2 --resume
```

التشغيل السريع للفحص فقط. يعيد الاستئناف تحليل النتائج المحلية ويتحقق من بصمات المدخلات وملفات التشغيل المكتملة. اختر مجلدًا جديدًا إذا تغيّرت إعدادات التدريب. لا تستأنف داخل `evidence` لأن ملفات القرارات الفردية والذاكرة المؤقتة حُذفت من التوزيعة. حافظ على خصوصية `cache_local` وجميع الملفات التي تحمل `_local`. لا تُرفق البيانات الخام عند مشاركة النتائج.

## أين أجد النتيجة؟

| الملف داخل مجلد النتائج | ما يقدمه |
|---|---|
| primary.csv، pooled.csv | متوسط التقسيمات في المقارنة الرئيسية وفي جميع السيناريوهات |
| tests.csv، seed_effects.csv، replication_effects.csv | المقارنات المقترنة والفواصل وقيم Holm والأثر في كل تقسيم وتكرار |
| sensitivity.csv | تغيير معامل عدم اليقين أو عتبة الانجراف منفردًا |
| shift_contributions.csv، stability.csv | فصل أثر المقررات الجديدة عن الانحراف العددي وقياس تبدّل التنبيه |
| capacity.csv، latency.csv | السعة مع تثبيت المصادر ووقت التخطيط لكل دفعة |
| references.csv، calibration.csv | التمييز والمعايرة وعدد التسجيلات في كل شريحة للمرجع الكامل |
| checks.csv، protocol.json، manifest.json | نتائج التدقيق، الإصدارات، البذور والبصمات |
| figures/ | أشكال PNG بدقة 300 نقطة في البوصة ونسخ SVG متجهية |

داخل مجلد كل تقسيم توجد سجلات الدفعات المضغوطة، معاملات النموذج، قواعد الرجوع المجمدة، عتبات المراقبة، وتقرير تدقيق البيانات. رقم الفعل هو فهرس يبدأ بالصفر في قائمة `data.S`. لتفسيره في Python استخدم `from data import S` ثم `print(S[6])`. ترتيب المصادر مرقّم من 0 إلى 4 كما يوضّح ملف المنهجية.
