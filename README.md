# Smart Physics Lab

سامانه هوشمند اندازه‌گیری و تحلیل آزمایش‌های فیزیک دانشگاهی

> **وضعیت فعلی — فاز ۱ (هسته تحلیل علمی):** در این نسخه فقط **داده مصنوعی (synthetic)** و **CSV دستی** پشتیبانی می‌شود. هنوز هیچ داده واقعی سنسور، سخت‌افزار یا اعتبارسنجی آزمایشگاهی وجود ندارد. هر خروجیِ داده مصنوعی با برچسب واضح `SYNTHETIC` تولید می‌شود و نباید به‌عنوان اندازه‌گیری واقعی ارائه شود.

---

## این نسخه چه کاری انجام می‌دهد؟

- تولید سیگنال شتاب نوسانگر جرم-فنر با پارامترهای معلوم (فقط برای آزمون کد)
- خواندن فایل CSV دوستونی با قالب `time_s,acceleration_m_s2`
- اعتبارسنجی داده: `NaN`، زمان غیرصعودی، تعداد نمونه کم، jitter زمانی، gap و اشباع
- تخمین دوره تناوب و فرکانس با **سه روش مستقل**:
  - فاصله بین قله‌ها (median peak interval) با refinement سهمی زیرنمونه‌ای — روش اصلی
  - FFT با پنجره Hann و درون‌یابی سهمی — cross-check
  - برازش غیرخطی سینوسی میرا (nonlinear least-squares) — cross-check و عدم‌قطعیت مکمل
- بررسی سازگاری روش‌ها و هشدار در صورت اختلاف
- تخمین ضریب میرایی `beta` فقط در صورت معنی‌دار بودن آماری
- محاسبه `k = 4*pi^2*m/T^2` و انتشار عدم‌قطعیت
- تولید نمودار شتاب-زمان (به‌همراه منحنی برازش)، طیف دامنه، خروجی JSON، CSV قله‌ها و گزارش PDF

## محیط اجرا

| مورد | مقدار |
|---|---|
| Python | 3.13.9 (Anaconda) |
| مسیر مفسر | `C:\ProgramData\anaconda3\python.exe` |
| numpy | 2.3.5 |
| scipy | 1.16.3 |
| matplotlib | 3.10.6 (backend: Agg) |
| Flask | 3.1.2 |
| pytest | 8.4.2 |

`python` و `conda` در `PATH` نیستند؛ اسکریپت‌های پروژه از مسیر کامل Anaconda استفاده می‌کنند. Flask نیز در همین محیط موجود است؛ هیچ نصب جدیدی لازم نیست.

## اجرای سریع

```powershell
cd C:\path\to\project\physic
.\scripts\run_demo.ps1
.\scripts\run_tests.ps1
.\scripts\run_web.ps1
```

سپس در مرورگر `http://127.0.0.1:5000` را باز کنید.

اجرای demo با پارامترهای دلخواه (همه آرگومان‌ها به CLI پاس داده می‌شوند):

```powershell
.\scripts\run_demo.ps1 --frequency 3 --beta 0.4 --noise 0.01 --out data\processed\demo_damped
```

تحلیل CSV با اسکریپت:

```powershell
.\scripts\run_analyze.ps1 --input data\samples\my_record.csv --mass 0.2 --u-mass 0.001 --out data\processed\my_record
```

اگر مفسر Python در مسیر دیگری است:

```powershell
$env:SPL_PYTHON = "C:\path\to\python.exe"
```

اجرای دستی demo:

```powershell
$env:PYTHONPATH = "src"
C:\ProgramData\anaconda3\python.exe -m smart_physics_lab.cli demo --out data\processed\demo
```

تحلیل یک فایل CSV:

```powershell
$env:PYTHONPATH = "src"
C:\ProgramData\anaconda3\python.exe -m smart_physics_lab.cli analyze `
    --input data\samples\my_record.csv `
    --mass 0.2 --u-mass 0.001 `
    --source manual `
    --out data\processed\my_record
```

## رابط وب دوزبانه (فارسی/انگلیسی)

رابط وب محلی با Flask ساخته شده و همان مسیر تحلیل `pipeline.run_analysis` را
استفاده می‌کند؛ بنابراین نتیجه CLI و وب یکسان است.

```powershell
.\scripts\run_web.ps1
# http://127.0.0.1:5000
```

- زبان پیش‌فرض **فارسی** است و با دکمه `English` به انگلیسی تغییر می‌کند.
- از صفحه اصلی می‌توانید دموی داده مصنوعی بسازید یا فایل CSV بارگذاری کنید.
- هر اجرا در `data/processed/web/<run_id>/` ذخیره می‌شود و خروجی‌های قبلی را بازنویسی نمی‌کند.
- حداکثر حجم فایل بارگذاری ۲۰ مگابایت است.
- صفحه نتیجه شامل جدول کمیت‌ها، هشدارها، نمودارها، لینک دانلود PDF/JSON/CSV و
  برای داده مصنوعی جدول اعتبارسنجی است.
- گزارش PDF همچنان **انگلیسی** است، چون Matplotlib در این محیط شکل‌دهی صحیح
  فارسی را پشتیبانی نمی‌کند. رابط وب و مستندات دوزبانه‌اند.
- این ابزار برای اجرای **محلی** طراحی شده است. بدون احراز هویت، HTTPS و بازبینی
  امنیتی، آن را روی اینترنت یا شبکه عمومی قرار ندهید.

اجرای مستقیم بدون اسکریپت:

```powershell
$env:PYTHONPATH = "src"
C:\ProgramData\anaconda3\python.exe -m smart_physics_lab.web --port 5000
```

## قالب داده

نسخه ۰.۱ فقط SI را می‌پذیرد و تبدیل واحد ندارد:

```csv
time_s,acceleration_m_s2
0.000,0.123
0.005,0.456
```

- `time_s`: زمان بر حسب ثانیه، اکیداً صعودی
- `acceleration_m_s2`: شتاب بر حسب متر بر مجذور ثانیه
- حداقل ۳۲ نمونه
- داده خام هرگز بازنویسی نمی‌شود؛ خروجی‌ها در `data/processed/` ذخیره می‌شوند

## خروجی‌ها

برای هر اجرا:

| فایل | توضیح |
|---|---|
| `analysis.json` | نتیجه کامل، پارامترها، هشدارها و فراداده |
| `summary.csv` | جدول خلاصه پارامترها، عدم‌قطعیت، واحد و روش |
| `report.pdf` | گزارش A4 انگلیسی: خلاصه، جدول نتایج، نمودارها، هشدارها و محدودیت‌ها |
| `acceleration_vs_time.png` | نمودار شتاب-زمان با قله‌های شناسایی‌شده و منحنی برازش |
| `amplitude_spectrum.png` | طیف دامنه با پنجره Hann |
| `detected_peaks.csv` | زمان و مقدار قله‌های شناسایی‌شده |
| `synthetic_acceleration.csv` | فقط در demo؛ داده مصنوعی با برچسب |
| `dataset_metadata.json` | فقط در demo؛ پارامترهای تولید داده |
| `input.csv` | فقط در وب؛ کپی فایل CSV بارگذاری‌شده |

## آزمون‌ها

```powershell
$env:PYTHONPATH = "src"
C:\ProgramData\anaconda3\python.exe -m pytest -q
```

نتیجه فعلی: **73 test passed**. جزئیات در [`docs/TEST_PLAN.md`](docs/TEST_PLAN.md).

## ساختار پروژه

```text
physic/
├─ src/smart_physics_lab/
│  ├─ data/            # مدل داده، اعتبارسنجی، CSV، داده مصنوعی
│  ├─ analysis/        # تحلیل نوسان، FFT، قله‌ها، میرایی، برازش سینوسی
│  ├─ physics/         # روابط فیزیکی و عدم‌قطعیت
│  ├─ visualization/   # نمودارهای Matplotlib (PNG و PDF)
│  ├─ reporting/       # JSON، summary.csv و گزارش PDF
│  ├─ web/             # رابط وب Flask دوزبانه (templates و static)
│  ├─ acquisition/     # فاز ۳ — هنوز پیاده‌سازی نشده
│  └─ cli.py
├─ tests/
│  ├─ unit/
│  ├─ integration/
│  └─ scientific_validation/
├─ docs/
├─ data/
│  ├─ samples/
│  ├─ raw/
│  └─ processed/
└─ scripts/
```

## سیاست علمی

- داده مصنوعی هرگز به‌عنوان اندازه‌گیری واقعی معرفی نمی‌شود.
- هیچ عدد، دقت یا درصد خطای ساختگی تولید نمی‌شود.
- عدم‌قطعیت‌ها با روش مشخص و فرضیات صریح گزارش می‌شوند.
- نتایج `synthetic_validation` فقط اعتبارسنجی کد است، نه ادعای دقت آزمایشگاهی.
- تا انتخاب سنسور و اجرای آزمون مرجع، هیچ ادعایی درباره دقت سخت‌افزار مطرح نمی‌شود.

## مستندات

- [`docs/PROJECT_OVERVIEW.md`](docs/PROJECT_OVERVIEW.md)
- [`docs/TECHNICAL_DESIGN.md`](docs/TECHNICAL_DESIGN.md)
- [`docs/PHYSICS_MODEL.md`](docs/PHYSICS_MODEL.md)
- [`docs/HARDWARE_REQUIREMENTS.md`](docs/HARDWARE_REQUIREMENTS.md)
- [`docs/TEST_PLAN.md`](docs/TEST_PLAN.md)
- [`docs/DEVELOPMENT_ROADMAP.md`](docs/DEVELOPMENT_ROADMAP.md)
- [`docs/DECISIONS.md`](docs/DECISIONS.md)

## نکته درباره Git

`C:\path\to\project` خودش یک مخزن Git دیگر (پروژه `tamir`) است. پوشه `physic` باید مخزن مستقل خودش را داشته باشد و نباید توسط مخزن والد track شود. جزئیات در `docs/DECISIONS.md`.
