"""Bilingual UI strings (English / বাংলা) & 3 non-PII synthetic demo presets (STEP-037/040)."""

from __future__ import annotations

UI_COPY: dict[str, dict[str, str]] = {
    "en": {
        "app_title": "DengueWatch AI",
        "app_subtitle": "Dengue Risk Screening & Clinical Decision Support",
        "disclaimer_title": "Clinical Screening Support Only — NOT a Medical Diagnosis",
        "disclaimer_body": (
            "This application estimates statistical symptom similarity learned from a Bangladeshi bilingual "
            "survey cohort (N = 1,018) using the frozen TUNE-GB pipeline. It is NOT a medical device and "
            "cannot replace NS1/IgM/PCR lab diagnostics, CBC platelet monitoring, or qualified physician judgment."
        ),
        "workspace_header": "WORKSPACE",
        "language_header": "LANGUAGE",
        "integrity_header": "ARTIFACT INTEGRITY",
        "nav_label": "Navigation View",
        "nav_home": "Overview",
        "nav_screen": "Screening",
        "nav_perf": "Benchmarks & XAI",
        "nav_safety": "Safety & Caveats",
        "nav_team": "Dataset & Team",
        "sidebar_disclaimer": "Non-Clinical Prototype: Educational coursework demo only. Do not enter or upload real patient records.",
        "triage_ctx_title": "Healthcare Triage Context",
        "triage_ctx_md": (
            "- **Outbreak Bottleneck:** Seasonal dengue surges overwhelm outpatient clinics in urban hubs like Dhaka before confirmatory lab tests (`NS1`, `IgM/IgG`, `CBC/platelet`) return.\n"
            "- **Intended Stakeholders:** Primary-care triage nurses, telemedicine intake staff, community clinic workers, and febrile citizens seeking structured symptom guidance.\n"
            "- **Bilingual 22-Feature Pipeline:** Accepts English and বাংলা survey choices, enforces strict clinical bounds, and runs the frozen **`TUNE-GB`** model validated prior to held-out testing."
        ),
        "cap_title": "Key Clinical Decision Support Capabilities",
        "cap_md": (
            "- **WHO Warning-Sign Guardrail:** Deterministically triggers urgent physician escalation banners on early bleeding, severe abdominal pain, or persistent vomiting (`>= 3/day`) regardless of probability score.\n"
            "- **Real-Time Local XAI:** Aggregates one-hot SHAP attributions cleanly back to all 22 clinical symptoms so users inspect the exact symptom drivers behind every screening score.\n"
            "- **Zero-Disk Privacy & Cloud Readiness:** Evaluates both single-patient forms and uploaded batch CSVs strictly in memory with SHA-256 startup verification."
        ),
        "screen_hero_title": "Early Dengue Screening",
        "presets_header": "Quick Synthetic Demo Presets — Zero Real Patient PII",
        "res_flag_lbl": "Screening Result — Not Diagnosis",
        "flag_pos": "Positive Screening Flag",
        "flag_neg": "Negative Screening Flag",
        "res_score_lbl": "Model Screening Score",
        "res_thresh_lbl": "Locked Operating Threshold",
        "drivers_title": "Top Symptom Drivers & Next-Step Clinical Guidance",
        "pos_drv_lbl": "Risk-Increasing Drivers",
        "neg_drv_lbl": "Risk-Lowering Drivers",
        "guidance_pos": (
            "**Recommended Next Steps:** Arrange prompt physician review alongside standard dengue laboratory confirmation "
            "(**NS1 Antigen**, **IgM/IgG serology**, and **CBC Platelet / Hematocrit** monitoring). Do not rely on ML score alone."
        ),
        "guidance_neg": (
            "**Recommended Next Steps:** Statistical symptom similarity is below threshold `0.40`, which **does not rule out dengue**. "
            "Maintain oral hydration, avoid NSAIDs like ibuprofen/aspirin without physician advice, and consult a doctor if fever persists or warning signs emerge."
        ),
        "red_flag_title": "URGENT CLINICAL WARNING SIGNS DETECTED",
        "red_flag_body": (
            "Patient reported one or more WHO-aligned clinical red flags. Prioritize immediate in-person "
            "physician assessment and emergency monitoring regardless of ML screening score:"
        ),
        "run_btn": "Run Screening Assessment",
        "batch_header": "In-Memory Batch CSV Screening — Zero Disk Retention",
        "perf_hero_title": "Model Benchmarks, Final Test & XAI",
        "tab_eval": "Held-Out Test Evaluation",
        "tab_base": "Baselines · 8 Models / 6 Families",
        "tab_tune": "Tuning & Calibration",
        "tab_xai": "Global & Local XAI",
        "safety_hero_title": "Clinical Safety, Survey Bias & Caveats",
        "safety_md": (
            "- **Dataset Provenance:** Mendeley Data v1 (`DOI: 10.17632/t2h5528tc4.1`), *Early Detection of Dengue Infection Using Machine Learning: A Survey Dataset from Bangladesh* (`N = 1,018` rows: `630` Positive / `388` Negative). Target labels were self-reported via bilingual questionnaire rather than hospital-linked PCR/NS1 lab records.\n"
            "- **Geographic Concentration:** Removing the `district` feature entirely changed `TUNE-GB` 5-fold OOF ROC-AUC by only `-0.0004` (`0.9947 -> 0.9943`), and held-out Non-Dhaka test records (`n = 42`) achieved `1.0000` ROC-AUC — proving symptom rules drive discrimination rather than city lookup.\n"
            "- **Survey Recall Patterns:** Strong sensitivity to `early_appetite_loss` (#2 SHAP) and `early_fatigue` (#6 SHAP) reflects retrospective survey recall associations rather than standalone biological causation.\n"
            "- **Symptom-Only Scope & Adolescent Subset:** No platelet count, WBC, hematocrit, or NS1/IgM assay inputs exist in the schema, and the cohort contains `23` minor respondents aged `14–17`. Always corroborate any screening flag with clinical examination and lab testing."
        ),
        "team_hero_title": "Dataset & About DengueWatch AI",
        "team_notice_html": (
            "⚠ <strong>Educational &amp; Non-Clinical Notice:</strong> DengueWatch AI is an educational machine-learning prototype built using a "
            "public research survey dataset. It is not a medical device and must not be used to diagnose, screen, or guide clinical treatment. "
            "Any health concern should be discussed with a qualified healthcare professional."
        ),
        "audit_expander": "Verified Dataset Audit Summary",
        "team_section_title": "Project Team — CSE431 Machine Learning",
        "prov_expander": "Frozen Pipeline Provenance",
    },
    "bn": {
        "app_title": "ডেঙ্গুওয়াচ AI",
        "app_subtitle": "ডেঙ্গু ঝুঁকি স্ক্রিনিং ও ক্লিনিক্যাল সহায়তা সিস্টেম",
        "disclaimer_title": "শুধুমাত্র প্রাথমিক স্ক্রিনিং সহায়তা — এটি কোনো চিকিৎসकीय রোগ নির্ণয় নয়",
        "disclaimer_body": (
            "এই অ্যাপটি বাংলাদেশের একটি জরিপ ডেটাসেট (N = 1,018) থেকে প্রশিক্ষিত ফ্রোজেন TUNE-GB মডেল "
            "ব্যবহার করে লক্ষণভিত্তিক ঝুঁকির স্কোর দেখায়। এটি কখনোই NS1/IgM/CBC ল্যাব পরীক্ষা বা "
            "রেজিস্টার্ড ডাক্তারের সিদ্ধান্তের বিকল্প নয়।"
        ),
        "workspace_header": "ওয়ার্কস্পেস",
        "language_header": "ভাষা",
        "integrity_header": "মডেল ইন্টিগ্রিটি",
        "nav_label": "নেভিগেশন ভিউ",
        "nav_home": "হোম ও ব্রিফ",
        "nav_screen": "প্রাথমিক স্ক্রিনিং",
        "nav_perf": "বেঞ্চমার্ক ও XAI",
        "nav_safety": "সতর্কতা ও সীমাবদ্ধতা",
        "nav_team": "ডেটাসেট ও টিমওয়ার্ক",
        "sidebar_disclaimer": "নন-ক্লিনিক্যাল প্রোটোটাইপ: শুধুমাত্র শিক্ষামূলক ডেমো। বাস্তব রোগীর কোনো ব্যক্তিগত তথ্য দেবেন না।",
        "triage_ctx_title": "ক্লিনিক্যাল ট্রায়াজ প্রেক্ষাপট",
        "triage_ctx_md": (
            "- **প্রাথমিক জরুরি চাপ:** মৌসুমি ডেঙ্গু প্রাদুর্ভাবের সময় ঢাকা ও অন্যান্য শহরে `NS1`, `IgM/IgG` বা `CBC প্লেটলেট` রিপোর্ট আসার আগেই আউটডোর ও জরুরি বিভাগে রোগীর চাপ বেড়ে যায়।\n"
            "- **ব্যবহারকারী:** প্রাইমারি-কেয়ার নার্স, টেলিমেডিসিন স্টাফ, কমিউনিটি স্বাস্থ্যকর্মী এবং প্রাথমিক লক্ষণ বুঝতে ইচ্ছুক সাধারণ নাগরিক।\n"
            "- **দ্বিভাষিক ২২-ফিচার পাইপলাইন:** ইংরেজি ও বাংলা উভয় ইনপুট নেয়, কঠোর বায়োলজিক্যাল রেঞ্জ যাচাই করে এবং হেল্ড-আউট টেস্টের আগে লক করা **`TUNE-GB`** মডেলে চলে।"
        ),
        "cap_title": "মূল ডিসিশন সাপোর্ট সুবিধাসমূহ",
        "cap_md": (
            "- **WHO সতর্কতা গার্ডরেইল:** মডেলের স্কোর কম হলেও রক্তপাত, পেটে তীব্র ব্যথা বা দিনে ৩+ বার বমির ক্ষেত্রে স্বয়ংক্রিয়ভাবে জরুরি সতর্কতা দেখায়।\n"
            "- **রিয়েল-টাইম লোকাল XAI:** প্রতিটি প্রেডিকশনের পেছনে কোন কোন লক্ষণ কতটুকু ভূমিকা রাখল তা তাৎক্ষণিক OHE-grouped SHAP গ্রাফে দেখায়।\n"
            "- **জিরো-ডিস্ক প্রাইভেসি:** একক ফর্ম বা আপলোড করা CSV ফাইল শুধু মেমোরিতে প্রসেস হয়, সার্ভারে কোনো রোগীর তথ্য সেভ হয় না।"
        ),
        "screen_hero_title": "প্রাথমিক ডেঙ্গু স্ক্রিনিং",
        "presets_header": "কুইক ডেমো রোগীর তথ্য — বাস্তব কোনো রোগীর তথ্য নয়",
        "res_flag_lbl": "স্ক্রিনিং ফলাফল — রোগ নির্ণয় নয়",
        "flag_pos": "পজিটিভ স্ক্রিনিং ফ্ল্যাগ",
        "flag_neg": "নেগেটিভ স্ক্রিনিং ফ্ল্যাগ",
        "res_score_lbl": "মডেল স্ক্রিনিং স্কোর",
        "res_thresh_lbl": "লকড অপারেটিং থ্রেশহোল্ড",
        "drivers_title": "প্রধান লক্ষণ বিশ্লেষণ ও পরবর্তী করণীয়",
        "pos_drv_lbl": "ঝুঁকি বাড়ানো প্রধান লক্ষণ",
        "neg_drv_lbl": "ঝুঁকি কমানো প্রধান লক্ষণ",
        "guidance_pos": (
            "**পরবর্তী করণীয়:** দ্রুত রেজিস্টার্ড চিকিৎসকের পরামর্শ নিন এবং প্রয়োজনীয় ল্যাব পরীক্ষা "
            "(**NS1 Antigen**, **IgM/IgG**, ও **CBC Platelet / Hematocrit**) করান। শুধুমাত্র এই স্কোরের ওপর নির্ভর করবেন না।"
        ),
        "guidance_neg": (
            "**পরবর্তী করণীয়:** বর্তমান লক্ষণের স্কোর থ্রেশহোল্ড `0.40`-এর নিচে, তবে এটি **কখনোই ডেঙ্গু মুক্ত নিশ্চিত করে না**। "
            "পর্যাপ্ত তরল খাবার গ্রহণ করুন, ডাক্তারের পরামর্শ ছাড়া ব্যথানাশক NSAID (যেমন আইবুপ্রোফেন/অ্যাসপিরিন) খাবেন না এবং জ্বর বা সতর্ক লক্ষণ দেখা দিলে দ্রুত ডাক্তারের শরণাপন্ন হোন।"
        ),
        "red_flag_title": "জরুরি ক্লিনিক্যাল সতর্কতা চিহ্ন পাওয়া গেছে",
        "red_flag_body": (
            "রোগীর তথ্যে WHO-সম্মত জরুরি সতর্কতা লক্ষণ পাওয়া গেছে। মডেলের স্কোর যা-ই হোক না কেন, "
            "অবিলম্বে চিকিৎসকের সরাসরি মূল্যায়ন ও চিকিৎসা নিশ্চিত করুন:"
        ),
        "run_btn": "স্ক্রিনিং মূল্যায়ন চালান",
        "batch_header": "ইন-মেমরি ব্যাচ CSV স্ক্রিনিং — কোনো ডেটা সেভ হয় না",
        "perf_hero_title": "মডেল বেঞ্চমার্ক, ফাইনাল টেস্ট ও XAI",
        "tab_eval": "ফাইনাল হেল্ড-আউট টেস্ট",
        "tab_base": "বেসলাইন · ৮ মডেল / ৬ পরিবার",
        "tab_tune": "টিউনিং ও ক্যালিব্রেশন",
        "tab_xai": "গ্লোবাল ও লোকাল XAI",
        "safety_hero_title": "ক্লিনিক্যাল সতর্কতা, জরিপ বায়াস ও সীমাবদ্ধতা",
        "safety_md": (
            "- **ডেটাসেট উৎস:** Mendeley Data v1 (`DOI: 10.17632/t2h5528tc4.1`), *Early Detection of Dengue Infection Using Machine Learning: A Survey Dataset from Bangladesh* (`N = 1,018`, `630` পজিটিভ / `388` নেগেটিভ)। ফলাফলগুলো হাসপাতালের PCR/NS1 ল্যাব রেকর্ডের বদলে স্ব-রিপোর্টেড জরিপ থেকে নেওয়া।\n"
            "- **ভৌগোলিক ঘনত্ব (ঢাকা ৭১.১২%):** জেলা ফিচার বাদ দিলে CV ROC-AUC মাত্র `-0.0004` পরিবর্তিত হয়, এবং ঢাকার বাইরের হেল্ড-আউট টেস্ট স্যাম্পলে (`n = 42`) মডেল `1.0000` ROC-AUC অর্জন করেছে।\n"
            "- **জরিপ রিকল বায়াস:** `early_appetite_loss` ও `early_fatigue`-এর উচ্চ প্রভাব জরিপে রোগীদের স্মৃতিনির্ভর রিপোর্টিং প্যাটার্ন নির্দেশ করে, যা এককভাবে জৈবিক কারণ প্রমাণ করে না।\n"
            "- **ল্যাব মার্কারহীন স্কোপ:** এই ডেটাসেটে প্লেটলেট, WBC, হেমাটোক্রিট বা NS1 টেস্টের মান নেই এবং `১৪–১৭` বছর বয়সী `২৩` জন কিশোর অংশগ্রহণকারী রয়েছে। তাই সবসময় ক্লিনিক্যাল পরীক্ষা ও ল্যাব টেস্টের মাধ্যমে নিশ্চিত হতে হবে।"
        ),
        "team_hero_title": "ডেটাসেট ও ডেঙ্গুওয়াচ AI পরিচিতি",
        "team_notice_html": (
            "⚠ <strong>শিক্ষামূলক ও নন-ক্লিনিক্যাল নোটিশ:</strong> DengueWatch AI একটি পাবলিক গবেষণা জরিপ ডেটাসেটের ওপর ভিত্তি করে "
            "তৈরি শিক্ষামূলক মেশিন লার্নিং প্রোটোটাইপ। এটি কোনো চিকিৎসাসামগ্রী নয় এবং রোগ নির্ণয় বা চিকিৎসার সিদ্ধান্তে ব্যবহারযোগ্য নয়।"
        ),
        "audit_expander": "ভেরিফায়েড ডেটাসেট অডিট সারসংক্ষেপ",
        "team_section_title": "প্রজেক্ট টিম — CSE431 মেশিন লার্নিং",
        "prov_expander": "ফ্রোজেন পাইপলাইন প্রুভেন্যান্স",
    },
}

# Strictly synthetic scenarios (zero real patient records)
SYNTHETIC_DEMO_PRESETS: dict[str, dict] = {
    "Classic Suspected Case": {
        "description": "High fever (104.5°F), severe headache/muscle/retro-orbital pain, early fatigue & appetite loss.",
        "temp_not_measured": False,
        "record": {
            "age": 29,
            "gender": "Male (পুরুষ)",
            "district": "Dhaka",
            "area_type": "City Corporation / Urban Area (সিটি কর্পোরেশন / শহর অঞ্চল)",
            "ever_dengue": "No (না)",
            "household_dengue_exposure_14d": "Yes (হ্যাঁ)",
            "stagnant_water": "Yes (হ্যাঁ)",
            "fever_days": 5,
            "max_temperature_f": "104.5",
            "headache_severity": 8,
            "retro_orbital_pain": 8,
            "muscle_pain": 8,
            "joint_pain": 6,
            "vomiting_per_day": 1,
            "early_nausea": "Yes (হ্যাঁ)",
            "early_rash": "No (না)",
            "early_bleeding": "No (না)",
            "early_abdominal_pain": "No (না)",
            "early_fatigue": "Yes (হ্যাঁ)",
            "early_appetite_loss": "Yes (হ্যাঁ)",
            "early_chills": "Yes (হ্যাঁ)",
            "early_diarrhea": "No (না)",
        },
    },
    "Low-Symptom Mild Case": {
        "description": "Mild low-grade fever (100.2°F), minimal pain scores, no fatigue/appetite loss.",
        "temp_not_measured": False,
        "record": {
            "age": 25,
            "gender": "Female (মহিলা)",
            "district": "Gazipur",
            "area_type": "Municipality / Semi-urban Area (পৌরসভা / আধা-শহর অঞ্চল)",
            "ever_dengue": "No (না)",
            "household_dengue_exposure_14d": "No (না)",
            "stagnant_water": "No (না)",
            "fever_days": 2,
            "max_temperature_f": "100.2",
            "headache_severity": 2,
            "retro_orbital_pain": 1,
            "muscle_pain": 2,
            "joint_pain": 1,
            "vomiting_per_day": 0,
            "early_nausea": "No (না)",
            "early_rash": "No (না)",
            "early_bleeding": "No (না)",
            "early_abdominal_pain": "No (না)",
            "early_fatigue": "No (না)",
            "early_appetite_loss": "No (না)",
            "early_chills": "No (না)",
            "early_diarrhea": "No (না)",
        },
    },
    "Warning-Sign Urgent Case": {
        "description": "Includes early bleeding, persistent vomiting (4/day), and abdominal pain triggering urgent alert.",
        "temp_not_measured": False,
        "record": {
            "age": 34,
            "gender": "Male (পুরুষ)",
            "district": "Narayanganj",
            "area_type": "City Corporation / Urban Area (সিটি কর্পোরেশন / শহর অঞ্চল)",
            "ever_dengue": "Yes (হ্যাঁ)",
            "household_dengue_exposure_14d": "Not sure (নিশ্চিত নই)",
            "stagnant_water": "Yes (হ্যাঁ)",
            "fever_days": 6,
            "max_temperature_f": "103.5",
            "headache_severity": 9,
            "retro_orbital_pain": 7,
            "muscle_pain": 7,
            "joint_pain": 7,
            "vomiting_per_day": 4,
            "early_nausea": "Yes (হ্যাঁ)",
            "early_rash": "Yes (হ্যাঁ)",
            "early_bleeding": "Yes (হ্যাঁ)",
            "early_abdominal_pain": "Yes (হ্যাঁ)",
            "early_fatigue": "Yes (হ্যাঁ)",
            "early_appetite_loss": "Yes (হ্যাঁ)",
            "early_chills": "Yes (হ্যাঁ)",
            "early_diarrhea": "No (না)",
        },
    },
}
