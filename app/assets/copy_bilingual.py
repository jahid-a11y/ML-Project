"""Bilingual UI strings (English / বাংলা) & 3 non-PII synthetic demo presets (STEP-037/040)."""

from __future__ import annotations

UI_COPY: dict[str, dict[str, str]] = {
    "en": {
        "app_title": "DengueWatch AI — Early Dengue Risk Screening & Decision Support",
        "app_subtitle": "CSE431 Machine Learning (Group 6) | Explainable Clinical Triage Decision Support",
        "menu_hint": "Tip: Click the ☰ icon in the top-left corner anytime for Navigation, Dark Mode, Language & Dataset/Team info.",
        "disclaimer_title": "Clinical Screening Support Only — NOT a Medical Diagnosis",
        "disclaimer_body": (
            "This application estimates statistical symptom similarity learned from a Bangladeshi bilingual "
            "survey cohort (N = 1,018) using the frozen TUNE-GB pipeline. It is NOT a medical device and "
            "cannot replace NS1/IgM/PCR lab diagnostics, CBC platelet monitoring, or qualified physician judgment."
        ),
        "workspace_header": "WORKSPACE",
        "appearance_header": "APPEARANCE",
        "integrity_header": "ARTIFACT INTEGRITY",
        "dark_mode_label": "Dark Mode",
        "nav_label": "Navigation View",
        "nav_home": "Overview",
        "nav_screen": "Screening",
        "nav_perf": "Benchmarks & XAI",
        "nav_safety": "Safety & Caveats",
        "nav_team": "Dataset & Team",
        "sidebar_disclaimer": "Non-Clinical Prototype: Educational coursework demo only. Do not enter or upload real patient records.",
        "red_flag_title": "URGENT CLINICAL WARNING SIGNS DETECTED",
        "red_flag_body": (
            "Patient reported one or more WHO-aligned clinical red flags. Prioritize immediate in-person "
            "physician assessment and emergency monitoring regardless of ML screening score:"
        ),
        "run_btn": "Run Screening Assessment",
        "batch_header": "In-Memory Batch CSV Screening (Zero Disk Retention)",
    },
    "bn": {
        "app_title": "ডেঙ্গুওয়াচ AI — প্রাথমিক ডেঙ্গু ঝুঁকি স্ক্রিনিং ও সহায়তা সিস্টেম",
        "app_subtitle": "CSE431 মেশিন লার্নিং (গ্রুপ ৬) | ব্যাখ্যাযোগ্য ক্লিনিক্যাল ট্রায়াজ সহায়তা",
        "menu_hint": "টিপস: উপরের বাম পাশের ☰ আইকনে ক্লিক করলে নেভিগেশন, ডার্ক মোড, ভাষা ও ডেটাসেট/টিম সবকিছু দেখতে পারবেন।",
        "disclaimer_title": "শুধুমাত্র প্রাথমিক স্ক্রিনিং সহায়তা — এটি কোনো চিকিৎসकीय রোগ নির্ণয় নয়",
        "disclaimer_body": (
            "এই অ্যাপটি বাংলাদেশের একটি জরিপ ডেটাসেট (N = 1,018) থেকে প্রশিক্ষিত ফ্রোজেন TUNE-GB মডেল "
            "ব্যবহার করে লক্ষণভিত্তিক ঝুঁকির স্কোর দেখায়। এটি কখনোই NS1/IgM/CBC ল্যাব পরীক্ষা বা "
            "রেজিস্টার্ড ডাক্তারের সিদ্ধান্তের বিকল্প নয়।"
        ),
        "workspace_header": "ওয়ার্কস্পেস",
        "appearance_header": "থিম ও ভাষা",
        "integrity_header": "মডেল ইন্টিগ্রিটি",
        "dark_mode_label": "ডার্ক মোড (Dark Mode)",
        "nav_label": "নেভিগেশন ভিউ",
        "nav_home": "হোম ও ব্রিফ",
        "nav_screen": "প্রাথমিক স্ক্রিনিং",
        "nav_perf": "পারফরম্যান্স ও XAI",
        "nav_safety": "সীমাবদ্ধতা ও সতর্কতা",
        "nav_team": "ডেটাসেট ও টিমওয়ার্ক",
        "sidebar_disclaimer": "নন-ক্লিনিক্যাল প্রোটোটাইপ: শুধুমাত্র শিক্ষামূলক ডেমো। বাস্তব রোগীর কোনো ব্যক্তিগত তথ্য দেবেন না।",
        "red_flag_title": "জরুরি ক্লিনিক্যাল সতর্কতা চিহ্ন পাওয়া গেছে",
        "red_flag_body": (
            "রোগীর তথ্যে WHO-সম্মত জরুরি সতর্কতা লক্ষণ পাওয়া গেছে। মডেলের স্কোর যা-ই হোক না কেন, "
            "অবিলম্বে চিকিৎসকের সরাসরি মূল্যায়ন ও চিকিৎসা নিশ্চিত করুন:"
        ),
        "run_btn": "স্ক্রিনিং মূল্যায়ন চালান",
        "batch_header": "ইন-মেমরি ব্যাচ CSV স্ক্রিনিং (কোনো ডেটা সেভ হয় না)",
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
