"""Assemble the static site's data files from the trained artifacts."""
import json, os, shutil

A = '/workspace/build/med/artifacts'
S = '/workspace/build/med/site'
os.makedirs(S + '/data', exist_ok=True)

model = json.load(open(A + '/symptom_model.json'))
cond_ar = json.load(open(A + '/conditions_ar.json'))
cond_meta = json.load(open(A + '/conditions_meta.json'))
questions_ar = json.load(open(A + '/questions_ar.json'))
features = json.load(open(A + '/features.json'))
kb = json.load(open(A + '/labs_kb.json'))
cxr = json.load(open(A + '/cxr_model.json'))
labmodels = json.load(open(A + '/lab_models.json'))
m_sym = json.load(open(A + '/metrics_symptoms.json'))
m_img = json.load(open(A + '/metrics_imaging.json'))
m_lab = json.load(open(A + '/metrics_labs.json'))

LAB_CONDITIONS = [
    {"id": "diabetes", "ar": "مرض السكري", "en": "Diabetes mellitus", "icd10": "E11", "urgency": "routine"},
    {"id": "diabetic_ketoacidosis", "ar": "الحماض الكيتوني السكري", "en": "Diabetic ketoacidosis", "icd10": "E10.1", "urgency": "emergency"},
    {"id": "hypoglycemia", "ar": "نقص سكر الدم", "en": "Hypoglycaemia", "icd10": "E16.2", "urgency": "emergency"},
    {"id": "ckd", "ar": "مرض كلوي مزمن", "en": "Chronic kidney disease", "icd10": "N18", "urgency": "urgent"},
    {"id": "aki", "ar": "إصابة كلوية حادة", "en": "Acute kidney injury", "icd10": "N17", "urgency": "urgent"},
    {"id": "iron_deficiency_anemia", "ar": "أنيميا نقص الحديد", "en": "Iron deficiency anaemia", "icd10": "D50", "urgency": "routine"},
    {"id": "b12_deficiency", "ar": "نقص فيتامين ب12", "en": "Vitamin B12 deficiency", "icd10": "E53.8", "urgency": "routine"},
    {"id": "hypothyroid", "ar": "قصور الغدة الدرقية", "en": "Hypothyroidism", "icd10": "E03.9", "urgency": "routine"},
    {"id": "hyperthyroid", "ar": "فرط نشاط الغدة الدرقية", "en": "Hyperthyroidism", "icd10": "E05.9", "urgency": "routine"},
    {"id": "dyslipidemia", "ar": "اضطراب دهون الدم", "en": "Dyslipidaemia", "icd10": "E78.5", "urgency": "routine"},
    {"id": "uti", "ar": "التهاب مسالك بولية", "en": "Urinary tract infection", "icd10": "N39.0", "urgency": "urgent"},
    {"id": "sepsis", "ar": "إنتان (تعفن دم)", "en": "Sepsis", "icd10": "A41", "urgency": "emergency"},
    {"id": "liver_injury", "ar": "إصابة كبدية", "en": "Hepatic injury", "icd10": "K76.9", "urgency": "urgent"},
    {"id": "cholestasis", "ar": "ركود أو انسداد مراري", "en": "Cholestasis", "icd10": "K83.1", "urgency": "urgent"},
    {"id": "hyperkalemia", "ar": "فرط بوتاسيوم الدم", "en": "Hyperkalaemia", "icd10": "E87.5", "urgency": "emergency"},
    {"id": "hyponatremia", "ar": "نقص صوديوم الدم", "en": "Hyponatraemia", "icd10": "E87.1", "urgency": "urgent"},
]

conditions = []
for c in model['conditions']:
    meta = cond_meta.get(c, {})
    ar = cond_ar.get(c, {})
    conditions.append({
        "id": c, "ar": ar.get("ar", c), "en": c,
        "icd10": (meta.get("icd10") or "").upper(),
        "urgency": ar.get("urgency", "routine"), "source": "model",
    })
for c in LAB_CONDITIONS:
    c = dict(c); c["source"] = "labs"
    conditions.append(c)

questions = []
for i, f in enumerate(features):
    questions.append({
        "code": f["code"], "ar": questions_ar.get(f["code"], f["q_en"]),
        "en": f["q_en"], "antecedent": bool(f["antecedent"]),
    })

data = {
    'conditions.json': conditions,
    'questions.json': questions,
    'symptom_model.json': {'conditions': model['conditions'], 'features': model['features'],
                           'weights': model['weights'], 'bias': model['bias']},
    'labs_kb.json': kb,
    'cxr_model.json': cxr,
    'lab_models.json': labmodels,
    'metrics.json': {'symptoms': m_sym, 'imaging': m_img, 'labs': m_lab},
}
for name, obj in data.items():
    json.dump(obj, open(f'{S}/data/{name}', 'w'), ensure_ascii=False, separators=(',', ':'))
    print(name, round(os.path.getsize(f'{S}/data/{name}') / 1024), 'KB')
print('conditions', len(conditions), 'questions', len(questions))
