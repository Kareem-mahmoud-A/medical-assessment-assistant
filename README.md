# Clinical Assessment Assistant

**Open the live demo: https://kareem-mahmoud-a.github.io/medical-assessment-assistant/** — it runs in the
browser, with no install and no server. Every calculation happens on the device and nothing is uploaded.

A teaching and research tool that puts **symptoms, vital signs, lab values and medical images** into one
assessment. It works in five short steps, asking one question at a time, and it ends with a result that
explains itself: what it thinks, what that rests on, what it is unsure about, and what would change the answer.

> **It is not a medical device.** It has not been approved by any regulator and has not been tested on real
> patients. The numbers are relative weights inside a single case, not probabilities of disease. A doctor decides.

## How the assessment works

| Step | What it asks | Can it be skipped |
|---|---|---|
| 1. Patient | Age, sex, and pregnancy where it changes the reference ranges | No, the model needs age and sex |
| 2. Vitals | Temperature, pulse, breathing rate, systolic pressure, oxygen, consciousness | Yes |
| 3. Symptoms | One question at a time, from a fixed set of common questions, with a running view of what the answers point to; a searchable list for anything not asked | Yes |
| 4. Labs | Values by hand, or a photograph of the lab report read in the browser (OCR), with every value checked by the reader | Yes |
| 5. Images | Chest X-ray, breast ultrasound, and a skin photo (its own model, shown separately) | Yes |

The result then gives four things, and a bare label would be a failure of the tool:

1. **What it thinks** — the leading possibilities with their relative weights.
2. **What this is based on** — the symptoms, the vitals with their NEWS2/qSOFA contributions, the abnormal lab
   findings with their readings, and the image model outputs.
3. **What it is unsure about** — what is missing, how close the top two are, and the dataset limits that apply.
4. **What would change the answer** — the missing input worth adding and the single question that moves the
   weights most.

It also reads the result aloud, prints to PDF, and saves a case to a local case board. Nothing leaves the browser.

## What it covers, and what it does not

66 named conditions with their ICD-10 codes, listed on the Coverage page: 49 from the symptom model and 17 from
the lab and image rules. Anything not on that list is outside the tool.

Out of scope, stated plainly on the page: CT, mammography, rare tumours, psychiatric and neurological disease,
injuries and poisoning, and any final diagnosis or treatment decision.

## Components and numbers (all on held-out data)

| Component | Data | Metric | Result |
|---|---|---|---|
| Symptom model (logistic regression) | DDXPlus — 132,448 train / 134,529 test | top-1 / top-3 / macro-F1 | 98.9% / 99.97% / 0.987 |
| Chest X-ray (CNN 64×64) | Chest X-Ray Pneumonia — 2,236 / 624 | AUC / sensitivity / specificity | 0.930 / 89.5% / 86.8% |
| Heart model (logistic) | UCI Heart Disease — 297 | 5-fold cross-validated AUC | 0.904 |
| Breast ultrasound (CNN 96×96) | BUSI — 624 / 156 | accuracy / macro-F1 / AUC | 85.3% / 0.828 / 0.92–0.94 |
| Skin (ResNet-18 transfer) | PAD-UFES-20 — 1,712 / 586, split by patient | balanced accuracy / AUC | 68.4% / 0.844 |
| Liver fibrosis | UCI HCV Egyptian patients — 1,385 | cross-validated AUC | 0.51 — **excluded** |

**Why the symptom numbers are so high:** DDXPlus patients are generated from a medical knowledge base, so the
model learns the generator's logic rather than the logic of real disease. The number measures how well it
recovers the structure of the data; it is not accuracy on real patients, and the app says so where the number appears.

## Data and licences

- **DDXPlus** — Tchango et al., NeurIPS Datasets & Benchmarks 2022 — CC BY 4.0.
- **Chest X-Ray Images (Pneumonia)** — Kermany et al. — CC BY 4.0 (`hf-vision/chest-xray-pneumonia`).
- **UCI Heart Disease (Cleveland)** — CC BY 4.0.
- **BUSI breast ultrasound** — Al-Dhabyani et al., Data in Brief 2018 — CC BY 4.0.
- **PAD-UFES-20** — skin images, CC BY 4.0.
- **UCI Hepatitis C Virus for Egyptian Patients** — CC BY 4.0, experiment only.
- Reference ranges: general laboratory sources (MedlinePlus, NHS, Mayo Clinic) — indicative values.
- **NEWS2** — Royal College of Physicians 2017 · **qSOFA** — Sepsis-3, JAMA 2016 · **CKD-EPI 2021**.

## What was left out, and why

- **CT:** the RSNA intracranial haemorrhage set is CC BY-NC-SA (non-commercial) and 144GB, and the Turkish stroke
  version has no stated licence. I do not add a model whose licence I cannot state plainly.
- **Mammography:** CBIS-DDSM is CC BY 3.0 but the full set is 163GB; it waits for a smaller copy.
- **Skin:** HAM10000 and ISIC are non-commercial; PAD-UFES-20 is CC BY 4.0 and the closest to a phone photo.

## The skin section (published, separate model)

A close-up skin photo gives three classes: benign, suspicious, pre-malignant. Method: ResNet-18 trained on
ImageNet and frozen at 224 pixels, with a class-weighted linear head, on PAD-UFES-20 (CC BY 4.0), split by patient.

| Metric | Value |
|---|---|
| Accuracy (3 classes) | 68.8% |
| Balanced accuracy | 68.4% |
| AUC (one-vs-rest) | 0.844 |
| Recall on malignant cases | 71.9% (179 of 249) |
| Accuracy (6 classes) | 56.0% / balanced 51.7% |

The published model is ONNX at int8, 11.3 MB (`skin_model_qdq.onnx`), downloaded once on first use through
onnxruntime-web. If it fails to load, the rest of the app still works. Limits: dermatoscope images from a single
centre in Brazil, an ordinary phone photo from a distance is not the same kind of image, and the six-class task is
still weak (SCC recall 32.5%). Files: `skin_model_card.json`, `train_skin_transfer.py`, `resnet18.py`.

## The voice layer and the Egyptian medical speech corpus (EG-MED-SPEECH)

Baseline: whisper-small int8 on 12 Egyptian non-medical clips gave **WER 33.1% / CER 9.3%** — far too weak for a
voice layer in a medical tool, because medical Egyptian Arabic is almost absent from the available Arabic data.

- `voice.html` + `prompts.js`: a recording page that runs in the browser — 57 Egyptian sentences in four groups
  (symptoms, vital signs and labs, app commands, free speech), 16 kHz mono WAV, exported as a ZIP with a manifest.
  The audio is never uploaded.
- `PROTOCOL.md`: how the corpus is collected (20–30 speakers, 50/50, four over 45, room setup, refusal rules,
  speaker split 70/15/15).
- `CONSENT.md`: the consent form — 18 or over, publication under CC BY 4.0, the withdrawal route, no voice
  imitation, and a warning that a speaker number is not anonymity.
- `LICENCE.md`: the corpus is CC BY 4.0 with an attribution line; the code is MIT; with an explicit exception for
  voice imitation and clinical use.
- `manifest.py`, `qc.py`: manifest building and quality control (sample rate, channels, duration, silence, coverage).
- `eval_wer.py`: WER/CER per speaker and per domain, with Arabic normalisation.
- `adapt_lora.py`: LoRA adaptation of openai/whisper-small on CPU.

In the app: voice input for the symptom search, and reading the report aloud, with the browser doing the listening
and the speaking rather than our model.

## Mammography (tried, not published)

CBIS-DDSM (CC BY 3.0), 3,086 images. Four attempts: from scratch at 96 (AUC 0.67), transfer learning at 224
(0.682), breast-boundary crops (0.682), and the strongest quadrant of each image (0.644). The ceiling is about
0.68 because the label is per image while the lesion is a few pixels. The right route is lesion crops (ROI) with
their coordinates from TCIA. There is no mammography section in the app.

## Rebuilding the site

The published `index.html` is a single self-contained file: the data, the models and the engines are inlined, so
the page works from a file or from Pages with no build step.

```bash
pip install numpy pandas scikit-learn torch pyarrow pillow
python3 prep_ddx.py            # build the DDXPlus matrix
python3 train_ddx.py           # symptom model + metrics
python3 train_imaging.py       # chest X-ray CNN + weight export
python3 train_labs.py          # heart and liver models
python3 build_site.py          # assemble data/*.json
python3 build_inline.py        # build the final index.html
```

```bash
python3 train_skin_transfer.py          # skin model from frozen ResNet-18 features
python3 manifest.py <root>              # build manifest.csv for the recordings
python3 qc.py <root>                    # recording quality control
python3 eval_wer.py manifest.csv --split test --model small   # baseline
python3 adapt_lora.py manifest.csv --out ./adapted            # adaptation
```

The interface is plain HTML, CSS and JavaScript in `index.html`: no framework, no build step, no external calls
except the speech model download when the skin section is opened.
