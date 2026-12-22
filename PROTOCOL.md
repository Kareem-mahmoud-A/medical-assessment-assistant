# EGY-MED-SPEECH — collection protocol (v1.0)

A small Egyptian Arabic medical speech corpus, collected and released by the project author,
so that an ASR model can be adapted to Egyptian dialect on clinical vocabulary. This file is the
method section of the corpus paper: it says who spoke, what they read, how it was recorded, how it
was checked, and under what licence it is released.

## 1. Why a new corpus
Public Arabic ASR data is overwhelmingly MSA or Gulf/Levantine, and clinical vocabulary in dialect
is almost absent. Baseline measurement on this project: whisper-small int8 scored **WER 33.1% /
CER 9.3%** on 12 Egyptian call-centre clips (not medical). That is far too high for a voice layer on a
medical tool, so the corpus is a contribution, not a convenience.

## 2. Speakers
- Target: **20 speakers minimum** for a usable dev/test split; 30 preferred.
- Balance: aim 50/50 male/female, ages 18-60, at least 4 speakers over 45 (older voices are what a
  clinic actually hears).
- Accent: Egyptian colloquial, Cairo/Delta base. Record region, age band and sex per speaker; no names,
  no phone numbers, no identifying detail beyond that.
- Each speaker records the **whole prompt list** (57 prompts) in one sitting (~25-35 minutes).
- Overlap rule: nobody may record twice under two speaker IDs. Speaker IDs are S01, S02, ... assigned
  in recording order and stored only in `speakers.csv` held by the author.

## 3. Prompts
`prompts.json` holds 57 prompts in four groups:
- `symptoms` (20): read sentences describing complaints in Egyptian Arabic.
- `vitals_labs` (18): read sentences with numbers, units and lab values spoken as people say them.
- `app_commands` (12): short commands a user would say to the app.
- `free_speech` (5): open questions, answered for 60-120 seconds each (spontaneous speech, no script).

Read prompts are spoken **exactly as written**, at a natural pace, no acting. If the speaker stumbles,
they repeat the whole sentence; the earlier take is discarded, not trimmed.

## 4. Recording setup
- Phone or laptop mic, 16 kHz mono WAV (the recorder page does this in the browser).
- Quiet room, phone on a table, mouth ~20 cm from the mic. No air conditioning, no TV.
- One file per prompt: `wav/<speaker>/<prompt_id>.wav`, plus `<prompt_id>.txt` holding the exact
  transcript as spoken (for read prompts it equals the prompt text; for spontaneous prompts it is a
  verbatim transcription typed afterwards).
- Do not normalise, denoise or trim by hand; keep raw audio. Any processing happens in the pipeline so
  it is reproducible.

## 5. Consent and personal data
Every speaker reads and signs `CONSENT_ar.md` before recording, and the recorder page will not start
until the speaker ticks three boxes: 18 or older, consent read and agreed, and "I will not say a real
person's name or a real patient's details". Adults only - the project records no minors.
A recording is not permission to publish: the author reviews the takes before any release, and a speaker
who withdraws before publication has every file deleted and gets written confirmation. The withdrawal
route (email the research address with the speaker ID) is written in the consent form and on the page.

Speaker IDs (S01, S02, ...) are file-naming keys, **not** anonymisation. A voice stays identifiable to
anyone who knows the speaker; that is stated to every speaker in the consent form and on the recorder
page, and nobody is recorded who is uncomfortable with it. It states: what is recorded, that the
audio and transcripts are published openly under CC BY 4.0, that they can withdraw before publication,
and that no clinical or identifying information is recorded. Speakers must not describe a real illness
with identifying detail; the prompts are generic on purpose.

## 6. Quality control
- Reject a file if: clipping, background speech, wrong sentence, silence > 0.5 s at both ends, or
  duration outside 0.5-15 s for read prompts.
- Re-record rejected files the same session.
- After collection, run `python3 qc.py` (checks sample rate, duration, silence ratio, and that every
  speaker has all 57 prompts).

## 7. Splits
Split **by speaker**, never by utterance: 70% train / 15% dev / 15% test speakers. Held-out numbers are
reported per speaker on the test split, never pooled with training speakers. This is the number that
goes on the site.

## 8. Release
Audio + transcripts + prompts + this protocol + `speakers.csv` (anonymised columns only) under
**CC BY 4.0**. Licence text and the attribution line are in `LICENCE.md`.
