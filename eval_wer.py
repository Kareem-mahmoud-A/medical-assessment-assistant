#!/usr/bin/env python3
"""Score a Whisper model (baseline or adapted) on the corpus, per speaker.

Usage:
  python3 eval_wer.py manifest.csv --split test --model small --out baseline.json
  python3 eval_wer.py manifest.csv --split test --model ./adapted --out adapted.json

Reports WER and CER overall and per speaker, plus a per-domain breakdown (symptoms /
vitals_labs / app_commands / free_speech), so a gain on clinical vocabulary is visible
separately from general dialect gain.
"""
import argparse, csv, json, re, sys, unicodedata
from collections import defaultdict

AR_DIAC = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
def norm(t):
    t = unicodedata.normalize("NFKC", t)
    t = AR_DIAC.sub("", t)
    t = re.sub(r"[إأآٱ]", "ا", t).replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    t = re.sub(r"[\u0660-\u0669]", lambda m: str(ord(m.group()) - 0x0660), t)
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()

def edit(a, b):
    if a == b: return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]

def wer(ref, hyp):
    r, h = norm(ref).split(), norm(hyp).split()
    return edit(r, h) / max(1, len(r))
def cer(ref, hyp):
    r, h = norm(ref).replace(" ", ""), norm(hyp).replace(" ", "")
    return edit(r, h) / max(1, len(r))

def speakers_for_split(manifest, split):
    spks = sorted({r["speaker"] for r in manifest})
    n = len(spks)
    cut1, cut2 = max(1, round(0.70 * n)), max(2, round(0.85 * n))
    return {"train": spks[:cut1], "dev": spks[cut1:cut2], "test": spks[cut2:],
            "all": spks}[split]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest"); ap.add_argument("--split", default="test")
    ap.add_argument("--model", default="small"); ap.add_argument("--out", default="wer.json")
    ap.add_argument("--device", default="cpu"); ap.add_argument("--compute", default="int8")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.manifest, encoding="utf-8")))
    keep = set(speakers_for_split(rows, a.split))
    rows = [r for r in rows if r["speaker"] in keep]
    if not rows:
        sys.exit(f"no rows for split {a.split}")
    from faster_whisper import WhisperModel
    m = WhisperModel(a.model, device=a.device, compute_type=a.compute)
    per_spk, per_dom = defaultdict(list), defaultdict(list)
    results = []
    for r in rows:
        segs, _ = m.transcribe(r["audio"], language="ar", beam_size=5)
        hyp = " ".join(s.text.strip() for s in segs)
        w, c = wer(r["text"], hyp), cer(r["text"], hyp)
        per_spk[r["speaker"]].append((w, c)); per_dom[r.get("domain", "")].append((w, c))
        results.append({"speaker": r["speaker"], "prompt_id": r.get("prompt_id"), "ref": r["text"],
                        "hyp": hyp, "wer": round(w, 4), "cer": round(c, 4)})
    def agg(d):
        flat = [x for v in d.values() for x in v]
        return {"n": len(flat), "wer": round(sum(x[0] for x in flat) / len(flat), 4),
                "cer": round(sum(x[1] for x in flat) / len(flat), 4)}
    out = {"model": a.model, "split": a.split, "speakers": sorted(keep),
           "overall": agg({"all": [(x["wer"], x["cer"]) for x in results]}),
           "per_speaker": {k: agg({k: v}) for k, v in sorted(per_spk.items())},
           "per_domain": {k: agg({k: v}) for k, v in sorted(per_dom.items())},
           "utterances": results}
    json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in ("model", "split", "overall", "per_speaker", "per_domain")},
                     ensure_ascii=False, indent=1))

if __name__ == "__main__":
    main()
