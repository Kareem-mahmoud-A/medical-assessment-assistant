#!/usr/bin/env python3
"""Build manifest.csv from wav/<speaker>/<prompt>.wav + .txt. Usage: python3 manifest.py <root> <out.csv>"""
import csv, json, sys, wave, pathlib
root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
out = sys.argv[2] if len(sys.argv) > 2 else "manifest.csv"
prompts = {p["id"]: p for p in json.load(open(root / "prompts.json"))["prompts"]}
rows = []
for spk in sorted(p for p in root.glob("wav/*") if p.is_dir()):
    for wav in sorted(spk.glob("*.wav")):
        txt = wav.with_suffix(".txt")
        if not txt.exists():
            continue
        with wave.open(str(wav)) as w:
            sr, dur, ch = w.getframerate(), w.getnframes() / w.getframerate(), w.getnchannels()
        pid = wav.stem
        rows.append({"speaker": spk.name, "prompt_id": pid,
                     "kind": prompts.get(pid, {}).get("kind", "read"),
                     "domain": prompts.get(pid, {}).get("domain", ""),
                     "audio": str(wav.relative_to(root)), "text": txt.read_text(encoding="utf-8").strip(),
                     "duration_s": round(dur, 2), "sr": sr, "channels": ch})
with open(root / out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["speaker"])
    w.writeheader(); w.writerows(rows)
print(f"{len(rows)} rows -> {root/out}")
