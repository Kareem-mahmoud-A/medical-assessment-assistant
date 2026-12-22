#!/usr/bin/env python3
"""QC the recording folder: sample rate, duration, silence, coverage. Usage: python3 qc.py <root>"""
import csv, json, sys, wave, pathlib, audioop
root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
prompts = [p["id"] for p in json.load(open(root / "prompts.json"))["prompts"]]
bad, spk_stats = [], {}
for spk in sorted(p for p in root.glob("wav/*") if p.is_dir()):
    have = {w.stem for w in spk.glob("*.wav")}
    missing = [p for p in prompts if p not in have]
    issues = []
    for wav in sorted(spk.glob("*.wav")):
        with wave.open(str(wav)) as w:
            sr, n, ch, sw = w.getframerate(), w.getnframes(), w.getnchannels(), w.getsampwidth()
            data = w.readframes(n)
        dur = n / sr
        rms = audioop.rms(data, sw) if data else 0
        if sr != 16000: issues.append((wav.name, f"sr={sr}"))
        if ch != 1: issues.append((wav.name, f"channels={ch}"))
        if not (0.5 <= dur <= 15): issues.append((wav.name, f"dur={dur:.1f}s"))
        if rms < 200: issues.append((wav.name, "near-silent"))
    spk_stats[spk.name] = {"files": len(have), "missing": len(missing), "issues": len(issues)}
    bad += [(spk.name, *i) for i in issues]
print(json.dumps({"speakers": spk_stats, "issue_count": len(bad), "issues": bad[:40]}, ensure_ascii=False, indent=1))
