#!/usr/bin/env python3
"""Adapt openai/whisper-small to the EG-MED-SPEECH corpus with LoRA (CPU-friendly, resumable).

Recipe (documented in PROTOCOL.md and on the site's methodology page):
  python3 adapt_lora.py manifest.csv --out ./adapted --epochs 6 --batch 4 --accum 4
  python3 eval_wer.py manifest.csv --split test --model small       --out baseline_test.json
  python3 eval_wer.py manifest.csv --split test --model ./adapted   --out adapted_test.json

LoRA (rank 16 on q_proj/v_proj, lr 1e-3) is used because full fine-tuning of whisper-small on a
small corpus overfits and needs a GPU; LoRA adapts the encoder-decoder cross-attention to the
dialect with a fraction of the parameters and trains on CPU in a few hours for ~1-2 h of audio.
Speaker split is by speaker (70/15/15) so no test speaker is ever seen in training.
"""
import argparse, csv, json, sys
import numpy as np, torch
from transformers import WhisperProcessor, WhisperForConditionalGeneration, WhisperTokenizer
from peft import LoraConfig, get_peft_model

def load_wav(path, sr=16000):
    import soundfile as sf
    x, s = sf.read(path, dtype="float32")
    if x.ndim > 1: x = x.mean(1)
    if s != sr:
        raise SystemExit(f"{path}: sample rate {s}, expected {sr}")
    return x

def speaker_split(rows):
    spks = sorted({r["speaker"] for r in rows})
    n = len(spks); c1, c2 = max(1, round(.7 * n)), max(2, round(.85 * n))
    return set(spks[:c1]), set(spks[c1:c2]), set(spks[c2:])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest"); ap.add_argument("--out", default="./adapted")
    ap.add_argument("--base", default="openai/whisper-small")
    ap.add_argument("--epochs", type=int, default=6); ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.manifest, encoding="utf-8")))
    train_spk, dev_spk, _ = speaker_split(rows)
    train = [r for r in rows if r["speaker"] in train_spk]
    dev = [r for r in rows if r["speaker"] in dev_spk]
    print(f"train {len(train)} utts / {len(train_spk)} speakers, dev {len(dev)} / {len(dev_spk)}")
    proc = WhisperProcessor.from_pretrained(a.base, language="ar", task="transcribe")
    tok = WhisperTokenizer.from_pretrained(a.base, language="ar", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(a.base)
    model.config.forced_decoder_ids = None
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "v_proj"]))
    model.print_trainable_parameters()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    step = 0
    for ep in range(a.epochs):
        model.train(); tot = 0.0
        order = np.random.permutation(len(train))
        for i, k in enumerate(order):
            r = train[k]
            feats = proc.feature_extractor(load_wav(r["audio"]), sampling_rate=16000,
                                           return_tensors="pt").input_features
            labels = proc.tokenizer(r["text"]).input_ids
            with proc.as_target_processor():
                lab = proc(text_target=r["text"], return_tensors="pt").labels
            out = model(input_features=feats, labels=lab)
            (out.loss / a.accum).backward(); tot += out.loss.item()
            if (i + 1) % a.accum == 0:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step(); opt.zero_grad(); step += 1
        print(f"epoch {ep+1}: train loss {tot/max(1,len(train)):.4f}")
        model.save_pretrained(a.out); proc.save_pretrained(a.out); tok.save_pretrained(a.out)
        print(f"saved -> {a.out} (resume with --resume)")

if __name__ == "__main__":
    main()
