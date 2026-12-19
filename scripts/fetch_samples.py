#!/usr/bin/env python3
"""
يسحب عينة من tarteel-ai/everyayah (streaming، بدون تحميل الـ 117GB)
لآيات فيها حروف الـ MVP، ويحفظ wav + manifest.csv.

الخطوة دي بتختار الآيات وتحدد مواضع الحروف في النص فقط.
قص نافذة حوالين الحرف نفسه بيحتاج محاذاة صوتية (خطوة لاحقة).

أمثلة:
  python scripts/fetch_samples.py --list-reciters
  python scripts/fetch_samples.py --reciters abdulsamad husary --per-letter 30
"""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

DATASET = "tarteel-ai/everyayah"
# label -> الحروف الفعلية اللي بتتحسب تحت الـ label ده
LETTERS = {
    "ض": "ض", "ظ": "ظ",
    "ص": "ص", "س": "س",
    "ط": "ط", "ت": "ت",
    "ق": "ق", "ك": "ك",
    "ح": "ح", "ه": "ه",
    "ع": "ع", "ء": "أإءؤئ",
}
CHAR_TO_LABEL = {c: lab for lab, chars in LETTERS.items() for c in chars}
MARK = re.compile(r"[\u064B-\u0652\u0670\u0640\u06D6-\u06ED]")


def find_targets(text):
    """يرجّع قائمة بمواضع حروف الـ MVP: الكلمة، رقمها، الحرف، التشكيل اللي بعده."""
    out = []
    for w_idx, word in enumerate(text.split()):
        letters = []  # (base, marks)
        for ch in word:
            if MARK.match(ch):
                if letters:
                    letters[-1][1] += ch
            else:
                letters.append([ch, ""])
        for l_idx, (base, marks) in enumerate(letters):
            label = CHAR_TO_LABEL.get(base)
            if label:
                out.append({
                    "word_idx": w_idx, "word": word,
                    "letter_idx": l_idx, "label": label, "marks": marks,
                })
    return out


def open_stream(split):
    from datasets import Audio, load_dataset
    ds = load_dataset(DATASET, split=split, streaming=True)
    return ds.cast_column("audio", Audio(sampling_rate=16000))


def list_reciters(split, n):
    ds = open_stream(split)
    counts = Counter()
    for i, row in enumerate(ds):
        counts[row["reciter"]] += 1
        if i + 1 >= n:
            break
    for name, c in counts.most_common():
        print(f"{name}\t{c}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--list-reciters", action="store_true",
                    help="يعد القراء في أول --scan صف ويخرج")
    ap.add_argument("--reciters", nargs="+", default=[])
    ap.add_argument("--per-letter", type=int, default=30,
                    help="أقل عدد آيات لكل (قارئ، حرف)")
    ap.add_argument("--scan", type=int, default=50000,
                    help="أقصى عدد صفوف يتم فحصها")
    ap.add_argument("--out", default="data/raw")
    args = ap.parse_args()

    if args.list_reciters:
        list_reciters(args.split, args.scan)
        return
    if not args.reciters:
        ap.error("حدد --reciters أو استخدم --list-reciters")

    import numpy as np
    import soundfile as sf

    out = Path(args.out)
    (out / "wav").mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.csv"
    new_file = not manifest_path.exists()
    counts = Counter()  # (reciter, label) -> عدد الآيات
    wanted = set(args.reciters)

    ds = open_stream(args.split)
    saved = 0
    with open(manifest_path, "a", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        if new_file:
            wr.writerow(["file", "reciter", "duration", "text", "targets_json"])
        for i, row in enumerate(ds):
            if i >= args.scan:
                break
            rec = row["reciter"]
            if rec not in wanted:
                continue
            targets = find_targets(row["text"])
            labels = {t["label"] for t in targets}
            if not any(counts[(rec, lab)] < args.per_letter for lab in labels):
                continue
            name = f"{rec}_{i:07d}.wav"
            audio = np.asarray(row["audio"]["array"], dtype="float32")
            sf.write(out / "wav" / name, audio, 16000)
            wr.writerow([f"wav/{name}", rec, row["duration"], row["text"],
                         json.dumps(targets, ensure_ascii=False)])
            for lab in labels:
                counts[(rec, lab)] += 1
            saved += 1
            if saved % 25 == 0:
                print(f"saved {saved} (scanned {i + 1})", flush=True)
            done = all(counts[(r, lab)] >= args.per_letter
                       for r in wanted for lab in LETTERS)
            if done:
                break

    print(f"تم حفظ {saved} آية في {out}")
    for (rec, lab), c in sorted(counts.items()):
        print(f"{rec}\t{lab}\t{c}")


if __name__ == "__main__":
    main()
