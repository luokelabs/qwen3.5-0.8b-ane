"""Calibration and evaluation token rows. Output folder (default <Q08_WORK>/data):

  wiki2_train.txt, wiki2_test.txt   WikiText-2 raw, the layout Forge's qwen38_gptq_27b.py reads (WIKI=)
  zh_cal_rows.npy                   256 x 1024 tokens of Chinese Wikipedia, GPTQ uses the first 64 rows (CAL_MIX=)
  zh/trace.npz                      16 x 1024 held-out Chinese tokens (every 10th article) for eval/quality.py

Articles under 400 characters are skipped. Wikipedia is streamed, not downloaded whole.

    python quant/calib_data.py [out dir]
"""
import sys
from pathlib import Path

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import SRC_MODEL, WORK  # noqa: E402

out = Path(sys.argv[1]) if len(sys.argv) > 1 else WORK / "data"
(out / "zh").mkdir(parents=True, exist_ok=True)

for split in ("train", "test"):
    f = out / f"wiki2_{split}.txt"
    if not f.exists():
        f.write_text("\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)["text"]))
        print(f, f.stat().st_size, "bytes", flush=True)

if not (out / "zh_cal_rows.npy").exists():
    tok = Tokenizer.from_file(str(SRC_MODEL / "tokenizer.json"))
    eot = tok.token_to_id("<|endoftext|>") or 0
    cal, ev = [], []
    for i, a in enumerate(load_dataset("wikimedia/wikipedia", "20231101.zh", split="train", streaming=True)):
        if len(a["text"]) < 400:
            continue
        (ev if i % 10 == 0 else cal).extend(tok.encode(a["text"]).ids + [eot])
        if len(cal) > 300 * 1024 and len(ev) > 20 * 1024:
            break
    cal = np.array(cal[:256 * 1024], np.int64).reshape(256, 1024)
    np.savez(out / "zh/trace.npz", ids=np.array(ev[:16 * 1024], np.int32), lengths=np.full(16, 1024, np.int32))
    np.save(out / "zh_cal_rows.npy", cal)
    print("zh_cal_rows", cal.shape, repr(tok.decode(cal[0][:30].tolist())), flush=True)
