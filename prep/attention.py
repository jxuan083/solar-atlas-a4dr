"""DINOv2-small 最後一層 CLS→patch 注意力，疊在原圖上輸出 site/attn.jpg（與 thumbs.jpg 同排列）。
uv run --with torch --with transformers --with numpy --with pandas --with pillow python prep/attention.py [Final 目錄]
不做 center crop：短邊縮到 224、長邊取 14 的倍數，讓熱圖覆蓋整張原圖；與抽 embedding 時的裁切略有差異。
"""
from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from transformers import AutoModel

ROOT = Path(__file__).resolve().parents[1]
FINAL = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parents[2] / 'Deep Learning/Final'
SPLITS = {'train': FINAL / '9_16_train_set/train', 'test': FINAL / '9_30_test_set/test'}
OUT = ROOT / 'site'
COLS, SIZE, PATCH = 64, 128, 14
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])

device = 'mps' if torch.backends.mps.is_available() else 'cpu'
model = AutoModel.from_pretrained('facebook/dinov2-small', attn_implementation='eager').to(device).eval()
df = pd.read_csv(FINAL / 'eda/embeddings/meta.csv').reset_index(drop=True)
data = json.loads((OUT / 'data.json').read_text())
assert [r['id'] for r in data['rows']] == list(df.id), 'data.json 與 meta.csv 順序不一致'


def colormap(a):
    # 低值透明藍、高值暖黃紅；a ∈ [0,1]
    stops = np.array([[0.0, 30, 60, 150], [0.4, 40, 160, 170], [0.7, 240, 200, 60], [1.0, 220, 40, 40]])
    return np.stack([np.interp(a, stops[:, 0], stops[:, k]) for k in (1, 2, 3)], -1)


def attention(im):
    w, h = im.size
    s = 224 / min(w, h)
    W, H = max(PATCH, round(w * s / PATCH) * PATCH), max(PATCH, round(h * s / PATCH) * PATCH)
    x = (np.asarray(im.resize((W, H), Image.Resampling.BICUBIC), dtype=np.float32) / 255 - MEAN) / STD
    x = torch.from_numpy(x.transpose(2, 0, 1)).float()[None].to(device)
    with torch.no_grad():
        att = model(pixel_values=x, output_attentions=True).attentions[-1]
    a = att[0, :, 0, 1:].mean(0).reshape(H // PATCH, W // PATCH).cpu().numpy()
    lo, hi = np.percentile(a, 1), np.percentile(a, 99.5)
    return np.clip((a - lo) / max(hi - lo, 1e-8), 0, 1)


rows = (len(df) + COLS - 1) // COLS
sprite = Image.new('RGB', (COLS * SIZE, rows * SIZE), '#e9ece7')
for i, r in df.iterrows():
    with Image.open(SPLITS[r.split] / r.modality / 'image' / f'{r.file}.jpg') as src:
        im = ImageOps.exif_transpose(src).convert('RGB')
    a = attention(im)
    view = ImageOps.contain(im, (SIZE, SIZE), Image.Resampling.LANCZOS)
    heat = Image.fromarray((a * 255).astype(np.uint8)).resize(view.size, Image.Resampling.BICUBIC)
    av = np.asarray(heat, dtype=np.float32) / 255
    base = np.asarray(view, dtype=np.float32).mean(-1, keepdims=True).repeat(3, -1) * 0.75
    alpha = (0.25 + 0.6 * av)[..., None]
    out = base * (1 - alpha) + colormap(av) * alpha
    tile = Image.fromarray(out.clip(0, 255).astype(np.uint8))
    sprite.paste(tile, ((i % COLS) * SIZE + (SIZE - tile.width) // 2, (i // COLS) * SIZE + (SIZE - tile.height) // 2))
    if i % 250 == 0:
        print(i, '/', len(df), flush=True)
sprite.save(OUT / 'attn.jpg', quality=80, optimize=True)
print('attn MB', (OUT / 'attn.jpg').stat().st_size / 1e6)
