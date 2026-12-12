"""Before/after comparison page with a slider (single HTML + two JPEGs, works from file:// and GitHub Pages).

Example:
  python make_compare.py sweep/k_0/prediction.tif corrected_inference/prediction.tif docs/compare \
      --title "PHerc0846B seed_3170 – Argus-v3" --before-label "original surface" --after-label "after depth offsets"
"""
import argparse
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
 body{margin:0;background:#111;color:#eee;font:15px/1.4 system-ui,sans-serif}
 header{padding:12px 16px;display:flex;flex-wrap:wrap;gap:12px;align-items:center}
 h1{font-size:17px;margin:0 12px 0 0}
 .wrap{position:relative;max-width:min(96vw,__W__px);margin:0 auto 16px;user-select:none;touch-action:none;cursor:ew-resize}
 .wrap img{display:block;width:100%;height:auto;pointer-events:none}
 .after{position:absolute;inset:0;clip-path:inset(0 0 0 50%)}
 .bar{position:absolute;top:0;bottom:0;left:50%;width:3px;margin-left:-1px;background:#ffd84a;box-shadow:0 0 6px #000}
 .knob{position:absolute;top:50%;left:50%;width:34px;height:34px;margin:-17px 0 0 -17px;border-radius:50%;background:#ffd84a;color:#111;
       display:flex;align-items:center;justify-content:center;font-weight:700;box-shadow:0 0 8px #000}
 .lab{position:absolute;top:8px;padding:3px 8px;background:rgba(0,0,0,.7);border-radius:4px;font-weight:600}
 .lab.l{left:8px}.lab.r{right:8px}
 label{display:flex;gap:6px;align-items:center}
</style></head><body>
<header><h1>__TITLE__</h1>
 <label>position <input type="range" id="pos" min="0" max="100" value="50" step="0.1"></label>
 <label><input type="checkbox" id="swap"> swap sides</label>
 <span style="color:#aaa">drag on the image, or use the arrow keys</span></header>
<div class="wrap" id="w">
 <img src="before.jpg" alt="before" id="ib">
 <img src="after.jpg" alt="after" class="after" id="ia">
 <div class="bar" id="bar"></div><div class="knob" id="knob">&#x2194;</div>
 <span class="lab l" id="ll">__BEFORE__</span><span class="lab r" id="lr">__AFTER__</span>
</div>
<script>
const w=document.getElementById('w'),ia=document.getElementById('ia'),ib=document.getElementById('ib'),bar=document.getElementById('bar'),
 knob=document.getElementById('knob'),pos=document.getElementById('pos'),swap=document.getElementById('swap'),ll=document.getElementById('ll'),lr=document.getElementById('lr');
function set(p){p=Math.max(0,Math.min(100,p));pos.value=p;ia.style.clipPath=`inset(0 0 0 ${p}%)`;bar.style.left=p+'%';knob.style.left=p+'%';}
function fromEvent(e){const b=w.getBoundingClientRect();set((e.clientX-b.left)/b.width*100);}
let drag=false;
w.addEventListener('pointerdown',e=>{drag=true;w.setPointerCapture(e.pointerId);fromEvent(e);});
w.addEventListener('pointermove',e=>{if(drag)fromEvent(e);});
w.addEventListener('pointerup',()=>drag=false);
pos.addEventListener('input',()=>set(parseFloat(pos.value)));
document.addEventListener('keydown',e=>{if(e.key==='ArrowLeft')set(parseFloat(pos.value)-2);if(e.key==='ArrowRight')set(parseFloat(pos.value)+2);});
swap.addEventListener('change',()=>{const s=swap.checked;ib.src=s?'after.jpg':'before.jpg';ia.src=s?'before.jpg':'after.jpg';
 ll.textContent=s?'__AFTER__':'__BEFORE__';lr.textContent=s?'__BEFORE__':'__AFTER__';});
set(50);
</script></body></html>
"""


def load(path):
    a = tifffile.imread(path).astype(np.float32)
    return np.clip(a / 255.0 if a.max() > 1.5 else a, 0, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("before"); ap.add_argument("after"); ap.add_argument("out")
    ap.add_argument("--title", default="Before / after")
    ap.add_argument("--before-label", default="before"); ap.add_argument("--after-label", default="after")
    ap.add_argument("--crop", default="", help="y0,y1,x0,x1 as fractions, e.g. 0.2,0.8,0.1,0.9")
    ap.add_argument("--width", type=int, default=1800, help="output width in px")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    b, f = load(a.before), load(a.after)
    if b.shape != f.shape:
        raise SystemExit(f"images differ in size: {b.shape} vs {f.shape}")
    h, w = b.shape
    if a.crop:
        y0, y1, x0, x1 = map(float, a.crop.split(","))
        sl = (slice(int(y0 * h), int(y1 * h)), slice(int(x0 * w), int(x1 * w)))
        b, f = b[sl], f[sl]
    for img, name in ((b, "before.jpg"), (f, "after.jpg")):
        im = Image.fromarray((img * 255).astype(np.uint8))
        if im.width > a.width:
            im = im.resize((a.width, round(im.height * a.width / im.width)), Image.LANCZOS)
        im.save(out / name, quality=90)
    page = (PAGE.replace("__TITLE__", a.title).replace("__BEFORE__", a.before_label)
            .replace("__AFTER__", a.after_label).replace("__W__", str(min(a.width, b.shape[1]))))
    (out / "index.html").write_text(page, encoding="utf-8")
    print("comparison ->", out / "index.html")


if __name__ == "__main__":
    main()
