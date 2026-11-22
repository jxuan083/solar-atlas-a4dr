"""Compose the 3.4 comparison figures (UMAP vs PCA per modality) from the captured projections."""
from pathlib import Path
import json
from PIL import Image, ImageDraw, ImageFont
ROOT=Path(__file__).resolve().parents[1]; QA=ROOT/'qa'
metrics=json.loads((ROOT/'site/data.json').read_text())['meta']['metrics']
fontpath='/System/Library/Fonts/STHeiti Light.ttc'
def font(n):return ImageFont.truetype(fontpath,n)
def put(d,xy,s,n=18,fill='#202c28'):d.text(xy,s,font=font(n),fill=fill)
PAL={'train':'#256a92','test':'#b05c23'}
W,H=860,540; SCALE=0.78; w,h=int(W*SCALE),int(H*SCALE)
for mod in ['EO','IR']:
 m=metrics[mod]
 sheet=Image.new('RGB',(w*2+72,h+196),'#f4f5ef'); d=ImageDraw.Draw(sheet)
 put(d,(24,18),f'{mod} 影像：UMAP 與 PCA 二維投影比較（同一組 768 維向量，n={m["count"]}）',24)
 put(d,(24,56),'著色為資料分割；兩圖的點完全相同，差別只在降維方法。',17,'#58685f')
 x=24
 for i,(key,title) in enumerate([('umap','UMAP（n_neighbors=15, min_dist=0.1, metric=cosine）'),('pca','PCA（二維，完整 SVD）')]):
  im=Image.open(QA/f'observe-{mod}-{key}.png').convert('RGB').resize((w,h),Image.LANCZOS)
  x=24+i*(w+24)
  put(d,(x,92),title,19)
  sheet.paste(im,(x,118))
  d.rectangle([x,118,x+w-1,118+h-1],outline='#ccd3c9')
  r=m['recall10_umap'] if key=='umap' else m['recall10_pca']
  line=f'Recall@10 = {r:.1%}'+('' if key=='umap' else f'；前二軸解釋變異 {m["pca_variance"]:.1%}')
  put(d,(x,126+h),line,19)
 ly=160+h
 put(d,(24,ly+8),'圖例：',17,'#58685f')
 lx=86
 for key,lab in [('train','訓練集'),('test','測試集')]:
  d.ellipse([lx,ly+13,lx+13,ly+26],fill=PAL[key],outline='#f4f5ef')
  put(d,(lx+20,ly+8),lab,17,'#58685f'); lx+=108
 put(d,(lx+10,ly+8),'Recall@10：二維十近鄰與高維 cosine 十近鄰的平均交集比例，非分類正確率。',17,'#58685f')
 out=QA/f'shot-{mod}.png'; sheet.save(out)
 print(out, sheet.size, f'{out.stat().st_size/1024:.0f} KiB')
