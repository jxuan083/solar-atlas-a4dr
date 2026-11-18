"""Render actual data samples and projection screenshots for in-chat observation."""
from pathlib import Path
import asyncio, json, io
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps
from playwright.async_api import async_playwright
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'qa';OUT.mkdir(exist_ok=True)
data=json.loads((ROOT/'site/data.json').read_text()); rows=data['rows']
archive=pd.read_parquet(ROOT.parents[2]/'Deep Learning/Final/eda/embeddings/atlas.parquet',columns=['id','image']).set_index('id')
fontpath='/System/Library/Fonts/STHeiti Light.ttc'
def font(n):return ImageFont.truetype(fontpath,n)
def put(d,xy,s,n=18,fill='#202c28'):d.text(xy,s,font=font(n),fill=fill)
def raw(r):return Image.open(io.BytesIO(archive.loc[r['id'],'image']['bytes'])).convert('RGB')
# Four source groups, a labelled trio from each. Deterministic selection; no representativeness claim.
chosen=[]
for mod in ['EO','IR']:
 for split in ['train','test']:
  group=[r for r in rows if r['mod']==mod and r['split']==split]
  if split=='train':
   picks=[next(r for r in group if r['label']=='defect'),next(r for r in group if r['label']=='normal'),max(group,key=lambda r:r['brightness'])]
  else:picks=[group[0],min(group,key=lambda r:r['black']),min(group,key=lambda r:r['trainSim'])]
  chosen.append((mod,split,picks))
sheet=Image.new('RGB',(1040,1020),'#f4f5ef');d=ImageDraw.Draw(sheet)
put(d,(24,16),'實際照片樣本｜每格是一張照片，可能包含多片面板',25)
put(d,(24,55),'按模態與資料分割挑選示例；不是隨機抽樣。照片依原比例顯示。',16)
for row,(mod,split,picks) in enumerate(chosen):
 y=100+row*225;put(d,(24,y),mod+' / '+('訓練集' if split=='train' else '測試集'),20)
 for col,r in enumerate(picks):
  x=205+col*275;im=ImageOps.contain(raw(r),(255,165));sheet.paste(im,(x+(255-im.width)//2,y+(165-im.height)//2))
  put(d,(x,y+172),r['file'],16)
  lab={'defect':'含瑕疵標註','normal':'無瑕疵標註','unknown':'標籤未知'}[r['label']]
  put(d,(x,y+195),lab,16)
sheet.save(OUT/'observation-samples.png')
# An actual image with its precomputed 768-D nearest neighbours.
r=next(r for r in rows if r['mod']=='EO' and r['split']=='train' and r['label']=='defect')
near=Image.new('RGB',(1040,610),'#f4f5ef');d=ImageDraw.Draw(near)
put(d,(24,16),'一張照片與它的高維最近鄰',25)
put(d,(24,56),'相似度由原始 768 維向量 cosine 計算；不使用二維圖上的距離。',17)
for k,(q,sim) in enumerate([(r,None)]+[(rows[idx],v) for idx,v in r['nn']]):
 x=24+(k%3)*342;y=105+(k//3)*250
 put(d,(x,y),('查詢照片' if k==0 else f'近鄰 {k} · cosine {sim:.4f}'),18)
 im=ImageOps.contain(raw(q),(310,160));near.paste(im,(x+(310-im.width)//2,y+32+(160-im.height)//2))
 put(d,(x,y+195),q['id'],16)
 put(d,(x,y+217),{'defect':'含瑕疵標註','normal':'無瑕疵標註','unknown':'標籤未知'}[q['label']],16)
near.save(OUT/'observation-neighbors.png')
async def capture():
 async with async_playwright() as p:
  browser=await p.chromium.launch(executable_path='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',headless=True)
  page=await browser.new_page(viewport={'width':1320,'height':1000},device_scale_factor=1)
  await page.goto((ROOT.parent/'A4dr_112306034_潘振軒.html').as_uri())
  fr=page.frame_locator('#out-run');await fr.locator('main').wait_for(state='visible',timeout=60000)
  shots=[]
  for mod in ['EO','IR']:
   await fr.locator('#mod').select_option(mod)
   for method in ['umap','pca']:
    await fr.locator('#projection').select_option(method)
    path=OUT/f'observe-{mod}-{method}.png'
    markup=await fr.locator('#chart').evaluate('(e)=>e.outerHTML')
    clean=await browser.new_page(viewport={'width':860,'height':540})
    await clean.set_content('<style>body{margin:0;background:#ebeee6}svg{display:block;width:860px;height:540px}.dot{stroke:#f4f5ef;stroke-width:.35;opacity:.82}</style>'+markup)
    await clean.locator('svg').screenshot(path=str(path));await clean.close();shots.append((mod,method,path))
  await browser.close()
 canvas=Image.new('RGB',(1200,920),'#f4f5ef');d=ImageDraw.Draw(canvas)
 put(d,(24,16),'相同資料的降維分布｜藍色：訓練集　橘色：測試集',24)
 put(d,(24,55),'每點一張照片。各圖獨立縮放；軸向、群間距離與群面積不可直接互比。',16)
 for k,(mod,method,path) in enumerate(shots):
  x=20+(k%2)*600;y=100+(k//2)*405
  put(d,(x,y),f'{mod} / {method.upper()}',21)
  im=ImageOps.contain(Image.open(path).convert('RGB'),(570,355));canvas.paste(im,(x,y+36))
 canvas.save(OUT/'observation-projections.png')
asyncio.run(capture())
print('Saved observation-samples.png, observation-neighbors.png, observation-projections.png')
