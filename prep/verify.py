"""uv run --with numpy --with pandas --with pillow --with scikit-learn --with playwright --with pyarrow python prep/verify.py"""
from pathlib import Path
import json, re, asyncio
import numpy as np
from playwright.async_api import async_playwright
ROOT=Path(__file__).resolve().parents[1]; QA=ROOT/'qa'; QA.mkdir(exist_ok=True)
checks={}
data=json.loads((ROOT/'site/data.json').read_text()); rows=data['rows'];X=np.load(ROOT.parents[2]/'Deep Learning/Final/eda/embeddings/dinov2_small.npy'); X=X/np.linalg.norm(X,axis=1,keepdims=True)
for i in np.random.default_rng(42).choice(len(rows),20,replace=False):
 r=rows[i];ids=np.array([j for j,t in enumerate(rows) if t['mod']==r['mod'] and j!=i]);s=X[ids]@X[i];nn=ids[np.argsort(-s,kind='stable')[:5]]
 assert list(nn)==[j for j,_ in r['nn']]
 assert np.allclose([v for _,v in r['nn']],X[nn]@X[i],atol=1e-6)
 tr=np.array([j for j in ids if rows[j]['split']=='train']);assert abs(r['trainSim']-(X[tr]@X[i]).max())<1e-6
checks['nearest_neighbors_20_samples']=True
assert all(len(r['nn'])==5 and r['label']=='unknown' for r in rows if r['split']=='test')
checks['test_labels_unknown']=True
async def main():
 async with async_playwright() as p:
  browser=await p.chromium.launch(executable_path='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',headless=True)
  page=await browser.new_page(viewport={'width':1440,'height':1100},device_scale_factor=1)
  errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
  await page.goto('http://127.0.0.1:8744/site/')
  await page.locator('main').wait_for(state='visible',timeout=60000)
  assert await page.locator('.dot').count()==sum(r['mod']=='EO' for r in rows)
  checks['initial_count']=True
  await page.locator('.tile').first.click();assert await page.locator('.neighbor').count()==5
  checks['image_and_neighbors']=True
  await page.select_option('#projection','pca');assert 'PCA' in await page.locator('#map-title').inner_text()
  await page.select_option('#color','cluster');assert await page.locator('#legend .key').count()==8
  checks['pca_and_clusters']=True
  await page.select_option('#mod','IR');assert await page.locator('.dot').count()==sum(r['mod']=='IR' for r in rows)
  await page.select_option('#split','test');assert '無已標註影像' in await page.locator('#summary').inner_text()
  await page.select_option('#label','defect');assert await page.locator('.dot').count()==0
  checks['filters_and_unknown_denominator']=True
  await page.click('#reset');await page.fill('#search','train_0001');assert await page.locator('.dot').count()==1
  checks['search']=True
  await page.click('#reset');box=await page.locator('#chart').bounding_box();await page.mouse.move(box['x']+box['width']/2,box['y']+box['height']/2);await page.mouse.wheel(0,-300);await page.wait_for_timeout(400)
  t=await page.locator('#chart > g > g').get_attribute('transform');assert t!='translate(0,0) scale(1)'
  await page.click('#fit');await page.click('#brush');before=await page.locator('#summary .big').inner_text()
  await page.mouse.move(box['x']+box['width']*.2,box['y']+box['height']*.2);await page.mouse.down();await page.mouse.move(box['x']+box['width']*.6,box['y']+box['height']*.7,steps=8);await page.mouse.up()
  assert await page.locator('#summary .big').inner_text()!=before
  await page.click('#clear');assert await page.locator('#summary .big').inner_text()==before
  checks['zoom_brush_clear']=True
  await page.click('#reset');await page.screenshot(path=str(QA/'desktop.png'),full_page=True)
  await page.set_viewport_size({'width':390,'height':844});assert await page.evaluate('document.documentElement.scrollWidth<=innerWidth')
  await page.screenshot(path=str(QA/'mobile.png'),full_page=True);checks['mobile_no_overflow']=True
  await page.set_viewport_size({'width':1440,'height':1100})
  # Test the exact single-file template under an opaque sandbox, including stylesheet sprite rewrites.
  await page.goto((ROOT.parent/'A4dr_112306034_潘振軒.html').as_uri())
  frame=page.frame_locator('#out-run');await frame.locator('main').wait_for(state='visible',timeout=60000)
  assert await frame.locator('.dot').count()==sum(r['mod']=='EO' for r in rows)
  bg=await frame.locator('.thumb').first.evaluate('(e)=>getComputedStyle(e).backgroundImage');assert 'data:image/jpeg;base64' in bg
  await frame.locator('.tile').first.click();assert await frame.locator('.neighbor').count()==5
  await frame.locator('#mod').select_option('IR');await frame.locator('#projection').select_option('pca');await frame.locator('#color').select_option('pseudo')
  checks['original_template_sandbox_assets_and_controls']=True
  await page.screenshot(path=str(QA/'template.png'),full_page=False)
  await page.click('#btn-view');expected=(ROOT/'本人視覺化分析.txt').read_text().strip() if (ROOT/'本人視覺化分析.txt').exists() else ''
  assert await page.locator('#v-analysis').input_value()==expected
  packaged=json.loads(re.search(r'<script id="a4dr-state" type="application/json">(.*?)</script>',(ROOT.parent/'A4dr_112306034_潘振軒.html').read_text(),re.S).group(1))
  assert await page.locator('#declared').is_checked()==packaged['declared']
  checks['provided_analysis_and_declaration_match_package']=True
  checks['page_errors']=errors
  assert not errors,errors
  await browser.close()
asyncio.run(main())
(QA/'checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2));print(json.dumps(checks,ensure_ascii=False,indent=2))
