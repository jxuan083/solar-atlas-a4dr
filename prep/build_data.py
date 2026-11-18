"""uv run --with numpy --with pandas --with pillow --with scikit-learn --with pyarrow python prep/build_data.py [embedding_directory]"""
from pathlib import Path
import sys, json, hashlib, importlib.metadata, io
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

ROOT=Path(__file__).resolve().parents[1]
SRC=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT.parents[2]/'Deep Learning/Final/eda/embeddings'
OUT=ROOT/'site'; OUT.mkdir(exist_ok=True)
df=pd.read_csv(SRC/'meta.csv').reset_index(drop=True)
X=np.load(SRC/'dinov2_small.npy')
assert len(df)==len(X) and X.ndim==2 and np.isfinite(X).all()
assert df.id.is_unique and np.isfinite(df[['x','y']].values).all()
norm=np.linalg.norm(X,axis=1); assert np.all(norm>0)
X=X/norm[:,None]
rows=[]
for i,r in df.iterrows():
 rows.append(dict(i=i,id=r['id'],split=r.split,mod=r.modality,file=r.file,pseudo=bool(r.pseudocolor),black=float(r.black_ratio),brightness=float(r.brightness),panels=None if pd.isna(r.n_panels) else int(r.n_panels),defects=None if pd.isna(r.n_defects) else int(r.n_defects),label=r.defect,umap=[round(float(r.x),5),round(float(r.y),5)]))
metrics={}
for mod in ['EO','IR']:
 ids=np.flatnonzero(df.modality.values==mod); A=X[ids]
 xy=PCA(n_components=2,svd_solver='full').fit(A)
 coords=xy.transform(A)
 km=KMeans(n_clusters=8,random_state=42,n_init=20).fit(A)
 sim=np.clip(A@A.T,-1,1); np.fill_diagonal(sim,-np.inf)
 nn=np.argsort(-sim,axis=1,kind='stable')[:,:10]
 train=np.flatnonzero(df.iloc[ids].split.values=='train')
 neartrain=train[np.argmax(sim[:,train],axis=1)]
 def recall(proj):
  d=((proj[:,None]-proj[None,:])**2).sum(-1); np.fill_diagonal(d,np.inf)
  pn=np.argsort(d,axis=1)[:,:10]
  return float(np.mean([len(set(a)&set(b))/10 for a,b in zip(nn,pn)]))
 metrics[mod]={'count':len(ids),'pca_variance':float(xy.explained_variance_ratio_.sum()),'recall10_umap':recall(df.iloc[ids][['x','y']].values),'recall10_pca':recall(coords),'clusters':8}
 for j,i in enumerate(ids):
  rows[i].update(pca=[round(float(v),6) for v in coords[j]],cluster=int(km.labels_[j]),nn=[[int(ids[k]),round(float(sim[j,k]),6)] for k in nn[j,:5]],trainSim=round(float(sim[j,neartrain[j]]),6))
# Letterboxed sprite, no raw images or vectors shipped to the browser.
COLS=64; SIZE=96; H=(len(df)+COLS-1)//COLS
sprite=Image.new('RGB',(COLS*SIZE,H*SIZE),'#e9ece7')
print('Loading archived thumbnail bytes',flush=True)
archive=pd.read_parquet(SRC/'atlas.parquet',columns=['id','image']).set_index('id')
assert set(df.id)==set(archive.index)
for i,r in df.iterrows():
 with Image.open(io.BytesIO(archive.loc[r['id'],'image']['bytes'])) as im:
  im=ImageOps.contain(im.convert('RGB'),(SIZE,SIZE),Image.Resampling.LANCZOS)
  sprite.paste(im,((i%COLS)*SIZE+(SIZE-im.width)//2,(i//COLS)*SIZE+(SIZE-im.height)//2))
sprite.save(OUT/'thumbs.jpg',quality=78,optimize=True)
meta={'n':len(df),'dim':X.shape[1],'spriteCols':COLS,'spriteSize':SIZE,'metrics':metrics,'sources':{'vectors_sha256':hashlib.sha256((SRC/'dinov2_small.npy').read_bytes()).hexdigest(),'metadata_sha256':hashlib.sha256((SRC/'meta.csv').read_bytes()).hexdigest()},'versions':{k:importlib.metadata.version(k) for k in ['numpy','pandas','pillow','scikit-learn']}}
(OUT/'data.json').write_text(json.dumps({'meta':meta,'rows':rows},ensure_ascii=False,separators=(',',':'),allow_nan=False))
(ROOT/'prep/metrics.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))
print(json.dumps(meta,indent=2)); print('data MB', (OUT/'data.json').stat().st_size/1e6, 'sprite MB', (OUT/'thumbs.jpg').stat().st_size/1e6)
