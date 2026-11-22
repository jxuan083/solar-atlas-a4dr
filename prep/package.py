"""Package the project into the original teacher template without altering template logic."""
from pathlib import Path
import json,base64,time,hashlib,argparse,io
from PIL import Image
parser=argparse.ArgumentParser()
parser.add_argument('--confirm-declaration',action='store_true',help='Set only when the student explicitly instructs confirmation.')
args=parser.parse_args()
ROOT=Path(__file__).resolve().parents[1]
site=ROOT/'site'; data=json.loads((site/'data.json').read_text()); n=data['meta']['n']; metrics=data['meta']['metrics']; rows=data['rows']
tr=sum(r['split']=='train' for r in rows); te=n-tr
files=[]
for p in sorted(site.iterdir()):
 if not p.is_file():continue
 raw=p.read_bytes();r={'path':p.name,'size':len(raw)}
 if p.suffix=='.jpg':r.update(b64=base64.b64encode(raw).decode(),mime='image/jpeg')
 else:r['text']=raw.decode()
 files.append(r)
shots=[]
for name in ['shot-EO.png','shot-IR.png']:
 p_shot=ROOT/'qa'/name
 if not p_shot.exists():continue
 buf=io.BytesIO();Image.open(p_shot).convert('RGB').save(buf,'WEBP',quality=84,method=6)
 shots.append('data:image/webp;base64,'+base64.b64encode(buf.getvalue()).decode())
analysis_file=ROOT/'本人視覺化分析.txt'
analysis=analysis_file.read_text().strip() if analysis_file.exists() else ''
state={'v':1,'docId':'leo-a4dr-solar-20261118','savedAt':int(time.time()*1000),'bakedAt':int(time.time()*1000),'sid':'112306034','name':'潘振軒','declared':args.confirm_declaration,'noai':False,'files':files,'entry':'index.html',
'info':{'topic':'Solar Atlas：以 DINOv2 與降維投影探索太陽能板影像的相似性及訓練／測試分布','usage':'切換 EO／IR 模態與 UMAP／PCA；選擇著色方式，依 train／test、影像瑕疵標籤或檔名篩選。滾輪縮放、拖曳平移；按「框選統計」拖出矩形，右側與縮圖清單會同步更新。按散點或縮圖顯示影像、元資料與五個高維最近鄰；近鄰按鈕可繼續跳轉。清除框選、還原視角與重設全部分別控制選取、視角及篩選。下方方法區可展開比較指標與限制。','repo':'https://github.com/jxuan083/solar-atlas-a4dr（僅程式；競賽影像、縮圖與高維向量依授權不公開）'},
'data':{'name':'AI CUP 2026 太陽能板瑕疵檢測與根因分析競賽：EO／IR 影像','src':'AIdea／課程專題既有競賽資料','url':'https://www.aidea-web.tw/topic/3c8ec48b-0dff-4b14-9b5e-d91bbb98c699','kind':'image','license':'非開放競賽資料，依主辦方授權使用；本人已確認可用於課堂繳交（2026-11-18），不公開散布。模型 facebook/dinov2-small：Apache-2.0。','nRaw':f'{n:,} 張（既有 train／test 影像索引範圍）','nUsed':f'{n:,} 張，全數使用',
'note':f'資料來自可見光 EO 與紅外線 IR 太陽能板巡檢影像，本作品沿用既有專題的完整影像特徵索引，共 {n} 張，其中訓練影像 {tr} 張、測試影像 {te} 張，未額外抽樣。一列代表一張照片，而不是單片面板。元資料包含資料分割、影像模態、檔名、面板與瑕疵標註數、影像亮度、黑色背景比例，以及啟發式偽彩色指標。訓練影像是否含瑕疵由原始標註判定；測試影像無標註，因此以未知呈現，不把缺值當作正常。另附局部保存之縮圖、投影座標、分群與近鄰結果；原始高維向量不包入繳交檔。'},
'prep':{'pre':'沿用既有專題的影像特徵與元資料，先檢查影像識別碼唯一、向量筆數與資料列一致、向量及投影無非有限值，再重新做 L2 正規化。影像依原始程式轉成 RGB，使用模型 AutoImageProcessor 的預設縮放、中心裁切與正規化；目前官方處理設定為短邊縮至 256、中心裁切 224×224、ImageNet 均值與標準差。既有抽取環境未保存套件版本，因此不宣稱該歷史環境可逐位元重現。保留拍攝近似但識別碼不同的影像，讓近重複現象可被探索，並不宣稱影像內容已去重。本次將既有縮圖等比例縮至 96×96 以內，補背景後合成一張 sprite，減少檔案數與體積。缺失的測試標註維持未知；既有亮度與偽彩色等衍生欄位沿用原抽取程式定義。',
'emb':'使用 facebook/dinov2-small 的既有影像特徵。模型的單一 token 隱藏維度為 384；原始專題抽取程式將 CLS token 與其餘 patch tokens 的平均各取 384 維後串接，得到 768 維向量，再以 L2 正規化。因此本作品不是把模型原生維度誤寫成 768。選擇自監督視覺模型是為了比較巡檢照片的整體外觀、紋理與拍攝條件，不需要額外的文字描述或瑕疵分類訓練。向量相似度以 cosine 計算，供使用者驗證圖上鄰近點是否也在高維空間相似；模型並未針對此資料微調，整張圖的 embedding 也不等同於面板瑕疵偵測器。模型卡與原始抽取程式均列於附錄。',
'dr':'主視圖沿用既有專題計算的 UMAP：n_components=2、n_neighbors=15、min_dist=0.1、metric=cosine、random_state=0。EO 與 IR 分開擬合，避免兩種影像外觀差異主導整體佈局；原程式對 IR 水平位移只供排版，本作品各模態分頁呈現，位移不影響同模態距離。鄰居數十五與最小距離零點一作為局部結構探索的固定設定，未宣稱經過最佳化。另以 PCA 二維作線性基準，使用完整 SVD，在同模態正規化高維向量上擬合。兩種投影均包含訓練與測試影像，屬探索式分析；不拿測試標籤調整模型，也不據此回報預測效能。二維座標僅供探索，尤其不能把 UMAP 的群間距離或面積解讀成瑕疵嚴重度。',
'cmp':'比較同一組高維影像向量的 UMAP 與 PCA 二維投影。Recall@10 定義為每張影像在二維歐氏距離下的十個最近鄰，和原始高維 cosine 的十個最近鄰之交集比例，再取平均；兩者皆排除自己。此指標反映局部鄰域保留，並非分類正確率。'+ '\n\n'.join(f'{mod}：{m["count"]} 張；PCA 前二軸解釋變異 {m["pca_variance"]:.2%}；UMAP Recall@10={m["recall10_umap"]:.2%}，PCA Recall@10={m["recall10_pca"]:.2%}。' for mod,m in metrics.items())+'\n\n下方兩張比較圖為同一組向量在 EO 與 IR 的 UMAP 與 PCA 並排投影，點與著色完全相同，只換降維方法，圖下標示各自的 Recall@10。兩種投影的數值比較由程式計算並於作品下方列出；可切換投影後選同一張影像，對照固定的高維近鄰。比較僅針對目前這份資料與設定，不推廣成某種降維方法普遍較佳。','shots':shots},
'vis':{'feat':'作品以 D3 建立散佈圖，提供滾輪縮放、平移、矩形框選、編號搜尋、訓練與測試篩選、瑕疵標籤篩選及兩種降維方法切換。著色可依資料分割、影像標籤、分群、偽彩色指標或最近訓練影像相似度切換，圖例同步更新。框選與篩選會連動右側數量、標籤長條圖與分頁縮圖；瑕疵比例只以有標註的訓練影像為分母。點選照片會顯示元資料，以及以同模態原始七百六十八維正規化向量 cosine 計算的前五個近鄰，並排除自身。另在高維空間以 K-means 分為八群，固定 random_state=42、n_init=20，群組編號不表示嚴重度或真實瑕疵類別。縮圖與近鄰均可用鍵盤按鈕操作，空結果也提供放寬篩選的提示。','analysis':analysis},
'ai':'2026-11-18 使用 OpenAI Codex（GPT-6）讀取老師模板、檢視既有 DINOv2 抽取程式與資料，撰寫資料準備、PCA、K-means、近鄰與比較指標計算程式，以及 D3 互動介面、樣式與 HTML 打包程式。既有 DINOv2／UMAP 成果沿用先前 AI 協作的專題程式，當時模型與完整對話紀錄未在此重新還原，未宣稱為本次重新抽取。AI 也協助撰寫資料及技術說明；第四節第二項採用使用者在對話中提供的三項分析草稿，使用者透過對話中的照片、近鄰與投影截圖進行觀察；Codex 協助核對數據、限縮樣本推論範圍，並依本人要求用 humanizer-zh skill 潤飾文字、刪除重複的制式小標，再填入模板；未另外新增個人分析見解。已完成資料筆數與識別碼檢查，並抽樣二十張以原始向量重新計算近鄰，結果一致。以 Chromium 實測搜尋、篩選、投影與著色切換、框選、縮放、縮圖近鄰、手機排版及老師模板隔離框，均通過，無頁面程式錯誤；細節記於 qa/checks.json 與 QA.md。聲明由本人在對話中明確要求勾選後，才依指示設定。'}
# Include the preprocessing and packaging source as text, so the teacher can inspect the ML steps.
for name in ['build_data.py','embedding_source.py','package.py','metrics.json']:
 p=ROOT/'prep'/name
 if p.exists():state['files'].append({'path':'source/'+name+'.txt','size':p.stat().st_size,'text':p.read_text()})
template=(ROOT.parent/'A4dr_template.html').read_text()
marker='<script id="a4dr-state" type="application/json">null</script>'
assert template.count(marker)==1
payload=json.dumps(state,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
out=ROOT.parent/'A4dr_112306034_潘振軒.html'
out.write_text(template.replace(marker,'<script id="a4dr-state" type="application/json">'+payload+'</script>'))
print(out, f'{out.stat().st_size/1024/1024:.2f} MiB', 'analysis chars',len(analysis))
