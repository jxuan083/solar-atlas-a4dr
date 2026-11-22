# Solar Atlas — A4dr

以 DINOv2-small 影像特徵探索 EO／IR 太陽能板照片；含 UMAP／PCA、縮放平移、框選、搜尋、標籤篩選、K-means、縮圖及高維最近鄰。

## 執行

```sh
uv run --with numpy --with pandas --with pillow --with scikit-learn --with pyarrow python prep/build_data.py
python3 prep/package.py
python3 -m http.server 8744 --bind 127.0.0.1
```

開啟 `http://127.0.0.1:8744/site/`。`build_data.py` 可另傳入既有 `eda/embeddings` 目錄；須有 `meta.csv`、`dinov2_small.npy` 與 `atlas.parquet`。`embedding_source.py` 保留既有 DINOv2／UMAP 產生程式供查閱，本次沒有重跑神經網路抽取。

輸出 `../A4dr_112306034_潘振軒.html` 是老師原模板，內含作品與程式。檔案仍需連網載入 D3 CDN。

## 最終文字與聲明

使用者提供的觀察保存在 `本人視覺化分析.txt`，已依本人要求潤飾並填入模板。使用者已明確要求勾選聲明，因此最終版以 `python3 prep/package.py --confirm-declaration` 產生；預設打包仍不自動勾選。AI 使用紀錄如實保留。

課程未釋出獨立的 `A4dr_embedding_dr.md`（2026-11-22 使用者確認），規定以 `A4dr_template.html` 的說明文字為準：繳交物是模板下載的單一 `A4dr_學號_姓名.html`，不另壓 zip；截止日依 Moodle 公告。

個人見解依使用者提供內容，AI 協助校對與文字潤飾。課堂用途授權已由使用者於 2026-11-18 確認；資料及縮圖不加入 git、不公開部署。
