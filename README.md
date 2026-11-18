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

## 本人完成項目

1. 實際操作作品後，自行撰寫至少 100 個中文字的視覺化分析；可直接在模板「回到編輯」的 4.2 填入，或寫入本目錄的 `本人視覺化分析.txt` 後重新打包。
2. 確認理解各段程式、資料授權與 AI 紀錄後，自行勾選聲明，再按「下載繳交 HTML」。
3. Moodle 另有正式規定 `A4dr_embedding_dr.md` 與截止日期，本機目前未取得，需核對。

不以 AI 代寫本人見解，不代勾聲明。課堂用途授權已由使用者於 2026-11-18 確認；資料及縮圖不加入 git、不公開部署。
