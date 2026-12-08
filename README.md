# Titanic Survival Prediction

使用 Seaborn 內建 Titanic 資料集、Pandas、Scikit-learn 與 Streamlit 建立的生存預測展示專案。

## 專案功能
- 載入並清理 Seaborn Titanic 資料集
- 使用 Pipeline 處理數值欄位缺失值、類別欄位缺失值與 One-Hot Encoding
- 使用 Random Forest 訓練分類模型
- 顯示性別、艙等、年齡層的生存率圖表
- 讓使用者輸入乘客資訊並查看預測結果與存活機率

## 專案檔案
- `app.py`：Streamlit 主程式
- `requirements.txt`：部署所需套件

## 本機執行

建議使用 Python 3.10–3.12。

```bash
python -m venv .venv
```

Windows PowerShell：
```powershell
.venv\Scripts\Activate.ps1
```

macOS / Linux：
```bash
source .venv/bin/activate
```

安裝套件並啟動：
```bash
pip install -r requirements.txt
streamlit run app.py
```

第一次執行 `sns.load_dataset("titanic")` 時，需要網路連線下載 Seaborn 資料集。

## 部署到 Streamlit Community Cloud
1. 將 `app.py`、`requirements.txt` 與本 README 上傳到 GitHub repository。
2. 登入 Streamlit Community Cloud。
3. 選擇 **Create app**，連結 GitHub repository。
4. Main file path 填入 `app.py`。
5. 按下 Deploy。

## 注意事項
此專案是教學用途。資料清理時保留模型需要的欄位，數值與類別缺失值由 Pipeline 在訓練／預測流程中補值。測試集準確率僅代表固定隨機切分下的評估結果，不應視為模型在所有資料上的保證表現。
