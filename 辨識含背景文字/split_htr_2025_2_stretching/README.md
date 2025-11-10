# 手寫文字辨識與比對系統

這個專案用於處理手寫文字圖像，進行分割(Split)和手寫文字辨識(HTR)，並與真實文本進行比對。

## 系統架構

- **AES_img/**: 原始圖像
- **AES_true/**: 電子文字檔
- **AES_img_split/**: 存放Split處理後的圖像（自動創建）
- **AES_img_htr/**: 存放HTR處理後的文本結果（自動創建）
- **comparison_results/**: 存放比對結果（自動創建）

## 安裝與設置

1. **環境需求**

   - Python 3.9.10 或更高版本

2. **虛擬環境設置**

   ```
   # 創建虛擬環境
   python -m venv htr-env

   # 啟動虛擬環境
   .\htr-env\Scripts\Activate.ps1
   ```

3. **安裝依賴套件**

   ```
   # 基本套件
   pip install requests chardet openpyxl python-Levenshtein
   
   # Split API 所需套件
   pip install flask flask_classful opencv-python numpy pandas pillow scipy scikit-learn
   
   # HTR API 所需套件
   pip install flask torch torchvision opencv-python numpy pillow
   ```
   
## 使用流程

1. **啟動服務**

   使用Python腳本啟動Split API和HTR API服務：

   ```
   python start_services.py
   ```
   - Split API: 運行在 http://localhost:5000
   - HTR API: 運行在 http://localhost:5001

2. **主程式**

   確保服務已啟動後，運行`split_htr.py`處理AES_img目錄中的圖像：

   ```
   python split_htr.py
   ```
   - 遍歷AES_img目錄中的所有圖像
   - 對每個圖像執行Split處理，結果保存到AES_img_split目錄
   - 對Split後的圖像執行HTR處理，結果保存到AES_img_htr目錄
   - 每個原始圖像的HTR結果保存為單獨的文本文件，文件名與原始圖像名稱相同

## Python檔案說明

- **start_services.py**: 啟動Split API和HTR API服務
- **split_htr.py**: 處理AES_img目錄中的所有圖像
- **record_split_htr.py**: 紀載處理AES_img目錄中影像的過程
