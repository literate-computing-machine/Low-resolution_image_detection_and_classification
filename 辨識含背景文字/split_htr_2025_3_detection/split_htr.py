import os
import json
import shutil
import requests
import time
from pathlib import Path

# 設定目錄
AES_IMG_DIR = "AES_img"
SPLIT_OUTPUT_DIR = "AES_img_split"
HTR_OUTPUT_DIR = "AES_img_htr"

# 確保輸出目錄存在
os.makedirs(SPLIT_OUTPUT_DIR, exist_ok=True)
os.makedirs(HTR_OUTPUT_DIR, exist_ok=True)

# Split API 和 HTR API 的端點
SPLIT_API_URL = "http://localhost:5000/transform"
HTR_API_URL = "http://localhost:5001/recognize"

def process_image(image_path):
    """處理單個圖像：先split，然後HTR"""
    
    # 獲取圖像文件名（不含副檔名）
    img_filename = os.path.basename(image_path)
    img_name_without_ext = os.path.splitext(img_filename)[0]
    
    # 創建對應的輸出目錄結構，保持相對路徑
    relative_path = os.path.relpath(os.path.dirname(image_path), AES_IMG_DIR)
    split_output_subdir = os.path.join(SPLIT_OUTPUT_DIR, relative_path, img_name_without_ext)
    os.makedirs(split_output_subdir, exist_ok=True)
    
    # 執行Split處理
    try:
        with open(image_path, 'rb') as img_file:
            files = {'image': (img_filename, img_file, 'image/jpeg')}
            response = requests.post(SPLIT_API_URL, files=files)
            
            if response.status_code == 200:
                result = response.json()
                if result["error_code"] == 0:
                    print(f"Split成功: {image_path}")
                    split_result_path = result["path"]
                    
                    # 複製Split結果到我們的輸出目錄
                    if split_result_path and os.path.exists(split_result_path):
                        for split_file in os.listdir(split_result_path):
                            src_file = os.path.join(split_result_path, split_file)
                            dst_file = os.path.join(split_output_subdir, split_file)
                            shutil.copy2(src_file, dst_file)
                    
                    # 準備HTR處理
                    return split_output_subdir, relative_path, img_name_without_ext
                else:
                    print(f"Split失敗，錯誤碼: {result['error_code']}")
            else:
                print(f"Split API請求失敗: {response.status_code}")
    except Exception as e:
        print(f"處理圖像時發生錯誤: {e}")
    
    return None, None, None

def process_htr(split_dir, relative_path, img_name):
    """對Split後的圖像執行HTR處理"""
    if not split_dir or not os.path.exists(split_dir):
        print(f"無法進行HTR處理，Split目錄不存在: {split_dir}")
        return
    
    # 創建對應的HTR輸出目錄，保持相對路徑結構
    htr_output_subdir = os.path.join(HTR_OUTPUT_DIR, relative_path)
    os.makedirs(htr_output_subdir, exist_ok=True)
    
    # 檢查split_dir中是否有圖像文件
    image_files = [f for f in os.listdir(split_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    if not image_files:
        print(f"Split目錄中沒有圖像文件: {split_dir}")
        return
    
    
    # 創建臨時目錄，使用安全的路徑名稱
    safe_path = relative_path.replace(os.sep, '_').replace('/', '_').replace('\\', '_')
    temp_dir = os.path.join("temp_htr", f"{safe_path}_{img_name}")
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)
    os.makedirs(temp_dir, exist_ok=True)
    
    # 複製所有圖像到臨時目錄
    for img_file in image_files:
        src_file = os.path.join(split_dir, img_file)
        dst_file = os.path.join(temp_dir, img_file)
        shutil.copy2(src_file, dst_file)
    
    try:
        # 使用絕對路徑
        abs_temp_dir = os.path.abspath(temp_dir)
        data = {"folder_path": abs_temp_dir}
        response = requests.post(HTR_API_URL, json=data)
        
        if response.status_code == 200:
            result = response.json()
            if result["error_code"] == 0:
                 # 保存HTR結果
                result_text = result["predictions"]
                result_file = os.path.join(htr_output_subdir, f"{img_name}.txt")
                with open(result_file, 'w', encoding='utf-8') as f:
                    f.write(result_text)
                
                print(f"HTR成功，結果已保存到: {result_file}")
            else:
                print(f"HTR失敗，錯誤碼: {result['error_code']}, 錯誤信息: {result.get('message', '無')}")
        else:
            print(f"HTR API請求失敗: {response.status_code}")
            print(f"錯誤響應: {response.text}")
    except Exception as e:
        print(f"HTR處理時發生錯誤: {e}")
    finally:
        # 清理臨時目錄
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)

def clean_temp_directories():
    """刪除臨時目錄"""
    # 刪除temp_htr目錄
    temp_htr_dir = "temp_htr"
    if os.path.exists(temp_htr_dir):
        try:
            shutil.rmtree(temp_htr_dir)
        except Exception as e:
            print(f"刪除{temp_htr_dir}時發生錯誤: {e}")
    
    # 刪除HTR_API/output目錄
    htr_output_dir = "HTR_API/output"
    if os.path.exists(htr_output_dir):
        try:
            shutil.rmtree(htr_output_dir)
            os.makedirs(htr_output_dir, exist_ok=True)
        except Exception as e:
            print(f"處理{htr_output_dir}時發生錯誤: {e}")
    
    # 刪除Split_API/save目錄
    split_save_dir = "Split_API/save"
    if os.path.exists(split_save_dir):
        try:
            shutil.rmtree(split_save_dir)
            os.makedirs(split_save_dir, exist_ok=True)
        except Exception as e:
            print(f"處理{split_save_dir}時發生錯誤: {e}")
    
    # 刪除Split_API/server_output目錄
    split_server_output_dir = "Split_API/server_output"
    if os.path.exists(split_server_output_dir):
        try:
            shutil.rmtree(split_server_output_dir)
            os.makedirs(split_server_output_dir, exist_ok=True)
        except Exception as e:
            print(f"處理{split_server_output_dir}時發生錯誤: {e}")
    
    # 刪除Split_API/split_opt目錄
    split_opt_dir = "Split_API/split_opt"
    if os.path.exists(split_opt_dir):
        try:
            shutil.rmtree(split_opt_dir)
            os.makedirs(split_opt_dir, exist_ok=True)
        except Exception as e:
            print(f"處理{split_opt_dir}時發生錯誤: {e}")
    
    print("臨時目錄刪除完成")

def find_all_images(directory):
    """遞歸查找目錄下的所有圖片檔案"""
    image_files = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff')):
                image_files.append(os.path.join(root, file))
    return image_files

def main():
    """主函數：遞歸遍歷AES_img目錄並處理所有圖像"""
    
    # 檢查AES_img目錄是否存在
    if not os.path.exists(AES_IMG_DIR):
        print(f"錯誤：找不到 {AES_IMG_DIR} 目錄")
        return
    
    all_images = find_all_images(AES_IMG_DIR)
    
    if not all_images:
        print(f"在 {AES_IMG_DIR} 目錄中沒有找到任何圖片檔案")
        return

    print(f"{AES_IMG_DIR} 共 {len(all_images)} 張影像 ")
    input("按Enter鍵開始處理...")
    
    # 處理每個圖片檔案
    processed_count = 0
    failed_count = 0
    
    for img_path in all_images:
        print(f"\n[{processed_count + failed_count + 1}/{len(all_images)}] 處理圖片: {img_path}")
        
        try:
            # 處理圖像
            split_dir, relative_path, img_name = process_image(img_path)
            
            # 如果Split成功，執行HTR
            if split_dir and relative_path is not None and img_name:
                process_htr(split_dir, relative_path, img_name)
                processed_count += 1
                print(f"成功處理: {img_path}")
            else:
                failed_count += 1
                print(f"處理失敗: {img_path}")
            
            # 暫停一下，避免API過載
            time.sleep(1)
            
        except Exception as e:
            failed_count += 1
            print(f"處理時發生錯誤: {img_path}")
            print(f"錯誤詳情: {e}")
    
    # 顯示處理結果統計
    print(f"\n處理完畢")
    print(f"成功: {processed_count} 個檔案 失敗: {failed_count} 個檔案 總計: {len(all_images)} 個檔案")
    # 清除臨時目錄
    clean_temp_directories()

if __name__ == "__main__":
    main()
