import os
import json
import shutil
import requests
import time
from pathlib import Path
import subprocess
import re

# 設定目錄
AES_IMG_DIR = "AES_img"
SPLIT_OUTPUT_DIR = "AES_img_split"
HTR_OUTPUT_DIR = "AES_img_htr"
ERROR_LOG_FILE = "error_log.txt"

# 確保輸出目錄存在
os.makedirs(SPLIT_OUTPUT_DIR, exist_ok=True)
os.makedirs(HTR_OUTPUT_DIR, exist_ok=True)

# Split API 和 HTR API 的端點
SPLIT_API_URL = "http://localhost:5000/transform"
HTR_API_URL = "http://localhost:5001/recognize"

def log_error(file_path, error_message):
    """將錯誤信息記錄到錯誤日誌文件"""
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(ERROR_LOG_FILE, 'a', encoding='utf-8') as f:
        f.write(f"[{timestamp}] File: {file_path}\n")
        f.write(f"Error: {error_message}\n")
        f.write("-" * 50 + "\n")

def format_time(seconds):
    """將秒數格式化為 XX時XX分XX秒"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours:02d}時{minutes:02d}分{secs:02d}秒"

def get_gpu_usage():
    """獲取GPU使用率（僅適用於NVIDIA GPU）"""
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv'], 
                              capture_output=True, text=True, check=True)
        gpu_usage = re.findall(r'(\d+)%', result.stdout)
        return [int(usage) for usage in gpu_usage] if gpu_usage else None
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None

def process_image(image_path, time_records, gpu_records):
    """處理單個圖像：先split，然後HTR，並記錄時間和GPU使用率"""
    start_time = time.time()
    
    # 獲取圖像文件名（不含副檔名）
    img_filename = os.path.basename(image_path)
    img_name_without_ext = os.path.splitext(img_filename)[0]
    
    # 創建對應的輸出目錄結構，保持相對路徑
    relative_path = os.path.relpath(os.path.dirname(image_path), AES_IMG_DIR)
    split_output_subdir = os.path.join(SPLIT_OUTPUT_DIR, relative_path, img_name_without_ext)
    os.makedirs(split_output_subdir, exist_ok=True)
    
    # 記錄Split開始前的GPU使用率
    split_gpu_start = get_gpu_usage()
    
    # 執行Split處理
    split_start = time.time()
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
                    
                    # 記錄Split時間
                    split_time = time.time() - split_start
                    time_records['split'].append(split_time)
                    
                    # 記錄Split結束後的GPU使用率
                    split_gpu_end = get_gpu_usage()
                    gpu_records['split'].append((split_gpu_start, split_gpu_end))
                    
                    return split_output_subdir, relative_path, img_name_without_ext
                else:
                    error_msg = f"Split失敗，錯誤碼: {result['error_code']}"
                    print(error_msg)
                    log_error(image_path, error_msg)
            else:
                error_msg = f"Split API請求失敗: {response.status_code}"
                print(error_msg)
                log_error(image_path, error_msg)
    except Exception as e:
        error_msg = f"處理圖像時發生錯誤: {str(e)}"
        print(error_msg)
        log_error(image_path, error_msg)
    
    time_records['split'].append(0)  # 失敗時記錄0秒
    gpu_records['split'].append((None, None))
    return None, None, None

def process_htr(split_dir, relative_path, img_name, time_records, gpu_records):
    """對Split後的圖像執行HTR處理，並記錄時間和GPU使用率"""
    if not split_dir or not os.path.exists(split_dir):
        error_msg = f"無法進行HTR處理，Split目錄不存在: {split_dir}"
        print(error_msg)
        log_error(split_dir, error_msg)
        time_records['htr'].append(0)
        gpu_records['htr'].append((None, None))
        return
    
    # 創建對應的HTR輸出目錄，保持相對路徑結構
    htr_output_subdir = os.path.join(HTR_OUTPUT_DIR, relative_path)
    os.makedirs(htr_output_subdir, exist_ok=True)
    
    # 檢查split_dir中是否有圖像文件
    image_files = [f for f in os.listdir(split_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    if not image_files:
        print(f"Split目錄中沒有圖像文件: {split_dir}")
        time_records['htr'].append(0)
        gpu_records['htr'].append((None, None))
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
    
    # 記錄HTR開始前的GPU使用率
    htr_gpu_start = get_gpu_usage()
    
    # 執行HTR處理
    htr_start = time.time()
    try:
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
                error_msg = f"HTR失敗，錯誤碼: {result['error_code']}, 錯誤信息: {result.get('message', '無')}"
                print(error_msg)
                log_error(os.path.join(split_dir, f"{img_name}.txt"), error_msg)
        else:
            error_msg = f"HTR API請求失敗: {response.status_code}, 錯誤響應: {response.text}"
            print(error_msg)
            log_error(os.path.join(split_dir, f"{img_name}.txt"), error_msg)
    except Exception as e:
        error_msg = f"HTR處理時發生錯誤: {str(e)}"
        print(error_msg)
        log_error(os.path.join(split_dir, f"{img_name}.txt"), error_msg)
    finally:
        # 記錄HTR時間
        htr_time = time.time() - htr_start
        time_records['htr'].append(htr_time)
        
        # 記錄HTR結束後的GPU使用率
        htr_gpu_end = get_gpu_usage()
        gpu_records['htr'].append((htr_gpu_start, htr_gpu_end))
        
        # 清理臨時目錄
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)

def clean_temp_directories():
    """刪除臨時目錄"""
    temp_htr_dir = "temp_htr"
    if os.path.exists(temp_htr_dir):
        try:
            shutil.rmtree(temp_htr_dir)
        except Exception as e:
            print(f"刪除{temp_htr_dir}時發生錯誤: {e}")
            log_error(temp_htr_dir, f"刪除臨時目錄時發生錯誤: {str(e)}")
    
    htr_output_dir = "HTR_API/output"
    if os.path.exists(htr_output_dir):
        try:
            shutil.rmtree(htr_output_dir)
            os.makedirs(htr_output_dir, exist_ok=True)
        except Exception as e:
            print(f"處理{htr_output_dir}時發生錯誤: {e}")
            log_error(htr_output_dir, f"處理HTR輸出目錄時發生錯誤: {str(e)}")
    
    split_save_dir = "Split_API/save"
    if os.path.exists(split_save_dir):
        try:
            shutil.rmtree(split_save_dir)
            os.makedirs(split_save_dir, exist_ok=True)
        except Exception as e:
            print(f"處理{split_save_dir}時發生錯誤: {e}")
            log_error(split_save_dir, f"處理Split保存目錄時發生錯誤: {str(e)}")
    
    split_server_output_dir = "Split_API/server_output"
    if os.path.exists(split_server_output_dir):
        try:
            shutil.rmtree(split_server_output_dir)
            os.makedirs(split_server_output_dir, exist_ok=True)
        except Exception as e:
            print(f"處理{split_server_output_dir}時發生錯誤: {e}")
            log_error(split_server_output_dir, f"處理Split服務器輸出目錄時發生錯誤: {str(e)}")
    
    split_opt_dir = "Split_API/split_opt"
    if os.path.exists(split_opt_dir):
        try:
            shutil.rmtree(split_opt_dir)
            os.makedirs(split_opt_dir, exist_ok=True)
        except Exception as e:
            print(f"處理{split_opt_dir}時發生錯誤: {e}")
            log_error(split_opt_dir, f"處理Split優化目錄時發生錯誤: {str(e)}")
    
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
    """主函數：遞歸遍歷AES_img目錄並處理所有圖像，記錄時間和GPU使用率"""
    total_start_time = time.time()
    
    # 初始化時間和GPU記錄
    time_records = {'split': [], 'htr': []}
    gpu_records = {'split': [], 'htr': []}
    
    # 檢查AES_img目錄是否存在
    if not os.path.exists(AES_IMG_DIR):
        error_msg = f"錯誤：找不到 {AES_IMG_DIR} 目錄"
        print(error_msg)
        log_error(AES_IMG_DIR, error_msg)
        return
    
    all_images = find_all_images(AES_IMG_DIR)
    
    if not all_images:
        error_msg = f"在 {AES_IMG_DIR} 目錄中沒有找到任何圖片檔案"
        print(error_msg)
        log_error(AES_IMG_DIR, error_msg)
        return


    print(f"{AES_IMG_DIR} 共 {len(all_images)} 張影像 ")
    input("按Enter鍵開始處理...")
    
    # 清空之前的錯誤日誌（如果存在）
    if os.path.exists(ERROR_LOG_FILE):
        os.remove(ERROR_LOG_FILE)

    # 處理每個圖片檔案
    processed_count = 0
    failed_count = 0
    
    for img_path in all_images:
        print(f"\n[{processed_count + failed_count + 1}/{len(all_images)}] 處理圖片: {img_path}")
        
        try:
            # 處理圖像
            split_dir, relative_path, img_name = process_image(img_path, time_records, gpu_records)
            
            # 如果Split成功，執行HTR
            if split_dir and relative_path is not None and img_name:
                process_htr(split_dir, relative_path, img_name, time_records, gpu_records)
                processed_count += 1
                print(f"成功處理: {img_path}")
            else:
                failed_count += 1
                error_msg = f"處理失敗: {img_path}"
                print(error_msg)
                log_error(img_path, error_msg)
            
            # 暫停一下，避免API過載
            time.sleep(1)
            
        except Exception as e:
            failed_count += 1
            error_msg = f"處理時發生錯誤: {str(e)}"
            print(f"處理失敗: {img_path}")
            log_error(img_path, error_msg)
    
    # 計算總時間
    total_time = time.time() - total_start_time
    
    # 計算平均時間
    successful_splits = [t for t in time_records['split'] if t > 0]
    successful_htrs = [t for t in time_records['htr'] if t > 0]
    avg_split_time = sum(successful_splits) / len(successful_splits) if successful_splits else 0
    avg_htr_time = sum(successful_htrs) / len(successful_htrs) if successful_htrs else 0
    
    # 計算GPU使用率統計
    def calculate_gpu_stats(gpu_list):
        valid_gpus = [(start, end) for start, end in gpu_list if start and end]
        if not valid_gpus:
            return "無法獲取GPU使用率（需要NVIDIA GPU和nvidia-smi）"
        start_avg = sum(sum(start) / len(start) for start, _ in valid_gpus) / len(valid_gpus)
        end_avg = sum(sum(end) / len(end) for _, end in valid_gpus) / len(valid_gpus)
        return f"平均開始使用率: {start_avg:.1f}%, 平均結束使用率: {end_avg:.1f}%"
    
    # 顯示處理結果統計
    print(f"\n處理完畢")
    print(f"成功: {processed_count} 個檔案 失敗: {failed_count} 個檔案 總計: {len(all_images)} 個檔案")
    print(f"總花費時間: {format_time(total_time)}")
    print(f"總Split時間: {format_time(sum(successful_splits))}")
    print(f"總HTR時間: {format_time(sum(successful_htrs))}")
    print(f"平均每張Split時間: {format_time(avg_split_time)}")
    print(f"平均每張HTR時間: {format_time(avg_htr_time)}")
    print(f"Split GPU使用率: {calculate_gpu_stats(gpu_records['split'])}")
    print(f"HTR GPU使用率: {calculate_gpu_stats(gpu_records['htr'])}")
    if os.path.exists(ERROR_LOG_FILE):
        print(f"錯誤日誌已保存至: {ERROR_LOG_FILE}")

    # 清除臨時目錄
    clean_temp_directories()

if __name__ == "__main__":
    main()