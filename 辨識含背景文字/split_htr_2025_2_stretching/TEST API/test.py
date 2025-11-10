import os
import uuid
from SplitController import Split

if __name__ == "__main__":
    # === 這段是你要新增的功能 ===
    input_folder = r"D:\Thesis\test data\papper\close"      # 資料夾路徑 (放你要處理的圖)
    output_root = "./test output"         # 輸出根目錄
    temp_output = "./temp output"     # 暫存資料夾

    if not os.path.exists(temp_output):
        os.makedirs(temp_output)

    # 批次讀取資料夾裡所有影像
    for filename in os.listdir(input_folder):
        if filename.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
            file_path = os.path.join(input_folder, filename)

            # 建立唯一ID
            import uuid
            image_id = str(uuid.uuid4())

            # 呼叫 Split
            splitter = Split(file_path)

            try:
                transformed = splitter.transforming(temp_output, image_id)
                if transformed is not True:
                    print(f"[X] {filename} transforming 失敗")
                    continue

                # 成功才輸出
                output_path = os.path.join(output_root, os.path.splitext(filename)[0])
                if not os.path.exists(output_path):
                    os.makedirs(output_path)

                server_file = os.path.join(temp_output, f"{image_id}.jpg")
                split_result = splitter.splitting(server_file, output_path)

                if isinstance(split_result, str):
                    print(f"[O] {filename} => {split_result}")
                else:
                    print(f"[!] {filename} splitting 失敗, error={split_result}")

            except Exception as e:
                print(f"[Error] {filename}: {e}")
