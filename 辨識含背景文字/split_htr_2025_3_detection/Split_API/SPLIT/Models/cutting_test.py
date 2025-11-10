import logging
import os
import shutil
import cv2
import numpy as np
from . import paper_img  # 保留 grid_splitter.py 的 import
import math  # <--- 新增
from collections import defaultdict  # <--- 新增
# (移除了 itertools, scipy, sklearn)


class GridSplitPaper():
    """
    切割器 (已修改為使用 '內容導向' 演算法)
    
    Attributes: (部分來自 grid_splitter.py)
        crop                   預先裁剪圖檔((y1, y2), (x1, x2))
        skipLine               [已棄用] (格線導向演算法使用)
        skipBopomofo           [已棄用] (格線導向演算法使用)
    """
    crop = None
    skipLine = [] # (保留屬性但演算法未使用)
    skipBopomofo = True # (保留屬性但演算法未使用)
    
    # (演算法相關的屬性 Canny, minPointRatioH 等已被移除)
    
    _ext = None
    outputpath = None
    filename = None

    def __init__(self, HLine, VLine, girdWidth1, girdWidth2, girdHeight):
        """
        初始化切割器 (與原始程式相容)
        """
        self.HLine = HLine
        self.VLine = VLine
        self.girdWidth1 = girdWidth1
        self.girdWidth2 = girdWidth2
        self.girdHeight = girdHeight

    # --- 保留 grid_splitter.py 的輔助函式 ---
    
    def _writefile(self, image, filename):
        newpath = self.outputpath + "/_" + self.filename + filename + self._ext
        if not os.path.exists(os.path.dirname(newpath)):
            os.makedirs(os.path.dirname(newpath))
        logging.debug("writefile to %s", newpath)
        cv2.imwrite(newpath, image)

    def _writedir(self, image, outputpath, filename):
        try:
            if image is None:
                logging.error("Image is None. Cannot write to file.")
                return 5  # 寫入檔案錯誤
            if not os.path.exists(outputpath):
                os.makedirs(outputpath)
            newpath = os.path.join(outputpath, filename + self._ext)
            logging.debug("writefile to %s", newpath)
            cv2.imwrite(newpath, image)
            return True
        except cv2.error as e:
            logging.error("OpenCV error occurred: %s", e)
            return 5  # 寫入檔案錯誤
            
    # --- (移除了 _line, _intersection, _tryremoveH/V, insert_dot 等函式) ---
    
    # --- 新增：來自 '原始程式' 的演算法函式 (已移除 show_image) ---

    def get_paper_background_color(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        foreground_mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                                cv2.THRESH_BINARY_INV, 15, 4)
        kernel = np.ones((3,3), np.uint8)
        foreground_mask = cv2.dilate(foreground_mask, kernel, iterations=2)
        background_mask = cv2.bitwise_not(foreground_mask)
        mean_color_float = cv2.mean(img, mask=background_mask)
        paper_color = (int(mean_color_float[0]), int(mean_color_float[1]), int(mean_color_float[2]))
        logging.info(f"偵測到稿紙背景顏色約為: BGR {paper_color}")
        return paper_color

    def detect_grid_masks(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                          cv2.THRESH_BINARY_INV, 11, 2)
        h_kernel_size = int(self.girdWidth2 * 1.2)
        if h_kernel_size % 2 == 0: h_kernel_size += 1
        v_kernel_size = int(self.girdHeight * 0.5)
        if v_kernel_size % 2 == 0: v_kernel_size += 1
        logging.info(f"動態核心尺寸: 水平={h_kernel_size}, 垂直={v_kernel_size}")
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (h_kernel_size, 1))
        detect_horizontal = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, horizontal_kernel, iterations=2)
        vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_kernel_size))
        detect_vertical = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, vertical_kernel, iterations=2)
        # 2b. 過濾垂直線
        v_contours, _ = cv2.findContours(detect_vertical, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detect_vertical = np.zeros(thresh.shape, dtype=np.uint8)
        # 設定最小長度閾值，例如頁面高度的 1/17
        min_v_length = img.shape[0] // 17
        
        v_lines_found = 0
        for cnt in v_contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if h >= min_v_length:
                cv2.drawContours(detect_vertical, [cnt], -1, 255, -1)
                v_lines_found += 1
        logging.info("成功產生水平與垂直線遮罩。")
        return detect_horizontal, detect_vertical
    
    def remove_grid_using_masks(self, img, horizontal_mask, vertical_mask, paper_color):
        clean_img = img.copy()
        kernel = np.ones((3,3), np.uint8)
        dilated_horizontal_mask = cv2.dilate(horizontal_mask, kernel, iterations=1)
        dilated_vertical_mask = cv2.dilate(vertical_mask, kernel, iterations=1)
        combined_mask = dilated_horizontal_mask + dilated_vertical_mask
        coords_to_remove = np.where(combined_mask > 0)
        clean_img[coords_to_remove] = paper_color
        logging.info("已使用偵測到的背景色覆蓋格線。")
        return clean_img
    
    def multi_scale_retinex(self, img, sigma_list=[15, 80, 250]):
        img_log = np.log10(img.astype(float) + 1.0)
        retinex = np.zeros_like(img_log)
        for sigma in sigma_list:
            img_blur = cv2.GaussianBlur(img, (0, 0), sigma)
            img_blur_log = np.log10(img_blur.astype(float) + 1.0)
            retinex += img_log - img_blur_log
        retinex = retinex / len(sigma_list)
        retinex_uint8 = cv2.normalize(retinex, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        return retinex_uint8

    def detect_and_group_characters(self, clean_img, distance_threshold):
        gray = cv2.cvtColor(clean_img, cv2.COLOR_BGR2GRAY)
        logging.info("執行 Retinex 光照均衡...")
        enhanced_gray = self.multi_scale_retinex(gray)
        _, binary_img = cv2.threshold(enhanced_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_img, 8, cv2.CV_32S)
        min_area = 10
        components = []
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] >= min_area:
                components.append([stats[i], centroids[i], i])
        if not components:
            logging.info("未偵測到任何文字部件。")
            return []
        visited = [False] * len(components)
        final_boxes = []
        for i in range(len(components)):
            if visited[i]:
                continue
            current_group_indices = [i]
            visited[i] = True
            queue = [i]
            while queue:
                current_index = queue.pop(0)
                for j in range(len(components)):
                    if not visited[j]:
                        dist = math.sqrt(
                            (components[current_index][1][0] - components[j][1][0])**2 +
                            (components[current_index][1][1] - components[j][1][1])**2
                        )
                        if dist < distance_threshold:
                            visited[j] = True
                            current_group_indices.append(j)
                            queue.append(j)
            if not current_group_indices:
                continue
            x_min, y_min, _, _ = components[current_group_indices[0]][0][:4]
            x_max = x_min + components[current_group_indices[0]][0][2]
            y_max = y_min + components[current_group_indices[0]][0][3]
            for index in current_group_indices[1:]:
                x, y, w, h = components[index][0][:4]
                x_min = min(x_min, x)
                y_min = min(y_min, y)
                x_max = max(x_max, x + w)
                y_max = max(y_max, y + h)
            merged_box = (x_min, y_min, x_max - x_min, y_max - y_min)
            final_boxes.append(merged_box)
        logging.info(f"偵測到 {len(components)} 個部件, 合併為 {len(final_boxes)} 個完整文字框。")
        return final_boxes
    
    def merge_overlapping_boxes(self, boxes, overlap_threshold=0.3):
        if len(boxes) < 2:
            return boxes
        while True:
            merged_in_this_pass = False
            i = 0
            while i < len(boxes):
                j = i + 1
                while j < len(boxes):
                    box1 = boxes[i]
                    box2 = boxes[j]
                    x1, y1, w1, h1 = box1
                    x2, y2, w2, h2 = box2
                    x_inter = max(x1, x2)
                    y_inter = max(y1, y2)
                    x_max_inter = min(x1 + w1, x2 + w2)
                    y_max_inter = min(y1 + h1, y2 + h2)
                    inter_w = max(0, x_max_inter - x_inter)
                    inter_h = max(0, y_max_inter - y_inter)
                    intersection_area = inter_w * inter_h
                    if intersection_area > 0:
                        area1 = w1 * h1
                        area2 = w2 * h2
                        if (intersection_area / area1) >= overlap_threshold or \
                           (intersection_area / area2) >= overlap_threshold:
                            new_x = min(x1, x2)
                            new_y = min(y1, y2)
                            new_x_max = max(x1 + w1, x2 + w2)
                            new_y_max = max(y1 + h1, y2 + h2)
                            merged_box = (new_x, new_y, new_x_max - new_x, new_y_max - new_y)
                            boxes[i] = merged_box
                            del boxes[j]
                            merged_in_this_pass = True
                            break
                    j += 1
                if merged_in_this_pass:
                    break
                i += 1
            if not merged_in_this_pass:
                break
        logging.info(f"經過重疊率合併後，最終文字框數量為: {len(boxes)}")
        return boxes
    
    def add_padding_to_box(self, box, padding, img_width, img_height):
        x, y, w, h = box
        new_x = max(0, x - padding)
        new_y = max(0, y - padding)
        new_x_max = min(img_width, x + w + padding)
        new_y_max = min(img_height, y + h + padding)
        new_w = new_x_max - new_x
        new_h = new_y_max - new_y
        return (new_x, new_y, new_w, new_h)

    def _is_solid_arrow(self, char_img, min_fill_ratio=0.3, max_fill_ratio=0.7):
        """
        [修改] 檢查一張圖片是否為實心箭頭 (↑ 或 ↓)。
        (修改 Y 軸檢查，移除 '死區')
        
        :param char_img: BGR 格式的文字框截圖。
        :return: True (是箭頭) 或 False (不是箭頭)。
        """
        if char_img is None or char_img.size == 0:
            return False

        try:
            # 1. 影像前處理
            gray = cv2.cvtColor(char_img, cv2.COLOR_BGR2GRAY)
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            
            # 2. 尋找最大輪廓
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                return False
            
            largest_contour = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest_contour)

            if area < 20: 
                return False

            # 3. 取得邊界框
            x, y, w, h = cv2.boundingRect(largest_contour)
            if w == 0 or h == 0:
                return False

            # 4. 檢查 1: 縱橫比
            aspect_ratio = h / w
            if aspect_ratio < 1.1: 
                logging.debug(f"  └─ 箭頭檢查失敗：縱橫比太低 {aspect_ratio:.2f}。")
                return False

            # 5. 檢查 2: 填充率
            fill_ratio = area / (w * h)
            if not (min_fill_ratio <= fill_ratio <= max_fill_ratio):
                logging.debug(f"  └─ 箭頭檢查失敗：填充率 {fill_ratio:.2f} 不在 {min_fill_ratio}-{max_fill_ratio} 範圍內。")
                return False

            # 6. 檢查 3: 質量中心
            M = cv2.moments(largest_contour)
            if M['m00'] == 0:
                return False
            
            cX_box = (M['m10'] / M['m00']) - x
            cY_box = (M['m01'] / M['m00']) - y

            # 檢查 X 質量中心是否在水平中間 (40%-60% 區間)
            x_center_check = (0.4 * w) <= cX_box <= (0.6 * w)
            
            # 【★★★ 關鍵修改 ★★★】
            # 檢查 Y 質量中心是否偏離 '幾何中心' (50%)
            # (Y 座標 0 在頂部, h 在底部)
            
            # 檢查是否偏上 (Y 座標在 50% 以上的位置)
            y_check_top = cY_box < (0.50 * h)
            # 檢查是否偏下 (Y 座標在 50% 以下的位置)
            y_check_bottom = cY_box > (0.50 * h)
            
            # Y check: 只要「偏上」或「偏下」任一成立即可
            y_center_check = y_check_top or y_check_bottom
            
            if x_center_check and y_center_check:
                direction = "偏上 (↑)" if y_check_top else "偏下 (↓)"
                logging.info(f"  └─ 箭頭檢查通過：高縱橫比、中等填充率、質量中心 {direction}。")
                return True
            else:
                logging.debug(f"  └─ 箭頭檢查失敗：質量中心位置錯誤 (X check: {x_center_check}, Y check: {y_center_check})。")
                return False

        except Exception as e:
            logging.warning(f"  └─ 箭頭偵測時發生錯誤: {e}", exc_info=False)
            return False
        
    def _get_local_background_color(self, img, fallback_color):
        """
        [新增] 計算單張小圖片 (char_img) 的平均背景顏色。
        
        :param img: BGR 格式的小圖片 (例如 char_img)。
        :param fallback_color: 如果計算失敗時使用的預設顏色。
        :return: (B, G, R) tuple or fallback_color。
        """
        # 確保圖片有效且至少有 5x5 像素 (太小難以分析)
        if img is None or img.shape[0] < 5 or img.shape[1] < 5:
            logging.debug("  └─ 計算局部背景色失敗：圖片太小。")
            return fallback_color

        try:
            # 1. 轉灰階
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # 2. 建立前景遮罩 (文字為白色)
            # 使用較小的 block size 和 C value 可能對小圖片更合適
            foreground_mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                                    cv2.THRESH_BINARY_INV, 11, 4)
            
            # 3. 稍微膨脹前景遮罩
            kernel = np.ones((3,3), np.uint8)
            foreground_mask = cv2.dilate(foreground_mask, kernel, iterations=1)
            
            # 4. 取得背景遮罩 (背景為白色)
            background_mask = cv2.bitwise_not(foreground_mask)

            # 5. 計算背景區域的平均顏色
            # 檢查背景遮罩是否有足夠的白色像素 (至少 10 個)
            if cv2.countNonZero(background_mask) < 10:
                 logging.debug("  └─ 計算局部背景色失敗：背景區域太小。")
                 return fallback_color
                 
            mean_color_float = cv2.mean(img, mask=background_mask)
            
            # 轉換為整數元組
            local_color = (int(mean_color_float[0]), int(mean_color_float[1]), int(mean_color_float[2]))
            logging.debug(f"  └─ 計算得到局部背景色: BGR {local_color}")
            return local_color

        except Exception as e:
            # 捕捉影像處理過程中的任何錯誤
            logging.warning(f"  └─ 計算局部背景色時發生錯誤: {e}", exc_info=False)
            return fallback_color
    
    def split(self, inputpath, outputpath, rowoffset=0, crop=None):
        """
        將作文紙按 '內容' 切割成每個字一個檔案 (使用 '原始程式' 演算法)

        Parameters:
            str inputpath: 輸入檔案路徑
            str outputpath: 輸出資料夾路徑
            int rowoffset: 輸出檔案編號偏移
            ((int, int), (int, int)) crop: 預先裁剪圖檔((y1, y2), (x1, x2))
        Return 
            str full_path: 成功時回傳輸出子資料夾的絕對路徑
            int error_code: 失敗時回傳錯誤代碼 (3, 4, 5, 6)
        """
        logging.info("running %s", inputpath)
        self.outputpath = outputpath # (為 _writefile 保留)
        self.filename = os.path.splitext(os.path.basename(inputpath))[0]
        self._ext = os.path.splitext(inputpath)[1]

        logging.debug("reading image")
        img = cv2.imread(inputpath, cv2.IMREAD_UNCHANGED)
        if img is None:
            logging.error("inputpath error: %s", inputpath)
            return 3  # 輸入路徑錯誤
        
        logging.debug("read success")

        # --- 演算法開始 (合併自 '原始程式' 的 process_file) ---
        
        # 處理 'crop' 參數 (來自 grid_splitter.py 的 splitimg)
        if crop is None and self.crop is not None:
            crop = self.crop
        if crop:
            try:
                img = img[crop[0][0]:crop[0][1], crop[1][0]:crop[1][1]]
            except Exception as e:
                logging.error(f"Crop failed: {e}")
                shutil.rmtree(outputpath) # 失敗時刪除 outputpath
                return 4 # 切割錯誤 (視為)

        if img.size == 0:
            logging.error("Image is empty after crop.")
            shutil.rmtree(outputpath) # 失敗時刪除 outputpath
            return 4 # 切割錯誤
            
        img_height, img_width, _ = img.shape

        # 步驟 0: 動態取得稿紙背景顏色
        paper_color = self.get_paper_background_color(img)

        # 步驟 1: 偵測線條遮罩
        horizontal_mask, vertical_mask = self.detect_grid_masks(img)
        
        # 步驟 2: 使用遮罩和背景色消除格線
        clean_img = self.remove_grid_using_masks(img, horizontal_mask, vertical_mask, paper_color)
        
        # 步驟 3: 使用自訂方法偵測文字框
        distance_threshold = self.girdWidth2 * 1.3
        merged_by_distance_boxes = self.detect_and_group_characters(clean_img, distance_threshold)
    
        # 步驟 3b: 為所有合併後的框加上 Padding
        padding = 5
        logging.info(f"為所有文字框加上 {padding} 像素的 Padding。")
        padded_boxes = [self.add_padding_to_box(box, padding, img_width, img_height) for box in merged_by_distance_boxes]

        # 步驟 3c: 第二階段合併 - 基於重疊率
        fully_merged_boxes = self.merge_overlapping_boxes(padded_boxes)

        # 步驟 3d: 依據 'vertical_mask' 進行稿紙規則排序
        logging.info(f"正在根據 'vertical_mask' (右到左, 上到下) 對 {len(fully_merged_boxes)} 個文字框進行排序...")
        v_projection = np.sum(vertical_mask, axis=0)
        v_centers = []
        is_line = False
        start_pos = 0
        for i, val in enumerate(v_projection):
            if val > 0 and not is_line:
                is_line = True
                start_pos = i
            elif val == 0 and is_line:
                is_line = False
                center_pos = start_pos + (i - start_pos) / 2
                v_centers.append(center_pos)

        columns = defaultdict(list)
        for box in fully_merged_boxes:
            x, y, w, h = box
            center_x = x + w / 2
            col_idx = 0
            if v_centers:
                for i in range(len(v_centers) - 1, 0, -1):
                    if center_x > v_centers[i-1] and center_x <= v_centers[i]:
                        col_idx = len(v_centers) - i
                        break
            if col_idx == 0:
                continue

            columns[col_idx].append(box)

        sorted_boxes = []
        sorted_cols = sorted(columns.keys())
        for col_idx in sorted_cols:
            col_boxes = columns[col_idx]
            col_boxes.sort(key=lambda b: b[1])
            sorted_boxes.extend(col_boxes)
        logging.info(f"排序完成，總共 {len(sorted_boxes)} 個文字框。")

        # ▼▼▼▼▼ ★★★ 新增：檢查並移除實心向下箭頭 ★★★ ▼▼▼▼▼
        if sorted_boxes:
            # 1. 取得第一個框的影像
            x_first, y_first, w_first, h_first = sorted_boxes[0]
            first_char_img = clean_img[y_first:y_first+h_first, x_first:x_first+w_first]
            
            # 2. 呼叫偵測函式 (即我們剛才新增的 _is_solid_arrow)
            if self._is_solid_arrow(first_char_img):
                logging.info(f"偵測到第一個文字框 (索引 0) 為實心向下箭頭，已將其刪除。")
                # 3. 刪除第一個元素
                del sorted_boxes[0]
                
                # (可選) 調整 rowoffset，如果您希望後續檔名從 0000.png 開始
                # rowoffset += 1 
            else:
                logging.info("第一個文字框不是箭頭，保留。")
        # ▲▲▲▲▲ ★★★ 新增區塊結束 ★★★ ▲▲▲▲▲

        # 步驟 4: 寫入檔案...
        logging.debug("Write to file")
        problem_count = 0
        
        self._ext = ".png"

        # --- 演算法結束 ---

        # 步驟 4: 寫入檔案 (邏輯來自 '原始程式' 和 'grid_splitter.py')
        logging.debug("Write to file")
        problem_count = 0

        # (設定 _ext 為 .png，因為我們切割的是 BGR 圖片)
        self._ext = ".png"
        
        for i, (x, y, w, h) in enumerate(sorted_boxes):
            char_img = clean_img[y:y+h, x:x+w]
            
            if char_img.size == 0:
                logging.warning(f"  └─ 索引 {i} 的文字框為空，跳過。")
                problem_count += 1
                continue

            # --- 新增區塊：尺寸調整和白邊填充 (目標尺寸 71x71) ---
            target_size = 71

            # 獲取切割圖片的當前尺寸
            original_h, original_w = char_img.shape[:2]

            local_paper_color = self._get_local_background_color(char_img, paper_color)

            # 情況 1: 圖片剛好是 71x71
            if original_w == target_size and original_h == target_size:
                 final_char_img = char_img
                 logging.debug(f"  └─ 索引 {i}: 文字框已為 {target_size}x{target_size}。")
            
            # 情況 2: 圖片需要處理 (填充 或 縮放+填充)
            else:
                # 決定要貼上的圖片 (image_to_paste) 及其尺寸 (paste_w, paste_h)
                
                # 情況 2a: 原始尺寸都 <= 71 (只需填充，不縮放)
                if original_w <= target_size and original_h <= target_size:
                    image_to_paste = char_img
                    paste_w = original_w
                    paste_h = original_h
                    logging.debug(f"  └─ 索引 {i}: 文字框 {original_w}x{original_h} <= {target_size}x{target_size}，僅填充。")

                # 情況 2b: 至少有一邊 > 71 (需要縮放 + 填充)
                else:
                    # 1. 計算縮放比例
                    if original_w > original_h:
                        scale = target_size / original_w
                    else:
                        scale = target_size / original_h
                    
                    # 2. 計算新尺寸 (確保 >= 1)
                    new_w = max(1, int(original_w * scale))
                    new_h = max(1, int(original_h * scale))

                    # 3. 縮放
                    if scale > 1.0: # 放大
                        interpolation = cv2.INTER_CUBIC
                    else: # 縮小
                        interpolation = cv2.INTER_AREA
                    scaled_img = cv2.resize(char_img, (new_w, new_h), interpolation=interpolation)
                    
                    image_to_paste = scaled_img
                    paste_w = new_w
                    paste_h = new_h
                    logging.debug(f"  └─ 索引 {i}: 文字框從 {original_w}x{original_h} 縮放為 {new_w}x{new_h} 並填充。")

                # --- 無論是 情況 2a 還是 2b，都執行以下填充步驟 ---
                
                # 創建畫布 (使用 local_paper_color)
                final_char_img = np.full((target_size, target_size, 3), local_paper_color, dtype=np.uint8)

                # 計算置中座標
                x_offset = (target_size - paste_w) // 2
                y_offset = (target_size - paste_h) // 2
                
                # 貼上圖片 (可能是原圖 char_img 或縮放後的 scaled_img)
                final_char_img[y_offset : y_offset + paste_h, x_offset : x_offset + paste_w] = image_to_paste

            # --- 新增區塊結束 ---
            
            # 檔名使用索引，並加入 rowoffset
            fileid = f"{i + rowoffset:04d}"
            
            # 使用 _writedir 儲存到 'outputpath'
            res = self._writedir(final_char_img, outputpath, fileid)
            if res is not True:
                logging.error(f"Failed to write image {fileid}")
                shutil.rmtree(outputpath) # 寫入失敗時刪除 outputpath
                return 5 # 寫入檔案錯誤
        
        # 檢查 (來自 grid_splitter.py，但使用我們的變數)
        if problem_count > 10:
            logging.error(f"{inputpath} split resulted in too many empty/invalid images.")
            shutil.rmtree(outputpath) # 失敗時刪除 outputpath
            return 6 # 問題影像過多錯誤
        
        logging.debug("write file done")
        
        # 步驟 5: 後處理 (來自 grid_splitter.py)
        if os.path.exists(outputpath):
            paper_img.images_post_processing(outputpath, 250, 0, self.HLine - 1)
            logging.info("images processing done")
        else:
            logging.error("no images processing")

        # 步驟 6: 回傳路徑 (來自 grid_input.py)
        current_directory = os.getcwd()
        full_path = os.path.join(current_directory, outputpath)
        full_path = os.path.normpath(full_path)
        return full_path