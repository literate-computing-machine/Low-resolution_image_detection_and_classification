import os
import re
import cv2
import math
import logging
import numpy as np
import pandas as pd
from PIL import Image
from scipy import signal

# logging.basicConfig(
#     level=logging.DEBUG,
#     format='%(asctime)s [%(levelname)s] %(message)s',
#     datefmt='%Y-%m-%d %H:%M:%S'
# )


class Transformer:
    # --- 1. 修改 __init__ 以支援 numpy 陣列 ---
    def __init__(self, image_source, is_path=True):
        if is_path:
            self.image_name = os.path.basename(image_source)
            self.orig = cv2.imread(image_source)
            if self.orig is None:
                raise ValueError(f"無法讀取影像檔案: {image_source}")
        else: # image_source 是 numpy array
            self.image_name = "intermediate_warped"
            self.orig = image_source.copy()

        self.NEED_REVERSE = False

        if self.orig.shape[0] > self.orig.shape[1]:
            pil_image = Image.fromarray(cv2.cvtColor(self.orig, cv2.COLOR_BGR2RGB))
            pil_image = pil_image.transpose(Image.ROTATE_90)
            self.orig = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
            logging.debug(f"{self.image_name} 需要旋轉 90 度(處理前)")

        # (其餘初始化程式碼不變)
        self.image = self.orig.copy()
        self.tmp_output = self.orig.copy()
        self.height, self.width = self.image.shape[:2]
        self.location_point_min_size = self.width // 150
        self.location_point_max_size = self.width // 30
        self.circle_size = int(self.width * 0.01) if self.width > 0 else 1
        self.gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        clahe_gray = clahe.apply(self.gray)
        self.blurred = cv2.GaussianBlur(clahe_gray, (7, 7), 0)
        median_val = np.median(self.blurred)
        lower = int(max(0, int(0.25 * median_val)))
        upper = int(min(255, int(0.5 * median_val)))
        self.edged = cv2.Canny(self.blurred, lower, upper)
        self.no_match_grid = False

    def is_folder(self, folder_path):
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        return folder_path

    def _opening(self, edged, erode_iterations, dilate_iterations, erode_enchor=(3, 3), dilate_enchor=(3, 3)):
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, erode_enchor)
        erosion = cv2.erode(src=edged, kernel=kernel, iterations=erode_iterations)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, dilate_enchor)
        dilation = cv2.dilate(src=erosion, kernel=kernel, iterations=dilate_iterations)
        return dilation

    def get_h_conv(self, image):
        feature = np.array([
            [0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0],
        ])
        conv_h = signal.convolve2d(image / 255, feature, mode='same')
        conv_h[conv_h < 6] = 0
        conv_h = (conv_h / 6 * 255).astype(np.uint8)
        dilation = cv2.dilate(src=conv_h,
                              kernel=cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)),
                              iterations=1)
        return dilation

    def _order_points(self, pts):
        rect = np.zeros((4, 2), dtype="float32")
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]

        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]
        rect[3] = pts[np.argmax(diff)]
        return rect

    def _reorder_points_custom(self, approx):
        pts = approx.reshape(4, 2).astype("float32")
        rect = self._order_points(pts)
        (tl, tr, br, bl) = rect
        custom_order = np.array([tr, tl, bl, br], dtype="float32")
        custom_approx = custom_order.reshape(4, 1, 2).astype("int32")
        return custom_approx

    def _select_four_corners(self, pts):
        center = np.mean(pts, axis=0)
        quadrants = {'top_left': None, 'top_right': None, 'bottom_left': None, 'bottom_right': None}
        for pt in pts:
            x, y = pt
            if x < center[0] and y < center[1]:
                quadrant = 'top_left'
            elif x >= center[0] and y < center[1]:
                quadrant = 'top_right'
            elif x < center[0] and y >= center[1]:
                quadrant = 'bottom_left'
            else:
                quadrant = 'bottom_right'
            if quadrants[quadrant] is None or np.linalg.norm(pt - center) > np.linalg.norm(quadrants[quadrant] - center):
                quadrants[quadrant] = pt
        if any(value is None for value in quadrants.values()):
            return pts
        return np.array([quadrants['top_right'], quadrants['top_left'], quadrants['bottom_left'], quadrants['bottom_right']], dtype="float32")

    def get_borders(self):
        # 步驟 1: 影像前處理與輪廓尋找 (與原版相同)
        opened = self._opening(self.edged, 1, 2, erode_enchor=(1, 1))
        contours, _ = cv2.findContours(opened, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            logging.warning(f"[{self.image_name}] get_borders: 找不到任何輪廓。")
            return None

        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        image_area = self.image.shape[0] * self.image.shape[1]
        
        selected_approx = None
        A4_RATIO = 297 / 210  # 約 1.414
        TOLERANCE = 0.3  # 長寬比的容忍誤差範圍

        # 開始遍歷所有找到的輪廓
        for contour in contours:
            if cv2.contourArea(contour) < 0.1 * image_area: # 優化：面積太小的直接跳過
                break
            if cv2.contourArea(contour) > 0.95 * image_area:
                continue

            peri = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.05 * peri, True)

            if len(approx) < 4:
                continue

            # --- ★★★ 這裡是本次修改的核心 ★★★ ---
            rotated_rect = cv2.minAreaRect(approx)
            
            # 1. 取得矩形的四個角落點
            box_points = cv2.boxPoints(rotated_rect)

            # 2. 計算相鄰兩邊的長度
            edge1 = np.linalg.norm(box_points[0] - box_points[1])
            edge2 = np.linalg.norm(box_points[1] - box_points[2])

            # 3. 確保 long_side 是長邊, short_side 是短邊
            long_side = max(edge1, edge2)
            short_side = min(edge1, edge2)

            if short_side == 0:
                continue

            # 4. 【形狀檢查】: 檢查長寬比是否接近 A4
            aspect_ratio = long_side / short_side
            if not (A4_RATIO - TOLERANCE <= aspect_ratio <= A4_RATIO + TOLERANCE):
                continue # 形狀不對，跳過

            # 5. 【方向檢查】: 判斷哪條邊更水平，並確認它是否為長邊
            # 取得 edge1 的水平和垂直分量
            delta_x1 = abs(box_points[0][0] - box_points[1][0])
            # 取得 edge2 的水平和垂直分量
            delta_x2 = abs(box_points[1][0] - box_points[2][0])

            # 如果 edge1 在 X 軸投影更長，那它就是 "寬度"
            if delta_x1 > delta_x2:
                width_edge = edge1
                height_edge = edge2
            else: # 否則 edge2 是 "寬度"
                width_edge = edge2
                height_edge = edge1
            
            # 條件：必須是橫向的 (寬度 > 高度)
            if width_edge < height_edge:
                continue # 方向不對，跳過

            # 如果程式能執行到這裡，代表已找到同時滿足「形狀」和「方向」的輪廓
            selected_approx = approx
            logging.info(f"找到符合橫向A4比例的輪廓，面積為 {cv2.contourArea(contour):.0f}，長寬比為 {aspect_ratio:.2f}")
            break # 成功找到，跳出迴圈
        # --- ★★★ 修改結束 ★★★ ---

        if selected_approx is None:
            logging.warning(f"[{self.image_name}] get_borders: 找不到符合橫向A4長寬比的四邊形輪廓。")
            return None

        # 後續處理 (與原版相同)
        pts = selected_approx.reshape(-1, 2).astype("float32")
        if len(pts) > 4:
            pts = self._select_four_corners(pts)
            pts = pts.reshape(4, 1, 2).astype("int32")
        else:
            pts = self._reorder_points_custom(selected_approx)

        pts_arr = pts.reshape(4, 2)
        right_top, left_top, left_bottom, right_bottom = pts_arr[0], pts_arr[1], pts_arr[2], pts_arr[3]

        scale = 1.025
        center = pts_arr.mean(axis=0)
        def enlarge(pt):
            return (int(center[0] + (pt[0] - center[0]) * scale), int(center[1] + (pt[1] - center[1]) * scale))

        return {'right_top': enlarge(right_top), 'right_bottom': enlarge(right_bottom), 'left_top': enlarge(left_top), 'left_bottom': enlarge(left_bottom)}

    def get_grid(self, proc_image, border_coords):
        if border_coords is not None and all(border_coords[k] is not None for k in
                                             ['right_top', 'right_bottom', 'left_top', 'left_bottom']):

            rt = border_coords['right_top']
            rb = border_coords['right_bottom']
            lt = border_coords['left_top']
            lb = border_coords['left_bottom']

            roi_left = int(min(lt[0], lb[0]))
            roi_right = int(max(rt[0], rb[0]))
            roi_top = int(min(rt[1], lt[1]))
            roi_bottom = int(max(rb[1], lb[1]))

            roi_center_x = (roi_left + roi_right) // 2
            roi_center_y = (roi_top + roi_bottom) // 2
            self.center_x = roi_center_x
        else:
            roi_top = int(self.height * 0.05)
            roi_bottom = int(self.height * 0.95)
            self.center_x = self.width // 2

        window_height = int(self.height * 0.005)
        window_width = int(self.width * 0.02)
        self.window_height = window_height
        self.window_width = window_width

        window_area = window_height * window_width
        threshold_ratio = 0.1

        start_points = []
        section = []
        for y in range(roi_top, roi_bottom, window_height // 2):
            cur_window = proc_image[y: y + window_height,
                         self.center_x - window_width // 2: self.center_x + window_width // 2]
            point_cnt = np.count_nonzero(cur_window)
            if point_cnt > int(window_area * threshold_ratio):
                top_left = (self.center_x - window_width // 2, y)
                top_right = (self.center_x + window_width // 2, y)
                bottom_left = (self.center_x - window_width // 2, y + window_height)
                bottom_right = (self.center_x + window_width // 2, y + window_height)
                pts = np.array([top_left, top_right, bottom_right, bottom_left])
                section.append({
                    'area': point_cnt,
                    'window': cur_window,
                    'pts': pts,
                    'top_y': y,
                    'bottom_y': y + window_height,
                    'center': (self.center_x, y + window_height // 2)
                })
            elif section:
                max_area_window = max(section, key=lambda x: x['area'])
                pts = max_area_window['pts'].reshape((-1, 1, 2))
                cv2.polylines(self.tmp_output, [pts], True, (0, 0, 255), 1)
                start_points.append(max_area_window)
                section = []

        h_results = []
        for start_point in start_points:
            last_point_center = start_point['center']
            left = []
            for x in range(start_point['center'][0] - window_width, window_width, -window_width):
                sub_section = []
                for y in range(last_point_center[1] - window_height, last_point_center[1] + window_height, 1):
                    cur_window = proc_image[y: y + window_height, x - window_width // 2: x + window_width // 2]
                    point_cnt = np.count_nonzero(cur_window)
                    if point_cnt > int(window_area * threshold_ratio):
                        top_left = (x - window_width // 2, y)
                        top_right = (x + window_width // 2, y)
                        bottom_left = (x - window_width // 2, y + window_height)
                        bottom_right = (x + window_width // 2, y + window_height)
                        pts = np.array([top_left, top_right, bottom_right, bottom_left])
                        sub_section.append({
                            'area': point_cnt,
                            'window': cur_window,
                            'pts': pts,
                            'top_y': y,
                            'bottom_y': y + window_height,
                            'center': (x, y + window_height // 2)
                        })
                if sub_section:
                    max_area_window = max(sub_section, key=lambda x: x['area'])
                    last_point_center = max_area_window['center']
                    left.append(max_area_window)
                else:
                    break

            last_point_center = start_point['center']
            right = []
            for x in range(start_point['center'][0] + window_width, self.width - window_width, window_width):
                sub_section = []
                for y in range(last_point_center[1] - window_height, last_point_center[1] + window_height, 1):
                    cur_window = proc_image[y: y + window_height,
                                 x - window_width // 2: x + window_width // 2]
                    point_cnt = np.count_nonzero(cur_window)
                    if point_cnt > int(window_area * threshold_ratio):
                        top_left = (x - window_width // 2, y)
                        top_right = (x + window_width // 2, y)
                        bottom_left = (x - window_width // 2, y + window_height)
                        bottom_right = (x + window_width // 2, y + window_height)
                        pts = np.array([top_left, top_right, bottom_right, bottom_left])
                        sub_section.append({
                            'area': point_cnt,
                            'window': cur_window,
                            'pts': pts,
                            'top_y': y,
                            'bottom_y': y + window_height,
                            'center': (x, y + window_height // 2)
                        })
                if sub_section:
                    max_area_window = max(sub_section, key=lambda x: x['area'])
                    last_point_center = max_area_window['center']
                    right.append(max_area_window)
                else:
                    break

            cnt = len(left) + len(right)
            if cnt >= 20 and cnt <= 46 and (cnt == 0 or abs(len(left) - len(right)) / cnt <= 0.3):
                h_results.append({
                    'left_cnt': len(left),
                    'right_cnt': len(right),
                    'cnt': cnt,
                    'left': left,
                    'right': right,
                    'center_point': start_point,
                })

        h_results = sorted(h_results, key=lambda x: x['cnt'])
        if not h_results:
            self.no_match_grid = True
            return {
                'right_top': None,
                'right_bottom': None,
                'left_top': None,
                'left_bottom': None
            }

        s_index = 0
        for i in range(len(h_results) // 2, 0, -1):
            if h_results[i]['cnt'] - h_results[i - 1]['cnt'] >= 3:
                s_index = i
                break
        e_index = len(h_results)
        for i in range(len(h_results) // 2, len(h_results) - 1):
            if h_results[i + 1]['cnt'] - h_results[i]['cnt'] >= 3:
                e_index = i + 1
                break

        h_results = sorted(h_results[s_index: e_index],
                           key=lambda x: x['center_point']['center'][1])

        s_index = 0
        for i in range(len(h_results) // 2, 0, -1):
            if abs(h_results[i]['cnt'] - h_results[i - 1]['cnt']) >= 4:
                s_index = i
                break
        e_index = len(h_results)
        for i in range(len(h_results) // 2, len(h_results) - 1):
            if abs(h_results[i + 1]['cnt'] - h_results[i]['cnt']) >= 4:
                e_index = i + 1
                break

        h_results = h_results[s_index: e_index]
        
        # 繪製搜尋過程中的所有候選框 (紅色)
        for r in h_results:
            all_points = r['left'] + r['right'] + [r['center_point']]
            for p in all_points:
                pts = p['pts'].reshape((-1, 1, 2))
                cv2.polylines(self.tmp_output, [pts], True, (0, 0, 255), 1)

        grid_right_top = h_results[0]['right'][-1]['center']
        grid_right_bottom = h_results[-1]['right'][-1]['center']
        grid_left_top = h_results[0]['left'][-1]['center']
        grid_left_bottom = h_results[-1]['left'][-1]['center']

        grid_points = np.array([grid_left_top, grid_right_top, grid_right_bottom, grid_left_bottom], dtype="float32")

        # --- ★★★ 7. 新增：對 get_grid 的結果進行形狀與方向的健全性檢查 ★★★ ---
        A4_RATIO = 1.414
        TOLERANCE = 0.4 # 放寬容忍度以適應網格本身的微小變形
        
        rect = cv2.minAreaRect(grid_points)
        (dim1, dim2) = rect[1] # 取得兩個邊長

        # 自己定義：長邊為寬，短邊為高
        rect_w = max(dim1, dim2)
        rect_h = min(dim1, dim2)

        if rect_h == 0: # 避免除以零的錯誤
            logging.warning(f"[{self.image_name}] get_grid: 偵測到的網格高度為0，判定失敗。")
            self.no_match_grid = True
            return None

        # 【形狀檢查】: 長寬比是否接近 A4
        aspect_ratio = rect_w / rect_h
        if not (A4_RATIO - TOLERANCE <= aspect_ratio <= A4_RATIO + TOLERANCE):
            logging.warning(f"[{self.image_name}] get_grid: 偵測到的網格長寬比 ({aspect_ratio:.2f}) 不符，判定失敗。")
            self.no_match_grid = True
            return None
        
        logging.info(f"[{self.image_name}] get_grid: 偵測到的網格通過形狀驗證 (長寬比: {aspect_ratio:.2f})。")
        # --- ★★★ 新增結束 ★★★ ---

        # --- ★★★ 新增：繪製最終偵測到的網格以供預覽 ★★★ ---
        # 畫出四個角落點 (青色圓點)
        cv2.circle(self.tmp_output, grid_right_top, self.circle_size, (255, 255, 0), -1)
        cv2.circle(self.tmp_output, grid_right_bottom, self.circle_size, (255, 255, 0), -1)
        cv2.circle(self.tmp_output, grid_left_top, self.circle_size, (255, 255, 0), -1)
        cv2.circle(self.tmp_output, grid_left_bottom, self.circle_size, (255, 255, 0), -1)

        # 畫出連接線 (黃色粗線)
        cv2.line(self.tmp_output, grid_left_top, grid_right_top, (0, 255, 255), 3)
        cv2.line(self.tmp_output, grid_left_bottom, grid_right_bottom, (0, 255, 255), 3)
        cv2.line(self.tmp_output, grid_left_top, grid_left_bottom, (0, 255, 255), 3)
        cv2.line(self.tmp_output, grid_right_top, grid_right_bottom, (0, 255, 255), 3)
        # --- 新增結束 ---

        self.no_match_grid = False
        return {
            'right_top': grid_right_top,
            'right_bottom': grid_right_bottom,
            'left_top': grid_left_top,
            'left_bottom': grid_left_bottom
        }

    def get_location_points(self):
        bi_filter = cv2.bilateralFilter(self.gray, 0, 125, 5)
        filter_edged = cv2.Canny(bi_filter, 0, 30)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        closed = cv2.morphologyEx(filter_edged, cv2.MORPH_CLOSE, kernel)
        opened = self._opening(closed, 1, 2, erode_enchor=(1, 1))

        def get_possible_checkpoints(image, opened_section, x_offset=0, color=(0, 255, 0)):
            checkpoints = []
            contours, _ = cv2.findContours(opened_section, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cont in contours:
                if 1 < cv2.contourArea(cont) < (self.location_point_max_size ** 2):
                    x, y, w, h = cv2.boundingRect(cont)
                    if self.location_point_min_size < w < self.location_point_max_size and self.location_point_min_size < h < self.location_point_max_size:
                        cv2.drawContours(image, [cont], -1, color, 5)
                        cont[:, 0, 0] += x_offset
                        checkpoints.append(cont)
            return checkpoints

        left_checkpoints = get_possible_checkpoints(self.image[:, :self.width // 2], opened[:, :self.width // 2])
        right_checkpoints = get_possible_checkpoints(self.image[:, self.width // 2:], opened[:, self.width // 2:], x_offset=self.width // 2)
        return {'left': left_checkpoints, 'right': right_checkpoints}

    def _cal_distance(self, a, b):
        x_diff = (a[0] - b[0]) / self.width
        y_diff = (a[1] - b[1]) / self.height
        return ((x_diff ** 2) + (y_diff ** 2)) * 1000

    def _get_center(self, a, b):
        x_diff = (a[0] - b[0]) // 2
        y_diff = (a[1] - b[1]) // 2
        return (b[0] + x_diff, b[1] + y_diff)

    def get_result(self, location_points, base_points):
        # 內部的 locate_corner 函式維持不變
        def locate_corner(point, contour):
            if point and contour is not None:
                x, y, w, h = cv2.boundingRect(contour)
                if w == 0 or h == 0: return None
                
                cropped_image = self.orig[y:y + h, x:x + w]
                gray_cropped = cv2.cvtColor(cropped_image, cv2.COLOR_BGR2GRAY)
                binary_image = cv2.adaptiveThreshold(gray_cropped, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
                kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
                opened_image = cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, kernel)
                
                h_bin, w_bin = opened_image.shape
                margin_y, margin_x = int(h_bin * 0.2), int(w_bin * 0.2)
                
                cropped_binary = opened_image[margin_y:h_bin - margin_y, margin_x:w_bin - margin_x]
                if cropped_binary.size == 0: return None
                
                black_pixels = cropped_binary.size - cv2.countNonZero(cropped_binary)
                return black_pixels / cropped_binary.size # 返回黑色素比例
            return None

        # --- ★★★ 這裡是本次修改的核心 ★★★ ---
        # 新的翻轉判斷邏輯
        def check_need_reverse(lt_ratio, lb_ratio, rt_ratio, rb_ratio):
            """
            判斷是否需要翻轉。
            規則：如果右上角(RT)的黑色素比例是四個角中最低的，則需要翻轉。
            """
            # 將 None 視為一個極大值(1.0)，因為黑色素比例介於 0 和 1 之間
            ratios = {
                "LT": lt_ratio if lt_ratio is not None else 1.0,
                "LB": lb_ratio if lb_ratio is not None else 1.0,
                "RT": rt_ratio if rt_ratio is not None else 1.0,
                "RB": rb_ratio if rb_ratio is not None else 1.0,
            }

            # 如果所有角落都無法計算比例，則不翻轉
            if all(r == 1.0 for r in ratios.values()):
                logging.warning("所有角落錨點都無法計算黑色素比例，無法判斷是否翻轉。")
                return False

            # 找出四個角落中的最低比例
            min_ratio_value = min(ratios.values())

            # 比較右上角的比例是否為最低值 (考慮到浮點數精度問題)
            is_rt_min = abs(ratios["RT"] - min_ratio_value) < 1e-9

            if is_rt_min:
                logging.info(f"翻轉判斷：右上角(RT)黑色素比例 {ratios['RT']:.3f} 是最小值，判定需要翻轉 180 度。")
                return True
            else:
                # 找出哪個角落是最小值以供參考
                min_corner = min(ratios, key=ratios.get)
                logging.info(f"翻轉判斷：右上角(RT)黑色素比例 {ratios['RT']:.3f} 不是最小值 (最小值在 {min_corner}，為 {min_ratio_value:.3f})，不需翻轉。")
                return False
        # --- ★★★ 修改結束 ★★★ ---

        # 內部的 get_fix_point 函式維持不變
        def get_fix_point(checkpoints, base_point, location):
            min_dist, best_point, best_contour = float('inf'), None, None
            if base_point is None: return None, None
            cv2.circle(self.tmp_output, tuple(map(int, base_point)), 20, (0, 0, 255), -1)

            for cont in checkpoints:
                m = cv2.moments(cont)
                if m["m00"] == 0: continue
                cx, cy = int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"])
                d = self._cal_distance([cx, cy], base_point)
                
                conditions = {
                    'left_top': cx < base_point[0] and cy < base_point[1],
                    'left_bottom': cx < base_point[0] and cy > base_point[1],
                    'right_top': cx > base_point[0] and cy < base_point[1],
                    'right_bottom': cx > base_point[0] and cy > base_point[1]
                }
                if d < min_dist and conditions.get(location, False):
                    min_dist, best_point, best_contour = d, [cx, cy], cont
            if best_point:
                cv2.circle(self.tmp_output, tuple(best_point), self.circle_size, (0, 255, 255), -1)
            return best_point, best_contour

        # 主流程
        if base_points is None: return None
        
        points_contours = {
            'left_top': get_fix_point(location_points.get('left', []), base_points.get('left_top'), 'left_top'),
            'left_bottom': get_fix_point(location_points.get('left', []), base_points.get('left_bottom'), 'left_bottom'),
            'right_top': get_fix_point(location_points.get('right', []), base_points.get('right_top'), 'right_top'),
            'right_bottom': get_fix_point(location_points.get('right', []), base_points.get('right_bottom'), 'right_bottom')
        }
        
        # 取得四個角的黑色素比例
        LT = locate_corner(*points_contours['left_top'])
        LB = locate_corner(*points_contours['left_bottom'])
        RT = locate_corner(*points_contours['right_top'])
        RB = locate_corner(*points_contours['right_bottom'])

        # 使用新的邏輯來設定 self.NEED_REVERSE
        self.NEED_REVERSE = check_need_reverse(LT, LB, RT, RB)
        
        final_points = {k: v[0] for k, v in points_contours.items() if v[0] is not None}
        return final_points


    def transform(self, points):
        WIDTH, HEIGHT, MARGIN = 2000, 1380, 0
        dst_pts = np.array([[MARGIN, MARGIN], [MARGIN, HEIGHT + MARGIN], [WIDTH + MARGIN, HEIGHT + MARGIN], [WIDTH + MARGIN, MARGIN]], dtype=np.float32)
        
        if not all(points.get(key) for key in ['left_top', 'left_bottom', 'right_bottom', 'right_top']):
            missing = [key for key in ['left_top', 'left_bottom', 'right_bottom', 'right_top'] if not points.get(key)]
            raise ValueError(f"缺少以下關鍵點: {missing}")

        src_pts = np.array([points['left_top'], points['left_bottom'], points['right_bottom'], points['right_top']], dtype=np.float32)
        h, _ = cv2.findHomography(src_pts, dst_pts)
        # 返回校正後的圖片 numpy 陣列
        return cv2.warpPerspective(self.orig, h, (WIDTH + MARGIN * 2, HEIGHT + MARGIN * 2))
    
    def run_grid_main_process(self):
        """
        執行從 get_grid 到最終校正的流程。
        成功則返回校正後的圖片，失敗則返回 None。
        """
        try:
            h_conv = self.get_h_conv(self.edged)
            
            grid = self.get_grid(h_conv, None)

            if self.no_match_grid or grid is None:
                logging.warning(f"[{self.image_name}] 網格偵測(get_grid)失敗。")
                return None

            location_points = self.get_location_points()
            
            result = self.get_result(location_points, grid)

            if not result or not all(result.values()):
                logging.warning(f"[{self.image_name}] 網格錨點匹配(get_result)失敗。")
                return None
            
            final_image = self.transform(result)

            if self.NEED_REVERSE:
                final_image = cv2.rotate(final_image, cv2.ROTATE_180)
            
            return final_image
        except Exception as e:
            logging.error(f"[{self.image_name}] 在執行 run_grid_main_process 時發生錯誤: {e}", exc_info=False)
            return None

    def run(self, output_path, filename):
        """
        執行完整的多路徑降級校正策略，並將結果儲存到指定路徑。
        此函式保持了舊版的輸入參數和回傳值，以確保相容性。

        Args:
            output_path (str): 儲存結果的資料夾路徑。
            filename (str): 儲存結果的檔名 (不含副檔名)。

        Returns:
            bool or int: 
                - True: 處理並儲存成功。
                - 1: 所有校正路徑均失敗，無法處理。
                - 2: 儲存檔案時發生錯誤。
        """
        # 這個變數將持有最終處理好的圖片 (Numpy 陣列)
        final_result_image = None

        # --- 開始執行多路徑校正策略 ---

        # 嘗試路徑 A/B：優先使用高精度的「邊界優先」策略
        border_points = self.get_borders()
        if border_points:
            logging.info(f"[{self.image_name}] Path A: 偵測到邊界，嘗試基於邊界進行第一次校正...")
            try:
                # 步驟 A-1: 進行基於邊界的粗校正
                warped_by_border = self.transform(border_points)
                
                # 步驟 A-2: 在粗校正後的影像上，進行更精準的網格偵測
                logging.info(f"[{self.image_name}] Path A: 在校正後的影像上，嘗試進行網格偵測...")
                transformer_A = Transformer(warped_by_border, is_path=False)
                final_image_A = transformer_A.run_grid_main_process()

                if final_image_A is not None:
                    logging.info(f"[{self.image_name}] Path A: 網格偵測成功！此為最高精度結果。")
                    final_result_image = final_image_A
                else:
                    # 路徑 B: 如果在粗校正圖上網格偵測失敗，則降級
                    logging.warning(f"[{self.image_name}] Path A: 網格偵測失敗。降級至 Path B...")
                    logging.info(f"[{self.image_name}] Path B: 直接在原始影像上，嘗試進行網格偵測...")
                    final_image_B = self.run_grid_main_process()

                    if final_image_B is not None:
                        logging.info(f"[{self.image_name}] Path B: 原始影像網格偵測成功！")
                        final_result_image = final_image_B
                    else:
                        logging.warning(f"[{self.image_name}] Path B: 原始影像網格偵測也失敗。使用第一次邊界校正的結果作為最終輸出。")
                        final_result_image = warped_by_border
            
            except ValueError as e:
                logging.error(f"[{self.image_name}] 在 Path A/B 處理期間發生轉換錯誤: {e}")
                # 即使發生錯誤，也將 final_result_image 設為 None，以觸發後續的路徑 C
                final_result_image = None
    
        # 路徑 C: 如果沒有找到邊界，或路徑A/B徹底失敗，則直接在原始影像上進行網格偵測
        if final_result_image is None:
            logging.warning(f"[{self.image_name}] Path C: 未偵測到邊界或前序路徑失敗，直接在原始影像上嘗試網格偵測...")
            final_image_C = self.run_grid_main_process()
            if final_image_C is not None:
                logging.info(f"[{self.image_name}] Path C: 原始影像網格偵測成功！")
                final_result_image = final_image_C

        # --- 最終結果處理與儲存 ---
        if final_result_image is not None:
            try:
                # 確保輸出目錄存在
                os.makedirs(output_path, exist_ok=True)
                # 組合完整的輸出路徑並儲存檔案
                full_output_path = os.path.join(output_path, f'{filename}.jpg')
                cv2.imwrite(full_output_path, final_result_image)
                logging.info(f"[{self.image_name}] 轉換成功，已儲存至 {full_output_path}")
                return True # 回傳 True 代表成功
            except Exception as e:
                logging.error(f"[{self.image_name}] 儲存檔案時發生錯誤: {e}")
                return 2 # 回傳 2 代表儲存失敗
    
        else:
            logging.error(f"[{self.image_name}] 所有校正路徑 (A, B, C) 均失敗，無法處理此影像。")
            return 1 # 回傳 1 代表處理失敗