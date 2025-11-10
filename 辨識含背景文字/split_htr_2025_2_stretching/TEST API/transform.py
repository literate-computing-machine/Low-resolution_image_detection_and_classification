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
    def __init__(self, input_image):
        self.NEED_REVERSE = False
        self.image_name = os.path.basename(input_image)

        self.orig = cv2.imread(input_image)
        if self.orig is None:
            raise ValueError(f"無法讀取影像檔案: {input_image}")

        if self.orig.shape[0] > self.orig.shape[1]:
            pil_image = Image.fromarray(cv2.cvtColor(self.orig, cv2.COLOR_BGR2RGB))
            pil_image = pil_image.transpose(Image.ROTATE_90)
            self.orig = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
            logging.debug(f"{self.image_name} 需要旋轉 90 度(處理前)")

        self.image = self.orig.copy()
        self.check_point_output = self.orig.copy()
        self.border_output = self.orig.copy()
        self.transform_output = self.orig.copy()
        self.tmp_output = self.orig.copy()
        self.height = self.image.shape[0]
        self.width = self.image.shape[1]
        self.location_point_min_size = self.width // 150
        self.location_point_max_size = self.width // 30
        self.circle_size = int(self.width * 0.01)
        self.gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        clahe_gray = clahe.apply(self.gray)
        self.blurred = cv2.GaussianBlur(clahe_gray, (7, 7), 0)
        median_val = np.median(self.blurred)
        lower = int(max(0, int(0.25 * median_val)))
        upper = int(min(255, int(0.5 * median_val)))
        self.orig_edged = cv2.Canny(self.blurred, lower, upper)
        self.edged = self.orig_edged.copy()
        self.center_y = self.height // 2
        self.center_x = self.width // 2

        self.no_match_grid = False
        self.no_match_border = False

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
        # 右上(tr) → 左上(tl) → 左下(bl) → 右下(br)
        custom_order = np.array([tr, tl, bl, br], dtype="float32")
        custom_approx = custom_order.reshape(4, 1, 2).astype("int32")
        return custom_approx

    def _select_four_corners(self, pts):
        center = np.mean(pts, axis=0)
        quadrants = {
            'top_left': None,
            'top_right': None,
            'bottom_left': None,
            'bottom_right': None
        }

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

            if quadrants[quadrant] is None or np.linalg.norm(pt - center) > np.linalg.norm(
                    quadrants[quadrant] - center):
                quadrants[quadrant] = pt

        if any(value is None for value in quadrants.values()):
            return pts

        selected = np.array([
            quadrants['top_right'],
            quadrants['top_left'],
            quadrants['bottom_left'],
            quadrants['bottom_right']
        ], dtype="float32")
        return selected

    def get_borders(self):
        opened = self._opening(self.edged, 1, 2, erode_enchor=(1, 1))
        contours, _ = cv2.findContours(opened, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) == 0:
            print("找不到輪廓")
            return None

        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        image_area = self.image.shape[0] * self.image.shape[1]
        selected_contour = None
        for contour in contours:
            if cv2.contourArea(contour) < 0.95 * image_area:
                selected_contour = contour
                break
        if selected_contour is None:
            selected_contour = contours[0]

        peri = cv2.arcLength(selected_contour, True)
        approx = cv2.approxPolyDP(selected_contour, 0.05 * peri, True)
        if len(approx) < 4:
            return None

        pts = approx.reshape(-1, 2).astype("float32")
        if len(pts) > 4:
            pts = self._select_four_corners(pts)
            pts = pts.reshape(4, 1, 2).astype("int32")
        else:
            pts = self._reorder_points_custom(approx)

        pts_arr = pts.reshape(4, 2)

        right_top = pts_arr[0]
        left_top = pts_arr[1]
        left_bottom = pts_arr[2]
        right_bottom = pts_arr[3]

        scale = 1.025
        center = pts_arr.mean(axis=0)

        def enlarge(pt):
            return (int(center[0] + (pt[0] - center[0]) * scale),
                    int(center[1] + (pt[1] - center[1]) * scale))

        right_top = enlarge(right_top)
        right_bottom = enlarge(right_bottom)
        left_top = enlarge(left_top)
        left_bottom = enlarge(left_bottom)

        return {
            'right_top': right_top,
            'right_bottom': right_bottom,
            'left_top': left_top,
            'left_bottom': left_bottom
        }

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

        for r in h_results:
            for p in r['left']:
                pts = p['pts'].reshape((-1, 1, 2))
                cv2.polylines(self.tmp_output, [pts], True, (0, 0, 255), 1)
            for p in r['right']:
                pts = p['pts'].reshape((-1, 1, 2))
                cv2.polylines(self.tmp_output, [pts], True, (0, 0, 255), 1)
            pts = r['center_point']['pts'].reshape((-1, 1, 2))
            cv2.polylines(self.tmp_output, [pts], True, (0, 0, 255), 1)

        grid_right_top = h_results[0]['right'][-1]['center']
        grid_right_bottom = h_results[-1]['right'][-1]['center']
        grid_left_top = h_results[0]['left'][-1]['center']
        grid_left_bottom = h_results[-1]['left'][-1]['center']
        # cv2.circle(self.tmp_output, grid_right_top, self.circle_size, (255, 255, 0), -1)
        # cv2.circle(self.tmp_output, grid_right_bottom, self.circle_size, (255, 255, 0), -1)
        # cv2.circle(self.tmp_output, grid_left_top, self.circle_size, (255, 255, 0), -1)
        # cv2.circle(self.tmp_output, grid_left_bottom, self.circle_size, (255, 255, 0), -1)
        self.no_match_grid = False

        # grid_vis_path = os.path.join(self.is_folder(f"./{folder}/{file}/debug/grid"), f"grid_{self.image_name}")
        # cv2.imwrite(grid_vis_path, self.tmp_output)

        return {
            'right_top': grid_right_top,
            'right_bottom': grid_right_bottom,
            'left_top': grid_left_top,
            'left_bottom': grid_left_bottom
        }

    def get_location_points(self, output_path):
        bi_filter = cv2.bilateralFilter(self.gray, 0, 125, 5)
        filter_edged = cv2.Canny(bi_filter, 0, 30)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        closed = cv2.morphologyEx(filter_edged, cv2.MORPH_CLOSE, kernel)

        self.opened = self._opening(closed, 1, 2, erode_enchor=(1, 1))

        def get_possible_checkpoints(image, opened, x_offset=0, color=(0, 255, 0)):
            checkpoints = []
            contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cont in contours:
                area = cv2.contourArea(cont)
                if 1 < area < (self.location_point_max_size ** 2):
                    arc_len = cv2.arcLength(cont, True)
                    approx = cv2.approxPolyDP(cont, 0.05 * arc_len, True)
                    if len(approx) >= 1:
                        x_list = [p[0][0] for p in approx]
                        y_list = [p[0][1] for p in approx]
                        if (self.location_point_min_size < (max(x_list) - min(x_list)) < self.location_point_max_size and
                                self.location_point_min_size < (max(y_list) - min(y_list)) < self.location_point_max_size):
                            cv2.drawContours(image, [cont], -1, color, 5)
                            cont[:, 0, 0] += x_offset
                            checkpoints.append(cont)
            return checkpoints

        left_checkpoints = get_possible_checkpoints(self.image[:, :self.width // 2],
                                                    self.opened[:, :self.width // 2])
        right_checkpoints = get_possible_checkpoints(self.image[:, self.width // 2:],
                                                     self.opened[:, self.width // 2:], x_offset=self.width // 2)

        # pos_point_vis_path = os.path.join(self.is_folder(f"./{folder}/{file}/debug/possible_point"),
        #                                   f"possible_point_{self.image_name}")
        # cv2.imwrite(pos_point_vis_path, self.image)
        return {
            'left': left_checkpoints,
            'right': right_checkpoints
        }

    def _cal_distance(self, a, b):
        x_diff = (a[0] - b[0]) / self.width
        y_diff = (a[1] - b[1]) / self.height
        return ((x_diff ** 2) + (y_diff ** 2)) * 1000

    def _get_center(self, a, b):
        x_diff = (a[0] - b[0]) // 2
        y_diff = (a[1] - b[1]) // 2
        return (b[0] + x_diff, b[1] + y_diff)

    def get_result(self, output_path, location_points, base_points):
        def locate_corner(self, point, contour, corner_name):
            if point is not None and contour is not None:
                x, y, w, h = cv2.boundingRect(contour)
                cropped_image = self.orig[y:y + h, x:x + w]
                # 自適應
                binary_image = cv2.adaptiveThreshold(cv2.cvtColor(cropped_image, cv2.COLOR_BGR2GRAY), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
                kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
                binary_image = cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, kernel)
                closing_save_path = os.path.join(
                    self.is_folder(f"./debug/corner/{self.image_name}/"),
                    f"{corner_name}_{self.image_name}")
                cv2.imwrite(closing_save_path, binary_image)

                h_bin, w_bin = binary_image.shape
                margin_y = int(h_bin * 0.2)
                margin_x = int(w_bin * 0.2)

                cropped_binary = binary_image[margin_y:h_bin - margin_y, margin_x:w_bin - margin_x]
                if cropped_binary.size == 0:
                    return None
                total_pixels = cropped_binary.shape[0] * cropped_binary.shape[1]
                if total_pixels == 0:
                    return None
                black_pixels = total_pixels - cv2.countNonZero(cropped_binary)
                black_ratio = black_pixels / total_pixels
                return black_ratio
            return None

        def check_need_reverse(LT, LB, RT, RB):
            left_top_ratio = LT if LT is not None else 1.0
            left_bottom_ratio = LB if LB is not None else 1.0
            right_top_ratio = RT if RT is not None else 1.0
            right_bottom_ratio = RB if RB is not None else 1.0
            
            # 判斷條件：在左上、左下、右下三個角落中，左下角應該是最小的
            min_of_three = min(left_top_ratio, left_bottom_ratio, right_bottom_ratio)
            condition2 = min_of_three != left_bottom_ratio
            
            # 如果任一條件成立，則需要旋轉
            return condition2

        def get_fix_point(checkpoints, base_point, location):
            tmp = 1e10
            point = None
            contour = None

            cv2.circle(self.tmp_output, tuple(base_point), 20, (0, 0, 255), -1)
            for cont in checkpoints:
                m = cv2.moments(cont)
                cx = int(m["m10"] / m["m00"])
                cy = int(m["m01"] / m["m00"])
                d = self._cal_distance([cx, cy], base_point)
                if location == 'left_top' and d < tmp and cx < base_point[0] and cy < base_point[1]:
                    tmp = d
                    point = [cx, cy]
                    contour = cont
                elif location == 'left_bottom' and d < tmp and cx < base_point[0] and cy > base_point[1]:
                    tmp = d
                    point = [cx, cy]
                    contour = cont
                elif location == 'right_top' and d < tmp and cx > base_point[0] and cy < base_point[1]:
                    tmp = d
                    point = [cx, cy]
                    contour = cont
                elif location == 'right_bottom' and d < tmp and cx > base_point[0] and cy > base_point[1]:
                    tmp = d
                    point = [cx, cy]
                    contour = cont
            return point, contour

        point_left_top, contour_left_top = get_fix_point(
            location_points['left'], base_points['left_top'], 'left_top')
        point_left_bottom, contour_left_bottom = get_fix_point(
            location_points['left'], base_points['left_bottom'], 'left_bottom')
        point_right_top, contour_right_top = get_fix_point(
            location_points['right'], base_points['right_top'], 'right_top')
        point_right_bottom, contour_right_bottom = get_fix_point(
            location_points['right'], base_points['right_bottom'], 'right_bottom')

        # if point_left_top is not None:
        #     cv2.circle(self.tmp_output, tuple(point_left_top),
        #                self.circle_size, (1, 227, 254), -1)
        # if point_left_bottom is not None:
        #     cv2.circle(self.tmp_output, tuple(point_left_bottom),
        #                self.circle_size, (1, 227, 254), -1)
        # if point_right_top is not None:
        #     cv2.circle(self.tmp_output, tuple(point_right_top),
        #                self.circle_size, (1, 227, 254), -1)
        # if point_right_bottom is not None:
        #     cv2.circle(self.tmp_output, tuple(point_right_bottom),
        #                self.circle_size, (1, 227, 254), -1)

        LT = locate_corner(self, point_left_top, contour_left_top, "left_top")
        LB = locate_corner(self, point_left_bottom, contour_left_bottom, "left_bottom")
        RT = locate_corner(self, point_right_top, contour_right_top, "right_top")
        RB = locate_corner(self, point_right_bottom, contour_right_bottom, "right_bottom")

        self.NEED_REVERSE = check_need_reverse(LT, LB, RT, RB)

        # result_vis_path = os.path.join(self.is_folder(f"./{folder}/{file}/debug/result"),
        #                                f"result_{self.image_name}")
        # cv2.imwrite(result_vis_path, self.tmp_output)

        return {
            'right_top': point_right_top,
            'right_bottom': point_right_bottom,
            'left_top': point_left_top,
            'left_bottom': point_left_bottom,
        }


    def transform(self, output_dir, filename, points):
        WIDTH = 2000
        HEIGHT = 1380
        MARGIN = 0

        corners = np.array([
            [[MARGIN, MARGIN]],
            [[MARGIN, HEIGHT + MARGIN]],
            [[WIDTH + MARGIN, HEIGHT + MARGIN]],
            [[WIDTH + MARGIN, MARGIN]],
        ])

        pts_dst = np.array(corners, np.float32)

        if not all(points[key] is not None for key in ['left_top', 'left_bottom', 'right_bottom', 'right_top']):
            missing_points = [key for key in ['left_top', 'left_bottom', 'right_bottom', 'right_top'] if
                              points[key] is None]
            raise ValueError(f"無法進行轉換，缺少以下關鍵點: {missing_points}")

        def transform(src, dst, image):
            h, status = cv2.findHomography(src, dst)
            out = cv2.warpPerspective(image, h, (int(WIDTH + MARGIN * 2), int(HEIGHT + MARGIN * 2)))
            return out

        t = transform(np.array([points['left_top'], points['left_bottom'], points['right_bottom'],
                                points['right_top']], dtype=np.float32), pts_dst, self.transform_output)
        return t

    def run(self, output_path, filename):
        h_conv = self.get_h_conv(self.edged)

        border = self.get_borders()
        if border is None:
            logging.warning(f"[{filename}] 無法偵測到邊界 (Border)，直接進行 Grid 掃描")

        grid = self.get_grid(h_conv, border)
        location_points = self.get_location_points(output_path)

        if not self.no_match_grid:
            try:
                result = self.get_result(output_path, location_points, grid)
                if result:
                    try:
                        file = self.transform(output_path, filename, result)
                    except ValueError as ve:
                        logging.error(f"[{filename}] 轉換失敗，缺少關鍵點: {ve}")
                        return 1
                    if self.NEED_REVERSE:
                        file = cv2.rotate(file, cv2.ROTATE_180)
                        logging.debug(f"[{filename}] 需要旋轉 180 度(處理後)")
                    cv2.imwrite(os.path.join(output_path, f'{filename}.jpg'), file)
                    logging.info(f"[{filename}] 轉換成功")
                    return True
                else:
                    logging.error(f"[{filename}] 無法取得最終定位點，轉換失敗")
                    return 1
            except ValueError as e:
                logging.error(f"[{filename}] 轉換錯誤: {e}")
                return 2
        else:
            logging.error(f"[{filename}] 無法偵測到網格 (Grid)，基準點缺失，轉換失敗")
            return 1
