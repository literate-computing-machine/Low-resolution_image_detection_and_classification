import os
import re
import cv2
import logging
import numpy as np
from PIL import Image, ImageEnhance


def natural_sort_key(s):
    import re
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', s)]


def analyze_brightness(image):
    """計算圖片平均亮度（以灰階計算）"""
    gray = image.convert('L')
    histogram = gray.histogram()
    pixels = sum(histogram)
    brightness = sum(i * v for i, v in enumerate(histogram)) / pixels
    return brightness


def adjust_brightness_image(image_path, target_brightness, brightness_threshold):
    """若圖片亮度低於門檻，則依比例調整亮度"""
    try:
        with Image.open(image_path) as image:
            brightness = analyze_brightness(image)
            if brightness < brightness_threshold:
                factor = target_brightness / brightness
                enhancer = ImageEnhance.Brightness(image)
                adjusted_image = enhancer.enhance(factor)
                adjusted_image.save(image_path)
    except Exception as e:
        logging.error("無法開啟圖片：%s", image_path)
    return


def adjust_brightness(folder_path, target_brightness, brightness_threshold=100):
    """遍歷資料夾，對所有圖像進行亮度調整"""
    for root, dirs, files in os.walk(folder_path):
        files.sort(key=natural_sort_key)
        for file_name in files:
            if file_name.lower().endswith(('.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff')):
                image_path = os.path.join(root, file_name)
                adjust_brightness_image(image_path, target_brightness, brightness_threshold)


def remove_noise_border(image_path):
    """去除圖片邊界雜線"""
    img = cv2.imread(image_path)
    if img is None:
        return False
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = np.ones((2, 2), np.uint8)
    dilated = cv2.dilate(thresh, kernel, iterations=1)
    thresh_inv = cv2.bitwise_not(dilated)
    height, width = thresh_inv.shape[:2]

    top_left_x = max(0, 4)
    top_left_y = max(0, 3)
    bottom_right_x = min(width, width - 4)
    bottom_right_y = min(height, height - 3)
    result = thresh_inv.copy()
    result[:top_left_y, :] = 255  # 上部
    result[bottom_right_y:, :] = 255  # 下部
    result[top_left_y:bottom_right_y, :top_left_x] = 255  # 左側
    result[top_left_y:bottom_right_y, bottom_right_x:] = 255  # 右側
    cv2.imwrite(image_path, result)
    return True


def process_image(img_path, center_size=48):
    """檢查圖片中心區域的非黑像素比例"""
    img = cv2.imread(img_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    height, width = binary.shape
    half = center_size // 2
    center_region = binary[
                    max(0, height // 2 - half):min(height, height // 2 + half),
                    max(0, width // 2 - half):min(width, width // 2 + half)
                    ]
    total_pixels = center_region.size
    non_black_pixels = cv2.countNonZero(center_region)
    percentage = (non_black_pixels / total_pixels) * 100
    return percentage


def detect_img_white(input_folder, grid_count):
    """篩選圖片：若中心區域全為非黑（>=99%），則刪除；否則依序從 0001 編碼重新命名"""
    for root, dirs, files in os.walk(input_folder):
        for filename in files:
            if re.match(r'^\d{4}\.jpg$', filename):
                os.remove(os.path.join(root, filename))

    for root, dirs, files in os.walk(input_folder):
        files.sort(key=natural_sort_key)
        count = 1
        remove_count = 0
        execute_condition_removal = True
        for filename in files:
            # 處理非圖像檔案時直接略過
            if not filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff')):
                continue
            img_path = os.path.join(root, filename)
            percentage = process_image(img_path)
            if execute_condition_removal:
                if percentage >= 99:
                    os.remove(img_path)
                    remove_count += 1
                    if remove_count >= int(grid_count * 1.5):
                        execute_condition_removal = False
                else:
                    new_filename = f"{count:04d}.jpg"
                    new_img_path = os.path.join(root, new_filename)
                    os.replace(img_path, new_img_path)
                    remove_count = 0
                    count += 1
            else:
                os.remove(img_path)


def images_post_processing(input_folder, target_brightness, brightness_threshold, grid_count):
    logging.debug("開始亮度調整...")
    adjust_brightness(input_folder, target_brightness, brightness_threshold)

    logging.debug("開始邊界雜線去除...")
    # 對資料夾中所有圖片進行邊界雜線去除
    for root, dirs, files in os.walk(input_folder):
        files.sort(key=natural_sort_key)
        for filename in files:
            if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff')):
                image_path = os.path.join(root, filename)
                remove_noise_border(image_path)

    logging.debug("開始圖片篩選...")
    detect_img_white(input_folder, grid_count)
    logging.debug("圖片後處理完成。")
