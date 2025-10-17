"""
智能拼接程式
去除背景並智能對齊拼接鋼纜照片
"""

import cv2
import numpy as np
import os
import sys
from typing import List, Tuple, Optional

# 設定 Windows 終端機的 UTF-8 編碼
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')


def remove_background(image: np.ndarray, threshold: int = 240) -> Tuple[np.ndarray, np.ndarray]:
    """
    去除白色背景，返回去背圖片和遮罩

    Args:
        image: 輸入影像
        threshold: 白色背景閾值（0-255）

    Returns:
        去背後的影像和遮罩
    """
    # 轉換為灰度圖
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 創建遮罩：白色區域 = 背景（False），其他 = 前景（True）
    mask = gray < threshold

    # 形態學操作去除雜訊
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    # 應用遮罩
    result = image.copy()
    result[mask == 0] = [255, 255, 255]  # 背景設為白色

    return result, mask


def find_content_bounds(mask: np.ndarray) -> Tuple[int, int, int, int]:
    """
    找出影像內容的邊界

    Args:
        mask: 二值遮罩

    Returns:
        (x, y, width, height)
    """
    coords = cv2.findNonZero(mask)
    if coords is None:
        return 0, 0, mask.shape[1], mask.shape[0]

    x, y, w, h = cv2.boundingRect(coords)
    return x, y, w, h


def detect_overlap(img1: np.ndarray, img2: np.ndarray, mask1: np.ndarray, mask2: np.ndarray) -> Tuple[bool, int]:
    """
    檢測兩張圖片是否有重疊區域

    Args:
        img1, img2: 輸入影像
        mask1, mask2: 影像遮罩

    Returns:
        (是否有重疊, 最佳偏移量)
    """
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]

    # 使用 SIFT 特徵檢測
    sift = cv2.SIFT_create(nfeatures=1000)

    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    kp1, desc1 = sift.detectAndCompute(gray1, mask1)
    kp2, desc2 = sift.detectAndCompute(gray2, mask2)

    if desc1 is None or desc2 is None or len(kp1) < 10 or len(kp2) < 10:
        print("      特徵點不足，無法檢測重疊")
        return False, 0

    # 特徵匹配
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)

    matches = flann.knnMatch(desc1, desc2, k=2)

    # Lowe's 比率測試
    good_matches = []
    for match_pair in matches:
        if len(match_pair) == 2:
            m, n = match_pair
            if m.distance < 0.7 * n.distance:
                good_matches.append(m)

    print(f"      找到 {len(good_matches)} 個特徵匹配點")

    if len(good_matches) >= 10:
        # 計算水平偏移
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches])
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches])
        offsets = src_pts[:, 0] - dst_pts[:, 0]
        offset = int(np.median(offsets))
        print(f"      檢測到重疊，偏移量: {offset} 像素")
        return True, offset

    return False, 0


def smart_stitch(image_paths: List[str], output_path: str, bg_threshold: int = 240, spacing: int = 0):
    """
    智能拼接影像

    Args:
        image_paths: 影像路徑列表
        output_path: 輸出路徑
        bg_threshold: 背景閾值
        spacing: 影像之間的最小間距
    """
    print(f"🔄 開始智能拼接 {len(image_paths)} 張影像...")

    # 讀取所有影像
    images = []
    for i, path in enumerate(image_paths):
        img = cv2.imread(path)
        if img is None:
            print(f"❌ 無法讀取影像: {path}")
            return False
        images.append(img)
        print(f"📷 {i + 1}. {os.path.basename(path)} ({img.shape[1]}x{img.shape[0]})")

    # 步驟 1：去除背景
    print("\n🎨 步驟 1：去除白色背景...")
    processed_images = []
    masks = []
    bounds = []

    for i, img in enumerate(images):
        result, mask = remove_background(img, bg_threshold)
        x, y, w, h = find_content_bounds(mask)

        # 裁切到內容區域
        cropped_img = result[y:y+h, x:x+w]
        cropped_mask = mask[y:y+h, x:x+w]

        processed_images.append(cropped_img)
        masks.append(cropped_mask)
        bounds.append((x, y, w, h))

        print(f"   第 {i + 1} 張: 裁切至 {w}x{h} 像素")

    # 找出最大高度
    max_height = max(img.shape[0] for img in processed_images)
    print(f"\n📏 統一高度: {max_height} 像素")

    # 步驟 2：調整高度
    print("\n📐 步驟 2：調整影像高度...")
    resized_images = []
    resized_masks = []

    for i, (img, mask) in enumerate(zip(processed_images, masks)):
        h, w = img.shape[:2]
        if h != max_height:
            new_width = int(w * (max_height / h))
            resized_img = cv2.resize(img, (new_width, max_height), interpolation=cv2.INTER_LANCZOS4)
            resized_mask = cv2.resize(mask, (new_width, max_height), interpolation=cv2.INTER_NEAREST)
            print(f"   第 {i + 1} 張: {w}x{h} -> {new_width}x{max_height}")
            resized_images.append(resized_img)
            resized_masks.append(resized_mask)
        else:
            resized_images.append(img)
            resized_masks.append(mask)

    # 步驟 3：智能拼接
    print("\n🔗 步驟 3：智能拼接...")

    # 從第一張開始
    result = resized_images[0].copy()
    result_mask = resized_masks[0].copy()

    for i in range(1, len(resized_images)):
        print(f"\n   拼接第 {i + 1} 張影像...")

        img2 = resized_images[i]
        mask2 = resized_masks[i]

        # 檢測是否有重疊
        has_overlap, offset = detect_overlap(result, img2, result_mask, mask2)

        h1, w1 = result.shape[:2]
        h2, w2 = img2.shape[:2]

        if has_overlap and offset > 0:
            # 有重疊，使用偏移量拼接
            print(f"      使用重疊拼接，偏移 {offset} 像素")
            new_width = offset + w2
            new_result = np.ones((max_height, new_width, 3), dtype=np.uint8) * 255
            new_mask = np.zeros((max_height, new_width), dtype=np.uint8)

            # 放置第一張
            new_result[0:h1, 0:w1] = result
            new_mask[0:h1, 0:w1] = result_mask

            # 混合重疊區域
            overlap_start = offset
            overlap_end = min(w1, offset + w2)
            overlap_width = overlap_end - overlap_start

            if overlap_width > 0:
                for x in range(overlap_width):
                    alpha = x / overlap_width
                    blend_x = overlap_start + x
                    img2_x = x

                    # 只在兩者都有內容的地方混合
                    if new_mask[0:h2, blend_x].any() and mask2[0:h2, img2_x].any():
                        mask1_region = new_mask[0:h2, blend_x]
                        mask2_region = mask2[0:h2, img2_x]
                        both_mask = mask1_region & mask2_region

                        new_result[0:h2, blend_x][both_mask > 0] = (
                            (1 - alpha) * new_result[0:h2, blend_x][both_mask > 0] +
                            alpha * img2[0:h2, img2_x][both_mask > 0]
                        ).astype(np.uint8)

            # 放置 img2 的非重疊部分
            if offset + w2 > overlap_end:
                new_result[0:h2, overlap_end:offset + w2] = img2[0:h2, (overlap_end - offset):w2]
                new_mask[0:h2, overlap_end:offset + w2] = mask2[0:h2, (overlap_end - offset):w2]

            result = new_result
            result_mask = new_mask
        else:
            # 無重疊，緊密拼接（根據內容邊界）
            print(f"      使用緊密拼接")
            new_width = w1 + w2 + spacing
            new_result = np.ones((max_height, new_width, 3), dtype=np.uint8) * 255
            new_mask = np.zeros((max_height, new_width), dtype=np.uint8)

            # 放置影像
            new_result[0:h1, 0:w1] = result
            new_mask[0:h1, 0:w1] = result_mask
            new_result[0:h2, w1 + spacing:w1 + spacing + w2] = img2
            new_mask[0:h2, w1 + spacing:w1 + spacing + w2] = mask2

            result = new_result
            result_mask = new_mask

        print(f"      當前拼接尺寸: {result.shape[1]}x{result.shape[0]}")

    # 最終裁切
    print("\n✂️ 步驟 4：最終裁切...")
    x, y, w, h = find_content_bounds(result_mask)

    # 添加一點邊距
    padding = 10
    x = max(0, x - padding)
    y = max(0, y - padding)
    w = min(result.shape[1] - x, w + 2 * padding)
    h = min(result.shape[0] - y, h + 2 * padding)

    final_result = result[y:y+h, x:x+w]

    # 儲存結果
    cv2.imwrite(output_path, final_result)
    print(f"\n🎉 拼接完成！")
    print(f"📁 儲存至: {output_path}")
    print(f"📏 最終尺寸: {final_result.shape[1]}x{final_result.shape[0]}")

    # 顯示檔案大小
    file_size = os.path.getsize(output_path) / 1024 / 1024
    print(f"💾 檔案大小: {file_size:.2f} MB")

    return True


def main():
    """主程式"""
    print("🌟 智能拼接程式")
    print("去除背景並智能對齊拼接照片")
    print("=" * 60)

    # 設定目錄
    input_dir = "cylinder_input"
    output_dir = "output"
    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    # 尋找輸入影像
    supported_formats = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
    image_files = [f for f in os.listdir(input_dir)
                   if f.lower().endswith(supported_formats)]
    image_files.sort()

    if len(image_files) < 2:
        print(f"\n❌ 錯誤：{input_dir} 資料夾中至少需要2張影像")
        print(f"\n💡 使用說明：")
        print(f"   1. 將照片放入 '{input_dir}' 資料夾")
        print(f"   2. 照片命名建議按順序：1.png, 2.png, 3.png, 4.png")
        print(f"   3. 程式會自動去除背景並智能拼接")
        return

    print(f"\n📁 找到 {len(image_files)} 張影像")

    # 設定參數
    bg_threshold = 240
    spacing = 0

    try:
        print("\n⚙️ 設定:")
        print(f"1. 背景閾值: {bg_threshold} (預設)")
        print(f"2. 影像間距: {spacing} 像素 (預設)")

        choice = input("\n是否使用預設設定？(y/n，直接按Enter使用預設): ").strip().lower()

        if choice == 'n':
            bg_input = input(f"請輸入背景閾值 (0-255，預設{bg_threshold}): ").strip()
            if bg_input:
                bg_threshold = int(bg_input)

            spacing_input = input(f"請輸入影像間距 (像素，預設{spacing}): ").strip()
            if spacing_input:
                spacing = int(spacing_input)

        print(f"\n✅ 使用設定: 背景閾值={bg_threshold}, 間距={spacing}")

    except (EOFError, KeyboardInterrupt):
        print("\n⚠️ 使用預設設定")
    except ValueError:
        print("⚠️ 輸入無效，使用預設設定")

    # 準備影像路徑
    image_paths = [os.path.join(input_dir, f) for f in image_files]
    output_path = os.path.join(output_dir, "smart_stitch.jpg")

    # 執行拼接
    print("\n" + "=" * 60)
    success = smart_stitch(image_paths, output_path, bg_threshold, spacing)

    print("\n" + "=" * 60)
    if success:
        print("🎉 拼接成功！")
    else:
        print("❌ 拼接失敗")

    print("\n🌟 處理完成！")


if __name__ == "__main__":
    main()
