"""
圓柱體影像拼接系統
專為圓柱形物體（如鋼纜、管道等）設計
將多個方向的照片拼接成展開的平面圖
"""

import cv2
import numpy as np
import os
import time
import sys
from typing import Tuple, List, Optional

# 設定 Windows 終端機的 UTF-8 編碼
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')


class CylindricalPanoramaStitcher:
    """
    圓柱體全景圖拼接器
    將圓柱形物體的多方向照片拼接成平面展開圖

    使用方法：
    1. 拍攝圓柱體的4個方向（前、右、後、左）
    2. 照片按順序命名放入 cylinder_input 資料夾
    3. 程式會將每張照片展開，然後拼接成完整的圓柱體表面展開圖
    """

    def __init__(self, focal_length: Optional[float] = None):
        """
        初始化拼接器

        Args:
            focal_length: 相機焦距（像素單位），如果為 None 則自動估算
        """
        self.focal_length = focal_length
        self.config = {
            'sift_features': 2000,       # 特徵點數量（圓柱體需要更多）
            'match_ratio': 0.75,         # 特徵匹配比率
            'ransac_thresh': 4.0,        # RANSAC 閾值
            'min_match_count': 15,       # 最小匹配點數量
            'blend_strength': 0.5,       # 混合強度
        }

    def cylindrical_warp(self, image: np.ndarray, focal_length: float) -> np.ndarray:
        """
        將影像轉換為圓柱展開投影
        這會將拍攝圓柱體的照片展開成平面，就像將紙筒剪開攤平

        Args:
            image: 輸入影像（拍攝圓柱體的照片）
            focal_length: 焦距（像素單位）

        Returns:
            圓柱展開後的影像
        """
        h, w = image.shape[:2]

        # 影像中心點
        center_x = w / 2.0
        center_y = h / 2.0

        # 計算圓柱展開後的寬度（基於視角範圍）
        # 假設影像覆蓋的水平視角
        max_theta = np.arctan((w / 2.0) / focal_length)

        # 展開後的寬度 = 圓柱半徑 * 角度範圍
        unwrapped_width = int(2 * focal_length * max_theta)

        # 創建展開後的影像
        cylinder_unwrap = np.zeros((h, unwrapped_width, 3), dtype=np.uint8)

        # 使用向量化操作加速
        print(f"        展開影像尺寸: {unwrapped_width}x{h}")

        # 為展開影像的每個像素找到原始影像中的對應位置
        for x_unwrap in range(unwrapped_width):
            # 將展開位置轉換為角度
            theta = (x_unwrap - unwrapped_width / 2.0) / focal_length

            # 將角度轉換回原始影像的 x 座標
            x_src = focal_length * np.tan(theta) + center_x

            if 0 <= x_src < w - 1:
                # 對每個 y 座標進行處理
                for y in range(h):
                    # 計算垂直方向的對應位置
                    h_cyl = (y - center_y) / focal_length
                    y_src = focal_length * h_cyl / np.cos(theta) + center_y

                    if 0 <= y_src < h - 1:
                        # 雙線性插值
                        x1, y1 = int(x_src), int(y_src)
                        x2, y2 = min(x1 + 1, w - 1), min(y1 + 1, h - 1)

                        dx, dy = x_src - x1, y_src - y1

                        # 四個鄰近點的權重
                        w1 = (1 - dx) * (1 - dy)
                        w2 = dx * (1 - dy)
                        w3 = (1 - dx) * dy
                        w4 = dx * dy

                        cylinder_unwrap[y, x_unwrap] = (
                            w1 * image[y1, x1] +
                            w2 * image[y1, x2] +
                            w3 * image[y2, x1] +
                            w4 * image[y2, x2]
                        ).astype(np.uint8)

        return cylinder_unwrap

    def estimate_focal_length(self, image: np.ndarray) -> float:
        """
        自動估算焦距

        Args:
            image: 輸入影像

        Returns:
            估算的焦距值
        """
        # 使用影像寬度作為基準估算焦距
        # 通常焦距約為影像寬度的 0.8 到 1.2 倍
        h, w = image.shape[:2]
        focal_length = w * 1.0
        return focal_length

    def detect_and_describe(self, image: np.ndarray) -> Tuple[List, np.ndarray]:
        """
        特徵檢測與描述

        Args:
            image: 輸入影像

        Returns:
            關鍵點列表和特徵描述子
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # 使用 SIFT 特徵檢測器
        sift = cv2.SIFT_create(
            nfeatures=self.config['sift_features'],
            contrastThreshold=0.03,  # 降低閾值以檢測更多特徵
            edgeThreshold=10,
            sigma=1.6
        )

        keypoints, descriptors = sift.detectAndCompute(gray, None)
        return keypoints, descriptors

    def match_features(self, desc1: np.ndarray, desc2: np.ndarray) -> List[Tuple[int, int]]:
        """
        特徵匹配

        Args:
            desc1: 第一張影像的特徵描述子
            desc2: 第二張影像的特徵描述子

        Returns:
            匹配對列表
        """
        # 使用 FLANN 匹配器
        FLANN_INDEX_KDTREE = 1
        index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
        search_params = dict(checks=50)

        flann = cv2.FlannBasedMatcher(index_params, search_params)
        raw_matches = flann.knnMatch(desc1, desc2, k=2)

        # Lowe's 比率測試
        good_matches = []
        for match_pair in raw_matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < self.config['match_ratio'] * n.distance:
                    good_matches.append((m.queryIdx, m.trainIdx))

        return good_matches

    def stitch_pair(self, img1: np.ndarray, img2: np.ndarray) -> Optional[np.ndarray]:
        """
        拼接一對影像

        Args:
            img1: 第一張影像（左側）
            img2: 第二張影像（右側）

        Returns:
            拼接後的影像，失敗則返回 None
        """
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]

        # 自動估算焦距
        if self.focal_length is None:
            self.focal_length = self.estimate_focal_length(img1)
            print(f"     自動估算焦距: {self.focal_length:.1f} 像素")

        # 圓柱展開投影
        print("     執行圓柱展開投影...")
        cyl_img1 = self.cylindrical_warp(img1, self.focal_length)
        cyl_img2 = self.cylindrical_warp(img2, self.focal_length)

        # 更新展開後的尺寸
        h1, w1 = cyl_img1.shape[:2]
        h2, w2 = cyl_img2.shape[:2]

        # 特徵檢測
        print("     偵測特徵點...")
        kp1, desc1 = self.detect_and_describe(cyl_img1)
        kp2, desc2 = self.detect_and_describe(cyl_img2)

        if desc1 is None or desc2 is None:
            print("     ❌ 特徵檢測失敗")
            return None

        print(f"     特徵點數量: 左={len(kp1)}, 右={len(kp2)}")

        # 特徵匹配
        print("     匹配特徵點...")
        matches = self.match_features(desc1, desc2)

        if len(matches) < self.config['min_match_count']:
            print(f"     ❌ 匹配點不足: {len(matches)} < {self.config['min_match_count']}")
            return None

        print(f"     找到 {len(matches)} 個匹配點")

        # 計算水平偏移（圓柱投影後只需水平平移）
        src_pts = np.float32([kp1[i].pt for i, _ in matches])
        dst_pts = np.float32([kp2[i].pt for _, i in matches])

        # 使用 RANSAC 找出最佳水平偏移
        offsets = src_pts[:, 0] - dst_pts[:, 0]

        # 使用中位數作為偏移量（對異常值更魯棒）
        offset_x = int(np.median(offsets))

        print(f"     計算水平偏移: {offset_x} 像素")

        # 拼接影像
        if offset_x > 0:
            # img2 在右側
            new_width = w1 + offset_x
            new_height = max(h1, h2)

            result = np.zeros((new_height, new_width, 3), dtype=np.uint8)

            # 放置第一張影像
            result[0:h1, 0:w1] = cyl_img1

            # 計算重疊區域
            overlap_start = 0
            overlap_end = w1
            img2_start = offset_x
            img2_end = offset_x + w2

            if img2_end > overlap_end:
                # 有重疊，進行混合
                overlap_width = overlap_end - img2_start

                # 混合重疊區域
                for x in range(overlap_width):
                    alpha = x / overlap_width  # 從左到右漸變
                    blend_x = img2_start + x

                    if blend_x < w1:
                        result[0:h2, blend_x] = (
                            (1 - alpha) * cyl_img1[0:h2, blend_x] +
                            alpha * cyl_img2[0:h2, x]
                        ).astype(np.uint8)

                # 非重疊區域直接複製
                if img2_end > overlap_end:
                    result[0:h2, overlap_end:img2_end] = cyl_img2[0:h2, (overlap_end - img2_start):]
            else:
                # 完全重疊或包含
                result[0:h2, img2_start:img2_end] = cyl_img2
        else:
            # img2 在左側
            offset_x = abs(offset_x)
            new_width = w2 + offset_x
            new_height = max(h1, h2)

            result = np.zeros((new_height, new_width, 3), dtype=np.uint8)

            # 放置影像
            result[0:h2, 0:w2] = cyl_img2
            result[0:h1, offset_x:offset_x + w1] = cyl_img1

        return result

    def stitch_unwrapped_pair(self, img1: np.ndarray, img2: np.ndarray) -> Optional[np.ndarray]:
        """
        拼接已經展開的一對影像（不再進行圓柱投影）
        使用「剪開拼貼」方式：找到重疊區域後，從中間切開並排拼接

        Args:
            img1: 第一張已展開的影像（左側）
            img2: 第二張已展開的影像（右側）

        Returns:
            拼接後的影像，失敗則返回 None
        """
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]

        # 特徵檢測
        print("      偵測特徵點...")
        kp1, desc1 = self.detect_and_describe(img1)
        kp2, desc2 = self.detect_and_describe(img2)

        if desc1 is None or desc2 is None:
            print("      ❌ 特徵檢測失敗")
            return None

        print(f"      特徵點數量: 左={len(kp1)}, 右={len(kp2)}")

        # 特徵匹配
        print("      匹配特徵點...")
        matches = self.match_features(desc1, desc2)

        if len(matches) < self.config['min_match_count']:
            print(f"      ❌ 匹配點不足: {len(matches)} < {self.config['min_match_count']}")
            return None

        print(f"      找到 {len(matches)} 個匹配點")

        # 分析重疊區域
        # 找出 img1 和 img2 中相同內容的位置
        src_pts = np.float32([kp1[i].pt for i, _ in matches])
        dst_pts = np.float32([kp2[i].pt for _, i in matches])

        # 計算重疊區域
        # 找出 img1 右側有多少像素與 img2 左側重疊
        # 方法：看 img1 中靠右的特徵點對應到 img2 中的位置

        # img1 中最右側的匹配點
        img1_right_matches = src_pts[src_pts[:, 0] > w1 * 0.6]  # img1 右側 40%
        img2_left_matches = dst_pts[src_pts[:, 0] > w1 * 0.6]   # 對應 img2 的位置

        if len(img1_right_matches) > 3:
            # 計算重疊寬度
            avg_img1_x = np.mean(img1_right_matches[:, 0])
            avg_img2_x = np.mean(img2_left_matches[:, 0])

            # 重疊區域寬度
            overlap_in_img1 = w1 - avg_img1_x  # img1 右側重疊部分
            overlap_in_img2 = avg_img2_x        # img2 左側重疊部分
            overlap_width = int((overlap_in_img1 + overlap_in_img2) / 2)

            # 拼接線位置（在重疊區域中點）
            seam_in_img1 = int(w1 - overlap_in_img1 / 2)
            seam_in_img2 = int(overlap_in_img2 / 2)

            print(f"      重疊寬度估計: {overlap_width} 像素")
            print(f"      拼接線: img1[{seam_in_img1}] ← → img2[{seam_in_img2}]")
        else:
            # 沒有足夠的重疊特徵，直接並排
            print("      重疊區域特徵不足，直接並排拼接")
            seam_in_img1 = w1
            seam_in_img2 = 0
            overlap_width = 0

        # 計算最終寬度：img1左側 + img2右側
        img1_keep_width = seam_in_img1
        img2_keep_width = w2 - seam_in_img2
        new_width = img1_keep_width + img2_keep_width
        new_height = max(h1, h2)

        print(f"      拼接策略: 保留 img1[0:{img1_keep_width}] + img2[{seam_in_img2}:{w2}]")
        print(f"      最終寬度: {img1_keep_width} + {img2_keep_width} = {new_width} 像素")

        # 創建結果畫布
        result = np.zeros((new_height, new_width, 3), dtype=np.uint8)

        # 放置 img1 左側部分
        result[0:h1, 0:img1_keep_width] = img1[0:h1, 0:seam_in_img1]

        # 放置 img2 右側部分（緊接在 img1 右側）
        result[0:h2, img1_keep_width:new_width] = img2[0:h2, seam_in_img2:w2]

        return result

    def stitch_multiple(self, image_paths: List[str], output_path: str) -> bool:
        """
        拼接多張影像

        Args:
            image_paths: 影像路徑列表（按順序）
            output_path: 輸出路徑

        Returns:
            是否成功
        """
        if len(image_paths) < 2:
            print("❌ 至少需要2張影像")
            return False

        print(f"🔄 開始拼接 {len(image_paths)} 張影像...")

        # 讀取所有影像
        images = []
        for i, path in enumerate(image_paths):
            img = cv2.imread(path)
            if img is None:
                print(f"❌ 無法讀取影像: {path}")
                return False
            images.append(img)
            print(f"📷 {i + 1}. {os.path.basename(path)} ({img.shape[1]}x{img.shape[0]})")

        # 自動估算焦距
        if self.focal_length is None:
            self.focal_length = self.estimate_focal_length(images[0])
            print(f"\n🔧 自動估算焦距: {self.focal_length:.1f} 像素")

        # 第一步：將所有影像展開為圓柱投影
        print("\n📐 第一步：展開所有圓柱體照片...")
        unwrapped_images = []
        for i, img in enumerate(images):
            print(f"   展開第 {i + 1} 張影像...")
            unwrapped = self.cylindrical_warp(img, self.focal_length)
            unwrapped_images.append(unwrapped)
            print(f"      原始尺寸: {img.shape[1]}x{img.shape[0]} -> 展開尺寸: {unwrapped.shape[1]}x{unwrapped.shape[0]}")

        # 第二步：逐步拼接展開後的影像
        print("\n🔗 第二步：拼接展開後的影像...")
        result = unwrapped_images[0]

        for i in range(1, len(unwrapped_images)):
            print(f"\n   拼接第 {i + 1} 張展開影像...")
            start_time = time.time()

            result = self.stitch_unwrapped_pair(result, unwrapped_images[i])

            if result is None:
                print(f"❌ 第 {i + 1} 張影像拼接失敗")
                return False

            elapsed = time.time() - start_time
            print(f"✅ 完成！耗時: {elapsed:.2f} 秒")

        # 裁切黑邊
        print("\n🔧 裁切黑邊...")
        result = self.crop_black_borders(result)

        # 儲存結果
        cv2.imwrite(output_path, result)
        print(f"\n🎉 拼接完成！")
        print(f"📁 儲存至: {output_path}")
        print(f"📏 最終尺寸: {result.shape[1]}x{result.shape[0]}")

        return True

    def crop_black_borders(self, image: np.ndarray) -> np.ndarray:
        """
        裁切影像周圍的黑邊

        Args:
            image: 輸入影像

        Returns:
            裁切後的影像
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)

        # 找出非零區域
        coords = cv2.findNonZero(thresh)
        if coords is None:
            return image

        x, y, w, h = cv2.boundingRect(coords)
        cropped = image[y:y + h, x:x + w]

        return cropped


def main():
    """主程式"""
    print("🌟 圓柱體影像拼接系統")
    print("專為圓柱形物體（如鋼纜、管道等）設計")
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
        print(f"   1. 將鋼纜的4個方向照片放入 '{input_dir}' 資料夾")
        print(f"   2. 照片命名建議按順序：1.jpg, 2.jpg, 3.jpg, 4.jpg")
        print(f"   3. 確保相鄰照片有 30% 以上的重疊區域")
        print(f"   4. 拍攝時保持相機與鋼纜的距離一致")
        return

    print(f"\n📁 找到 {len(image_files)} 張影像:")
    for i, filename in enumerate(image_files):
        img = cv2.imread(os.path.join(input_dir, filename))
        print(f"  {i + 1}. {filename} ({img.shape[1]}x{img.shape[0]} 像素)")

    # 詢問焦距設定
    print("\n🎛️ 焦距設定:")
    print("1. 自動估算（推薦）")
    print("2. 手動輸入")

    focal_length = None
    try:
        choice = input("請選擇 (1-2，直接按Enter使用自動估算): ").strip()

        if choice == "2":
            focal_input = input("請輸入焦距值（像素單位）: ").strip()
            focal_length = float(focal_input)
            print(f"✅ 使用焦距: {focal_length:.1f} 像素")
        else:
            print("✅ 使用自動估算焦距")

    except (EOFError, KeyboardInterrupt):
        print("\n⚠️ 使用預設設定（自動估算焦距）")
    except ValueError:
        print("⚠️ 輸入無效，使用自動估算焦距")

    # 建立拼接器
    stitcher = CylindricalPanoramaStitcher(focal_length=focal_length)

    # 準備影像路徑
    image_paths = [os.path.join(input_dir, f) for f in image_files]
    output_path = os.path.join(output_dir, "cylinder_panorama.jpg")

    # 執行拼接
    print("\n" + "=" * 60)
    start_time = time.time()

    success = stitcher.stitch_multiple(image_paths, output_path)

    total_time = time.time() - start_time

    print("\n" + "=" * 60)
    if success:
        print("🎉 拼接成功！")
        print(f"⏱️ 總處理時間: {total_time:.2f} 秒")

        # 顯示結果資訊
        if os.path.exists(output_path):
            result_img = cv2.imread(output_path)
            file_size = os.path.getsize(output_path) / 1024 / 1024
            print(f"💾 檔案大小: {file_size:.2f} MB")
    else:
        print("❌ 拼接失敗")
        print("\n💡 可能原因：")
        print("   • 相鄰照片重疊區域不足")
        print("   • 照片順序不正確")
        print("   • 鋼纜表面紋理不足")
        print("   • 光照條件差異太大")

    print("\n🌟 處理完成！")


if __name__ == "__main__":
    main()
