"""
簡化版全景圖拼接系統
核心拼接功能 + 可選放大效果，速度已優化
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


class SimplePanoramaStitcher:
    """
    簡化版全景圖拼接器
    只保留核心拼接功能，速度已優化
    """
    
    def __init__(self):
        """初始化拼接器"""
        self.config = {
            # 已優化的快速設定
            'sift_features': 1000,      # 特徵點數量
            'match_ratio': 0.7,         # 特徵匹配比率
            'ransac_thresh': 5.0,       # RANSAC 閾值
            'ransac_iters': 1000,       # RANSAC 迭代次數
            'blend_width': 60,          # 混合寬度
            'resize_factor': 0.6,       # 預處理縮放
            'confidence': 0.99,         # RANSAC 信心度
            'final_scale': 1.0          # 最終放大倍率
        }
    
    def stitch_multiple_images(self, image_paths: List[str], output_path: str) -> bool:
        """拼接多張影像"""
        if len(image_paths) < 2:
            print("❌ 錯誤：至少需要兩張影像")
            return False
        
        print(f"🔄 開始拼接 {len(image_paths)} 張影像...")
        
        # 讀取所有影像
        images = []
        for path in image_paths:
            img = cv2.imread(path)
            if img is None:
                print(f"❌ 錯誤：無法讀取影像 {path}")
                return False
            
            # 預處理縮放提升速度
            if self.config['resize_factor'] != 1.0:
                new_width = int(img.shape[1] * self.config['resize_factor'])
                new_height = int(img.shape[0] * self.config['resize_factor'])
                img = cv2.resize(img, (new_width, new_height))
            
            images.append(img)
            print(f"📷 讀取: {os.path.basename(path)} ({img.shape[1]}x{img.shape[0]})")
        
        # 逐步拼接
        result = images[0]
        
        for i in range(1, len(images)):
            print(f"\n🔗 拼接第 {i+1} 張影像...")
            start_time = time.time()
            
            result = self.stitch_pair(result, images[i])
            
            if result is None:
                print(f"❌ 拼接第 {i+1} 張影像失敗")
                return False
            
            elapsed_time = time.time() - start_time
            print(f"✅ 拼接完成！耗時: {elapsed_time:.2f} 秒")
        
        # 恢復並放大解析度
        if self.config['resize_factor'] != 1.0:
            # 先恢復到原始解析度
            scale_factor = 1.0 / self.config['resize_factor']
            new_height = int(result.shape[0] * scale_factor)
            new_width = int(result.shape[1] * scale_factor)
            result = cv2.resize(result, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
            print(f"🔍 恢復解析度: {scale_factor:.2f}x")
        
        # 額外放大處理
        if self.config['final_scale'] > 1.0:
            original_height, original_width = result.shape[:2]
            final_width = int(original_width * self.config['final_scale'])
            final_height = int(original_height * self.config['final_scale'])
            result = cv2.resize(result, (final_width, final_height), interpolation=cv2.INTER_LANCZOS4)
            print(f"🔍 最終放大: {self.config['final_scale']:.1f}x ({original_width}x{original_height} → {final_width}x{final_height})")
        
        cv2.imwrite(output_path, result)
        print(f"\n🎉 拼接完成！結果保存至: {output_path}")
        print(f"📏 最終尺寸: {result.shape[1]}x{result.shape[0]}")
        
        if self.config['final_scale'] > 1.0:
            print(f"🔍 已套用 {self.config['final_scale']:.1f}x 放大效果")
        elif self.config['resize_factor'] != 1.0:
            print(f"📐 已恢復到原始解析度")
        else:
            print(f"📐 保持原始解析度處理")
        
        return True
    
    def stitch_pair(self, imageA, imageB) -> Optional[np.ndarray]:
        """拼接一對影像"""
        try:
            # Step 1: 特徵檢測
            kpsA, featuresA = self.detect_and_describe(imageA)
            kpsB, featuresB = self.detect_and_describe(imageB)
        except MemoryError:
            print("❌ 記憶體不足，無法進行特徵檢測")
            return None
        except Exception as e:
            print(f"❌ 特徵檢測時發生錯誤: {e}")
            return None
        
        if featuresA is None or featuresB is None:
            print("❌ 無法提取特徵點")
            return None
        
        print(f"     特徵點數量: A={len(kpsA)}, B={len(kpsB)}")
        
        # Step 2: 特徵匹配
        matches = self.match_features(featuresA, featuresB)
        
        if matches is None or len(matches) < 10:
            print(f"❌ 匹配點不足: {len(matches) if matches else 0}")
            return None
        
        print(f"     找到 {len(matches)} 個優質匹配點")
        
        # Step 3: 計算 Homography
        H, status = self.find_homography(kpsA, kpsB, matches)
        
        if H is None:
            print("❌ 無法計算 Homography 矩陣")
            return None
        
        inliers = np.sum(status)
        print(f"     RANSAC 結果: {inliers}/{len(matches)} 個內點")
        
        # Step 4: 影像變形與拼接
        try:
            result = self.warp_and_blend(imageA, imageB, H)
        except MemoryError:
            print("❌ 記憶體不足，無法進行影像變形與混合")
            return None
        except Exception as e:
            print(f"❌ 影像變形與混合時發生錯誤: {e}")
            return None

        return result
    
    def detect_and_describe(self, image):
        """特徵檢測"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 優化的 SIFT 參數
        sift = cv2.SIFT_create(
            nfeatures=self.config['sift_features'],
            contrastThreshold=0.04,
            edgeThreshold=10,
            sigma=1.6
        )
        
        kps, features = sift.detectAndCompute(gray, None)
        return kps, features
    
    def match_features(self, featuresA, featuresB):
        """特徵匹配"""
        # 自動選擇匹配器
        if len(featuresA) < 800 and len(featuresB) < 800:
            bf = cv2.BFMatcher()
            raw_matches = bf.knnMatch(featuresA, featuresB, k=2)
        else:
            FLANN_INDEX_KDTREE = 1
            index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=3)
            search_params = dict(checks=30)
            
            flann = cv2.FlannBasedMatcher(index_params, search_params)
            raw_matches = flann.knnMatch(featuresA, featuresB, k=2)
        
        # Lowe's 比率測試
        good_matches = []
        for m in raw_matches:
            if len(m) == 2 and m[0].distance < self.config['match_ratio'] * m[1].distance:
                good_matches.append((m[0].trainIdx, m[0].queryIdx))
        
        return good_matches if len(good_matches) > 4 else None
    
    def find_homography(self, kpsA, kpsB, matches):
        """計算 Homography 矩陣"""
        pointsA = np.float32([kpsA[i].pt for (_, i) in matches])
        pointsB = np.float32([kpsB[i].pt for (i, _) in matches])
        
        H, status = cv2.findHomography(
            pointsB, pointsA,
            method=cv2.RANSAC,
            ransacReprojThreshold=self.config['ransac_thresh'],
            maxIters=self.config['ransac_iters'],
            confidence=self.config['confidence']
        )
        
        return H, status
    
    def warp_and_blend(self, imageA, imageB, H):
        """影像變形與混合"""
        h1, w1 = imageA.shape[:2]
        h2, w2 = imageB.shape[:2]
        
        # 計算變形邊界
        corners = np.float32([[0, 0], [w2, 0], [w2, h2], [0, h2]]).reshape(-1, 1, 2)
        warped_corners = cv2.perspectiveTransform(corners, H)
        
        all_corners = np.concatenate([
            np.float32([[0, 0], [w1, 0], [w1, h1], [0, h1]]).reshape(-1, 1, 2),
            warped_corners
        ], axis=0)
        
        [x_min, y_min] = np.int32(all_corners.min(axis=0).ravel() - 0.5)
        [x_max, y_max] = np.int32(all_corners.max(axis=0).ravel() + 0.5)
        
        translation_dist = [-x_min, -y_min]
        H_translation = np.array([
            [1, 0, translation_dist[0]],
            [0, 1, translation_dist[1]],
            [0, 0, 1]
        ])
        
        output_width = x_max - x_min
        output_height = y_max - y_min
        
        # 變形 imageB
        warped_imageB = cv2.warpPerspective(
            imageB, H_translation.dot(H),
            (output_width, output_height)
        )
        
        # 將 imageA 放到畫布上
        result = np.zeros((output_height, output_width, 3), dtype=np.uint8)
        result[translation_dist[1]:h1+translation_dist[1], 
               translation_dist[0]:w1+translation_dist[0]] = imageA
        
        # 快速混合
        result = self.fast_blending(result, warped_imageB, translation_dist, imageA.shape)
        
        return result
    
    def fast_blending(self, canvas, warped_image, translation_dist, original_shape):
        """快速混合算法"""
        h1, w1 = original_shape[:2]
        
        # 計算重疊區域
        overlap_start_x = translation_dist[0]
        overlap_end_x = translation_dist[0] + w1
        overlap_start_y = translation_dist[1]
        overlap_end_y = translation_dist[1] + h1
        
        # 創建 mask
        mask = (warped_image > 0).any(axis=2)
        
        # 找出重疊區域
        overlap_mask = np.zeros_like(mask, dtype=bool)
        overlap_mask[overlap_start_y:overlap_end_y, overlap_start_x:overlap_end_x] = True
        
        blend_mask = mask & overlap_mask
        
        result = canvas.copy()
        
        # 非重疊區域：直接複製
        non_overlap_mask = mask & ~overlap_mask
        result[non_overlap_mask] = warped_image[non_overlap_mask]
        
        # 重疊區域：線性混合
        if np.any(blend_mask):
            y_coords, x_coords = np.where(blend_mask)
            rel_x = x_coords - overlap_start_x
            total_width = overlap_end_x - overlap_start_x
            if total_width <= 0:
                total_width = 1  # 避免除以零
            alpha = np.clip(rel_x / total_width, 0, 1)
            
            # 向量化混合
            for c in range(3):
                result[y_coords, x_coords, c] = (
                    (1 - alpha) * canvas[y_coords, x_coords, c] + 
                    alpha * warped_image[y_coords, x_coords, c]
                ).astype(np.uint8)
        
        return result


def main():
    """主程式"""
    print("🌟 簡化版全景圖拼接系統")
    print("核心拼接功能 + 可選放大效果，速度已優化")
    print("=" * 50)
    
    # 設定目錄
    input_dir = "input"
    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)
    
    # 尋找輸入影像
    supported_formats = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
    image_files = [f for f in os.listdir(input_dir) 
                   if f.lower().endswith(supported_formats)]
    image_files.sort()
    
    if len(image_files) < 2:
        print("❌ 錯誤：input 資料夾中至少需要兩張影像")
        return
    
    print(f"📁 找到 {len(image_files)} 張影像:")
    for i, filename in enumerate(image_files):
        img = cv2.imread(os.path.join(input_dir, filename))
        print(f"  {i+1}. {filename} ({img.shape[1]}x{img.shape[0]} 像素)")
    
    # 詢問處理模式
    print("\n🎛️ 處理模式:")
    print("1. 🚀 快速拼接 (先縮小處理，再恢復)")
    print("2. 📐 原始解析度拼接 (不縮放，保持原始品質)")
    print("3. 🔍 2倍放大拼接 (拼接後放大2倍)")
    print("4. 🔍 3倍放大拼接 (拼接後放大3倍)")
    print("5. 🎨 高品質拼接 (最佳品質，較慢)")
    
    try:
        choice = input("請選擇模式 (1-5，直接按Enter使用快速模式): ").strip()
        
        stitcher = SimplePanoramaStitcher()
        
        if choice == "2":
            # 原始解析度模式：不縮放
            stitcher.config['resize_factor'] = 1.0
            stitcher.config['final_scale'] = 1.0
            print("📐 使用原始解析度拼接模式")
        elif choice == "3":
            # 2倍放大模式
            stitcher.config['resize_factor'] = 0.8  # 稍微縮小處理以節省記憶體
            stitcher.config['final_scale'] = 2.0
            print("🔍 使用2倍放大拼接模式")
        elif choice == "4":
            # 3倍放大模式
            stitcher.config['resize_factor'] = 0.6  # 縮小更多以節省記憶體
            stitcher.config['final_scale'] = 3.0
            print("🔍 使用3倍放大拼接模式")
        elif choice == "5":
            # 高品質模式
            stitcher.config['sift_features'] = 1500
            stitcher.config['resize_factor'] = 1.0  # 不縮放
            stitcher.config['ransac_iters'] = 1500
            stitcher.config['final_scale'] = 1.0
            print("🎨 使用高品質拼接模式")
        else:
            # 快速模式（預設）
            stitcher.config['final_scale'] = 1.0
            print("🚀 使用快速拼接模式")
            
    except (EOFError, KeyboardInterrupt):
        print("\n⚠️ 操作取消，使用預設快速拼接模式")
        stitcher = SimplePanoramaStitcher()
        stitcher.config['final_scale'] = 1.0
    except Exception as e:
        print(f"⚠️ 發生錯誤: {e}，使用預設快速拼接模式")
        stitcher = SimplePanoramaStitcher()
        stitcher.config['final_scale'] = 1.0
    
    # 準備影像路徑
    image_paths = [os.path.join(input_dir, f) for f in image_files]
    output_path = os.path.join(output_dir, "panorama.jpg")
    
    # 記錄開始時間
    start_time = time.time()
    
    # 執行拼接
    print("\n🚀 開始拼接處理...")
    success = stitcher.stitch_multiple_images(image_paths, output_path)
    
    # 計算總耗時
    total_time = time.time() - start_time
    
    print("\n" + "=" * 50)
    if success:
        print("🎉 拼接成功完成！")
        print(f"⏱️ 總處理時間: {total_time:.2f} 秒")
        print(f"📁 最終結果: {output_path}")
        
        # 顯示結果資訊
        if os.path.exists(output_path):
            result_img = cv2.imread(output_path)
            file_size = os.path.getsize(output_path) / 1024 / 1024
            print(f"📏 結果尺寸: {result_img.shape[1]}x{result_img.shape[0]}")
            print(f"💾 檔案大小: {file_size:.2f} MB")
            
            # 顯示處理效果
            if stitcher.config.get('final_scale', 1.0) > 1.0:
                print(f"✨ 套用了 {stitcher.config['final_scale']:.1f}x 放大效果")
            elif stitcher.config['resize_factor'] != 1.0:
                print(f"🔄 經過預處理優化，已恢復到目標解析度")
            else:
                print(f"📐 使用原始解析度處理，無縮放損失")
        
    else:
        print("❌ 拼接失敗")
        print("可能原因:")
        print("  • 影像間重疊區域不足")
        print("  • 影像品質較差或模糊")
        print("  • 場景缺乏足夠的紋理特徵")
        
    print("\n🌟 處理完成！")


if __name__ == "__main__":
    main()
