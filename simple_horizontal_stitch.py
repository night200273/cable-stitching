"""
簡單水平拼接程式
將多張照片左右並排拼接在一起
"""

import cv2
import numpy as np
import os
import sys

# 設定 Windows 終端機的 UTF-8 編碼
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')


def horizontal_stitch(image_paths, output_path, spacing=0):
    """
    將多張影像水平拼接在一起

    Args:
        image_paths: 影像路徑列表
        output_path: 輸出路徑
        spacing: 影像之間的間距（像素）
    """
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

    # 找出最大高度
    max_height = max(img.shape[0] for img in images)
    print(f"\n📏 統一高度: {max_height} 像素")

    # 調整所有影像到相同高度（保持寬高比）
    resized_images = []
    for i, img in enumerate(images):
        h, w = img.shape[:2]
        if h != max_height:
            # 計算新寬度以保持寬高比
            new_width = int(w * (max_height / h))
            resized = cv2.resize(img, (new_width, max_height), interpolation=cv2.INTER_LANCZOS4)
            print(f"   調整第 {i + 1} 張: {w}x{h} -> {new_width}x{max_height}")
            resized_images.append(resized)
        else:
            resized_images.append(img)

    # 計算總寬度
    total_width = sum(img.shape[1] for img in resized_images) + spacing * (len(resized_images) - 1)
    print(f"\n📐 拼接後尺寸: {total_width}x{max_height}")

    # 創建空白畫布
    result = np.zeros((max_height, total_width, 3), dtype=np.uint8)

    # 如果有間距，填充白色背景
    if spacing > 0:
        result.fill(255)

    # 水平拼接
    current_x = 0
    for i, img in enumerate(resized_images):
        w = img.shape[1]
        result[0:max_height, current_x:current_x + w] = img
        current_x += w + spacing
        print(f"✅ 放置第 {i + 1} 張影像")

    # 儲存結果
    cv2.imwrite(output_path, result)
    print(f"\n🎉 拼接完成！")
    print(f"📁 儲存至: {output_path}")
    print(f"📏 最終尺寸: {result.shape[1]}x{result.shape[0]}")

    # 顯示檔案大小
    file_size = os.path.getsize(output_path) / 1024 / 1024
    print(f"💾 檔案大小: {file_size:.2f} MB")

    return True


def main():
    """主程式"""
    print("🌟 簡單水平拼接程式")
    print("將多張照片左右並排拼接在一起")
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
        print(f"   3. 程式會將它們從左到右並排拼接")
        return

    print(f"\n📁 找到 {len(image_files)} 張影像")

    # 詢問間距設定
    spacing = 0
    try:
        print("\n🎨 影像間距設定:")
        spacing_input = input("請輸入影像之間的間距（像素，0=無間距，直接按Enter使用0）: ").strip()
        if spacing_input:
            spacing = int(spacing_input)
            print(f"✅ 使用間距: {spacing} 像素")
        else:
            print("✅ 無間距拼接")
    except (EOFError, KeyboardInterrupt):
        print("\n⚠️ 使用預設設定（無間距）")
    except ValueError:
        print("⚠️ 輸入無效，使用無間距")

    # 準備影像路徑
    image_paths = [os.path.join(input_dir, f) for f in image_files]
    output_path = os.path.join(output_dir, "horizontal_stitch.jpg")

    # 執行拼接
    print("\n" + "=" * 60)
    success = horizontal_stitch(image_paths, output_path, spacing)

    print("\n" + "=" * 60)
    if success:
        print("🎉 拼接成功！")
    else:
        print("❌ 拼接失敗")

    print("\n🌟 處理完成！")


if __name__ == "__main__":
    main()
