"""
题目一：图像二值化与大津法
功能：
  1. 将彩色图像转换为灰度图像，并使用固定阈值进行二值化
  2. 手动实现大津法（Otsu's Method），求取最优阈值
  3. 与 OpenCV 内置大津法进行逐像素对比
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt


def manual_otsu(gray_image):
    """
    手动实现大津法（Otsu's Method）。

    原理：
      遍历所有可能的阈值 t (0~255)，将像素分为前景和背景两类，
      计算类间方差 σ²_between = w0 * w1 * (μ0 - μ1)²，
      选择使类间方差最大的阈值作为最优阈值。

    参数：
      gray_image: 输入灰度图像，numpy 数组，dtype 为 uint8

    返回：
      best_threshold: 最优阈值（int）
      binary_image:   二值化结果图像，numpy 数组，dtype 为 uint8
    """

    # ================================================================
    # [Workspace]
    # ================================================================

    return best_threshold, binary_image


def main():
    # ================================================================
    # 1. 读取图像并转换为灰度图
    # ================================================================
    img_bgr = cv2.imread("Campus.jpg")
    if img_bgr is None:
        print("错误：无法读取图像文件 Campus.jpg，请确认文件路径。")
        return

    # 将 BGR 彩色图像转换为灰度图像
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # ================================================================
    # 2. 使用固定阈值进行二值化
    # ================================================================
    # 请手动设置任意阈值，作为简单二值化的分割点

    # ================================================================
    # [Workspace]
    # ================================================================

    print(f"固定阈值二值化：阈值 = {fixed_threshold}")

    # ================================================================
    # 3. 手动实现大津法
    # ================================================================
    manual_thresh, binary_manual = manual_otsu(gray)
    print(f"手动大津法：最优阈值 = {manual_thresh}")

    # ================================================================
    # 4. OpenCV 内置大津法
    # ================================================================
    # cv2.THRESH_OTSU 会自动计算最优阈值，第二个参数（阈值）被忽略

    # ================================================================
    # [Workspace]
    # ================================================================

    print(f"OpenCV 大津法：最优阈值 = {opencv_thresh}")

    # ================================================================
    # 5. 逐像素对比手动实现与 OpenCV 的结果
    # ================================================================
    # 计算两幅二值图像之间不一致的像素数量
    diff = cv2.absdiff(binary_manual, binary_opencv)
    diff_count = np.count_nonzero(diff)
    total_pixels = gray.size
    print(f"逐像素对比：不一致像素数 = {diff_count} / {total_pixels} "
          f"({diff_count / total_pixels * 100:.4f}%)")

    # ================================================================
    # 6. 结果可视化
    # ================================================================
    # 将 BGR 转换为 RGB 以供 Matplotlib 正确显示
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # 原始彩色图像
    axes[0, 0].imshow(img_rgb)
    axes[0, 0].set_title("Original Image")
    axes[0, 0].axis("off")

    # 灰度图像
    axes[0, 1].imshow(gray, cmap="gray")
    axes[0, 1].set_title("Grayscale Image")
    axes[0, 1].axis("off")

    # 固定阈值二值化
    axes[0, 2].imshow(binary_fixed, cmap="gray")
    axes[0, 2].set_title(f"Fixed Threshold (T={fixed_threshold})")
    axes[0, 2].axis("off")

    # 手动大津法结果
    axes[1, 0].imshow(binary_manual, cmap="gray")
    axes[1, 0].set_title(f"Manual Otsu (T={manual_thresh})")
    axes[1, 0].axis("off")

    # OpenCV 大津法结果
    axes[1, 1].imshow(binary_opencv, cmap="gray")
    axes[1, 1].set_title(f"OpenCV Otsu (T={int(opencv_thresh)})")
    axes[1, 1].axis("off")

    # 差异图（白色像素表示两者不一致的位置）
    axes[1, 2].imshow(diff, cmap="gray")
    axes[1, 2].set_title(f"Difference (diff pixels: {diff_count})")
    axes[1, 2].axis("off")

    plt.suptitle("Task 1: Image Binarization & Otsu's Method", fontsize=16)
    plt.tight_layout()
    plt.savefig("task1_result.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("结果已保存至 task1_result.png")


if __name__ == "__main__":
    main()
