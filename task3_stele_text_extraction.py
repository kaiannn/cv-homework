"""
题目三：石碑文字提取
功能：
  1. 对石碑图像进行预处理（灰度化、滤波）
  2. 二值化处理，提取文字区域
  3. 使用形态学操作优化二值化结果
  4. 检测并标注每个文字的边界框（Bounding Box）
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt


def preprocess(image):
    """
    图像预处理：灰度化 + 双边滤波降噪（保留边缘）。
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    filtered = cv2.bilateralFilter(gray, 9, 75, 75)
    return gray, filtered


def binarize(filtered_gray):
    """
    自适应阈值二值化，提取石碑上的暗色文字。
    使用自适应高斯阈值，适应石碑表面光照不均匀的情况。
    """
    binary = cv2.adaptiveThreshold(
        filtered_gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=15,
        C=8
    )
    return binary


def morphological_process(binary):
    """
    形态学操作优化二值化结果：
      1. 开运算去除小噪点
      2. 闭运算填充文字内部空隙
      3. 膨胀使文字笔画更完整
    """
    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open, iterations=1)

    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel_close, iterations=2)

    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    dilated = cv2.morphologyEx(closed, cv2.MORPH_DILATE, kernel_dilate, iterations=1)

    return opened, closed, dilated


def find_text_bboxes(morph_result, min_area=80, max_area=5000,
                     min_aspect=0.15, max_aspect=6.0):
    """
    在形态学处理后的二值图像上查找文字区域的边界框。
    通过面积和宽高比过滤非文字区域。
    """
    contours, _ = cv2.findContours(
        morph_result, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    bboxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        aspect_ratio = w / h if h > 0 else 0

        if min_area < area < max_area and min_aspect < aspect_ratio < max_aspect:
            bboxes.append((x, y, w, h))

    return bboxes


def draw_bboxes(image, bboxes, color=(0, 255, 0), thickness=2):
    """
    在图像上绘制边界框。
    """
    result = image.copy()
    for (x, y, w, h) in bboxes:
        cv2.rectangle(result, (x, y), (x + w, y + h), color, thickness)
    return result


def main():
    # ================================================================
    # 1. 读取原始图像
    # ================================================================
    img_bgr = cv2.imread("stele.jpg")
    if img_bgr is None:
        print("错误：无法读取图像文件 stele.jpg，请确认文件路径。")
        return

    print(f"图像尺寸：{img_bgr.shape[1]}x{img_bgr.shape[0]}")

    # ================================================================
    # 2. 预处理：灰度化 + 滤波
    # ================================================================
    gray, filtered = preprocess(img_bgr)
    print("预处理完成：灰度化 + 双边滤波")

    # ================================================================
    # 3. 二值化
    # ================================================================
    binary = binarize(filtered)
    print("自适应阈值二值化完成")

    # ================================================================
    # 4. 形态学操作优化
    # ================================================================
    opened, closed, dilated = morphological_process(binary)
    print("形态学操作完成：开运算 -> 闭运算 -> 膨胀")

    # ================================================================
    # 5. 文字区域检测与标注
    # ================================================================
    bboxes = find_text_bboxes(dilated)
    print(f"检测到 {len(bboxes)} 个文字区域")

    result = draw_bboxes(img_bgr, bboxes, color=(0, 255, 0), thickness=2)

    # ================================================================
    # 6. 结果可视化
    # ================================================================
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    result_rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    axes[0, 0].imshow(img_rgb)
    axes[0, 0].set_title("Original Image")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(gray, cmap="gray")
    axes[0, 1].set_title("Grayscale + Bilateral Filter")
    axes[0, 1].axis("off")

    axes[0, 2].imshow(binary, cmap="gray")
    axes[0, 2].set_title("Adaptive Threshold Binarization")
    axes[0, 2].axis("off")

    axes[1, 0].imshow(opened, cmap="gray")
    axes[1, 0].set_title("After Opening (Remove Noise)")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(dilated, cmap="gray")
    axes[1, 1].set_title("After Closing + Dilation")
    axes[1, 1].axis("off")

    axes[1, 2].imshow(result_rgb)
    axes[1, 2].set_title(f"Detected Text Regions ({len(bboxes)} boxes)")
    axes[1, 2].axis("off")

    plt.suptitle("Task 3: Stele Text Extraction", fontsize=16)
    plt.tight_layout()
    plt.savefig("task3_result.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("结果已保存至 task3_result.png")


if __name__ == "__main__":
    main()
