"""
题目二：中值滤波去噪
功能：
  1. 对 Lenna 图像添加椒盐噪声
  2. 手动实现中值滤波算法(不调用 cv2.medianBlur)
  3. 使用 PSNR 和 SSIM 评估去噪效果
  4. 与 OpenCV 的 cv2.medianBlur 进行对比
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim


def add_salt_and_pepper_noise(image, density=0.05):
    """
    向图像添加椒盐噪声。

    原理：
      随机选取一定比例的像素,将其设为 0(胡椒/黑点)或 255(盐/白点)。

    参数：
      image:   输入图像,numpy 数组
      density: 噪声密度(0~1),表示被噪声污染的像素比例

    返回：
      noisy_image: 添加噪声后的图像
    """
    noisy_image = image.copy()
    total_pixels = image.size

    # 计算需要添加的椒噪声和盐噪声的像素数量(各占一半)
    num_salt = int(total_pixels * density / 2)
    num_pepper = int(total_pixels * density / 2)

    # 添加盐噪声(白色,值为 255)
    # 随机生成像素坐标
    salt_coords = [np.random.randint(0, dim, num_salt)
                   for dim in image.shape[:2]]
    noisy_image[salt_coords[0], salt_coords[1]] = 255

    # 添加胡椒噪声(黑色,值为 0)
    pepper_coords = [np.random.randint(0, dim, num_pepper)
                     for dim in image.shape[:2]]
    noisy_image[pepper_coords[0], pepper_coords[1]] = 0

    return noisy_image


def manual_median_filter(image, kernel_size=3):
    """
    手动实现中值滤波。

    原理：
      对图像中每个像素,取其以该像素为中心、大小为 kernel_size × kernel_size
      的邻域窗口内所有像素值,计算中值,并将该中值作为输出像素值。
      边界处使用零填充(zero-padding)。

    参数：
      image:       输入灰度图像,numpy 数组,dtype 为 uint8
      kernel_size: 滤波窗口大小(奇数),默认为 3

    返回：
      filtered_image: 中值滤波后的图像
    """
    h, w = image.shape[:2]
    pad = kernel_size // 2
    padded = np.pad(image, pad, mode='constant', constant_values=0)
    filtered_image = np.zeros_like(image)
    
    for i in range(h):
        for j in range(w):
            window = padded[i:i + kernel_size, j:j + kernel_size]
            filtered_image[i, j] = np.median(window)

    return filtered_image


def compute_psnr(original, processed):
    """
    计算峰值信噪比(PSNR)。

    公式：
      MSE = (1/N) * Σ(original - processed)²
      PSNR = 10 * log10(MAX² / MSE)
    其中 MAX 为像素最大值(对 uint8 图像为 255)。

    参数：
      original:  原始图像
      processed: 处理后的图像

    返回：
      psnr_value: PSNR 值(单位：dB)
    """
    mse = np.mean((original.astype(np.float64) -
                  processed.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    psnr_value = 10 * np.log10(255.0 ** 2 / mse)
    return psnr_value


def compute_ssim(original, processed):
    """
    计算结构相似性指数(SSIM)。

    使用 scikit-image 提供的 ssim 函数进行计算。

    参数：
      original:  原始图像
      processed: 处理后的图像

    返回：
      ssim_value: SSIM 值(范围 0~1,越接近 1 表示越相似)
    """
    # channel_axis 参数指定通道所在轴(彩色图像为 -1,灰度图像不设置)
    if len(original.shape) == 3:
        ssim_value = ssim(original, processed, channel_axis=-1)
    else:
        ssim_value = ssim(original, processed)
    return ssim_value


def main():
    # ================================================================
    # 1. 读取原始图像
    # ================================================================
    img = cv2.imread("Lenna.png")
    if img is None:
        print("错误：无法读取图像文件 Lenna.png,请确认文件路径。")
        return

    # 转换为灰度图像进行处理(也可保留彩色,此处使用灰度以简化演示)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    print(f"图像尺寸：{gray.shape}")

    # ================================================================
    # 2. 添加椒盐噪声
    # ================================================================

    noise_density = 0.05
    noisy = add_salt_and_pepper_noise(gray, density=noise_density)
    print(f"已添加椒盐噪声,噪声密度 = {noise_density}")

    # 计算含噪图像的 PSNR 和 SSIM(作为基准)
    psnr_noisy = compute_psnr(gray, noisy)
    ssim_noisy = compute_ssim(gray, noisy)
    print(f"含噪图像 -> PSNR: {psnr_noisy:.2f} dB, SSIM: {ssim_noisy:.4f}")

    # ================================================================
    # 3. 手动中值滤波
    # ================================================================
    kernel_size = 3
    print(f"正在执行手动中值滤波(窗口大小 {kernel_size}x{kernel_size})...")
    filtered_manual = manual_median_filter(noisy, kernel_size=kernel_size)

    # 计算手动中值滤波后的 PSNR 和 SSIM
    psnr_manual = compute_psnr(gray, filtered_manual)
    ssim_manual = compute_ssim(gray, filtered_manual)
    print(f"手动中值滤波 -> PSNR: {psnr_manual:.2f} dB, SSIM: {ssim_manual:.4f}")

    # ================================================================
    # 4. OpenCV 中值滤波(对比)
    # ================================================================

    filtered_opencv = cv2.medianBlur(noisy, kernel_size)

    # 计算 OpenCV 中值滤波后的 PSNR 和 SSIM
    psnr_opencv = compute_psnr(gray, filtered_opencv)
    ssim_opencv = compute_ssim(gray, filtered_opencv)
    print(
        f"OpenCV 中值滤波 -> PSNR: {psnr_opencv:.2f} dB, SSIM: {ssim_opencv:.4f}")

    # ================================================================
    # 5. 输出对比表格
    # ================================================================
    print("\n" + "=" * 55)
    print(f"{'方法':<20} {'PSNR (dB)':<15} {'SSIM':<15}")
    print("-" * 55)
    print(f"{'含噪图像':<20} {psnr_noisy:<15.2f} {ssim_noisy:<15.4f}")
    print(f"{'手动中值滤波':<20} {psnr_manual:<15.2f} {ssim_manual:<15.4f}")
    print(f"{'OpenCV 中值滤波':<20} {psnr_opencv:<15.2f} {ssim_opencv:<15.4f}")
    print("=" * 55)

    # ================================================================
    # 6. 结果可视化
    # ================================================================
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    # 原始图像
    axes[0].imshow(gray, cmap="gray")
    axes[0].set_title("Original")
    axes[0].axis("off")

    # 含噪图像
    axes[1].imshow(noisy, cmap="gray")
    axes[1].set_title(f"Noisy\nPSNR={psnr_noisy:.2f}dB, SSIM={ssim_noisy:.4f}")
    axes[1].axis("off")

    # 手动中值滤波结果
    axes[2].imshow(filtered_manual, cmap="gray")
    axes[2].set_title(
        f"Manual Median Filter\nPSNR={psnr_manual:.2f}dB, SSIM={ssim_manual:.4f}")
    axes[2].axis("off")

    # OpenCV 中值滤波结果
    axes[3].imshow(filtered_opencv, cmap="gray")
    axes[3].set_title(
        f"OpenCV Median Filter\nPSNR={psnr_opencv:.2f}dB, SSIM={ssim_opencv:.4f}")
    axes[3].axis("off")

    plt.suptitle("Task 2: Median Filter Denoising", fontsize=16)
    plt.tight_layout()
    plt.savefig("task2_result.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("结果已保存至 task2_result.png")


if __name__ == "__main__":
    main()
