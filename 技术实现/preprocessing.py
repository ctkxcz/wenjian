"""
图像预处理模块
包括灰度化、二值化、去噪、归一化等操作
"""
import cv2
import numpy as np
from typing import Tuple, Optional


class ImagePreprocessor:
    """图像预处理器类"""
    
    def __init__(self):
        """初始化预处理器"""
        pass
    
    def to_grayscale(self, image: np.ndarray) -> np.ndarray:
        """
        转换为灰度图
        
        Args:
            image: 输入图像（BGR格式）
            
        Returns:
            灰度图像
        """
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image
    
    def denoise(self, image: np.ndarray, method: str = 'gaussian') -> np.ndarray:
        """
        图像去噪
        
        Args:
            image: 输入灰度图像
            method: 去噪方法 ('gaussian', 'median', 'bilateral')
            
        Returns:
            去噪后的图像
        """
        if method == 'gaussian':
            return cv2.GaussianBlur(image, (5, 5), 0)
        elif method == 'median':
            return cv2.medianBlur(image, 5)
        elif method == 'bilateral':
            return cv2.bilateralFilter(image, 9, 75, 75)
        else:
            return image
    
    def binarize(self, image: np.ndarray, method: str = 'adaptive') -> np.ndarray:
        """
        图像二值化
        
        Args:
            image: 输入灰度图像
            method: 二值化方法 ('adaptive', 'otsu', 'threshold')
            
        Returns:
            二值化图像
        """
        if method == 'adaptive':
            # 自适应阈值
            return cv2.adaptiveThreshold(
                image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV, 11, 2
            )
        elif method == 'otsu':
            # Otsu自动阈值
            _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            return binary
        else:
            # 固定阈值
            _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY_INV)
            return binary
    
    def remove_noise(self, binary_image: np.ndarray, 
                     min_area: int = 10) -> np.ndarray:
        """
        移除小噪声点
        
        Args:
            binary_image: 二值化图像
            min_area: 最小连通域面积
            
        Returns:
            去噪后的二值化图像
        """
        # 形态学操作去除小噪声
        kernel = np.ones((3, 3), np.uint8)
        cleaned = cv2.morphologyEx(binary_image, cv2.MORPH_CLOSE, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)
        
        # 移除小连通域
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
        
        result = np.zeros_like(cleaned)
        for i in range(1, num_labels):  # 跳过背景（标签0）
            if stats[i, cv2.CC_STAT_AREA] >= min_area:
                result[labels == i] = 255
        
        return result
    
    def normalize_size(self, image: np.ndarray, 
                      target_size: Optional[Tuple[int, int]] = None) -> np.ndarray:
        """
        归一化图像尺寸
        
        Args:
            image: 输入图像
            target_size: 目标尺寸 (width, height)，如果为None则保持宽高比缩放
            
        Returns:
            归一化后的图像
        """
        if target_size is None:
            # 保持宽高比，最长边缩放到512
            h, w = image.shape[:2]
            max_dim = max(h, w)
            scale = 512 / max_dim
            target_size = (int(w * scale), int(h * scale))
        
        return cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)
    
    def enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """
        增强对比度
        
        Args:
            image: 输入灰度图像
            
        Returns:
            对比度增强后的图像
        """
        # CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(image)
    
    def preprocess(self, image: np.ndarray, 
                   normalize: bool = True,
                   enhance: bool = True,
                   denoise_method: str = 'gaussian',
                   binarize_method: str = 'adaptive') -> np.ndarray:
        """
        完整的预处理流程
        
        Args:
            image: 输入图像（BGR格式）
            normalize: 是否归一化尺寸
            enhance: 是否增强对比度
            denoise_method: 去噪方法
            binarize_method: 二值化方法
            
        Returns:
            预处理后的二值化图像
        """
        # 1. 转换为灰度图
        gray = self.to_grayscale(image)
        
        # 2. 增强对比度
        if enhance:
            gray = self.enhance_contrast(gray)
        
        # 3. 去噪
        denoised = self.denoise(gray, method=denoise_method)
        
        # 4. 二值化
        binary = self.binarize(denoised, method=binarize_method)
        
        # 5. 移除小噪声
        cleaned = self.remove_noise(binary)
        
        # 6. 归一化尺寸
        if normalize:
            cleaned = self.normalize_size(cleaned)
        
        return cleaned

