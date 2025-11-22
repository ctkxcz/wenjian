"""
可视化模块
提供进度条、实时预览和友好的输出界面
"""
import sys
import time
from typing import Optional, List, Tuple
import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from tqdm import tqdm
import matplotlib
# 尝试使用交互式后端，如果失败则使用默认后端
try:
    matplotlib.use('TkAgg')
except:
    try:
        matplotlib.use('Qt5Agg')
    except:
        pass  # 使用默认后端


class ProgressVisualizer:
    """进度可视化器"""
    
    def __init__(self, total: int, desc: str = "处理中"):
        """
        初始化进度条
        
        Args:
            total: 总任务数
            desc: 描述文本
        """
        self.pbar = tqdm(total=total, desc=desc, 
                        bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]',
                        ncols=100)
        self.current = 0
    
    def update(self, n: int = 1, info: str = ""):
        """更新进度"""
        self.current += n
        if info:
            self.pbar.set_postfix_str(info)
        self.pbar.update(n)
    
    def close(self):
        """关闭进度条"""
        self.pbar.close()
    
    def __enter__(self):
        return self
    
    def __exit__(self, *args):
        self.close()


class ImagePreview:
    """图片预览窗口"""
    
    def __init__(self, max_preview: int = 6):
        """
        初始化预览窗口
        
        Args:
            max_preview: 最多显示的预览图片数量
        """
        self.max_preview = max_preview
        self.fig = None
        self.axes = None
        self.setup_figure()
    
    def setup_figure(self):
        """设置图形窗口"""
        try:
            plt.ion()  # 开启交互模式
            self.fig, self.axes = plt.subplots(2, 3, figsize=(15, 10))
            self.fig.suptitle('Handwriting Processing Preview', fontsize=16, fontweight='bold')
            try:
                self.fig.canvas.manager.set_window_title('Handwriting System - Preview')
            except:
                pass  # 某些后端可能不支持set_window_title
            
            # 初始化空图像
            for ax in self.axes.flat:
                ax.axis('off')
                ax.text(0.5, 0.5, 'Waiting...', 
                       ha='center', va='center', fontsize=12, color='gray')
            
            plt.tight_layout()
            plt.draw()
            plt.pause(0.01)  # 减少暂停时间，避免阻塞
        except Exception as e:
            # 如果无法创建窗口，静默失败
            self.fig = None
    
    def update_preview(self, images: List[Tuple[np.ndarray, str, str]], 
                      step_name: str = ""):
        """
        更新预览
        
        Args:
            images: 图片列表，每个元素为 (图像, 标题, 类型)
            step_name: 步骤名称
        """
        if self.fig is None:
            try:
                self.setup_figure()
            except:
                return  # 如果无法创建窗口，直接返回
        
        if self.fig is None:
            return
        
        try:
            # 更新标题
            if step_name:
                self.fig.suptitle(f'Preview - {step_name}', 
                                fontsize=16, fontweight='bold')
            
            # 显示图片
            for idx, (img, title, img_type) in enumerate(images[:self.max_preview]):
                ax = self.axes.flat[idx]
                ax.clear()
                ax.axis('off')
                
                if img is not None:
                    if len(img.shape) == 3:
                        # 彩色图像
                        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        ax.imshow(img_rgb)
                    else:
                        # 灰度图像
                        ax.imshow(img, cmap='gray')
                    
                    # 添加标题和类型标签
                    color = 'green' if img_type == 'real' else 'red'
                    ax.set_title(f'{title}\n[{img_type}]', 
                               fontsize=10, color=color, fontweight='bold')
                else:
                    ax.text(0.5, 0.5, 'No Image', ha='center', va='center')
            
            # 隐藏多余的子图
            for idx in range(len(images), self.max_preview):
                ax = self.axes.flat[idx]
                ax.clear()
                ax.axis('off')
            
            plt.tight_layout()
            plt.draw()
            plt.pause(0.001)  # 减少暂停时间，避免阻塞
        except Exception:
            pass  # 静默处理错误，避免影响主程序
    
    def close(self):
        """关闭窗口"""
        if self.fig is not None:
            plt.close(self.fig)
            self.fig = None


class StatisticsDisplay:
    """统计信息显示"""
    
    def __init__(self):
        """初始化统计显示"""
        self.stats_history = []
    
    def print_stats(self, stats: dict, title: str = "统计信息"):
        """
        打印统计信息
        
        Args:
            stats: 统计字典
            title: 标题
        """
        print(f"\n{'='*60}")
        print(f"  {title}")
        print(f"{'='*60}")
        
        for key, value in stats.items():
            if isinstance(value, float):
                print(f"  {key:30s}: {value:>10.4f}")
            else:
                print(f"  {key:30s}: {value:>10}")
        
        print(f"{'='*60}\n")
    
    def plot_stats(self, stats_list: List[dict], labels: List[str]):
        """
        绘制统计图表
        
        Args:
            stats_list: 统计信息列表
            labels: 标签列表
        """
        if not stats_list:
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # 子图1: 数据分布
        if 'real_count' in stats_list[0] and 'forged_count' in stats_list[0]:
            real_counts = [s.get('real_count', 0) for s in stats_list]
            forged_counts = [s.get('forged_count', 0) for s in stats_list]
            
            x = np.arange(len(labels))
            width = 0.35
            
            axes[0].bar(x - width/2, real_counts, width, label='真实笔迹', color='green', alpha=0.7)
            axes[0].bar(x + width/2, forged_counts, width, label='模仿笔迹', color='red', alpha=0.7)
            axes[0].set_xlabel('阶段')
            axes[0].set_ylabel('数量')
            axes[0].set_title('数据分布')
            axes[0].set_xticks(x)
            axes[0].set_xticklabels(labels, rotation=45)
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
        
        # 子图2: 处理速度
        if len(stats_list) > 1:
            times = [s.get('elapsed_time', 0) for s in stats_list]
            axes[1].plot(labels, times, marker='o', linewidth=2, markersize=8)
            axes[1].set_xlabel('阶段')
            axes[1].set_ylabel('耗时 (秒)')
            axes[1].set_title('处理时间')
            axes[1].grid(True, alpha=0.3)
            axes[1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.show()


class ConsoleUI:
    """控制台UI美化"""
    
    @staticmethod
    def print_header(text: str, char: str = "=", width: int = 70):
        """打印标题"""
        print("\n" + char * width)
        print(f"  {text:^{width-4}}")
        print(char * width)
    
    @staticmethod
    def print_step(step_num: int, total_steps: int, step_name: str):
        """打印步骤"""
        print(f"\n[{step_num}/{total_steps}] {step_name}")
        print("-" * 70)
    
    @staticmethod
    def print_success(message: str):
        """打印成功信息"""
        print(f"✓ {message}")
    
    @staticmethod
    def print_error(message: str):
        """打印错误信息"""
        print(f"✗ {message}")
    
    @staticmethod
    def print_info(message: str):
        """打印信息"""
        print(f"ℹ {message}")
    
    @staticmethod
    def print_warning(message: str):
        """打印警告"""
        print(f"⚠ {message}")
    
    @staticmethod
    def print_table(headers: List[str], rows: List[List], title: str = ""):
        """打印表格"""
        if title:
            print(f"\n{title}")
            print("-" * 70)
        
        # 计算列宽
        col_widths = [len(str(h)) for h in headers]
        for row in rows:
            for i, cell in enumerate(row):
                col_widths[i] = max(col_widths[i], len(str(cell)))
        
        # 打印表头
        header_str = " | ".join(str(h).ljust(w) for h, w in zip(headers, col_widths))
        print(header_str)
        print("-" * len(header_str))
        
        # 打印数据行
        for row in rows:
            row_str = " | ".join(str(cell).ljust(w) for cell, w in zip(row, col_widths))
            print(row_str)
        
        print()


class RealTimeMonitor:
    """实时监控器"""
    
    def __init__(self, enable_preview: bool = True):
        """
        初始化监控器
        
        Args:
            enable_preview: 是否启用预览窗口
        """
        self.enable_preview = enable_preview
        self.preview = ImagePreview() if enable_preview else None
        self.ui = ConsoleUI()
        self.start_time = time.time()
        self.stage_times = {}
    
    def start_stage(self, stage_name: str):
        """开始一个阶段"""
        self.stage_times[stage_name] = time.time()
        self.ui.print_info(f"开始: {stage_name}")
    
    def end_stage(self, stage_name: str):
        """结束一个阶段"""
        if stage_name in self.stage_times:
            elapsed = time.time() - self.stage_times[stage_name]
            self.ui.print_success(f"完成: {stage_name} (耗时: {elapsed:.2f}秒)")
    
    def update_preview(self, images: List[Tuple[np.ndarray, str, str]], 
                      step_name: str = ""):
        """更新预览"""
        if self.preview:
            self.preview.update_preview(images, step_name)
    
    def close(self):
        """关闭监控器"""
        if self.preview:
            self.preview.close()
        total_time = time.time() - self.start_time
        self.ui.print_info(f"总耗时: {total_time:.2f}秒")

