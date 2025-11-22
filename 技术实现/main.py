"""
主程序
整合数据加载、预处理、特征提取和分类模块
"""
import os
import sys
# 设置Windows控制台编码为UTF-8，解决中文乱码问题
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')
    os.environ['PYTHONIOENCODING'] = 'utf-8'

import numpy as np
import cv2
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import argparse
from typing import Optional

from data_loader import DataLoader
from preprocessing import ImagePreprocessor
from feature_extractor import FeatureExtractor
from classifier import HandwritingClassifier, EnsembleClassifier
from visualizer import (
    ProgressVisualizer, ImagePreview, StatisticsDisplay, 
    ConsoleUI, RealTimeMonitor
)
from data_cache import DataCache


def main(max_samples: Optional[int] = None, enable_preview: bool = False, use_cache: bool = True):
    """主函数"""
    # 初始化UI和监控器
    # 这是一个命令行程序，使用增强的可视化输出（进度条、表格、统计信息、结果图表）
    ui = ConsoleUI()
    monitor = RealTimeMonitor(enable_preview=enable_preview)
    
    ui.print_header("笔迹鉴别系统", "=", 70)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    if enable_preview:
        ui.print_info("✓ 实时预览窗口已启用，将显示图像处理过程")
    else:
        ui.print_info("程序将在命令行中显示详细的进度和统计信息")
    
    try:
        # 1. 数据加载
        ui.print_step(1, 5, "数据加载")
        monitor.start_stage("数据加载")
        
        data_root = "预实验样本"
        loader = DataLoader(data_root)
        
        # 显示数据统计
        stats = loader.get_statistics()
        stats_display = StatisticsDisplay()
        stats_display.print_stats(stats, "数据统计")
        
        # 加载所有数据（带进度条）
        ui.print_info("正在加载图片...")
        images, labels, filenames = loader.load_all_data()
        
        if len(images) == 0:
            ui.print_error("未找到任何图片数据！请检查数据路径。")
            return
        
        ui.print_success(f"成功加载 {len(images)} 张图片")
        
        total_samples = len(images)
        if max_samples is not None:
            if max_samples <= 0:
                ui.print_error("参数 --max-samples 必须为正数。")
                return
            if max_samples < 6:
                ui.print_warning("快速模式样本太少，可能导致模型训练失败。建议设置为至少 6。")
            if max_samples < total_samples:
                ui.print_warning(f"快速测试模式：仅使用 {max_samples} / {total_samples} 个样本进行演示。")
                data = list(zip(images, labels, filenames))
                rng = np.random.default_rng(42)
                real_data = [item for item in data if item[1] == 0]
                forged_data = [item for item in data if item[1] == 1]
                
                if not real_data or not forged_data:
                    ui.print_error("数据集中缺少某一类别，无法进行分类。")
                    return
                
                rng.shuffle(real_data)
                rng.shuffle(forged_data)
                
                half = max_samples // 2
                target_real = min(len(real_data), max(2, half))
                target_forged = min(len(forged_data), max(2, max_samples - target_real))
                
                selected = real_data[:target_real] + forged_data[:target_forged]
                
                if len(selected) < max_samples:
                    remaining_pool = real_data[target_real:] + forged_data[target_forged:]
                    rng.shuffle(remaining_pool)
                    selected.extend(remaining_pool[:max_samples - len(selected)])
                
                if not selected:
                    ui.print_error("快速模式下未能选取有效样本，请调整 --max-samples 参数。")
                    return
                
                selected = selected[:min(max_samples, len(selected))]
                images, labels, filenames = zip(*selected)
                images = list(images)
                labels = list(labels)
                filenames = list(filenames)
                
                label_counts = {lbl: labels.count(lbl) for lbl in set(labels)}
                if len(label_counts) < 2 or any(count < 2 for count in label_counts.values()):
                    ui.print_error("快速模式样本不足以覆盖两个类别，请增大 --max-samples 参数。")
                    return
                
                ui.print_info(f"快速模式类别分布：真实 {label_counts.get(0,0)}，模仿 {label_counts.get(1,0)}")
            else:
                ui.print_info("样本数量小于或等于 --max-samples，使用全部数据。")
        
        total_samples = len(images)
        ui.print_info(f"本次使用的样本总数: {total_samples}")
        
        # 准备数据信息用于缓存
        data_info = {
            'data_root': data_root,
            'total_samples': total_samples,
            'max_samples': max_samples
        }
        
        # 初始化缓存管理器
        cache = DataCache()
        
        # 尝试从缓存加载预处理数据
        skip_preprocessing = False
        if use_cache:
            cached_data = cache.load_processed_data(data_info)
            
            if cached_data is not None:
                processed_images, original_grays, labels, filenames = cached_data
                ui.print_success(f"✓ 成功加载 {len(processed_images)} 张预处理后的图片")
                ui.print_info("跳过预处理步骤，直接使用缓存数据")
                skip_preprocessing = True
        else:
            ui.print_info("缓存功能已禁用，将重新进行预处理")
        
        monitor.end_stage("数据加载")
        
        # 如果使用缓存，跳过预览（因为原始图片不在内存中）
        if not skip_preprocessing:
            # 准备预览图片（如果启用了预览窗口）
            if enable_preview:
                preview_images = []
                preview_count = min(6, len(images))
                for i in range(preview_count):
                    img_type = "real" if labels[i] == 0 else "forged"
                    preview_images.append((images[i], filenames[i].split('/')[-1], img_type))
                monitor.update_preview(preview_images, "原始图片")
            else:
                # 显示数据预览信息（文本形式）
                ui.print_info(f"数据预览：")
                preview_count = min(5, len(images))
                for i in range(preview_count):
                    img_type = "真实" if labels[i] == 0 else "模仿"
                    filename = filenames[i].split('/')[-1]
                    ui.print_info(f"  [{i+1}] {filename} ({img_type})")
                if len(images) > preview_count:
                    ui.print_info(f"  ... 还有 {len(images) - preview_count} 张图片")
        
        # 2. 图像预处理
        if not skip_preprocessing:
            ui.print_step(2, 5, "图像预处理")
            monitor.start_stage("图像预处理")
            
            preprocessor = ImagePreprocessor()
            processed_images = []
            original_grays = []
            
            # 使用进度条
            with ProgressVisualizer(len(images), "预处理图片") as pbar:
                for i, img in enumerate(images):
                    # 预处理
                    processed = preprocessor.preprocess(img)
                    processed_images.append(processed)
                    
                    # 保存原始灰度图用于特征提取
                    gray = preprocessor.to_grayscale(img)
                    original_grays.append(gray)
                    
                    # 更新进度条
                    pbar.update(1, f"当前: {filenames[i].split('/')[-1]}")
                    
                    # 更新预览窗口（如果启用）
                    if enable_preview and (i + 1) % 10 == 0:
                        preview_imgs = []
                        for j in range(min(6, i + 1)):
                            if j < len(processed_images):
                                img_type = "real" if labels[j] == 0 else "forged"
                                preview_imgs.append((
                                    processed_images[j], 
                                    filenames[j].split('/')[-1], 
                                    img_type
                                ))
                        monitor.update_preview(preview_imgs, "预处理后")
            
            ui.print_success(f"预处理完成，共处理 {len(processed_images)} 张图片")
            
            # 保存预处理数据到缓存
            if use_cache:
                cache.save_processed_data(processed_images, original_grays, labels, filenames, data_info)
            
            monitor.end_stage("图像预处理")
        else:
            ui.print_step(2, 5, "图像预处理（已跳过，使用缓存）")
        
        # 3. 特征提取
        ui.print_step(3, 5, "特征提取")
        monitor.start_stage("特征提取")
        
        extractor = FeatureExtractor()
        features_list = []
        
        # 使用进度条
        with ProgressVisualizer(len(processed_images), "提取特征") as pbar:
            for i, (processed, gray) in enumerate(zip(processed_images, original_grays)):
                features = extractor.extract_all_features(processed, gray)
                features_list.append(features)
                
                # 更新进度条
                pbar.update(1, f"特征维度: {len(features)}")
    
        # 转换为特征矩阵
        feature_vectors = np.array([extractor.features_to_vector(f) for f in features_list])
        labels = np.array(labels)
        
        # 验证数组大小一致性
        if len(feature_vectors) != len(labels):
            ui.print_error(f"数据不一致！特征向量数量({len(feature_vectors)}) != 标签数量({len(labels)})")
            return
        
        ui.print_success("特征提取完成")
        feature_stats = {
            '特征维度': feature_vectors.shape[1],
            '样本数量': len(labels),
            '特征类别数': len(features_list[0])
        }
        stats_display.print_stats(feature_stats, "特征信息")
        
        # 显示特征名称（表格形式）
        feature_names = sorted(features_list[0].keys())
        rows = [[i+1, name] for i, name in enumerate(feature_names)]
        ui.print_table(['序号', '特征名称'], rows, "提取的特征类别")
        
        monitor.end_stage("特征提取")
        
        # 4. 分类
        ui.print_step(4, 5, "模型训练与评估")
        monitor.start_stage("模型训练")
        
        # 尝试多种分类器
        classifiers_to_test = ['svm', 'rf', 'gb', 'lr', 'knn']
        results_summary = []
        
        ui.print_info("开始训练多个分类器...")
        
        for clf_type in classifiers_to_test:
            ui.print_info(f"训练 {clf_type.upper()} 分类器...")
            classifier = HandwritingClassifier(classifier_type=clf_type)
            
            # 训练
            results = classifier.train(feature_vectors, labels, test_size=0.2)
            
            # 交叉验证
            cv_results = classifier.cross_validate(feature_vectors, labels, cv=5)
            
            ui.print_success(
                f"{clf_type.upper()} - 准确率: {results['test_accuracy']:.4f} | "
                f"交叉验证: {cv_results['cv_mean']:.4f}±{cv_results['cv_std']:.4f}"
            )
            
            results_summary.append({
                'classifier': clf_type.upper(),
                'test_accuracy': results['test_accuracy'],
                'cv_mean': cv_results['cv_mean'],
                'cv_std': cv_results['cv_std'],
                'precision': results['test_precision'],
                'recall': results['test_recall'],
                'f1': results['test_f1'],
                'classifier_obj': classifier,
                'results': results
            })
        
        # 集成分类器
        ui.print_info("训练集成分类器...")
        ensemble = EnsembleClassifier(['svm', 'rf', 'gb'])
        ensemble_results = ensemble.train(feature_vectors, labels, test_size=0.2)
        
        ui.print_success(
            f"ENSEMBLE - 准确率: {ensemble_results['test_accuracy']:.4f} | "
            f"精确率: {ensemble_results['test_precision']:.4f} | "
            f"F1: {ensemble_results['test_f1']:.4f}"
        )
        
        results_summary.append({
            'classifier': 'ENSEMBLE',
            'test_accuracy': ensemble_results['test_accuracy'],
            'cv_mean': ensemble_results['test_accuracy'],
            'cv_std': 0,
            'precision': ensemble_results['test_precision'],
            'recall': ensemble_results['test_recall'],
            'f1': ensemble_results['test_f1'],
            'classifier_obj': ensemble,
            'results': ensemble_results
        })
        
        monitor.end_stage("模型训练")
    
        # 5. 结果可视化
        ui.print_step(5, 5, "结果可视化与保存")
        monitor.start_stage("结果可视化")
        
        # 找到最佳分类器
        best_idx = np.argmax([r['test_accuracy'] for r in results_summary])
        best_classifier = results_summary[best_idx]
        
        ui.print_header("最佳分类器结果", "=", 70)
        ui.print_success(f"分类器: {best_classifier['classifier']}")
        ui.print_success(f"准确率: {best_classifier['test_accuracy']:.4f}")
        ui.print_success(f"精确率: {best_classifier['precision']:.4f}")
        ui.print_success(f"召回率: {best_classifier['recall']:.4f}")
        ui.print_success(f"F1分数: {best_classifier['f1']:.4f}")
        
        # 保存最佳模型
        model_dir = Path("models")
        model_dir.mkdir(exist_ok=True)
        model_path = model_dir / f"best_model_{best_classifier['classifier'].lower()}.pkl"
        best_classifier['classifier_obj'].save_model(str(model_path))
        ui.print_success(f"模型已保存: {model_path}")
    
        # 绘制结果对比图
        ui.print_info("正在生成结果图表...")
        fig = plt.figure(figsize=(16, 10))
        fig.suptitle('笔迹鉴别系统 - 实验结果对比', fontsize=16, fontweight='bold')
        
        # 子图1: 准确率对比
        ax1 = plt.subplot(2, 2, 1)
        classifiers = [r['classifier'] for r in results_summary]
        accuracies = [r['test_accuracy'] for r in results_summary]
        colors = ['#2ecc71' if i == best_idx else '#3498db' for i in range(len(classifiers))]
        bars = ax1.bar(classifiers, accuracies, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        ax1.set_ylabel('准确率', fontsize=12, fontweight='bold')
        ax1.set_title('各分类器准确率对比', fontsize=14, fontweight='bold')
        ax1.set_xticklabels(classifiers, rotation=45, ha='right')
        ax1.set_ylim([0, 1.1])
        ax1.grid(True, alpha=0.3, axis='y')
        for i, (bar, v) in enumerate(zip(bars, accuracies)):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                    f'{v:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # 子图2: 混淆矩阵
        ax2 = plt.subplot(2, 2, 2)
        cm = best_classifier['results']['test_cm']
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['真实', '模仿'], yticklabels=['真实', '模仿'],
                    ax=ax2, cbar_kws={'label': '数量'})
        ax2.set_ylabel('真实标签', fontsize=12, fontweight='bold')
        ax2.set_xlabel('预测标签', fontsize=12, fontweight='bold')
        ax2.set_title(f'{best_classifier["classifier"]} 混淆矩阵', fontsize=14, fontweight='bold')
        
        # 子图3: 各项指标对比
        ax3 = plt.subplot(2, 2, 3)
        metrics = ['precision', 'recall', 'f1']
        metric_labels = ['精确率', '召回率', 'F1分数']
        x = np.arange(len(classifiers))
        width = 0.25
        
        for i, (metric, label) in enumerate(zip(metrics, metric_labels)):
            values = [r[metric] for r in results_summary]
            ax3.bar(x + i*width, values, width, label=label, alpha=0.8, edgecolor='black', linewidth=1)
        
        ax3.set_xlabel('分类器', fontsize=12, fontweight='bold')
        ax3.set_ylabel('分数', fontsize=12, fontweight='bold')
        ax3.set_title('各分类器性能指标对比', fontsize=14, fontweight='bold')
        ax3.set_xticks(x + width)
        ax3.set_xticklabels(classifiers, rotation=45, ha='right')
        ax3.legend(loc='upper left')
        ax3.set_ylim([0, 1.1])
        ax3.grid(True, alpha=0.3, axis='y')
        
        # 子图4: 交叉验证结果
        ax4 = plt.subplot(2, 2, 4)
        cv_means = [r['cv_mean'] for r in results_summary]
        cv_stds = [r['cv_std'] for r in results_summary]
        bars = ax4.bar(classifiers, cv_means, yerr=cv_stds, capsize=5, 
                      color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        ax4.set_ylabel('交叉验证准确率', fontsize=12, fontweight='bold')
        ax4.set_title('5折交叉验证结果', fontsize=14, fontweight='bold')
        ax4.set_xticklabels(classifiers, rotation=45, ha='right')
        ax4.set_ylim([0, 1.1])
        ax4.grid(True, alpha=0.3, axis='y')
        for i, (bar, mean, std) in enumerate(zip(bars, cv_means, cv_stds)):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + std + 0.02,
                    f'{mean:.3f}±{std:.3f}', ha='center', va='bottom', 
                    fontsize=8, fontweight='bold')
        
        plt.tight_layout()
        
        # 保存图片
        output_dir = Path("results")
        output_dir.mkdir(exist_ok=True)
        result_path = output_dir / f"results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        plt.savefig(result_path, dpi=300, bbox_inches='tight')
        ui.print_success(f"结果图已保存: {result_path}")
        
        # 显示结果图表（这是主要的可视化输出）
        ui.print_info("正在显示结果图表...")
        try:
            plt.show(block=True)  # 阻塞模式，让用户查看结果
        except Exception as e:
            ui.print_warning(f"无法显示图表窗口: {e}")
            ui.print_info("结果图表已保存到文件，请查看 results/ 目录")
        
        # 保存详细结果报告
        report_path = output_dir / f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("笔迹鉴别系统 - 实验结果报告\n")
            f.write("="*60 + "\n\n")
            f.write(f"实验时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("数据统计:\n")
            f.write(f"  真实笔迹样本数: {stats['real_count']}\n")
            f.write(f"  模仿笔迹样本数: {stats['forged_count']}\n")
            f.write(f"  总样本数: {stats['total_count']}\n\n")
            
            f.write(f"特征维度: {feature_vectors.shape[1]}\n")
            f.write(f"特征列表:\n")
            for i, name in enumerate(feature_names, 1):
                f.write(f"  {i:2d}. {name}\n")
            f.write("\n")
            
            f.write("分类器性能对比:\n")
            f.write("-"*60 + "\n")
            f.write(f"{'分类器':<15} {'准确率':<10} {'精确率':<10} {'召回率':<10} {'F1分数':<10}\n")
            f.write("-"*60 + "\n")
            for r in results_summary:
                f.write(f"{r['classifier']:<15} {r['test_accuracy']:<10.4f} "
                       f"{r['precision']:<10.4f} {r['recall']:<10.4f} {r['f1']:<10.4f}\n")
            f.write("-"*60 + "\n\n")
            
            f.write(f"最佳分类器: {best_classifier['classifier']}\n")
            f.write(f"最佳准确率: {best_classifier['test_accuracy']:.4f}\n\n")
            
            f.write("混淆矩阵:\n")
            f.write(f"真实\\预测    真实    模仿\n")
            f.write(f"真实        {cm[0][0]:4d}    {cm[0][1]:4d}\n")
            f.write(f"模仿        {cm[1][0]:4d}    {cm[1][1]:4d}\n")
        
        ui.print_success(f"详细报告已保存: {report_path}")
        
        # 打印结果表格
        ui.print_table(
            ['分类器', '准确率', '精确率', '召回率', 'F1分数', '交叉验证'],
            [
                [
                    r['classifier'],
                    f"{r['test_accuracy']:.4f}",
                    f"{r['precision']:.4f}",
                    f"{r['recall']:.4f}",
                    f"{r['f1']:.4f}",
                    f"{r['cv_mean']:.4f}±{r['cv_std']:.4f}"
                ]
                for r in results_summary
            ],
            "分类器性能对比表"
        )
        
        monitor.end_stage("结果可视化")
        
        ui.print_header("任务完成！", "=", 70)
        print(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        ui.print_success("所有结果已保存到 results/ 目录")
        ui.print_info("结果图表窗口已打开，您可以查看可视化结果")
        ui.print_info("关闭图表窗口后程序将完全退出")
        
    except KeyboardInterrupt:
        ui.print_warning("用户中断了程序")
    except Exception as e:
        ui.print_error(f"发生错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # 关闭监控器
        monitor.close()
        print("\n程序结束。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="笔迹鉴别系统")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="快速测试模式，仅使用指定数量的样本进行演示（例如：--max-samples 40）"
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="启用实时预览窗口，显示图像处理过程（可能略微降低运行速度）"
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="不使用缓存，强制重新预处理（即使缓存存在）"
    )
    parser.add_argument(
        "--clear-cache",
        action="store_true",
        help="清除所有缓存文件"
    )
    args = parser.parse_args()
    
    # 清除缓存
    if args.clear_cache:
        cache = DataCache()
        cache.clear_cache()
        sys.exit(0)
    
    main(max_samples=args.max_samples, enable_preview=args.preview, use_cache=not args.no_cache)

