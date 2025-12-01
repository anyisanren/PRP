import os
import glob
import torch
import functools
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from tqdm import tqdm


from mmpretrain import ImageClassificationInferencer


# 强制让 torch.load 加载所有数据
torch.load = functools.partial(torch.load, weights_only=False)
# ===============================================================

# ================= 配置区域 =================
CONFIG_FILE = 'resnet34_finetune.py'
CHECKPOINT_DIR = 'work_dirs/resnet34_finetune'
TEST_ROOT = r'D:\download\PRP\PRP\data\dataset\test'


# ===========================================

def get_latest_checkpoint(checkpoint_dir):
    """自动寻找最新的 .pth 权重文件"""
    best_ckpts = glob.glob(os.path.join(checkpoint_dir, 'best_accuracy_top1_epoch_*.pth'))
    if best_ckpts:
        latest = max(best_ckpts, key=os.path.getmtime)
        print(f"[Info] 找到最佳权重: {os.path.basename(latest)}")
        return latest

    epoch_ckpts = glob.glob(os.path.join(checkpoint_dir, 'epoch_*.pth'))
    if epoch_ckpts:
        latest = max(epoch_ckpts, key=os.path.getmtime)
        print(f"[Info] 未找到best权重，使用最新epoch权重: {os.path.basename(latest)}")
        return latest

    raise FileNotFoundError(f"在 {checkpoint_dir} 中找不到任何 .pth 权重文件！")


def plot_confusion_matrix(y_true, y_pred, classes, save_path='confusion_matrix.png'):
    """绘制并保存混淆矩阵"""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"[Output] 混淆矩阵图表已保存至: {save_path}")


def main():
    # 1. 获取权重文件
    try:
        checkpoint_path = get_latest_checkpoint(CHECKPOINT_DIR)
    except Exception as e:
        print(e)
        return

    # 2. 初始化推理器 (替代原来的 init_model)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[Info] 正在加载模型到 {device} ...")

    try:
        # 使用 ImageClassificationInferencer，它是专门用于分类任务的推理器
        inferencer = ImageClassificationInferencer(
            model=CONFIG_FILE,
            pretrained=checkpoint_path,
            device=device
        )
    except Exception as e:
        print(f"[Error] 模型加载失败: {e}")
        return

    # 3. 准备数据
    target_classes = sorted(os.listdir(TEST_ROOT))
    print(f"[Info] 检测到测试集类别顺序: {target_classes}")

    class_map = {name: idx for idx, name in enumerate(target_classes)}

    y_true = []
    y_pred = []
    error_samples = []

    print("[Info] 开始在测试集上进行推理...")

    for class_folder in target_classes:
        class_path = os.path.join(TEST_ROOT, class_folder)
        if not os.path.isdir(class_path):
            continue

        true_label = class_map[class_folder]
        image_files = [f for f in os.listdir(class_path)
                       if f.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp'))]

        for img_file in tqdm(image_files, desc=f"Testing {class_folder}"):
            img_path = os.path.join(class_path, img_file)

            # 4. 执行推理 (替代原来的 inference_model)
            # inferencer 直接返回结果列表，我们取第一个
            result = inferencer(img_path)[0]

            # 获取预测结果
            # result 结构通常是: {'pred_scores': [...], 'pred_label': int, 'pred_class': str}
            pred_label = result['pred_label']

            y_true.append(true_label)
            y_pred.append(pred_label)

            # 记录错误样本
            if pred_label != true_label:
                error_samples.append((img_file, target_classes[true_label], target_classes[pred_label]))

    # 5. 计算指标
    acc = accuracy_score(y_true, y_pred)
    print("\n" + "=" * 40)
    print(f"测试集最终准确率 (Accuracy): {acc:.2%}")
    print("=" * 40)

    print("\n详细分类报告:")
    # 防止只有一类数据导致报错
    if len(set(y_true)) > 1:
        print(classification_report(y_true, y_pred, target_names=target_classes, zero_division=0))
    else:
        print("注意：测试集中只包含单一类别，无法生成完整的分类报告。")

    # 6. 绘制混淆矩阵
    # 防止混淆矩阵画图报错（如果所有预测都一样）
    try:
        plot_confusion_matrix(y_true, y_pred, target_classes, save_path='test_result_matrix.png')
    except Exception as e:
        print(f"[Warning] 无法绘制混淆矩阵: {e}")

    # 7. 打印错误样本
    if error_samples:
        print(f"\n[Analysis] 共发现 {len(error_samples)} 个错误样本。")
        print("前 10 个错误样本 (文件名 | 真实 | 预测):")
        for item in error_samples[:10]:
            print(f"  - {item[0]} | True: {item[1]} | Pred: {item[2]}")
    else:
        print("\n[Analysis] 恭喜！模型在测试集上全对！")


if __name__ == '__main__':
    main()