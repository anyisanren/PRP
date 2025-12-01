import json
import matplotlib.pyplot as plt
import os
import glob

# ================= 配置 =================
WORK_DIR = r'D:\download\PRP\PRP\work_dirs\resnet34_finetune\20251130_233055\vis_data'


# =======================================

def plot_curve():
    # 1. 自动寻找最新的 json 日志文件
    json_files = glob.glob(os.path.join(WORK_DIR, '*.json'))
    if not json_files:
        print(f"错误：在 {WORK_DIR} 下没找到 .json 日志文件！")
        return

    # 按时间排序，取最新的一个
    latest_log = max(json_files, key=os.path.getmtime)
    print(f"正在读取日志文件: {latest_log}")

    # 2. 解析数据
    train_steps = []
    train_losses = []

    val_epochs = []
    val_acc = []

    with open(latest_log, 'r') as f:
        for line in f:
            try:
                log_dict = json.loads(line)
            except:
                continue

            # 提取训练 Loss (iter 级别的日志)
            if 'loss' in log_dict:
                # 使用 epoch 或 iter 作为横坐标均可，这里用 step
                train_steps.append(log_dict.get('step', 0))
                train_losses.append(log_dict['loss'])

            # 提取验证 Accuracy (epoch 级别的日志)
            if 'accuracy/top1' in log_dict:
                val_epochs.append(log_dict.get('epoch', 0))
                val_acc.append(log_dict['accuracy/top1'])

    # 3. 开始画图
    plt.figure(figsize=(12, 5))

    # --- 左图：训练 Loss ---
    plt.subplot(1, 2, 1)
    plt.plot(train_steps, train_losses, label='Train Loss', color='blue')
    plt.xlabel('Steps (Iterations)')
    plt.ylabel('Loss')
    plt.title('Training Loss Curve')
    plt.legend()
    plt.grid(True)

    # --- 右图：验证 Accuracy ---
    plt.subplot(1, 2, 2)
    if val_epochs:
        plt.plot(val_epochs, val_acc, label='Val Top-1 Acc', color='green', marker='o')
        plt.xlabel('Epochs')
        plt.ylabel('Accuracy (%)')
        plt.title('Validation Accuracy Curve')
        plt.legend()
        plt.grid(True)
    else:
        plt.text(0.5, 0.5, 'No Validation Data Yet', ha='center')
        print("提示：暂时还没有验证集数据（通常第一个Epoch跑完才会有）")

    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    plot_curve()