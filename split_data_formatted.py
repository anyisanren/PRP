import os
import shutil
import random
from tqdm import tqdm

# ================= 配置文件 =================

# 1. 源数据根目录
SOURCE_ROOT = r'D:\download\PRP\PRP\assets'

# 2. 目标输出目录 (将生成 train, val, test 文件夹)
TARGET_ROOT = r'D:\download\PRP\PRP\data\dataset'

# 3. 类别映射配置
CLASS_MAP = {
    'with_lid': 'class_withlid',
    'without_lid': 'class_withoutlid'
}

# 4. 划分比例配置 (8:1:1)
# 验证集占 10% (0.1)
VAL_RATIO = 0.1
# 测试集占 10% (0.1)
TEST_RATIO = 0.1
# 剩下的 80% 自动归为训练集

SEED = 42  # 随机种子

# ===========================================

def safe_makedirs(path):
    if not os.path.exists(path):
        os.makedirs(path)

def main():
    # 设置随机种子
    random.seed(SEED)

    # 检查源目录
    if not os.path.exists(SOURCE_ROOT):
        print(f"[错误] 源目录不存在: {SOURCE_ROOT}")
        return

    print(f"准备从 {SOURCE_ROOT} 划分数据到 {TARGET_ROOT}")
    print(f"目标比例 -> 验证集: {VAL_RATIO}, 测试集: {TEST_RATIO}, 训练集: {1 - VAL_RATIO - TEST_RATIO:.1f}")

    total_copied = 0

    for src_folder_name, target_class_name in CLASS_MAP.items():
        src_path = os.path.join(SOURCE_ROOT, src_folder_name)

        if not os.path.exists(src_path):
            print(f"[警告] 源类别文件夹不存在，跳过: {src_path}")
            continue

        # 获取该类别下所有图片文件
        valid_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
        all_files = [f for f in os.listdir(src_path) if f.lower().endswith(valid_exts)]

        # 打乱顺序
        random.shuffle(all_files)

        # 计算切分点
        num_total = len(all_files)
        num_val = int(num_total * VAL_RATIO)       # 10%
        num_test = int(num_total * TEST_RATIO)     # 10%
        num_train = num_total - num_val - num_test # 剩下的归训练集 (80%)

        # 列表切片 (切分成三份)
        # 1. 取出验证集
        val_files = all_files[:num_val]
        # 2. 取出测试集 (从 num_val 开始，取 num_test 个)
        test_files = all_files[num_val : num_val + num_test]
        # 3. 取出训练集 (剩下的)
        train_files = all_files[num_val + num_test:]

        print(f"\n正在处理类别: {src_folder_name} -> {target_class_name}")
        print(f"  - 总数量: {num_total}")
        print(f"  - 训练集: {num_train}")
        print(f"  - 验证集: {num_val}")
        print(f"  - 测试集: {num_test}")

        # 定义任务列表: (文件列表, 目标子集名称)
        tasks = [
            (train_files, 'train'),
            (val_files, 'val'),
            (test_files, 'test')  # 新增了 test 任务
        ]

        for file_list, subset in tasks:
            # 构建目标目录: .../data/dataset/test/class_withlid
            # 这里 subset 会依次变成 'train', 'val', 'test'
            dest_dir = os.path.join(TARGET_ROOT, subset, target_class_name)
            safe_makedirs(dest_dir)

            # 复制文件
            for filename in tqdm(file_list, desc=f"    复制到 {subset}"):
                src_file = os.path.join(src_path, filename)
                dst_file = os.path.join(dest_dir, filename)
                shutil.copy2(src_file, dst_file)
                total_copied += 1

    print("\n" + "=" * 30)
    print(f"处理完成！共复制 {total_copied} 个文件。")
    print(f"数据已准备好，包含 train, val, test 文件夹: {os.path.abspath(TARGET_ROOT)}")
    print("=" * 30)

if __name__ == '__main__':
    main()