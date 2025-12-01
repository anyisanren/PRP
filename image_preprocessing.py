import cv2
import numpy as np
import os

# ================= 配置区域 =================
# 请确保路径正确 (注意前面加 r)
INPUT_DIR = r'D:\download\PRP\PRP\assets\sampled_frames'
OUTPUT_DIR = r'D:\download\PRP\PRP\assets\new'

CROP_SIZE = 256  # 截取大小
MIN_AREA = 50  # 最小连通区域面积


# ===========================================

def safe_crop_center(img, x, y, crop_size):
    h, w = img.shape[:2]
    half_size = crop_size // 2

    x1 = int(x - half_size)
    y1 = int(y - half_size)
    x2 = x1 + crop_size
    y2 = y1 + crop_size

    if len(img.shape) == 3:
        canvas = np.zeros((crop_size, crop_size, 3), dtype=np.uint8)
    else:
        canvas = np.zeros((crop_size, crop_size), dtype=np.uint8)

    src_x1 = max(0, x1)
    src_y1 = max(0, y1)
    src_x2 = min(w, x2)
    src_y2 = min(h, y2)

    if src_x2 <= src_x1 or src_y2 <= src_y1:
        return canvas

    dst_x1 = max(0, -x1)
    dst_y1 = max(0, -y1)
    copy_w = src_x2 - src_x1
    copy_h = src_y2 - src_y1

    canvas[dst_y1:dst_y1 + copy_h, dst_x1:dst_x1 + copy_w] = img[src_y1:src_y2, src_x1:src_x2]
    return canvas


def is_overlapping(box1, box2):
    x_left = max(box1[0], box2[0])
    y_top = max(box1[1], box2[1])
    x_right = min(box1[2], box2[2])
    y_bottom = min(box1[3], box2[3])
    if x_right > x_left and y_bottom > y_top:
        return True
    return False


def process_dataset():
    # 检查输入路径
    if not os.path.exists(INPUT_DIR):
        print(f"[错误] 输入文件夹不存在: {INPUT_DIR}")
        return

    img_out_dir = os.path.join(OUTPUT_DIR, 'images')
    mask_out_dir = os.path.join(OUTPUT_DIR, 'masks')
    os.makedirs(img_out_dir, exist_ok=True)
    os.makedirs(mask_out_dir, exist_ok=True)

    # 1. 获取所有文件并过滤出 Mask
    all_files = os.listdir(INPUT_DIR)
    # 只要文件名包含 "_mask" 且不是文件夹，就认为是 mask
    mask_files = [f for f in all_files if '_mask' in f and os.path.isfile(os.path.join(INPUT_DIR, f))]

    print(f"在文件夹中找到 {len(mask_files)} 个 Mask 文件。")

    total_crops = 0

    for mask_filename in mask_files:
        mask_path = os.path.join(INPUT_DIR, mask_filename)

        # 2. 智能推导原图文件名
        # 分离文件名和后缀: "abc_color_mask.png" -> name="abc_color_mask", ext=".png"
        name_part, ext_part = os.path.splitext(mask_filename)

        # 去掉 "_mask" 得到原图的 base name: "abc_color"
        base_name_no_mask = name_part.replace('_mask', '')

        # 尝试匹配常见的图片后缀
        possible_exts = ['.png', '.jpg', '.jpeg', '.bmp', '.tif']
        image_path = None

        for ext in possible_exts:
            # 尝试 1: 原图后缀和 Mask 不一样 (例如 mask是png, 原图是jpg)
            guess_path = os.path.join(INPUT_DIR, base_name_no_mask + ext)
            if os.path.exists(guess_path):
                image_path = guess_path
                break

            # 尝试 2: 大写后缀
            guess_path = os.path.join(INPUT_DIR, base_name_no_mask + ext.upper())
            if os.path.exists(guess_path):
                image_path = guess_path
                break

        if image_path is None:
            print(f"[跳过] 找不到对应的原图。Mask: {mask_filename} -> 尝试寻找: {base_name_no_mask}.[png/jpg/...]")
            continue

        # print(f"正在处理: {os.path.basename(image_path)}") # 调试用，若刷屏可注释掉

        # 3. 读取图像
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        image = cv2.imread(image_path)

        if mask is None:
            print(f"[错误] Mask文件损坏: {mask_filename}")
            continue
        if image is None:
            print(f"[错误] 原图文件损坏: {os.path.basename(image_path)}")
            continue

        # 4. 连通区域分析与切图 (保持之前的逻辑)
        ret, binary_mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask, connectivity=8,
                                                                                ltype=cv2.CV_32S)

        candidates = []
        half_crop = CROP_SIZE // 2

        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < MIN_AREA: continue

            cX, cY = centroids[i]
            x1 = int(cX - half_crop)
            y1 = int(cY - half_crop)
            x2 = x1 + CROP_SIZE
            y2 = y1 + CROP_SIZE

            candidates.append({
                'area': area, 'index': i, 'box': (x1, y1, x2, y2), 'center': (cX, cY)
            })

        candidates.sort(key=lambda x: x['area'], reverse=True)

        saved_boxes = []
        for cand in candidates:
            current_box = cand['box']
            is_overlap = False
            for saved_box in saved_boxes:
                if is_overlapping(current_box, saved_box):
                    is_overlap = True
                    break

            if is_overlap: continue

            saved_boxes.append(current_box)
            idx = cand['index']
            cX, cY = cand['center']

            cropped_img = safe_crop_center(image, cX, cY, CROP_SIZE)
            cropped_mask = safe_crop_center(mask, cX, cY, CROP_SIZE)

            # 保存文件名加上 _regionX
            save_name = f"{base_name_no_mask}_region{idx}.png"
            cv2.imwrite(os.path.join(img_out_dir, save_name), cropped_img)
            cv2.imwrite(os.path.join(mask_out_dir, save_name), cropped_mask)

            total_crops += 1

    print(f"========================================")
    print(f"处理完成！共生成 {total_crops} 组切片数据。")
    print(f"输出文件夹: {os.path.abspath(OUTPUT_DIR)}")


if __name__ == "__main__":
    process_dataset()