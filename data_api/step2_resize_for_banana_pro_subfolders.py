"""
功能说明：
---------
本脚本用于批量处理图像数据，将指定文件夹中的所有图片进行尺寸调整（resize），以适配 nana-banana 模型的输入要求。
支持处理嵌套的子目录结构，并保持原有的目录层次结构。

使用说明：
---------
输入：
- 一个文件夹路径，文件夹下可为图片文件或包含图片的子目录

输出：
- 在输入文件夹同级目录下自动创建一个新文件夹，命名为：
  <原文件夹名>_step2_resized_for_banana-pro
- 所有处理后的图像将被保存到该文件夹中，保持原有的目录结构

注意事项：
---------
- 脚本会跳过非图像文件
- 若目标输出文件夹已存在，处理结果将覆盖已有同名文件
- 跳过像素数量 <= 500,000 的图像

示例：
-----
输入文件夹结构：
    /path/to/original_images/
        ├── folder1/
        │   ├── cat.png
        │   └── dog.jpg
        └── folder2/
            └── bird.jpg

输出文件夹结构：
    /path/to/original_images_step2_resized_for_banana-pro/
        ├── folder1/
        │   ├── cat.png
        │   └── dog.png
        └── folder2/
            └── bird.png
"""

from pathlib import Path
from PIL import Image
from tqdm import tqdm
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import os


Image.MAX_IMAGE_PIXELS = None
aspect_ratio_to_resolution = {
    "1:1": (1024, 1024),
    "2:3": (848, 1264),
    "3:2": (1264, 848),
    "3:4": (896, 1200),
    "4:3": (1200, 896),
    "4:5": (928, 1152),
    "5:4": (1152, 928),
    "9:16": (768, 1376),
    "16:9": (1376, 768),
    "21:9": (1584, 672),
}

aspect_ratio_to_resolution_2k = {
    "1:1": (2048, 2048),
    "2:3": (1696, 2528),
    "3:2": (2528, 1696),
    "3:4": (1792, 2400),
    "4:3": (2400, 1792),
    "4:5": (1856, 2304),
    "5:4": (2304, 1856),
    "9:16": (1536, 2752),
    "16:9": (2752, 1536),
    "21:9": (3168, 1344),
}


def find_best_resolution(width, height, mapping):
    """根据原图宽高比，找到最接近的目标分辨率"""
    ratio = width / height
    best_match = None
    best_diff = float("inf")
    for k, (w, h) in mapping.items():
        target_ratio = w / h
        diff = abs(target_ratio - ratio)
        if diff < best_diff:
            best_diff = diff
            best_match = (w, h)
    return best_match


def resize_and_crop(image, target_w, target_h):
    """先保持比例 resize，再中心裁剪到目标分辨率"""
    img_w, img_h = image.size
    img_ratio = img_w / img_h
    target_ratio = target_w / target_h

    # Step 1: resize 保持纵横比
    if img_ratio > target_ratio:
        # 图片太宽 → 按高度匹配
        new_h = target_h
        new_w = int(target_h * img_ratio)
    else:
        # 图片太高 → 按宽度匹配
        new_w = target_w
        new_h = int(target_w / img_ratio)

    image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)

    # Step 2: 中心裁剪
    left = (new_w - target_w) // 2
    top = (new_h - target_h) // 2
    right = left + target_w
    bottom = top + target_h

    image = image.crop((left, top, right, bottom))
    return image


def process_single_image(img_path, input_dir, output_dir, resolution, skip_existing=False):
    """单张图片处理逻辑"""
    try:
        # 保持原有的子目录结构
        relative_path = img_path.relative_to(input_dir)
        out_path = Path(output_dir) / relative_path.parent / (img_path.stem + ".png")

        if skip_existing and out_path.exists():
            return f"⏩ Skip {img_path.name} (already exists)"

        img = Image.open(img_path)
        width, height = img.size
        if width * height <= 500_000:
            return f"⏩ Skip {img_path.name} ({width}x{height})"

        if resolution == "2k":
            best_w, best_h = find_best_resolution(width, height, aspect_ratio_to_resolution_2k)
        elif resolution == "1k":
            best_w, best_h = find_best_resolution(width, height, aspect_ratio_to_resolution)
        else:
            raise ValueError("⚠️ Please provide a suitable resolution!")
        resized = resize_and_crop(img, best_w, best_h)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        resized.save(out_path, format="PNG")

        return f"✅ Done {img_path.name} ({width}x{height}) → {best_w}x{best_h}"
    except Exception as e:
        return f"❌ Error {img_path.name}: {e}"


def collect_all_images(input_dir):
    """递归收集所有图片文件路径"""
    input_dir = Path(input_dir)
    image_paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        image_paths += list(input_dir.rglob(ext))
    return image_paths


def batch_resize_images(input_dir, resolution, num_workers=32, skip_existing=False):
    """多进程批量 resize，保持目录结构"""
    input_dir = Path(input_dir)
    image_paths = collect_all_images(input_dir)

    if len(image_paths) == 0:
        print("❗ 未找到任何图片。")
        return

    output_dir = Path(str(input_dir) + "_step2_resized_for_banana-pro")
    output_dir.mkdir(parents=True, exist_ok=True)

    num_workers = num_workers or os.cpu_count()
    print(f"🧩 共 {len(image_paths)} 张图片，将使用 {num_workers} 个进程处理。")

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(process_single_image, img_path, input_dir, output_dir, resolution, skip_existing) for img_path in image_paths]
        for f in tqdm(as_completed(futures), total=len(futures), desc="Processing"):
            msg = f.result()
            if "❌" in msg:
                print(msg)  # 仅打印错误，其他可选打印


def parse_args():
    parser = argparse.ArgumentParser(description="批量将图片 resize 成最合适的分辨率（保持目录结构）")
    parser.add_argument("--input_dir", "-i", type=str, required=True, help="输入图片目录（支持子目录嵌套）")
    parser.add_argument("--num_workers", type=int, default=32, help="进程数（默认=32）")
    parser.add_argument("--resolution", "-r", type=str, default="2k", help="Target Resolution to be resized to. Options: 1k, 2k")
    parser.add_argument("--skip_existing", action="store_true", default=False, help="跳过已存在的输出文件（默认=False，即覆盖）")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    batch_resize_images(args.input_dir, args.resolution, args.num_workers, args.skip_existing)
