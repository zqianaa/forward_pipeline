import os
import json
import shutil
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

def process_single_pair(img_path1, img_path2, new_folder_path, ext1, ext2, mode):
    """
    处理单个图片对的核心工作函数
    """
    # 构造新的文件路径
    new_frame_path = os.path.join(new_folder_path, f"frame{ext1}")
    new_image_path = os.path.join(new_folder_path, f"image{ext2}")

    try:
        if mode == 'hardlink':
            # 如果目标文件已存在，先删除（防止硬链接报错）
            if os.path.exists(new_frame_path): os.remove(new_frame_path)
            if os.path.exists(new_image_path): os.remove(new_image_path)
            os.link(img_path1, new_frame_path)
            os.link(img_path2, new_image_path)
        elif mode == 'symlink':
            if os.path.exists(new_frame_path): os.remove(new_frame_path)
            if os.path.exists(new_image_path): os.remove(new_image_path)
            os.symlink(img_path1, new_frame_path)
            os.symlink(img_path2, new_image_path)
        else:
            # 使用 shutil.copy 代替 copy2，跳过元数据(时间戳等)的复制，能稍微减少 I/O 负担
            shutil.copy(img_path1, new_frame_path)
            shutil.copy(img_path2, new_image_path)
        return True
    except Exception as e:
        return repr(e)

def reorganize_images_fast(input_folder1, input_folder2, output_folder, max_workers=16, json_path=None, mode='hardlink'):
    os.makedirs(output_folder, exist_ok=True)

    # ==========================================
    # 优化逻辑：解析并加载 JSON 文件
    # ==========================================
    allowed_paths = None
    if json_path:
        if os.path.exists(json_path):
            print(f"📄 正在加载 JSON 过滤列表: {json_path}")
            with open(json_path, 'r', encoding='utf-8') as f:
                # 优化：os.path.abspath 比 Path.resolve() 快得多，因为它不检查软链接和磁盘真实性
                # 只有在绝对必要时才使用 resolve()
                allowed_paths = {os.path.normcase(os.path.abspath(p)) for p in json.load(f)}
            print(f"✅ 成功加载 {len(allowed_paths)} 条允许的路径。")
        else:
            print(f"⚠️ 警告: 找不到 JSON 文件 '{json_path}'，将忽略该参数，按照全量模式运行。")

    # 获取 input_folder1 下的所有子文件夹
    try:
        subfolders = [d for d in os.listdir(input_folder1) if os.path.isdir(os.path.join(input_folder1, d))]
    except FileNotFoundError:
        print(f"❌ 找不到输入文件夹: {input_folder1}")
        return
    
    if not subfolders:
        print(f"❌ 在 {input_folder1} 中没有找到子文件夹。请检查路径是否正确！")
        return

    tasks = []
    valid_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.webp'}

    print("🔍 正在扫描文件并构建任务队列...")
    
    # 提前创建所有需要的目录，避免在多线程中频繁调用 os.makedirs 引发锁竞争
    dirs_to_create = set()

    for subfolder in subfolders:
        path1 = os.path.join(input_folder1, subfolder)
        path2 = os.path.join(input_folder2, subfolder)

        if not os.path.exists(path2):
            continue

        images1 = [f for f in os.listdir(path1) if os.path.splitext(f)[1].lower() in valid_extensions]
        images2 = [f for f in os.listdir(path2) if os.path.splitext(f)[1].lower() in valid_extensions]

        images2_dict = {os.path.splitext(f)[0]: f for f in images2}

        for img_name1 in images1:
            img_path1 = os.path.join(path1, img_name1)
            
            if allowed_paths is not None:
                # 同样使用 normcase 和 abspath 加速匹配
                resolved_path1 = os.path.normcase(os.path.abspath(img_path1))
                if resolved_path1 not in allowed_paths:
                    continue
            
            img_stem, ext1 = os.path.splitext(img_name1)

            if img_stem not in images2_dict:
                continue
            
            img_name2 = images2_dict[img_stem]
            ext2 = os.path.splitext(img_name2)[1]
            img_path2 = os.path.join(path2, img_name2)
            
            # 构造目标文件夹路径
            new_folder_name = f"{subfolder}_{img_stem}"
            new_folder_path = os.path.join(output_folder, new_folder_name)
            dirs_to_create.add(new_folder_path)
            
            # 将任务加入队列
            tasks.append((img_path1, img_path2, new_folder_path, ext1, ext2, mode))

    total_tasks = len(tasks)
    if total_tasks == 0:
        print("❌ 没有找到匹配的图片对！")
        return

    print(f"📁 正在预创建 {len(dirs_to_create)} 个目录...")
    for d in dirs_to_create:
        os.makedirs(d, exist_ok=True)

    print(f"✅ 扫描完毕，共发现 {total_tasks} 对图片。开始多线程处理 (模式: {mode}, 线程数: {max_workers})...")
    
    processed_count = 0
    error_count = 0
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_task = {
            executor.submit(process_single_pair, *task): task for task in tasks
        }
        
        for future in as_completed(future_to_task):
            res = future.result()
            if res is True:
                processed_count += 1
            else:
                error_count += 1
                # 打印部分错误信息，避免刷屏
                if error_count <= 5:
                    print(f"❌ 处理发生异常: {res}")
            
            if (processed_count + error_count) % 1000 == 0 or (processed_count + error_count) == total_tasks:
                print(f"进度: {processed_count + error_count}/{total_tasks} ({(processed_count + error_count)/total_tasks*100:.1f}%)")

    print(f"\n🎉 处理完成！成功: {processed_count} 对，失败: {error_count} 对。")

def main():
    parser = argparse.ArgumentParser(description="多线程极速重组并配对两个文件夹中的图片")
    parser.add_argument("-i1", "--input1", type=str, required=True, help="输入文件夹1 (图片将被命名为 frame)")
    parser.add_argument("-i2", "--input2", type=str, required=True, help="输入文件夹2 (图片将被命名为 image)")
    parser.add_argument("-o", "--output", type=str, required=True, help="输出的新文件夹路径")
    parser.add_argument("-w", "--workers", type=int, default=32, help="并发线程数 (默认: 32)")
    parser.add_argument("-j", "--json", type=str, default=None, help="(可选) 包含允许的绝对路径列表的 JSON 文件")
    # 新增模式选择
    parser.add_argument("-m", "--mode", type=str, choices=['copy', 'hardlink', 'symlink'], default='hardlink', 
                        help="处理模式: hardlink(硬链接,极快,省空间), symlink(软链接), copy(传统复制)。默认: hardlink")
    
    args = parser.parse_args()
    
    reorganize_images_fast(args.input1, args.input2, args.output, args.workers, args.json, args.mode)

if __name__ == "__main__":
    main()