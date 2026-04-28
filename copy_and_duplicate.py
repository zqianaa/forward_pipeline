import os
import shutil
import argparse
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

def copy_worker(src, dst):
    """
    线程工作函数：执行单个文件夹的文件级增量复制
    """
    try:
        src_path = Path(src)
        dst_path = Path(dst)
        
        # 确保目标文件夹存在
        dst_path.mkdir(parents=True, exist_ok=True)
        
        copied_count = 0
        skipped_count = 0
        
        # 遍历源文件夹中的所有文件（包括子文件夹中的文件）
        for item in src_path.rglob('*'):
            if item.is_file():
                # 计算该文件在目标文件夹中的对应路径
                rel_path = item.relative_to(src_path)
                target_file = dst_path / rel_path
                
                # 【核心逻辑】如果目标文件不存在，才进行复制
                if not target_file.exists():
                    # 确保目标文件的父目录存在
                    target_file.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(item, target_file)
                    copied_count += 1
                else:
                    skipped_count += 1
                    
        return True, copied_count, skipped_count, None
    except Exception as e:
        return False, 0, 0, f"处理 {src} 到 {dst} 失败: {e}"

def match_and_copy(image_dir, json_dir, output_dir, num_workers):
    img_path = Path(image_dir).resolve()
    json_path = Path(json_dir).resolve()
    out_path = Path(output_dir).resolve()
    
    # 创建输出目录
    out_path.mkdir(parents=True, exist_ok=True)
    
    # 1. 获取所有图片子文件夹名称 (使用 Set 集合，查找速度 O(1)，用于精确匹配)
    subfolders_set = {d.name for d in img_path.iterdir() if d.is_dir()}
    
    if not subfolders_set:
        print(f"错误：在 {img_path} 下没有找到任何子文件夹！")
        return
        
    # 2. 获取所有 JSON 文件
    json_files = [f for f in json_path.iterdir() if f.is_file() and f.suffix.lower() == '.json']
    
    if not json_files:
        print(f"错误：在 {json_path} 下没有找到任何 JSON 文件！")
        return
        
    print(f"找到 {len(subfolders_set)} 个图片子文件夹，{len(json_files)} 个 JSON 文件。")
    print("正在计算匹配任务...")
    
    tasks = []
    unmatched_jsons = []
    
    # 3. 纯内存计算：遍历 JSON 文件生成任务
    for j_file in json_files:
        j_name_without_ext = j_file.stem  # 例如: "摄影师1-A-B-C_D_E_0"
        
        matched_subfolder = None
        
        # 第一步：按第一个 "-" 切分，去掉前面的摄影师名字
        parts = j_name_without_ext.split('-', 1)
        
        if len(parts) == 2:
            temp_name = parts[1] # 得到 "A-B-C_D_E_0"
            
            # 第二步：按最后一个 "_" 从右向左切分，去掉后面的序号
            sub_parts = temp_name.rsplit('_', 1)
            
            if len(sub_parts) == 2:
                category_name = sub_parts[0] # 得到最终的分类名 "A-B-C_D_E"
                
                # 精确匹配：检查提取出的分类名是否在文件夹集合中
                if category_name in subfolders_set:
                    matched_subfolder = category_name
                
        if matched_subfolder:
            src_folder = img_path / matched_subfolder
            # 目标文件夹名保持与 JSON 文件名一致（不带后缀）
            dst_folder = out_path / j_name_without_ext
            tasks.append((src_folder, dst_folder))
        else:
            unmatched_jsons.append(j_file.name)
            
    if not tasks:
        print("没有找到任何匹配项，任务结束。")
        return

    print(f"计算完毕！共有 {len(tasks)} 个文件夹需要进行文件级增量比对。")
    print(f"开始多线程并发处理 (线程数: {num_workers})...")
    
    success_folders = 0
    total_copied_files = 0
    total_skipped_files = 0
    errors = []

    # 4. 多线程并发执行增量复制任务
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        # 提交所有任务到线程池
        future_to_task = {executor.submit(copy_worker, src, dst): (src, dst) for src, dst in tasks}
        
        # 使用 tqdm 显示并发进度
        for future in tqdm(as_completed(future_to_task), total=len(tasks), desc="文件夹处理进度"):
            success, copied_files, skipped_files, error_msg = future.result()
            if success:
                success_folders += 1
                total_copied_files += copied_files
                total_skipped_files += skipped_files
            else:
                errors.append(error_msg)
            
    # 5. 打印结果报告
    print("\n" + "="*40)
    print("处理完成！")
    print(f"✅ 成功扫描并处理了 {success_folders}/{len(tasks)} 个文件夹。")
    print(f"📄 文件统计: 新增复制了 {total_copied_files} 个文件，跳过了 {total_skipped_files} 个已存在的文件。")
    print(f"📁 输出目录: {out_path}")
    
    if errors:
        print(f"\n❌ 发生了 {len(errors)} 个错误，前 5 个错误如下:")
        for err in errors[:5]:
            print(f"  - {err}")

    if unmatched_jsons:
        print(f"\n⚠️ 有 {len(unmatched_jsons)} 个 JSON 文件没有找到对应的图片子文件夹:")
        for uj in unmatched_jsons[:10]:
            print(f"  - {uj}")
        if len(unmatched_jsons) > 10:
            print("  ... (省略更多)")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="根据 JSON 文件名匹配并多线程并发复制对应的图片子文件夹（文件级增量复制）。")
    parser.add_argument("-i", "--image_dir", type=str, required=True, help="包含图片子文件夹的根目录")
    parser.add_argument("-j", "--json_dir", type=str, required=True, help="包含 JSON 文件的目录")
    parser.add_argument("-o", "--output_dir", type=str, required=True, help="输出目录（存放复制并重命名后的文件夹）")
    parser.add_argument("-w", "--num_workers", type=int, default=8, help="并发复制的线程数 (默认: 8，如果是机械硬盘建议设为 2-4，固态硬盘可设为 8-16)")
    
    args = parser.parse_args()
    
    match_and_copy(args.image_dir, args.json_dir, args.output_dir, args.num_workers)