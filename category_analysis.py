import os
import re
import argparse
import concurrent.futures
from collections import Counter

# 尝试导入极速 JSON 库
try:
    import orjson
    HAS_ORJSON = True
except ImportError:
    import json
    HAS_ORJSON = False

# 12个标准小维度定义
STANDARD_DIMS = {
    "A1": "A1 Subject Placement",
    "A2": "A2 Pose & Expression",
    "B1": "B1 Camera Position",
    "B2": "B2 Shooting Angle",
    "C1": "C1 Shot Size",
    "C2": "C2 Depth of Field",
    "D1": "D1 Motion Treatment",
    "D2": "D2 Decisive Moment",
    "E1": "E1 Lighting Utilization",
    "E2": "E2 Color & Tonal Key",
    "F1": "F1 Background",
    "F2": "F2 Compositional Structure",
}

# 兼容不同写法的映射表
RAW_DIM_TO_STD_KEY = {
    "A1 Subject Placement": "A1",
    "A2 Pose & Expression": "A2",
    "A2 Poses & Expressions": "A2",
    "B1 Camera Position": "B1",
    "B2 Shooting Angle": "B2",
    "C1 Shot Size": "C1",
    "c1 Shot Size": "C1",
    "C2 Depth of Field": "C2",
    "c2 Depth of Field": "C2",
    "D1 Motion Treatment": "D1",
    "D2 Decisive Moment": "D2",
    "E1 Lighting Utilization": "E1",
    "e1 Lighting Utilization": "E1",
    "E2 Color & Tonal Key": "E2",
    "F1 Background": "F1",
    "F2 Compositional Structure": "F2",
}

CATEGORY_LABELS = {
    "A": "A (Subject: Placement + Pose & Expression)",
    "B": "B (Camera: Position + Shooting Angle)",
    "C": "C (Framing: Shot Size + Depth of Field)",
    "D": "D (Timing: Motion Treatment + Decisive Moment)",
    "E": "E (Light: Lighting + Color & Tonal Key)",
    "F": "F (Composition: Background + Structure)",
}

VALID_IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# 预编译正则，提升匹配速度
# 匹配逻辑: 开头 -> 任意字符 -> "_" -> 纯数字 -> "_" -> 剩余所有字符
# 这样即使哈希值里有下划线，也能精准提取 "类别_数字"
CATEGORY_PATTERN = re.compile(r"^(.*?_\d+)_(.*)$")

def fast_load_json(fpath):
    """根据是否安装 orjson 自动选择最快的读取方式"""
    try:
        if HAS_ORJSON:
            with open(fpath, "rb") as f:
                return orjson.loads(f.read())
        else:
            with open(fpath, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        return None

def process_single_json(fpath):
    """
    独立的工作函数：用于在子线程中读取和解析单个 JSON 文件。
    """
    data = fast_load_json(fpath)
    if not data:
        return None

    issues = data.get("Issues_Analysis")
    if not issues or not isinstance(issues, list):
        return None

    cats_in_this_file = set()
    dims_in_this_file = set()
    cat_counts = Counter()
    dim_counts = Counter()

    for item in issues:
        raw_dim = item.get("Dimension", "UNKNOWN")
        detail = item.get("Detail")
        if not detail or detail == "None":
            continue
        
        std_key = RAW_DIM_TO_STD_KEY.get(raw_dim)
        if std_key:
            dim_counts[std_key] += 1
            dims_in_this_file.add(std_key)
            
            cat = std_key[0]
            cat_counts[cat] += 1
            cats_in_this_file.add(cat)

    return (cats_in_this_file, dims_in_this_file, cat_counts, dim_counts)

def analyze_dataset(target_dir, max_workers=None):
    category_pair_counts = Counter()
    json_filepaths = []
    
    print("正在使用 os.scandir 极速扫描目录结构...")
    
    # 1. 使用 os.scandir 替代 os.walk，避免不必要的系统调用
    with os.scandir(target_dir) as entries:
        for entry in entries:
            if not entry.is_dir():
                continue
                
            folder_name = entry.name
            
            # 使用正则精准提取类别，防范哈希值包含下划线
            match = CATEGORY_PATTERN.match(folder_name)
            if match:
                category_name = match.group(1) # 提取出 "山越记-风景-水-晚霞_0"
            else:
                # Fallback: 如果不符合 "类别_数字_哈希" 的格式，就按传统方式截取
                category_name = folder_name.rsplit('_', 1)[0] if '_' in folder_name else folder_name

            has_img = False
            json_files_in_folder = []
            
            # 扫描子文件夹内部
            try:
                with os.scandir(entry.path) as sub_entries:
                    for sub_entry in sub_entries:
                        if sub_entry.is_file():
                            ext = os.path.splitext(sub_entry.name)[1].lower()
                            if ext == ".json":
                                json_files_in_folder.append(sub_entry.path)
                            # 短路优化：只要找到一张图片，就不再做后缀匹配了
                            elif not has_img and ext in VALID_IMG_EXTS:
                                has_img = True
            except PermissionError:
                continue
                
            # 如果该子文件夹内同时包含 json 和 图片，则该类别的 pair 数 +1
            if json_files_in_folder and has_img:
                category_pair_counts[category_name] += 1
                
            # 收集所有 JSON 路径供后续处理
            json_filepaths.extend(json_files_in_folder)

    total_pairs = sum(category_pair_counts.values())
    total_files = len(json_filepaths)
    
    json_engine = "orjson (极速/无锁)" if HAS_ORJSON else "自带 json (受限 GIL)"
    print(f"扫描完毕。找到 {total_pairs} 个 Pairs。")
    print(f"准备使用 {json_engine} + 多线程解析 {total_files} 个 JSON 文件...")
    
    cat_file_count = Counter()
    cat_issue_count = Counter()
    dim_file_count = Counter()
    dim_issue_count = Counter()
    files_with_issues = 0

    # 2. 多线程并发读取 JSON
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_single_json, fpath) for fpath in json_filepaths]
        
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            if result is not None:
                files_with_issues += 1
                cats_in_file, dims_in_file, c_counts, d_counts = result
                
                cat_issue_count.update(c_counts)
                dim_issue_count.update(d_counts)
                for c in cats_in_file:
                    cat_file_count[c] += 1
                for d in dims_in_file:
                    dim_file_count[d] += 1

    total_issues = sum(cat_issue_count.values())

    # ================= 报告生成 =================
    lines = []
    lines.append(f"=== 数据集统计分析 (极速 I/O 优化版) ===")
    lines.append(f"输入路径: {target_dir}")
    lines.append(f"JSON 解析引擎: {json_engine}")
    lines.append(f"总 JSON 文件数: {total_files}")
    lines.append(f"总有效 Pairs 数 (子文件夹): {total_pairs}")
    lines.append(f"含有效 Issues 的 JSON 数: {files_with_issues}")
    lines.append(f"总 issue 条目数 (有Detail): {total_issues}")
    lines.append(f"平均每张图 issue 数: {total_issues/files_with_issues:.2f}" if files_with_issues else "平均每张图 issue 数: 0")
    lines.append("")
    
    # 表格 1：大类分布
    lines.append("【表格 1：6个大类维度分布】")
    lines.append(f"{'大类':<50} {'issue数':<10} {'占总issue%':<12} {'图片覆盖率%':<12}")
    lines.append("-" * 84)
    for cat in ["A", "B", "C", "D", "E", "F"]:
        cnt = cat_issue_count.get(cat, 0)
        file_cnt = cat_file_count.get(cat, 0)
        pct_issues = cnt / total_issues * 100 if total_issues else 0
        pct_files = file_cnt / files_with_issues * 100 if files_with_issues else 0
        lines.append(f"{CATEGORY_LABELS[cat]:<50} {cnt:<10} {pct_issues:<12.1f} {pct_files:<12.1f}")
    lines.append("-" * 84)
    lines.append(f"{'总计':<50} {total_issues:<10} {'100.0':<12}")
    lines.append("\n")

    # 表格 2：小维度分布
    lines.append("【表格 2：12个小维度分布】")
    lines.append(f"{'小维度':<50} {'issue数':<10} {'占总issue%':<12} {'图片覆盖率%':<12}")
    lines.append("-" * 84)
    for std_key in sorted(STANDARD_DIMS.keys()):
        cnt = dim_issue_count.get(std_key, 0)
        file_cnt = dim_file_count.get(std_key, 0)
        pct_issues = cnt / total_issues * 100 if total_issues else 0
        pct_files = file_cnt / files_with_issues * 100 if files_with_issues else 0
        lines.append(f"{STANDARD_DIMS[std_key]:<50} {cnt:<10} {pct_issues:<12.1f} {pct_files:<12.1f}")
    lines.append("-" * 84)
    lines.append(f"{'总计':<50} {total_issues:<10} {'100.0':<12}")
    lines.append("\n")

    # 表格 3：类别 Pair 数量统计 (按提取出的类别前缀)
    lines.append("【表格 3：各数据类别 Pairs 数量统计】")
    lines.append(f"{'数据类别 (Category Prefix)':<60} {'配对数量 (Pairs)':<15}")
    lines.append("-" * 84)
    for category in sorted(category_pair_counts.keys()):
        lines.append(f"{category:<60} {category_pair_counts[category]:<15}")
    lines.append("-" * 84)
    lines.append(f"{'总计':<60} {total_pairs:<15}")

    return "\n".join(lines)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="分析美学缺陷数据集的维度分布及文件配对")
    parser.add_argument("--input_dir", type=str, required=True, help="包含 JSON 文件的输入目录路径")
    parser.add_argument("--output_dir", type=str, default="./output", help="统计报告输出目录")
    parser.add_argument("--workers", type=int, default=32, help="多线程并发数 (默认32，根据CPU和磁盘性能调整)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    
    report = analyze_dataset(args.input_dir, max_workers=args.workers)
    
    folder_name = os.path.basename(os.path.normpath(args.input_dir))
    out_path = os.path.join(args.output_dir, f"distribution_{folder_name}.txt")
    
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report + "\n")
        
    print(report)
    print(f"\n报告已保存至: {out_path}")
    print("完成!")