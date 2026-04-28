#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从 json 里读取每张图的 category（gemini_caption_251214.category），
与 tags_v2.json（去掉第一个作者字段后去重得到的 category 集合）做匹配。
匹配上的，从对应 tar 包里解出原图，拷贝到 output_dir/<category>/ 下。

JSON 的 key 是图片的纯 ID（不带扩展名），tar 里 member 名是带扩展名的文件，
所以匹配时用 tar member 的 stem 去查 json 的 key。
"""

import os
import json
import time
import tarfile
import argparse
import shutil
import threading
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import Manager
from tqdm import tqdm


COPY_BUF = 4 * 1024 * 1024     # 4 MB I/O 缓冲
QUEUE_BATCH = 8                 # 累计 N 张再发送一次进度事件，降低 IPC 开销
QUEUE_FLUSH_SEC = 0.5           # 或者超过这么久也强制 flush


# ---------------- utilities ----------------

def strip_first_field(tag: str) -> str:
    """去掉第一个 '-' 前的作者字段（只用于 tags_v2.json）。"""
    parts = tag.split('-', 1)
    return parts[1] if len(parts) == 2 else tag


def load_valid_categories(tags_file: str) -> set:
    with open(tags_file, 'r', encoding='utf-8') as f:
        tags = json.load(f)
    valid = {strip_first_field(t) for t in tags}
    print(f"[INFO] tags 原始 {len(tags)} 条 → 去作者字段去重后 {len(valid)} 个有效 category。")
    return valid


def sanitize(name: str) -> str:
    for ch in '<>:"/\\|?*':
        name = name.replace(ch, '_')
    return name


def member_stem(name: str) -> str:
    """tar member 的 basename 去掉最后一个 '.' 之后的扩展名。"""
    base = os.path.basename(name)
    dot = base.rfind('.')
    return base[:dot] if dot > 0 else base


# ---------------- workers ----------------

def scan_json(args):
    """预扫描单个 json：构建 key2cat、统计未匹配 category。"""
    json_path, valid_categories = args
    info = {
        "json": os.path.basename(json_path),
        "total": 0,
        "matched": 0,
        "key2cat": {},
        "unmatched": {},
        "error": None,
    }
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        for img_key, v in data.items():
            info["total"] += 1
            if not isinstance(v, dict):
                continue
            cap = v.get('gemini_caption_251214') or {}
            cat = cap.get('category')
            if not cat:
                continue
            if cat in valid_categories:
                info["key2cat"][img_key] = cat
            else:
                info["unmatched"][cat] = info["unmatched"].get(cat, 0) + 1
        info["matched"] = len(info["key2cat"])
    except Exception as e:
        info["error"] = f"{type(e).__name__}: {e}"
    return json_path, info


def extract_pair(args):
    """根据预先算好的 key2cat，从 tar 中抽取并写盘。"""
    (json_path, tar_path, output_dir, key2cat, json_stem, queue) = args
    s = {
        "json": os.path.basename(json_path),
        "matched": len(key2cat),
        "extracted": 0,
        "missing": 0,
        "error": None,
    }
    if not key2cat:
        return s

    created_dirs = set()  # 避免重复 makedirs
    batch = 0
    last_flush = time.time()

    def flush_progress(force=False):
        nonlocal batch, last_flush
        if queue is None:
            return
        now = time.time()
        if force or batch >= QUEUE_BATCH or (now - last_flush) > QUEUE_FLUSH_SEC:
            if batch > 0:
                try:
                    queue.put(batch, block=False)
                except Exception:
                    pass
                batch = 0
            last_flush = now

    try:
        is_gz = tar_path.endswith(('.tar.gz', '.tgz'))
        mode = 'r|*' if is_gz else 'r'
        with tarfile.open(tar_path, mode) as tar:
            for member in tar:
                if not member.isfile():
                    continue
                
                # 【新增修改点】：跳过 tar 包里的 json 文件，只保留图片
                if member.name.lower().endswith('.json'):
                    continue

                stem = member_stem(member.name)
                cat = key2cat.get(stem)
                if cat is None:
                    continue

                cat_safe = sanitize(cat)
                if cat_safe not in created_dirs:
                    os.makedirs(os.path.join(output_dir, cat_safe), exist_ok=True)
                    created_dirs.add(cat_safe)

                out_name = os.path.basename(member.name)
                out_path = os.path.join(output_dir, cat_safe, out_name)
                if os.path.exists(out_path):
                    out_path = os.path.join(output_dir, cat_safe, f"{json_stem}__{out_name}")

                fobj = tar.extractfile(member)
                if fobj is None:
                    continue
                try:
                    with open(out_path, 'wb') as outf:
                        shutil.copyfileobj(fobj, outf, length=COPY_BUF)
                finally:
                    fobj.close()

                s["extracted"] += 1
                batch += 1
                flush_progress()

        flush_progress(force=True)
        s["missing"] = s["matched"] - s["extracted"]
    except Exception as e:
        flush_progress(force=True)
        s["error"] = f"{type(e).__name__}: {e}"
    return s


# ---------------- main ----------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json_dir",   required=True)
    parser.add_argument("--tar_dir",    required=True)
    parser.add_argument("--tags_file",  required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--workers", type=int,
                        default=max(1, os.cpu_count() // 2),
                        help="抽取阶段的进程数")
    parser.add_argument("--scan_workers", type=int,
                        default=max(1, os.cpu_count()),
                        help="预扫描 JSON 的进程数")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # ============ Step 1/4: 加载 tags ============
    print("\n[Step 1/4] 加载 tags ...")
    valid_categories = load_valid_categories(args.tags_file)

    # ============ Step 2/4: 配对 json ↔ tar ============
    print("\n[Step 2/4] 扫描 json 与 tar 配对 ...")
    json_files = sorted(Path(args.json_dir).glob("*.json"))
    tar_dir = Path(args.tar_dir)

    pairs = []        # (json_path, tar_path)
    missing = []
    for jp in tqdm(json_files, desc="Pairing", unit="json"):
        stem = jp.stem
        cand = None
        for ext in (".tar", ".tar.gz", ".tgz"):
            p = tar_dir / (stem + ext)
            if p.exists():
                cand = p
                break
        if cand is None:
            missing.append(str(jp))
        else:
            pairs.append((str(jp), str(cand)))

    print(f"[INFO] 找到 {len(json_files)} 个 json, 配对成功 {len(pairs)}, 缺 tar {len(missing)}")
    for m in missing[:10]:
        print(f"  [MISS tar] {m}")
    if len(missing) > 10:
        print(f"  ... 另有 {len(missing) - 10} 个未列出")
    if not pairs:
        print("[WARN] 没有可处理的配对，退出。")
        return

    # ============ Step 3/4: 并行预扫描 JSON ============
    print(f"\n[Step 3/4] 预扫描 {len(pairs)} 个 json，构建 key→category 映射 "
          f"(scan_workers={args.scan_workers}) ...")
    pair_info = {}                 # json_path -> info
    total_items = 0
    total_matched = 0
    unmatched_cat_global = {}
    scan_errors = []

    with ProcessPoolExecutor(max_workers=args.scan_workers) as ex:
        futures = [ex.submit(scan_json, (jp, valid_categories)) for jp, _ in pairs]
        with tqdm(total=len(futures), desc="Scanning JSON", unit="json") as pbar:
            for fut in as_completed(futures):
                jp, info = fut.result()
                pair_info[jp] = info
                total_items += info["total"]
                total_matched += info["matched"]
                if info["error"]:
                    scan_errors.append((info["json"], info["error"]))
                for c, n in info["unmatched"].items():
                    unmatched_cat_global[c] = unmatched_cat_global.get(c, 0) + n
                pbar.set_postfix(items=total_items, matched=total_matched, refresh=False)
                pbar.update(1)

    print(f"[INFO] JSON 条目共 {total_items}, 待抽取 {total_matched}, "
          f"不在 tags 内的 category {len(unmatched_cat_global)} 种")
    if scan_errors:
        print(f"[WARN] {len(scan_errors)} 个 json 扫描出错（将在最终汇总展示）")

    # ============ Step 4/4: 并行抽取 ============
    extract_args = []
    for jp, tp in pairs:
        info = pair_info.get(jp)
        if not info or info["matched"] == 0:
            continue
        extract_args.append((
            jp, tp, args.output_dir,
            info["key2cat"], Path(jp).stem,
            None,   # queue 占位，下面填 manager.Queue()
        ))

    if not extract_args:
        print("[WARN] 没有任何 json 包含可抽取的图片，跳过 Step 4。")
        total_extracted = 0
        total_missing_in_tar = 0
        extract_errors = []
    else:
        print(f"\n[Step 4/4] 并行抽取图片：预计 {total_matched} 张，"
              f"{len(extract_args)} 个 tar 包，workers={args.workers} ...")

        manager = Manager()
        q = manager.Queue()
        # 把 queue 塞进每个 task 的参数里
        extract_args = [(jp, tp, od, k2c, js, q) for (jp, tp, od, k2c, js, _) in extract_args]

        # 全局图片级进度条 + pair 级进度条
        pbar_imgs  = tqdm(total=total_matched, desc="Images   ",
                          unit="img", position=0, dynamic_ncols=True)
        pbar_pairs = tqdm(total=len(extract_args), desc="Pairs    ",
                          unit="pair", position=1, dynamic_ncols=True)

        # 后台线程：消费 queue 中的进度事件
        stop_event = threading.Event()

        def consumer():
            while not stop_event.is_set():
                try:
                    n = q.get(timeout=0.3)
                    pbar_imgs.update(n)
                except Exception:
                    continue
            # 排空残留事件
            while True:
                try:
                    n = q.get_nowait()
                    pbar_imgs.update(n)
                except Exception:
                    break

        cons_thread = threading.Thread(target=consumer, daemon=True)
        cons_thread.start()

        total_extracted = 0
        total_missing_in_tar = 0
        extract_errors = []

        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futures = [ex.submit(extract_pair, a) for a in extract_args]
            for fut in as_completed(futures):
                s = fut.result()
                total_extracted      += s["extracted"]
                total_missing_in_tar += s["missing"]
                if s["error"]:
                    extract_errors.append((s["json"], s["error"]))
                    tqdm.write(f"  [ERR] {s['json']}: {s['error']}")
                pbar_pairs.set_postfix(extracted=total_extracted,
                                       missing=total_missing_in_tar,
                                       errors=len(extract_errors),
                                       refresh=False)
                pbar_pairs.update(1)

        # 收尾
        stop_event.set()
        cons_thread.join(timeout=3)
        # 防止 queue 中漏掉的批次没体现到 pbar (再校准一次)
        if pbar_imgs.n < total_extracted:
            pbar_imgs.update(total_extracted - pbar_imgs.n)
        pbar_imgs.close()
        pbar_pairs.close()

    # ============ 最终汇总 ============
    print("\n========== 汇总 ==========")
    print(f"配令人 pair 数           : {len(pairs)}  (json {len(json_files)}, 缺 tar {len(missing)})")
    print(f"JSON 条目总数          : {total_items}")
    print(f"category 匹配成功      : {total_matched}")
    print(f"成功抽出图片           : {total_extracted}")
    print(f"匹配但 tar 中缺失      : {total_missing_in_tar}")

    if unmatched_cat_global:
        print(f"\n未在 tags 中的 category (Top 20，共 {len(unmatched_cat_global)} 种):")
        for c, n in sorted(unmatched_cat_global.items(), key=lambda x: -x[1])[:20]:
            print(f"  {n:>6}  {c}")

    if scan_errors:
        print(f"\nJSON 扫描出错 ({len(scan_errors)}):")
        for name, msg in scan_errors[:20]:
            print(f"  - {name}: {msg}")

    if 'extract_errors' in locals() and extract_errors:
        print(f"\n抽取阶段出错 pair ({len(extract_errors)}):")
        for name, msg in extract_errors[:20]:
            print(f"  - {name}: {msg}")


if __name__ == "__main__":
    main()