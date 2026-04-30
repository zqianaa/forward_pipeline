import base64
import json
import os
import requests
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
from tqdm import tqdm
from io import BytesIO
from PIL import Image
import torch.multiprocessing as mp
from functools import partial
import sys
import re
import string
import random
import yaml
import api_call
from datetime import datetime


def check_uncompleted(image_path):
    '''
    检查是否还未完成调用，如果已经完成调用，则返回 False
    '''
    image_path = image_path[0] if isinstance(image_path, list) else image_path
    json_path = Path(image_path).with_suffix('.json')
    return not json_path.exists()

def reformat_sample(img_path_list, prompt_file):
    # 之后需要支持多图输入的话，则修改img_path为img_path_list
    return {
        "image": img_path_list,
        "instruction": prompt_file.get("instruction", None),
        "system_prompt": prompt_file.get("system_prompt", None)
    }

def set_cfg(args):
    # 解析logger配置
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, 'config.yaml')
    with open(config_path, 'r') as file:
        base_config = yaml.safe_load(file)

    logger_root = base_config['logger_root']
    key_dir = base_config['key_dir']
    print(key_dir)

    # load api key json
    with open(key_dir, 'r') as f:
        key_file = json.load(f)
    if args.supplier not in key_file.keys():
        raise KeyError(f"Supplier {args.supplier} not found in key file.")
    
    API_KEY = key_file[args.supplier]

    print(API_KEY)

    cfg = {
        "api_config": {
            "supplier": args.supplier,
            "model": args.instruction_model,
            "api_key": API_KEY,
            "max_retries": args.max_retries,
            "timeout": args.timeout
        },
        "generationConfig": {
            "temperature": 1,
            "topP": 1,
            "max_tokens": 1024, 
            "thinkingConfig": {
                "includeThoughts": True,
                "thinkingBudget": 512
            }
        },
        "T2I_FLAG": args.mode == "t2i",
        "logger_root": logger_root
    }
    return cfg
    

def single_call(sample, api_object):
    try:
        result = api_object.call_api(sample)
    except Exception as e:
        print(f"API调用失败 ({sample['image']}): {e}")
        return
    
    # save response
    api_object.save_result(sample, result)
    return



def main(args):
    print("-> 进入 main 函数", flush=True)
    start_time = time.time()
    start_time_stamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')

    T2I_FLAG = args.mode == "t2i"

    if not args.prompt_file.endswith('.json'):
        raise ValueError(f"⚠️ Your prompt file should be a json file! Got: {args.prompt_file}")
    # load gemini system prompt

    with open(args.prompt_file, "r") as f:
        prompt_json = json.load(f)
    print("-> 成功读取 prompt json", flush=True)
    if "system_prompt" not in prompt_json:
        raise KeyError(f"⚠️ Cannot find system_prompt in {args.prompt_file}. The json is: {prompt_json}")

    
    # 收集 & 过滤已经完成调用的样本
    input_dir = Path(args.input_dir)
    print(f"-> 准备遍历文件夹: {input_dir}", flush=True)
    
    # ==================== 修改后的扫描代码开始 ====================
    if T2I_FLAG:
        input_dir.mkdir(parents=True, exist_ok=True)
        rand_str = ''.join(random.choices(string.ascii_letters + string.digits, k=10))
        image_paths = [os.path.join(input_dir, f"{rand_str}_{i:010d}.png") for i in range(args.num_samples)]
    else:
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
        image_paths = []
        
        if args.multi_images:
            # 【多图模式】扫描逻辑
            print(f"-> 开始扫描多图模式文件夹 (使用 os.scandir 加速): {input_dir}", flush=True)
            with os.scandir(input_dir) as entries:
                for i, entry in enumerate(entries):
                    if entry.is_dir():
                        imgs = []
                        # 遍历子文件夹内部
                        with os.scandir(entry.path) as sub_entries:
                            for sub_entry in sub_entries:
                                if sub_entry.is_file() and os.path.splitext(sub_entry.name)[1].lower() in image_extensions:
                                    imgs.append(sub_entry.path)
                        if imgs:
                            image_paths.append(sorted(imgs))
                    
                    # 进度反馈：每扫描 100 个子文件夹打印一次
                    if (i + 1) % 100 == 0:
                        print(f"-> 正在扫描... 已处理 {i + 1} 个子文件夹，当前找到 {len(image_paths)} 组图片", flush=True)
        else:
            # 【单图模式】扫描逻辑
            print(f"-> 开始扫描单图模式文件夹 (使用 os.scandir 加速): {input_dir}", flush=True)
            with os.scandir(input_dir) as entries:
                for i, entry in enumerate(entries):
                    if entry.is_file() and os.path.splitext(entry.name)[1].lower() in image_extensions:
                        image_paths.append([entry.path])
                    
                    # 进度反馈：每扫描 10000 个文件打印一次
                    if (i + 1) % 10000 == 0:
                        print(f"-> 正在扫描... 已读取 {i + 1} 个文件", flush=True)

        if not image_paths:
            print("No images found in the folder.")
            return
            
    print(f"Found {len(image_paths)} images/groups in folder {str(input_dir)}.")
    # ==================== 修改后的扫描代码结束 ====================
    
    # 过滤掉已经完成调用的样本
    image_paths = list(tqdm(filter(check_uncompleted, image_paths), total=len(image_paths), desc="Filtering out completed images"))
    print(f"Found {len(image_paths)} images to call in the folder.")
    # 统一样本格式
    with mp.Pool(processes=args.num_process) as pool:
        samples = list(
            tqdm(
                pool.imap_unordered(
                    partial(reformat_sample, prompt_file=prompt_json), 
                    image_paths
                ), 
                total=len(image_paths), 
                desc="Reformat samples"
            )
        )
    print(f"Found {len(samples)} samples to process")

    
    # 配置logger和cfg
    cfg = set_cfg(args)
    # print(f"api config: {cfg}")

    # 根据不同供应商调用不同API
    if 'yunwu' in args.supplier:
        api_object = api_call.Yunwu_API_Gemini(cfg)
    elif 'yibu' in args.supplier:
        api_object = api_call.Yibu_API_Gemini(cfg)
    else:
        raise ValueError(f"Invalid supplier: API calling code is not supported for {args.supplier}")
    
    print("Start generating instructions...")
    try:
        with mp.Pool(processes=args.num_process) as pool:
            list(tqdm(pool.imap_unordered(partial(single_call, api_object=api_object), samples), total=len(samples), desc=f"call {args.instruction_model} via {args.supplier} api"))
    
    except KeyboardInterrupt:
        print("\nReceived interrupt signal, stopping instructions generation...")
        pool.terminate()  # 👈 关键：立即杀死所有 worker 进程
        pool.join()
        print("Workers terminated.")
        sys.exit(1)
    except Exception as e:
        print(f"Error occurred: {e}")
        pool.terminate()
        pool.join()
        sys.exit(1)
    else:
        # 👇 只有正常完成时才优雅关闭
        pool.close()
        pool.join()
        print("Finished generating instructions.")


    end_time = time.time()
    end_time_stamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    print(f"Start time: {start_time_stamp}, End time: {end_time_stamp}, Total time: {end_time - start_time:.2f} seconds")


if __name__ == "__main__":
    '''
    使用yunwu/yibu的Gemini-2.5-pro API。
    --input_dir 图片文件夹路径
    --system_prompt
    --num_process 并行处理的进程数
    --max_retries API调用失败后的重试次数

    '''
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", "-i", type=str, required=True, help="step2后得到的图片文件夹路径", default='/home/jovyan/pvc-shared/BOOGU/nanobanana_distill/atom_dataset/atomtask_change_hair_style_siyue/original_images_step2_resized_for_banana')
    parser.add_argument("--prompt_file", "-p", type=str, required=True, help="用于Gemini的system prompt的json路径", default='/home/jovyan/pvc-shared/BOOGU/nanobanana_distill/atom_dataset/atomtask_change_hair_style_siyue/original_images_step3_resized_for_banana_batch_iteration/iter_20251112_090422_10/system_prompt_20251112_090422.json')
    parser.add_argument("--instruction_model", type=str, default="gemini-3.1-pro", help="生成图片的模型名称, 目前可选：gemini-2.5-pro（默认）, gemini-3-pro")
    parser.add_argument("--num_process", "-w", type=int, default=8, help="并行处理的进程数")
    parser.add_argument("--max_retries", "-r", type=int, default=3, help="API调用失败后的重试次数")
    parser.add_argument("--timeout", "-t", type=int, default=1000, help="API调用的超时时间")
    parser.add_argument("--mode", type=str, default="ti2i", choices=["t2i", "ti2i"], help="生图模式选择")
    parser.add_argument("--num_samples", "-n", type=int, default=10, help="采样用于测试的图片数量")
    parser.add_argument("--multi_images", "-m", action="store_true", default=False, help="用于多图输入的标志位")
    parser.add_argument("--supplier", type=str, required=True, help="API供应商，名称需要和keys.josn文件内的名称一致。当前支持yunwu和yibu平台。")

    args = parser.parse_args()
    print(args)
    
    main(args)