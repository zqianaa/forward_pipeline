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


def check_uncompleted(task):
    '''
    检查是否还未完成调用，如果已经完成调用，则返回 False
    task 是一个元组: (image_paths, instruction_str)
    '''
    image_path = task[0]
    image_path = image_path[0] if isinstance(image_path, list) else image_path
    json_path = Path(image_path).with_suffix('.json')
    return not json_path.exists()

def reformat_sample_wrapper(task, prompt_file):
    '''
    包装函数，用于解包 task 并格式化 sample
    task: (img_path_list, instruction_str)
    '''
    img_path_list, instruction_str = task
    return {
        "image": img_path_list,
        "instruction": instruction_str if instruction_str is not None else prompt_file.get("instruction", None),
        "system_prompt": prompt_file.get("system_prompt", None)
    }

def set_cfg(args):
    # 解析logger配置
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, 'config.yaml')
    with open(config_path, 'r', encoding='utf-8') as file:
        base_config = yaml.safe_load(file)

    logger_root = base_config['logger_root']
    key_dir = base_config['key_dir']
    print(f"Key dir: {key_dir}")

    # load api key json
    with open(key_dir, 'r', encoding='utf-8') as f:
        key_file = json.load(f)
    if args.supplier not in key_file.keys():
        raise KeyError(f"Supplier {args.supplier} not found in key file.")
    
    API_KEY = key_file[args.supplier]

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
    start_time = time.time()
    start_time_stamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')

    T2I_FLAG = args.mode == "t2i"

    if not args.prompt_file.endswith('.json'):
        raise ValueError(f"⚠️ Your prompt file should be a json file! Got: {args.prompt_file}")
    
    # load gemini system prompt
    with open(args.prompt_file, "r", encoding='utf-8') as f:
        prompt_json = json.load(f)
    if "system_prompt" not in prompt_json:
        raise KeyError(f"⚠️ Cannot find system_prompt in {args.prompt_file}. The json is: {prompt_json}")

    input_dir = Path(args.input_dir)
    image_tasks = [] # 存储 (image_paths, instruction_str) 的列表

    if T2I_FLAG:
        # T2I 模式保持原有逻辑，随机生成路径
        input_dir.mkdir(parents=True, exist_ok=True)
        rand_str = ''.join(random.choices(string.ascii_letters + string.digits, k=10))
        image_paths = [os.path.join(input_dir, f"{rand_str}_{i:010d}.png") for i in range(args.num_samples)]
        for p in image_paths:
            image_tasks.append((p, None))
    else:
        # TI2I 模式：匹配文件夹和 JSON 文件
        if not args.instruction_dir:
            raise ValueError("⚠️ TI2I 模式下必须提供 --instruction_dir 参数！")
            
        instruction_dir = Path(args.instruction_dir)
        if not instruction_dir.is_dir():
            raise ValueError(f"⚠️ {args.instruction_dir} 不是一个有效的目录！")

        # 获取 input_dir 下的所有子文件夹，并按名称长度降序排列（防止子集匹配错误）
        subfolders = [d for d in input_dir.iterdir() if d.is_dir()]
        subfolders.sort(key=lambda x: len(x.name), reverse=True)

        # 获取 instruction_dir 下的所有 JSON 文件
        json_files = [f for f in instruction_dir.iterdir() if f.is_file() and f.suffix.lower() == '.json']
        
        print(f"Found {len(subfolders)} image subfolders and {len(json_files)} instruction JSON files.")
        
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
        matched_json_count = 0

        for j_file in json_files:
            j_name_without_ext = j_file.stem
            
            # 寻找匹配的子文件夹
            matched_subfolder = None
            for sub in subfolders:
                if sub.name in j_name_without_ext:
                    matched_subfolder = sub
                    break
            
            if not matched_subfolder:
                print(f"Warning: 未找到与 JSON 文件 {j_file.name} 匹配的图片文件夹，跳过。")
                continue
                
            matched_json_count += 1
            
            # 读取该 JSON 文件作为 instruction
            with open(j_file, "r", encoding='utf-8') as f:
                instruction_data = json.load(f)
            instruction_str = json.dumps(instruction_data, ensure_ascii=False)

            # 收集该文件夹下的图片
            if args.multi_images:
                # 如果是多图模式，假设 matched_subfolder 下还有子文件夹，每个子文件夹是一组图
                for p in matched_subfolder.iterdir():
                    if p.is_dir():
                        imgs = [str(img_p) for img_p in p.iterdir() if img_p.suffix.lower() in image_extensions]
                        if imgs:
                            image_tasks.append((sorted(imgs), instruction_str))
            else:
                # 单图模式，直接收集 matched_subfolder 下的图片
                imgs = [[str(p)] for p in matched_subfolder.iterdir() if p.suffix.lower() in image_extensions]
                for img in imgs:
                    image_tasks.append((img, instruction_str))

        print(f"Successfully matched {matched_json_count} JSON files to subfolders.")
        if not image_tasks:
            print("No images found in the matched folders.")
            return

    print(f"Found {len(image_tasks)} image tasks to process.")
    
    # 过滤掉已经完成调用的样本
    image_tasks = list(tqdm(filter(check_uncompleted, image_tasks), total=len(image_tasks), desc="Filtering out completed images"))
    print(f"Found {len(image_tasks)} uncompleted tasks to call.")
    
    # 统一样本格式
    with mp.Pool(processes=args.num_process) as pool:
        samples = list(
            tqdm(
                pool.imap_unordered(
                    partial(reformat_sample_wrapper, prompt_file=prompt_json), 
                    image_tasks
                ), 
                total=len(image_tasks), 
                desc="Reformat samples"
            )
        )
    print(f"Prepared {len(samples)} formatted samples.")

    # 配置logger和cfg
    cfg = set_cfg(args)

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
        pool.terminate()
        pool.join()
        print("Workers terminated.")
        sys.exit(1)
    except Exception as e:
        print(f"Error occurred: {e}")
        pool.terminate()
        pool.join()
        sys.exit(1)
    else:
        pool.close()
        pool.join()
        print("Finished generating instructions.")

    end_time = time.time()
    end_time_stamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    print(f"Start time: {start_time_stamp}, End time: {end_time_stamp}, Total time: {end_time - start_time:.2f} seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", "-i", type=str, required=True, help="包含图片子文件夹的根目录")
    parser.add_argument("--prompt_file", "-p", type=str, required=True, help="用于Gemini的system prompt的json路径")
    
    # 修改为 instruction_dir，接收文件夹路径
    parser.add_argument("--instruction_dir", "-j", type=str, default=None, help="包含多个JSON文件的目录，每个JSON将匹配对应的图片子文件夹")
    
    parser.add_argument("--instruction_model", type=str, default="gemini-3.1-pro", help="生成图片的模型名称")
    parser.add_argument("--num_process", "-w", type=int, default=8, help="并行处理的进程数")
    parser.add_argument("--max_retries", "-r", type=int, default=3, help="API调用失败后的重试次数")
    parser.add_argument("--timeout", "-t", type=int, default=1000, help="API调用的超时时间")
    parser.add_argument("--mode", type=str, default="ti2i", choices=["t2i", "ti2i"], help="生图模式选择")
    parser.add_argument("--num_samples", "-n", type=int, default=10, help="采样用于测试的图片数量")
    parser.add_argument("--multi_images", "-m", action="store_true", default=False, help="用于多图输入的标志位")
    parser.add_argument("--supplier", type=str, required=True, help="API供应商，名称需要和keys.json文件内的名称一致。")

    args = parser.parse_args()
    print(args)
    
    main(args)