import os
import json
from pathlib import Path
from tqdm import tqdm
import argparse
from functools import partial
import time
import torch.multiprocessing as mp
import threading
from datetime import datetime
import yaml
import api_call

def read_json_files(input_dir, after_timestamp=None):
    """
    从指定目录中读取所有的 JSON 文件。

    :param input_dir: pathlib.Path 类型，指向包含 JSON 文件的目录。
    after_timestamp: 只读取修改时间在此时间戳之后的文件
                        如果为None，则读取所有文件
    :return: 包含所有读取到的字典对象的列表，每个字典对应一个 JSON 文件的内容。
    """
    json_data_list = []
    
    # 使用 glob 查找目录及子目录中的 .json 文件
    for json_path in input_dir.glob('**/*.json'):
        try:
            if after_timestamp is not None:
                file_mtime = json_path.stat().st_mtime
                if file_mtime <= after_timestamp:
                    continue
            with open(json_path, 'r', encoding='utf-8') as file:
                json_data = json.load(file)  # 解析 JSON 文件内容
                json_data['mtime'] = json_path.stat().st_mtime
                json_data['json_path'] = str(json_path) # 新增：记录 json 文件的绝对路径，用于后续判断目录结构
                json_data_list.append(json_data)  # 将解析后的数据添加到列表中
        except json.JSONDecodeError as e:
            print(f"无法解析文件 {json_path}：{e}")

    json_data_list.sort(key=lambda x: x['mtime'])
                
    return json_data_list


class ProcessingState:
    def __init__(self, state_file_path: str):
        self.state_file = Path(state_file_path)
        self._lock = threading.Lock()
        self.last_processed_time = self._load_state()
    
    def _load_state(self) -> float:
        """加载上次处理的时间戳"""
        if not self.state_file.exists():
            # 首次运行，返回0
            return 0.0
        
        try:
            with open(self.state_file, 'r') as f:
                state = json.load(f)
                return float(state.get('last_processed_time', time.time()))
        except (json.JSONDecodeError, ValueError, IOError) as e:
            print(f"Warning: Failed to load state file, using current time: {e}")
            return time.time()
    
    def save_state(self, timestamp: float):
        """保存处理完成的时间戳"""
        with self._lock:
            try:
                state_data = {
                    'last_processed_time': timestamp,
                    'saved_at': time.time()
                }
                # 原子写入
                temp_file = self.state_file.with_suffix('.tmp')
                with open(temp_file, 'w') as f:
                    json.dump(state_data, f)
                temp_file.replace(self.state_file)
                self.last_processed_time = timestamp
            except IOError as e:
                print(f"Warning: Failed to save state file: {e}")

def reformat_sample(sample, output_dir, input_dir):
    try:
        # Build image list, supporting multi-image input
        images = []
        if sample.get('img_path') is not None:
            img_path = Path(sample['img_path'])
            json_path = Path(sample['json_path'])
            input_dir_path = Path(input_dir).resolve()
            
            # 判断目录结构：如果 json 文件的父目录就是 input_dir，说明是平铺结构
            if json_path.parent.resolve() == input_dir_path:
                # 平铺结构：使用 json 文件名（不含后缀）作为 key
                sample['key'] = json_path.stem
                images.append(str(img_path))
            else:
                # 子文件夹结构：获取相对于 input_dir 的相对路径，保留分类层级
                rel_dir = json_path.parent.resolve().relative_to(input_dir_path)
                # 【修复】：将相对目录与去后缀的文件名拼接起来
                sample['key'] = (rel_dir / json_path.stem).as_posix() 
                
                images.append(str(img_path))  # Image 1: frame.jpg
                # Check for sibling reference image (image.jpg) as Image 2
                reference_img = img_path.parent / "image.jpg"
                if reference_img.exists():
                    images.append(str(reference_img))

        # 拼接输出路径，自动包含分类子文件夹
        output_path = Path(output_dir) / f"{sample['key']}.png"
        
        # 确保输出的分类子文件夹存在
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if output_path.exists():  # skip existing files
            return None

        sample.update(
            {
                "instruction": sample['instruction'],
                "image": images,
                "output_path": str(output_path),
                "root_output_dir": str(output_dir) # 传递根目录，用于统一记录 processed_samples
            }
        )
        return sample
    except Exception as e:
        print(f"Error reformatting sample: {e}. The sample is : {sample}\nSkip this sample.")
        return None

def set_cfg(args):
    # 解析logger配置
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, 'config.yaml')
    with open(config_path, 'r') as file:
        base_config = yaml.safe_load(file)
    
    logger_root = base_config['logger_root']
    key_dir = base_config['key_dir']

    # load api key json
    with open(key_dir, 'r') as f:
        key_file = json.load(f)
    if args.supplier not in key_file.keys():
        raise KeyError(f"Supplier {args.supplier} not found in key file.")
    
    API_KEY = key_file[args.supplier]

    cfg = {
        "api_config": {
            "supplier": args.supplier,
            "model": args.image_model,
            "api_key": API_KEY,
            "max_retries": args.max_retries,
            "timeout": args.timeout
        },
        "generationConfig": {
            "responseModalities": ["TEXT", "IMAGE"],
            "imageConfig": {
                "aspectRatio": args.ar,
                "imageSize": args.res,
            }
        },
        "T2I_FLAG": args.mode == "t2i",
        "logger_root": logger_root
    }

    return cfg
    
def single_call(sample, api_object):
    try:
        response = api_object.call_api(sample)
    except Exception as e:
        print(f"API调用失败 ({sample.get('image', 'unknown')}): {e}")
        return

    # record processed samples 统一记录在 output_dir 根目录下
    record_path = Path(sample['root_output_dir']) / "processed_samples.txt"
    with open(record_path, "a", encoding="utf-8") as f:
        f.write(f"{sample['key']}\n")
        f.flush()

    # 保存结果
    api_object.save_result(sample, response)
    return

def main(args):
    start_time = time.time()
    start_time_stamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')

    T2I_FLAG = args.mode == "t2i"
    STEP2_DIR_SUFFIX = f'_step2_resized_for_{args.image_model}'
    input_dir = Path(args.input_dir)
    # 输入路径检查
    if not T2I_FLAG and not args.input_dir.rstrip('/').endswith(STEP2_DIR_SUFFIX):
        raise FileNotFoundError(f"⚠️ input image directory should be a directory that ends with '_step2_resized_{args.image_model}', but got: {args.input_dir}")
    
    # 建立输出路径
    output_dir = input_dir.parent / f"{args.mode}_{args.image_model}-{args.res}"
    print("Output dir:", str(output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)

    num_process = args.num_process

    # 状态文件
    state_file = input_dir.parent/ "state_record" / f".processing_state_{start_time_stamp}.json"
    state_file.parent.mkdir(parents=True, exist_ok=True)
    # 初始化状态管理
    state_manager = ProcessingState(str(state_file))
    print(f"Starting continuous processing with {args.interval}s interval")
    print(f"Initial last processed time: {state_manager.last_processed_time}")

    # 配置logger和cfg
    cfg = set_cfg(args)

    # 根据不同供应商调用不同API
    if 'yunwu' in args.supplier:
        api_object = api_call.Yunwu_API_NanoBanana(cfg)
    elif 'yibu' in args.supplier:
        api_object = api_call.Yibu_API_NanoBanana(cfg)
    else:
        raise ValueError(f"Invalid supplier: API calling code is not supported for {args.supplier}")

    consecutive_empty_scans = 0
    while True:
        try:
            # 这里需要根据input_dir读取路径下所有json，每个json对应一个sample
            print(f'Collecting json files from input dir: {input_dir}')
            samples = read_json_files(input_dir, after_timestamp=state_manager.last_processed_time if args.cold_start_time != -1 else None)
            if not samples:
                if time.time() - start_time < args.cold_start_time:
                    print(f"Waiting for {args.cold_start_time} seconds before starting...")
                    time.sleep(args.interval)
                    continue
                if args.cold_start_time == -1:
                    print(f"No json files found in {input_dir}, stopping...")
                    break
                print(f"No new files found in {input_dir}, empty scan count: {consecutive_empty_scans}/{args.max_empty_scans}")
                consecutive_empty_scans += 1
                
                # 如果连续多次没有新文件，可以退出
                if consecutive_empty_scans >= args.max_empty_scans:
                    print("No new files for several scans, stopping...")
                    break
                time.sleep(args.interval)
                continue
            
            consecutive_empty_scans = 0  # 重置计数器

            print("Reformatting samples...")
            actual_num_process = min(len(samples), num_process)
            with mp.Pool(processes=actual_num_process) as pool:
                samples = list(
                    tqdm(
                        pool.imap_unordered(
                            # 将 input_dir 传入 reformat_sample 以便判断目录结构
                            partial(reformat_sample, output_dir=output_dir, input_dir=input_dir), 
                            samples
                        ), 
                        total=len(samples), 
                        desc="Reformat samples"
                    )
                )
            print(f"Found {len(samples)} samples to process")
            samples = list(filter(lambda x: x is not None, samples))
            
            # read processed samples record
            processed_samples_record_path = Path(output_dir) / "processed_samples.txt"
            if os.path.exists(processed_samples_record_path):
                with open(processed_samples_record_path, "r", encoding="utf-8") as f:
                    processed_samples = set(f.read().splitlines())
                # 修改：直接使用完整的 key 进行过滤
                samples = list(filter(lambda x: x['key'] not in processed_samples, samples))
                
            print(f"Found {len(samples)} samples to call {args.image_model} api")
            if not samples:
                # 即使reformat后没有有效样本，也要更新时间戳避免重复处理
                latest_mtime = max(s['mtime'] for s in samples) if samples else time.time()
                state_manager.save_state(latest_mtime)
                if time.time() - start_time < args.cold_start_time:
                    print(f"Waiting for {args.cold_start_time} seconds before starting...")
                    time.sleep(args.interval)
                    continue
                if args.cold_start_time == -1:
                    break
                consecutive_empty_scans += 1
                print(f"No new files found in {input_dir}, empty scan count: {consecutive_empty_scans}/{args.max_empty_scans}")
                # 如果连续多次没有新文件，可以退出
                if consecutive_empty_scans >= args.max_empty_scans:
                    print("No new files for several scans, stopping...")
                    break
                time.sleep(args.interval)
                continue
            
            actual_num_process = min(len(samples), num_process)
            print(f"开始生成图像，并行进程数：{actual_num_process}")
            with mp.Pool(processes=actual_num_process) as pool:
                list(tqdm(pool.imap_unordered(partial(single_call, api_object=api_object), samples), total=len(samples), desc=f"call call {args.image_model} via {args.supplier} api"))

            # 处理成功，更新状态时间戳
            # 使用这批文件中最新的修改时间，确保不会遗漏
            latest_mtime = max(s['mtime'] for s in samples)
            state_manager.save_state(latest_mtime)
            print(f"Processing completed. Updated last processed time to {latest_mtime}")

            # 等待下次扫描
            if args.cold_start_time == -1:
                break
            # time.sleep(args.interval)

        except KeyboardInterrupt:
            print("\nReceived interrupt signal, stopping image generation...")
            break
        except Exception as e:
            print(f"Error in processing loop: {e}")
            time.sleep(args.interval)
    
    print("Finished generating images.")
    

if __name__ == "__main__":
    '''
    使用yunwu/yibu的nano-banana API测试MM-CoT。
    --input_dir 图片文件夹路径
    --num_process 并行处理的进程数

    '''
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", "-i", type=str, required=True, help="存放图片和instruction的文件夹路径")
    parser.add_argument("--image_model", type=str, choices=["banana", "banana-pro"], default="banana-pro", help="生成图片的模型名称，默认为nano-banana")
    parser.add_argument("--num_process", "-w", type=int, default=8, help="并行处理的进程数")
    parser.add_argument("--max_retries", "-r", type=int, default=3, help="API调用失败后的重试次数")
    parser.add_argument("--timeout", "-t", type=int, default=1000, help="API调用的超时时间")
    parser.add_argument("--cold_start_time", type=int, default=600, help="初次启动等待时间；-1表示不等待，直接处理所有样本")
    parser.add_argument("--interval", type=int, default=30, help="等待时间间隔")    
    parser.add_argument("--max_empty_scans", type=int, default=20, help="最大空扫次数")    
    parser.add_argument("--ar", type=str, default=None, help="T2I aspect ratio. If None, randomly sample from valid aspect ratios.")
    parser.add_argument("--res", type=str, default='2K', choices=['1K', '2K'], help="Resolution. Option: 1K, 2K. Nano-Banana only supports 1K.")
    parser.add_argument("--mode", type=str, default="ti2i", choices=["t2i", "ti2i"], help="生图模式选择")
    parser.add_argument("--supplier", type=str, required=True, help="API供应商，名称需要和keys.josn文件内的名称一致。当前支持yunwu和yibu平台。")

    args = parser.parse_args()
    print(args)

    main(args)