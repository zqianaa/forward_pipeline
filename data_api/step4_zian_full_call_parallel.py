import base64
import json
import os
import json
import requests
import time
from pathlib import Path
import argparse
from tqdm import tqdm
from io import BytesIO
from PIL import Image
import torch.multiprocessing as mp
from pathlib import Path
from tqdm import tqdm
from functools import partial
from PIL import Image
import io
import subprocess
import sys
import signal



def gen_instruction(args):
    '''
    执行造编辑指令的脚本
    '''
    print("start generating instructions...")
    cwd = os.getcwd()
    cur_script_dir = os.path.dirname(os.path.abspath(__file__))
    gen_instruction_script_path = os.path.join(cur_script_dir, 'step4_5_call_gen_instruction_parallel.py')

    if args.prompt_file is None:
        raise ValueError("⚠️ Please provide a system prompt! Can be a string or a json path.")

    cmd = [
        sys.executable,
        gen_instruction_script_path,
        '--input_dir', args.input_dir,
        '-p', args.prompt_file,
        '-j', args.instruction_file,
        '--instruction_model', args.instruction_model,
        '--num_process', str(args.num_process),
        '--max_retries', str(args.max_retries),
        '--timeout', str(args.timeout),
        '--mode', str(args.mode),
        '--num_samples', str(args.num_samples),
        '--supplier', str(args.supplier),
    ]

    p = subprocess.Popen(cmd, cwd=cwd, preexec_fn=os.setsid)
    return p


def gen_image(args):
    '''
    执行造编辑图片的脚本
    '''
    print("start generating images...")
    cwd = os.getcwd()
    cur_script_dir = os.path.dirname(os.path.abspath(__file__))
    # gen_image_script_path = os.path.join(cur_script_dir, 'step4_7_call_banana_parallel.py')
    gen_image_script_path = os.path.join(cur_script_dir, 'step4_7_call_gen_image_parallel_subfolder.py')

    cmd = [
        sys.executable,
        gen_image_script_path,
        '--input_dir', args.input_dir,
        '--image_model', args.image_model,
        '--num_process', str(args.num_process),
        '--max_retries', str(args.max_retries),
        '--timeout', str(args.timeout),
        '--cold_start_time', str(args.cold_start_time),
        '--interval', str(args.interval),
        '--max_empty_scans', str(args.max_empty_scans),
        '--res', str(args.res),
        '--mode', str(args.mode),
        '--supplier', str(args.supplier),
    ]
    if args.ar is not None:
        cmd.extend(['--ar', str(args.ar)])
    
    p = subprocess.Popen(cmd, cwd=cwd, preexec_fn=os.setsid)
    return p


def main(args):
    processes = []
    

    if args.action == "all":
        p_gen_instruction = gen_instruction(args)
        p_gen_image = gen_image(args)
        processes = [p_gen_instruction, p_gen_image]
    elif args.action == "gen_instruction":
        p_gen_instruction = gen_instruction(args)
        processes = [p_gen_instruction]
    elif args.action == "gen_image":
        p_gen_image = gen_image(args)
        processes = [p_gen_image]
    else:
        raise ValueError(f"Unknown action: {args.action}")


    try:
        for p in processes:
            p.wait()
    except KeyboardInterrupt:
        # 主进程收到 Ctrl+C，向子进程发 SIGINT
        for p in processes:
            if p.poll() is None:
                os.killpg(os.getpgid(p.pid), signal.SIGINT)
        # 再等一下子进程退出
        for p in processes:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
        sys.exit(1)


if __name__ == "__main__":
    '''
    使用yunwu的Gemini-2.5-pro API。
    --input_dir 图片文件夹路径
    --action 指定要执行的操作。1. all: 顺序调用API生成编辑指令和编辑图片; 2. gen_instruction: 只调用API生成编辑指令; 3. gen_image: 只调用API生成编辑图片
    --system_prompt （只适用于step4_1生成编辑指令）
    --num_process 并行处理的进程数
    --max_retries API调用失败后的重试次数
    --timeout API调用的超时时间
    --cold_start_time 冷启动时间
    --interval 间隔时间
    --max_empty_scans 最大空扫次数

    '''
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", "-i", type=str, required=True, help="step2后得到的图片文件夹路径")
    parser.add_argument("--prompt_file", "-p", type=str, help="用于Gemini的system prompt的json路径")
    parser.add_argument("--instruction_file", "-j", type=str, default=None, help="额外的JSON文件路径，其内容将被转化为JSON字符串并作为instruction")
    parser.add_argument("--action", "-a", type=str, default="all", help="指定要执行的操作。1. all: 顺序调用API生成编辑指令和编辑图片; 2. gen_instruction: 只调用API生成编辑指令; 3. gen_image: 只调用API生成编辑图片")
    parser.add_argument("--instruction_model", type=str, default="gemini-3.1-pro", help="生成图片的模型名称, 目前可选：gemini-2.5-pro（默认）, gemini-3-pro")
    parser.add_argument("--image_model", type=str, choices=["banana", "banana-pro"], default="banana-pro", help="生成图片的模型名称，默认为nano-banana")
    parser.add_argument("--num_process", "-w", type=int, default=8, help="并行处理的进程数")
    parser.add_argument("--num_samples", "-n", type=int, default=10, help="用于T2I的图片数量")
    parser.add_argument("--max_retries", "-r", type=int, default=3, help="API调用失败后的重试次数")
    parser.add_argument("--timeout", "-t", type=int, default=1000, help="API调用的超时时间")
    parser.add_argument("--cold_start_time", type=int, default=600, help="step4_2初次启动等待时间（秒）；-1表示不等待，直接处理所有样本")
    parser.add_argument("--interval", type=int, default=30, help="等待时间间隔（秒）")    
    parser.add_argument("--max_empty_scans", type=int, default=20, help="最大空扫次数")
    parser.add_argument("--mode", type=str, default="ti2i", choices=["t2i", "ti2i"], help="生图模式选择")
    parser.add_argument("--ar", type=str, default=None, help="T2I aspect ratio. If None, randomly sample from valid aspect ratios.")
    parser.add_argument("--res", type=str, default='2K', choices=['1K', '2K'], help="T2I resolution. Only for banana-pro.")
    parser.add_argument("--supplier", type=str, required=True, help="API供应商，名称需要和keys.josn文件内的名称一致。当前支持yunwu和yibu平台。")

    args = parser.parse_args()
    print(args)

    # 将input_dir转换为绝对路径
    args.input_dir = os.path.abspath(args.input_dir)

    main(args)

    