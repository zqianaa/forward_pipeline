import base64
import json
import os
import json
import requests
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
from tqdm import tqdm
from io import BytesIO
from PIL import Image
import torch.multiprocessing as mp
from pathlib import Path
from tqdm import tqdm
from functools import partial
import sys
import re
from local_api_logger import set_log_dir, log_completion
import random
from yibu_nb_parse import yibu_extract_image_base64


banana_pro_aspect_ratio_to_resolution = {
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

banana_pro_aspect_ratio_to_resolution_2k = {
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

banana_aspect_ratio_to_resolution = {
    "1:1": (1024, 1024),
    "2:3": (832, 1248),
    "3:2": (1248, 832),
    "3:4": (864, 1184),
    "4:3": (1184, 864),
    "4:5": (896, 1152),
    "5:4": (1152, 896),
    "9:16": (768, 1344),
    "16:9": (1344, 768),
    "21:9": (1536, 672),
}


class Base_API:
    def __init__(self, config, **kwargs):
        '''
        config:
        {
            "api_config": {
                "supplier": <供应商名称，对应keys.json中的供应商名称>,
                "model": <模型名称>,
                "api_key": <API_KEY>,
                "max_retries": <失败重试次数>,
                "timeout": <响应超时时间>
            },
            "generationConfig": <生成配置，参考官方文档，每个模型不一样>,
            "logger_root": <日志保存路径>,
            "T2I_FLAG": <是否为T2I模式, BOOL>,
        }
        '''
        self.config = config
        self.model_name_correction()  # should run before running set_target_url()
        self.set_headers()
        self.set_target_url()
        self.set_logger()
    
    def set_logger(self):
        logger_root = self.config.get('logger_root', './logs')
        supplier = self.config['api_config']['supplier']
        api_key_last_ten_digits = self.config['api_config']['api_key'][-10:]
        # create logger directory
        os.umask(0o001)  # 设置文件权限
        logger_dir = Path(logger_root) / supplier / api_key_last_ten_digits
        logger_dir.mkdir(parents=True, exist_ok=True)   
        set_log_dir(str(logger_dir))

    
    def image_to_bytes(self, image, format="JPEG"):
        """PIL.Image 转 bytes"""
        buf = BytesIO()
        image.save(buf, format=format)
        return buf.getvalue()

    def set_headers(self):
        api_key = self.config['api_config']['api_key']
        self.headers = {
            "Authorization": api_key,
            "Content-Type": "application/json"
        }
    
    def set_target_url(self):
        raise NotImplementedError
    
    def img_to_base64(self, img):
        img_bytes = self.image_to_bytes(img, format=img.format)
        base64_img = base64.b64encode(img_bytes).decode('utf-8')
        return base64_img
    
    def call_api(self, sample, **kwargs):
        raise NotImplementedError
    
    def format_message(self, **kwargs):
        raise NotImplementedError

    def model_name_correction(self):
        raise NotImplementedError
    
    def parse_json_response(self, raw):
        """
        清洗并校验大模型回复，使其符合json的合法输出
        1. 字符串常量 "None"
        2. 一个包含指定字段的 JSON 对象

        Parameters
        ----------
        raw : str
            大模型返回的原始字符串。

        Returns
        -------
        dict or None
        """
        # if raw is None:
        #     return None

        # 1. 去掉首尾空白
        text = raw.strip()

        # === 新增逻辑：优先尝试从任意位置提取 ```json ... ``` 或 ``` ... ``` 中的内容 ===
        # 匹配 ```json\n...\n``` 或 ```\n...\n```，支持跨多行、前后有任意内容
        match = re.search(r'```(?:json)?\s*\n([\s\S]*?)\n```', text)
        if match:
            text = match.group(1).strip()

        # 2. 去掉可能的 Markdown 代码块标记
        text = re.sub(r'^```(?:json)?\s*\n', '', text)   # 开头 ```json 或 ```
        text = re.sub(r'\n```\s*$', '', text)            # 结尾 ```

        text = text.strip()

        # 3. 尝试按 JSON 解析，解析失败则返回原始字符串
        # data = json.loads(text)
        try:
            data = json.loads(text)
        except Exception as e:
            # print(f"⚠️ Warning: {e}. Failed to load as json data, return raw string:\n{raw}")
            # return None
            # data = raw
            data = raw
            # data = None

        return data


class Yunwu_API_Gemini(Base_API):
    '''
    call gemini via yunwu api
    '''
    def model_name_correction(self):
        if self.config['api_config']['model'] == "gemini-3.1-pro":
            self.config['api_config']['model'] = "gemini-3.1-pro-preview"
        # gemini-2.5-pro名称不用改
        elif self.config['api_config']['model'] == "gemini-2.5-pro":
            pass
        elif self.config['api_config']['model'] == "gemini-3-flash":
            self.config['api_config']['model'] == "gemini-3-flash-preview"
        else:
            raise ValueError(f"Invalid model name: {self.config['api_config']['model']}")
    
    def set_target_url(self):
        model_name = self.config['api_config']['model']
        self.target_url = f"https://yunwu.ai/v1beta/models/{model_name}"

    def format_message(self, **kwargs):
        basic_template = {
            "systemInstruction": {
                "parts": [
                    {
                        "text": kwargs['system_prompt']
                    }
                ],
            },
            "contents": [
                {
                    "role": "user",
                    "parts": []
                }
            ],
            "generationConfig": kwargs['generationConfig']
        }

        for i, (base64_img, img_mime_type) in enumerate(zip(kwargs['base64_imgs'], kwargs['img_mime_types'])):
            basic_template["contents"][0]["parts"].append({
                "text": f"This is the {i+1}-th image.\n"
            })
            basic_template["contents"][0]["parts"].append({
                "inline_data": {
                    "mime_type": img_mime_type,
                    "data": base64_img
                }
            })
        
        if kwargs['instruction']:
            basic_template["contents"][0]["parts"].append({
                "text": f"Your task is: {kwargs['instruction']}"
            })
        
        # T2I 没有给具体指令的情况下，需要补充一个user prompt，否则会报错
        if self.config['T2I_FLAG'] and len(basic_template["contents"][0]["parts"]) == 0:
            basic_template["contents"][0]["parts"].append({
                "text": "Please generate the image generation instruction."
            })

        
        payload = json.dumps(basic_template)
        # print(payload)
        return payload

    def format_response(self, response):
        result = {"caption": "", "thought": "", "tokens": {}}
        data = response.json()
        if "candidates" not in data or not data["candidates"]:
            return result

        parts = data["candidates"][0]["content"]["parts"]
        text_out, thoughts = "", []
        for part in parts:
            if "thought" in part:
                thoughts.append(part.get("text", "").strip())
            else:
                text_out += part.get("text", "").strip() + "\n"

        print(text_out)

        usage = data.get("usageMetadata", {})
        tokens = {
            "prompt": usage.get("promptTokenCount", 0),
            "candidates": usage.get("candidatesTokenCount", 0),
            "total": usage.get("totalTokenCount", 0),
            "thoughts": usage.get("thoughtsTokenCount", 0),
        }

        result.update(
            {
                "caption": self.parse_json_response(text_out.strip()),
                "thought": "\n".join(thoughts),
                "tokens": tokens
            }
        )

        return result

    def save_result(self, sample, result, output_dir = None):
        """
        保存结果到JSON文件
        
        Args:
            img_path: 图片路径
            result: 结果字典，其中result['caption']可以是str或dict类型
        """
        img_path = Path(sample["image"][0])
        if output_dir is None:
            output_dir = img_path.parent
        else:
            output_dir = Path(output_dir)
        
        json_path = output_dir / (img_path.stem + '.json')

        # 构建基础数据
        data = {
            "key": img_path.stem,           # 不带扩展名的文件名
            "img_path": None if self.config['T2I_FLAG'] else os.path.abspath(str(img_path)),      # 原图完整路径
            "instruction_model": self.config['api_config']['model'],
            "status": "failed"
        }
        
        # 获取caption
        caption = result.get('caption', None) if isinstance(result, dict) else None
        
        if caption is None:
            print(f"⚠️ Warning: The API's response is invalid for image {img_path}")
            data['error_msg'] = "The API's response is invalid."
        elif isinstance(caption, str):
            # 如果caption是字符串，直接包装成列表
            data['instruction'] = [caption]
            data['status'] = "success"
        elif isinstance(caption, dict):
            # 如果caption是字典，按优先级查找instruction相关字段
            instruction = None
            
            # 按优先级查找
            for key in ['instruction', 'instruction_en', 'instruction_ch']:
                if key in caption:
                    instruction = caption[key]
                    break
            
            if instruction is None:
                print(f"⚠️ Warning: Cannot find 'instruction', 'instruction_en', or 'instruction_ch' in caption: {caption}.\nImage path: {img_path}")        
            elif isinstance(instruction, list):
                data['instruction'] = instruction
            elif isinstance(instruction, str):  # 确保instruction是列表
                data['instruction'] = [instruction]
            else:
                print(f"⚠️ Warning: The type of instruction should be list or str, but got {type(instruction)} in caption: {caption}.\nImage path: {img_path}")
                data['error_msg'] = f"The type of instruction should be list or str, but got {type(instruction)}"
            
            # 将caption中的其他字段也添加到data中
            for key, value in caption.items():
                if key != 'instruction':
                    data[key] = value
            
            data['status'] = "success"
        else:
            print(f"⚠️ Warning: The type of caption should be dict or str, but got {type(caption)}.\nImage path: {img_path}, result: {result}")
            data['error_msg'] = f"The type of caption should be dict or str, but got {type(caption)}"
        
        # 写入JSON文件
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            
    def call_api(self, sample, **kwargs):
        '''
        sample = {
            "image": [path1, path2],
            "instruction": "xxx",
            "system_prompt": "xxx",
        }
        '''

        result = {"caption": None, "thought": None, "tokens": {}}
        # 载入图片
        base64_imgs = []
        img_mime_types = []
        T2I_FLAG = self.config['T2I_FLAG']
        if not T2I_FLAG:  # 如果不是T2I模式，需要加载图片
            for img_path in sample.get("image"):
                if not img_path or not os.path.exists(img_path):
                    print(f"image not found for {img_path}, skipping...")
                    return result
                
                img_mime_type = "image/jpeg" if (img_path.endswith(".jpg") or img_path.endswith(".jpeg") ) else "image/png"

                try:
                    with Image.open(img_path) as img:
                        base64_imgs.append(self.img_to_base64(img))
                except Exception as e:
                    print(f"Error processing image: {img_path}, error: {e}, skipping...")
                    return result

                img_mime_types.append(img_mime_type)

        instruction = sample.get('instruction', None)
        system_prompt = sample['system_prompt']
        payload = self.format_message(
            base64_imgs=base64_imgs,
            img_mime_types=img_mime_types,
            generationConfig=self.config['generationConfig'],
            instruction=instruction,
            system_prompt=system_prompt,
        )
        
        max_retries = self.config['api_config'].get('max_retries', 3)
        timeout = self.config['api_config'].get('timeout', 180)
        for attempt in range(max_retries):
            try:
                response = requests.post(self.target_url, headers=self.headers, data=payload, timeout=timeout)
                response.raise_for_status()
                log_completion(
                    model=self.config['api_config']['model'].split(":")[0],
                    request_data=json.loads(payload),
                    response_data=response.json(),
                )  # 进行日志记录，信息归档
                result = self.format_response(response)
                break

            except Exception as e:
                print(f"API调用失败 ({sample['image']}, 尝试 {attempt+1}/{max_retries}): {e}")
                time.sleep(2*attempt)

        return result


class Yunwu_API_NanoBanana(Base_API):
    '''
    NanoBanana API
    目前暂定只支持单图输入输出
    '''
    def __init__(self, config, **kwargs):
        super().__init__(config)

    def set_target_url(self):
        model_name = self.config['api_config']['model']
        self.target_url = f"https://yunwu.ai/v1beta/models/{model_name}"

    def model_name_correction(self):
        if self.config['api_config']['model'] == "banana":
            self.config['api_config']['model'] = "gemini-2.5-flash-image:generateContent"
            # 定义不同分辨率的映射
            self.aspect_ratio_to_resolution = banana_aspect_ratio_to_resolution
        elif self.config['api_config']['model'] == "banana-pro":
            self.config['api_config']['model'] = "gemini-3-pro-image-preview:generateContent"
            # 定义不同分辨率的映射
            if self.config['generationConfig']['imageConfig']['imageSize'] == '1K':
                self.aspect_ratio_to_resolution = banana_pro_aspect_ratio_to_resolution
            elif self.config['generationConfig']['imageConfig']['imageSize'] == '2K':
                self.aspect_ratio_to_resolution = banana_pro_aspect_ratio_to_resolution_2k
            else:
                raise ValueError(f"Invalid image size: {self.config['generationConfig']['imageConfig']['imageSize']}")
        else:
            raise ValueError(f"Invalid model name: {self.config['api_config']['model']}")
        
    def find_best_resolution(self, width, height, mapping):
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

    def format_message(self, **kwargs):
        # 基础模板
        generationConfig = kwargs.get('generationConfig', None)
        if not self.config['T2I_FLAG']:  # 如果不是T2I模式，需要清除分辨率设置
            generationConfig['imageConfig'].pop('aspectRatio', None)
        basic_template = {
            "contents": [
                {
                    "role": "user",
                    "parts": []
                }
            ],
            "generationConfig": generationConfig
        }

        for i, (base64_img, img_mime_type) in enumerate(zip(kwargs['base64_imgs'], kwargs['img_mime_types'])):
            basic_template["contents"][0]["parts"].append({
                "text": f"This is the {i+1}-th input image.\n"
            })
            basic_template["contents"][0]["parts"].append({
                "inline_data": {
                    "mime_type": img_mime_type,
                    "data": base64_img
                }
            })
        
        basic_template["contents"][0]["parts"].append({
            "text": f"Your task is: {kwargs['instruction']}"
        })

        
        payload = json.dumps(basic_template)

        return payload

    def format_response(self, response):
        data = response.json()
        if "candidates" not in data or not data["candidates"]:
            return {"response": None}

        parts = data["candidates"][0]["content"]["parts"]
        results = {"response": []}
        for part in parts:
            if "text" in part.keys() and part["text"]:
                results["response"].append({"text": part.get("text", "").strip()})
            if "inlineData" in part.keys() and part["inlineData"]:
                results["response"].append({"image": part["inlineData"]["data"]})

        return results

    def call_api(self, sample, **kwargs):
        '''
        sample = {
            "image": [path1, path2],
            "instruction": "xxx",
            "output_path": yyy.png,
        }
        '''

        # 载入图片
        base64_imgs = []
        img_mime_types = []
        for img_path in sample.get("image"):
            if not img_path or not os.path.exists(img_path):
                print(f"image not found for {img_path}")
                raise FileNotFoundError(f"image not found: {img_path}")
            img_mime_type = "image/jpeg" if (img_path.endswith(".jpg") or img_path.endswith(".jpeg") )else "image/png"

            try:
                with Image.open(img_path) as img:
                    width, height = img.size
                    best_w, best_h = self.find_best_resolution(width, height, self.aspect_ratio_to_resolution)
                    if width != best_w or height != best_h:
                        raise Exception(f"Image {img_path} is not in expected size, expected {best_w}x{best_h}, but got {width}x{height}")
                    base64_imgs.append(self.img_to_base64(img))
            except Exception as e:
                print(f"Error processing image: {img_path}, error: {e}")
                return {"response": None}

            img_mime_types.append(img_mime_type)
        
        # T2I模式下，如果没有指定分辨率，随机选择
        if self.config['T2I_FLAG'] and self.config['generationConfig']['imageConfig']['aspectRatio'] == None:
            self.config['generationConfig']['imageConfig']['aspectRatio'] = random.choice(list(self.aspect_ratio_to_resolution.keys()))

        instruction = sample['instruction'][0]
        payload = self.format_message(
            base64_imgs=base64_imgs,
            img_mime_types=img_mime_types,
            generationConfig=self.config['generationConfig'],
            instruction=instruction
        )
        
        max_retries = self.config['api_config'].get('max_retries', 3)
        timeout = self.config['api_config'].get('timeout', 180)
        for attempt in range(max_retries):
            try:
                response = requests.post(self.target_url, headers=self.headers, data=payload, timeout=timeout)
                response.raise_for_status()

                # 日志记录
                log_completion(
                    model=self.config['api_config']['model'].split(":")[0],
                    request_data=json.loads(payload),
                    response_data=response.json(),
                )

                return self.format_response(response)

            except Exception as e:
                print(f"API调用失败 ({sample['image']}, 尝试 {attempt+1}/{max_retries}): {e}")
                time.sleep(2*attempt)

        return {"response": None}

    def save_image_from_b64(self, b64_data, save_path):
        try:
            image_data = base64.b64decode(b64_data)  
            with open(save_path, "wb") as f:
                f.write(image_data)            
            
        except Exception as e:
            print(f"ERROR [b64 decoding], error: {e}")

    def save_result(self, sample, result):
        if result is None or result['response'] is None:
            print(f"Fail to generate response for {sample['image']}")
            return

        # TODO: 多图/图文交织的情况下需要保存成图片+json的形式
        # 目前只保存第一张图片
        for i, result_item in enumerate(result['response']):
            if "image" in result_item.keys():
                output_path = Path(sample['output_path'])
                output_path.parent.mkdir(parents=True, exist_ok=True)
                self.save_image_from_b64(result_item["image"], output_path)
                break


class Yibu_API_Gemini(Yunwu_API_Gemini):
    
    def set_target_url(self):
        model_name = self.config['api_config']['model']
        self.target_url = f"https://yibu.pro/v1beta/models/{model_name}"


class Yibu_API_NanoBanana(Yunwu_API_NanoBanana):
    
    def set_target_url(self):
        model_name = self.config['api_config']['model']
        self.target_url = f"https://yibu.pro/v1beta/models/{model_name}"
    
    
    # def format_response(self, response):
    #     data = response.json()
    #     # for debug, save data to json file
    #     with open('data.json', 'w') as f:
    #         json.dump(data, f, indent=4)
    #     if "candidates" not in data or not data["candidates"]:
    #         return {"response": None}

    #     parts = data["candidates"][0]["content"]["parts"]
    #     results = {"response": []}
    #     for part in parts:
    #         if "text" in part.keys() and part["text"]:
    #             # TODO: 文本提取
    #             results["response"].append({"text": ""})
    #             image_b64 = yibu_extract_image_base64(part.get("text", ""))
    #             results["response"].append({"image": image_b64})

    #     return results
