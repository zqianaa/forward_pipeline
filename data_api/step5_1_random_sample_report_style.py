"""
可视化输入输出配对数据的工具模块（支持批量子文件夹处理 & Reference Image）

提供 run_batch_visualization() 和 run_visualization() 函数供外部调用，支持：
- 自动匹配 input_dir 和 output_dir 下的同名子文件夹
- 自动从 reference_dir 提取与 subfolder 同名的参考图
- 为每个子文件夹随机抽样数据对并生成独立的 HTML 可视化报告
- 显示输入/输出图像分辨率
- 可选的L1差异图展示
- 可选的SE3 API生成对比图
"""

import os
import random
import json
import base64
from pathlib import Path
import argparse
import numpy as np
from PIL import Image
import io
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import hmac
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from typing import List, Dict, Optional, Tuple, Any

import requests


# ==============================================================================
# API 相关常量和函数
# ==============================================================================

class APIConfig:
    """API配置常量"""
    HOST = "visual.volcengineapi.com"
    ENDPOINT = "https://visual.volcengineapi.com"
    SERVICE = "cv"
    REGION = "cn-north-1"
    MODEL = "seededit_v3.0"
    DEFAULT_KEY_PATH = "/home/jovyan/pvc-shared/BOOGU/nanobanana_distill/se3_key.json"


class APIClient:
    """SeedEdit API 客户端"""
    
    def __init__(self, access_key: str = None, secret_key: str = None):
        if not access_key or not secret_key:
            access_key, secret_key = self._load_keys_from_file()
        self.access_key = access_key
        self.secret_key = secret_key
    
    @staticmethod
    def _load_keys_from_file() -> Tuple[str, str]:
        with open(APIConfig.DEFAULT_KEY_PATH, "r") as f:
            keys = json.load(f)
        return keys.get("access_key"), keys.get("secret_key")
    
    def _sign_request(self, body: str) -> dict:
        t = datetime.utcnow()
        date = t.strftime("%Y%m%dT%H%M%SZ")
        datestamp = t.strftime("%Y%m%d")
        
        query = "Action=CVProcess&Version=2022-08-31"
        payload_hash = hashlib.sha256(body.encode()).hexdigest()
        canonical_headers = (
            f"content-type:application/json\n"
            f"host:{APIConfig.HOST}\n"
            f"x-content-sha256:{payload_hash}\n"
            f"x-date:{date}\n"
        )
        canonical_request = (
            f"POST\n/\n{query}\n{canonical_headers}\n"
            f"content-type;host;x-content-sha256;x-date\n{payload_hash}"
        )
        
        credential_scope = f"{datestamp}/{APIConfig.REGION}/{APIConfig.SERVICE}/request"
        string_to_sign = (
            f"HMAC-SHA256\n{date}\n{credential_scope}\n"
            f"{hashlib.sha256(canonical_request.encode()).hexdigest()}"
        )
        
        k_date = hmac.new(self.secret_key.encode(), datestamp.encode(), hashlib.sha256).digest()
        k_region = hmac.new(k_date, APIConfig.REGION.encode(), hashlib.sha256).digest()
        k_service = hmac.new(k_region, APIConfig.SERVICE.encode(), hashlib.sha256).digest()
        signing_key = hmac.new(k_service, b"request", hashlib.sha256).digest()
        signature = hmac.new(signing_key, string_to_sign.encode(), hashlib.sha256).hexdigest()
        
        return {
            "X-Date": date,
            "Authorization": (
                f"HMAC-SHA256 Credential={self.access_key}/{credential_scope}, "
                f"SignedHeaders=content-type;host;x-content-sha256;x-date, "
                f"Signature={signature}"
            ),
            "X-Content-Sha256": payload_hash,
            "Content-Type": "application/json"
        }
    
    def call_api(self, image_path: str, instruction: str, retry_num: int = 3) -> Image.Image:
        with open(image_path, "rb") as f:
            image_b64 = base64.b64encode(f.read()).decode()
        
        body = json.dumps({
            "req_key": APIConfig.MODEL,
            "prompt": instruction,
            "binary_data_base64": [image_b64],
            "size": "adaptive",
            "seed": -1,
            "scale": 0.5
        })
        
        for attempt in range(retry_num):
            try:
                headers = self._sign_request(body)
                resp = requests.post(
                    f"{APIConfig.ENDPOINT}?Action=CVProcess&Version=2022-08-31",
                    headers=headers, data=body, timeout=60, verify=False
                )
                result = resp.json()
                img_data = base64.b64decode(result["data"]["binary_data_base64"][0])
                return Image.open(BytesIO(img_data))
            except Exception as e:
                if attempt == retry_num - 1:
                    raise Exception(f"Failed after {retry_num} attempts: {e}")


def process_image_editing_batch(
    pairs: List[dict],
    access_key: str = None,
    secret_key: str = None,
    retry_num: int = 3
) -> Dict[int, Optional[Image.Image]]:
    client = APIClient(access_key, secret_key)
    results = {}
    total = len(pairs)
    
    with ThreadPoolExecutor(max_workers=total) as executor:
        futures = {}
        for idx, pair in enumerate(pairs, start=1):
            instruction = pair["instruction"][0] if pair["instruction"] else ""
            future = executor.submit(client.call_api, pair["input_img"], instruction, retry_num)
            futures[future] = idx
        
        for future in as_completed(futures):
            idx = futures[future]
            try:
                results[idx] = future.result()
                print(f"[{idx}/{total}] SE3 生成成功")
            except Exception as e:
                print(f"[{idx}/{total}] SE3 生成失败: {e}")
                results[idx] = None
    
    return results


# ==============================================================================
# 图像处理工具函数
# ==============================================================================

class ImageUtils:
    
    @staticmethod
    def get_image_resolution(img_path: str) -> Tuple[int, int]:
        with Image.open(img_path) as img:
            width, height = img.size
        return height, width
    
    @staticmethod
    def encode_image_to_base64(img_path: str, quality: int = 95) -> str:
        img = Image.open(img_path).convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        return base64.b64encode(buf.getvalue()).decode("utf-8")
    
    @staticmethod
    def pil_to_base64(img: Image.Image, quality: int = 95) -> str:
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=quality)
        return base64.b64encode(buf.getvalue()).decode("utf-8")
    
    @staticmethod
    def compute_l1_difference(
        input_img_path: str,
        output_img_path: str,
        quality: int = 95
    ) -> Tuple[float, str]:
        img_in = Image.open(input_img_path).convert("RGB")
        img_out = Image.open(output_img_path).convert("RGB")

        if img_in.size != img_out.size:
            img_out = img_out.resize(img_in.size)

        arr_in = np.array(img_in).astype(np.float32)
        arr_out = np.array(img_out).astype(np.float32)

        diff = np.abs(arr_in - arr_out)
        l1_value = float(diff.mean())

        diff_img = Image.fromarray(np.clip(diff, 0, 255).astype(np.uint8))
        buf = io.BytesIO()
        diff_img.save(buf, format="JPEG", quality=quality)
        diff_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        return l1_value, diff_b64


# ==============================================================================
# 数据采样函数
# ==============================================================================

def sample_pairs(input_dir: str, output_dir: str, n: int = 5) -> List[Dict[str, Any]]:
    output_imgs = [
        f for f in os.listdir(output_dir)
        if f.lower().endswith(('.png', '.jpg', '.jpeg'))
    ]
    sampled = random.sample(output_imgs, min(n, len(output_imgs)))

    pairs = []
    for img_file in sampled:
        base_name = Path(img_file).stem
        json_file = f"{base_name}.json"
        input_img_path = os.path.join(input_dir, img_file)
        json_path = os.path.join(input_dir, json_file)
        output_img_path = os.path.join(output_dir, img_file)

        if os.path.exists(json_path) and os.path.exists(input_img_path):
            with open(json_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            
            instruction_fields = {
                k: v for k, v in meta.items()
                if "instruction" in k.lower()
            }
            
            pairs.append({
                "key": meta.get("key", base_name),
                "instruction": meta.get("instruction", []),
                "instruction_fields": instruction_fields,
                "input_img": input_img_path,
                "output_img": output_img_path
            })
    return pairs


# ==============================================================================
# HTML生成器
# ==============================================================================

class HTMLGenerator:
    
    def __init__(
        self,
        pairs: List[Dict[str, Any]],
        visual_L1: bool = True,
        jpeg_quality: int = 95,
        se3_gen: bool = False,
        title: str = "指令编辑数据可视化",
        ref_image_path: str = None
    ):
        self.pairs = pairs
        self.visual_L1 = visual_L1
        self.jpeg_quality = jpeg_quality
        self.se3_gen = se3_gen
        self.sample_count = len(pairs)
        self.se3_images: Dict[int, Optional[Image.Image]] = {}
        self.title = title
        self.ref_image_path = ref_image_path
    
    def _generate_se3_images(self) -> None:
        if self.se3_gen:
            print(f"正在调用 SeedEdit API 批量生成 {self.sample_count} 张图片（线程数={self.sample_count}）...")
            self.se3_images = process_image_editing_batch(self.pairs, retry_num=3)
    
    def _get_css_styles(self) -> str:
        image_flex = '4' if self.se3_gen else '3'
        return f"""
            body {{ font-family: Arial, sans-serif; margin: 20px; background-color: #f9f9f9; padding-top: 60px; }}
            h1 {{ margin-bottom: 5px; }}
            h2.subtitle {{ margin-top: 0; color: #666; font-size: 16px; font-weight: normal; margin-bottom: 20px; }}
            
            .stats-box {{
                position: fixed;
                top: 20px;
                right: 20px;
                background: white;
                padding: 15px 25px;
                border-radius: 8px;
                box-shadow: 0 4px 8px rgba(0,0,0,0.2);
                z-index: 10000;
                font-size: 18px;
                font-weight: bold;
                color: #333;
            }}
            .stats-box .label {{ font-size: 14px; color: #666; font-weight: normal; margin-bottom: 5px; }}
            .stats-box .count {{ font-size: 24px; color: #4CAF50; }}
            
            .ref-section {{ margin-bottom: 30px; padding: 15px; background: #fff; border-radius: 8px; box-shadow: 0 2px 5px rgba(0,0,0,0.1); display: inline-block; }}
            .ref-section h3 {{ margin-top: 0; font-size: 16px; color: #333; }}
            .ref-section img {{ max-height: 250px; border: 1px solid #ccc; border-radius: 6px; cursor: pointer; }}

            .item {{ display: flex; flex-direction: row; align-items: flex-start; margin-bottom: 30px; padding: 15px; background: #fff; border-radius: 8px; box-shadow: 0 2px 5px rgba(0,0,0,0.1); }}
            .meta {{ flex: 1; padding-right: 20px; min-width: 0; }}
            .meta h3 {{ margin: 0; font-size: 16px; color: #333; }}
            .meta p {{ margin: 5px 0; font-size: 14px; color: #555; }}
            .images {{ display: flex; flex-direction: row; gap: 20px; flex: {image_flex}; }}
            .images img {{ max-width: 100%; height: auto; border: 1px solid #ccc; border-radius: 6px; cursor: pointer; }}
            .images > div {{ flex: 1; text-align: center; min-width: 0; }}
            .images p {{ margin: 5px 0; font-size: 14px; color: #444; font-weight: bold; }}

            .rating-buttons {{ display: flex; gap: 0; justify-content: center; margin-top: 10px; }}
            .rating-btn {{ flex: 1; padding: 8px 0; border: 1px solid #ccc; background: white; cursor: pointer; font-size: 14px; font-weight: bold; transition: all 0.3s; }}
            .rating-btn:first-child {{ border-radius: 6px 0 0 6px; border-right: none; }}
            .rating-btn:last-child {{ border-radius: 0 6px 6px 0; }}
            .rating-btn:hover {{ opacity: 0.8; }}
            .rating-btn.pass {{ background: white; color: #333; }}
            .rating-btn.pass.selected {{ background: #c8e6c9; border-color: #4CAF50; color: #2e7d32; }}
            .rating-btn.fail {{ background: white; color: #333; }}
            .rating-btn.fail.selected {{ background: #ffcdd2; border-color: #f44336; color: #c62828; }}

            .modal {{ display: none; position: fixed; z-index: 9999; left: 0; top: 0; width: 100%; height: 100%; background-color: rgba(0,0,0,0.8); align-items: center; justify-content: center; }}
            .modal.show {{ display: flex; }}
            .modal-content {{ max-width: 90%; max-height: 90%; object-fit: contain; }}
            .close {{ position: absolute; top: 20px; right: 35px; color: #fff; font-size: 40px; font-weight: bold; cursor: pointer; z-index: 10001; }}
        """
    
    def _get_javascript(self) -> str:
        return """
            let ratings = {};
            
            function rateItem(itemId, rating) {
                const item = document.querySelector(`[data-item-id="${itemId}"]`);
                const passBtn = item.querySelector('.rating-btn.pass');
                const failBtn = item.querySelector('.rating-btn.fail');
                
                passBtn.classList.remove('selected');
                failBtn.classList.remove('selected');
                
                if (ratings[itemId] === rating) {
                    delete ratings[itemId];
                } else {
                    ratings[itemId] = rating;
                    if (rating === 'pass') {
                        passBtn.classList.add('selected');
                    } else {
                        failBtn.classList.add('selected');
                    }
                }
                
                updateStats();
            }
            
            function updateStats() {
                const passCount = Object.values(ratings).filter(r => r === 'pass').length;
                const totalCount = Object.keys(ratings).length;
                document.getElementById('passCount').textContent = passCount;
                document.getElementById('totalCount').textContent = totalCount;
            }
            
            function openModal(src) {
                var modal = document.getElementById("imgModal");
                var modalImg = document.getElementById("modalImage");
                modalImg.src = src;
                modal.classList.add('show');
            }
            function closeModal() {
                var modal = document.getElementById("imgModal");
                modal.classList.remove('show');
            }
            window.onclick = function(event) {
                var modal = document.getElementById("imgModal");
                if (event.target == modal) {
                    modal.classList.remove('show');
                }
            }
        """
    
    def _generate_item_html(self, idx: int, pair: Dict[str, Any]) -> str:
        input_height, input_width = ImageUtils.get_image_resolution(pair["input_img"])
        output_height, output_width = ImageUtils.get_image_resolution(pair["output_img"])
        
        input_b64 = ImageUtils.encode_image_to_base64(pair["input_img"], quality=self.jpeg_quality)
        output_b64 = ImageUtils.encode_image_to_base64(pair["output_img"], quality=self.jpeg_quality)
        
        instruction_fields_html = ""
        for field_name, field_value in pair.get("instruction_fields", {}).items():
            if isinstance(field_value, list):
                field_display = "<br>".join(str(v) for v in field_value)
            else:
                field_display = str(field_value)
            instruction_fields_html += f"<p><b>{field_name}:</b><br>{field_display}</p>"

        se3_html = ""
        if self.se3_gen and idx in self.se3_images and self.se3_images[idx] is not None:
            se3_b64 = ImageUtils.pil_to_base64(self.se3_images[idx], quality=self.jpeg_quality)
            se3_html = f"""
                <div>
                    <p>SE3 生成</p>
                    <img src="data:image/jpeg;base64,{se3_b64}" onclick="openModal(this.src)" />
                </div>
            """

        l1_html = ""
        diff_html = ""
        if self.visual_L1:
            l1_value, diff_b64 = ImageUtils.compute_l1_difference(
                pair["input_img"], pair["output_img"], quality=self.jpeg_quality
            )
            l1_html = f"<p><b>L1 Difference:</b> {l1_value:.2f}</p>"
            diff_html = f"""
                <div>
                    <p>输入-输出L1差异图</p>
                    <img src="data:image/jpeg;base64,{diff_b64}" onclick="openModal(this.src)" />
                </div>
            """

        return f"""
        <div class="item" data-item-id="{idx}">
            <div class="meta">
                <h3>Index: {idx}</h3>
                <h3>Key: {pair['key']}</h3>
                {instruction_fields_html}
                {l1_html}
            </div>
            <div class="images">
                <div>
                    <p>输入图 ({input_height},{input_width})</p>
                    <img src="data:image/jpeg;base64,{input_b64}" onclick="openModal(this.src)" />
                </div>
                <div>
                    <p>输出图 ({output_height},{output_width})</p>
                    <img src="data:image/jpeg;base64,{output_b64}" onclick="openModal(this.src)" />
                    <div class="rating-buttons">
                        <button class="rating-btn pass" onclick="rateItem({idx}, 'pass')">通过</button>
                        <button class="rating-btn fail" onclick="rateItem({idx}, 'fail')">不通过</button>
                    </div>
                </div>
                {se3_html}
                {diff_html}
            </div>
        </div>
        """
    
    def generate(self, output_html: str) -> None:
        self._generate_se3_images()
        
        se3_suffix = '（含 SE3 生成结果）' if self.se3_gen else ''
        
        # 处理 Reference Image
        ref_html = ""
        if self.ref_image_path and os.path.exists(self.ref_image_path):
            ref_b64 = ImageUtils.encode_image_to_base64(self.ref_image_path, quality=self.jpeg_quality)
            ref_name = os.path.basename(self.ref_image_path)
            ref_html = f"""
            <div class="ref-section">
                <h3>Reference Image: {ref_name}</h3>
                <img src="data:image/jpeg;base64,{ref_b64}" onclick="openModal(this.src)" />
            </div>
            """

        html_content = f"""
    <html>
    <head>
        <meta charset="utf-8">
        <title>{self.title}</title>
        <style>
            {self._get_css_styles()}
        </style>
    </head>
    <body>
        <div class="stats-box">
            <div class="label">通过率统计</div>
            <div class="count"><span id="passCount">0</span>/<span id="totalCount">0</span></div>
        </div>
        
        <h1>{self.title}</h1>
        <h2 class="subtitle">随机抽取 {self.sample_count} 对数据{se3_suffix}</h2>
        
        {ref_html}
    """

        for idx, pair in enumerate(self.pairs, start=1):
            html_content += self._generate_item_html(idx, pair)

        html_content += f"""
        <div id="imgModal" class="modal">
            <span class="close" onclick="closeModal()">&times;</span>
            <img class="modal-content" id="modalImage">
        </div>

        <script>
            {self._get_javascript()}
        </script>
    </body>
    </html>
        """

        with open(output_html, "w", encoding="utf-8") as f:
            f.write(html_content)

        print(f"Visualization saved to {output_html}")


# ==============================================================================
# 主函数和对外接口
# ==============================================================================

def visualize_pairs_to_html(
    pairs: List[Dict[str, Any]],
    output_html: str = "visualization.html",
    visual_L1: bool = True,
    jpeg_quality: int = 95,
    se3_gen: bool = False,
    title: str = "指令编辑数据可视化",
    ref_image_path: str = None
) -> None:
    generator = HTMLGenerator(
        pairs=pairs,
        visual_L1=visual_L1,
        jpeg_quality=jpeg_quality,
        se3_gen=se3_gen,
        title=title,
        ref_image_path=ref_image_path
    )
    generator.generate(output_html)


def run_visualization(
    input_dir: str,
    output_dir: str,
    sample_num: int = 5,
    visual_L1: bool = True,
    jpeg_quality: int = 95,
    se3_gen: bool = False,
    output_html: str = None,
    title: str = "指令编辑数据可视化",
    ref_image_path: str = None
) -> str:
    pairs = sample_pairs(input_dir, output_dir, n=sample_num)
    
    if not pairs:
        raise ValueError(f"未能从 {input_dir} 和 {output_dir} 中采样到有效的数据对")
    
    if output_html is None:
        dt = datetime.now(ZoneInfo("Asia/Shanghai"))
        timestamp = dt.strftime("%Y%m%d_%H%M%S")
        output_html = str(Path(output_dir).parent / f"visualization_{timestamp}.html")
    
    visualize_pairs_to_html(
        pairs=pairs,
        output_html=output_html,
        visual_L1=visual_L1,
        jpeg_quality=jpeg_quality,
        se3_gen=se3_gen,
        title=title,
        ref_image_path=ref_image_path
    )
    
    return output_html


def run_batch_visualization(
    input_dir: str,
    output_dir: str,
    sample_num: int = 5,
    visual_L1: bool = True,
    jpeg_quality: int = 95,
    se3_gen: bool = False,
    reference_dir: str = None
) -> List[str]:
    input_subdirs = {d for d in os.listdir(input_dir) if os.path.isdir(os.path.join(input_dir, d))}
    output_subdirs = {d for d in os.listdir(output_dir) if os.path.isdir(os.path.join(output_dir, d))}
    
    common_subdirs = input_subdirs.intersection(output_subdirs)
    
    if not common_subdirs:
        print(f"警告: 在 {input_dir} 和 {output_dir} 中没有找到匹配的同名子文件夹。")
        return []
        
    print(f"找到 {len(common_subdirs)} 个匹配的子文件夹。开始批量生成报告...")
    
    generated_htmls = []
    for subfolder in sorted(common_subdirs):
        print(f"\n[{subfolder}] 正在处理...")
        sub_input = os.path.join(input_dir, subfolder)
        sub_output = os.path.join(output_dir, subfolder)
        
        # 寻找对应的 Reference Image (支持常见图片格式)
        ref_image_path = None
        if reference_dir and os.path.exists(reference_dir):
            for ext in ['.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG']:
                temp_path = os.path.join(reference_dir, f"{subfolder}{ext}")
                if os.path.exists(temp_path):
                    ref_image_path = temp_path
                    break
            
            if ref_image_path:
                print(f"[{subfolder}] 找到 Reference Image: {ref_image_path}")
            else:
                print(f"[{subfolder}] 警告: 在 {reference_dir} 下未找到名为 {subfolder} 的图片。")

        output_html = os.path.join(output_dir, f"{subfolder}.html")
        title = f"数据可视化 - {subfolder}"
        
        try:
            html_path = run_visualization(
                input_dir=sub_input,
                output_dir=sub_output,
                sample_num=sample_num,
                visual_L1=visual_L1,
                jpeg_quality=jpeg_quality,
                se3_gen=se3_gen,
                output_html=output_html,
                title=title,
                ref_image_path=ref_image_path
            )
            generated_htmls.append(html_path)
        except Exception as e:
            print(f"[{subfolder}] 处理失败: {e}")
            
    print(f"\n批量处理完成！共生成 {len(generated_htmls)} 个 HTML 报告，保存在 {output_dir} 目录下。")
    return generated_htmls


def main():
    parser = argparse.ArgumentParser(description="批量可视化输入输出配对数据(按子文件夹)")
    parser.add_argument("-i", "--input_dir", type=str, required=True, help="输入根目录 (包含多个子文件夹)")
    parser.add_argument("-o", "--output_dir", type=str, required=True, help="输出根目录 (包含多个同名子文件夹)")
    parser.add_argument("-r", "--reference_dir", type=str, default=None, help="参考图目录 (包含与子文件夹同名的图片)")
    parser.add_argument("-n", "--sample_num", type=int, default=5, help="每个子文件夹的随机抽取数量 (默认5)")
    parser.add_argument("-v", "--visual_L1", action="store_true", default=False, help="是否展示L1差异图 (默认开启)")
    parser.add_argument("-q", "--jpeg_quality", type=int, default=95, help="JPEG压缩质量 (1-100，默认95)")
    parser.add_argument("--se3_gen", action="store_true", help="调用 SE3 API 生成对比图")
    args = parser.parse_args()

    run_batch_visualization(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        sample_num=args.sample_num,
        visual_L1=args.visual_L1,
        jpeg_quality=args.jpeg_quality,
        se3_gen=args.se3_gen,
        reference_dir=args.reference_dir
    )


if __name__ == "__main__":
    main()


# ==============================================================================
# 参考命令
# ==============================================================================
'''
# 命令行使用
python step5_random_sample_report.py \
    --input_dir "/path/to/step2_root" \
    --output_dir "/path/to/step4_root" \
    --reference_dir "/path/to/reference_images" \
    --sample_num 10 \
    --visual_L1 \
    --se3_gen
'''