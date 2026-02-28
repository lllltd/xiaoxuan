from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

#tokenizer = AutoTokenizer.from_pretrained("seyonec/Chemformer")
#model = AutoModelForCausalLM.from_pretrained("seyonec/Chemformer")
"""
def generate_candidates(prompt):
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        outputs = model.generate(**inputs, max_length=100, num_return_sequences=3)
    smiles_list = [tokenizer.decode(out, skip_special_tokens=True) for out in outputs]
    return smiles_list

def generate_candidates(prompt):
    return ("CCCCCCCCCCCCCCCC[N+](C)(C)CCCNC(=O)CCCCCCCCCCCCCCC.[Br-]")
"""
# chem_mol_assistant/agents/generator_agent.py

import sys
import os
from dotenv import load_dotenv

# 添加路径，确保可以 import molgpt 下的模块
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from molgpt.generate.generate_molecules import generate_molecules_for_agent
import re
import math
import requests
import re
import math
import os
import re
import math
import json
from typing import List, Tuple
import os
from dotenv import load_dotenv
from openai import OpenAI

# 加载环境变量
load_dotenv()

# 初始化DeepSeek客户端
client = OpenAI(
    api_key=os.getenv('DEEPSEEK_API'),
    base_url="https://api.deepseek.com/v1"
)

# 默认值定义
DEFAULT_SCAFFOLD = "c1c[nH+]c[nH]1"
DEFAULT_IE = 0.99
DEFAULT_LD50 = 1500  # log10(1500) ≈ 3.176
DEFAULT_GEN_SIZE = 50

def get_completion(prompt: str) -> str:
    """调用DeepSeek API获取响应"""
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content

def parse_with_regex(prompt: str) -> Tuple[List[str], List[List[float]], int]:
    """使用正则表达式解析prompt"""
    scaffold_conditions = []
    gen_size = DEFAULT_GEN_SIZE
    ie_val = None
    logld = None

    # 1. 常见骨架关键词映射
    scaffold_keywords = {
        "咪唑": "n1cncc1", "imidazole": "n1cncc1",
        "噻唑": "c1cscn1", "thiazole": "c1cscn1",
        "吡啶": "n1ccccc1", "pyridine": "n1ccccc1",
        "吡咯": "c1c[nH]cc1", "pyrrole": "c1c[nH]cc1",
        "苯": "c1ccccc1", "benzene": "c1ccccc1"
    }
    
    # 2. 生成数量解析
    if match_gen := re.search(r"生成\s*(\d+)\s*个", prompt):
        gen_size = int(match_gen.group(1))

    # 3. 显式SMILES解析
    if matches := re.findall(r"(?:骨架为|以)?\s*([A-Za-z0-9@+\-\[\]\(\)=#\\/]{5,})\s*(?:为骨架)?", prompt):
        scaffold_conditions.extend(smi.strip() for smi in matches if any(c in smi for c in "=#[]()/\\"))

    # 4. IE值解析
    if match_ie := re.search(r"IE\s*[>=<]?\s*(\d+\.?\d*)", prompt, re.IGNORECASE):
        ie_val = float(match_ie.group(1))

    # 5. LD50解析并转换为log10
    if match_ld50 := re.search(r"LD50\s*[^0-9]*?(\d+\.?\d*)", prompt, re.IGNORECASE):
        ld50_val = float(match_ld50.group(1))
        logld = round(math.log10(ld50_val), 3) if ld50_val > 0 else None

    # 添加关键词匹配的骨架
    scaffold_conditions.extend(smi for kw, smi in scaffold_keywords.items() if kw in prompt)
    
    return scaffold_conditions, [[logld, ie_val]], gen_size

def parse_with_deepseek(prompt: str) -> Tuple[List[str], List[List[float]], int]:
    """使用DeepSeek API解析复杂prompt，添加对比较表达式的处理"""
    system_prompt = """请从文本中提取以下信息，返回严格的JSON格式：
    {
        "scaffold_conditions": ["SMILES字符串"],
        "property_conditions": [[LD50数值, IE数值]],  // 只返回数值，不要比较符号
        "gen_size": 数量
    }
    注意：property_conditions中只应包含数字，不要包含>、<等比较符号"""
    
    try:
        response = get_completion(system_prompt + "\n用户输入：" + prompt)
        json_str = response[response.find("{"):response.rfind("}")+1]
        data = json.loads(json_str)
        
        # 增强的数值提取处理
        def extract_value(val):
            if val is None:
                return None
            if isinstance(val, (int, float)):
                return float(val)
            # 处理可能包含比较符号的情况
            if isinstance(val, str):
                # 提取字符串中的第一个数值
                match = re.search(r"(\d+\.?\d*)", val)
                return float(match.group(1)) if match else None
            return None

        # 处理property_conditions
        prop_conditions = []
        for cond in data.get("property_conditions", [[None, None]]):
            raw_ld50, raw_ie = cond
            ld50 = extract_value(raw_ld50)
            ie = extract_value(raw_ie)
            
            # 计算logLD50（确保值为正）
            logld = round(math.log10(ld50), 3) if ld50 and ld50 > 0 else None
            prop_conditions.append([logld, ie])
        
        return (
            data.get("scaffold_conditions", []),
            prop_conditions,
            int(data.get("gen_size", DEFAULT_GEN_SIZE)) if data.get("gen_size") else DEFAULT_GEN_SIZE
        )
        
    except Exception as e:
        print(f"DeepSeek解析失败: {e}")
        return [], [[None, None]], DEFAULT_GEN_SIZE

def parse_prompt(prompt: str) -> Tuple[List[str], List[List[float]], int]:
    """
    完整解析流程：
    1. 尝试正则解析
    2. 失败则用DeepSeek解析
    3. 设置各项默认值
    """
    # 第一阶段：正则解析
    scaffolds, props, size = parse_with_regex(prompt)
    
    # 第二阶段：如果未解析到骨架，使用DeepSeek
    if not scaffolds:
        scaffolds, props, size = parse_with_deepseek(prompt)
    
    # 第三阶段：设置默认值
    scaffolds = scaffolds or [DEFAULT_SCAFFOLD]
    size = size if size and size > 0 else DEFAULT_GEN_SIZE
    
    # 处理属性条件
    final_props = []
    for cond in props if props else [[None, None]]:
        logld, ie = cond
        # 设置LD50默认值（确保使用log10值）
        final_logld = logld if logld is not None else round(math.log10(DEFAULT_LD50), 3)
        # 设置IE默认值
        final_ie = ie if ie is not None else DEFAULT_IE
        final_props.append([final_logld, final_ie])
    
    return scaffolds, final_props, size


"""
def parse_prompt(prompt: str):
    scaffold_conditions = []
    gen_size = 50  # 默认生成数量
    # ===== 1. 关键词提取（常见骨架） =====
    if "咪唑" in prompt or "imidazole" in prompt:
        scaffold_conditions.append("n1cncc1")
    if "噻唑" in prompt or "thiazole" in prompt:
        scaffold_conditions.append("c1cscn1")
    if "吡啶" in prompt or "pyridine" in prompt:
        scaffold_conditions.append("n1ccccc1")
    if "吡咯" in prompt or "pyrrole" in prompt:
        scaffold_conditions.append("c1c[nH]cc1")
    if "苯" in prompt or "benzene" in prompt:
        scaffold_conditions.append("c1ccccc1")
    # 解析生成数量，匹配“生成100个”或“生成100个分子”等表达
    match_gen = re.search(r"生成\s*(\d+)\s*个", prompt)
    if match_gen:
        gen_size = int(match_gen.group(1))

    # ===== 2. 明确的SMILES骨架 =====
    match_smiles = re.findall(r"(?:骨架为|以)?\s*([A-Za-z0-9@+\-\[\]\(\)=#\\/]{5,})\s*(?:为骨架)?", prompt)
    for smi in match_smiles:
        if any(c in smi for c in "=#[]()/\\"):
            scaffold_conditions.append(smi.strip())

    # ===== 3. IE 提取 =====
    ie_val = None
    match_ie = re.search(r"IE\s*[>=<]?\s*(\d+\.?\d*)", prompt, re.IGNORECASE)
    if match_ie:
        ie_val = float(match_ie.group(1))

    # ===== 4. LD50 提取并转 log10 =====
    logld = None
    match_ld50 = re.search(r"LD50\s*[^0-9]*?(\d+\.?\d*)", prompt, re.IGNORECASE)
    if match_ld50:
        ld50_val = float(match_ld50.group(1))
        if ld50_val > 0:
            logld = round(math.log10(ld50_val), 3)

    # ===== 构造返回结果：二维列表，每行为一组条件 =====
    property_conditions = [[logld, ie_val]]

    return scaffold_conditions or [], property_conditions, gen_size
"""

import pandas as pd

def generate_and_save(prompt: str):
    scaffold_conditions, property_conditions, gen_size = parse_prompt(prompt)
    print(scaffold_conditions, property_conditions, gen_size )

    # ===== 构造文件名后缀 =====
    suffix_parts = []

    # 1. 添加骨架名或SMILES片段（最多1~2个）
    if scaffold_conditions:
        for scaf in scaffold_conditions:
            if len(scaf) > 20:
                suffix_parts.append("SMILES")  # 太长可能是SMILES
            else:
                suffix_parts.append(scaf.replace(" ", "").replace("=", "").replace("#", ""))

    # 2. 添加 IE 和 LD50 条件
    # 解包属性条件
    logld, ie = property_conditions[0] if property_conditions else (None, None)

    # 构造后缀
    if ie is not None:
        suffix_parts.append(f"IE{int(ie * 100)}")
    if logld is not None:
        suffix_parts.append(f"LD50_{round(logld, 2)}")


    # 合并后缀
    suffix = "_".join(suffix_parts) if suffix_parts else "no_condition"
    csv_filename = f"molgpt/generate/generated_mols_{suffix}.csv"
    

    # ===== 调用生成器 =====
    generate_molecules_for_agent(
        model_weight='molgpt/generate/logld_ie_scaffold.pt',
        scaffold_conditions=scaffold_conditions,
        property_conditions=property_conditions,
        gen_size=gen_size,
        csv_name=os.path.splitext(csv_filename)[0]  # 不要加.csv后缀
    )
    # 读取生成的 CSV 文件
    df = pd.read_csv(csv_filename)

    # 去重 smiles 列
    df_unique = df.drop_duplicates(subset=['smiles'])

    # 保存去重后的文件，覆盖原文件或另存
    df_unique.to_csv(csv_filename, index=False)

    return os.path.abspath(csv_filename)
