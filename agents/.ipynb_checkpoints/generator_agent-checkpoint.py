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

# 添加路径，确保可以 import molgpt 下的模块
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from molgpt.generate.generate_molecules import generate_molecules_for_agent
# 第1步：prompt → scaffold + props
def parse_prompt(prompt: str):
    scaffold_conditions = []
    property_conditions = [None, None]  # [logld, ie]

    if "咪唑" in prompt or "imidazole" in prompt:
        scaffold_conditions.append("n1cncc1")
    if "噻唑" in prompt or "thiazole" in prompt:
        scaffold_conditions.append("c1cscn1")

    import re
    match_ie = re.search(r"IE\s*[>=<]\s*(\d+)", prompt, re.IGNORECASE)
    if match_ie:
        property_conditions[1] = float(match_ie.group(1))

    match_logld = re.search(r"logLD50\s*[>=<]\s*(\d+\.?\d*)", prompt, re.IGNORECASE)
    if match_logld:
        property_conditions[0] = float(match_logld.group(1))

    return scaffold_conditions or None, property_conditions

def generate_candidates(prompt):
    """
    智能体入口函数：根据 prompt 调用生成模型
    """
    try:
        smiles_list = generate_molecules_for_agent(prompt, num_return_sequences=5)
        return smiles_list
    except Exception as e:
        print(f"❌ 分子生成失败: {e}")
        return []
