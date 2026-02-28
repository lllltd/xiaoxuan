import pandas as pd
import numpy as np
import joblib
from rdkit import Chem
from rdkit.Chem import MACCSkeys
from transformers import AutoTokenizer, AutoModel
import torch
import xgboost as xgb

# ========== 初始化模型路径 ==========
LD50_MODEL_PATH = 'models/optimized_ld50_log10_model-maccs-rf.pkl'
LD50_SCALER_PATH = 'models/ld50_maccs_scaler.pkl'
IE_MODEL_PATH = 'models/ie_xgb_model.json'
CHEMBERTA_PATH = 'models/ChemBERTa-77M-MTR'

# ========== 加载模型 ==========
ld50_model = joblib.load(LD50_MODEL_PATH)
ld50_scaler = joblib.load(LD50_SCALER_PATH)
ie_tokenizer = AutoTokenizer.from_pretrained(CHEMBERTA_PATH)
ie_model = AutoModel.from_pretrained(CHEMBERTA_PATH)
ie_xgb = xgb.XGBRegressor()
ie_xgb.load_model(IE_MODEL_PATH)

# ========== 工具函数 ==========
def smiles_to_maccs(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol:
        maccs = MACCSkeys.GenMACCSKeys(mol)
        return np.array(maccs)
    else:
        return None

def get_chemberta_embeddings(smiles_list, tokenizer, model):
    input_ids = tokenizer(smiles_list, padding=True, truncation=True, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**input_ids)
        embeddings = outputs.last_hidden_state
    pooled_embeddings = torch.mean(embeddings, dim=1)
    return pooled_embeddings.numpy()

def get_main_fragment_smiles(smi):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    frags = Chem.GetMolFrags(mol, asMols=True)
    if not frags:
        return None
    main_mol = max(frags, key=lambda m: m.GetNumAtoms())
    return Chem.MolToSmiles(main_mol)

# ========== 主函数：用于Streamlit调用 ==========
def predict_properties(smiles_list, concentration_mM=1.0):
    valid_smiles = []
    ld50_features = []
    ie_features = []
    print(f"DEBUG - Using concentration: {concentration_mM} mM")

    for smi in smiles_list:
        cleaned_smi = get_main_fragment_smiles(smi)
        if cleaned_smi:
            maccs_fp = smiles_to_maccs(cleaned_smi)
            if maccs_fp is not None:
                valid_smiles.append(cleaned_smi)
                ld50_features.append(maccs_fp)
                ie_features.append(cleaned_smi)

    if not valid_smiles:
        return pd.DataFrame(columns=["SMILES", "Predicted_IE", "Predicted_LD50_log10", "Predicted_LD50"])

    # ========== LD50预测 ==========
    X_ld50 = np.array(ld50_features)
    X_ld50_scaled = ld50_scaler.transform(X_ld50)
    pred_log10 = ld50_model.predict(X_ld50_scaled)
    pred_ld50 = np.power(10, pred_log10)

    # ========== IE预测 ==========
    embeddings = get_chemberta_embeddings(ie_features, ie_tokenizer, ie_model)
    emb_df = pd.DataFrame(embeddings, columns=[f"x{i}" for i in range(embeddings.shape[1])])
    emb_df["Concentration_mM"] = concentration_mM
    ie_pred = ie_xgb.predict(emb_df)

    # ========== 构造结果表 ==========
    result_df = pd.DataFrame({
        "SMILES": valid_smiles,
        "Predicted_IE": np.round(ie_pred, 2),
        "Predicted_LD50_log10": np.round(pred_log10, 2),
        "Predicted_LD50": np.round(pred_ld50, 2)
    })

    return result_df
