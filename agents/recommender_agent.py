import os
import json
import pandas as pd
import numpy as np
import joblib
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs, MACCSkeys
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv
from openai import OpenAI
import torch
import xgboost as xgb
from transformers import AutoTokenizer, AutoModel

load_dotenv()

class ReasonerAgent:
    def __init__(self):
        self.client = OpenAI(
            api_key=os.getenv('DEEPSEEK_API'),
            base_url="https://api.deepseek.com/v1"
        )

    def ask(self, question: str) -> dict:
        response = self.client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": question}],
        )
        answer = response.choices[0].message.content
        return {
            "answer": answer,
            "context": "",  # If API supports context in future, adjust here
        }

class PredictorAgent:
    def __init__(self):
        # Initialize model paths
        self.LD50_MODEL_PATH = 'models/optimized_ld50_log10_model-maccs-rf.pkl'
        self.LD50_SCALER_PATH = 'models/ld50_maccs_scaler.pkl'
        self.IE_MODEL_PATH = 'models/ie_xgb_model.json'
        self.CHEMBERTA_PATH = 'models/ChemBERTa-77M-MTR'
        
        # Load models
        self.ld50_model = joblib.load(self.LD50_MODEL_PATH)
        self.ld50_scaler = joblib.load(self.LD50_SCALER_PATH)
        self.ie_tokenizer = AutoTokenizer.from_pretrained(self.CHEMBERTA_PATH)
        self.ie_model = AutoModel.from_pretrained(self.CHEMBERTA_PATH)
        self.ie_xgb = xgb.XGBRegressor()
        self.ie_xgb.load_model(self.IE_MODEL_PATH)

    def _smiles_to_maccs(self, smiles):
        """Convert SMILES to MACCS fingerprint"""
        mol = Chem.MolFromSmiles(smiles)
        if mol:
            maccs = MACCSkeys.GenMACCSKeys(mol)
            return np.array(maccs)
        return None

    def _get_chemberta_embeddings(self, smiles_list):
        """Get molecular embeddings using ChemBERTa"""
        input_ids = self.ie_tokenizer(smiles_list, padding=True, truncation=True, return_tensors="pt")
        with torch.no_grad():
            outputs = self.ie_model(**input_ids)
            embeddings = outputs.last_hidden_state
        return torch.mean(embeddings, dim=1).numpy()

    def _get_main_fragment_smiles(self, smi):
        """Get main fragment SMILES"""
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        frags = Chem.GetMolFrags(mol, asMols=True)
        if not frags:
            return None
        main_mol = max(frags, key=lambda m: m.GetNumAtoms())
        return Chem.MolToSmiles(main_mol)

    def predict_properties(self, smiles_list, concentration_mM=1.0):
        """
        Predict molecular properties
        :param smiles_list: List of SMILES
        :param concentration_mM: Inhibitor concentration (mM)
        :return: DataFrame with prediction results
        """
        # Preprocess SMILES
        valid_smiles = []
        ld50_features = []
        ie_features = []
        
        for smi in smiles_list:
            cleaned_smi = self._get_main_fragment_smiles(smi)
            if cleaned_smi:
                maccs_fp = self._smiles_to_maccs(cleaned_smi)
                if maccs_fp is not None:
                    valid_smiles.append(cleaned_smi)
                    ld50_features.append(maccs_fp)
                    ie_features.append(cleaned_smi)

        if not valid_smiles:
            return pd.DataFrame(columns=["SMILES", "Predicted_IE", "Predicted_LD50_log10", "Predicted_LD50"])

        # LD50 prediction
        X_ld50 = np.array(ld50_features)
        X_ld50_scaled = self.ld50_scaler.transform(X_ld50)
        pred_log10 = self.ld50_model.predict(X_ld50_scaled)
        pred_ld50 = np.power(10, pred_log10)

        # IE prediction
        embeddings = self._get_chemberta_embeddings(ie_features)
        emb_df = pd.DataFrame(embeddings, columns=[f"x{i}" for i in range(embeddings.shape[1])])
        emb_df["Concentration_mM"] = concentration_mM
        ie_pred = self.ie_xgb.predict(emb_df)

        # Construct result table
        return pd.DataFrame({
            "SMILES": valid_smiles,
            "Predicted_IE": np.round(ie_pred, 4),
            "Predicted_LD50_log10": np.round(pred_log10, 2),
            "Predicted_LD50": np.round(pred_ld50, 2)
        })

class HybridRecommenderAgent:
    def __init__(self, csv_path, qa_json_path=None, predictor_agent=None):
        # Load CSV data
        self.df = pd.read_csv(csv_path)
        self.predictor_agent = predictor_agent or PredictorAgent()
        
        # Preprocess molecules
        self._preprocess_molecules()
        
        # Load QA knowledge base (optional)
        if qa_json_path:
            with open(qa_json_path, 'r', encoding='utf-8') as f:
                self.qa_data = json.load(f)
            self.qa_df = pd.DataFrame(self.qa_data)
            self.qa_df = self.qa_df.dropna(subset=["context"])

        # Initialize deepseek-reasoner
        self.reasoner_agent = ReasonerAgent()

    def _preprocess_molecules(self):
        """Preprocess molecular data"""
        self.df["canonical_smiles"] = self.df["SMILES"].apply(self._safe_canonical_smiles)
        self.df["mol"] = self.df["canonical_smiles"].apply(
            lambda x: Chem.MolFromSmiles(x) if x else None
        )
        self.df["fingerprint"] = self.df["mol"].apply(
            lambda m: AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) if m else None
        )

        self.property_cols = [
            "qed", "logp", "molwt", "HBA", "HBD", "TPSA", "NumRotBonds",
            "dipole_moment", "HOMO", "LUMO", "HOMO-LUMO Gap",
            "Ionization Potential", "Electron Affinity",
            "Electronegativity", "Hardness", "Softness", "Electrophilicity"
        ]
        self.property_df = self.df.dropna(subset=self.property_cols)
        self.scaler = StandardScaler()
        self.scaled_props = self.scaler.fit_transform(self.property_df[self.property_cols])

    def recommend_with_deepseek(self, query_smiles, top_k=5, concentration_mM=1.0):
        """
        Intelligent recommendation with DeepSeek
        :param query_smiles: Query molecule SMILES
        :param top_k: Number of recommendations
        :param concentration_mM: Inhibitor concentration (mM)
        :return: DataFrame with complete recommendation info
        """
        # 1. Get recommendation reason from DeepSeek
        reason = self._get_recommendation_reason(query_smiles)
        
        # 2. Get recommended molecules based on fingerprint similarity
        recs = self.recommend(
            query_smiles=query_smiles,
            top_k=top_k,
            mode="fingerprint"
        )
        
        # 3. Predict properties of recommended molecules
        smiles_list = [r["smiles"] for r in recs]
        pred_df = self.predictor_agent.predict_properties(smiles_list, concentration_mM)
        
        # 4. Merge results
        result_df = pd.DataFrame([{
            "Molecule Name": self._get_molecule_name(r["smiles"]),
            "SMILES": r["smiles"],
            "Concentration (mM)": concentration_mM,
            "Predicted IE": pred_df[pred_df["SMILES"] == r["smiles"]]["Predicted_IE"].values[0],
            "Predicted LD50": pred_df[pred_df["SMILES"] == r["smiles"]]["Predicted_LD50"].values[0],
            "Recommendation Reason": reason
        } for r in recs])
        
        return result_df.sort_values("Predicted IE", ascending=False)

    def _get_recommendation_reason(self, query_smiles):
        """Get recommendation reason from DeepSeek"""
        prompt = f"""
        Based on chemical knowledge and corrosion inhibitor characteristics, analyze the potential of the molecule with SMILES {query_smiles} as a corrosion inhibitor,
        and explain the rationale for recommending similar molecules. Consider the following factors:
        1. Interaction between molecular functional groups and metal surfaces
        2. Electronic properties (e.g., HOMO/LUMO energy levels)
        3. Solubility and dispersibility
        4. Environmental friendliness (based on LD50 prediction)
        5. Synthetic feasibility
        """
        return self.reasoner_agent.ask(prompt)["answer"]

    def recommend(self, query_smiles=None, top_k=5, mode="fingerprint", semantic_query=None):
        if mode in ["structure", "fingerprint", "property"]:
            if query_smiles is None:
                raise ValueError("query_smiles must be provided for structure/fingerprint/property mode")

            # Standardize query SMILES
            query_canonical = self._safe_canonical_smiles(query_smiles)
            if not query_canonical:
                raise ValueError("Invalid query SMILES")

            query_mol = Chem.MolFromSmiles(query_canonical)
            if query_mol is None:
                raise ValueError("Invalid query SMILES")

            results = []

            if mode == "structure":
                for _, row in self.df.iterrows():
                    target_mol = row["mol"]
                    if target_mol is None:
                        continue
                    score = 1.0 if row["canonical_smiles"] == query_canonical else 0.0
                    results.append(self._build_result(row, score))

            elif mode == "fingerprint":
                query_fp = AllChem.GetMorganFingerprintAsBitVect(query_mol, 2, nBits=2048)
                for _, row in self.df.iterrows():
                    fp = row["fingerprint"]
                    if fp is None:
                        continue
                    score = DataStructs.TanimotoSimilarity(query_fp, fp)
                    results.append(self._build_result(row, score))

            elif mode == "property":
                row = self.df[self.df["canonical_smiles"] == query_canonical]
                if row.empty:
                    print("Query SMILES:", query_smiles)
                    print("Canonical SMILES:", query_canonical)
                    raise ValueError("Query molecule not found in dataset")
                if row[self.property_cols].isnull().any(axis=1).values[0]:
                    raise ValueError("Query molecule has missing property values")

                query_vec = self.scaler.transform(row[self.property_cols])[0].reshape(1, -1)
                sims = cosine_similarity(query_vec, self.scaled_props)[0]
                for i, score in enumerate(sims):
                    row_data = self.property_df.iloc[i]
                    results.append(self._build_result(row_data, score))

            results = sorted(results, key=lambda x: x["similarity_score"], reverse=True)
            # Filter out self
            results = [r for r in results if r["smiles"] != query_canonical]
            return results[:top_k]

        elif mode == "semantic based on deepseek reasoner":
            if semantic_query is None:
                raise ValueError("semantic_query must be provided for semantic mode")

            result = self.reasoner_agent.ask(semantic_query)
            return [{
                "question": semantic_query,
                "answer": result["answer"],
                "context": result.get("context", ""),
                "similarity_score": None,
            }]
        else:
            raise ValueError(f"Invalid mode: {mode}")

    def _build_result(self, row, score):
        return {
            "id": str(row.get("id", "")),
            "smiles": row["SMILES"],
            "iupac": row.get("IUPAC", ""),
            "IE": row.get("IE", None),
            "concentration_mM": row.get("Concentration_mM", None),
            "similarity_score": float(score)
        }

    def _get_molecule_name(self, smiles):
        """Get molecule name"""
        mol = Chem.MolFromSmiles(smiles)
        if mol:
            try:
                return Chem.MolToCommonName(mol)
            except:
                return "Unknown"
        return "Invalid"

    def _safe_canonical_smiles(self, smiles):
        try:
            mol = Chem.MolFromSmiles(smiles)
            return Chem.MolToSmiles(mol) if mol else ""
        except:
            return ""