import requests
from rdkit import Chem
from typing import List, Dict, Optional
import pandas as pd

class LiteratureAgent:
    def __init__(self):
        self.pubchem_base = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
        self.patent_base = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/patent"

    def _pubchem_query(self, endpoint: str, params: dict) -> Optional[dict]:
        try:
            response = requests.get(f"{self.pubchem_base}/{endpoint}", params=params, timeout=10)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            print(f"PubChem查询失败: {str(e)}")
            return None

    def get_cid_from_smiles(self, smiles: str) -> Optional[int]:
        url = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/cids/JSON"
        headers = {'Content-Type': 'application/x-www-form-urlencoded'}
        data = f"smiles={smiles}"
        try:
            response = requests.post(url, headers=headers, data=data, timeout=10)
            response.raise_for_status()
            data = response.json()
            cids = data.get("IdentifierList", {}).get("CID", [])
            if cids:
                print("cids:",cids)
                return cids[0]
        except Exception as e:
            print("Error fetching CID:", e)
        return None

    def get_compound_info(self, smiles: str) -> Dict:
        params = {
            "smiles": smiles,
            "operation": "property/InChIKey,MolecularFormula,MolecularWeight,IsomericSMILES",
            "output": "JSON"
        }
        data = self._pubchem_query("compound/smiles/property", params)
        return data if data else {}

    def find_similar_compounds(self, smiles: str, threshold: float = 0.7) -> List[Dict]:
        params = {
            "smiles": smiles,
            "threshold": threshold,
            "MaxRecords": 10,
            "output": "JSON"
        }
        data = self._pubchem_query("compound/fastsimilarity_2d/smiles/cids", params)
        return data.get("IdentifierList", {}).get("CID", []) if data else []

    def get_full_record(self, cid: str) -> dict:
        """获取PubChem化合物完整记录JSON"""
        url = f"{self.pubchem_base}/compound/cid/{cid}/record/JSON"
        try:
            response = requests.get(url, timeout=10)
            print("response of get_full_record:",response)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            print(f"获取完整记录失败: {e}")
            return {}

    def get_literature(self, cid: str, limit: int = 5) -> pd.DataFrame:
        try:
            url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/xrefs/PubMedID/JSON"
            response = requests.get(url)
            response.raise_for_status()
            data = response.json()

            pmids = data.get('InformationList', {}).get('Information', [])[0].get('PubMedID', [])
            if not pmids:
                return pd.DataFrame()

            pmids = pmids[:limit]
            return pd.DataFrame({'PubMedID': pmids, 'PubMed Link': [f'https://pubmed.ncbi.nlm.nih.gov/{pmid}/' for pmid in pmids]})
        except Exception as e:
            print(f"文献查询失败: {e}")
            return pd.DataFrame()


    def get_patents(self, cid: str, limit: int = 5) -> pd.DataFrame:
        try:
            url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/xrefs/PatentID/JSON"
            response = requests.get(url)
            response.raise_for_status()
            data = response.json()

            patent_ids = data.get('InformationList', {}).get('Information', [])[0].get('PatentID', [])
            if not patent_ids:
                return pd.DataFrame()

            patent_ids = patent_ids[:limit]
            google_links = [f"https://patents.google.com/patent/{pid.replace('-', '')}" for pid in patent_ids]

            return pd.DataFrame({
                'PatentID': patent_ids,
                'GooglePatentLink': google_links
            })

        except Exception as e:
            print(f"专利查询失败: {e}")
            return pd.DataFrame()




    def get_literature_by_smiles(self, smiles: str, limit: int = 5) -> pd.DataFrame:
        cid = self.get_cid_from_smiles(smiles)
        if cid is None:
            print("Cannot find PubChem CID for given SMILES.")
            return pd.DataFrame()
        return self.get_literature(str(cid), limit)

    def get_patents_by_smiles(self, smiles: str, limit: int = 5) -> pd.DataFrame:
        cid = self.get_cid_from_smiles(smiles)
        if cid is None:
            print("Cannot find PubChem CID for given SMILES.")
            return pd.DataFrame()
        return self.get_patents(str(cid), limit)
