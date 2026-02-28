from rdkit import Chem
from rdkit.Chem import Draw

def draw_smiles(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return Draw.MolToImage(mol, size=(250, 250))
