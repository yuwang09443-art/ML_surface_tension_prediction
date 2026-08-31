import joblib
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors , rdPartialCharges, Fragments, Lipinski

model = joblib.load('surface_tension_model.pkl')
scaler = joblib.load('scaler.pkl')

def compute_charge_features(mol):
    """
    计算分子的Gasteiger电荷，返回4个统计特征：
    [最大电荷, 最小电荷, 总电荷绝对值, 电荷标准差]
    如果计算失败，返回 None。
    """
    try:
        # 计算Gasteiger电荷（参数 throwOnParamFailure=False 避免因未知原子报错）
        rdPartialCharges.ComputeGasteigerCharges(mol, throwOnParamFailure=False)
    except:
        return None

    charges = []
    for atom in mol.GetAtoms():
        # 获取计算出的电荷值
        try:
            charge = atom.GetDoubleProp('_GasteigerCharge')
            charges.append(charge)
        except:
            # 如果某个原子没有电荷属性，跳过
            continue

    if not charges:
        return None

    charges = np.array(charges)
    return [
        np.max(charges),          # 最大正电荷
        np.min(charges),          # 最小负电荷
        np.sum(np.abs(charges)),  # 总电荷绝对值（极性指标）
        np.std(charges)           # 电荷分布离散程度
    ]

def compute_fragment_features(mol):
    """
    返回特定官能团计数列表：
    [脂肪族羟基, 芳香族羟基, 芳香胺, 脂肪族羧酸, 芳香族羧酸, 总羧酸, 总NH或OH]
    """
    try:
        features = [
            Fragments.fr_Al_OH(mol),    # 脂肪族羟基
            Fragments.fr_Ar_OH(mol),    # 芳香族羟基
            Fragments.fr_Ar_NH(mol),    # 芳香胺
            Fragments.fr_Al_COO(mol),   # 脂肪族羧酸
            Fragments.fr_Ar_COO(mol),   # 芳香族羧酸
            Fragments.fr_COO(mol),      # 总羧酸（含脂肪族和芳香族）
        ]
        # 可选：总N-H或O-H键数（来自Lipinski）
        features.append(Lipinski.NHOHCount(mol))
        return features
    except:
        return [0]*7  # 若出错则返回全零

def smiles_to_features(smiles):
    """返回9个分子描述符的列表，如果SMILES无效返回None"""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            print (f"无效SMILES: {smiles[:50]}...")
            return None
        features = [
            Descriptors.MolWt(mol),           # 分子量
            Descriptors.MolLogP(mol),         # 疏水参数
            Descriptors.NumHDonors(mol),      # 氢键供体数
            Descriptors.NumHAcceptors(mol),   # 氢键受体数
            Descriptors.RingCount(mol),       # 环数
            Descriptors.TPSA(mol),            # 极性表面积
            Lipinski.FractionCSP3(mol)     # 碳饱和比例
        ]
        charge_features = compute_charge_features(mol)
        fragment_features = compute_fragment_features(mol)
        all_features = features + charge_features + fragment_features
        return all_features
    except Exception as e:
        print(f"计算符描述失败，SMILES:{smiles[:60]},错误类型：{type(e).__name__},内容：{e}")
        return None

def predict_sigma(smiles, temp_k):
    feat = smiles_to_features(smiles)
    if feat is None:
        return None
    input_vec = np.array(feat + [temp_k], dtype = np.float32).reshape(1,-1)
    scaled = scaler.transform(input_vec)

    pred = model.predict(scaled)[0]
    return pred

smiles = input("请输入目标分子的SMILES：")
temp = input ("请输入环境温度:")
result = predict_sigma(smiles, temp)
print (f"预测表面张力：{result:.2f}mN/m")
