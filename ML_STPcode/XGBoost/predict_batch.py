import pandas as pd
import numpy as np
import joblib
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, rdPartialCharges, Fragments
import time
from sklearn.metrics import r2_score, mean_squared_error
import matplotlib.pyplot as plt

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
    
#column_names = ['name', 'TempK', 'Sigma', 'method', 'SMILES']


features = []
valid_indices = []
temps = []
invalid_smiles = []

filename = input("请输入文件名：")
df = pd.read_csv(filename)
print(f"共读取{len(df)}条数据")

#df.drop(columns = ['method'], inplace = True)

print(f"缺失值统计:\n{df.isnull().sum()}")
df.dropna(subset=['SMILES', 'TempK', 'Sigma'], inplace=True)
print(f"删除缺失值后剩余 {len(df)} 条数据")


for idx, row in df.iterrows():
    smiles = row['SMILES']
    temp = row['TempK']
    feat = smiles_to_features(smiles)
    if(feat) is not None:
        features.append(feat + [temp])
        valid_indices.append(idx)
    if (idx + 1)%1000 == 0:
        print (f"已处理{idx+1}条")


if not features:
    raise ValueError("没有有效的SMILES，请检查数据")

print (f"有效预测{len(valid_indices)}条， 无效{len(df)- len(valid_indices)}条")

X = np.array(features, dtype= np.float32)
Y_true = df.loc[valid_indices, 'Sigma'].values.astype(np.float32)

X_scaled = scaler.transform(X)

Y_predictions = model.predict(X_scaled)

R2 = r2_score(Y_true, Y_predictions)
RMSE = np.sqrt(mean_squared_error(Y_true, Y_predictions))

print(f"   决定系数 R²  = {R2:.4f}")
print(f"   均方根误差 RMSE = {RMSE:.4f} ")

df['Predicted_Sigma'] = np.nan
df.loc[valid_indices, 'Predicted_Sigma'] = Y_predictions

