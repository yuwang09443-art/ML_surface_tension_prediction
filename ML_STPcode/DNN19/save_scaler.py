import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, Lipinski, rdFingerprintGenerator, rdPartialCharges, Fragments
import joblib

# ---------- 特征生成函数（与SHAP脚本完全一致） ----------

#def smiles_to_morgan_fp(smiles, radius=2, n_bits=2048):
#    """从SMILES生成Morgan指纹（位向量）"""
#    try:
#        mol = Chem.MolFromSmiles(smiles)
#        if mol is None:
#            return None
#        mg = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
#        fp = mg.GetFingerprint(mol)
#        return np.array(fp, dtype=np.float32)
#    except Exception:
#        try:
#            # 旧版本回退
#            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
#            return np.array(fp, dtype=np.float32)
#        except Exception as e:
#            print("指纹生成失败:", e)
#            return None

def compute_charge_features(mol):
    """计算Gasteiger电荷的4个统计特征"""
    try:
        rdPartialCharges.ComputeGasteigerCharges(mol, throwOnParamFailure=False)
    except:
        return None
    charges = []
    for atom in mol.GetAtoms():
        try:
            charge = atom.GetDoubleProp('_GasteigerCharge')
            charges.append(charge)
        except:
            continue
    if not charges:
        return None
    charges = np.array(charges)
    return [
        np.max(charges),
        np.min(charges),
        np.sum(np.abs(charges)),
        np.std(charges)
    ]

def compute_fragment_features(mol):
    """返回7个官能团计数特征"""
    try:
        features = [
            Fragments.fr_Al_OH(mol),
            Fragments.fr_Ar_OH(mol),
            Fragments.fr_Ar_NH(mol),
            Fragments.fr_Al_COO(mol),
            Fragments.fr_Ar_COO(mol),
            Fragments.fr_COO(mol),
            Lipinski.NHOHCount(mol)
        ]
        return features
    except:
        return [0]*7

def get_mol_properties(smiles):
    """返回18个分子描述符（不含温度）"""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        # 基础描述符（7个）
        base = [
            Descriptors.MolWt(mol),
            Descriptors.MolLogP(mol),
            Descriptors.NumHDonors(mol),
            Descriptors.NumHAcceptors(mol),
            Descriptors.RingCount(mol),
            Descriptors.TPSA(mol),
            Lipinski.FractionCSP3(mol)
        ]
        # 电荷特征（4个）
        charge = compute_charge_features(mol)
        if charge is None:
            charge = [0.0, 0.0, 0.0, 0.0]
        # 片段特征（7个）
        frag = compute_fragment_features(mol)
        # 合并（共18维）
        return base + charge + frag
    except Exception as e:
        print(f"属性计算失败，SMILES: {smiles[:60]}, 错误: {e}")
        return None

# ---------- 加载并合并全部数据 ----------
df1 = pd.read_csv('../data.csv')
df2 = pd.read_csv('../validation.csv')
df = pd.concat([df1, df2], ignore_index=True)
print(f"总样本数: {len(df)}")

# ---------- 生成特征矩阵 ----------
X_list = []
failed = 0
for idx, row in df.iterrows():
    mf = get_mol_properties(row['SMILES'])
    if mf is not None:
        # 拼接： 属性(18) + 温度(1) =19维
        feat = np.hstack([mf, [row['TempK']]])
        
    else:
        feat = np.hstack([np.zeros(18, dtype = np.float32), [row['TempK']]])
        failed += 1
    X_list.append(feat)

if len(X_list) == 0:
    raise RuntimeError("没有成功生成任何有效特征，请检查数据或特征函数。")

X = np.array(X_list)
print(f"成功生成特征: {X.shape[0]} 个样本, 特征维度: {X.shape[1]}")

# ---------- 拟合标准化器 ----------
scaler = StandardScaler()
scaler.fit(X)

# ---------- 保存 ----------
joblib.dump(scaler, 'scaler.pkl')
print("✅ scaler.pkl 已生成！特征维度 =", X.shape[1])
print(f"   其中 {failed} 个样本因特征提取失败被跳过。")