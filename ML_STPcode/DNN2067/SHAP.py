import pandas as pd
import numpy as np
import torch
import shap
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, Lipinski, rdFingerprintGenerator, rdPartialCharges, Fragments
import joblib

# ---------- 加载模型和标准化器（假设已保存） ----------
# 如果你还没有保存，请先运行一次单折训练并保存，或者直接加载K折中的某一折模型
# 这里假设你有 best_model.pth 和 scaler.pkl
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 定义模型类（必须与训练时一致）
class SurfaceTensionDNN(torch.nn.Module):
    def __init__(self, input_dim):
        super(SurfaceTensionDNN, self).__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(input_dim, 256),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.3),
            torch.nn.Linear(256, 128),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.3),
            torch.nn.Linear(128, 64),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(64, 1)
        )
    def forward(self, x):
        return self.net(x)

# 加载模型
model = SurfaceTensionDNN(2067).to(device)  # 根据你的实际特征维度调整
model.load_state_dict(torch.load('best_model.pth', map_location=device))
model.eval()

# 加载标准化器
scaler = joblib.load('scaler.pkl')

# ---------- 准备数据（使用验证集或全部数据） ----------
# 读取数据
df1 = pd.read_csv('../data.csv')
df2 = pd.read_csv('../validation.csv')
df = pd.concat([df1, df2], ignore_index=True)  # 或者合并后的全量数据

# 特征生成函数（和训练时一致）
def smiles_to_morgan_fp(smiles, radius=2, n_bits=2048):
    """从SMILES生成Morgan指纹（位向量）"""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        mg =rdFingerprintGenerator.GetMorganGenerator(radius = radius, fpSize = n_bits)
        fp = mg.GetFingerprint(mol)
        return np.array(fp, dtype = np.float32)
    except Exception:
        try:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
            return np.array(fp, dtype=np.float32)
        except Exception as e:
            print("fail to generate fingerprint",e)
            return None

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

def get_mol_properties(smiles):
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


# 生成特征（取前200个样本加速，若想全量可取消切片）
X_list, y_list = [], []
for i, row in df.iterrows():
    fp = smiles_to_morgan_fp(row['SMILES'])
    prop = get_mol_properties(row['SMILES'])
    if fp is not None and prop is not None:
        feat = np.hstack([fp, prop, [row['TempK']]])
        X_list.append(feat)
        y_list.append(row['Sigma'])
X = np.array(X_list)[:200]  # 取200个样本以保证SHAP计算速度
y = np.array(y_list)[:200]

# 标准化（使用训练集的scaler）
X_scaled = scaler.transform(X)

# ---------- SHAP 分析（仅属性+温度，共19维） ----------
# 定义包装预测函数：输入后19维，补全前2048维为0，返回预测值
def predict_prop_temp(x):
    """
    x: numpy array, shape (n_samples, 19)  （属性18 + 温度1）
    返回: 预测值 numpy array
    """
    # 构造完整特征：前2048维为0（因为标准化后均值为0），后19维为x
    dummy_fp = np.zeros((x.shape[0], 2048), dtype=np.float32)
    x_full = np.hstack([dummy_fp, x.astype(np.float32)])
    with torch.no_grad():
        pred = model(torch.tensor(x_full, dtype=torch.float32).to(device))
    return pred.cpu().numpy().flatten()

# 提取后19维特征（属性+温度）
X_prop_temp = X_scaled[:, -19:]  # numpy数组

# 选择背景数据（取前50个样本，也可随机采样）
background = X_prop_temp[:50]

# 创建KernelExplainer
explainer = shap.KernelExplainer(predict_prop_temp, background)

# 计算SHAP值（对前200个样本，可调整）
shap_values = explainer.shap_values(X_prop_temp[:200])

# 特征名称（按顺序：7个基础 + 4个电荷 + 7个片段 + 1个温度）
feature_names = [
    'MW', 'LogP', 'NumHDonors', 'NumHAcceptors', 'RingCount', 'TPSA', 'FractionCSP3',
    'max_charge', 'min_charge', 'sum_abs_charge', 'charge_std',
    'fr_Al_OH', 'fr_Ar_OH', 'fr_Ar_NH', 'fr_Al_COO', 'fr_Ar_COO', 'fr_COO', 'NHOHCount',
    'TempK'
]

# 绘制summary plot
shap.summary_plot(shap_values, X_prop_temp[:200], feature_names=feature_names)
plt.savefig('shap_summary.png', bbox_inches='tight')
plt.close()
print("✅ SHAP图已保存为 shap_summary.png")