import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, rdPartialCharges, Fragments
import joblib
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print(" SHAP 分析 (KernelExplainer 适配 XGBoost Pipeline)")
print("="*60)

# ==================== 1. 加载模型 Pipeline ====================
print("\n1. 加载模型 Pipeline...")
pipeline = joblib.load('K_train_with_optimization.pkl')  # 包含标准化器和 XGBoost
print("   模型加载成功。")

# ==================== 2. 加载数据并生成 19 维特征 ====================
print("\n2. 加载数据并生成 19 维特征...")

# 读取数据
df1 = pd.read_csv('../data.csv')
df2 = pd.read_csv('../validation.csv')
df = pd.concat([df1, df2], ignore_index=True)
print(f"   总样本数: {len(df)}")

# ---- 特征提取函数（复用自 train.py） ----
def compute_charge_features(mol):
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
    try:
        features = [
            Fragments.fr_Al_OH(mol),
            Fragments.fr_Ar_OH(mol),
            Fragments.fr_Ar_NH(mol),
            Fragments.fr_Al_COO(mol),
            Fragments.fr_Ar_COO(mol),
            Fragments.fr_COO(mol),
        ]
        features.append(Lipinski.NHOHCount(mol))
        return features
    except:
        return [0]*7

def smiles_to_features(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        features = [
            Descriptors.MolWt(mol),
            Descriptors.MolLogP(mol),
            Descriptors.NumHDonors(mol),
            Descriptors.NumHAcceptors(mol),
            Descriptors.RingCount(mol),
            Descriptors.TPSA(mol),
            Lipinski.FractionCSP3(mol)
        ]
        charge_feat = compute_charge_features(mol)
        frag_feat = compute_fragment_features(mol)
        if charge_feat is None:
            return None
        return features + charge_feat + frag_feat
    except Exception as e:
        print(f"   特征计算失败: {smiles[:60]}... 错误: {e}")
        return None

# ---- 批量生成特征 ----
X_raw = []   # 原始特征（未标准化）
y = []
valid_indices = []

for idx, row in df.iterrows():
    feat = smiles_to_features(row['SMILES'])
    if feat is not None:
        combined = feat + [row['TempK']]   # 最后一位是温度
        X_raw.append(combined)
        y.append(row['Sigma'])
        valid_indices.append(idx)

X_raw = np.array(X_raw, dtype=np.float32)
y = np.array(y, dtype=np.float32)
print(f"   有效样本数: {len(X_raw)}, 特征维度: {X_raw.shape[1]}")

# 为加速 SHAP，取前 200 个样本（可调整）
sample_size = min(200, len(X_raw))
X_sample = X_raw[:sample_size]
y_sample = y[:sample_size]
print(f"   用于 SHAP 分析的样本数: {sample_size}")

# ==================== 3. SHAP 分析（使用 KernelExplainer） ====================
print("\n3. 开始 SHAP 分析（KernelExplainer）...")

# 特征名称（与训练时一致）
feature_names = [
    'MolWt', 'LogP', 'NumHDonors', 'NumHAcceptors', 'RingCount', 'TPSA', 'FractionCSP3',
    'MaxCharge', 'MinCharge', 'AbsChargeSum', 'ChargeStd',
    'fr_Al_OH', 'fr_Ar_OH', 'fr_Ar_NH', 'fr_Al_COO', 'fr_Ar_COO', 'fr_COO', 'NHOHCount',
    'TempK'
]

# 定义预测函数：输入原始特征，返回预测值（Pipeline 内部自动标准化）
def predict_fn(x):
    """
    x: numpy array, shape (n_samples, 19)
    返回: 预测值 (n_samples,)
    """
    return pipeline.predict(x).flatten()

# 选择背景数据（取前 50 个样本）
background = X_sample[:50]

# 创建 KernelExplainer
explainer = shap.KernelExplainer(predict_fn, background)

# 计算 SHAP 值（对全部 sample_size 个样本）
shap_values = explainer.shap_values(X_sample, nsamples=100)  # nsamples 可调，影响精度与速度

# ==================== 4. 可视化 ====================
print("\n4. 生成可视化图表...")

# 4.1 Summary Plot（蜂群图）
plt.figure(figsize=(12, 8))
shap.summary_plot(shap_values, X_sample, feature_names=feature_names, show=False)
plt.tight_layout()
plt.savefig('shap_summary_xgboost.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✅ summary plot 保存为 shap_summary_xgboost.png")

# 4.2 Bar Plot（平均绝对值重要性）
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_sample, feature_names=feature_names, plot_type="bar", show=False)
plt.tight_layout()
plt.savefig('shap_bar_xgboost.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✅ bar plot 保存为 shap_bar_xgboost.png")

# 4.3 单个样本的力图（第一个样本）
plt.figure(figsize=(12, 4))
shap.force_plot(explainer.expected_value, shap_values[0, :], X_sample[0, :],
                feature_names=feature_names, matplotlib=True, show=False)
plt.tight_layout()
plt.savefig('shap_force_first_sample.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✅ force plot (第一个样本) 保存为 shap_force_first_sample.png")

# ==================== 5. 输出特征重要性排序 ====================
mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
sorted_idx = np.argsort(mean_abs_shap)[::-1]
print("\n5. 特征重要性排序（基于平均 |SHAP|）:")
for i in range(len(sorted_idx)):
    idx = sorted_idx[i]
    print(f"   {i+1:2d}. {feature_names[idx]:20s} : {mean_abs_shap[idx]:.4f}")

# ==================== 6. 可选：依赖图（最重要的特征） ====================
top_feature = feature_names[sorted_idx[0]]
print(f"\n   生成最重要的特征 '{top_feature}' 的依赖图...")
plt.figure(figsize=(8, 6))
shap.dependence_plot(sorted_idx[0], shap_values, X_sample, feature_names=feature_names, show=False)
plt.tight_layout()
plt.savefig(f'shap_dependence_{top_feature}.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"   ✅ 依赖图保存为 shap_dependence_{top_feature}.png")

print("\n" + "="*60)
print(" SHAP 分析全部完成！")
print("="*60)