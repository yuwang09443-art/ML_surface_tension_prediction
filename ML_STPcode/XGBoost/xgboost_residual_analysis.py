import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, rdPartialCharges, Fragments
import joblib
import warnings
warnings.filterwarnings("ignore")

print("="*60)
print(" 残差分析 (针对 XGBoost Pipeline)")
print("="*60)

# ---------------------------- 1. 加载模型 Pipeline ----------------------------
try:
    pipeline = joblib.load('K_train_with_optimization.pkl')
    print("✅ 模型 Pipeline 加载成功")
except FileNotFoundError:
    print("❌ 未找到 K_train_with_optimization.pkl，请先训练并保存模型！")
    exit()

# ---------------------------- 2. 特征生成函数（与训练时完全一致） ----------------------------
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
            Lipinski.NHOHCount(mol)
        ]
        return features
    except:
        return [0]*7

def smiles_to_features(smiles):
    """返回 18 个分子描述符 + 温度（温度需单独添加）"""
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
            return None   # 如果电荷计算失败，跳过该样本
        # 片段特征（7个）
        frag = compute_fragment_features(mol)
        # 总属性 = 7+4+7 = 18
        return base + charge + frag
    except Exception as e:
        return None

# ---------------------------- 3. 加载并合并数据 ----------------------------
df1 = pd.read_csv('../data.csv')
df2 = pd.read_csv('../validation.csv')
df = pd.concat([df1, df2], ignore_index=True)
print(f"📂 总样本数: {len(df)}")

# ---------------------------- 4. 生成特征并预测 ----------------------------
X_raw = []          # 原始特征（未标准化）
y_true = []
valid_names = []
valid_smiles = []

for idx, row in df.iterrows():
    feat_18 = smiles_to_features(row['SMILES'])
    if feat_18 is not None:
        # 组合：18个描述符 + 温度（最后一位）
        combined = feat_18 + [row['TempK']]
        X_raw.append(combined)
        y_true.append(row['Sigma'])
        valid_smiles.append(row['SMILES'])
        valid_names.append(row.get('name', f"Compound_{idx}"))

if len(X_raw) == 0:
    raise RuntimeError("没有成功生成任何特征，请检查数据！")

X_raw = np.array(X_raw, dtype=np.float32)
y_true = np.array(y_true, dtype=np.float32)

print(f"✅ 成功生成 {len(X_raw)} 个样本的 19 维特征")

# 直接使用 Pipeline 预测（内部自动标准化）
y_pred = pipeline.predict(X_raw).flatten()

# ---------------------------- 5. 残差计算与分析 ----------------------------
errors = np.abs(y_true - y_pred)
relative_errors = errors / (y_true + 1e-6)  # 相对误差（避免除零）

# 构建结果DataFrame
result_df = pd.DataFrame({
    'Name': valid_names,
    'SMILES': valid_smiles,
    'True_Sigma': y_true,
    'Pred_Sigma': y_pred,
    'Abs_Error': errors,
    'Rel_Error_%': relative_errors * 100
})

# 按绝对误差降序排序
result_df_sorted = result_df.sort_values('Abs_Error', ascending=False)

# 打印全局指标
mae = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))
r2 = r2_score(y_true, y_pred)

print("\n" + "="*50)
print(f"📊 全量数据评估指标:")
print(f"  MAE:  {mae:.4f} mN/m")
print(f"  RMSE: {rmse:.4f} mN/m")
print(f"  R²:   {r2:.4f}")
print("="*50)

# 打印误差最大的 Top 20
print("\n🚨 误差最大的 Top 20 分子:")
print("-" * 90)
print(f"{'排名':<4} {'Name':<30} {'True':>8} {'Pred':>8} {'Error':>8} {'Rel_Err%':>8}")
print("-" * 90)
for i, (idx, row) in enumerate(result_df_sorted.head(20).iterrows(), 1):
    print(f"{i:<4} {row['Name'][:28]:<30} {row['True_Sigma']:>8.3f} {row['Pred_Sigma']:>8.3f} {row['Abs_Error']:>8.3f} {row['Rel_Error_%']:>7.1f}%")

# 保存完整结果到CSV
result_df_sorted.to_csv('residual_analysis_xgboost_full.csv', index=False)
print(f"\n✅ 完整结果已保存至 residual_analysis_xgboost_full.csv")

# ---------------------------- 6. 绘图 ----------------------------
# 图1：残差分布直方图
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.hist(errors, bins=30, edgecolor='black', alpha=0.7, color='skyblue')
plt.xlabel('Absolute Error (mN/m)')
plt.ylabel('Frequency')
plt.title(f'Residual Distribution (MAE={mae:.3f}, RMSE={rmse:.3f})')
plt.grid(True, linestyle='--', alpha=0.5)

# 图2：误差 vs 真实值散点图
plt.subplot(1, 2, 2)
plt.scatter(y_true, errors, alpha=0.5, s=10, c='orange')
plt.xlabel('True Surface Tension (mN/m)')
plt.ylabel('Absolute Error (mN/m)')
plt.title('Error vs True Value')
plt.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('residual_analysis_xgboost_plots.png', dpi=300, bbox_inches='tight')
plt.show()
print("✅ 残差分析图已保存为 residual_analysis_xgboost_plots.png")

# ---------------------------- 7. （可选）绘制误差最大的5个分子结构 ----------------------------
try:
    from rdkit.Chem import Draw
    top5 = result_df_sorted.head(5)
    mols = [Chem.MolFromSmiles(smi) for smi in top5['SMILES']]
    # 过滤掉无法解析的分子
    mols_valid = [m for m in mols if m is not None]
    if mols_valid:
        # 只取前5个有效分子绘制
        img = Draw.MolsToGridImage(
            mols_valid,
            molsPerRow=3,
            legends=[f"Err={err:.3f}" for err in top5['Abs_Error'].values[:len(mols_valid)]]
        )
        img.save('top5_error_molecules_xgboost.png')
        print("✅ 误差最大的5个分子结构图已保存为 top5_error_molecules_xgboost.png")
except Exception as e:
    print(f"⚠️ 分子结构图绘制失败（可忽略）: {e}")

print("\n" + "="*60)
print(" 残差分析全部完成！")
print("="*60)