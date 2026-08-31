import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, Lipinski, rdPartialCharges, Fragments
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning, module="rdkit")

# ---------------------------- 1. 配置 ----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🔧 使用设备: {device}")

# ---------------------------- 2. 特征提取函数（不变） ----------------------------
def smiles_to_morgan_fp(smiles, radius=2, n_bits=2048):
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        return np.array(fp, dtype=np.float32)
    except:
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

# ---------------------------- 3. 加载并合并数据 ----------------------------
print("📂 加载数据...")
df1 = pd.read_csv('data.csv')
df2 = pd.read_csv('validation.csv')
df = pd.concat([df1, df2], ignore_index=True)
print(f"总样本数: {len(df)}")

# ---------------------------- 4. 一次性生成所有特征（避免重复计算） ----------------------------
print("🧪 生成分子指纹和属性...")
all_fps, all_props, all_temps, all_sigmas = [], [], [], []

for idx, row in df.iterrows():
    smi = row['SMILES']
    fp = smiles_to_morgan_fp(smi)
    prop = get_mol_properties(smi)
    if fp is not None and prop is not None:
        all_fps.append(fp)
        all_props.append(prop)
    else:
        # 如果转换失败，用零向量填充（极少情况）
        all_fps.append(np.zeros(2048, dtype=np.float32))
        all_props.append(np.zeros(5, dtype=np.float32))
    all_temps.append([row['TempK']])
    all_sigmas.append(row['Sigma'])

X_fps = np.array(all_fps)
X_props = np.array(all_props)
X_temps = np.array(all_temps)
y = np.array(all_sigmas).reshape(-1, 1)

print(f"指纹维度: {X_fps.shape[1]}, 属性维度: {X_props.shape[1]}, 温度维度: {X_temps.shape[1]}")

# ---------------------------- 5. 定义模型类 ----------------------------
class SurfaceTensionDNN(nn.Module):
    def __init__(self, input_dim):
        super(SurfaceTensionDNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )
    def forward(self, x):
        return self.net(x)

# ---------------------------- 6. K折交叉验证函数（核心） ----------------------------
def run_kfold(X, y, n_splits=5, epochs=200, batch_size=64, patience=30):
    """
    对给定的特征矩阵 X 和目标 y 执行 K 折交叉验证。
    返回: 各折的 MAE 和 R² 列表
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_mae_list = []
    fold_r2_list = []
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
        # 划分
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        # 标准化
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        
        # 转 Tensor
        X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32).to(device)
        y_train_t = torch.tensor(y_train, dtype=torch.float32).to(device)
        X_val_t = torch.tensor(X_val_scaled, dtype=torch.float32).to(device)
        y_val_t = torch.tensor(y_val, dtype=torch.float32).to(device)
        
        # 模型
        model = SurfaceTensionDNN(X.shape[1]).to(device)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=1e-3)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)
        
        # DataLoader
        train_dataset = TensorDataset(X_train_t, y_train_t)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        # 训练
        best_val_loss = float('inf')
        patience_counter = 0
        for epoch in range(epochs):
            model.train()
            total_loss = 0
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                pred = model(batch_X)
                loss = criterion(pred, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            avg_train_loss = total_loss / len(train_loader)
            
            model.eval()
            with torch.no_grad():
                val_pred = model(X_val_t)
                val_loss = criterion(val_pred, y_val_t).item()
            
            scheduler.step(val_loss)
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    break
        
        # 评估
        model.eval()
        with torch.no_grad():
            y_pred = model(X_val_t).cpu().numpy().flatten()
            y_true = y_val.flatten()
        
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        fold_mae_list.append(mae)
        fold_r2_list.append(r2)
    
    return fold_mae_list, fold_r2_list

# ---------------------------- 7. 定义消融实验的特征组合 ----------------------------
feature_modes = {
    'Full': np.hstack([X_fps, X_props, X_temps]),
    'Fingerprint Only': np.hstack([X_fps, X_temps]),
    'Properties Only': np.hstack([X_props, X_temps]),
    'Temperature Only': X_temps
}

results = {}

print("\n🚀 开始消融实验（K折交叉验证）...")
for name, X_mode in feature_modes.items():
    print(f"\n{'='*40}")
    print(f"正在测试: {name} (特征维度: {X_mode.shape[1]})")
    mae_list, r2_list = run_kfold(X_mode, y, n_splits=5, epochs=200)
    results[name] = {'MAE': mae_list, 'R²': r2_list}
    print(f"  平均 MAE: {np.mean(mae_list):.4f} (± {np.std(mae_list):.4f})")
    print(f"  平均 R²:  {np.mean(r2_list):.4f} (± {np.std(r2_list):.4f})")

# ---------------------------- 8. 汇总并绘图 ----------------------------
# 提取汇总统计
summary = {}
for name, res in results.items():
    summary[name] = {
        'MAE_mean': np.mean(res['MAE']),
        'MAE_std': np.std(res['MAE']),
        'R2_mean': np.mean(res['R²']),
        'R2_std': np.std(res['R²'])
    }

# 排序（按 MAE 升序）
sorted_names = sorted(summary.keys(), key=lambda x: summary[x]['MAE_mean'])

# 绘制 MAE 对比图
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# MAE 柱状图
mae_means = [summary[name]['MAE_mean'] for name in sorted_names]
mae_stds = [summary[name]['MAE_std'] for name in sorted_names]
bars1 = ax1.bar(sorted_names, mae_means, yerr=mae_stds, capsize=5, color='skyblue', edgecolor='black')
ax1.set_ylabel('MAE (mN/m)')
ax1.set_title('Ablation Study: MAE Comparison')
ax1.grid(axis='y', linestyle='--', alpha=0.6)
# 添加数值标签
for bar, val in zip(bars1, mae_means):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, f'{val:.3f}', ha='center', va='bottom', fontsize=9)

# R² 柱状图
r2_means = [summary[name]['R2_mean'] for name in sorted_names]
r2_stds = [summary[name]['R2_std'] for name in sorted_names]
bars2 = ax2.bar(sorted_names, r2_means, yerr=r2_stds, capsize=5, color='lightgreen', edgecolor='black')
ax2.set_ylabel('R²')
ax2.set_title('Ablation Study: R² Comparison')
ax2.grid(axis='y', linestyle='--', alpha=0.6)
for bar, val in zip(bars2, r2_means):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() - 0.02, f'{val:.3f}', ha='center', va='top', fontsize=9)

plt.tight_layout()
plt.savefig('ablation_results.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n✅ 消融实验完成！结果图已保存为 ablation_results.png")

# 打印汇总表格
print("\n📊 消融实验汇总表:")
print("-" * 60)
print(f"{'Feature Set':<20} {'MAE Mean':<12} {'MAE Std':<12} {'R² Mean':<12} {'R² Std':<12}")
for name in sorted_names:
    print(f"{name:<20} {summary[name]['MAE_mean']:.4f}     {summary[name]['MAE_std']:.4f}     {summary[name]['R2_mean']:.4f}     {summary[name]['R2_std']:.4f}")