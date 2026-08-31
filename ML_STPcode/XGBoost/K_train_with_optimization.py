import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdPartialCharges, Fragments, Lipinski
from sklearn.model_selection import KFold, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score, make_scorer
from xgboost import XGBRegressor
import joblib
import time
import matplotlib.pyplot as plt
import sys

print("="*60)
print(" 启动带超参数优化的 XGBoost 训练脚本")
print("="*60)

# ==================== 1. 加载数据 ====================
print("\n1. 加载数据...")
df1 = pd.read_csv('../data.csv')
df2 = pd.read_csv('../validation.csv')
df = pd.concat([df1, df2], ignore_index=True)
print(f"   合并后总样本数: {len(df)}")

# 检查列名
expected_cols = ['name', 'TempK', 'Sigma', 'SMILES']
if not all(col in df.columns for col in expected_cols):
    print("   警告: 列名与预期不符，当前列名:", df.columns.tolist())

# 删除缺失值
df.dropna(subset=['SMILES', 'TempK', 'Sigma'], inplace=True)
print(f"   删除缺失值后剩余 {len(df)} 条数据")

# ==================== 2. 特征工程 ====================
print("\n2. 计算分子描述符...")
start_time = time.time()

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

features_list = []
valid_indices = []
for idx, row in df.iterrows():
    feat = smiles_to_features(row['SMILES'])
    if feat is not None:
        # 最后添加温度
        combined = feat + [row['TempK']]
        features_list.append(combined)
        valid_indices.append(idx)
    if (idx+1) % 2000 == 0:
        print(f"   已处理 {idx+1}/{len(df)} 条")

if not features_list:
    raise RuntimeError("所有 SMILES 均无效，请检查数据！")

X = np.array(features_list, dtype=np.float32)
y = df.loc[valid_indices, 'Sigma'].values.astype(np.float32)
print(f"   有效样本数: {len(X)}, 特征维度: {X.shape[1]}")
print(f"   特征计算耗时: {time.time()-start_time:.2f} 秒")

# ==================== 3. 超参数优化（带K折交叉验证） ====================
print("\n3. 开始超参数优化（GridSearch + 5折交叉验证）...")
# 定义参数网格（可根据需要调整）
param_grid = {
    'xgb__n_estimators': [100, 200, 300],
    'xgb__max_depth': [3, 6, 9],
    'xgb__learning_rate': [0.01, 0.05, 0.1],
    'xgb__subsample': [0.7, 0.8, 0.9],
    'xgb__colsample_bytree': [0.7, 0.8, 0.9],
    'xgb__reg_alpha': [0, 0.1, 1],
    'xgb__reg_lambda': [1, 1.5, 2],
    'xgb__gamma': [0, 0.1, 0.2]
}
# 注意：网格可能很大，建议先用随机搜索，这里以GridSearch演示，但会限制组合
# 为减少时间，下面使用 RandomizedSearchCV
param_dist = {
    'xgb__n_estimators': [100, 200, 300, 500],
    'xgb__max_depth': [3, 5, 7, 9],
    'xgb__learning_rate': [0.01, 0.03, 0.05, 0.1, 0.15],
    'xgb__subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
    'xgb__colsample_bytree': [0.6, 0.7, 0.8, 0.9, 1.0],
    'xgb__reg_alpha': [0, 0.1, 0.5, 1, 2],
    'xgb__reg_lambda': [0.5, 1, 1.5, 2, 3],
    'xgb__gamma': [0, 0.05, 0.1, 0.2]
}

# 构建 Pipeline（标准化 + XGBoost）
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('xgb', XGBRegressor(random_state=42, verbosity=0))
])

# 定义评分器（RMSE，越小越好）
rmse_scorer = make_scorer(lambda y_true, y_pred: np.sqrt(mean_squared_error(y_true, y_pred)),
                          greater_is_better=False)

# 使用 RandomizedSearchCV 加速（也可以改用 GridSearchCV）
search = RandomizedSearchCV(
    pipeline,
    param_distributions=param_dist,
    n_iter=30,                     # 随机尝试30组参数
    cv=KFold(n_splits=5, shuffle=True, random_state=42),
    scoring=rmse_scorer,
    n_jobs=-1,
    verbose=1,
    random_state=42,
    return_train_score=False
)

search.fit(X, y)

print("\n   最佳参数组合:")
best_params = search.best_params_
for key, val in best_params.items():
    print(f"      {key}: {val}")
print(f"   最佳交叉验证 RMSE: {-search.best_score_:.4f}")  # 负值转正

# ==================== 4. 使用最佳模型重新评估K折（输出详细折分数） ====================
print("\n4. 使用最佳模型进行5折交叉验证（详细结果）...")
best_pipeline = search.best_estimator_

k = 5
kf = KFold(n_splits=k, shuffle=True, random_state=42)
fold_rmse = []
fold_r2 = []

# 手动循环，以便收集每折指标
for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
    X_train_fold, X_val_fold = X[train_idx], X[val_idx]
    y_train_fold, y_val_fold = y[train_idx], y[val_idx]
    
    # 重新训练模型（复制最佳参数）
    # 注意：由于 pipeline 包含 scaler，需要重新fit
    model_fold = Pipeline([
        ('scaler', StandardScaler()),
        ('xgb', XGBRegressor(**{k.replace('xgb__',''): v for k,v in best_params.items() if k.startswith('xgb__')},
                             random_state=42, verbosity=0))
    ])
    model_fold.fit(X_train_fold, y_train_fold)
    
    y_pred_fold = model_fold.predict(X_val_fold)
    rmse_fold = np.sqrt(mean_squared_error(y_val_fold, y_pred_fold))
    r2_fold = r2_score(y_val_fold, y_pred_fold)
    fold_rmse.append(rmse_fold)
    fold_r2.append(r2_fold)
    print(f"   Fold {fold+1}: RMSE = {rmse_fold:.4f}, R² = {r2_fold:.4f}")

print(f"\n   平均 RMSE: {np.mean(fold_rmse):.4f} (±{np.std(fold_rmse):.4f})")
print(f"   平均 R²  : {np.mean(fold_r2):.4f} (±{np.std(fold_r2):.4f})")

# ==================== 5. 绘制K折结果图 ====================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
ax1.bar(range(1, k+1), fold_rmse, color='skyblue', edgecolor='black')
ax1.axhline(y=np.mean(fold_rmse), color='red', linestyle='--', label=f'均值 = {np.mean(fold_rmse):.3f}')
ax1.fill_between([0.5, k+0.5], 
                 np.mean(fold_rmse)-np.std(fold_rmse), 
                 np.mean(fold_rmse)+np.std(fold_rmse), 
                 color='red', alpha=0.2, label=f'±1σ = {np.std(fold_rmse):.3f}')
ax1.set_xlabel('Fold')
ax1.set_ylabel('RMSE (mN/m)')
ax1.set_title('5-Fold Cross-Validation RMSE (Best Model)')
ax1.legend()
ax1.grid(axis='y', linestyle='--', alpha=0.6)

ax2.bar(range(1, k+1), fold_r2, color='lightgreen', edgecolor='black')
ax2.axhline(y=np.mean(fold_r2), color='red', linestyle='--', label=f'均值 = {np.mean(fold_r2):.3f}')
ax2.fill_between([0.5, k+0.5], 
                 np.mean(fold_r2)-np.std(fold_r2), 
                 np.mean(fold_r2)+np.std(fold_r2), 
                 color='red', alpha=0.2, label=f'±1σ = {np.std(fold_r2):.3f}')
ax2.set_xlabel('Fold')
ax2.set_ylabel('R²')
ax2.set_title('5-Fold Cross-Validation R² (Best Model)')
ax2.legend()
ax2.grid(axis='y', linestyle='--', alpha=0.6)

plt.tight_layout()
#plt.savefig('kfold_t_w_o_best_model_results.png', dpi=300, bbox_inches='tight')
plt.show()
print("   K折结果图已保存为 kfold_t_w_o_best_model_results.png")

# ==================== 6. 保存最终模型 ====================
# best_pipeline 已经用全部数据训练（因为 GridSearchCV 默认 refit=True）
#joblib.dump(best_pipeline, 'K_train_with_optimization.pkl')
print("\n5. 最终模型已保存为 K_train_with_optimization.pkl（包含标准化器）")

# ==================== 7. 预测函数示例 ====================
def predict_sigma(smiles, temp_k, pipeline):
    """使用保存的pipeline预测表面张力"""
    feat = smiles_to_features(smiles)
    if feat is None:
        return None
    input_vec = np.array(feat + [temp_k], dtype=np.float32).reshape(1, -1)
    return pipeline.predict(input_vec)[0]

# 测试
test_smiles = "CCCO"
test_temp = 298.15
pred = predict_sigma(test_smiles, test_temp, best_pipeline)
if pred is not None:
    print(f"\n   测试: {test_smiles} 在 {test_temp} K 的表面张力预测值: {pred:.2f} mN/m")
else:
    print("\n   测试SMILES无效")

print("\n" + "="*60)
print(" 全部流程执行完毕！")
print("="*60)