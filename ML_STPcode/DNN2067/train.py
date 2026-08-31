import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import rdFingerprintGenerator
import matplotlib.pyplot as plt

#检查GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f" working device: {device}")

#从SMILES生成Morgan指纹（位向量）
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

#加载数据
full_df = pd.concat([pd.read_csv('../data.csv'), pd.read_csv('../validation.csv')], ignore_index=True)
# 打乱顺序
full_df = full_df.sample(frac=1, random_state=42).reset_index(drop=True)

# 按 8:2 划分
split_idx = int(len(full_df) * 0.8)
train_df = full_df.iloc[:split_idx].reset_index(drop=True)
val_df = full_df.iloc[split_idx:].reset_index(drop=True)

print(f"新训练集: {len(train_df)} 条, 新验证集: {len(val_df)} 条")

#提取特征
train_smiles = train_df['SMILES'].values
train_temp = train_df['TempK'].values.reshape(-1,1).astype(np.float32)
train_sigma = train_df['Sigma'].values.astype(np.float32)

val_smiles = train_df['SMILES'].values
val_temp = train_df['TempK'].values.reshape(-1,1).astype(np.float32)
val_sigma = train_df['Sigma'].values.astype(np.float32)

#生成指纹特征
train_fps = []
for smi in train_smiles:
    fp = smiles_to_morgan_fp(smi) #可修改参数
    if fp is None:
        fp = np.zeros(2048, dtype=np.float32)
    train_fps.append(fp)
train_fps = np.array(train_fps)

val_fps = []
for smi in val_smiles:
    fp = smiles_to_morgan_fp(smi) #可修改参数
    if fp is None:
        fp = np.zeros(2048, dtype=np.float32)
    val_fps.append(fp)
val_fps = np.array(val_fps)

X_train = np.hstack([train_fps, train_temp])
X_val = np.hstack([val_fps, val_temp])
Y_train = train_sigma.reshape(-1,1)
Y_val = val_sigma.reshape(-1,1)

print(f"featrues dimension:{X_train.shape[1]}")

#标准化
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

#转换为PyTorch Tensor
X_train_t = torch.tensor(X_train_scaled, dtype= torch.float32).to(device)
Y_train_t = torch.tensor(Y_train, dtype= torch.float32).to(device)
X_val_t = torch.tensor(X_val_scaled, dtype=torch.float32).to(device)
Y_val_t = torch.tensor(Y_val, dtype=torch.float32).to(device)

#定义DNN模型
class SurfaceTensionDNN(nn.Module):
    def __init__(self, input_dim):
        super(SurfaceTensionDNN,self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256,128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )
    def forward(self, x):
        return self.net(x)
model = SurfaceTensionDNN(X_train.shape[1]).to(device)
print(model)

#训练
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)

batch_size = 64
train_dataset = TensorDataset(X_train_t, Y_train_t)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

epochs = 400
best_val_loss = float('inf')
patience = 50
patience_counter = 0

train_losses = []
val_losses = []

print("\n 开始训练...")
for epoch in range(epochs):
    model.train()
    total_train_loss = 0
    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()
        pred = model(batch_X)
        loss = criterion(pred, batch_y)
        loss.backward()
        optimizer.step()
        total_train_loss += loss.item()
    avg_train_loss = total_train_loss / len(train_loader)
    train_losses.append(avg_train_loss)

# 验证
    model.eval()
    with torch.no_grad():
        val_pred = model(X_val_t)
        val_loss = criterion(val_pred, Y_val_t).item()
    val_losses.append(val_loss)

# 学习率调度
    scheduler.step(val_loss)

# 早停
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
# 保存最佳模型
        torch.save(model.state_dict(), 'best_model.pth')
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f"早停于第 {epoch+1} 轮")
            break

    if (epoch+1) % 20 == 0:
        print(f"Epoch {epoch+1:3d}/{epochs} | Train Loss: {avg_train_loss:.6f} | Val Loss: {val_loss:.6f}")

print(" 训练完成，最佳验证损失: {:.6f}".format(best_val_loss))

#加载最佳模型并评估
model.load_state_dict(torch.load('best_model.pth'))
model.eval()
with torch.no_grad():
    Y_pred_val = model(X_val_t).cpu().numpy().flatten()
    Y_true_val = Y_val.flatten()

mae = mean_absolute_error(Y_true_val, Y_pred_val)
r2 = r2_score(Y_true_val, Y_pred_val)
print(f"\n 验证集评估结果:")
print(f"MAE: {mae:.4f} (mN/m)")
print(f"R²:  {r2:.4f}")

# ---------------------------- 9. 绘制预测 vs 真实 ----------------------------
plt.figure(figsize=(6,6))
plt.scatter(Y_true_val, Y_pred_val, alpha=0.6, s=10)
plt.plot([Y_true_val.min(), Y_true_val.max()], [Y_true_val.min(), Y_true_val.max()], 'r--')
plt.xlabel('True Sigma (mN/m)')
plt.ylabel('Predicted Sigma (mN/m)')
plt.title(f'Validation Set (MAE={mae:.3f}, R²={r2:.3f})')
plt.grid(True)
plt.savefig('validation_scatter.png', dpi=150)
plt.show()

print("✅ 散点图已保存为 validation_scatter.png,end.")