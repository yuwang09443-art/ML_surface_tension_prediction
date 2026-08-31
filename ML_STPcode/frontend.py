import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, rdPartialCharges, Fragments, rdFingerprintGenerator, AllChem
import pubchempy as pcp
import tkinter as tk
from tkinter import messagebox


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
    return [np.max(charges), np.min(charges), np.sum(np.abs(charges)), np.std(charges)]

def compute_fragment_features(mol):
    try:
        features = [
            Fragments.fr_Al_OH(mol),    # 脂肪族羟基
            Fragments.fr_Ar_OH(mol),    # 芳香族羟基
            Fragments.fr_Ar_NH(mol),    # 芳香胺
            Fragments.fr_Al_COO(mol),   # 脂肪族羧酸
            Fragments.fr_Ar_COO(mol),   # 芳香族羧酸
            Fragments.fr_COO(mol),      # 总羧酸
        ]
        features.append(Lipinski.NHOHCount(mol))
        return features
    except:
        return [0] * 7

def get_mol_properties(smiles):
    """返回 18 维分子描述符（7+4+7）"""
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
    if charge_feat is None:
        return None
    frag_feat = compute_fragment_features(mol)
    return features + charge_feat + frag_feat

def smiles_to_morgan_fp(smiles, radius=2, n_bits=2048):
    """生成 Morgan 指纹（位向量）"""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        mg = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
        fp = mg.GetFingerprint(mol)
    except:
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    return np.array(fp, dtype=np.float32)


def name_to_smiles(name):
    """尝试将化合物名称转为 SMILES，失败则返回 None"""
    try:
        compounds = pcp.get_compounds(name, 'name')
        if compounds:
            return compounds[0].canonical_smiles
        else:
            return None
    except:
        return None

import torch
import torch.nn as nn
import joblib
from sklearn.preprocessing import StandardScaler

# ---------- DNN 模型类 ----------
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

# ---------- 加载模型和 scaler ----------
def load_dnn(model_dir, model_name, input_dim):
    """
    model_dir: 如 'DNN19' 或 'DNN2067'
    model_name: 权重文件名，如 'DNN19_best.pth'
    input_dim: 19 或 2067
    """
    model_path = f"D:/ML/ML_STPcode/{model_dir}/{model_name}"
    scaler_path = f"D:/ML/ML_STPcode/{model_dir}/scaler.pkl"
    
    model = SurfaceTensionDNN(input_dim)
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.eval()
    scaler = joblib.load(scaler_path)
    return model, scaler

def load_xgb():
    pipeline_path = "D:/ML/ML_STPcode/XGBoost/K_train_with_optimization.pkl"
    pipeline = joblib.load(pipeline_path)  # 包含 scaler + xgb
    return pipeline

# ---------- 预测函数 ----------
def predict_sigma(smiles, temp_k, model_type):
    """
    model_type: 'DNN19', 'DNN2067', 'XGBoost'
    返回预测值 (float) 或 None（出错时）
    """
    # 1. 计算基础属性（18维）
    props = get_mol_properties(smiles)
    if props is None:
        return None
    
    if model_type == 'DNN19':
        # 输入：18属性 + 温度 = 19维
        features = np.array(props + [temp_k], dtype=np.float32).reshape(1, -1)
        model, scaler = load_dnn('DNN19', 'DNN19_best.pth', 19)
        features_scaled = scaler.transform(features)
        tensor = torch.tensor(features_scaled, dtype=torch.float32)
        with torch.no_grad():
            pred = model(tensor).item()
        return pred
    
    elif model_type == 'DNN2067':
        # 输入：指纹(2048) + 属性(18) + 温度(1) = 2067
        fp = smiles_to_morgan_fp(smiles)
        if fp is None:
            return None
        features = np.concatenate([fp, props, [temp_k]]).astype(np.float32).reshape(1, -1)
        model, scaler = load_dnn('DNN2067', 'best_model.pth', 2067)
        features_scaled = scaler.transform(features)
        tensor = torch.tensor(features_scaled, dtype=torch.float32)
        with torch.no_grad():
            pred = model(tensor).item()
        return pred
    
    elif model_type == 'XGBoost':
        # 输入：18属性 + 温度 = 19维
        features = np.array(props + [temp_k], dtype=np.float32).reshape(1, -1)
        pipeline = load_xgb()
        pred = pipeline.predict(features)[0]
        return pred
    
    else:
        raise ValueError("未知模型类型")

# 全局变量，缓存加载的模型和scaler（避免重复加载）
model_cache = {
    'DNN19': {'model': None, 'scaler': None},
    'DNN2067': {'model': None, 'scaler': None},
    'XGBoost': {'pipeline': None}
}

def ensure_model_loaded(model_type):
    """懒加载模型到缓存"""
    if model_type == 'XGBoost':
        if model_cache['XGBoost']['pipeline'] is None:
            model_cache['XGBoost']['pipeline'] = load_xgb()
        return model_cache['XGBoost']['pipeline']
    else:
        if model_cache[model_type]['model'] is None:
            if model_type == 'DNN19':
                input_dim = 19
                model_name = 'DNN19_best.pth'
                model_dir = 'DNN19'
            else:  # DNN2067
                input_dim = 2067
                model_name = 'best_model.pth'
                model_dir = 'DNN2067'
            model, scaler = load_dnn(model_dir, model_name, input_dim)
            model_cache[model_type]['model'] = model
            model_cache[model_type]['scaler'] = scaler
        return model_cache[model_type]['model'], model_cache[model_type]['scaler']

def on_predict():
    """点击输出按钮的回调"""
    # 获取输入
    name_or_smiles = entry_name.get().strip()
    temp_str = entry_temp.get().strip()
    model_type = model_var.get()
    
    if not name_or_smiles:
        messagebox.showerror("错误", "请输入化合物名称或SMILES")
        return
    if not temp_str:
        messagebox.showerror("错误", "请输入温度")
        return
    try:
        temp_k = float(temp_str)
    except ValueError:
        messagebox.showerror("错误", "温度必须是数字")
        return
    
    # 判断输入是名称还是SMILES（简单判断：若包含'/'或空格等可能是名称，否则尝试SMILES）
    # 更可靠：先尝试当作SMILES解析，失败则当作名称查询PubChem
    smi = None
    # 尝试直接作为SMILES
    mol = Chem.MolFromSmiles(name_or_smiles)
    if mol is not None:
        smi = name_or_smiles
    else:
        # 当作名称，查PubChem
        smi = name_to_smiles(name_or_smiles)
        if smi is None:
            messagebox.showerror("错误", f"无法将 '{name_or_smiles}' 转换为SMILES，请检查名称或直接输入SMILES")
            return
    
    # 确保模型加载
    try:
        ensure_model_loaded(model_type)
    except Exception as e:
        messagebox.showerror("加载模型错误", str(e))
        return
    
    # 预测
    try:
        if model_type == 'XGBoost':
            pipeline = model_cache['XGBoost']['pipeline']
            # 提取特征
            props = get_mol_properties(smi)
            if props is None:
                messagebox.showerror("错误", "无效的SMILES")
                return
            features = np.array(props + [temp_k], dtype=np.float32).reshape(1, -1)
            pred = pipeline.predict(features)[0]
        else:
            model = model_cache[model_type]['model']
            scaler = model_cache[model_type]['scaler']
            # 提取特征
            if model_type == 'DNN19':
                props = get_mol_properties(smi)
                if props is None:
                    messagebox.showerror("错误", "无效的SMILES")
                    return
                features = np.array(props + [temp_k], dtype=np.float32).reshape(1, -1)
            else:  # DNN2067
                props = get_mol_properties(smi)
                fp = smiles_to_morgan_fp(smi)
                if props is None or fp is None:
                    messagebox.showerror("错误", "无效的SMILES")
                    return
                features = np.concatenate([fp, props, [temp_k]]).astype(np.float32).reshape(1, -1)
            features_scaled = scaler.transform(features)
            tensor = torch.tensor(features_scaled, dtype=torch.float32)
            with torch.no_grad():
                pred = model(tensor).item()
    except Exception as e:
        messagebox.showerror("预测错误", str(e))
        return
    
    # 显示结果
    label_result.config(text=f"预测表面张力: {pred:.4f} mN/m")

# ---------- 创建 Tkinter 窗口 ----------
root = tk.Tk()
root.title("表面张力预测器")
root.geometry("420x300")
root.configure(bg='white')

# 输入框：名称/SMILES
tk.Label(root, text="化合物名称 或 SMILES:", bg='white', font=('Arial', 10)).pack(pady=(10,2))
entry_name = tk.Entry(root, width=40)
entry_name.pack(pady=2)

# 输入框：温度
tk.Label(root, text="温度 (K):", bg='white', font=('Arial', 10)).pack(pady=(10,2))
entry_temp = tk.Entry(root, width=20)
entry_temp.pack(pady=2)

# 模型选择（单选框）
model_var = tk.StringVar(value="DNN19")
tk.Label(root, text="选择模型:", bg='white', font=('Arial', 10)).pack(pady=(10,2))
frame_radio = tk.Frame(root, bg='white')
frame_radio.pack()
tk.Radiobutton(frame_radio, text="DNN19", variable=model_var, value="DNN19", bg='white').pack(side=tk.LEFT, padx=10)
tk.Radiobutton(frame_radio, text="DNN2067", variable=model_var, value="DNN2067", bg='white').pack(side=tk.LEFT, padx=10)
tk.Radiobutton(frame_radio, text="XGBoost", variable=model_var, value="XGBoost", bg='white').pack(side=tk.LEFT, padx=10)

# 输出按钮
btn_predict = tk.Button(root, text="输出", command=on_predict, font=('Arial', 10), width=10)
btn_predict.pack(pady=15)

# 结果显示
label_result = tk.Label(root, text="", bg='white', font=('Arial', 12, 'bold'))
label_result.pack(pady=5)

root.mainloop()