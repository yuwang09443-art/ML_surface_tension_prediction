import pandas as pd
from rdkit import Chem

# 读取数据
df = pd.read_csv('data.csv')
print(f"总行数: {len(df)}")
print(f"列名: {df.columns.tolist()}")

# 只取前10行测试
sample = df.head(100)

for idx, row in sample.iterrows():
    smiles = str(row['SMILES']).strip()   # 去除首尾空格
    print(f"行{idx}: SMILES='{smiles}'", end=" ")
    
    # 尝试解析
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        print(" 解析失败")
        # 尝试显示每个字符的ASCII码，查找隐藏字符
        print("   字符序列:", [ord(c) for c in smiles])
    else:
        print(" 解析成功")