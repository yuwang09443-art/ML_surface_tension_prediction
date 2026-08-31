import pandas as pd
from rdkit import Chem

df = pd.read_csv('data.csv')
print(f"总数据: {len(df)} 条")

invalid_examples = []
valid_count = 0

for idx, row in df.iterrows():
    smiles = str(row['SMILES']).strip()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        # 记录前10个无效的例子及其可能的问题
        if len(invalid_examples) < 10:
            invalid_examples.append((smiles, idx))
    else:
        valid_count += 1

print(f"有效 SMILES 数量: {valid_count}")
print(f"无效 SMILES 数量: {len(df) - valid_count}")

if invalid_examples:
    print("\n前10个无效 SMILES 示例:")
    for smi, idx in invalid_examples:
        print(f"  - 行{idx}: '{smi}' (长度{len(smi)})")
        
    # 检查是否包含非ASCII字符
    has_nonascii = any(any(ord(c) > 127 for c in smi) for smi, _ in invalid_examples)
    if has_nonascii:
        print("\n⚠️ 检测到非ASCII字符（如中文、乱码），请清理！")
    else:
        print("\n所有示例看起来仅含ASCII字符，可能是SMILES语法错误。")