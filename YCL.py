import pandas as pd
import os

input_file = r"E:/我的文档/raw_csv/26ac.csv"
output_file = r"E:/我的文档/processed_csv/26zm1.csv"

df = pd.read_csv(input_file, header=None)

# 对每一列，除了第一行标签，只处理数字部分
for col in df.columns:
    # 转为浮点数，非数字会变成 NaN，然后填充 0
    df.iloc[1:, col] = pd.to_numeric(df.iloc[1:, col], errors='coerce').abs()
    # 二值化：<=0.1 ->0, >0.1 ->1
    df.iloc[1:, col] = (df.iloc[1:, col] > 0.05).astype(int)

# 创建输出文件夹（如果不存在）
os.makedirs(os.path.dirname(output_file), exist_ok=True)
df.to_csv(output_file, index=False, header=False)

print("处理完成！文件已保存到", output_file)