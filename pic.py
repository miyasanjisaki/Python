import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import string

# 读取数据
data_str = open("letters1.csv", "r", encoding="utf-8", errors="ignore").read().strip()
columns = list(string.ascii_uppercase)  # ['A', 'B', ..., 'Z']
cols_data = [x.strip() for x in data_str.split(",")]

# 构建 DataFrame
df = pd.DataFrame({"Letter": columns, "Predicted": cols_data})

# 统计每列中字母出现频率（不含问号和空格），转成概率
stats = {col: {} for col in columns}
for i, letter in enumerate(columns):
    preds = [c for c in df.loc[i, "Predicted"] if c.isalpha()]
    total = len(preds)
    for p in preds:
        stats[letter][p] = stats[letter].get(p, 0) + 1
    # 转换为比例（概率）
    if total > 0:
        for p in stats[letter]:
            stats[letter][p] = stats[letter][p] / total
    else:
        for p in columns:
            stats[letter][p] = 0.0  # 如果该列没数据，填 0

# 转换为 DataFrame
heatmap_df = pd.DataFrame(stats).fillna(0)
heatmap_df = heatmap_df.reindex(index=columns, columns=columns, fill_value=0)

# 绘制热力图（概率）
plt.figure(figsize=(12, 10))
sns.heatmap(heatmap_df, annot=True, fmt=".2f", cmap="YlGnBu", cbar_kws={'label': 'Accuracy'})
plt.title("Letter Prediction Accuracy Heatmap (A-Z)")
plt.xlabel("True Label")
plt.ylabel("Predicted Label")
plt.savefig("heatmap_accuracy.png", dpi=600, bbox_inches="tight")
plt.tight_layout()
plt.show()
