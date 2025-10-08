import pandas as pd
import numpy as np

def feature_normalization(data: np.ndarray) -> np.ndarray:
    """
    对数据进行归一化 (min-max scaling 到 [0,1])
    data: numpy 数组
    return: 归一化后的 numpy 数组
    """
    min_vals = np.min(data, axis=0)
    max_vals = np.max(data, axis=0)
    # 避免除零错误
    ranges = np.where(max_vals - min_vals == 0, 1, max_vals - min_vals)
    normalized_data = (data - min_vals) / ranges
    return normalized_data

def normalize_vertical_csv(input_path: str, output_path: str):
    """
    读取竖列式 CSV -> 转置 -> 归一化 -> 转回竖列 -> 输出新 CSV
    """
    # 读取 CSV，第一行是标签，其余行是数值
    df = pd.read_csv(input_path, header=None)

    # 第一行是标签
    labels = df.iloc[0, :].tolist()

    # 从第二行开始是特征值，转置成 (样本数 × 特征数)
    features = df.iloc[1:, :].T.to_numpy(dtype=float)

    # 归一化
    features_norm = feature_normalization(features)

    # 再转回原始竖列格式
    df_out = pd.DataFrame(features_norm.T)  # 转回 (特征数 × 样本数)
    df_out.loc[-1] = labels                 # 把标签放回第一行
    df_out.index = df_out.index + 1
    df_out = df_out.sort_index()

    # 保存结果
    df_out.to_csv(output_path, index=False, header=False)
    print(f"✅ 数据已归一化并保存到: {output_path}")

if __name__ == "__main__":
    # 修改为你的本地路径
    input_csv = "E:/我的文档/26字母摩尔斯电码/TE.csv"       # 原始竖列数据
    output_csv = "E:/Python/TE.csv"  # 归一化后的数据
    normalize_vertical_csv(input_csv, output_csv)
