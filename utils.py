import pandas as pd
import numpy as np

# =====================================================================
# 1. 统一的流数据加载函数
# =====================================================================
def load_data_vectors(file_path):
    """
    统一的流数据加载器：
    - 第一列为时间索引，读取全局矩阵，转化为 (T, d)
    """
    try:
        # 读取 CSV，将第一列作为索引，并将剩余数据转为 Numpy 矩阵
        df = pd.read_csv(file_path, index_col=0)
        data_matrix = df.values

        if data_matrix.size == 0:
            raise ValueError(f"加载的数据集 {file_path} 为空。")

        return data_matrix

    except Exception as e:
        raise FileNotFoundError(f"读取文件 {file_path} 失败。具体原因: {e}")


# =====================================================================
# 2. 统一的误差评估函数
# =====================================================================
def calculate_errors(true_matrix, est_matrix):
    """
    统一的误差评估函数
    """
    # 获取矩阵的总元素个数 n (T * d)
    n = true_matrix.size

    # 1. 计算MAE
    mae = np.mean(np.abs(true_matrix - est_matrix))

    # 2. 计算 MRE
    # 这样当数据规模 n 增大时，作为分母兜底的 delta 会变小
    delta = 0.01 * n

    # 分母：取 |真实值| 和 delta 中的最大值
    denominator = np.maximum(np.abs(true_matrix), delta)

    # 计算 MRE
    mre = np.mean(np.abs(true_matrix - est_matrix) / denominator)

    return mae, mre