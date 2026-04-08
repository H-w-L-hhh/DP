import numpy as np
from OptBA import OptBA
from BA import BA


# =====================================================================
# 1. 定义完全本地 DP 架构的客户端 (Local DP Client)
# =====================================================================
class LocalClient:
    def __init__(self, client_id, dimension, epsilon, window_size):
        self.client_id = client_id
        self.dimension = dimension
        self.epsilon = epsilon
        self.window_size = window_size

        # 两个算法的实例化全部下放到本地机构
        self.ba = BA(epsilon=self.epsilon, window_size=self.window_size, dimension=self.dimension)
        self.opt_ba = OptBA(epsilon=self.epsilon, window_size=self.window_size, dimension=self.dimension)

    def process_step(self, current_true_vector, prev_published_opt_ba):
        """本地运行两种算法直接对真实数据加噪"""

        # BA 算法独立运行，无需其他机构的历史信息
        out_ba = self.ba.run_step(current_true_vector)

        # OptBA 算法接收服务器广播的 t-1 时刻所有机构的发布快照进行辅助计算
        out_opt_ba = self.opt_ba.run_step(current_true_vector, prev_published_opt_ba)

        return out_ba, out_opt_ba


# =====================================================================
# 2. 核心实验引擎 (服务器仅做聚合与状态广播)
# =====================================================================
def run_single_setting(w, epsilon, num_clients, client_data_subset, calc_error_fn, num_runs=10):
    time_steps, dimension = client_data_subset[0].shape
    global_true_data = sum(client_data_subset)

    ba_mae_runs, ba_mre_runs = [], []
    opt_ba_mae_runs, opt_ba_mre_runs = [], []

    for run in range(num_runs):
        # 1. 初始化所有客户端。客户端获得完整的 epsilon 预算
        clients = [LocalClient(i, dimension, epsilon, w) for i in range(num_clients)]

        global_ba_estimates = []
        global_opt_ba_estimates = []

        # 服务器端维护：用于向各机构广播的 t-1 时刻各机构发布数据缓存 (供 OptBA 使用)
        prev_published_opt_ba = [None] * num_clients

        for t in range(time_steps):
            aggregated_ba = np.zeros(dimension)
            aggregated_opt_ba = np.zeros(dimension)

            # 冻结 t-1 时刻的全局状态快照，防止在 i 循环中被边算边覆盖
            snapshot_prev_opt_ba = list(prev_published_opt_ba)

            # 新建临时列表，用于服务器暂存 t 时刻各机构产生的新发布数据
            current_t_published_opt_ba = [None] * num_clients

            for i in range(num_clients):
                local_true_vec = client_data_subset[i][t]

                # 步骤 A：机构本地使用两大算法处理真实数据
                # 服务器下发 snapshot (即 t-1 时刻其余机构的数据) 供本地 OptBA 算法使用
                out_ba, out_opt_ba = clients[i].process_step(
                    local_true_vec, snapshot_prev_opt_ba
                )

                # 步骤 B：服务器收集并暂存本机构 t 时刻的 OptBA 输出，准备在下一轮做广播
                current_t_published_opt_ba[i] = out_opt_ba

                # 步骤 C：服务器执行全局聚合
                aggregated_ba += out_ba
                aggregated_opt_ba += out_opt_ba

            # 所有机构在时刻 t 结算完毕，服务器统一更新缓存，转为下一时刻的 "prev"
            prev_published_opt_ba = current_t_published_opt_ba

            # 记录本时刻全局聚合的估计值
            global_ba_estimates.append(aggregated_ba)
            global_opt_ba_estimates.append(aggregated_opt_ba)

        # 计算这一 run 的全局误差
        mae_ba, mre_ba = calc_error_fn(global_true_data, np.array(global_ba_estimates))
        mae_opt_ba, mre_opt_ba = calc_error_fn(global_true_data, np.array(global_opt_ba_estimates))

        ba_mae_runs.append(mae_ba)
        ba_mre_runs.append(mre_ba)
        opt_ba_mae_runs.append(mae_opt_ba)
        opt_ba_mre_runs.append(mre_opt_ba)

    # 返回多次 run 的均值
    return (np.mean(ba_mae_runs), np.mean(ba_mre_runs),
            np.mean(opt_ba_mae_runs), np.mean(opt_ba_mre_runs))