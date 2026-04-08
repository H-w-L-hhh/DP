import numpy as np
from ServerBA import ServerBA

# =====================================================================
# 1. 客户端逻辑：按指令加噪 (保持不变)
# =====================================================================
class LocalClient:
    def __init__(self, client_id, dimension):
        self.client_id = client_id
        self.dimension = dimension

    def add_noise(self, true_vector, server_lambda):
        """
        本地只负责用服务器下发的 lambda 进行加噪。
        """
        local_scale = server_lambda
        noise = np.random.laplace(0, local_scale, size=self.dimension)
        return true_vector + noise


# =====================================================================
# 2. 核心实验引擎 (已适配两阶段交互逻辑)
# =====================================================================
def run_single_setting(w, epsilon, num_clients, client_data_subset, calc_error_fn, num_runs=10):
    time_steps, dimension = client_data_subset[0].shape
    global_true_data = sum(client_data_subset)

    ba_mae_runs, ba_mre_runs = [], []

    for run in range(num_runs):
        # 1. 实例化客户端
        clients = [LocalClient(i, dimension) for i in range(num_clients)]

        # 2. 实例化服务器端算法引擎
        server_ba = ServerBA(epsilon, w, dimension)

        global_ba_estimates = []

        for t in range(time_steps):

            # ==========================================================
            # 阶段 1：服务器下发单位预算，机构试探性加噪聚合（测距用）
            # ==========================================================
            lambda_test, eps_test = server_ba.step_phase1_get_unit_budget()
            agg_test_data = np.zeros(dimension)

            for i in range(num_clients):
                local_true_vec = client_data_subset[i][t]
                agg_test_data += clients[i].add_noise(local_true_vec, lambda_test)

            # ==========================================================
            # 阶段 2：服务器拿到试探数据评估距离，做出是否重发布的决策
            # ==========================================================
            needs_republish, decision_result = server_ba.step_phase2_evaluate_and_decide(agg_test_data)

            # ==========================================================
            # 阶段 3：根据服务器决策，执行真实的预算扣除与数据发布
            # ==========================================================
            if needs_republish:
                # [距离超标] 触发二次通信：解析正式预算，要求机构重新加噪
                lambda_pub, eps_pub = decision_result
                agg_pub_data = np.zeros(dimension)

                for i in range(num_clients):
                    local_true_vec = client_data_subset[i][t]
                    # 机构使用新的、更大的预算 (lambda_pub) 重新加噪
                    agg_pub_data += clients[i].add_noise(local_true_vec, lambda_pub)

                # 服务器接收第二轮聚合数据，更新内部状态并正式发布
                pub_ba = server_ba.step_phase3_publish_new_data(agg_pub_data, eps_pub)

            else:
                # [距离未超标] 预算节省：直接沿用服务器返回的旧时刻发布数据
                # 不用进行第二轮通信，直接把旧数据当做本时刻的结果
                pub_ba = decision_result

            # === 记录本轮全局最终发布数据 ===
            global_ba_estimates.append(pub_ba)

        # 整个时间序列跑完，结算误差
        mae_ba, mre_ba = calc_error_fn(global_true_data, np.array(global_ba_estimates))

        ba_mae_runs.append(mae_ba)
        ba_mre_runs.append(mre_ba)

    # 返回多次运行的平均误差
    return (np.mean(ba_mae_runs), np.mean(ba_mre_runs))