import numpy as np

class OptBA:
    def __init__(self, epsilon, window_size, dimension):
        self.epsilon = epsilon
        self.w = window_size
        self.d = dimension
        self.last_published_output = np.zeros(dimension)
        self.last_publish_time = 0
        self.last_budget_used = 0.0
        self.current_time_step = 0

    def _get_laplace_noise(self, scale, size=None):
        return np.random.laplace(0, scale, size)

    def run_step(self, current_true_vector, snapshot_prev_data=None):
        self.current_time_step += 1
        i = self.current_time_step
        c_i = np.array(current_true_vector)
        l = self.last_publish_time

        # --- 核心逻辑：寻找全局最佳替身 ---
        valid_prev_data = []
        if snapshot_prev_data is not None:
            valid_prev_data = [data for data in snapshot_prev_data if data is not None]

        if not valid_prev_data:
            valid_prev_data = [self.last_published_output]

        min_raw_dis = float('inf')
        closest_o_l = None

        for o_l_k in valid_prev_data:
            dist = np.sum(np.abs(o_l_k - c_i)) / self.d
            if dist < min_raw_dis:
                min_raw_dis = dist
                closest_o_l = o_l_k
        # ---------------------------------

        lambda_i_1 = (2.0 * self.w) / (self.epsilon * self.d)
        dis = min_raw_dis + self._get_laplace_noise(lambda_i_1)

        unit_budget = self.epsilon / (2.0 * self.w)
        to_nullify = int(round(self.last_budget_used / unit_budget)) - 1

        if (i - l) <= to_nullify:
            # 处于冷却期，返回替身并同步更新本地状态
            self.last_published_output = closest_o_l.copy()
            return closest_o_l.copy()
        else:
            to_absorb = i - (l + to_nullify)
            epsilon_i_2 = unit_budget * min(to_absorb, self.w)
            lambda_i_2 = 1.0 / epsilon_i_2

            if dis > lambda_i_2:
                # 触发更新，加噪
                o_i = c_i + self._get_laplace_noise(lambda_i_2, size=self.d)
                self.last_published_output = o_i
                self.last_publish_time = i
                self.last_budget_used = epsilon_i_2
                return o_i.copy()
            else:
                # 未触发更新，返回替身并同步更新本地状态
                self.last_published_output = closest_o_l.copy()
                return closest_o_l.copy()