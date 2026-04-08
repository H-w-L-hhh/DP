import numpy as np


class BA:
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

    def run_step(self, current_true_vector):
        self.current_time_step += 1
        i = self.current_time_step
        c_i = np.array(current_true_vector)
        o_l = self.last_published_output
        l = self.last_publish_time

        dis = np.sum(np.abs(o_l - c_i)) / self.d
        lambda_i_1 = (2.0 * self.w) / (self.epsilon * self.d)
        dis = dis + self._get_laplace_noise(lambda_i_1)

        unit_budget = self.epsilon / (2.0 * self.w)

        to_nullify = int(round(self.last_budget_used / unit_budget)) - 1

        if (i - l) <= to_nullify:
            # 相似/冷却期内：直接发布上一时刻发布
            return o_l.copy()
        else:
            to_absorb = i - (l + to_nullify)
            epsilon_i_2 = unit_budget * min(to_absorb, self.w)
            lambda_i_2 = 1.0 / epsilon_i_2

            if dis > lambda_i_2:
                o_i = c_i + self._get_laplace_noise(lambda_i_2, size=self.d)
                self.last_published_output = o_i
                self.last_publish_time = i
                self.last_budget_used = epsilon_i_2
                return o_i.copy()
            else:
                # 相似：直接发布上一时刻发布
                return o_l.copy()