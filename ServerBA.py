import numpy as np


class ServerBA:
    def __init__(self, epsilon, window_size, dimension):
        self.epsilon = epsilon
        self.w = window_size
        self.d = dimension
        self.last_published_output = np.zeros(dimension)
        self.last_publish_time = 0
        self.last_budget_used = 0.0
        self.current_time_step = 0
        self.unit_budget = self.epsilon / (2.0 * self.w)

    def step_phase1_get_unit_budget(self):
        """
        同一时间步动作 1：时间步推进，服务器下发固定的单位预算。
        各机构用此预算加噪聚合，仅用于服务器测距。
        """
        self.current_time_step += 1
        epsilon_test = self.unit_budget
        lambda_test = 1.0 / (epsilon_test * self.d)

        return lambda_test, epsilon_test

    def step_phase2_evaluate_and_decide(self, aggregated_test_data):
        """
        同一时间步动作 2：测距，并使用原算法的动态 lambda 作为阈值进行决策。
        """
        o_l = self.last_published_output

        # 1. 计算无额外隐私消耗的纯 L1 距离
        dis = np.sum(np.abs(o_l - aggregated_test_data)) / self.d

        to_nullify = int(round(self.last_budget_used / self.unit_budget)) - 1

        if (self.current_time_step - self.last_publish_time) <= to_nullify:
            # 相似/冷却期内：直接发布上一时刻发布
            return False, o_l.copy()

        # 计算自从上次发布到现在，积攒了多少个单位预算
        to_absorb = self.current_time_step - (self.last_publish_time + to_nullify)

        # 计算累积的动态预算 和 对应的动态拉普拉斯尺度
        epsilon_dynamic = self.unit_budget * min(to_absorb, self.w)
        lambda_dynamic = 1.0 / epsilon_dynamic

        # 2. 设定阈值
        threshold = lambda_dynamic

        if dis > threshold:
            # 距离超阈值：要求机构使用刚算出的 epsilon_dynamic 重新加噪聚合
            return True, (lambda_dynamic, epsilon_dynamic)
        else:
            # 距离未超阈值：不更新状态，预算继续攒到下一个时间步
            return False, o_l.copy()

    def step_phase3_publish_new_data(self, aggregated_publish_data, epsilon_publish):
        """
        同一时间步动作 3：如果超标了，接收各机构用新预算聚合的数据并正式发布。
        """
        self.last_published_output = aggregated_publish_data.copy()
        self.last_publish_time = self.current_time_step
        self.last_budget_used = epsilon_publish
        return self.last_published_output.copy()