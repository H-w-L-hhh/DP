import time

from engine_base import run_single_setting as run_base
from engine_opt import run_single_setting as run_opt
from plotter import plot_metrics_vs_window, plot_metrics_vs_epsilon, plot_metrics_vs_clients


def run_experiment_pipeline(dataset_name, all_client_data, calc_error_fn, w_sizes, fixed_w, eps_values, fixed_eps,
                            k_values, fixed_k, merge_data, NUM_RUNS, log_callback=print):
    # 统一指标键名：ServerBA(来自 base), BA 和 OptBA(来自 opt)
    metric_keys = ["ServerBA_MAE", "ServerBA_MRE", "BA_MAE", "BA_MRE", "OptBA_MAE", "OptBA_MRE"]

    # ================= 实验 1: 评估 w =================
    log_callback(f"\n[{dataset_name}] 实验 1/3: 评估 w 的影响")
    res_w = {k: [] for k in ["w"] + metric_keys}
    res_w["w"] = w_sizes

    for w in w_sizes:
        start_t = time.time()

        # 1. 运行 base 引擎，获取 ServerBA 结果 (MAE, MRE)
        metrics_server = run_base(w, fixed_eps, fixed_k, all_client_data, calc_error_fn, NUM_RUNS)
        # 2. 运行 opt 引擎，获取 BA 和 OptBA 结果 (BA_MAE, BA_MRE, OptBA_MAE, OptBA_MRE)
        metrics_local = run_opt(w, fixed_eps, fixed_k, all_client_data, calc_error_fn, NUM_RUNS)

        # 3. 拼接所有结果
        metrics = (metrics_server[0], metrics_server[1],
                   metrics_local[0], metrics_local[1],
                   metrics_local[2], metrics_local[3])

        for i, key in enumerate(metric_keys):
            res_w[key].append(metrics[i])

        # 打印时，索引 1 是 ServerBA_MRE, 索引 3 是 BA_MRE, 索引 5 是 OptBA_MRE
        log_callback(
            f"  w={w:<3} | 耗时 {time.time() - start_t:.1f}s | ServerBA_MRE: {metrics[1]:.4f} | BA_MRE: {metrics[3]:.4f} | OptBA_MRE: {metrics[5]:.4f}")

    plot_metrics_vs_window(res_w, fixed_eps, fixed_k, dataset_name, f"{dataset_name}_Metrics_vs_Window.png")

    # ================= 实验 2: 评估 Epsilon =================
    log_callback(f"\n[{dataset_name}] 实验 2/3: 评估 Epsilon 的影响")
    res_eps = {k: [] for k in ["epsilon"] + metric_keys}
    res_eps["epsilon"] = eps_values

    for eps in eps_values:
        start_t = time.time()

        metrics_server = run_base(fixed_w, eps, fixed_k, all_client_data, calc_error_fn, NUM_RUNS)
        metrics_local = run_opt(fixed_w, eps, fixed_k, all_client_data, calc_error_fn, NUM_RUNS)

        metrics = (metrics_server[0], metrics_server[1],
                   metrics_local[0], metrics_local[1],
                   metrics_local[2], metrics_local[3])

        for i, key in enumerate(metric_keys):
            res_eps[key].append(metrics[i])

        log_callback(
            f"  eps={eps:<3} | 耗时 {time.time() - start_t:.1f}s | ServerBA_MRE: {metrics[1]:.4f} | BA_MRE: {metrics[3]:.4f} | OptBA_MRE: {metrics[5]:.4f}")

    plot_metrics_vs_epsilon(res_eps, fixed_w, fixed_k, dataset_name, f"{dataset_name}_Metrics_vs_Epsilon.png")

    # ================= 实验 3: 评估 Clients (K) =================
    log_callback(f"\n[{dataset_name}] 实验 3/3: 评估 Clients(K) 的影响")
    res_k = {k: [] for k in ["num_clients"] + metric_keys}
    res_k["num_clients"] = k_values

    for k in k_values:
        start_t = time.time()
        if merge_data:
            merged_data = []
            base_size = len(all_client_data) // k
            remainder = len(all_client_data) % k
            idx = 0
            for i in range(k):
                size = base_size + (1 if i < remainder else 0)
                merged_data.append(sum(all_client_data[idx: idx + size]))
                idx += size
            test_data = merged_data
        else:
            test_data = all_client_data[:k]

        metrics_server = run_base(fixed_w, fixed_eps, k, test_data, calc_error_fn, NUM_RUNS)
        metrics_local = run_opt(fixed_w, fixed_eps, k, test_data, calc_error_fn, NUM_RUNS)

        metrics = (metrics_server[0], metrics_server[1],
                   metrics_local[0], metrics_local[1],
                   metrics_local[2], metrics_local[3])

        for i, key in enumerate(metric_keys):
            res_k[key].append(metrics[i])

        log_callback(
            f"  K={k:<5} | 耗时 {time.time() - start_t:.1f}s | ServerBA_MRE: {metrics[1]:.4f} | BA_MRE: {metrics[3]:.4f} | OptBA_MRE: {metrics[5]:.4f}")

    plot_metrics_vs_clients(res_k, fixed_eps, fixed_w, dataset_name, f"{dataset_name}_Metrics_vs_Clients.png")
    log_callback(f"{dataset_name} 实验运行完毕！\n" + "=" * 50)


# ================= 实验调用接口 =================
def run_taobao(num_runs, log_callback=print):
    from utils import load_data_vectors, calculate_errors
    data = [load_data_vectors(f"../Taobao/clients/client_{i}.csv") for i in range(10)]
    run_experiment_pipeline("Taobao", data, calculate_errors,
                            w_sizes=[10, 20, 30, 40, 50], fixed_w=20,
                            eps_values=[0.5, 1.0, 1.5, 2.0, 2.5], fixed_eps=1.0,
                            k_values=[2, 4, 6, 8, 10], fixed_k=10, merge_data=True, NUM_RUNS=num_runs,
                            log_callback=log_callback)


def run_tdrive(num_runs, log_callback=print):
    from utils import load_data_vectors, calculate_errors
    data = [load_data_vectors(f"../TDrive/clients/client_{i}.csv") for i in range(10)]
    run_experiment_pipeline("TDrive", data, calculate_errors,
                            w_sizes=[10, 20, 30, 40, 50], fixed_w=20,
                            eps_values=[0.5, 1.0, 1.5, 2.0, 2.5], fixed_eps=1.0,
                            k_values=[2, 4, 6, 8, 10], fixed_k=10, merge_data=True, NUM_RUNS=num_runs,
                            log_callback=log_callback)


def run_foursquare(num_runs, log_callback=print):
    from utils import load_data_vectors, calculate_errors
    data = [load_data_vectors(f"../Foursquare/clients/client_{i}.csv") for i in range(10)]
    run_experiment_pipeline("Foursquare", data, calculate_errors,
                            w_sizes=[10, 20, 30, 40, 50], fixed_w=20,
                            eps_values=[0.5, 1.0, 1.5, 2.0, 2.5], fixed_eps=1.0,
                            k_values=[2, 4, 6, 8, 10], fixed_k=10, merge_data=True, NUM_RUNS=num_runs,
                            log_callback=log_callback)