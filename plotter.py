import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def setup_plot_style():
    plt.rcParams['font.family'] = 'serif'
    try:
        plt.rcParams['font.serif'] = ['Times New Roman'] + plt.rcParams['font.serif']
    except Exception:
        pass

def plot_metrics_vs_window(results, fixed_epsilon, fixed_clients, dataset_name, save_path):
    setup_plot_style()
    x_values = results["w"]
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    metric = "MRE"

    # 绘制三条曲线：ServerBA, BA, OptBA
    ax.plot(x_values, results[f"ServerBA_{metric}"], 'b-o', label='ServerBA') # 蓝色实线，圆形标记
    ax.plot(x_values, results[f"BA_{metric}"], 'm--d', label='BA')            # 洋红色虚线，菱形标记
    ax.plot(x_values, results[f"OptBA_{metric}"], 'r--s', label='OptBA')      # 红色虚线，方形标记

    ax.set_xlabel('Window Size ($w$)')
    ax.set_ylabel(metric)
    ax.set_title(rf'{dataset_name} {metric} vs Window ($\epsilon={fixed_epsilon}$, K={fixed_clients})')
    ax.legend()
    ax.grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    plt.savefig(save_path)
    print(f"✅ 图表已保存: {save_path}")
    plt.close(fig)

def plot_metrics_vs_epsilon(results, fixed_w, fixed_clients, dataset_name, save_path):
    setup_plot_style()
    x_values = results["epsilon"]
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    metric = "MRE"

    # 绘制三条曲线
    ax.plot(x_values, results[f"ServerBA_{metric}"], 'b-o', label='ServerBA')
    ax.plot(x_values, results[f"BA_{metric}"], 'm--d', label='BA')
    ax.plot(x_values, results[f"OptBA_{metric}"], 'r--s', label='OptBA')

    ax.set_xlabel(r'Privacy Budget ($\epsilon$)')
    ax.set_ylabel(metric)
    ax.set_title(rf'{dataset_name} {metric} vs Epsilon ($w={fixed_w}$, K={fixed_clients})')
    ax.legend()
    ax.grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    plt.savefig(save_path)
    print(f"✅ 图表已保存: {save_path}")
    plt.close(fig)

def plot_metrics_vs_clients(results, fixed_epsilon, fixed_w, dataset_name, save_path):
    setup_plot_style()
    x_values = results["num_clients"]
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    metric = "MRE"

    # 绘制三条曲线
    ax.plot(x_values, results[f"ServerBA_{metric}"], 'b-o', label='ServerBA')
    ax.plot(x_values, results[f"BA_{metric}"], 'm--d', label='BA')
    ax.plot(x_values, results[f"OptBA_{metric}"], 'r--s', label='OptBA')

    ax.set_xlabel('Active Clients ($K$)')
    ax.set_ylabel(metric)
    ax.set_title(rf'{dataset_name} {metric} vs Clients ($\epsilon={fixed_epsilon}$, $w={fixed_w}$)')
    ax.legend()
    ax.set_xticks(x_values)
    ax.grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    plt.savefig(save_path)
    print(f"✅ 图表已保存: {save_path}")
    plt.close(fig)