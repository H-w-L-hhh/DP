import tkinter as tk
from tkinter import ttk, scrolledtext
import threading

from experiment_configs import run_taobao, run_tdrive, run_foursquare


class LDPExperimentGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("流式场景跨机构差分隐私实验平台")
        # 稍微拉宽一点窗口，以容纳 4 个按钮
        self.root.geometry("750x450")

        # 顶部配置区
        frame_config = ttk.LabelFrame(root, text="实验配置", padding=(10, 10))
        frame_config.pack(fill="x", padx=10, pady=10)

        ttk.Label(frame_config, text="运行次数 (NUM_RUNS):").pack(side="left")
        self.run_entry = ttk.Entry(frame_config, width=10)
        self.run_entry.insert(0, "10")  # 默认 10 次
        self.run_entry.pack(side="left", padx=5)

        # 按钮区
        frame_buttons = ttk.Frame(root)
        frame_buttons.pack(fill="x", padx=10, pady=5)

        # 稍微精简了按钮文本以适应一行排列
        ttk.Button(frame_buttons, text="▶ Taobao 实验", command=lambda: self.start_thread(run_taobao)).pack(
            side="left", expand=True, padx=5)
        ttk.Button(frame_buttons, text="▶ TDrive(出租车)", command=lambda: self.start_thread(run_tdrive)).pack(
            side="left", expand=True, padx=5)

        # 新增的 Foursquare 按钮
        ttk.Button(frame_buttons, text="▶ Foursquare 实验", command=lambda: self.start_thread(run_foursquare)).pack(
            side="left", expand=True, padx=5)

        # 日志输出区
        self.log_area = scrolledtext.ScrolledText(root, wrap=tk.WORD, height=15)
        self.log_area.pack(fill="both", expand=True, padx=10, pady=10)

        self.log_message("请确保各数据集路径正确。\n准备就绪...")

    def log_message(self, message):
        """线程安全的日志输出"""
        self.log_area.insert(tk.END, message + "\n")
        self.log_area.see(tk.END)
        self.root.update_idletasks()

    def start_thread(self, exp_function):
        try:
            num_runs = int(self.run_entry.get())
        except ValueError:
            self.log_message("请输入有效的数字作为运行次数！")
            return

        self.log_message(f"\n开始启动实验后台线程... (Runs={num_runs})")
        # 启动子线程运行实验，传入 log_message 回调以在 GUI 打印进度
        thread = threading.Thread(target=exp_function, args=(num_runs, self.log_message), daemon=True)
        thread.start()


if __name__ == "__main__":
    root = tk.Tk()
    app = LDPExperimentGUI(root)
    root.mainloop()