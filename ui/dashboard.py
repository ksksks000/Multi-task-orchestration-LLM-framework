"""
交互式控制台 - 基于 rich 的美观中文控制台界面

核心设计：
1. 使用 rich 库构建美观的全中文交互界面
2. 【Windows 终端编码兼容】：设置 stdout 编码为 UTF-8，防止中文乱码
3. 实时显示任务状态、日志、配置信息
4. 支持实时调控场景主控器参数
5. 配置修改通过原子写入持久化

【Windows 编码兼容处理】：
Windows 默认使用 GBK 编码，而项目使用中文界面。
如果不做处理，rich 输出中文时可能出现乱码。
解决方案：
1. 在程序启动时设置 sys.stdout/stderr 的编码为 UTF-8
2. 设置环境变量 PYTHONIOENCODING=utf-8
3. rich 库本身也做了编码兼容处理，但需要确保终端字体支持中文
"""

import os
import sys
import threading
import time
from typing import Any, Callable, Dict, Optional

from rich.console import Console
from rich.layout import Layout
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.live import Live
from rich.prompt import Prompt, IntPrompt, FloatPrompt, Confirm
from rich.theme import Theme

from utils.logger import setup_logger

logger = setup_logger("dashboard")

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass
    try:
        os.system("chcp 65001 > nul 2>&1")
    except Exception:
        pass

custom_theme = Theme({
    "info": "cyan",
    "warning": "yellow",
    "error": "bold red",
    "success": "bold green",
    "title": "bold magenta",
})


class Dashboard:
    """
    交互式控制台

    提供全中文的交互界面，支持：
    1. 查看系统状态（窗口、模型、场景）
    2. 实时调控参数（截屏频率、保存选项等）
    3. 查看和修改任务编排
    4. 控制系统运行（启动、暂停、停止）
    5. 一键清理截图
    """

    def __init__(self, orchestrator=None):
        self.orchestrator = orchestrator
        self.console = Console(theme=custom_theme)
        self._running = False
        self._refresh_interval = 1.0
        self._status_thread: Optional[threading.Thread] = None

    def run(self):
        """启动交互式控制台主循环"""
        self._running = True
        self._show_banner()

        while self._running:
            try:
                self._show_main_menu()
                choice = Prompt.ask(
                    "[bold cyan]请选择操作[/]",
                    choices=["1", "2", "3", "4", "5", "6", "7", "0"],
                    default="1",
                )

                if choice == "1":
                    self._show_system_status()
                elif choice == "2":
                    self._control_system()
                elif choice == "3":
                    self._adjust_scene_params()
                elif choice == "4":
                    self._view_workflow()
                elif choice == "5":
                    self._cleanup_screenshots()
                elif choice == "6":
                    self._model_management()
                elif choice == "7":
                    self._view_logs()
                elif choice == "0":
                    self._running = False
                    self.console.print("[bold yellow]正在退出...[/]")
                    break

            except KeyboardInterrupt:
                self.console.print("\n[bold yellow]按 Ctrl+C 退出，或输入 0 退出[/]")
            except Exception as e:
                self.console.print(f"[bold red]操作异常: {e}[/]")

    def _show_banner(self):
        """显示欢迎横幅"""
        banner = Text()
        banner.append("╔══════════════════════════════════════════╗\n", style="bold magenta")
        banner.append("║     《遗弃之地》自动化工作流控制台       ║\n", style="bold magenta")
        banner.append("║     Abandoned Land Automation Console    ║\n", style="bold magenta")
        banner.append("╚══════════════════════════════════════════╝\n", style="bold magenta")
        self.console.print(banner)

    def _show_main_menu(self):
        """显示主菜单"""
        menu = Table(show_header=False, box=None, padding=(0, 2))
        menu.add_column(style="bold cyan", width=4)
        menu.add_column(style="white", width=30)
        menu.add_row("[1]", "📊 查看系统状态")
        menu.add_row("[2]", "🎮 控制系统运行（启动/暂停/停止）")
        menu.add_row("[3]", "⚙️  调整场景参数（截屏频率等）")
        menu.add_row("[4]", "📋 查看/修改任务编排")
        menu.add_row("[5]", "🧹 一键清理截图")
        menu.add_row("[6]", "🤖 模型管理（重载/热更新）")
        menu.add_row("[7]", "📝 查看日志")
        menu.add_row("[0]", "🚪 退出")
        self.console.print(Panel(menu, title="[bold]主菜单[/]", border_style="cyan"))

    def _show_system_status(self):
        """显示系统状态"""
        if self.orchestrator is None:
            self.console.print("[warning]编排器未初始化[/]")
            return

        status = self.orchestrator.get_full_status()

        status_table = Table(title="系统状态", show_lines=True)
        status_table.add_column("项目", style="bold cyan")
        status_table.add_column("状态", style="white")

        status_table.add_row("编排器", status.get("orchestrator_status", "unknown"))
        status_table.add_row("当前任务", status.get("current_task", "无"))
        status_table.add_row(
            "窗口状态",
            "✅ 正常" if status.get("window_healthy") else f"❌ {status.get('window_status', '异常')}",
        )
        status_table.add_row(
            "模型状态",
            "✅ 已加载" if status.get("model_loaded") else "❌ 未加载",
        )
        status_table.add_row("模型版本", str(status.get("model_version", 0)))

        self.console.print(status_table)

        controllers = status.get("controllers", {})
        if controllers:
            ctrl_table = Table(title="场景控制器状态", show_lines=True)
            ctrl_table.add_column("场景", style="bold cyan")
            ctrl_table.add_column("状态")
            ctrl_table.add_column("循环次数")
            ctrl_table.add_column("队列长度")
            ctrl_table.add_column("截屏间隔")

            for name, info in controllers.items():
                ctrl_table.add_row(
                    name,
                    info.get("status", "unknown"),
                    str(info.get("loop_count", 0)),
                    str(info.get("queue_size", 0)),
                    f"{info.get('screenshot_interval', 0):.2f}s",
                )
            self.console.print(ctrl_table)

        Prompt.ask("[dim]按回车返回[/]", default="")

    def _control_system(self):
        """控制系统运行"""
        if self.orchestrator is None:
            self.console.print("[warning]编排器未初始化[/]")
            return

        self.console.print("\n[bold]系统控制[/]")
        self.console.print("[1] 启动  [2] 暂停  [3] 恢复  [4] 停止  [0] 返回")

        choice = Prompt.ask("选择操作", choices=["1", "2", "3", "4", "0"], default="0")

        if choice == "1":
            self.orchestrator.start()
            self.console.print("[success]系统已启动[/]")
        elif choice == "2":
            self.orchestrator.pause()
            self.console.print("[warning]系统已暂停[/]")
        elif choice == "3":
            self.orchestrator.resume()
            self.console.print("[success]系统已恢复[/]")
        elif choice == "4":
            self.orchestrator.stop()
            self.console.print("[error]系统已停止[/]")

    def _adjust_scene_params(self):
        """调整场景参数"""
        if self.orchestrator is None:
            self.console.print("[warning]编排器未初始化[/]")
            return

        status = self.orchestrator.get_full_status()
        controllers = status.get("controllers", {})
        if not controllers:
            self.console.print("[warning]暂无运行中的场景控制器[/]")
            return

        names = list(controllers.keys())
        self.console.print("\n[bold]选择场景:[/]")
        for i, name in enumerate(names, 1):
            self.console.print(f"  [{i}] {name}")

        idx = IntPrompt.ask("选择", default=1) - 1
        if 0 <= idx < len(names):
            scene_name = names[idx]
            self.console.print(f"\n[bold]调整场景 [{scene_name}] 的参数[/]")
            self.console.print("[1] 截屏频率  [2] 保存训练集  [3] 保存调试截图  [4] 背压阈值  [0] 返回")

            param_choice = Prompt.ask("选择参数", choices=["1", "2", "3", "4", "0"], default="0")

            ctrl = self.orchestrator._controllers.get(scene_name)
            if ctrl is None:
                self.console.print("[error]控制器不存在[/]")
                return

            if param_choice == "1":
                interval = FloatPrompt.ask("新的截屏频率（秒）", default=ctrl._screenshot_interval)
                ctrl.update_config(screenshot_interval=interval)
                self.console.print(f"[success]截屏频率已更新为 {interval}s[/]")
            elif param_choice == "2":
                save = Confirm.ask("是否保存训练集截图", default=ctrl._screenshot_manager.save_for_training)
                ctrl.update_config(save_for_training=save)
            elif param_choice == "3":
                save = Confirm.ask("是否保存调试截图", default=ctrl._screenshot_manager.save_for_debug)
                ctrl.update_config(save_for_debug=save)
            elif param_choice == "4":
                threshold = IntPrompt.ask("新的背压阈值", default=ctrl._screenshot_manager.backpressure_threshold)
                ctrl.update_config(backpressure_threshold=threshold)
                self.console.print(f"[success]背压阈值已更新为 {threshold}[/]")

    def _view_workflow(self):
        """查看和修改任务编排"""
        if self.orchestrator is None:
            self.console.print("[warning]编排器未初始化[/]")
            return

        workflow = self.orchestrator._workflow

        wf_table = Table(title="任务编排", show_lines=True)
        wf_table.add_column("序号", style="bold cyan", width=6)
        wf_table.add_column("名称", width=15)
        wf_table.add_column("类型", width=18)
        wf_table.add_column("循环", width=8)
        wf_table.add_column("启用", width=6)

        for i, task in enumerate(workflow, 1):
            wf_table.add_row(
                str(i),
                task.get("name", ""),
                task.get("type", ""),
                str(task.get("loop", 1)),
                "✅" if task.get("enabled", True) else "❌",
            )
        self.console.print(wf_table)

        if Confirm.ask("是否修改编排", default=False):
            self.console.print("[warning]修改编排将更新 workflow.yaml（原子写入）[/]")
            idx = IntPrompt.ask("选择要修改的任务序号", default=1) - 1
            if 0 <= idx < len(workflow):
                task = workflow[idx]
                enabled = Confirm.ask(f"启用 [{task.get('name', '')}]", default=task.get("enabled", True))
                loop = IntPrompt.ask("循环次数（-1=无限）", default=task.get("loop", 1))
                task["enabled"] = enabled
                task["loop"] = loop
                self.orchestrator.update_workflow_config(workflow)
                self.console.print("[success]编排已更新[/]")

    def _cleanup_screenshots(self):
        """一键清理截图"""
        if Confirm.ask("确认清理所有截图？此操作不可恢复", default=False):
            if self.orchestrator and self.orchestrator._active_controller:
                self.orchestrator._active_controller._screenshot_manager.global_cleanup()
                self.console.print("[success]截图已清理[/]")
            else:
                self.console.print("[warning]无活跃控制器，无法清理[/]")

    def _model_management(self):
        """模型管理"""
        if self.orchestrator is None:
            self.console.print("[warning]编排器未初始化[/]")
            return

        mm = self.orchestrator._model_manager
        self.console.print(f"\n[bold]模型管理[/]")
        self.console.print(f"  状态: {'✅ 已加载' if mm.is_loaded else '❌ 未加载'}")
        self.console.print(f"  版本: {mm.model_version}")
        self.console.print(f"  框架: {mm.framework}")
        self.console.print(f"  设备: {mm.device}")
        self.console.print(f"  热更新: {'✅ 已启用' if mm.hot_reload else '❌ 未启用'}")
        self.console.print("\n[1] 手动重载模型  [0] 返回")

        choice = Prompt.ask("选择操作", choices=["1", "0"], default="0")
        if choice == "1":
            with self.console.status("[bold green]正在重载模型...[/]"):
                mm.reload_model()
            self.console.print("[success]模型重载完成[/]")

    def _view_logs(self):
        """查看最近日志"""
        log_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "logs",
        )
        log_file = os.path.join(log_dir, "abandoned_land.log")

        if not os.path.exists(log_file):
            self.console.print("[warning]日志文件不存在[/]")
            return

        try:
            with open(log_file, "r", encoding="utf-8") as f:
                lines = f.readlines()
            last_lines = lines[-50:] if len(lines) > 50 else lines

            self.console.print(Panel("".join(last_lines), title="最近日志（最后50行）", border_style="green"))
        except Exception as e:
            self.console.print(f"[error]读取日志失败: {e}[/]")

        Prompt.ask("[dim]按回车返回[/]", default="")
