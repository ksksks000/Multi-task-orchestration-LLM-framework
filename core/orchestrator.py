"""
顶层编排器 - 全局任务调度、异常兜底与窗口保护

核心设计：
1. 读取 workflow.yaml 编排配置，按顺序调度各场景主控器
2. 【全局异常兜底】：包裹主循环，捕获未预期异常并执行恢复策略
3. 【窗口保护】：在截屏前检测窗口状态，防止黑屏导致模型误判
4. 异常恢复策略：网络断开→重启游戏、闪退→重启游戏、未知界面→回主界面

【全局异常兜底详解】：
编排器的主循环被 try-except 包裹，捕获所有未预期的异常。
对于已知类型的异常（网络断开、闪退等），执行对应的兜底策略；
对于未知异常，记录日志后尝试安全恢复，避免整个系统崩溃。
每次异常恢复都有最大重试次数限制，超过限制则停止当前场景并切换到下一个。
"""

import os
import time
import threading
from typing import Any, Callable, Dict, List, Optional

from utils.logger import setup_logger
from utils.config_io import safe_read_yaml, atomic_write_yaml
from utils.window import WindowDetector
from core.controller import SceneController
from core.model_manager import ModelManager

logger = setup_logger("orchestrator")


class Orchestrator:
    """
    顶层编排器 - 系统的"总指挥"

    职责：
    1. 读取全局编排配置，决定执行哪个场景
    2. 管理场景主控器的生命周期（创建、启动、停止、切换）
    3. 全局异常捕获与恢复
    4. 窗口状态监控与保护
    5. 提供状态查询接口供控制台使用
    """

    def __init__(
        self,
        config_path: str = "config/workflow.yaml",
        scenes_config_path: str = "config/scenes.yaml",
    ):
        self.config_path = config_path
        self.scenes_config_path = scenes_config_path

        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.project_root = project_root

        self._config = safe_read_yaml(os.path.join(project_root, config_path))
        self._scenes_config = safe_read_yaml(os.path.join(project_root, scenes_config_path))

        global_cfg = self._config.get("global", {})
        fallback_cfg = self._config.get("fallback", {})
        model_cfg = self._config.get("model", {})

        self.window_detector = WindowDetector(
            window_title=global_cfg.get("window_title", "遗弃之地"),
            expected_resolution=tuple(global_cfg.get("expected_resolution", [1280, 720])),
        )

        self._model_manager = ModelManager(
            framework=model_cfg.get("framework", "torch"),
            weights_path=os.path.join(project_root, model_cfg.get("weights_path", "models/weights/latest.pt")),
            device=model_cfg.get("device", "auto"),
            warmup_iterations=model_cfg.get("warmup_iterations", 3),
            hot_reload=model_cfg.get("hot_reload", True),
        )

        self._fallback_config = fallback_cfg
        self._max_recovery_retries = global_cfg.get("max_recovery_retries", 3)
        self._recovery_wait = global_cfg.get("recovery_wait_seconds", 5)
        self._backpressure_threshold = global_cfg.get("backpressure_threshold", 10)

        self._controllers: Dict[str, SceneController] = {}
        self._active_controller: Optional[SceneController] = None
        self._workflow: List[Dict] = self._config.get("workflow", [])

        self._running = False
        self._paused = False
        self._main_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._status = "idle"
        self._current_task_name = ""

        self._task_factory: Dict[str, Callable] = {}

    @property
    def status(self) -> str:
        return self._status

    @property
    def current_task(self) -> str:
        return self._current_task_name

    def register_task_factory(self, scene_type: str, factory: Callable):
        """
        注册场景任务工厂

        工厂函数接收 (scene_name, scene_config, model_manager, window_detector, ...)
        返回一个填充好子任务的 SceneController 实例。
        """
        self._task_factory[scene_type] = factory

    def start(self):
        """启动编排器主循环"""
        with self._lock:
            if self._running:
                logger.warning("编排器已在运行中")
                return
            self._running = True
            self._status = "running"

        self._main_thread = threading.Thread(target=self._main_loop, daemon=True)
        self._main_thread.start()
        logger.info("编排器已启动")

    def stop(self):
        """停止编排器及所有场景主控器"""
        with self._lock:
            self._running = False

        if self._active_controller:
            self._active_controller.stop()

        for ctrl in self._controllers.values():
            ctrl.stop()

        self._model_manager.stop_hot_reload()
        self._status = "stopped"
        logger.info("编排器已停止")

    def pause(self):
        """暂停当前场景"""
        self._paused = True
        if self._active_controller:
            self._active_controller.pause()
        self._status = "paused"
        logger.info("编排器已暂停")

    def resume(self):
        """恢复当前场景"""
        self._paused = False
        if self._active_controller:
            self._active_controller.resume()
        self._status = "running"
        logger.info("编排器已恢复")

    def _main_loop(self):
        """
        编排器主循环 - 全局异常兜底入口

        【异常兜底策略】：
        主循环被多层 try-except 包裹：
        1. 外层：捕获所有未预期异常，记录日志后尝试安全恢复
        2. 内层：针对每个场景的循环，捕获场景级异常并执行对应兜底策略

        对于已知异常类型（网络断开、闪退、未知界面），执行 fallback 配置中的策略；
        对于未知异常，尝试恢复窗口并重新开始当前场景。
        """
        while self._running:
            try:
                self._execute_workflow()
            except KeyboardInterrupt:
                logger.info("收到中断信号，停止编排器")
                break
            except Exception as e:
                logger.critical(f"编排器主循环未预期异常: {e}", exc_info=True)
                self._handle_global_exception(e)

        self._status = "stopped"

    def _execute_workflow(self):
        """
        执行工作流编排

        按照 workflow.yaml 中的顺序依次执行各场景。
        每个场景执行完毕后切换到下一个。
        """
        for task_cfg in self._workflow:
            if not self._running:
                break

            if not task_cfg.get("enabled", True):
                logger.info(f"跳过已禁用的任务: {task_cfg.get('name', 'unknown')}")
                continue

            task_name = task_cfg.get("name", "unknown")
            scene_type = task_cfg.get("type", "")
            loop_count = task_cfg.get("loop", 1)

            self._current_task_name = task_name
            logger.info(f"开始执行任务: {task_name} (类型: {scene_type}, 循环: {loop_count})")

            retry_count = 0
            while retry_count < self._max_recovery_retries:
                if not self._running:
                    break

                try:
                    controller = self._get_or_create_controller(scene_type, task_name)
                    if controller is None:
                        logger.error(f"无法创建场景控制器: {scene_type}")
                        break

                    self._active_controller = controller
                    controller.start(max_loops=loop_count)

                    while controller.status == "running" and self._running:
                        time.sleep(0.5)
                        if self._paused:
                            continue

                    controller.stop()
                    logger.info(f"任务 [{task_name}] 执行完毕")
                    break

                except Exception as e:
                    retry_count += 1
                    logger.error(
                        f"任务 [{task_name}] 执行异常 (重试 {retry_count}/{self._max_recovery_retries}): {e}",
                        exc_info=True,
                    )
                    self._handle_scene_exception(e, scene_type)
                    time.sleep(self._recovery_wait)

            if retry_count >= self._max_recovery_retries:
                logger.error(f"任务 [{task_name}] 重试次数耗尽，跳过")

        logger.info("工作流编排执行完毕")

    def _get_or_create_controller(self, scene_type: str, task_name: str) -> Optional[SceneController]:
        """获取或创建场景控制器"""
        if task_name in self._controllers:
            return self._controllers[task_name]

        scene_config = self._scenes_config.get(scene_type, {})
        if not scene_config:
            logger.error(f"未找到场景配置: {scene_type}")
            return None

        controller = SceneController(
            scene_name=task_name,
            scene_config=scene_config,
            model_manager=self._model_manager,
            window_detector=self.window_detector,
            backpressure_threshold=self._backpressure_threshold,
            config_path=self.scenes_config_path,
        )

        if scene_type in self._task_factory:
            factory = self._task_factory[scene_type]
            factory(controller)

        self._controllers[task_name] = controller
        return controller

    def _handle_scene_exception(self, exception: Exception, scene_type: str):
        """
        场景级异常处理

        根据异常类型和 fallback 配置执行对应的兜底操作。
        """
        error_msg = str(exception).lower()

        if any(kw in error_msg for kw in ["网络", "network", "connection", "timeout"]):
            self._execute_fallback("network_disconnect")
        elif any(kw in error_msg for kw in ["闪退", "crash", "崩溃"]):
            self._execute_fallback("game_crash")
        elif any(kw in error_msg for kw in ["未知", "unknown", "unrecognized"]):
            self._execute_fallback("unknown_scene")
        else:
            logger.warning(f"未分类异常，尝试通用恢复: {exception}")
            self._try_general_recovery()

    def _handle_global_exception(self, exception: Exception):
        """
        全局异常处理 - 编排器级别的兜底

        当主循环抛出未预期异常时，尝试安全恢复：
        1. 停止所有场景控制器
        2. 检查并恢复窗口
        3. 等待一段时间后重新开始工作流
        """
        logger.critical("触发全局异常兜底，尝试安全恢复...")

        for ctrl in self._controllers.values():
            try:
                ctrl.stop()
            except Exception:
                pass

        self._try_general_recovery()

        time.sleep(self._recovery_wait * 2)

    def _execute_fallback(self, fallback_type: str):
        """
        执行兜底策略

        根据 fallback 配置执行对应操作：
        - restart_game: 重启小游戏
        - return_to_main: 返回主界面
        """
        cfg = self._fallback_config.get(fallback_type, {})
        action = cfg.get("action", "return_to_main")
        max_retries = cfg.get("max_retries", 3)

        logger.info(f"执行兜底策略 [{fallback_type}]: action={action}, max_retries={max_retries}")

        for attempt in range(max_retries):
            try:
                if action == "restart_game":
                    self._restart_game()
                elif action == "return_to_main":
                    self._return_to_main()

                healthy, status = self.window_detector.check_window_health()
                if healthy:
                    logger.info(f"兜底恢复成功 (第 {attempt + 1} 次尝试)")
                    return
            except Exception as e:
                logger.error(f"兜底恢复失败 (第 {attempt + 1} 次): {e}")

            time.sleep(self._recovery_wait)

        logger.error(f"兜底策略 [{fallback_type}] 恢复失败，已达最大重试次数")

    def _restart_game(self):
        """
        重启微信小游戏

        TODO: 实现具体的重启逻辑
        1. 关闭当前游戏窗口
        2. 重新打开微信
        3. 导航到小游戏
        4. 等待游戏加载完成
        """
        logger.info("执行重启游戏操作...")
        self.window_detector.find_window()

    def _return_to_main(self):
        """
        返回游戏主界面

        TODO: 实现具体的返回主界面逻辑
        1. 按返回键或点击主界面按钮
        2. 确认已回到主界面
        """
        logger.info("执行返回主界面操作...")

    def _try_general_recovery(self):
        """
        通用恢复操作

        1. 尝试恢复窗口
        2. 清空截屏队列
        """
        logger.info("尝试通用恢复...")
        self.window_detector.restore_window()

        if self._active_controller:
            while not self._active_controller._frame_queue.empty():
                try:
                    self._active_controller._frame_queue.get_nowait()
                except Exception:
                    break

    def update_workflow_config(self, workflow: List[Dict]):
        """
        动态更新工作流编排

        使用原子写入更新 workflow.yaml，下次主循环迭代时生效。
        """
        self._config["workflow"] = workflow
        self._workflow = workflow

        config_file = os.path.join(self.project_root, self.config_path)
        atomic_write_yaml(config_file, self._config)
        logger.info("工作流编排配置已更新")

    def get_full_status(self) -> Dict[str, Any]:
        """获取系统完整状态信息（供控制台显示）"""
        controllers_status = {}
        for name, ctrl in self._controllers.items():
            controllers_status[name] = ctrl.get_status_info()

        healthy, window_status = self.window_detector.check_window_health()

        return {
            "orchestrator_status": self._status,
            "current_task": self._current_task_name,
            "window_healthy": healthy,
            "window_status": window_status,
            "model_loaded": self._model_manager.is_loaded,
            "model_version": self._model_manager.model_version,
            "controllers": controllers_status,
            "workflow": self._workflow,
        }
