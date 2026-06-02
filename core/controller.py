"""
场景主控器 - 负责具体战斗/日常场景的循环控制

核心设计：
1. 【多线程队列解耦】：截屏线程（生产者）与推理/任务执行线程（消费者）通过 Queue 解耦
2. 【截屏背压管理】：当队列积压超过阈值时自动丢弃旧帧，防止 OOM
3. 场景参数化：所有行为参数从 scenes.yaml 读取，支持运行时动态修改
4. 子任务调度：根据模型推理结果选择并执行对应的子任务

【多线程解耦逻辑详解】：
传统单线程方案中，截屏→推理→执行操作是串行的：
  截屏(50ms) → 推理(100ms) → 执行(50ms) → 截屏(50ms) → ...
  总周期: 250ms，帧率仅 4 FPS

多线程解耦方案中，截屏和推理并行执行：
  截屏线程: [截屏] → [截屏] → [截屏] → ...
  推理线程:        [推理+执行] → [推理+执行] → ...
  截屏线程不受推理耗时影响，可以持续以高频率采集画面
  推理线程从队列取最新帧处理，始终处理最新画面

这种解耦的关键是使用线程安全队列（Queue）：
- 截屏线程只管往队列放帧（生产者）
- 推理线程只管从队列取帧（消费者）
- 两者互不阻塞，各自以最优速度运行
"""

import queue
import threading
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from utils.logger import setup_logger
from utils.screenshot import ScreenshotManager
from utils.window import WindowDetector
from utils.config_io import safe_read_yaml, atomic_write_yaml
from core.model_manager import ModelManager

logger = setup_logger("controller")


class SceneController:
    """
    场景主控器

    每个战斗/日常场景对应一个 SceneController 实例。
    它管理截屏线程和推理线程的协作，并根据推理结果调度子任务。
    """

    def __init__(
        self,
        scene_name: str,
        scene_config: Dict[str, Any],
        model_manager: ModelManager,
        window_detector: WindowDetector,
        task_registry: Optional[Dict[str, Callable]] = None,
        backpressure_threshold: int = 10,
        config_path: str = "config/scenes.yaml",
    ):
        self.scene_name = scene_name
        self.scene_config = scene_config
        self.model_manager = model_manager
        self.window_detector = window_detector
        self.task_registry = task_registry or {}
        self.backpressure_threshold = backpressure_threshold
        self.config_path = config_path

        self._frame_queue: queue.Queue = queue.Queue(maxsize=backpressure_threshold * 2)
        self._screenshot_manager = ScreenshotManager(
            frame_queue=self._frame_queue,
            backpressure_threshold=backpressure_threshold,
            save_for_training=scene_config.get("save_for_training", False),
            save_for_debug=scene_config.get("save_for_debug", True),
            auto_clean_enabled=scene_config.get("auto_clean_enabled", False),
            debug_screenshot_limit=scene_config.get("debug_screenshot_limit", 200),
        )

        self._running = False
        self._paused = False
        self._inference_thread: Optional[threading.Thread] = None
        self._loop_count = 0
        self._status = "idle"
        self._lock = threading.Lock()
        self._pause_event = threading.Event()
        self._pause_event.set()

        self._humanization = scene_config.get("humanization", {})
        self._screenshot_interval = scene_config.get("screenshot_interval", 0.5)

    @property
    def status(self) -> str:
        return self._status

    @property
    def loop_count(self) -> int:
        return self._loop_count

    def register_task(self, name: str, task_func: Callable):
        """注册子任务到任务注册表"""
        self.task_registry[name] = task_func

    def start(self, max_loops: int = -1):
        """
        启动场景主控器

        启动截屏线程和推理线程，开始场景循环。
        max_loops=-1 表示无限循环。

        【线程启动顺序】：
        1. 先启动截屏线程（生产者），开始向队列放入帧
        2. 再启动推理线程（消费者），从队列取帧处理
        3. 两个线程并行运行，通过 Queue 传递数据
        """
        with self._lock:
            if self._running:
                logger.warning(f"场景 [{self.scene_name}] 已在运行中")
                return

            self._running = True
            self._paused = False
            self._pause_event.set()
            self._status = "running"

        self._screenshot_manager.start(interval=self._screenshot_interval)

        self._inference_thread = threading.Thread(
            target=self._inference_loop,
            args=(max_loops,),
            daemon=True,
        )
        self._inference_thread.start()
        logger.info(f"场景 [{self.scene_name}] 已启动，最大循环: {max_loops}")

    def stop(self):
        """停止场景主控器"""
        with self._lock:
            self._running = False
            self._pause_event.set()
            self._status = "stopping"

        self._screenshot_manager.stop()

        if self._inference_thread and self._inference_thread.is_alive():
            self._inference_thread.join(timeout=5.0)

        self._status = "stopped"
        logger.info(f"场景 [{self.scene_name}] 已停止")

    def pause(self):
        """暂停场景（截屏和推理都暂停）"""
        self._paused = True
        self._pause_event.clear()
        self._screenshot_manager.stop()
        self._status = "paused"
        logger.info(f"场景 [{self.scene_name}] 已暂停")

    def resume(self):
        """恢复场景"""
        self._paused = False
        self._pause_event.set()
        self._screenshot_manager.start(interval=self._screenshot_interval)
        self._status = "running"
        logger.info(f"场景 [{self.scene_name}] 已恢复")

    def _inference_loop(self, max_loops: int = -1):
        """
        推理主循环 - 消费者线程

        【消费者逻辑】：
        1. 从队列中取出最新帧（如果队列有多帧，先清空旧帧只取最新的）
        2. 执行窗口健康检查（防止处理黑屏/错误画面）
        3. 将帧送入模型推理
        4. 根据推理结果选择并执行子任务
        5. 重复以上步骤

        暂停时通过 Event.wait() 阻塞，不消耗 CPU。
        """
        while self._running:
            self._pause_event.wait()

            if not self._running:
                break

            try:
                frame = self._get_latest_frame()
                if frame is None:
                    time.sleep(0.05)
                    continue

                healthy, status = self.window_detector.check_window_health()
                if not healthy:
                    logger.warning(f"窗口异常: {status}，暂停推理等待恢复")
                    self._handle_window_unhealthy(status)
                    continue

                result = self.model_manager.predict(self._preprocess(frame))
                if result is not None:
                    self._dispatch_task(result, frame)

                self._loop_count += 1
                if max_loops > 0 and self._loop_count >= max_loops:
                    logger.info(f"场景 [{self.scene_name}] 达到最大循环次数: {max_loops}")
                    break

            except Exception as e:
                logger.error(f"推理循环异常: {e}", exc_info=True)
                time.sleep(1.0)

        self._status = "stopped"

    def _get_latest_frame(self) -> Optional[np.ndarray]:
        """
        从队列获取最新帧

        如果队列中积压了多帧，清空旧帧只返回最新的一帧。
        这确保推理始终基于最新画面，而非过时信息。
        """
        latest_frame = None
        try:
            while True:
                latest_frame = self._frame_queue.get_nowait()
        except queue.Empty:
            pass
        return latest_frame

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        """
        预处理帧数据，适配模型输入格式

        TODO: 根据实际模型要求实现预处理逻辑
        - Resize 到模型输入尺寸
        - 归一化像素值
        - 调整通道顺序（HWC → CHW）
        """
        return frame.astype(np.float32)

    def _dispatch_task(self, inference_result: Any, frame: np.ndarray):
        """
        根据推理结果调度子任务

        inference_result 应包含任务标识和参数，
        通过 task_registry 查找并执行对应的任务函数。
        """
        task_name = self._parse_task_name(inference_result)
        if task_name and task_name in self.task_registry:
            task_func = self.task_registry[task_name]
            try:
                task_func(inference_result, frame)
            except Exception as e:
                logger.error(f"子任务 [{task_name}] 执行异常: {e}", exc_info=True)
        else:
            logger.debug(f"未识别的任务或无注册任务: {task_name}")

    def _parse_task_name(self, result: Any) -> Optional[str]:
        """
        从推理结果中解析任务名称

        TODO: 根据实际模型输出格式实现解析逻辑
        """
        if isinstance(result, dict):
            return result.get("task")
        return None

    def _handle_window_unhealthy(self, status: str):
        """
        处理窗口异常

        尝试恢复窗口，如果恢复失败则暂停场景并通知编排器。
        """
        logger.warning(f"窗口异常 [{status}]，尝试恢复...")
        if self.window_detector.restore_window():
            time.sleep(2.0)
            healthy, new_status = self.window_detector.check_window_health()
            if healthy:
                logger.info("窗口恢复成功")
                return

        logger.error("窗口恢复失败，暂停场景")
        self.pause()

    def update_config(self, **kwargs):
        """
        动态更新场景配置（线程安全）

        支持运行时修改截屏频率、保存选项等参数，
        修改后同步写入配置文件（原子写入）。
        """
        if "screenshot_interval" in kwargs:
            self._screenshot_interval = kwargs["screenshot_interval"]
            self._screenshot_manager.update_config(screenshot_interval=kwargs["screenshot_interval"])

        if "save_for_training" in kwargs:
            self._screenshot_manager.update_config(save_for_training=kwargs["save_for_training"])

        if "save_for_debug" in kwargs:
            self._screenshot_manager.update_config(save_for_debug=kwargs["save_for_debug"])

        if "backpressure_threshold" in kwargs:
            self._screenshot_manager.update_config(backpressure_threshold=kwargs["backpressure_threshold"])

        self.scene_config.update(kwargs)

        try:
            from utils.config_io import update_yaml_section
            update_yaml_section(self.config_path, self.scene_name, kwargs)
        except Exception as e:
            logger.error(f"配置持久化失败: {e}")

        logger.info(f"场景 [{self.scene_name}] 配置已更新: {kwargs}")

    def get_status_info(self) -> Dict[str, Any]:
        """获取当前场景状态信息（供控制台显示）"""
        return {
            "scene_name": self.scene_name,
            "status": self._status,
            "loop_count": self._loop_count,
            "queue_size": self._frame_queue.qsize(),
            "screenshot_interval": self._screenshot_interval,
            "model_version": self.model_manager.model_version,
            "humanization": self._humanization,
        }
