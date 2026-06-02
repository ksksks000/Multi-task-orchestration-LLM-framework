"""
截图管理器 - 负责屏幕截图的采集、分类存储与生命周期管理

核心设计：
1. 使用线程安全队列（Queue）实现截屏线程与推理线程的解耦
2. 实现【背压机制（Backpressure）】：当队列积压超过阈值时，自动丢弃旧帧，只保留最新画面
   - 避免内存溢出（OOM）：截屏是高频操作，如果模型推理速度跟不上截屏速度，
     队列会无限增长导致内存耗尽。背压机制通过丢弃旧帧来限制队列长度。
   - 保证实时性：丢弃旧帧意味着推理线程拿到的始终是最新画面，不会处理过时信息。
3. 截屏分类存储：raw（训练集）/ debug（调试排查）
4. 支持一键全局清理功能
"""

import os
import time
import threading
import queue
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pyautogui

from .logger import setup_logger

logger = setup_logger("screenshot")


class ScreenshotManager:
    """
    截屏管理器 - 生产者端

    【背压机制详解】：
    - 截屏线程（生产者）以固定频率采集屏幕画面，将帧放入 Queue
    - 推理线程（消费者）从 Queue 取出帧进行模型推理
    - 当消费者处理速度 < 生产者采集速度时，队列会积压
    - 背压策略：在 put() 之前检查队列长度，如果超过阈值，
      则连续 get() 丢弃旧帧，直到队列长度回到安全范围
    - 这样既防止了 OOM，又确保消费者始终处理最新帧
    """

    def __init__(
        self,
        frame_queue: queue.Queue,
        backpressure_threshold: int = 10,
        save_for_training: bool = False,
        save_for_debug: bool = True,
        auto_clean_enabled: bool = False,
        debug_screenshot_limit: int = 200,
        project_root: Optional[str] = None,
    ):
        self.frame_queue = frame_queue
        self.backpressure_threshold = backpressure_threshold
        self.save_for_training = save_for_training
        self.save_for_debug = save_for_debug
        self.auto_clean_enabled = auto_clean_enabled
        self.debug_screenshot_limit = debug_screenshot_limit

        if project_root is None:
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.project_root = project_root

        self.raw_dir = os.path.join(project_root, "models", "dataset", "raw")
        self.debug_dir = os.path.join(project_root, "logs", "screenshots", "debug")

        os.makedirs(self.raw_dir, exist_ok=True)
        os.makedirs(self.debug_dir, exist_ok=True)

        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._screenshot_interval = 0.5
        self._frame_count = 0
        self._lock = threading.Lock()

    @property
    def screenshot_interval(self) -> float:
        return self._screenshot_interval

    @screenshot_interval.setter
    def screenshot_interval(self, value: float):
        with self._lock:
            self._screenshot_interval = max(0.05, value)

    def start(self, interval: float = 0.5):
        """启动截屏线程"""
        self.screenshot_interval = interval
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        logger.info(f"截屏线程已启动，间隔: {interval}s，背压阈值: {self.backpressure_threshold}")

    def stop(self):
        """停止截屏线程"""
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        logger.info("截屏线程已停止")

    def _capture_loop(self):
        """
        截屏主循环 - 生产者线程

        【多线程解耦逻辑】：
        截屏线程只负责采集画面并放入队列，不关心后续如何处理。
        推理线程从队列取帧处理。两者通过 Queue 解耦，互不阻塞。
        """
        while self._running:
            try:
                frame = self._capture_screen()
                if frame is None:
                    time.sleep(0.1)
                    continue

                self._apply_backpressure()

                try:
                    self.frame_queue.put_nowait(frame)
                except queue.Full:
                    self._drop_oldest_frame()
                    try:
                        self.frame_queue.put_nowait(frame)
                    except queue.Full:
                        pass

                self._save_if_needed(frame)

                with self._lock:
                    interval = self._screenshot_interval
                time.sleep(interval)

            except Exception as e:
                logger.error(f"截屏异常: {e}", exc_info=True)
                time.sleep(0.5)

    def _capture_screen(self) -> Optional[np.ndarray]:
        """采集屏幕画面，返回 BGR 格式的 numpy 数组"""
        try:
            screenshot = pyautogui.screenshot()
            frame = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)
            self._frame_count += 1
            return frame
        except Exception as e:
            logger.warning(f"截屏采集失败: {e}")
            return None

    def _apply_backpressure(self):
        """
        【背压机制核心实现】

        当队列积压超过阈值时，丢弃旧帧只保留最新画面。
        具体做法：循环 get() 直到队列长度降到安全范围。
        这确保了：
        1. 内存不会因队列无限增长而溢出
        2. 推理线程始终处理最新的游戏画面，而非过时帧
        """
        current_size = self.frame_queue.qsize()
        if current_size >= self.backpressure_threshold:
            dropped = 0
            while self.frame_queue.qsize() > self.backpressure_threshold // 2:
                try:
                    self.frame_queue.get_nowait()
                    dropped += 1
                except queue.Empty:
                    break
            if dropped > 0:
                logger.debug(f"背压机制触发：丢弃了 {dropped} 帧旧画面，当前队列: {self.frame_queue.qsize()}")

    def _drop_oldest_frame(self):
        """丢弃最旧的一帧"""
        try:
            self.frame_queue.get_nowait()
        except queue.Empty:
            pass

    def _save_if_needed(self, frame: np.ndarray):
        """根据配置保存截图到对应目录"""
        timestamp = time.strftime("%Y%m%d_%H%M%S_%f")

        if self.save_for_training:
            raw_path = os.path.join(self.raw_dir, f"raw_{timestamp}.png")
            cv2.imwrite(raw_path, frame)

        if self.save_for_debug:
            if self.auto_clean_enabled:
                self._cleanup_debug_dir()
            debug_path = os.path.join(self.debug_dir, f"debug_{timestamp}.png")
            cv2.imwrite(debug_path, frame)

    def _cleanup_debug_dir(self):
        """清理调试截图目录，只保留最新的 debug_screenshot_limit 张"""
        try:
            files = sorted(
                Path(self.debug_dir).glob("debug_*.png"),
                key=lambda f: f.stat().st_mtime,
            )
            if len(files) > self.debug_screenshot_limit:
                for old_file in files[: len(files) - self.debug_screenshot_limit]:
                    old_file.unlink()
        except Exception as e:
            logger.warning(f"清理调试截图失败: {e}")

    def global_cleanup(self):
        """
        一键全局清理 - 清空所有截图目录

        包括训练集原始数据和调试截图，释放磁盘空间。
        谨慎使用，清理后不可恢复。
        """
        for dir_path in [self.raw_dir, self.debug_dir]:
            try:
                for f in Path(dir_path).glob("*.png"):
                    f.unlink()
                logger.info(f"已清理目录: {dir_path}")
            except Exception as e:
                logger.error(f"清理目录失败 {dir_path}: {e}")

    def update_config(self, **kwargs):
        """动态更新截屏配置（线程安全）"""
        if "screenshot_interval" in kwargs:
            self.screenshot_interval = kwargs["screenshot_interval"]
        if "save_for_training" in kwargs:
            self.save_for_training = kwargs["save_for_training"]
        if "save_for_debug" in kwargs:
            self.save_for_debug = kwargs["save_for_debug"]
        if "auto_clean_enabled" in kwargs:
            self.auto_clean_enabled = kwargs["auto_clean_enabled"]
        if "backpressure_threshold" in kwargs:
            self.backpressure_threshold = kwargs["backpressure_threshold"]
        logger.info(f"截屏配置已更新: {kwargs}")
