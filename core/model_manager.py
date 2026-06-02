"""
模型单例管理器 - 负责模型的加载、预热、热更新与推理调度

核心设计：
1. 【单例模式】：整个系统只加载一次模型到内存，避免重复加载浪费资源
2. 【模型预热】：初始化时执行虚拟推理，消除首次推理的冷启动延迟
3. 【模型热更新】：使用 watchdog 监听权重目录，检测到更新自动触发重载
4. 线程安全：所有推理操作通过锁保护，防止热更新与推理并发冲突

【模型预热（Warm-up）详解】：
深度学习框架在首次推理时，需要完成计算图构建、内存分配、算子编译等操作，
导致首次推理耗时远高于后续推理（可能慢 10-50 倍）。
如果在实际任务中遇到冷启动，第一帧的判断可能因为超时或结果延迟而误判。
因此，在 ModelManager 初始化时，必须执行若干次虚拟推理，让框架完成所有
预编译和内存分配，确保后续推理的延迟稳定可预测。
"""

import os
import threading
import time
from typing import Any, Dict, Optional

import numpy as np

from utils.logger import setup_logger

logger = setup_logger("model_manager")


class ModelManager:
    """
    模型单例管理器

    使用线程锁保护模型加载/卸载/推理操作，确保热更新时不会与推理并发冲突。
    """

    _instance = None
    _init_flag = False

    def __new__(cls, *args, **kwargs):
        """单例模式：确保全局只有一个 ModelManager 实例"""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        framework: str = "torch",
        weights_path: str = "models/weights/latest.pt",
        device: str = "auto",
        warmup_iterations: int = 3,
        hot_reload: bool = True,
    ):
        if ModelManager._init_flag:
            return
        ModelManager._init_flag = True

        self.framework = framework
        self.weights_path = weights_path
        self.device = self._resolve_device(device)
        self.warmup_iterations = warmup_iterations
        self.hot_reload = hot_reload

        self._model: Optional[Any] = None
        self._lock = threading.RLock()
        self._observer: Optional[Any] = None
        self._model_version = 0
        self._last_load_time: Optional[float] = None

        self._load_model()
        self._warmup()

        if self.hot_reload:
            self._start_hot_reload_watcher()

    def _resolve_device(self, device: str) -> str:
        """自动选择推理设备"""
        if device != "auto":
            return device

        try:
            if self.framework == "torch":
                import torch
                if torch.cuda.is_available():
                    logger.info("检测到 CUDA，使用 GPU 推理")
                    return "cuda"
        except ImportError:
            pass

        logger.info("使用 CPU 推理")
        return "cpu"

    def _load_model(self):
        """
        加载模型权重

        根据 framework 参数选择对应的加载方式。
        加载完成后记录版本号和加载时间。
        """
        with self._lock:
            try:
                if not os.path.exists(self.weights_path):
                    logger.warning(f"权重文件不存在: {self.weights_path}，使用空模型占位")
                    self._model = None
                    return

                if self.framework == "torch":
                    self._load_torch_model()
                elif self.framework == "paddle":
                    self._load_paddle_model()
                else:
                    raise ValueError(f"不支持的模型框架: {self.framework}")

                self._model_version += 1
                self._last_load_time = time.time()
                logger.info(
                    f"模型加载成功: {self.weights_path} "
                    f"(版本: {self._model_version}, 设备: {self.device})"
                )

            except Exception as e:
                logger.error(f"模型加载失败: {e}", exc_info=True)
                self._model = None

    def _load_torch_model(self):
        """加载 PyTorch 模型"""
        import torch

        self._model = torch.load(self.weights_path, map_location=self.device)
        if hasattr(self._model, "eval"):
            self._model.eval()
        logger.info("PyTorch 模型加载完成")

    def _load_paddle_model(self):
        """加载 PaddlePaddle 模型"""
        import paddle

        self._model = paddle.jit.load(self.weights_path)
        logger.info("PaddlePaddle 模型加载完成")

    def _warmup(self):
        """
        【模型预热 - 消除冷启动延迟】

        执行虚拟推理，让深度学习框架完成：
        1. 计算图构建与优化
        2. GPU 内存预分配
        3. CUDA Kernel 编译（如果使用 GPU）
        4. 内存池初始化

        预热完成后，后续推理的延迟将稳定在正常水平，
        避免开局任务因首次推理超时而误判。
        """
        if self._model is None:
            logger.warning("模型未加载，跳过预热")
            return

        logger.info(f"开始模型预热（{self.warmup_iterations} 次虚拟推理）...")
        with self._lock:
            for i in range(self.warmup_iterations):
                try:
                    dummy_input = self._create_dummy_input()
                    start = time.perf_counter()
                    self._raw_inference(dummy_input)
                    elapsed = time.perf_counter() - start
                    logger.info(f"预热第 {i + 1}/{self.warmup_iterations} 次，耗时: {elapsed:.4f}s")
                except Exception as e:
                    logger.warning(f"预热第 {i + 1} 次异常（可能正常）: {e}")

        logger.info("模型预热完成")

    def _create_dummy_input(self) -> np.ndarray:
        """创建虚拟输入数据用于预热"""
        return np.random.randint(0, 255, (1, 3, 640, 640), dtype=np.float32)

    def _raw_inference(self, input_data: np.ndarray) -> Any:
        """执行原始模型推理（不加锁，由调用方负责加锁）"""
        if self._model is None:
            return None

        if self.framework == "torch":
            import torch
            with torch.no_grad():
                tensor_input = torch.from_numpy(input_data).to(self.device)
                return self._model(tensor_input)
        elif self.framework == "paddle":
            import paddle
            tensor_input = paddle.to_tensor(input_data)
            return self._model(tensor_input)

        return None

    def predict(self, input_data: np.ndarray) -> Any:
        """
        线程安全的模型推理接口

        使用 RLock 保护推理过程，确保热更新重载模型时
        不会有线程正在使用旧模型进行推理。

        Args:
            input_data: 输入数据（numpy 数组）

        Returns:
            模型推理结果
        """
        with self._lock:
            if self._model is None:
                logger.warning("模型未加载，无法推理")
                return None
            return self._raw_inference(input_data)

    def _start_hot_reload_watcher(self):
        """
        【模型热更新 - 基于 watchdog 的文件监听】

        监听 models/weights/ 目录，当检测到模型权重文件更新时，
        自动触发模型重载。热更新流程：
        1. watchdog 的 Observer 线程检测到文件变更事件
        2. 触发回调函数，获取 RLock
        3. 卸载旧模型，加载新模型
        4. 执行预热，确保新模型推理延迟正常
        5. 释放锁，后续推理使用新模型

        注意：使用 RLock 而非 Lock，因为预热过程中也需要调用 predict，
        而 predict 也需要获取同一把锁。RLock 允许同一线程重入。
        """
        weights_dir = os.path.dirname(self.weights_path)
        if not os.path.exists(weights_dir):
            os.makedirs(weights_dir, exist_ok=True)
            logger.info(f"已创建权重目录: {weights_dir}")

        try:
            from watchdog.observers import Observer
            from watchdog.events import FileSystemEventHandler

            class ModelWeightsHandler(FileSystemEventHandler):
                def __init__(self, manager: "ModelManager"):
                    self.manager = manager
                    self._last_reload_time = 0
                    self._debounce_seconds = 2.0

                def on_modified(self, event):
                    if event.is_directory:
                        return
                    if not event.src_path.endswith((".pt", ".pth", ".pdparams", ".onnx")):
                        return

                    now = time.time()
                    if now - self._last_reload_time < self._debounce_seconds:
                        return
                    self._last_reload_time = now

                    logger.info(f"检测到模型权重更新: {event.src_path}，触发热重载...")
                    self.manager.reload_model()

                def on_created(self, event):
                    self.on_modified(event)

            handler = ModelWeightsHandler(self)
            self._observer = Observer()
            self._observer.schedule(handler, weights_dir, recursive=False)
            self._observer.daemon = True
            self._observer.start()
            logger.info(f"模型热更新监听已启动: {weights_dir}")

        except ImportError:
            logger.warning("watchdog 未安装，模型热更新功能不可用")
        except Exception as e:
            logger.error(f"启动热更新监听失败: {e}")

    def reload_model(self):
        """
        手动触发模型重载

        卸载旧模型、加载新模型、执行预热。
        整个过程持有 RLock，确保与推理操作互斥。
        """
        logger.info("开始重载模型...")
        with self._lock:
            old_model = self._model
            self._model = None

            if old_model is not None:
                try:
                    if self.framework == "torch":
                        import torch
                        del old_model
                        if self.device == "cuda":
                            torch.cuda.empty_cache()
                    elif self.framework == "paddle":
                        del old_model
                except Exception as e:
                    logger.warning(f"卸载旧模型时异常: {e}")

        self._load_model()
        self._warmup()
        logger.info(f"模型重载完成，当前版本: {self._model_version}")

    def stop_hot_reload(self):
        """停止热更新监听"""
        if self._observer:
            self._observer.stop()
            self._observer.join(timeout=5.0)
            self._observer = None
            logger.info("模型热更新监听已停止")

    @property
    def model_version(self) -> int:
        return self._model_version

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @classmethod
    def reset_singleton(cls):
        """重置单例（仅用于测试）"""
        if cls._instance is not None:
            cls._instance.stop_hot_reload()
        cls._instance = None
        cls._init_flag = False
