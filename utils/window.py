"""
窗口句柄检测与保护 - 微信小游戏窗口的前置检测与分辨率校验

【窗口保护逻辑详解】：
在截屏前，必须验证微信小游戏窗口的状态：
1. 窗口是否存在 - 如果窗口被关闭，截屏会得到黑屏或桌面，导致模型误判
2. 窗口是否被遮挡 - 被遮挡的窗口截屏会包含其他窗口内容
3. 窗口是否最小化 - 最小化窗口截屏为黑屏
4. 分辨率是否正确 - 分辨率异常会导致坐标偏移，点击错位

如果检测到异常，应暂停截屏并触发告警或自动恢复操作。
"""

import ctypes
import ctypes.wintypes
import logging
from typing import Optional, Tuple

import cv2
import numpy as np
import pyautogui

from .logger import setup_logger

logger = setup_logger("window")

user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32

SW_FORCEMINIMIZE = 11
SW_RESTORE = 9
SW_SHOW = 5
SW_MINIMIZE = 6

GWL_STYLE = -16
WS_VISIBLE = 0x10000000


class WindowDetector:
    """
    微信小游戏窗口检测器

    负责查找窗口句柄、校验窗口状态、恢复异常窗口。
    所有截屏操作前必须先调用 check_window_health() 确保窗口可用。
    """

    def __init__(self, window_title: str = "遗弃之地", expected_resolution: Tuple[int, int] = (1280, 720)):
        self.window_title = window_title
        self.expected_resolution = expected_resolution
        self._hwnd: Optional[int] = None
        self._last_health_check = True

    def find_window(self) -> Optional[int]:
        """
        查找微信小游戏窗口句柄

        使用 EnumWindows 遍历所有窗口，匹配标题关键字。
        返回找到的窗口句柄，未找到返回 None。
        """
        result = []

        @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.wintypes.HWND, ctypes.wintypes.LPARAM)
        def enum_callback(hwnd, lparam):
            if user32.IsWindowVisible(hwnd):
                length = user32.GetWindowTextLengthW(hwnd)
                if length > 0:
                    buf = ctypes.create_unicode_buffer(length + 1)
                    user32.GetWindowTextW(hwnd, buf, length + 1)
                    title = buf.value
                    if self.window_title in title:
                        result.append(hwnd)
            return True

        user32.EnumWindows(enum_callback, 0)

        if result:
            self._hwnd = result[0]
            logger.info(f"找到窗口句柄: {self._hwnd}")
            return self._hwnd

        self._hwnd = None
        logger.warning(f"未找到标题包含 '{self.window_title}' 的窗口")
        return None

    def get_window_rect(self, hwnd: Optional[int] = None) -> Optional[Tuple[int, int, int, int]]:
        """获取窗口位置和大小 (left, top, right, bottom)"""
        hwnd = hwnd or self._hwnd
        if hwnd is None:
            return None

        rect = ctypes.wintypes.RECT()
        if user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return (rect.left, rect.top, rect.right, rect.bottom)
        return None

    def is_window_minimized(self, hwnd: Optional[int] = None) -> bool:
        """检查窗口是否最小化"""
        hwnd = hwnd or self._hwnd
        if hwnd is None:
            return True
        return bool(user32.IsIconic(hwnd))

    def is_window_visible(self, hwnd: Optional[int] = None) -> bool:
        """检查窗口是否可见"""
        hwnd = hwnd or self._hwnd
        if hwnd is None:
            return False
        style = user32.GetWindowLongW(hwnd, GWL_STYLE)
        return bool(style & WS_VISIBLE)

    def check_resolution(self, hwnd: Optional[int] = None) -> bool:
        """
        校验窗口分辨率是否与期望一致

        分辨率异常会导致坐标偏移，使点击操作错位。
        允许 ±10 像素的容差。
        """
        rect = self.get_window_rect(hwnd)
        if rect is None:
            return False

        width = rect[2] - rect[0]
        height = rect[3] - rect[1]
        expected_w, expected_h = self.expected_resolution

        tolerance = 10
        if abs(width - expected_w) > tolerance or abs(height - expected_h) > tolerance:
            logger.warning(
                f"窗口分辨率异常: 实际 {width}x{height}, 期望 {expected_w}x{expected_h}"
            )
            return False

        return True

    def check_window_health(self) -> Tuple[bool, str]:
        """
        【窗口健康检查 - 截屏前必须调用】

        检查项：
        1. 窗口是否存在
        2. 窗口是否可见
        3. 窗口是否最小化
        4. 窗口分辨率是否正确

        Returns:
            (是否健康, 状态描述)
        """
        if self._hwnd is None:
            self.find_window()

        if self._hwnd is None:
            self._last_health_check = False
            return False, "窗口未找到"

        if not user32.IsWindow(self._hwnd):
            self._hwnd = None
            self._last_health_check = False
            return False, "窗口句柄无效（窗口可能已关闭）"

        if self.is_window_minimized():
            self._last_health_check = False
            return False, "窗口已最小化"

        if not self.is_window_visible():
            self._last_health_check = False
            return False, "窗口不可见"

        if not self.check_resolution():
            self._last_health_check = False
            return False, "窗口分辨率异常"

        self._last_health_check = True
        return True, "窗口状态正常"

    def restore_window(self) -> bool:
        """
        尝试恢复窗口到正常状态

        如果窗口最小化，调用 ShowWindow 恢复。
        如果窗口被遮挡，尝试置顶。
        """
        if self._hwnd is None:
            if self.find_window() is None:
                logger.error("无法恢复窗口：窗口不存在")
                return False

        try:
            if self.is_window_minimized():
                user32.ShowWindow(self._hwnd, SW_RESTORE)
                logger.info("已恢复最小化窗口")

            user32.SetForegroundWindow(self._hwnd)
            user32.ShowWindow(self._hwnd, SW_SHOW)
            logger.info("已将窗口置顶显示")
            return True
        except Exception as e:
            logger.error(f"恢复窗口失败: {e}")
            return False

    def capture_window(self) -> Optional[np.ndarray]:
        """
        截取游戏窗口画面

        在截屏前会先执行窗口健康检查，如果窗口异常则返回 None，
        防止截取黑屏或错误画面导致模型误判。
        """
        healthy, status = self.check_window_health()
        if not healthy:
            logger.warning(f"窗口不健康，跳过截屏: {status}")
            return None

        rect = self.get_window_rect()
        if rect is None:
            return None

        left, top, right, bottom = rect
        width = right - left
        height = bottom - top

        if width <= 0 or height <= 0:
            logger.warning(f"窗口尺寸异常: {width}x{height}")
            return None

        try:
            screenshot = pyautogui.screenshot(region=(left, top, width, height))
            frame = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)
            return frame
        except Exception as e:
            logger.error(f"窗口截屏失败: {e}")
            return None
