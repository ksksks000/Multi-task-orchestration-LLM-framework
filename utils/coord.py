"""
坐标转换工具 - 处理不同分辨率下的坐标映射

游戏窗口可能在不同分辨率下运行，需要将配置中的标准坐标
转换为当前窗口的实际坐标，确保点击位置准确。
"""

from typing import Tuple


class CoordTransformer:
    """
    坐标转换器

    将基于基准分辨率（如 1280x720）配置的坐标，
    等比例映射到当前实际窗口分辨率。
    """

    def __init__(
        self,
        base_resolution: Tuple[int, int] = (1280, 720),
        current_resolution: Tuple[int, int] = (1280, 720),
    ):
        self.base_width, self.base_height = base_resolution
        self.current_width, self.current_height = current_resolution

    def update_resolution(self, current_resolution: Tuple[int, int]):
        """更新当前窗口分辨率"""
        self.current_width, self.current_height = current_resolution

    def transform(self, x: int, y: int) -> Tuple[int, int]:
        """
        将基准坐标转换为当前分辨率下的坐标

        Args:
            x: 基准分辨率的 X 坐标
            y: 基准分辨率的 Y 坐标

        Returns:
            当前分辨率下的 (x, y) 坐标
        """
        scale_x = self.current_width / self.base_width
        scale_y = self.current_height / self.base_height
        return int(x * scale_x), int(y * scale_y)

    def transform_region(
        self, left: int, top: int, right: int, bottom: int
    ) -> Tuple[int, int, int, int]:
        """
        将基准区域坐标转换为当前分辨率下的区域坐标

        Args:
            left, top, right, bottom: 基准分辨率下的区域坐标

        Returns:
            当前分辨率下的 (left, top, right, bottom)
        """
        return (
            *self.transform(left, top),
            *self.transform(right, bottom),
        )

    def inverse_transform(self, x: int, y: int) -> Tuple[int, int]:
        """
        将当前分辨率坐标转换回基准坐标（用于日志记录等场景）
        """
        scale_x = self.base_width / self.current_width
        scale_y = self.base_height / self.current_height
        return int(x * scale_x), int(y * scale_y)
