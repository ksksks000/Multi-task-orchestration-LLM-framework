"""
子任务抽象基类 - 所有具体操作的统一模板

核心设计：
1. 【标准化子任务模板】：所有子任务必须继承 BaseTask 并实现 execute() 方法
2. 【拟人化操作参数】：封装统一的鼠标点击和滑动方法，包含可配置的随机化参数
   - click_duration_range: 点击持续时间范围（秒），模拟真人按压时长
   - move_speed_range: 鼠标移动速度范围，模拟真人手部移动速度
   - reaction_delay: 反应延迟，模拟真人看到画面后的思考时间
   - click_offset_range: 点击偏移范围，模拟真人点击的不精确性
3. 操作轨迹随机化：每次操作的参数都在配置范围内随机取值，规避平台检测

【拟人化参数详解】：
自动化脚本最容易被检测的特征是操作的"机械性"——每次点击的位置、时长、
移动速度都完全一致。真人操作则具有天然的随机性：
- 点击位置不会每次都精确到像素，会有几像素的偏移
- 点击持续时间有长有短，不会每次都是 0.01 秒
- 鼠标移动速度有快有慢，不会每次都是匀速直线
- 看到画面后需要反应时间，不会瞬间做出操作

通过在每次操作中引入随机扰动，可以大幅降低被检测的风险。
"""

import abc
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyautogui
import pydirectinput

from utils.logger import setup_logger
from utils.coord import CoordTransformer

logger = setup_logger("base_task")

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.01


class BaseTask(abc.ABC):
    """
    子任务抽象基类

    所有具体操作（战斗、日常等）都必须继承此基类，
    并实现 execute() 方法。

    基类提供了拟人化的鼠标操作方法，子任务通过调用这些方法
    执行游戏操作，确保所有操作都经过随机化处理。
    """

    def __init__(
        self,
        task_name: str,
        humanization: Optional[Dict] = None,
        coord_transformer: Optional[CoordTransformer] = None,
    ):
        self.task_name = task_name
        self.humanization = humanization or {}
        self.coord_transformer = coord_transformer or CoordTransformer()

        self.click_duration_range = self.humanization.get(
            "click_duration_range", [0.05, 0.15]
        )
        self.move_speed_range = self.humanization.get(
            "move_speed_range", [0.3, 0.8]
        )
        self.reaction_delay = self.humanization.get(
            "reaction_delay", [0.2, 0.6]
        )
        self.click_offset_range = self.humanization.get(
            "click_offset_range", [-3, 3]
        )

        self._execution_count = 0
        self._last_execution_time: Optional[float] = None

    @abc.abstractmethod
    def execute(self, context: Dict[str, Any]) -> Any:
        """
        执行子任务 - 子类必须实现此方法

        Args:
            context: 任务上下文，包含推理结果、当前帧等信息

        Returns:
            任务执行结果
        """
        pass

    def run(self, context: Dict[str, Any]) -> Any:
        """
        运行任务（带日志和计时）

        所有任务调用都应通过此方法，而非直接调用 execute()。
        """
        start_time = time.perf_counter()
        logger.debug(f"子任务 [{self.task_name}] 开始执行")

        try:
            result = self.execute(context)
            elapsed = time.perf_counter() - start_time
            self._execution_count += 1
            self._last_execution_time = time.time()
            logger.debug(f"子任务 [{self.task_name}] 执行完成，耗时: {elapsed:.3f}s")
            return result
        except Exception as e:
            logger.error(f"子任务 [{self.task_name}] 执行异常: {e}", exc_info=True)
            raise

    def humanized_click(
        self,
        x: int,
        y: int,
        button: str = "left",
        clicks: int = 1,
        use_directinput: bool = False,
    ):
        """
        拟人化点击

        【随机化策略】：
        1. 在目标坐标上添加随机偏移（click_offset_range），模拟真人点击不精确
        2. 点击持续时间在 click_duration_range 范围内随机取值
        3. 点击前添加随机反应延迟（reaction_delay）
        4. 鼠标移动到目标位置时使用随机速度（move_speed_range）

        Args:
            x: 目标 X 坐标（基准分辨率）
            y: 目标 Y 坐标（基准分辨率）
            button: 鼠标按钮 ("left" / "right" / "middle")
            clicks: 点击次数
            use_directinput: 是否使用 pydirectinput（绕过某些游戏的输入拦截）
        """
        actual_x, actual_y = self.coord_transformer.transform(x, y)

        offset_x = random.randint(self.click_offset_range[0], self.click_offset_range[1])
        offset_y = random.randint(self.click_offset_range[0], self.click_offset_range[1])
        actual_x += offset_x
        actual_y += offset_y

        delay = random.uniform(self.reaction_delay[0], self.reaction_delay[1])
        time.sleep(delay)

        move_duration = random.uniform(
            0.1 / self.move_speed_range[1],
            0.1 / self.move_speed_range[0],
        )

        if use_directinput:
            pydirectinput.moveTo(actual_x, actual_y, duration=move_duration)
            click_duration = random.uniform(
                self.click_duration_range[0], self.click_duration_range[1]
            )
            pydirectinput.mouseDown(button=button)
            time.sleep(click_duration)
            pydirectinput.mouseUp(button=button)
        else:
            pyautogui.moveTo(actual_x, actual_y, duration=move_duration)
            click_duration = random.uniform(
                self.click_duration_range[0], self.click_duration_range[1]
            )
            pyautogui.mouseDown(button=button)
            time.sleep(click_duration)
            pyautogui.mouseUp(button=button)

        logger.debug(f"拟人化点击: ({x},{y}) → 实际({actual_x},{actual_y}), 延迟: {delay:.3f}s")

    def humanized_move(
        self,
        start_x: int,
        start_y: int,
        end_x: int,
        end_y: int,
        duration: Optional[float] = None,
        use_directinput: bool = False,
    ):
        """
        拟人化鼠标移动/滑动

        【随机化策略】：
        1. 移动路径添加贝塞尔曲线扰动，模拟真人手部抖动
        2. 移动速度在 move_speed_range 范围内随机取值
        3. 移动前添加随机反应延迟

        Args:
            start_x, start_y: 起始坐标
            end_x, end_y: 终点坐标
            duration: 移动时长（秒），为 None 则自动计算
            use_directinput: 是否使用 pydirectinput
        """
        s_x, s_y = self.coord_transformer.transform(start_x, start_y)
        e_x, e_y = self.coord_transformer.transform(end_x, end_y)

        delay = random.uniform(self.reaction_delay[0], self.reaction_delay[1])
        time.sleep(delay)

        if duration is None:
            distance = ((e_x - s_x) ** 2 + (e_y - s_y) ** 2) ** 0.5
            speed = random.uniform(self.move_speed_range[0], self.move_speed_range[1])
            duration = max(0.1, distance / (speed * 1000))

        steps = max(10, int(duration * 60))
        control_offset_x = random.randint(-30, 30)
        control_offset_y = random.randint(-30, 30)

        points = self._bezier_curve(
            s_x, s_y,
            (s_x + e_x) // 2 + control_offset_x,
            (s_y + e_y) // 2 + control_offset_y,
            e_x, e_y,
            steps,
        )

        step_delay = duration / steps
        for px, py in points:
            if use_directinput:
                pydirectinput.moveTo(int(px), int(py))
            else:
                pyautogui.moveTo(int(px), int(py))
            time.sleep(step_delay)

        logger.debug(f"拟人化移动: ({start_x},{start_y}) → ({end_x},{end_y}), 时长: {duration:.3f}s")

    def humanized_drag(
        self,
        start_x: int,
        start_y: int,
        end_x: int,
        end_y: int,
        button: str = "left",
        use_directinput: bool = False,
    ):
        """
        拟人化拖拽操作

        组合了移动和按住操作，用于滑动列表等场景。
        """
        s_x, s_y = self.coord_transformer.transform(start_x, start_y)
        e_x, e_y = self.coord_transformer.transform(end_x, end_y)

        delay = random.uniform(self.reaction_delay[0], self.reaction_delay[1])
        time.sleep(delay)

        distance = ((e_x - s_x) ** 2 + (e_y - s_y) ** 2) ** 0.5
        speed = random.uniform(self.move_speed_range[0], self.move_speed_range[1])
        duration = max(0.2, distance / (speed * 1000))

        if use_directinput:
            pydirectinput.moveTo(s_x, s_y)
            pydirectinput.mouseDown(button=button)
            pydirectinput.moveTo(e_x, e_y, duration=duration)
            pydirectinput.mouseUp(button=button)
        else:
            pyautogui.moveTo(s_x, s_y)
            pyautogui.mouseDown(button=button)
            pyautogui.moveTo(e_x, e_y, duration=duration)
            pyautogui.mouseUp(button=button)

        logger.debug(f"拟人化拖拽: ({start_x},{start_y}) → ({end_x},{end_y})")

    def humanized_type(
        self,
        text: str,
        interval_range: Tuple[float, float] = (0.05, 0.15),
        use_directinput: bool = False,
    ):
        """
        拟人化键盘输入

        每个字符之间添加随机延迟，模拟真人打字节奏。
        """
        delay = random.uniform(self.reaction_delay[0], self.reaction_delay[1])
        time.sleep(delay)

        for char in text:
            if use_directinput:
                pydirectinput.press(char)
            else:
                pyautogui.press(char)
            char_delay = random.uniform(interval_range[0], interval_range[1])
            time.sleep(char_delay)

    def random_wait(self, min_seconds: float = 0.5, max_seconds: float = 2.0):
        """随机等待，模拟真人思考或休息"""
        wait_time = random.uniform(min_seconds, max_seconds)
        time.sleep(wait_time)

    @staticmethod
    def _bezier_curve(
        sx: float, sy: float,
        cx: float, cy: float,
        ex: float, ey: float,
        steps: int,
    ) -> List[Tuple[float, float]]:
        """
        二次贝塞尔曲线生成

        用于生成拟人化的鼠标移动轨迹，添加随机控制点偏移
        使移动路径呈弧线而非直线，更接近真人操作。
        """
        points = []
        for i in range(steps + 1):
            t = i / steps
            x = (1 - t) ** 2 * sx + 2 * (1 - t) * t * cx + t ** 2 * ex
            y = (1 - t) ** 2 * sy + 2 * (1 - t) * t * cy + t ** 2 * ey
            points.append((x, y))
        return points

    @property
    def execution_count(self) -> int:
        return self._execution_count

    @property
    def last_execution_time(self) -> Optional[float]:
        return self._last_execution_time
