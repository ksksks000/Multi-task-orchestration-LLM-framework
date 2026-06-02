"""
日常任务子任务 - 每日签到、日常副本、日常奖励领取等

继承 BaseTask，实现具体的日常任务逻辑。
"""

from typing import Any, Dict

from tasks.base_task import BaseTask
from utils.logger import setup_logger


class DailyQuestsTask(BaseTask):
    """
    日常任务子任务

    处理日常任务场景中的各种操作：
    - 每日签到
    - 日常副本挑战
    - 日常奖励领取
    - 公会日常
    """

    def __init__(self, humanization: Dict = None, coord_transformer=None):
        super().__init__("daily_quests", humanization, coord_transformer)
        self._completed_quests: list = []

    def execute(self, context: Dict[str, Any]) -> Any:
        """
        执行日常任务操作

        Args:
            context: 包含 inference_result 和 frame

        TODO: 根据实际游戏界面和模型输出实现具体日常逻辑
        """
        inference_result = context.get("inference_result", {})
        action = inference_result.get("action", "unknown")

        if action == "daily_sign_in":
            self._handle_sign_in()
        elif action == "daily_dungeon":
            self._handle_daily_dungeon(inference_result)
        elif action == "claim_reward":
            self._handle_claim_reward(inference_result)
        elif action == "guild_daily":
            self._handle_guild_daily()
        elif action == "navigate_to_daily":
            self._navigate_to_daily()
        else:
            self.random_wait(0.5, 1.5)

        return {"task": "daily_quests", "action": action, "status": "completed"}

    def _handle_sign_in(self):
        """处理每日签到"""
        self.humanized_click(640, 400, use_directinput=True)
        self.random_wait(0.5, 1.0)
        self.humanized_click(640, 550, use_directinput=True)
        self.random_wait(1.0, 2.0)
        self._completed_quests.append("sign_in")

    def _handle_daily_dungeon(self, result: Dict):
        """处理日常副本"""
        dungeon_type = result.get("dungeon_type", "exp")
        dungeon_coords = {
            "exp": (400, 350),
            "gold": (640, 350),
            "material": (880, 350),
        }
        if dungeon_type in dungeon_coords:
            x, y = dungeon_coords[dungeon_type]
            self.humanized_click(x, y, use_directinput=True)
            self.random_wait(0.5, 1.0)

        self.humanized_click(640, 600, use_directinput=True)
        self.random_wait(2.0, 3.0)
        self._completed_quests.append(f"dungeon_{dungeon_type}")

    def _handle_claim_reward(self, result: Dict):
        """处理奖励领取"""
        reward_x = result.get("reward_x", 640)
        reward_y = result.get("reward_y", 500)
        self.humanized_click(reward_x, reward_y, use_directinput=True)
        self.random_wait(0.5, 1.0)
        self._completed_quests.append("claim_reward")

    def _handle_guild_daily(self):
        """处理公会日常"""
        self.humanized_click(200, 50, use_directinput=True)
        self.random_wait(1.0, 2.0)
        self.humanized_click(640, 400, use_directinput=True)
        self.random_wait(0.5, 1.0)
        self._completed_quests.append("guild_daily")

    def _navigate_to_daily(self):
        """导航到日常任务界面"""
        self.humanized_click(100, 50, use_directinput=True)
        self.random_wait(1.0, 2.0)

    @property
    def completed_quests(self) -> list:
        return self._completed_quests.copy()
