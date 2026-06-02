"""
战斗相关子任务 - 主线战斗、资源副本、挂机刷怪

每个子任务继承 BaseTask，实现具体的战斗逻辑。
通过场景主控器的 task_registry 注册，由推理结果触发执行。
"""

from typing import Any, Dict

from tasks.base_task import BaseTask
from utils.logger import setup_logger


class BattleMainTask(BaseTask):
    """
    主线战斗子任务

    处理主线战斗场景中的各种操作：
    - 进入战斗
    - 选择技能/攻击目标
    - 使用道具
    - 结束战斗结算
    """

    def __init__(self, humanization: Dict = None, coord_transformer=None):
        super().__init__("battle_main", humanization, coord_transformer)

    def execute(self, context: Dict[str, Any]) -> Any:
        """
        执行主线战斗操作

        Args:
            context: 包含 inference_result（推理结果）和 frame（当前帧）

        TODO: 根据实际游戏界面和模型输出实现具体战斗逻辑
        """
        inference_result = context.get("inference_result", {})
        frame = context.get("frame")

        action = inference_result.get("action", "unknown")

        if action == "attack":
            self._handle_attack(inference_result)
        elif action == "use_skill":
            self._handle_use_skill(inference_result)
        elif action == "use_item":
            self._handle_use_item(inference_result)
        elif action == "battle_end":
            self._handle_battle_end(inference_result)
        else:
            self.random_wait(0.3, 1.0)

        return {"task": "battle_main", "action": action, "status": "completed"}

    def _handle_attack(self, result: Dict):
        """处理普通攻击操作"""
        target_x = result.get("target_x", 640)
        target_y = result.get("target_y", 400)
        self.humanized_click(target_x, target_y, use_directinput=True)
        self.random_wait(0.2, 0.5)

    def _handle_use_skill(self, result: Dict):
        """处理技能释放操作"""
        skill_slot = result.get("skill_slot", 1)
        skill_coords = {
            1: (800, 600),
            2: (900, 600),
            3: (1000, 600),
            4: (1100, 600),
        }
        if skill_slot in skill_coords:
            x, y = skill_coords[skill_slot]
            self.humanized_click(x, y, use_directinput=True)
            self.random_wait(0.1, 0.3)

            target_x = result.get("target_x", 640)
            target_y = result.get("target_y", 400)
            self.humanized_click(target_x, target_y, use_directinput=True)

    def _handle_use_item(self, result: Dict):
        """处理使用道具操作"""
        item_slot = result.get("item_slot", 1)
        item_coords = {
            1: (1000, 650),
            2: (1050, 650),
            3: (1100, 650),
        }
        if item_slot in item_coords:
            x, y = item_coords[item_slot]
            self.humanized_click(x, y, use_directinput=True)

    def _handle_battle_end(self, result: Dict):
        """处理战斗结束结算"""
        self.random_wait(1.0, 2.0)
        confirm_x = result.get("confirm_x", 640)
        confirm_y = result.get("confirm_y", 500)
        self.humanized_click(confirm_x, confirm_y, use_directinput=True)
        self.random_wait(0.5, 1.5)


class BattleResourceTask(BaseTask):
    """
    资源副本子任务

    处理资源副本的自动刷取逻辑：
    - 选择副本难度
    - 进入副本
    - 自动战斗
    - 领取奖励
    """

    def __init__(self, humanization: Dict = None, coord_transformer=None):
        super().__init__("battle_resource", humanization, coord_transformer)

    def execute(self, context: Dict[str, Any]) -> Any:
        inference_result = context.get("inference_result", {})
        action = inference_result.get("action", "unknown")

        if action == "select_difficulty":
            difficulty = inference_result.get("difficulty", "normal")
            self._select_difficulty(difficulty)
        elif action == "enter_dungeon":
            self._enter_dungeon()
        elif action == "auto_battle":
            self._auto_battle()
        elif action == "claim_reward":
            self._claim_reward()
        else:
            self.random_wait(0.5, 1.5)

        return {"task": "battle_resource", "action": action, "status": "completed"}

    def _select_difficulty(self, difficulty: str):
        difficulty_coords = {
            "easy": (400, 400),
            "normal": (640, 400),
            "hard": (880, 400),
        }
        if difficulty in difficulty_coords:
            x, y = difficulty_coords[difficulty]
            self.humanized_click(x, y, use_directinput=True)
            self.random_wait(0.5, 1.0)

    def _enter_dungeon(self):
        self.humanized_click(640, 600, use_directinput=True)
        self.random_wait(1.0, 2.0)

    def _auto_battle(self):
        self.humanized_click(1200, 50, use_directinput=True)
        self.random_wait(0.5, 1.0)

    def _claim_reward(self):
        self.humanized_click(640, 500, use_directinput=True)
        self.random_wait(1.0, 2.0)


class IdleFarmTask(BaseTask):
    """
    挂机刷怪子任务

    处理自动挂机刷怪逻辑：
    - 定期检查角色状态
    - 自动回血/回蓝
    - 拾取掉落物
    - 处理异常状态（被围攻、血量低等）
    """

    def __init__(self, humanization: Dict = None, coord_transformer=None):
        super().__init__("idle_farm", humanization, coord_transformer)
        self._last_heal_time = 0
        self._last_pickup_time = 0

    def execute(self, context: Dict[str, Any]) -> Any:
        inference_result = context.get("inference_result", {})
        action = inference_result.get("action", "unknown")

        if action == "low_hp":
            self._heal_up()
        elif action == "item_drop":
            self._pick_up_item(inference_result)
        elif action == "surrounded":
            self._handle_surrounded()
        elif action == "idle":
            self.random_wait(1.0, 3.0)
        else:
            self.random_wait(0.5, 1.5)

        return {"task": "idle_farm", "action": action, "status": "completed"}

    def _heal_up(self):
        self.humanized_click(1000, 650, use_directinput=True)
        self.random_wait(0.3, 0.8)
        self._last_heal_time = __import__("time").time()

    def _pick_up_item(self, result: Dict):
        item_x = result.get("item_x", 640)
        item_y = result.get("item_y", 400)
        self.humanized_click(item_x, item_y, use_directinput=True)
        self.random_wait(0.2, 0.5)

    def _handle_surrounded(self):
        self.humanized_click(900, 600, use_directinput=True)
        self.random_wait(0.5, 1.0)
