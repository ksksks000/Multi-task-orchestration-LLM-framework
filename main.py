"""
《遗弃之地》自动化工作流 - 程序入口

启动交互式控制台与自动化主线程。

启动流程：
1. 初始化日志系统
2. 创建顶层编排器（自动加载配置、初始化模型、预热）
3. 注册场景任务工厂
4. 启动交互式控制台
5. 用户通过控制台控制自动化流程
"""

import os
import sys

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

os.environ.setdefault("PYTHONIOENCODING", "utf-8")

from core.orchestrator import Orchestrator
from core.controller import SceneController
from tasks.battle_tasks import BattleMainTask, BattleResourceTask, IdleFarmTask
from tasks.daily_tasks import DailyQuestsTask
from ui.dashboard import Dashboard
from utils.logger import setup_logger

logger = setup_logger("main")


def setup_battle_main(controller: SceneController):
    """为主线战斗场景注册子任务"""
    scene_config = controller.scene_config
    humanization = scene_config.get("humanization", {})

    battle_task = BattleMainTask(humanization=humanization)

    controller.register_task("attack", lambda result, frame: battle_task.run({
        "inference_result": result,
        "frame": frame,
    }))
    controller.register_task("use_skill", lambda result, frame: battle_task.run({
        "inference_result": result,
        "frame": frame,
    }))
    controller.register_task("use_item", lambda result, frame: battle_task.run({
        "inference_result": result,
        "frame": frame,
    }))
    controller.register_task("battle_end", lambda result, frame: battle_task.run({
        "inference_result": result,
        "frame": frame,
    }))


def setup_battle_resource(controller: SceneController):
    """为资源副本场景注册子任务"""
    scene_config = controller.scene_config
    humanization = scene_config.get("humanization", {})

    resource_task = BattleResourceTask(humanization=humanization)

    controller.register_task("select_difficulty", lambda result, frame: resource_task.run({
        "inference_result": result,
        "frame": frame,
    }))
    controller.register_task("enter_dungeon", lambda result, frame: resource_task.run({
        "inference_result": result,
        "frame": frame,
    }))
    controller.register_task("auto_battle", lambda result, frame: resource_task.run({
        "inference_result": result,
        "frame": frame,
    }))
    controller.register_task("claim_reward", lambda result, frame: resource_task.run({
        "inference_result": result,
        "frame": frame,
    }))


def setup_idle_farm(controller: SceneController):
    """为挂机刷怪场景注册子任务"""
    scene_config = controller.scene_config
    humanization = scene_config.get("humanization", {})

    farm_task = IdleFarmTask(humanization=humanization)

    controller.register_task("low_hp", lambda result, frame: farm_task.run({
        "inference_result": result,
        "frame": frame,
    }))
    controller.register_task("item_drop", lambda result, frame: farm_task.run({
        "inference_result": result,
        "frame": frame,
    }))
    controller.register_task("surrounded", lambda result, frame: farm_task.run({
        "inference_result": result,
        "frame": frame,
    }))
    controller.register_task("idle", lambda result, frame: farm_task.run({
        "inference_result": result,
        "frame": frame,
    }))


def setup_daily_quests(controller: SceneController):
    """为日常任务场景注册子任务"""
    scene_config = controller.scene_config
    humanization = scene_config.get("humanization", {})

    daily_task = DailyQuestsTask(humanization=humanization)

    controller.register_task("daily_sign_in", lambda result, frame: daily_task.run({
        "inference_result": result,
        "frame": frame,
    }))
    controller.register_task("daily_dungeon", lambda result, frame: daily_task.run({
        "inference_result": result,
        "frame": frame,
    }))
    controller.register_task("claim_reward", lambda result, frame: daily_task.run({
        "inference_result": result,
        "frame": frame,
    }))
    controller.register_task("guild_daily", lambda result, frame: daily_task.run({
        "inference_result": result,
        "frame": frame,
    }))
    controller.register_task("navigate_to_daily", lambda result, frame: daily_task.run({
        "inference_result": result,
        "frame": frame,
    }))


def main():
    logger.info("=" * 60)
    logger.info("《遗弃之地》自动化工作流系统启动")
    logger.info("=" * 60)

    orchestrator = Orchestrator()

    orchestrator.register_task_factory("battle_main", setup_battle_main)
    orchestrator.register_task_factory("battle_resource", setup_battle_resource)
    orchestrator.register_task_factory("idle_farm", setup_idle_farm)
    orchestrator.register_task_factory("daily_quests", setup_daily_quests)

    dashboard = Dashboard(orchestrator=orchestrator)
    dashboard.run()

    orchestrator.stop()
    logger.info("系统已安全退出")


if __name__ == "__main__":
    main()
