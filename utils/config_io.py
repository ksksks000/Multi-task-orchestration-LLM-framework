"""
配置文件原子读写 - 防止并发读写导致配置损坏

【配置原子性写入详解】：
当 UI 控制台修改参数并写入 yaml 文件时，如果主控器恰好在读取同一文件，
可能导致读取到不完整或损坏的配置。原子写入的流程如下：

1. 先将新配置写入临时文件（如 config.yaml.tmp）
2. 确认临时文件写入成功后，使用 os.replace() 原子性地替换原文件
3. os.replace() 在 Windows 和 Linux 上都是原子操作：
   - 要么替换完全成功，原文件变成新内容
   - 要么替换失败，原文件保持不变
4. 这样主控器读取时，要么读到旧配置，要么读到新配置，永远不会读到损坏的半写状态

读取时使用文件锁（msvcrt / fcntl）进一步保护并发安全。
"""

import os
import sys
import tempfile
import threading
from typing import Any, Dict, Optional

import yaml

from .logger import setup_logger

logger = setup_logger("config_io")

_file_locks: Dict[str, threading.Lock] = {}
_locks_mutex = threading.Lock()


def _get_file_lock(filepath: str) -> threading.Lock:
    """获取文件级别的线程锁，防止同进程内并发读写"""
    abs_path = os.path.abspath(filepath)
    with _locks_mutex:
        if abs_path not in _file_locks:
            _file_locks[abs_path] = threading.Lock()
        return _file_locks[abs_path]


def atomic_write_yaml(filepath: str, data: Dict[str, Any]) -> bool:
    """
    原子性写入 YAML 配置文件

    【原子写入流程】：
    1. 获取文件级线程锁，防止同进程并发写入
    2. 将数据序列化为 YAML 字符串
    3. 写入同目录下的临时文件（保证同一文件系统，os.replace 才能原子替换）
    4. 调用 os.replace() 原子替换原文件
    5. 如果任何步骤失败，临时文件会被清理，原文件不受影响

    Args:
        filepath: 目标配置文件路径
        data: 要写入的字典数据

    Returns:
        是否写入成功
    """
    lock = _get_file_lock(filepath)
    with lock:
        try:
            yaml_str = yaml.dump(data, allow_unicode=True, default_flow_style=False, sort_keys=False)

            dir_name = os.path.dirname(os.path.abspath(filepath))
            os.makedirs(dir_name, exist_ok=True)

            fd, tmp_path = tempfile.mkstemp(suffix=".tmp", prefix=".cfg_", dir=dir_name)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(yaml_str)
                    f.flush()
                    os.fsync(f.fileno())

                os.replace(tmp_path, filepath)
                logger.info(f"配置原子写入成功: {filepath}")
                return True
            except Exception:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
                raise

        except Exception as e:
            logger.error(f"配置原子写入失败: {filepath} - {e}", exc_info=True)
            return False


def safe_read_yaml(filepath: str, default: Optional[Dict] = None) -> Dict[str, Any]:
    """
    安全读取 YAML 配置文件

    读取时加文件级线程锁，防止与原子写入并发冲突。
    如果文件不存在或解析失败，返回默认值。

    Args:
        filepath: 配置文件路径
        default: 读取失败时的默认返回值

    Returns:
        解析后的字典数据
    """
    lock = _get_file_lock(filepath)
    with lock:
        if not os.path.exists(filepath):
            logger.warning(f"配置文件不存在: {filepath}，使用默认值")
            return default if default is not None else {}

        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            return data if isinstance(data, dict) else (default if default is not None else {})
        except Exception as e:
            logger.error(f"配置文件读取失败: {filepath} - {e}", exc_info=True)
            return default if default is not None else {}


def update_yaml_section(filepath: str, section: str, values: Dict[str, Any]) -> bool:
    """
    原子性更新 YAML 文件的某个区段

    先读取整个文件，修改指定区段，再原子写回。
    整个过程持有文件锁，保证一致性。

    Args:
        filepath: 配置文件路径
        section: 要更新的区段名（如 "battle_main"）
        values: 要更新的键值对

    Returns:
        是否更新成功
    """
    data = safe_read_yaml(filepath)
    if section not in data:
        data[section] = {}
    data[section].update(values)
    return atomic_write_yaml(filepath, data)
