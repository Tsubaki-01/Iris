"""工具包共用的私有路径片段处理。"""

def safe_path_segment(value: str) -> str:
    """编码完整 UTF-8 ID，使大小写不敏感的文件系统也不会合并不同 ID。"""
    return f"id_{value.encode('utf-8').hex()}"
