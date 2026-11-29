"""配置与 .env 装载。零依赖（手写解析，不引 python-dotenv）。"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# 🆕 2026-11-26（可移植预注册 P3）：数据目录可迁移。
# 缺省仍是仓库根 —— 本机现有索引/轨迹**逐字节不变**；装成包或多套沙箱时设它即可。
HOME = Path(os.environ.get("RAGBOX_HOME") or ROOT)
DATA = HOME / "data"
TRACE_DIR = DATA / "traces"
INDEX_DIR = DATA / "index"
# 🆕 v1.1：后置判读的旁路记录。**不进 trace** —— trace 是「那一次运行」的记录，
#    事后谁看过它、模型排了个什么序，是另一时刻的另一件事。
JUDGE_DIR = DATA / "judges"

# 🔴 判读默认模型：**唯一一处定义**（为什么与挑选不同模型，见 `pipeline.py` 的长注释）。
#    放在 config 是为了让 `actions.py`（纯函数层）拼 argv 时不必 import pipeline ——
#    `tests/test_actions.py` 的 W9t 明确禁止 actions 依赖 providers/pipeline。
JUDGE_GEN_DEFAULT = "deepseek:deepseek-flash"


def _parse_env_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


# .env 的值【覆盖】进程环境变量。故意的：
# 系统里那个 DASHSCOPE_API_KEY 是失效的旧 key，必须让 .env 里钉住的生效。
_ENV: dict[str, str] = {**os.environ, **_parse_env_file(ROOT / ".env")}


def env(key: str, default: str | None = None) -> str | None:
    return _ENV.get(key, default)


def require_env(key: str) -> str:
    v = _ENV.get(key)
    if not v:
        raise RuntimeError(
            f"缺少环境变量 {key}。请在 {ROOT / '.env'} 里填上（参考 .env.example）。"
        )
    return v


def ensure_dirs() -> None:
    for d in (DATA, TRACE_DIR, INDEX_DIR, JUDGE_DIR):
        d.mkdir(parents=True, exist_ok=True)
