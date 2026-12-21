#!/usr/bin/env python3
"""RAGBox 启动器：不依赖 cwd / PYTHONPATH，供 Skill 从任意工作区调用。

用法：
    python -X utf8 C:/path/to/RAGBox/bin/ragbox.py locate "..." --json
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ragbox.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
