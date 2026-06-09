from __future__ import annotations

import site
from pathlib import Path


_PACKAGE_ROOT = Path(__file__).resolve().parent
_VENDOR_PEFT = _PACKAGE_ROOT.parent / "vendor_peft"
if _VENDOR_PEFT.exists():
    site.addsitedir(str(_VENDOR_PEFT))

