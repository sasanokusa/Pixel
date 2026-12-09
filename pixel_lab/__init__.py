import os
import sys

# Optional workaround for host environments where `kernels` has broken package metadata.
# Opt-in via PIXEL_MASK_KERNELS=1, or auto-fallback only if `kernels` is installed yet fails to import.
if os.environ.get("PIXEL_MASK_KERNELS") == "1":
    sys.modules["kernels"] = None  # type: ignore[assignment]
elif "kernels" not in sys.modules:
    import importlib.util as _iu
    if _iu.find_spec("kernels") is not None:
        try:
            import kernels as _k  # noqa: F401
        except Exception:
            sys.modules["kernels"] = None  # type: ignore[assignment]
