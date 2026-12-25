"""Keep the historical reference source independent of the installed MLX pair."""
from importlib.metadata import PackageNotFoundError, version

SUPPORTED = ("0.32.5", "0.33.0")


def selected_version():
    # Report readers and CPU-only build tools need no MLX installation.
    try:
        installed = version("mlx")
    except PackageNotFoundError:
        return SUPPORTED[-1]
    return installed if installed in SUPPORTED else SUPPORTED[-1]


MLX = selected_version()


def require_pair():
    if version("mlx") != MLX or version("mlx-metal") != MLX:
        raise ValueError(f"Requires matching MLX and mlx-metal {MLX}")
