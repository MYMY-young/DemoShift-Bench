import ctypes
import platform
import os

_alt = os.environ.get("SAPIEN_OIDN_DIR")
if platform.system() == "Linux" and _alt:
    import glob as _glob
    for _pat in ("libtbb.so.12", "libOpenImageDenoise_core.so.*", "libOpenImageDenoise.so.2.*"):
        for _f in sorted(_glob.glob(os.path.join(_alt, _pat)))[:1]:
            oidn_dll = ctypes.CDLL(_f, ctypes.RTLD_GLOBAL)
elif platform.system() == "Linux":
    try:
        oidn_dll = ctypes.CDLL(
            os.path.join(
                os.path.dirname(__file__),
                "oidn_library/libOpenImageDenoise_core.so.2.0.1",
            ),
            ctypes.RTLD_LOCAL,
        )

        oidn_dll = ctypes.CDLL(
            os.path.join(
                os.path.dirname(__file__), "oidn_library/libOpenImageDenoise.so.2.0.1"
            ),
            ctypes.RTLD_LOCAL,
        )
    except Exception:
        pass
if platform.system() == "Windows":
    try:
        oidn_dll = ctypes.CDLL(
            os.path.join(
                os.path.dirname(__file__),
                "oidn_library/OpenImageDenoise_core.dll",
            ),
        )

        oidn_dll = ctypes.CDLL(
            os.path.join(
                os.path.dirname(__file__), "oidn_library/OpenImageDenoise.dll"
            ),
        )
    except Exception:
        pass
