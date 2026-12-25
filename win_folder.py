"""Open a folder in Windows Explorer, in front of the other windows."""
import ctypes
import os
import time
from ctypes import wintypes

user32 = ctypes.WinDLL("user32")
_EnumProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
user32.EnumWindows.argtypes = (_EnumProc, wintypes.LPARAM)
user32.IsWindowVisible.argtypes = (wintypes.HWND,)
user32.IsIconic.argtypes = (wintypes.HWND,)
user32.ShowWindow.argtypes = (wintypes.HWND, ctypes.c_int)
user32.GetClassNameW.argtypes = (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
user32.GetWindowTextW.argtypes = (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
user32.SetWindowPos.argtypes = (wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.UINT)

HWND_TOPMOST, HWND_NOTOPMOST = -1, -2
SWP_NOSIZE, SWP_NOMOVE, SWP_SHOWWINDOW = 0x1, 0x2, 0x40
SW_RESTORE = 9


def _explorer_windows():
    """{handle: title} of the open Explorer windows, front to back."""
    found = {}

    def add(hwnd, _):
        name = ctypes.create_unicode_buffer(64)
        user32.GetClassNameW(hwnd, name, 64)
        if name.value == "CabinetWClass" and user32.IsWindowVisible(hwnd):
            title = ctypes.create_unicode_buffer(512)
            user32.GetWindowTextW(hwnd, title, 512)
            found[hwnd] = title.value
        return True

    user32.EnumWindows(_EnumProc(add), 0)
    return found


def _bring_to_front(hwnd):
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, SW_RESTORE)
    # Windows opens a folder behind the active window when a background process like the ComfyUI server asks for it, and does
    # not let that process take the focus. Making the window topmost for a moment is allowed and raises it.
    for after in (HWND_TOPMOST, HWND_NOTOPMOST):
        user32.SetWindowPos(hwnd, after, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW)


def open_folder(path):
    before = _explorer_windows()
    os.startfile(path)
    name = os.path.basename(path)
    for i in range(60):
        time.sleep(0.05)
        now = _explorer_windows()
        new = [h for h in now if h not in before]
        # Explorer may reuse a window that already shows the folder instead of opening a new one.
        match = new or ([h for h, title in now.items() if title == name or title.startswith(name + " ")] if i > 20 else [])
        if match:
            _bring_to_front(match[0])
            return
