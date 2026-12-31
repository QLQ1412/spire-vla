"""Foreground-only Slay the Spire 2 screen and mouse trajectory recorder."""
import ctypes
from ctypes import wintypes
import datetime as dt
import json
import os
from pathlib import Path
import threading
import time

from PIL import ImageGrab

ROOT = Path(__file__).resolve().parents[1] / 'data' / 'sts2-live'
SESSION = ROOT / dt.datetime.now().strftime('%Y%m%d-%H%M%S')
SESSION.mkdir(parents=True, exist_ok=False)
(SESSION / 'frames').mkdir()
u = ctypes.windll.user32
try:
    u.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
except Exception:
    pass
u.GetForegroundWindow.restype = wintypes.HWND
u.GetWindowTextLengthW.argtypes = [wintypes.HWND]
u.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
u.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
u.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
u.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
u.GetAsyncKeyState.argtypes = [ctypes.c_int]
u.GetAsyncKeyState.restype = ctypes.c_short
stop = threading.Event()
start_ns = time.monotonic_ns()

def now():
    return {'monotonic_ns': time.monotonic_ns(), 'wall_time': dt.datetime.now(dt.timezone.utc).isoformat()}

def game_rect():
    hwnd = u.GetForegroundWindow()
    if not hwnd:
        return None
    title = ctypes.create_unicode_buffer(u.GetWindowTextLengthW(hwnd) + 1)
    u.GetWindowTextW(hwnd, title, len(title))
    if title.value != 'Slay the Spire 2':
        return None
    rect, origin = wintypes.RECT(), wintypes.POINT(0, 0)
    if not u.GetClientRect(hwnd, ctypes.byref(rect)) or not u.ClientToScreen(hwnd, ctypes.byref(origin)):
        return None
    w, h = rect.right - rect.left, rect.bottom - rect.top
    return (hwnd, origin.x, origin.y, w, h) if w > 0 and h > 0 else None

def mouse_loop():
    with (SESSION / 'mouse.jsonl').open('w', encoding='utf-8', buffering=1) as f:
        last_active = False
        while not stop.is_set():
            start = time.monotonic()
            rect = game_rect()
            if bool(rect) != last_active:
                f.write(json.dumps({'type': 'focus', 'active': bool(rect), **now()}) + '\n')
                last_active = bool(rect)
            if rect:
                _, left, top, width, height = rect
                p = wintypes.POINT()
                if u.GetCursorPos(ctypes.byref(p)):
                    x, y = p.x - left, p.y - top
                    row = {'type': 'mouse', **now(), 'x': x, 'y': y,
                           'x_norm': x / width, 'y_norm': y / height,
                           'inside': 0 <= x < width and 0 <= y < height,
                           'left': bool(u.GetAsyncKeyState(1) & 0x8000),
                           'right': bool(u.GetAsyncKeyState(2) & 0x8000),
                           'middle': bool(u.GetAsyncKeyState(4) & 0x8000),
                           'client_width': width, 'client_height': height}
                    f.write(json.dumps(row) + '\n')
            stop.wait(max(0, 1/60 - (time.monotonic() - start)))

def frames_loop():
    with (SESSION / 'frames.jsonl').open('w', encoding='utf-8', buffering=1) as f:
        index = 0
        while not stop.is_set():
            start = time.monotonic()
            rect = game_rect()
            if rect:
                hwnd, left, top, width, height = rect
                stamp = now()
                try:
                    image = ImageGrab.grab(bbox=(left, top, left + width, top + height), all_screens=True)
                    if game_rect() == rect:
                        filename = f'frames/{index:08d}.jpg'
                        image.save(SESSION / filename, quality=85, optimize=False)
                        f.write(json.dumps({'type': 'frame', **stamp, 'path': filename, 'width': width, 'height': height}) + '\n')
                        index += 1
                except Exception as exc:
                    f.write(json.dumps({'type': 'error', **stamp, 'message': str(exc)}) + '\n')
            stop.wait(max(0, 0.5 - (time.monotonic() - start)))

metadata = {'schema_version': 1, 'game': 'Slay the Spire 2', 'source': 'live_mixed_unlabeled',
            'started': now(), 'pid': os.getpid(), 'mouse_target_hz': 60, 'frame_target_hz': 2,
            'notes': 'Mouse state is sampled, so very short clicks can be missed. Frames are foreground desktop captures and may include overlays.'}
(SESSION / 'session.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
threads = [threading.Thread(target=mouse_loop), threading.Thread(target=frames_loop)]
for thread in threads:
    thread.start()
try:
    while not (ROOT / 'STOP').exists():
        time.sleep(1)
finally:
    stop.set()
    for thread in threads:
        thread.join()
    (SESSION / 'finished.json').write_text(json.dumps({'finished': now(), 'reason': 'STOP file'}), encoding='utf-8')
