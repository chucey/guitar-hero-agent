from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

from mss import MSS # ONLY USE ON X11 ! (xorg-ubuntu session for linux!)
from PIL import Image
from Xlib import X, display

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from environment2 import GuitarHeroEnv
from note2 import Note, NoteTechnique

TARGET_WIDTH = 128
TARGET_HEIGHT = 192
HIT_Y = int(TARGET_HEIGHT * 0.8125)
PIXELS_PER_SECOND = 30.0 * TARGET_HEIGHT / 96.0

DEBUG_DIR = ROOT / "conversion_debug"
DEBUG = False # toggle to turn saving debug images on and off

NOTE_HUE_RANGES = (
    ((39, 84),),       
    ((0, 8), (170, 179)),  
    ((25, 40),),      
    ((85, 135),),     
    ((9, 24),)      
)

SUSTAIN_COLORS = (
    (15, 110, 35),
    (110, 20, 20),
    (120, 105, 15),
    (20, 50, 115),
    (115, 60, 12)
)

def source_corners(image_width: int, image_height: int) -> np.ndarray:
    '''corners for unwarping the note highway'''
  
    points = np.array( # single player array
        [
            [1083, 858],   # top-left
            [1482, 858],   # top-right
            [1762, 1384],  # bottom-right
            [798, 1384]  # bottom-left
        ],
        dtype=np.float32
    )
    
    return points


def destination_corners() -> np.ndarray:
    center_x = TARGET_WIDTH // 2
    top_spacing = TARGET_WIDTH / 11.0
    bottom_spacing = TARGET_WIDTH / 7.0

    return np.array(
        [
            [center_x - 2.5 * top_spacing, 0],
            [center_x + 2.5 * top_spacing, 0],
            [center_x + 2.5 * bottom_spacing, HIT_Y],
            [center_x - 2.5 * bottom_spacing, HIT_Y]
        ],
        dtype=np.float32
    )

def head_center_and_duration( mask: np.ndarray, contour: np.ndarray) -> tuple[float, float]:
    x, y, box_width, box_height = cv2.boundingRect(contour)

    component = np.zeros_like(mask)
    cv2.drawContours(component, [contour], -1, 255, thickness=cv2.FILLED)
    roi = component[y:y + box_height, x:x + box_width] > 0
    row_widths = np.count_nonzero(roi, axis=1)

    if row_widths.size == 0 or row_widths.max() == 0:
        return y + box_height / 2.0, 0.0

    max_width = int(row_widths.max())
    head_rows = np.flatnonzero(row_widths >= max(3, int(max_width * 0.65)))
    occupied_rows = np.flatnonzero(row_widths > 0)

    if head_rows.size == 0 or occupied_rows.size == 0:
        return y + box_height / 2.0, 0.0

    head_top = int(head_rows[0])
    head_bottom = int(head_rows[-1])
    head_center = (head_top + head_bottom) / 2.0
    head_height = head_bottom - head_top + 1

    tail_distance = max(
        head_center - int(occupied_rows[0]),
        int(occupied_rows[-1]) - head_center,
    )

    if box_height <= box_width * 1.4 or tail_distance <= head_height:
        return y + head_center, 0.0

    duration = tail_distance / PIXELS_PER_SECOND
    return y + head_center, duration


def detect_notes(source_bgr: np.ndarray) -> list[dict]:
    ''' detect the notes in a captured frame from clone hero'''

    height, width = source_bgr.shape[:2]
    src = source_corners(width, height)
    dst = destination_corners()
    transform = cv2.getPerspectiveTransform(src, dst)

    source_mask = np.zeros(source_bgr.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(source_mask, src.astype(np.int32), 255)
    boxed_source = cv2.bitwise_and(source_bgr, source_bgr, mask=source_mask)

    warped = cv2.warpPerspective(
        boxed_source,
        transform,
        (TARGET_WIDTH, TARGET_HEIGHT),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0)
    )

    destination_mask = np.zeros((TARGET_HEIGHT, TARGET_WIDTH), dtype=np.uint8)
    cv2.fillConvexPoly(destination_mask, dst.astype(np.int32), 255)
    warped[destination_mask == 0] = 0
    if DEBUG: save_debug("03_warped.png", warped)
    
    hsv = cv2.cvtColor(warped, cv2.COLOR_BGR2HSV)

    if DEBUG: save_debug("04_hsv.png", hsv)
    notes = []

    for fret, hue_ranges in enumerate(NOTE_HUE_RANGES):
        mask = np.zeros((TARGET_HEIGHT, TARGET_WIDTH), dtype=np.uint8)

        for hue_low, hue_high in hue_ranges:
            lower = np.array([hue_low, 80, 70], dtype=np.uint8)
            upper = np.array([hue_high, 255, 255], dtype=np.uint8)
            mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lower, upper))

        name = ("green", "red", "yellow", "blue", "orange")[fret]
        if DEBUG: save_debug(f"mask_{name}_threshold.png", mask)

        gap_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, gap_kernel)
        if DEBUG: save_debug(f"mask_{name}_closed.png", mask)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area = cv2.contourArea(contour)
            x, y, box_width, box_height = cv2.boundingRect(contour)
            if area < 5 or box_width < 3 or box_height < 2:
                continue

            center_y, duration = head_center_and_duration(mask, contour)
            if center_y >= HIT_Y - 3:
                continue

            frets = np.zeros(5, dtype=np.int8)
            frets[fret] = 1

            durations = np.zeros(5, dtype=np.float32)
            durations[fret] = duration

            notes.append(
                {
                    "time": (HIT_Y - center_y) / PIXELS_PER_SECOND,
                    "frets": frets,
                    "durations": durations,
                    "technique": NoteTechnique.STRUM,
                    "is_open": False,
                    "hit": False,
                    "missed": False
                }
            )

    return sorted(notes, key=lambda note: note["time"])


def render_notes(notes: list[dict]) -> np.ndarray:
    ''' actually render the notes using the GH environment'''
    placeholder = Note(
        time=0.0,
        frets=(False, False, False, False, False),
        durations=(0.0, 0.0, 0.0, 0.0, 0.0),
        technique=NoteTechnique.STRUM
    )

    env = GuitarHeroEnv([placeholder], render_mode="rgb_array")
    env.time = 0.0
    env.notes = [
        {**note, "durations": np.zeros(5, dtype=np.float32)}
        for note in notes
    ]
    env.active_sustains = []
    env.current_frets = np.zeros(5, dtype=np.int8)

    frame = env.render()
    if frame is None:
        raise RuntimeError("Environment did not return an RGB frame")

    draw_upward_sustains(frame, notes)
    return frame



def save_debug(name: str, image: np.ndarray) -> None:
    '''saving debug images'''
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    path = DEBUG_DIR / name
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not save debug image: {path}")


def find_window(title):
    ''' for finding x11 display windows'''
    d = display.Display()
    root = d.screen().root
    net_wm_name = d.intern_atom("_NET_WM_NAME")

    def search(parent):
        for win in parent.query_tree().children:
            prop = win.get_full_property(net_wm_name, X.AnyPropertyType)
            name = prop.value.decode(errors="replace") if prop else win.get_wm_name()

            if name and title.lower() in name.lower():
                return win

            found = search(win)
            if found:
                return found
        return None

    window = search(root)
    if window is None:
        raise RuntimeError(f"No window found matching {title!r}")

    geometry = window.get_geometry()
    position = root.translate_coords(window, 0, 0)
    return d, {
        "left": position.x,
        "top": position.y,
        "width": geometry.width,
        "height": geometry.height,
    }


def capture_window(title):
    d, region = find_window(title)
    try:
        with MSS() as sct:
            bgra = np.asarray(sct.grab(region))
        return cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
    finally:
        d.close()

def main() -> None:
    input_path = ROOT / "images" / "single_player.png"
    output_path = ROOT / "converted_test.png"

    source = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
    if source is None:
        raise FileNotFoundError(f"Could not read {input_path}")

    notes = detect_notes(source)
    if not notes:
        raise RuntimeError(
            "No notes detected; check the source corners and HSV ranges."
        )

    frame_rgb = render_notes(notes)
    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(output_path), frame_bgr):
        raise OSError(f"Could not save {output_path}")

    #print(f"Detected {len(notes)} notes; saved {output_path}")

    if DEBUG: save_debug("01_source.png", source)

    outlined = source.copy()
    points = source_corners(source.shape[1], source.shape[0]).astype(np.int32)
    cv2.polylines(outlined, [points], True, (0, 255, 255), 2)
    save_debug("02_source_corners.png", outlined)

    save_debug("05_rendered.png", frame_bgr)

    notes = detect_notes(source) 
    for _ in range(10):           
        frame = render_notes(notes)

    iterations = 100
    start = perf_counter()
    for _ in range(iterations):
        frame = render_notes(notes)
    elapsed = perf_counter() - start

    ms_per_frame = elapsed * 1000 / iterations
    print(f"{ms_per_frame:.2f} ms/frame ({1000 / ms_per_frame:.1f} FPS)")
    print("Frame shape:", frame.shape)

def draw_upward_sustains(frame_rgb: np.ndarray, notes: list[dict]) -> None:
    ''' rendering sustain notes as they look in game, i did not like writing this...'''

    height, width, _ = frame_rgb.shape
    center_x = width // 2
    hit_y = int(height * 0.8125)
    top_spacing = width / 11.0
    bottom_spacing = width / 7.0
    top_lane_width = max(2.0, top_spacing * 0.42)
    bottom_lane_width = max(5.0, bottom_spacing * 0.42)
    pixels_per_second = 30.0 * height / 96.0

    for note in notes:
        note_y = int(hit_y - note["time"] * pixels_per_second)
        if not 0 <= note_y < height:
            continue

        for fret, active in enumerate(note["frets"]):
            duration = float(note["durations"][fret])
            if not active or duration <= 0:
                continue

            tail_start = max(0, int(note_y - duration * pixels_per_second))
            depth = np.clip(note_y / max(1, hit_y), 0.0, 1.0)
            spacing = top_spacing + depth * (bottom_spacing - top_spacing)
            lane_x = int(center_x + (fret - 2) * spacing)
            lane_width = top_lane_width + depth * (
                bottom_lane_width - top_lane_width
            )
            gem_radius = max(2.0, lane_width * 0.42)
            tail_end = min(hit_y, int(note_y - gem_radius))
            half_width = max(1, int(lane_width * 0.28))

            for row in range(tail_start, tail_end + 1):
                row_depth = np.clip(row / max(1, hit_y), 0.0, 1.0)
                row_spacing = top_spacing + row_depth * (
                    bottom_spacing - top_spacing
                )
                x = int(center_x + (fret - 2) * row_spacing)
                row_lane_width = top_lane_width + row_depth * (
                    bottom_lane_width - top_lane_width
                )
                row_half_width = max(1, int(row_lane_width * 0.28))
                left = max(0, x - row_half_width)
                right = min(width, x + row_half_width + 1)
                frame_rgb[row, left:right] = SUSTAIN_COLORS[fret]

if __name__ == "__main__":
    main()