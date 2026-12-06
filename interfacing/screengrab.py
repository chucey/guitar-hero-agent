import numpy as np
import cv2
from mss import MSS
from PIL import Image
from Xlib import X, display

'''messing around and figuring out how to use MSS and Xlib'''

two_player = {'top': 100, 'left': 0, 'width': 800, 'height': 800}
four_player = {'top': 100, 'left': 0, 'width': 400, 'height': 300}

sct = MSS()

from Xlib import X, display

def find_window(title):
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
        "height": geometry.height
    }

d, capture_region = find_window("clone hero")

sct = MSS()

while True:
    # cont. with existing handling
    frame = sct.grab(capture_region)
    cv2.imshow("screen", np.array(frame))

    if (cv2.waitKey(1) & 0xFF) == ord('q'):
        cv2.destroyAllWindows()
        break
