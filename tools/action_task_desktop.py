#!/usr/bin/env python3
"""G26 desktop fixture: paint one task scene in a Tk window and answer the clicks it gets.

    python3 tools/action_task_desktop.py SCENE.json

SCENE.json is `coreglass.action_tasks.layout` plus the screen size, written by
`tools/action_task_suite.py`. The window covers the whole X screen, prints nothing, and
keeps no state a reader could ask for: the suite learns what happened only by reading the
screen again. Every button sets the status line to its own result text, so a click on the
wrong label is visible on screen as the wrong result.
"""

import json
import sys
import tkinter as tk
from pathlib import Path

TITLE_FONT = ("DejaVu Sans", -30, "bold")
TEXT_FONT = ("DejaVu Sans", -26)
BUTTON_FONT = ("DejaVu Sans", -26)


def paint(root, scene):
    """Put every item of the scene on the window; returns the status label."""
    items = scene["items"]
    status = next((item for item in items if item["kind"] == "status"), None)
    if status is None:
        raise SystemExit("scene has no status line")
    label = tk.Label(root, text=status["text"], font=TEXT_FONT, bg="#ffffff", fg="#000000",
                     anchor="w")
    label.place(x=status["x"], y=status["y"], width=status["width"], height=status["height"])

    def show(result):
        label.configure(text=f"Status {result}")

    for item in items:
        if item["kind"] == "status":
            continue
        if item["kind"] == "button":
            widget = tk.Button(root, text=item["text"], font=BUTTON_FONT, bg="#ffffff",
                               fg="#000000", activebackground="#ffffff", relief="solid", bd=2,
                               highlightthickness=0,
                               command=lambda result=item["result"]: show(result))
        else:
            widget = tk.Label(root, text=item["text"], font=TITLE_FONT, bg="#ffffff",
                              fg="#000000", anchor="w")
        widget.place(x=item["x"], y=item["y"], width=item["width"], height=item["height"])
    return label


def main(argv):
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    scene = json.loads(Path(argv[1]).read_text())
    root = tk.Tk()
    root.title(scene["title"])
    root.overrideredirect(True)  # no window manager, no decoration between screen and pixels
    root.geometry(f"{scene['width']}x{scene['height']}+0+0")
    root.configure(bg="#ffffff")
    paint(root, scene)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
