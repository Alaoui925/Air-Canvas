from collections import deque

import cv2
import numpy as np

from config import (
    CANVAS_BLEND_ALPHA,
    ERASER_COLOR,
    ERASER_THICKNESS,
    PENCIL_COLOR,
    PENCIL_THICKNESS,
    SMOOTHING_WINDOW,
)


class PointSmoother:
    """Moving-average smoother that reduces jitter in tracked points."""

    def __init__(self, window_size: int = SMOOTHING_WINDOW):
        self._window = window_size
        self._buffer: deque = deque(maxlen=window_size)

    def update(self, point):
        """Accept a raw (x, y) point and return the smoothed version.

        Returns None when the buffer has fewer than 2 samples so the
        caller can skip drawing on the very first frame.
        """
        if point is None:
            self._buffer.clear()
            return None
        self._buffer.append(point)
        if len(self._buffer) < 2:
            return None
        avg_x = int(np.mean([p[0] for p in self._buffer]))
        avg_y = int(np.mean([p[1] for p in self._buffer]))
        return avg_x, avg_y

    def reset(self):
        """Clear the history (call when stroke ends or hand is lost)."""
        self._buffer.clear()


class DrawingCanvas:
    """Transparent overlay canvas that stores strokes and blends with the camera feed."""

    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.canvas = np.zeros((height, width, 3), dtype=np.uint8)
        self.tool = "Pencil"
        self._smoother = PointSmoother()
        self._prev_pt = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_tool(self, tool_name: str):
        """Switch active tool, ending any in-progress stroke."""
        if self.tool != tool_name:
            self.end_stroke()
        self.tool = tool_name

    def draw(self, raw_pt):
        """Draw a stroke segment from the previous smoothed point to the new one.

        On the very first point of a stroke a small circle is painted instead
        so the stroke does not have a missing starting dot.
        """
        pt = self._smoother.update(raw_pt)
        if pt is None:
            return

        thickness, color = self._tool_properties()

        if self._prev_pt is None:
            cv2.circle(self.canvas, pt, thickness // 2, color, -1)
        else:
            cv2.line(self.canvas, self._prev_pt, pt, color, thickness, cv2.LINE_AA)

        self._prev_pt = pt

    def end_stroke(self):
        """Finish the current stroke so the next draw starts fresh."""
        self._prev_pt = None
        self._smoother.reset()

    def clear(self):
        """Remove every stroke from the canvas."""
        self.canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)

    def combine_with_frame(self, frame: np.ndarray,
                           alpha: float = CANVAS_BLEND_ALPHA) -> np.ndarray:
        """Blend the drawing overlay over the camera feed using a mask.

        Only pixels that have been drawn on (non-zero) are blended; the
        rest of the frame is left untouched.
        """
        if not np.any(self.canvas):
            return frame

        mask = np.any(self.canvas > 0, axis=2)
        result = frame.copy()
        if np.any(mask):
            fg = frame[mask].astype(np.float32)
            overlay = self.canvas[mask].astype(np.float32)
            result[mask] = np.clip(fg * (1.0 - alpha) + overlay * alpha,
                                   0, 255).astype(np.uint8)
        return result

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _tool_properties(self):
        """Return (thickness, color) appropriate for the current tool."""
        if self.tool == "Eraser":
            return ERASER_THICKNESS, ERASER_COLOR
        return PENCIL_THICKNESS, PENCIL_COLOR
