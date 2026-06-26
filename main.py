import cv2

from config import (
    CAMERA_ID,
    ERASER_CIRCLE_COLOR,
    ERASER_CIRCLE_RADIUS,
    FINGERTIP_CIRCLE_THICKNESS,
    FONT,
    FONT_COLOR,
    FONT_SCALE,
    FONT_THICKNESS,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    HELP_FONT_SCALE,
    HELP_TEXT,
    HELP_TEXT_POS,
    INDEX_FINGER_TIP,
    KEY_CLEAR,
    KEY_QUIT,
    PENCIL_CIRCLE_COLOR,
    PENCIL_CIRCLE_RADIUS,
    TOOL_TEXT_POS,
)
from drawing import DrawingCanvas
from hand_tracker import HandTracker


def main():
    cap = cv2.VideoCapture(CAMERA_ID)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame from webcam.")
        cap.release()
        return

    height, width = frame.shape[:2]
    tracker = HandTracker()
    canvas = DrawingCanvas(width, height)
    hand_present = False

    print("AirCanvas started.  Press Q to quit, C to clear canvas.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Mirror so the user sees a natural left-right motion
        frame = cv2.flip(frame, 1)
        frame = tracker.find_hands(frame)
        landmarks = tracker.get_landmarks()

        if landmarks:
            hand_present = True
            fingers = tracker.get_fingers_up(landmarks)
            index_up = fingers[1] == 1
            middle_up = fingers[2] == 1

            tip_x, tip_y = tracker.get_fingertip(
                landmarks, INDEX_FINGER_TIP, width, height
            )

            if index_up and not middle_up:
                canvas.set_tool("Pencil")
                canvas.draw((tip_x, tip_y))
                cv2.circle(frame, (tip_x, tip_y),
                           PENCIL_CIRCLE_RADIUS, PENCIL_CIRCLE_COLOR,
                           FINGERTIP_CIRCLE_THICKNESS)
            elif index_up and middle_up:
                canvas.set_tool("Eraser")
                canvas.draw((tip_x, tip_y))
                cv2.circle(frame, (tip_x, tip_y),
                           ERASER_CIRCLE_RADIUS, ERASER_CIRCLE_COLOR,
                           FINGERTIP_CIRCLE_THICKNESS)
            else:
                canvas.end_stroke()
        else:
            if hand_present:
                canvas.end_stroke()
                hand_present = False

        # Composite and display
        frame = canvas.combine_with_frame(frame)
        _draw_ui(frame, canvas.tool)

        cv2.imshow("AirCanvas", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == KEY_QUIT:
            break
        if key == KEY_CLEAR:
            canvas.clear()
            print("Canvas cleared.")

    cap.release()
    cv2.destroyAllWindows()


def _draw_ui(frame, tool_name: str):
    """Render tool name and help text onto the frame."""
    cv2.putText(frame, f"Tool: {tool_name}", TOOL_TEXT_POS,
                FONT, FONT_SCALE, FONT_COLOR, FONT_THICKNESS, cv2.LINE_AA)
    cv2.putText(frame, HELP_TEXT, HELP_TEXT_POS,
                FONT, HELP_FONT_SCALE, FONT_COLOR, 1, cv2.LINE_AA)


if __name__ == "__main__":
    main()
