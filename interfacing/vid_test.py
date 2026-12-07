from converting import detect_notes, render_notes
import cv2

video = cv2.VideoCapture("images/vid2.mp4")
if not video.isOpened():
    raise RuntimeError("Could not open video")

fps = video.get(cv2.CAP_PROP_FPS)
if fps <= 0:
    raise RuntimeError("Could not read the video's frame rate")

output_path = "images/vid2_with_notes.mp4"
frame_width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
note_width = round(frame_height * 128 / 192)

fourcc = cv2.VideoWriter_fourcc(*"mp4v") #type
writer = None
frames_written = 0

try:
    while True:
        ok, frame = video.read()
        if not ok:
            break

        notes = detect_notes(frame)
        note_view = render_notes(notes)
        note_view = cv2.cvtColor(note_view, cv2.COLOR_RGB2BGR)

        note_view = cv2.resize(note_view, (note_width, frame.shape[0]))

        side_by_side = cv2.hconcat([frame, note_view])
        cv2.imshow("video + notes", side_by_side)

        h, w = side_by_side.shape[:2]
        side_by_side = cv2.copyMakeBorder(
            side_by_side, 0, h % 2, 0, w % 2,
            cv2.BORDER_CONSTANT, value=(0, 0, 0),
        )

        if writer is None:
            h, w = side_by_side.shape[:2]
            writer = cv2.VideoWriter(
                output_path, fourcc, fps, (w, h)
            )
            if not writer.isOpened():
                raise RuntimeError(f"Could not create video: {output_path}")

        writer.write(side_by_side)
        frames_written += 1

        if cv2.waitKey(max(1, round(1000 / fps))) & 0xFF in (ord("q"), 27):
            break
finally:
    video.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()