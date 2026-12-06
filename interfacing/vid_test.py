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
writer = cv2.VideoWriter(
    output_path,
    fourcc,
    fps,
    (frame_width + note_width, frame_height),
)
if not writer.isOpened():
    video.release()
    raise RuntimeError(f"Could not create output video: {output_path}")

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
        writer.write(side_by_side)

        if cv2.waitKey(max(1, round(1000 / fps))) & 0xFF in (ord("q"), 27):
            break
finally:
    video.release()
    writer.release()
    cv2.destroyAllWindows()