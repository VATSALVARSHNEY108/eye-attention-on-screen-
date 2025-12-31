import cv2
import mediapipe as mp
import numpy as np
import utils

# Eye landmark indices (MediaPipe Face Mesh)
LEFT_EYE = [
    362, 382, 381, 380, 374, 373, 390, 249,
    263, 466, 388, 387, 386, 385, 384, 398
]

RIGHT_EYE = [
    33, 7, 163, 144, 145, 153, 154, 155,
    133, 173, 157, 158, 159, 160, 161, 246
]

mp_face_mesh = mp.solutions.face_mesh

# Use webcam (change to "eye.mp4" only if the file exists)
cap = cv2.VideoCapture(0)


def landmark_detect(img, res):
    h, w = img.shape[:2]
    landmarks = res.multi_face_landmarks[0].landmark
    return [(int(p.x * w), int(p.y * h)) for p in landmarks]


def eyes_extractor(img, right_eye, left_eye):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = np.zeros(gray.shape, dtype=np.uint8)

    cv2.fillPoly(mask, [np.array(right_eye, np.int32)], 255)
    cv2.fillPoly(mask, [np.array(left_eye, np.int32)], 255)

    eyes = cv2.bitwise_and(gray, gray, mask=mask)
    eyes[mask == 0] = 155

    rx = [p[0] for p in right_eye]
    ry = [p[1] for p in right_eye]
    lx = [p[0] for p in left_eye]
    ly = [p[1] for p in left_eye]

    crop_right = eyes[min(ry):max(ry), min(rx):max(rx)]
    crop_left = eyes[min(ly):max(ly), min(lx):max(lx)]

    return crop_right, crop_left


def pixel_counter(r, c, l):
    values = [np.sum(r == 0), np.sum(c == 0), np.sum(l == 0)]
    idx = values.index(max(values))

    if idx == 0:
        return "RIGHT", [utils.BLACK, utils.RED]
    elif idx == 2:
        return "LEFT", [utils.BLACK, utils.RED]
    else:
        return "CENTER", [utils.BLACK, utils.GREEN]


def pos_estimation(cropped_eye):
    if cropped_eye.size == 0:
        return "UNKNOWN", [utils.BLACK, utils.GRAY]

    h, w = cropped_eye.shape
    blur = cv2.GaussianBlur(cropped_eye, (9, 9), 0)
    blur = cv2.medianBlur(blur, 3)

    thresh = cv2.adaptiveThreshold(
        blur, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 33, 0
    )

    if np.sum(thresh == 0) > 0.8 * h * w:
        return "CLOSED", [utils.RED, utils.BLACK]

    third = w // 3
    right = thresh[:, :third]
    center = thresh[:, third:2 * third]
    left = thresh[:, 2 * third:]

    return pixel_counter(right, center, left)


with mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as face_mesh:

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, None, fx=0.5, fy=0.5)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = face_mesh.process(rgb)

        if result.multi_face_landmarks:
            mesh = landmark_detect(frame, result)

            right_eye = [mesh[i] for i in RIGHT_EYE]
            left_eye = [mesh[i] for i in LEFT_EYE]

            crop_r, crop_l = eyes_extractor(frame, right_eye, left_eye)
            eye_pos, color = pos_estimation(crop_r)

            utils.colorBackgroundText(
                frame,
                eye_pos,
                cv2.FONT_HERSHEY_COMPLEX,
                1.2,
                (40, 60),
                2,
                color[0],
                color[1],
                10,
                10
            )

        cv2.imshow("Eye Tracking", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


cap.release()
cv2.destroyAllWindows()
