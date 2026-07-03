import cv2
import mediapipe as mp
import numpy as np

# =====================================
# INITIALIZE MEDIAPIPE
# =====================================

mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_mesh
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

face_mesh = mp_face.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# =====================================
# HELPER FUNCTIONS
# =====================================

def distance(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))


def detect_gesture(hand_landmarks):

    lm = hand_landmarks.landmark

    thumb_tip = lm[4]
    thumb_ip = lm[3]

    index_tip = lm[8]
    index_pip = lm[6]

    middle_tip = lm[12]
    middle_pip = lm[10]

    ring_tip = lm[16]
    ring_pip = lm[14]

    pinky_tip = lm[20]
    pinky_pip = lm[18]

    fingers_up = [
        thumb_tip.x < thumb_ip.x,
        index_tip.y < index_pip.y,
        middle_tip.y < middle_pip.y,
        ring_tip.y < ring_pip.y,
        pinky_tip.y < pinky_pip.y
    ]

    # 👍 Thumbs Up
    if fingers_up == [True, False, False, False, False]:
        return "Thumbs Up"

    # 👊 Fist
    if fingers_up == [False, False, False, False, False]:
        return "Fist"

    # 👌 OK Sign
    ok_dist = distance(
        (thumb_tip.x, thumb_tip.y),
        (index_tip.x, index_tip.y)
    )

    if ok_dist < 0.05:
        return "OK Sign"

    # 👉 Shh
    if fingers_up[1] and not any(fingers_up[2:]):
        return "Shh"

    return "Unknown"


def detect_namaste(all_hands):
    if len(all_hands) != 2:
        return False

    h1 = all_hands[0].landmark
    h2 = all_hands[1].landmark

    p1 = (h1[0].x, h1[0].y)
    p2 = (h2[0].x, h2[0].y)

    return distance(p1, p2) < 0.15


def distance(p1, p2):
    return ((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2) ** 0.5

def detect_expression(face_landmarks):

    lm = face_landmarks.landmark

    # Mouth landmarks
    left_corner = lm[61]
    right_corner = lm[291]

    upper_lip = lm[13]
    lower_lip = lm[14]

    # Face normalization points
    left_cheek = lm[234]
    right_cheek = lm[454]

    # Distances
    mouth_width = distance(
        (left_corner.x, left_corner.y),
        (right_corner.x, right_corner.y)
    )

    mouth_height = distance(
        (upper_lip.x, upper_lip.y),
        (lower_lip.x, lower_lip.y)
    )

    face_width = distance(
        (left_cheek.x, left_cheek.y),
        (right_cheek.x, right_cheek.y)
    )

    # Normalize
    width_ratio = mouth_width / face_width
    height_ratio = mouth_height / face_width

    # 😛 Tongue Out
    if height_ratio > 0.10:
        return "Tongue Out"

    # 😊 Smile
    if width_ratio > 0.42 and height_ratio < 0.08:
        return "Smile"

    return "Neutral"


# =====================================
# CAT MEMES
# =====================================

cat_memes = {
    "Thumbs Up": "cat_thumbs.jpg",
    "Fist": "cat_fist.jpg",
    "OK Sign": "cat_ok.jpg",
    "Shh": "cat_shh.jpg",
    "Namaste": "cat_namaste.jpg"
}

# =====================================
# CAMERA
# =====================================

cap = cv2.VideoCapture(0)

while True:

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    hand_results = hands.process(rgb)
    face_results = face_mesh.process(rgb)

    gesture = "None"

    # ==========================
    # HAND DETECTION
    # ==========================

    if hand_results.multi_hand_landmarks:

        if detect_namaste(hand_results.multi_hand_landmarks):
            gesture = "Namaste"

        for hand_landmarks in hand_results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            g = detect_gesture(hand_landmarks)

            if g != "Unknown":
                gesture = g

    # ==========================
    # FACE DETECTION
    # ==========================

    expression = "Neutral"

    if face_results.multi_face_landmarks:

        for face_landmarks in face_results.multi_face_landmarks:

            expression = detect_expression(face_landmarks)

    # ==========================
    # TEXT DISPLAY
    # ==========================

    cv2.putText(
        frame,
        f"Gesture: {gesture}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Expression: {expression}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 0, 0),
        2
    )

    # ==========================
    # SHOW CAT MEME
    # ==========================

    if gesture in cat_memes:

        meme = cv2.imread(cat_memes[gesture])

        if meme is not None:

            meme = cv2.resize(meme, (200, 200))

            frame[100:300, 20:220] = meme

    cv2.imshow("Gesture + Expression Recognition", frame)

    key = cv2.waitKey(1)

    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()