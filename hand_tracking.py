import cv2
import mediapipe as mp
import math
import serial
import time

# Arduino connection
arduino = serial.Serial('COM6', 9600)

time.sleep(2)

# Camera
cap = cv2.VideoCapture(0)

# MediaPipe setup
mpHands = mp.solutions.hands
hands = mpHands.Hands()
mpDraw = mp.solutions.drawing_utils

# System mode
mode = "MIRROR"

# Mode switch cooldown
last_switch_time = 0

# Finger configurations
fingers = {

    "Thumb": {
        "landmarks": [1, 2, 4],
        "history": [],
        "current_angle": 0
    },

    "Index": {
        "landmarks": [5, 6, 8],
        "history": [],
        "current_angle": 0
    },

    "Middle": {
        "landmarks": [9, 10, 12],
        "history": [],
        "current_angle": 0
    },

    "Ring": {
        "landmarks": [13, 14, 16],
        "history": [],
        "current_angle": 0
    },

    "Pinky": {
        "landmarks": [17, 18, 20],
        "history": [],
        "current_angle": 0
    }

}

# Calibration values
FINGER_MIN = 10
FINGER_MAX = 170

SERVO_MIN = 0
SERVO_MAX = 180

# Stable angle calculation
def calculate_angle(a, b, c):

    ax, ay = a
    bx, by = b
    cx, cy = c

    ba = (ax - bx, ay - by)
    bc = (cx - bx, cy - by)

    dot_product = ba[0] * bc[0] + ba[1] * bc[1]

    magnitude_ba = math.hypot(ba[0], ba[1])
    magnitude_bc = math.hypot(bc[0], bc[1])

    if magnitude_ba == 0 or magnitude_bc == 0:
        return 0

    cosine_angle = dot_product / (
        magnitude_ba * magnitude_bc
    )

    cosine_angle = max(-1, min(1, cosine_angle))

    angle = math.degrees(
        math.acos(cosine_angle)
    )

    return int(angle)

# Mapping function
def map_angle(value, in_min, in_max, out_min, out_max):

    return int(
        (value - in_min) *
        (out_max - out_min) /
        (in_max - in_min) +
        out_min
    )

while True:

    success, img = cap.read()

    imgRGB = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2RGB
    )

    results = hands.process(imgRGB)

    if results.multi_hand_landmarks:

        for handLms in results.multi_hand_landmarks:

            landmarks = []

            for id, lm in enumerate(handLms.landmark):

                h, w, c = img.shape

                cx, cy = int(lm.x * w), int(lm.y * h)

                landmarks.append((id, cx, cy))

            servo_data = []

            # Process all fingers
            for finger_name, finger_data in fingers.items():

                ids = finger_data["landmarks"]

                p1 = (
                    landmarks[ids[0]][1],
                    landmarks[ids[0]][2]
                )

                p2 = (
                    landmarks[ids[1]][1],
                    landmarks[ids[1]][2]
                )

                p3 = (
                    landmarks[ids[2]][1],
                    landmarks[ids[2]][2]
                )

                # Calculate angle
                finger_angle = calculate_angle(
                    p1,
                    p2,
                    p3
                )

                finger_data["current_angle"] = finger_angle

                # Clamp
                finger_angle = max(
                    FINGER_MIN,
                    min(finger_angle, FINGER_MAX)
                )

                # Map angle
                servo_angle = map_angle(
                    finger_angle,
                    FINGER_MIN,
                    FINGER_MAX,
                    SERVO_MAX,
                    SERVO_MIN
                )

                # Smoothing
                finger_data["history"].append(
                    servo_angle
                )

                if len(finger_data["history"]) > 5:

                    finger_data["history"].pop(0)

                smooth_angle = int(
                    sum(finger_data["history"]) /
                    len(finger_data["history"])
                )

                servo_data.append(smooth_angle)

                # Display
                cv2.putText(
                    img,
                    f"{finger_name}: {smooth_angle}",
                    (20, 40 + len(servo_data) * 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0,255,0),
                    2
                )

                # Draw tracking
                cv2.circle(
                    img,
                    p1,
                    6,
                    (255,0,0),
                    cv2.FILLED
                )

                cv2.circle(
                    img,
                    p2,
                    6,
                    (255,0,0),
                    cv2.FILLED
                )

                cv2.circle(
                    img,
                    p3,
                    6,
                    (255,0,0),
                    cv2.FILLED
                )

                cv2.line(
                    img,
                    p1,
                    p2,
                    (255,0,0),
                    2
                )

                cv2.line(
                    img,
                    p2,
                    p3,
                    (255,0,0),
                    2
                )

            # Finger states
            thumb_open = fingers["Thumb"]["current_angle"] > 140
            index_open = fingers["Index"]["current_angle"] > 140
            middle_open = fingers["Middle"]["current_angle"] > 140
            ring_open = fingers["Ring"]["current_angle"] > 140
            pinky_open = fingers["Pinky"]["current_angle"] > 140

            gesture = "UNKNOWN"

            current_time = time.time()

            # THUMBS UP = MODE SWITCH
            if (
                thumb_open and
                not index_open and
                not middle_open and
                not ring_open and
                not pinky_open
            ):

                if current_time - last_switch_time > 2:

                    if mode == "MIRROR":

                        mode = "GESTURE"

                    else:

                        mode = "MIRROR"

                    last_switch_time = current_time

            # GESTURE MODE
            if mode == "GESTURE":

                # OPEN HAND
                if (
                    thumb_open and
                    index_open and
                    middle_open and
                    ring_open and
                    pinky_open
                ):

                    gesture = "OPEN HAND"

                    servo_data = [0,0,0,0,0]

                # FIST
                elif (
                    not thumb_open and
                    not index_open and
                    not middle_open and
                    not ring_open and
                    not pinky_open
                ):

                    gesture = "FIST"

                    servo_data = [180,180,180,180,180]

                # PEACE SIGN
                elif (
                    index_open and
                    middle_open and
                    not ring_open and
                    not pinky_open
                ):

                    gesture = "PEACE SIGN"

                    servo_data = [180,0,0,180,180]

            # Display mode
            cv2.putText(
                img,
                f"MODE: {mode}",
                (20, 320),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255,255,0),
                3
            )

            # Display gesture
            cv2.putText(
                img,
                f"Gesture: {gesture}",
                (20, 370),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,255,255),
                3
            )

            # Convert to serial string
            data_string = ",".join(
                map(str, servo_data)
            ) + "\n"

            # Send to Arduino
            arduino.write(
                data_string.encode()
            )

            print(data_string)

            mpDraw.draw_landmarks(
                img,
                handLms,
                mpHands.HAND_CONNECTIONS
            )

    cv2.imshow(
        "AI Multi-Mode Robotic Hand",
        img
    )

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()

cv2.destroyAllWindows()