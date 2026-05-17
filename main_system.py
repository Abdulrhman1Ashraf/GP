import customtkinter as ctk
import cv2
import mediapipe as mp
import math
import serial
import time
from PIL import Image, ImageTk

# =========================
# SYSTEM SETUP
# =========================

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

app = ctk.CTk()

app.title("AI Robotic Hand System")

app.geometry("1400x900")

# =========================
# ARDUINO
# =========================

arduino = serial.Serial('COM6', 9600)

time.sleep(2)

# =========================
# CAMERA
# =========================

cap = cv2.VideoCapture(0)

# =========================
# FPS
# =========================

previous_time = 0

# =========================
# MODE
# =========================

mode = "MIRROR"

last_switch_time = 0

thumbs_up_counter = 0

# =========================
# MEDIAPIPE
# =========================

mpHands = mp.solutions.hands

hands = mpHands.Hands()

mpDraw = mp.solutions.drawing_utils

# =========================
# FINGER CONFIG
# =========================

fingers = {

    "Thumb": {
        "landmarks": [1,2,4],
        "history": [],
        "current_angle": 0
    },

    "Index": {
        "landmarks": [5,6,8],
        "history": [],
        "current_angle": 0
    },

    "Middle": {
        "landmarks": [9,10,12],
        "history": [],
        "current_angle": 0
    },

    "Ring": {
        "landmarks": [13,14,16],
        "history": [],
        "current_angle": 0
    },

    "Pinky": {
        "landmarks": [17,18,20],
        "history": [],
        "current_angle": 0
    }

}

# =========================
# CALIBRATION
# =========================

FINGER_MIN = 10
FINGER_MAX = 170

SERVO_MIN = 0
SERVO_MAX = 180

# =========================
# GUI
# =========================

title = ctk.CTkLabel(
    app,
    text="AI Robotic Hand Control System",
    font=("Arial", 32, "bold")
)

title.pack(pady=20)

main_frame = ctk.CTkFrame(app)

main_frame.pack(
    fill="both",
    expand=True,
    padx=20,
    pady=20
)

left_frame = ctk.CTkFrame(main_frame)

left_frame.pack(
    side="left",
    fill="both",
    expand=True,
    padx=10,
    pady=10
)

right_frame = ctk.CTkFrame(main_frame)

right_frame.pack(
    side="right",
    fill="y",
    padx=10,
    pady=10
)

# Camera label
camera_label = ctk.CTkLabel(
    left_frame,
    text=""
)

camera_label.pack(pady=10)

# Status Labels
mode_label = ctk.CTkLabel(
    right_frame,
    text="MODE: MIRROR",
    font=("Arial", 22)
)

mode_label.pack(pady=15)

gesture_label = ctk.CTkLabel(
    right_frame,
    text="Gesture: NONE",
    font=("Arial", 22)
)

gesture_label.pack(pady=15)

fps_label = ctk.CTkLabel(
    right_frame,
    text="FPS: 0",
    font=("Arial", 22)
)

fps_label.pack(pady=15)

# Finger labels
finger_labels = {}

for finger in fingers.keys():

    label = ctk.CTkLabel(
        right_frame,
        text=f"{finger}: 0°",
        font=("Arial", 20)
    )

    label.pack(pady=8)

    finger_labels[finger] = label

# =========================
# ANGLE FUNCTION
# =========================

def calculate_angle(a, b, c):

    ax, ay = a
    bx, by = b
    cx, cy = c

    ba = (ax - bx, ay - by)

    bc = (cx - bx, cy - by)

    dot_product = ba[0]*bc[0] + ba[1]*bc[1]

    magnitude_ba = math.hypot(
        ba[0],
        ba[1]
    )

    magnitude_bc = math.hypot(
        bc[0],
        bc[1]
    )

    if magnitude_ba == 0 or magnitude_bc == 0:

        return 0

    cosine_angle = dot_product / (
        magnitude_ba * magnitude_bc
    )

    cosine_angle = max(
        -1,
        min(1, cosine_angle)
    )

    angle = math.degrees(
        math.acos(cosine_angle)
    )

    return int(angle)

# =========================
# MAP FUNCTION
# =========================

def map_angle(
    value,
    in_min,
    in_max,
    out_min,
    out_max
):

    return int(
        (value - in_min)
        * (out_max - out_min)
        / (in_max - in_min)
        + out_min
    )

# =========================
# FINGER STATE ENGINE
# =========================

def get_finger_state(finger, angle):

    thresholds = {

        "Thumb": {
            "open": 125,
            "half": 80
        },

        "Index": {
            "open": 140,
            "half": 90
        },

        "Middle": {
            "open": 140,
            "half": 90
        },

        "Ring": {
            "open": 135,
            "half": 85
        },

        "Pinky": {
            "open": 130,
            "half": 80
        }

    }

    if angle >= thresholds[finger]["open"]:

        return "OPEN"

    elif angle >= thresholds[finger]["half"]:

        return "HALF"

    else:

        return "CLOSED"

# =========================
# UPDATE LOOP
# =========================

def update():

    global previous_time
    global mode
    global last_switch_time
    global thumbs_up_counter

    success, img = cap.read()

    if success:

        imgRGB = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2RGB
        )

        results = hands.process(imgRGB)

        if results.multi_hand_landmarks:

            for handLms in results.multi_hand_landmarks:

                landmarks = []

                for id, lm in enumerate(
                    handLms.landmark
                ):

                    h, w, c = img.shape

                    cx = int(lm.x * w)

                    cy = int(lm.y * h)

                    landmarks.append(
                        (id, cx, cy)
                    )

                servo_data = []

                # Process fingers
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

                    finger_angle = calculate_angle(
                        p1,
                        p2,
                        p3
                    )

                    finger_data["current_angle"] = finger_angle

                    finger_angle = max(
                        FINGER_MIN,
                        min(
                            finger_angle,
                            FINGER_MAX
                        )
                    )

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

                    if len(
                        finger_data["history"]
                    ) > 5:

                        finger_data["history"].pop(0)

                    smooth_angle = int(
                        sum(
                            finger_data["history"]
                        ) /
                        len(
                            finger_data["history"]
                        )
                    )

                    servo_data.append(
                        smooth_angle
                    )

                    # GUI finger values
                    finger_labels[
                        finger_name
                    ].configure(
                        text=f"{finger_name}: {smooth_angle}°"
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

                # =========================
                # FINGER STATES
                # =========================

                thumb_state = get_finger_state(
                    "Thumb",
                    fingers["Thumb"]["current_angle"]
                )

                index_state = get_finger_state(
                    "Index",
                    fingers["Index"]["current_angle"]
                )

                middle_state = get_finger_state(
                    "Middle",
                    fingers["Middle"]["current_angle"]
                )

                ring_state = get_finger_state(
                    "Ring",
                    fingers["Ring"]["current_angle"]
                )

                pinky_state = get_finger_state(
                    "Pinky",
                    fingers["Pinky"]["current_angle"]
                )

                gesture = "UNKNOWN"

                current_time = time.time()

                # =========================
                # THUMBS UP DETECTION
                # =========================

                if (
                    thumb_state == "OPEN" and
                    index_state == "CLOSED" and
                    middle_state == "CLOSED" and
                    ring_state == "CLOSED" and
                    pinky_state == "CLOSED"
                ):

                    thumbs_up_counter += 1

                else:

                    thumbs_up_counter = 0

                # Persistent confirmation
                if (
                    thumbs_up_counter > 15 and
                    current_time - last_switch_time > 5
                ):

                    if mode == "MIRROR":

                        mode = "GESTURE"

                    else:

                        mode = "MIRROR"

                    last_switch_time = current_time

                    thumbs_up_counter = 0

                # =========================
                # GESTURE MODE
                # =========================

                if mode == "GESTURE":

                    # OPEN HAND
                    if (
                        thumb_state == "OPEN" and
                        index_state == "OPEN" and
                        middle_state == "OPEN" and
                        ring_state == "OPEN" and
                        pinky_state == "OPEN"
                    ):

                        gesture = "OPEN HAND"

                        servo_data = [0,0,0,0,0]

                    # FIST
                    elif (
                        thumb_state == "CLOSED" and
                        index_state == "CLOSED" and
                        middle_state == "CLOSED" and
                        ring_state == "CLOSED" and
                        pinky_state == "CLOSED"
                    ):

                        gesture = "FIST"

                        servo_data = [180,180,180,180,180]

                    # PEACE SIGN
                    elif (
                        thumb_state != "OPEN" and
                        index_state == "OPEN" and
                        middle_state == "OPEN" and
                        ring_state == "CLOSED" and
                        pinky_state == "CLOSED"
                    ):

                        gesture = "PEACE SIGN"

                        servo_data = [180,0,0,180,180]

                # GUI update
                mode_label.configure(
                    text=f"MODE: {mode}"
                )

                gesture_label.configure(
                    text=f"Gesture: {gesture}"
                )

                # Serial communication
                data_string = ",".join(
                    map(str, servo_data)
                ) + "\n"

                arduino.write(
                    data_string.encode()
                )

                mpDraw.draw_landmarks(
                    img,
                    handLms,
                    mpHands.HAND_CONNECTIONS
                )

        # FPS
        current_time = time.time()

        fps = 1 / (
            current_time - previous_time
        )

        previous_time = current_time

        fps_label.configure(
            text=f"FPS: {int(fps)}"
        )

        # Camera image
        imgRGB = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2RGB
        )

        image = Image.fromarray(imgRGB)

        image = image.resize((900,650))

        photo = ImageTk.PhotoImage(
            image=image
        )

        camera_label.configure(
            image=photo
        )

        camera_label.image = photo

    app.after(10, update)

# =========================
# START SYSTEM
# =========================

update()

app.mainloop()