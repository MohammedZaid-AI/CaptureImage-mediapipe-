import cv2
import os
import time
import uuid
import mediapipe as mp

# Paths
IMAGES_PATH = r"D:\Zaids Work\CaptureImage\collectedimages"

labels = ['hello', 'flower', 'yes', 'iloveyou']
number_imgs = 1000   # Take 100 per label for good accuracy

os.makedirs(IMAGES_PATH, exist_ok=True)

# Mediapipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

mp_draw = mp.solutions.drawing_utils

for label in labels:
    label_path = os.path.join(IMAGES_PATH, label)
    os.makedirs(label_path, exist_ok=True)

    cap = cv2.VideoCapture(0)
    print(f"Collecting images for '{label}'...")
    time.sleep(3)

    count = 0

    while count < number_imgs:
        ret, frame = cap.read()
        frame = cv2.flip(frame, 1)
        h, w, c = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Get bounding box
                x_coords = [lm.x * w for lm in hand_landmarks.landmark]
                y_coords = [lm.y * h for lm in hand_landmarks.landmark]

                x_min = max(0, int(min(x_coords)) - 40)
                x_max = min(w, int(max(x_coords)) + 40)
                y_min = max(0, int(min(y_coords)) - 40)
                y_max = min(h, int(max(y_coords)) + 40)

                cropped_hand = frame[y_min:y_max, x_min:x_max]

                if cropped_hand.size > 0:
                    img_name = f"{label}_{uuid.uuid4()}.jpg"
                    save_path = os.path.join(label_path, img_name)

                    cv2.imwrite(save_path, cropped_hand)
                    count += 1

                    cv2.putText(frame, f"Saved: {count}/{number_imgs}",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                                1, (0,255,0), 2)

        cv2.imshow("Capture", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

print("Dataset collection completed!")

