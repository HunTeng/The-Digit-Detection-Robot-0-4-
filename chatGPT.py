import cv2
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

MODEL_PATH = "best_hazard_mobilenet_v2.h5"
LABELS_PATH = "labels.json"
IMG_SIZE = (224, 224)
CONF_THRESHOLD = 0.6

# Color per class (BGR)
CLASS_COLORS = {
    "0": (0, 255, 255),    
    "1": (255, 0, 0),      
    "2": (0, 255, 0),      
    "3": (0, 165, 255),    
    "4": (128, 128, 128)   
}

CLASS_NAMES = {
    "0": "Digit 0",
    "1": "Digit 1",
    "2": "Digit 2",
    "3": "Digit 3",
    "4": "Digit 4"
}

# ---------------------------------------------------
# ROBOT ACTIONS — your official mapping (0–4)
# ---------------------------------------------------
def robot_action_from_digit(digit):
    actions = {
        0: "STOP",
        1: "MOVE FORWARD (SLOW)",
        2: "MOVE FORWARD (MEDIUM)",
        3: "MOVE FORWARD (FAST)",
        4: "TURN LEFT (SMALL)"
    }
    return actions.get(digit, "NO ACTION")

# ---------------------------------------------------
# TEMPLATE OCR (same as your code)
# ---------------------------------------------------
def create_digit_templates():
    templates = {}
    size = (40, 60)

    t1 = np.zeros(size, dtype=np.uint8)
    cv2.rectangle(t1, (16, 5), (24, 55), 255, -1)
    templates['1'] = t1

    t2 = np.zeros(size, dtype=np.uint8)
    cv2.ellipse(t2, (20, 15), (12, 12), 0, 0, 180, 255, -1)
    cv2.line(t2, (32, 15), (8, 48), 255, 6)
    cv2.line(t2, (8, 48), (32, 48), 255, 6)
    templates['2'] = t2

    t3 = np.zeros(size, dtype=np.uint8)
    cv2.ellipse(t3, (20, 15), (12, 12), 0, -30, 210, 255, 5)
    cv2.ellipse(t3, (20, 40), (12, 12), 0, -30, 210, 255, 5)
    templates['3'] = t3

    t4 = np.zeros(size, dtype=np.uint8)
    cv2.line(t4, (8, 5), (8, 35), 255, 5)
    cv2.line(t4, (8, 35), (32, 35), 255, 5)
    cv2.line(t4, (28, 5), (28, 55), 255, 5)
    templates['4'] = t4

    return templates


def quick_match_digit(roi, templates):
    try:
        small_roi = cv2.resize(roi, (150, 150))
        gray = cv2.cvtColor(small_roi, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None, 0.0
        
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)

        if area < 500 or area > 15000:
            return None, 0.0
        
        x, y, w, h = cv2.boundingRect(largest)
        digit_roi = thresh[y:y+h, x:x+w]

        if digit_roi.size == 0:
            return None, 0.0        

        digit_resized = cv2.resize(digit_roi, (40, 60))

        best_match = None
        best_score = 0

        for digit, temp in templates.items():
            result = cv2.matchTemplate(digit_resized, temp, cv2.TM_CCOEFF_NORMED)
            score = result[0][0]
            if score > best_score:
                best_score = score
                best_match = digit

        if best_score > 0.25:
            return int(best_match), best_score

        return None, best_score

    except:
        return None, 0.0

# ---------------------------------------------------
# Load Model
# ---------------------------------------------------
print(">>> Loading CNN model...")
model = tf.keras.models.load_model(MODEL_PATH)

with open(LABELS_PATH, "r") as f:
    idx_to_class = json.load(f)

templates = create_digit_templates()

# ---------------------------------------------------
# Webcam
# ---------------------------------------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

frame_count = 0
skip_frames = 2

last_digit = None
last_action = "NO ACTION"

print(">>> Ready. Press 'q' to exit.")

# ---------------------------------------------------
# MAIN LOOP
# ---------------------------------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    h, w, _ = frame.shape

    box = min(h, w) // 2
    x1 = (w - box) // 2
    y1 = (h - box) // 2
    x2 = x1 + box
    y2 = y1 + box

    roi = frame[y1:y2, x1:x2]

    # Only predict on every Nth frame
    if frame_count % skip_frames == 0:
        # ----------------- CNN Prediction -----------------
        img = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, IMG_SIZE)
        x = preprocess_input(np.expand_dims(img.astype("float32"), axis=0))

        preds = model.predict(x, verbose=0)
        top_idx = int(np.argmax(preds[0]))
        top_prob = float(preds[0][top_idx])

        if top_prob >= CONF_THRESHOLD:
            cnn_digit = top_idx  
        else:
            cnn_digit = None

        # ----------------- OCR Prediction -----------------
        ocr_digit, ocr_conf = quick_match_digit(roi, templates)

        # ----------------- SELECT FINAL DIGIT -----------------
        if cnn_digit is not None:
            final_digit = cnn_digit
        elif ocr_digit is not None:
            final_digit = ocr_digit
        else:
            final_digit = None

        # ----------------- ROBOT ACTION -----------------
        if final_digit is not None:
            last_digit = final_digit
            last_action = robot_action_from_digit(final_digit)
            print(f"[ACTION] Digit={final_digit} → {last_action}")

    # ----------------- Display -----------------
    cv2.rectangle(frame, (x1, y1), (x2, y2), (200, 200, 200), 2)

    if last_digit is not None:
        cv2.putText(frame, 
                    f"Digit: {last_digit}", 
                    (10, 35), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

        cv2.putText(frame,
                    f"Action: {last_action}",
                    (10, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

    cv2.imshow("Digit Control System", frame)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(">>> Done.")
