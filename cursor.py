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
    "0": (0, 255, 255),      # Yellow for "Stop"
    "1": (255, 0, 0),        # Blue for "Move Forward (Slow)"
    "2": (0, 255, 0),        # Green for "Move Forward (Medium)"
    "3": (0, 165, 255),      # Orange for "Move Forward (Fast)"
    "4": (128, 128, 128)     # Gray for "Turn Left (Small)"
}

# Robot Action Mapping (Digit → Action)
ROBOT_ACTIONS = {
    "0": "Stop",
    "1": "Move Forward (Slow)",
    "2": "Move Forward (Medium)",
    "3": "Move Forward (Fast)",
    "4": "Turn Left (Small)"
}

# Legacy class names for backward compatibility (if needed by model)
CLASS_NAMES = {
    "0": "Zero",
    "1": "One",
    "2": "Two",
    "3": "Three",
    "4": "Four"
}

# -----------------------------
# OCR Template Matching
# -----------------------------
def create_digit_templates():
    """Create simple templates for digits 0-4"""
    templates = {}
    size = (40, 60)
    
    # Template for 0
    t0 = np.zeros(size, dtype=np.uint8)
    cv2.ellipse(t0, (20, 30), (15, 20), 0, 0, 360, 255, 5)
    templates['0'] = t0
    
    # Template for 1
    t1 = np.zeros(size, dtype=np.uint8)
    cv2.rectangle(t1, (16, 5), (24, 55), 255, -1)
    templates['1'] = t1
    
    # Template for 2
    t2 = np.zeros(size, dtype=np.uint8)
    cv2.ellipse(t2, (20, 15), (12, 12), 0, 0, 180, 255, -1)
    cv2.line(t2, (32, 15), (8, 48), 255, 6)
    cv2.line(t2, (8, 48), (32, 48), 255, 6)
    templates['2'] = t2
    
    # Template for 3
    t3 = np.zeros(size, dtype=np.uint8)
    cv2.ellipse(t3, (20, 15), (12, 12), 0, -30, 210, 255, 5)
    cv2.ellipse(t3, (20, 40), (12, 12), 0, -30, 210, 255, 5)
    templates['3'] = t3
    
    # Template for 4
    t4 = np.zeros(size, dtype=np.uint8)
    cv2.line(t4, (8, 5), (8, 35), 255, 5)
    cv2.line(t4, (8, 35), (32, 35), 255, 5)
    cv2.line(t4, (28, 5), (28, 55), 255, 5)
    templates['4'] = t4
    
    return templates

def quick_match_digit(roi, templates):
    """Fast digit matching"""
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
        for digit, template in templates.items():
            result = cv2.matchTemplate(digit_resized, template, cv2.TM_CCOEFF_NORMED)
            score = result[0][0]
            if score > best_score:
                best_score = score
                best_match = digit
        
        if best_score > 0.25:
            return int(best_match), best_score
        return None, best_score
    except Exception as e:
        return None, 0.0

# -----------------------------
# Load model and labels
# -----------------------------
print(">>> Loading CNN model...")
model = tf.keras.models.load_model(MODEL_PATH)

with open(LABELS_PATH, "r") as f:
    idx_to_class = json.load(f)
print("Label mapping:", idx_to_class)

print(">>> Creating OCR templates...")
templates = create_digit_templates()

# -----------------------------
# Open webcam
# -----------------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Cannot open camera")
    exit()

# Optimized settings
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
cap.set(cv2.CAP_PROP_FPS, 30)

print(">>> Warming up camera...")
for _ in range(15):
    cap.read()

print(">>> Press 'q' to quit, 's' to save screenshot")

frame_count = 0
skip_frames = 2  # Process every 3rd frame for speed

# Persistent results
last_cnn_label = None
last_cnn_prob = 0.0
last_cnn_digit = None
last_ocr_digit = None
last_ocr_conf = 0.0
last_robot_action = None

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break
    
    frame_count += 1
    h, w, _ = frame.shape
    
    # Define ROI
    box_size = min(h, w) // 2
    x1 = (w - box_size) // 2
    y1 = (h - box_size) // 2
    x2 = x1 + box_size
    y2 = y1 + box_size
    roi = frame[y1:y2, x1:x2]
    
    # Process every N frames for speed
    if frame_count % skip_frames == 0:
        # --- CNN Prediction ---
        frame_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(frame_rgb, IMG_SIZE)
        x = img_resized.astype("float32")
        x = np.expand_dims(x, axis=0)
        x = preprocess_input(x)
        
        preds = model.predict(x, verbose=0)
        probs = preds[0]
        top_idx = int(np.argmax(probs))
        top_prob = float(probs[top_idx])
        
        if top_prob >= CONF_THRESHOLD:
            last_cnn_digit = str(top_idx)
            last_cnn_label = CLASS_NAMES.get(last_cnn_digit, "Unknown")
            last_cnn_prob = top_prob
            last_robot_action = ROBOT_ACTIONS.get(last_cnn_digit, "Unknown")
        else:
            last_cnn_label = "Unknown"
            last_cnn_prob = top_prob
            last_cnn_digit = None
            last_robot_action = None
        
        # --- OCR Detection ---
        ocr_digit, ocr_conf = quick_match_digit(roi, templates)
        if ocr_digit is not None:
            last_ocr_digit = ocr_digit
            last_ocr_conf = ocr_conf
    
    # --- Display CNN Result ---
    if last_cnn_digit and last_cnn_digit in ROBOT_ACTIONS:
        color = CLASS_COLORS.get(last_cnn_digit, (0, 255, 0))
        text_cnn = f"CNN: Digit {last_cnn_digit} ({last_cnn_prob:.2f})"
        text_action = f"Action: {last_robot_action}"
        
        cv2.putText(frame, text_cnn, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
        cv2.putText(frame, text_action, (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
    else:
        text_cnn = f"CNN: {last_cnn_label} ({last_cnn_prob:.2f})"
        cv2.putText(frame, text_cnn, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (150, 150, 150), 2, cv2.LINE_AA)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (200, 200, 200), 2)
    
    # --- Display OCR Result ---
    if last_ocr_digit is not None and last_ocr_conf >= 0.25:
        ocr_action = ROBOT_ACTIONS.get(str(last_ocr_digit), "Unknown")
        text_ocr = f"OCR: Digit {last_ocr_digit} ({last_ocr_conf:.2f})"
        text_ocr_action = f"OCR Action: {ocr_action}"
        
        cv2.putText(frame, text_ocr, (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, text_ocr_action, (10, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
    else:
        text_ocr = "OCR: No digit detected"
        cv2.putText(frame, text_ocr, (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 100, 100), 2, cv2.LINE_AA)
    
    # --- Instructions ---
    cv2.putText(frame, "Hold card steady in center", (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    
    cv2.imshow("HazardCam + OCR - press q to quit", frame)
    
    # Quit on 'q', save on 's'
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        filename = f"detection_{frame_count}.jpg"
        cv2.imwrite(filename, frame)
        print(f"Screenshot saved: {filename}")

cap.release()
cv2.destroyAllWindows()
print(">>> Done")

