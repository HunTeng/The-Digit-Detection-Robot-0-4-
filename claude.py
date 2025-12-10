"""
Robot Action Mapper for Digit Recognition (0-4)
Compatible with CNN digit detection and OCR
For Raspberry Pi deployment
"""

import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from tensorflow.keras.layers import GlobalAveragePooling2D, Dropout, Dense
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import cv2

# ============================================
# ROBOT ACTION MAPPING
# ============================================

def robot_action_from_digit(digit):
    """
    Map detected digit (0-4) to robot action command
    
    Args:
        digit: Integer from 0 to 4
        
    Returns:
        str: Action command for the robot
    """
    action_map = {
        0: "STOP",
        1: "MOVE_FORWARD_SLOW",
        2: "MOVE_FORWARD_MEDIUM", 
        3: "MOVE_FORWARD_FAST",
        4: "TURN_LEFT_SMALL"
    }
    
    if digit not in action_map:
        return "INVALID_DIGIT"
    
    action = action_map[digit]
    print(f"🤖 Detected Digit: {digit} → Robot Action: {action}")
    return action


def execute_robot_action(action):
    """
    Execute robot action (placeholder for GPIO control)
    Replace print statements with actual GPIO commands on Raspberry Pi
    
    Args:
        action: Action command string
    """
    print(f"\n{'='*50}")
    print(f"EXECUTING: {action}")
    print(f"{'='*50}\n")
    
    # TODO: Replace with actual Raspberry Pi GPIO control
    if action == "STOP":
        print("⏹️  Motors: OFF")
        # GPIO: Set all motor pins LOW
        
    elif action == "MOVE_FORWARD_SLOW":
        print("🐌 Motors: Forward at 30% speed")
        # GPIO: Set direction forward, PWM duty cycle ~30%
        
    elif action == "MOVE_FORWARD_MEDIUM":
        print("🚶 Motors: Forward at 60% speed")
        # GPIO: Set direction forward, PWM duty cycle ~60%
        
    elif action == "MOVE_FORWARD_FAST":
        print("🏃 Motors: Forward at 100% speed")
        # GPIO: Set direction forward, PWM duty cycle ~100%
        
    elif action == "TURN_LEFT_SMALL":
        print("↰  Motors: Small left turn")
        # GPIO: Left motor slower/reverse, right motor forward
        
    else:
        print("❌ Invalid action command")


# ============================================
# DIGIT DETECTION USING CNN
# ============================================

def predict_digit_cnn(image_path, model):
    """
    Predict digit using trained CNN model
    
    Args:
        image_path: Path to image file
        model: Trained Keras model
        
    Returns:
        int: Predicted digit (0-4)
    """
    img = cv2.imread(image_path)
    img = cv2.resize(img, (224, 224))
    img = preprocess_input(img)
    img = np.expand_dims(img, axis=0)
    
    predictions = model.predict(img, verbose=0)
    digit = np.argmax(predictions[0])
    confidence = predictions[0][digit]
    
    print(f"CNN Prediction: Digit {digit} (confidence: {confidence:.2%})")
    return int(digit)


def predict_digit_ocr(image_path):
    """
    Predict digit using simple OCR approach with OpenCV
    
    Args:
        image_path: Path to image file
        
    Returns:
        int: Predicted digit (0-4) or -1 if detection fails
    """
    try:
        import pytesseract
        
        img = cv2.imread(image_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Preprocess for better OCR
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Extract text
        text = pytesseract.image_to_string(thresh, config='--psm 10 digits')
        text = text.strip()
        
        if text.isdigit():
            digit = int(text)
            if 0 <= digit <= 4:
                print(f"OCR Prediction: Digit {digit}")
                return digit
        
        print("OCR: No valid digit detected")
        return -1
        
    except Exception as e:
        print(f"OCR Error: {e}")
        return -1


# ============================================
# MODEL TRAINING (FOR DIGIT CLASSIFICATION)
# ============================================

def train_digit_classifier():
    """
    Train MobileNetV2 for digit classification (0-4)
    Assumes dataset structure: Dataset/train/0/, Dataset/train/1/, etc.
    """
    print(">>> Script started - Digit Classifier Training")
    
    # Paths
    DATA_DIR = "Dataset"
    TRAIN_DIR = os.path.join(DATA_DIR, "train")
    VAL_DIR = os.path.join(DATA_DIR, "val")
    TEST_DIR = os.path.join(DATA_DIR, "test")
    
    IMG_SIZE = (224, 224)
    BATCH_SIZE = 32
    EPOCHS = 40
    
    # Data generators
    print(">>> Building data generators...")
    
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True
    )
    
    val_test_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input
    )
    
    train_gen = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical"
    )
    
    val_gen = val_test_datagen.flow_from_directory(
        VAL_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical"
    )
    
    test_gen = val_test_datagen.flow_from_directory(
        TEST_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False
    )
    
    num_classes = train_gen.num_classes
    print(f"Number of classes (digits): {num_classes}")
    print("Classes:", train_gen.class_indices)
    
    # Save label mapping
    idx_to_class = {v: k for k, v in train_gen.class_indices.items()}
    with open("labels.json", "w") as f:
        json.dump(idx_to_class, f, indent=2)
    
    # Build model
    print(">>> Building MobileNetV2 model...")
    
    base_model = MobileNetV2(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        include_top=False,
        weights="imagenet"
    )
    
    base_model.trainable = False
    
    x = GlobalAveragePooling2D()(base_model.output)
    x = Dropout(0.2)(x)
    outputs = Dense(num_classes, activation="softmax")(x)
    
    model = Model(inputs=base_model.input, outputs=outputs)
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    
    model.summary()
    
    # Callbacks
    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True
        ),
        ModelCheckpoint(
            "best_digit_mobilenet_v2.h5",
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        )
    ]
    
    # Train
    print(">>> Starting training...")
    history = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen,
        callbacks=callbacks
    )
    
    # Evaluate
    print(">>> Evaluating on test set...")
    test_loss, test_acc = model.evaluate(test_gen)
    print(f"\nTest accuracy: {test_acc:.4f}, test loss: {test_loss:.4f}")
    
    # Save
    model.save("digit_mobilenet_v2.h5")
    print("Saved final model to digit_mobilenet_v2.h5")
    print("Saved best model to best_digit_mobilenet_v2.h5")
    print("Saved label mapping to labels.json")
    print(">>> Training complete")
    
    return model


# ============================================
# MAIN EXECUTION PIPELINE
# ============================================

def main():
    """
    Main execution pipeline: Detect digit → Map to action → Execute
    """
    print("\n" + "="*60)
    print("ROBOT ACTION MAPPER - DIGIT RECOGNITION SYSTEM")
    print("="*60 + "\n")
    
    # Option 1: Train new model (uncomment if needed)
    # model = train_digit_classifier()
    
    # Option 2: Load existing model
    try:
        model = load_model("digit_mobilenet_v2.h5")
        print("✅ Loaded trained digit classifier model\n")
    except:
        print("⚠️  No trained model found. Using OCR fallback.\n")
        model = None
    
    # Example: Process a test image
    test_image = "test_digit.jpg"  # Replace with your image path
    
    if os.path.exists(test_image):
        print(f"Processing image: {test_image}\n")
        
        # Method 1: CNN prediction
        if model is not None:
            detected_digit = predict_digit_cnn(test_image, model)
        else:
            # Method 2: OCR fallback
            detected_digit = predict_digit_ocr(test_image)
        
        # Map digit to robot action
        if detected_digit >= 0:
            action = robot_action_from_digit(detected_digit)
            execute_robot_action(action)
        else:
            print("❌ Could not detect valid digit (0-4)")
    else:
        print(f"⚠️  Test image not found: {test_image}")
        print("\nDemo: Testing all digit mappings...")
        print("-" * 60)
        
        for digit in range(5):
            action = robot_action_from_digit(digit)
            execute_robot_action(action)


# ============================================
# RASPBERRY PI GPIO TEMPLATE (OPTIONAL)
# ============================================

def raspberry_pi_gpio_example():
    """
    Example GPIO control code for Raspberry Pi
    Uncomment and modify for your motor driver setup
    """
    # import RPi.GPIO as GPIO
    # 
    # # Setup
    # GPIO.setmode(GPIO.BCM)
    # 
    # # Motor pins (adjust to your wiring)
    # LEFT_MOTOR_FWD = 17
    # LEFT_MOTOR_BWD = 27
    # RIGHT_MOTOR_FWD = 22
    # RIGHT_MOTOR_BWD = 23
    # ENABLE_LEFT = 24
    # ENABLE_RIGHT = 25
    # 
    # GPIO.setup([LEFT_MOTOR_FWD, LEFT_MOTOR_BWD, RIGHT_MOTOR_FWD, RIGHT_MOTOR_BWD], GPIO.OUT)
    # GPIO.setup([ENABLE_LEFT, ENABLE_RIGHT], GPIO.OUT)
    # 
    # # PWM setup
    # pwm_left = GPIO.PWM(ENABLE_LEFT, 1000)  # 1kHz frequency
    # pwm_right = GPIO.PWM(ENABLE_RIGHT, 1000)
    # pwm_left.start(0)
    # pwm_right.start(0)
    # 
    # def stop():
    #     pwm_left.ChangeDutyCycle(0)
    #     pwm_right.ChangeDutyCycle(0)
    # 
    # def move_forward(speed):
    #     GPIO.output(LEFT_MOTOR_FWD, GPIO.HIGH)
    #     GPIO.output(RIGHT_MOTOR_FWD, GPIO.HIGH)
    #     pwm_left.ChangeDutyCycle(speed)
    #     pwm_right.ChangeDutyCycle(speed)
    # 
    # def turn_left():
    #     GPIO.output(LEFT_MOTOR_FWD, GPIO.LOW)
    #     GPIO.output(RIGHT_MOTOR_FWD, GPIO.HIGH)
    #     pwm_left.ChangeDutyCycle(50)
    #     pwm_right.ChangeDutyCycle(50)
    
    pass


if __name__ == "__main__":
    main()