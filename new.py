import cv2
import numpy as np
import tensorflow.lite as tflite   # or import tflite_runtime.interpreter as tflite

# === EDIT THESE 2 LINES ONLY ===
MODEL_PATH = "/home/rasahider/Documents/project/New/trained.tflite"   # ← change if filename different
LABELS = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']

# Load TFLite model
interpreter = tflite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
input_shape = input_details[0]['shape']

# Webcam (0 = default/laptop camera in VM)
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to capture frame")
        break

    # Preprocess: resize to model input size (usually 160x160 or 224x224)
    img = cv2.resize(frame, (input_shape[1], input_shape[2]))
    img = np.expand_dims(img, axis=0).astype(np.float32) / 255.0

    # Run inference
    interpreter.set_tensor(input_details[0]['index'], img)
    interpreter.invoke()

    # Get prediction
    output_data = interpreter.get_tensor(output_details[0]['index'])[0]
    pred_idx = np.argmax(output_data)
    confidence = output_data[pred_idx] * 100
    label = LABELS[pred_idx]

    # Show on frame
    text = f"{label} {confidence:.1f}%"
    cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow('Waste Classifier - Real-Time', frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
