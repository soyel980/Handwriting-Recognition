import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

# -----------------------------------------------------
# Load Trained Model
# -----------------------------------------------------

model = tf.keras.models.load_model("best_emnist_model.keras")

# -----------------------------------------------------
# Character Mapping
# -----------------------------------------------------

characters = list(
    "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
)

# -----------------------------------------------------
# Read 28x28 Image
# -----------------------------------------------------

img = cv2.imread("digit.png", cv2.IMREAD_GRAYSCALE)

if img is None:
    print("Image not found!")
    exit()

# -----------------------------------------------------
# Check Image Size
# -----------------------------------------------------

if img.shape != (28, 28):
    print(f"Image size is {img.shape}. Expected (28, 28).")
    exit()

# -----------------------------------------------------
# Normalize
# -----------------------------------------------------

img = img.astype(np.float32) / 255.0

# -----------------------------------------------------
# Invert Image (White background → Black background)
# EMNIST uses white characters on a black background.
# -----------------------------------------------------

img = 1.0 - img

# -----------------------------------------------------
# Prepare for Prediction
# -----------------------------------------------------

input_image = img.reshape(1, 28, 28, 1)

# -----------------------------------------------------
# Predict
# -----------------------------------------------------

prediction = model.predict(input_image, verbose=0)[0]

predicted_index = np.argmax(prediction)
confidence = prediction[predicted_index] * 100

# -----------------------------------------------------
# Print Prediction
# -----------------------------------------------------

print("=" * 40)

if predicted_index < len(characters):
    print("Predicted Character :", characters[predicted_index])
else:
    print("Predicted Class :", predicted_index)

print(f"Confidence : {confidence:.2f}%")

print("=" * 40)

# -----------------------------------------------------
# Top 5 Predictions
# -----------------------------------------------------

print("\nTop 5 Predictions:\n")

top5 = prediction.argsort()[-5:][::-1]

for idx in top5:
    if idx < len(characters):
        print(f"{characters[idx]} : {prediction[idx] * 100:.2f}%")

# -----------------------------------------------------
# Display Image
# -----------------------------------------------------

plt.figure(figsize=(4,4))
plt.imshow(img, cmap="gray")

if predicted_index < len(characters):
    plt.title(f"Prediction: {characters[predicted_index]}")
else:
    plt.title(f"Prediction: {predicted_index}")

plt.axis("off")
plt.show()