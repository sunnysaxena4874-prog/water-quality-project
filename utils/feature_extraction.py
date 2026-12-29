import os
import cv2
import numpy as np
import joblib
from sklearn.model_selection import train_test_split

# Dataset folder
os.makedirs("dataset", exist_ok=True)

# Reproducible sample images
rng = np.random.default_rng(42)

for i in range(1, 4):
    # Create a sample 256x256 color image
    image = np.zeros((256, 256, 3), dtype=np.uint8)
    
    # Generate illustrative water-like textures
    base_color = [
        (180, 130, 70),
        (130, 170, 100),
        (190, 190, 140)
    ][i - 1]
    
    noise = rng.normal(0, 12, (256, 256, 3))
    image[:] = base_color
    image = np.clip(image.astype(float) + noise, 0, 255)
    image = image.astype(np.uint8)
    
    # Add subtle texture
    image = cv2.GaussianBlur(image, (3, 3), 0)
    
    # Save the generated image properly inside the dataset folder
    file_name = f"image{i}.jpg"
    file_path = os.path.join("dataset", file_name)
    cv2.imwrite(file_path, image)
    print(f"Saved: {file_path}")

    # Add subtle texture
    image = cv2.GaussianBlur(image, (3, 3), 0)



print("Sample image generation completed!")

def extract_features_from_image(filepath):
    try:
        # Read image
        img = cv2.imread(filepath)
        if img is None:
            raise ValueError("Invalid image file")
            
        # Resize to standard size for faster processing
        img = cv2.resize(img, (256, 256))
        
        # Denoising
        img = cv2.GaussianBlur(img, (5, 5), 0)
        
        # Convert to HSV to simulate different spectral bands for the demo
        hsv_img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        
        # Extract features (Mean and Std Dev for 3 channels)
        # This matches the 6 inputs our model expects: band1_mean, band2_mean...
        features = [
            np.mean(hsv_img[:,:,0]),
            np.mean(hsv_img[:,:,1]),
            np.mean(hsv_img[:,:,2]),
            np.std(hsv_img[:,:,0]),
            np.std(hsv_img[:,:,1]),
            np.std(hsv_img[:,:,2])
        ]
        return np.array(features).reshape(1, -1)
    except Exception as e:
        print(f"Error in feature extraction: {e}")
        return None

# Example usage
image_paths = [os.path.join("dataset", "image1.jpg"), os.path.join("dataset", "image2.jpg"), os.path.join("dataset", "image3.jpg")]
labels = [0, 1, 2]

# Extract features
features = []
for path in image_paths:
    features.append(extract_features_from_image(path))

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, random_state=42)