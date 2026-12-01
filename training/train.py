import os
import cv2 as cv
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam

# Step 1: Data Augmentation and Loading
datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    # horizontal_flip=True,
    fill_mode='nearest',
    validation_split=0.2
)

# Path to the single image folders
base_dir = 'data/card_images/'
augmented_dir = 'augmented_cards/'

# Loop over each card class
for class_name in os.listdir(base_dir):
    class_path = os.path.join(base_dir, class_name)
    augmented_class_path = os.path.join(augmented_dir, class_name)
    os.makedirs(augmented_class_path, exist_ok=True)

    for image_name in os.listdir(class_path):
        image_path = os.path.join(class_path, image_name)
        img = cv.imread(image_path)
        img = cv.resize(img, (224, 224))
        img = img.reshape((1, ) + img.shape)

        # Generate 10 augmented versions of the single image
        i = 0
        for batch in datagen.flow(img, batch_size=1, save_to_dir=augmented_class_path,
                                  save_prefix=class_name, save_format='jpg'):
            i += 1
            if i >= 10:  # Generate 10 augmented images
                break

# Verify dataset structure in the specified 'data/card_images/' directory
train_generator = datagen.flow_from_directory(
    'augmented_cards/',             # Directory containing folders for each class
    target_size=(224, 224),     # Resize images to 224x224
    batch_size=32,              # Number of images to process at a time
    class_mode='categorical',   # Output labels as one-hot encoded vectors
    subset='training'           # Use this generator for training
)

validation_generator = datagen.flow_from_directory(
    'augmented_cards/',             # Same directory
    target_size=(224, 224),     # Resize images to 224x224
    batch_size=32,              # Number of images to process at a time
    class_mode='categorical',   # One-hot encoded labels
    subset='validation'         # Use this generator for validation
)

# Retrieve class labels from the generator
class_indices = train_generator.class_indices
card_labels = list(class_indices.keys())
print("Detected classes:", card_labels)

# Step 2: Building the CNN Model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
    MaxPooling2D(2, 2),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(len(card_labels), activation='softmax')
])

# Step 3: Compile the Model
model.compile(
    optimizer=Adam(learning_rate=0.001),  # Optimizer for gradient updates
    loss='categorical_crossentropy',      # Loss function for multi-class classification
    metrics=['accuracy']                  # Metric to monitor during training
)

# Step 4: Training the Model
history = model.fit(
    train_generator,
    epochs=10,                           # Number of passes through the dataset
    validation_data=validation_generator
)

# Step 5: Save the Model
model.save("models/card_classifier.h5")
print("Model training completed and saved as models/card_classifier.h5.")
