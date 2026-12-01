import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam

# Path to your dataset
dataset_dir = 'archive/'

# Step 1: Data Loading (No Augmentation, Only Rescaling)
train_datagen = ImageDataGenerator(rescale=1./255)  # Only rescaling for training

valid_datagen = ImageDataGenerator(rescale=1./255)  # No augmentation for validation

test_datagen = ImageDataGenerator(rescale=1./255)   # No augmentation for testing

# Load data from directories
train_generator = train_datagen.flow_from_directory(
    os.path.join(dataset_dir, 'train'),
    target_size=(224, 224),  # Resize images to 224x224
    batch_size=32,
    class_mode='categorical',  # Multi-class classification
)

validation_generator = valid_datagen.flow_from_directory(
    os.path.join(dataset_dir, 'valid'),
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
)

test_generator = test_datagen.flow_from_directory(
    os.path.join(dataset_dir, 'test'),
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
)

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
    Dense(len(train_generator.class_indices), activation='softmax')  # Output layer for classification
])

# Step 3: Compile the Model
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Step 4: Training the Model
history = model.fit(
    train_generator,
    epochs=10,
    validation_data=validation_generator
)

# Step 5: Evaluate the Model
test_loss, test_acc = model.evaluate(test_generator)
print(f'Test accuracy: {test_acc}')

# Step 6: Save the Model
model.save("card_classifier_new.h5")
print("Model training completed and saved as card_classifier_new.h5.")
