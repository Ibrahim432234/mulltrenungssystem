"""
Müll-Klassifizierungsmodul mit Deep Learning
"""
import cv2
import numpy as np
import os
from typing import Tuple, Optional
from tensorflow import keras
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import WASTE_CATEGORIES, MODEL_INPUT_SIZE, MODEL_PATH, CONFIDENCE_THRESHOLD


class WasteClassifier:
    """Klassifiziert Müll in verschiedene Kategorien"""

    def __init__(self, model_path: str = MODEL_PATH):
        """
        Initialisiert den Klassifizierer

        Args:
            model_path: Pfad zum trainierten Modell
        """
        self.model_path = model_path
        self.model = None
        self.input_size = MODEL_INPUT_SIZE
        self.categories = WASTE_CATEGORIES
        self.confidence_threshold = CONFIDENCE_THRESHOLD

        # Modell laden, falls vorhanden
        if os.path.exists(model_path):
            self.load_model()
        else:
            print(f"Kein trainiertes Modell gefunden unter {model_path}")
            print("Verwende Regel-basierte Klassifikation als Fallback")

    def build_model(self, num_classes: int = 6) -> Sequential:
        """
        Erstellt ein CNN-Modell für die Müll-Klassifikation

        Args:
            num_classes: Anzahl der Müllkategorien

        Returns:
            Keras Sequential Model
        """
        model = Sequential([
            # Erste Convolutional Block
            Conv2D(32, (3, 3), activation='relu', input_shape=(self.input_size[0], self.input_size[1], 3)),
            BatchNormalization(),
            MaxPooling2D((2, 2)),

            # Zweite Convolutional Block
            Conv2D(64, (3, 3), activation='relu'),
            BatchNormalization(),
            MaxPooling2D((2, 2)),

            # Dritte Convolutional Block
            Conv2D(128, (3, 3), activation='relu'),
            BatchNormalization(),
            MaxPooling2D((2, 2)),

            # Vierte Convolutional Block
            Conv2D(256, (3, 3), activation='relu'),
            BatchNormalization(),
            MaxPooling2D((2, 2)),

            # Fully Connected Layers
            Flatten(),
            Dense(512, activation='relu'),
            Dropout(0.5),
            Dense(256, activation='relu'),
            Dropout(0.5),
            Dense(num_classes, activation='softmax')
        ])

        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        return model

    def load_model(self):
        """Lädt ein trainiertes Modell"""
        try:
            self.model = load_model(self.model_path)
            print(f"Modell erfolgreich geladen von {self.model_path}")
        except Exception as e:
            print(f"Fehler beim Laden des Modells: {e}")
            self.model = None

    def save_model(self):
        """Speichert das trainierte Modell"""
        if self.model is not None:
            os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
            self.model.save(self.model_path)
            print(f"Modell gespeichert unter {self.model_path}")

    def preprocess_for_prediction(self, image: np.ndarray) -> np.ndarray:
        """
        Bereitet ein Bild für die Vorhersage vor

        Args:
            image: Input-Bild

        Returns:
            Vorverarbeitetes Bild
        """
        # Größe anpassen
        resized = cv2.resize(image, self.input_size)

        # Normalisieren (0-1)
        normalized = resized.astype('float32') / 255.0

        # Batch-Dimension hinzufügen
        batched = np.expand_dims(normalized, axis=0)

        return batched

    def predict(self, image: np.ndarray) -> Tuple[str, float]:
        """
        Klassifiziert ein Objekt-Bild

        Args:
            image: Input-Bild des Objekts

        Returns:
            Tuple aus (Kategorie, Konfidenz)
        """
        if self.model is None:
            # Fallback auf regel-basierte Klassifikation
            return self._rule_based_classification(image)

        # Vorverarbeitung
        processed_image = self.preprocess_for_prediction(image)

        # Vorhersage
        predictions = self.model.predict(processed_image, verbose=0)
        class_idx = np.argmax(predictions[0])
        confidence = predictions[0][class_idx]

        # Kategorie ermitteln
        category = self.categories.get(class_idx, "Unbekannt")

        return category, float(confidence)

    def _rule_based_classification(self, image: np.ndarray) -> Tuple[str, float]:
        """
        Regel-basierte Klassifikation als Fallback (wenn kein ML-Modell vorhanden)

        Args:
            image: Input-Bild

        Returns:
            Tuple aus (Kategorie, Konfidenz)
        """
        # Farbanalyse
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        avg_hue = np.mean(hsv[:, :, 0])
        avg_saturation = np.mean(hsv[:, :, 1])
        avg_value = np.mean(hsv[:, :, 2])

        # Texturanalyse (Kantendichte)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])

        # Einfache Regeln basierend auf Farbe und Textur
        confidence = 0.5  # Niedrigere Konfidenz für Regel-basierte Klassifikation

        # Metall: hohe Helligkeit, niedrige Sättigung, hohe Kantendichte
        if avg_value > 150 and avg_saturation < 50 and edge_density > 0.1:
            return "Metall", confidence

        # Glas: hohe Helligkeit, moderate Sättigung
        elif avg_value > 140 and 30 < avg_saturation < 80:
            return "Glas", confidence

        # Plastik: bunte Farben, moderate bis hohe Sättigung
        elif avg_saturation > 80:
            return "Plastik", confidence

        # Papier: mittlere Helligkeit, niedrige Sättigung
        elif 100 < avg_value < 180 and avg_saturation < 60:
            return "Papier", confidence

        # Bio: grüne/braune Farbtöne
        elif (30 < avg_hue < 90) or (10 < avg_hue < 30):
            return "Bio", confidence

        # Standard: Restmüll
        else:
            return "Restmüll", confidence

    def train(self, training_data_dir: str, epochs: int = 50, batch_size: int = 32):
        """
        Trainiert das Modell mit Trainingsdaten

        Args:
            training_data_dir: Verzeichnis mit Trainingsbildern (unterteilt in Kategorien)
            epochs: Anzahl der Trainingsepochen
            batch_size: Batch-Größe
        """
        # Daten-Augmentierung
        datagen = ImageDataGenerator(
            rescale=1.0/255.0,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            validation_split=0.2
        )

        # Training Generator
        train_generator = datagen.flow_from_directory(
            training_data_dir,
            target_size=self.input_size,
            batch_size=batch_size,
            class_mode='categorical',
            subset='training'
        )

        # Validierungs Generator
        validation_generator = datagen.flow_from_directory(
            training_data_dir,
            target_size=self.input_size,
            batch_size=batch_size,
            class_mode='categorical',
            subset='validation'
        )

        # Modell erstellen
        num_classes = len(train_generator.class_indices)
        self.model = self.build_model(num_classes)

        # Training
        history = self.model.fit(
            train_generator,
            epochs=epochs,
            validation_data=validation_generator,
            verbose=1
        )

        # Modell speichern
        self.save_model()

        return history
