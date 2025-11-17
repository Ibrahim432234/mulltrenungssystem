"""
Konfigurationsdatei für das Mülltrennungssystem
"""
import os

# Projektpfade
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(BASE_DIR, 'data')
TRAINING_DIR = os.path.join(DATA_DIR, 'training')
TEST_DIR = os.path.join(DATA_DIR, 'test')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# Müllkategorien
WASTE_CATEGORIES = {
    0: 'Plastik',
    1: 'Metall',
    2: 'Papier',
    3: 'Glas',
    4: 'Bio',
    5: 'Restmüll'
}

# Farben für die Kategorien (BGR Format für OpenCV)
CATEGORY_COLORS = {
    'Plastik': (0, 255, 255),    # Gelb
    'Metall': (128, 128, 128),    # Grau
    'Papier': (255, 0, 0),        # Blau
    'Glas': (0, 255, 0),          # Grün
    'Bio': (0, 128, 0),           # Dunkelgrün
    'Restmüll': (0, 0, 0)         # Schwarz
}

# Kamera-Einstellungen
CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30

# Modell-Einstellungen
MODEL_INPUT_SIZE = (224, 224)
MODEL_PATH = os.path.join(MODELS_DIR, 'waste_classifier.h5')
CONFIDENCE_THRESHOLD = 0.6

# GUI-Einstellungen
WINDOW_TITLE = "Mülltrennungssystem mit OpenCV"
BUTTON_WIDTH = 20
BUTTON_HEIGHT = 2

# Bildverarbeitungs-Parameter
BLUR_KERNEL = (5, 5)
CANNY_THRESHOLD1 = 50
CANNY_THRESHOLD2 = 150
MIN_CONTOUR_AREA = 1000
