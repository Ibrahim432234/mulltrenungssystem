# Mülltrennungssystem mit OpenCV

Ein intelligentes Mülltrennungssystem, das mithilfe von Computer Vision und Machine Learning verschiedene Müllkategorien über die Laptop-Kamera erkennt und klassifiziert.

## Features

- **Echtzeit-Objekterkennung**: Erkennt Objekte in Echtzeit über die Laptop-Kamera
- **Müllklassifikation**: Klassifiziert Müll in 6 Kategorien:
  - Plastik
  - Metall
  - Papier
  - Glas
  - Bio
  - Restmüll
- **Machine Learning**: Nutzt ein CNN (Convolutional Neural Network) für präzise Klassifikation
- **Fallback-System**: Regel-basierte Klassifikation, wenn kein trainiertes Modell vorhanden ist
- **Benutzerfreundliche GUI**: Intuitive grafische Oberfläche mit Tkinter
- **Statistiken**: Zeigt Erkennungsstatistiken in Echtzeit an
- **Trainingsdaten-Tools**: Tools zum Sammeln eigener Trainingsdaten und Modelltraining

## Projektstruktur

```
mulltrenungssystem/
├── main.py                      # Haupteinstiegspunkt der Anwendung
├── train_model.py               # Skript zum Trainieren des Modells
├── collect_data.py              # Skript zum Sammeln von Trainingsdaten
├── requirements.txt             # Python-Abhängigkeiten
├── README.md                    # Diese Datei
│
├── src/                         # Quellcode-Verzeichnis
│   ├── config/                  # Konfigurationsdateien
│   │   ├── __init__.py
│   │   └── config.py           # Zentrale Konfiguration
│   │
│   ├── models/                  # Machine Learning Modelle
│   │   ├── __init__.py
│   │   └── waste_classifier.py # Müll-Klassifikationsmodell
│   │
│   ├── utils/                   # Utility-Module
│   │   ├── __init__.py
│   │   └── image_processing.py # Bildverarbeitung
│   │
│   └── gui/                     # GUI-Module
│       ├── __init__.py
│       └── main_window.py      # Hauptfenster
│
├── data/                        # Datenverzeichnis
│   ├── training/               # Trainingsdaten (nach Kategorien organisiert)
│   └── test/                   # Testdaten
│
├── models/                      # Trainierte Modelle
│   └── waste_classifier.h5     # Trainiertes CNN-Modell (nach Training)
│
└── docs/                        # Dokumentation
```

## Installation

### Voraussetzungen

- Python 3.8 oder höher
- Laptop mit Webcam
- Windows, macOS oder Linux

### Schritt 1: Repository klonen

```bash
git clone <repository-url>
cd mulltrenungssystem
```

### Schritt 2: Virtuelle Umgebung erstellen (empfohlen)

```bash
# Virtuelle Umgebung erstellen
python -m venv venv

# Virtuelle Umgebung aktivieren
# Auf Windows:
venv\Scripts\activate
# Auf macOS/Linux:
source venv/bin/activate
```

### Schritt 3: Abhängigkeiten installieren

```bash
pip install -r requirements.txt
```

## Verwendung

### Anwendung starten

```bash
python main.py
```

Die Anwendung öffnet ein GUI-Fenster mit folgenden Funktionen:

1. **Kamera starten/stoppen**: Startet oder stoppt den Kamera-Feed
2. **Screenshot**: Macht einen Screenshot des aktuellen Frames
3. **Statistik zurücksetzen**: Setzt die Erkennungsstatistiken zurück

### Erste Schritte

1. Starten Sie die Anwendung mit `python main.py`
2. Klicken Sie auf "Kamera starten"
3. Halten Sie ein Objekt vor die Kamera
4. Das System erkennt das Objekt automatisch und klassifiziert es
5. Die Erkennungsergebnisse werden in Echtzeit angezeigt

## Eigenes Modell trainieren

Das System kommt mit einer regel-basierten Klassifikation. Für bessere Ergebnisse können Sie Ihr eigenes Modell trainieren:

### Schritt 1: Trainingsdaten sammeln

Verwenden Sie das `collect_data.py` Skript, um Trainingsbilder zu sammeln:

```bash
# Zeige verfügbare Kategorien
python collect_data.py --list-categories

# Sammle 100 Bilder für Plastik
python collect_data.py Plastik --num-images 100

# Sammle Bilder für andere Kategorien
python collect_data.py Metall --num-images 100
python collect_data.py Papier --num-images 100
python collect_data.py Glas --num-images 100
python collect_data.py Bio --num-images 100
python collect_data.py Restmüll --num-images 100
```

**Anleitung beim Sammeln:**
- Drücken Sie LEERTASTE, um ein Bild zu speichern
- Drücken Sie 'q', um zu beenden
- Variieren Sie Winkel, Beleuchtung und Hintergründe für bessere Ergebnisse

### Schritt 2: Modell trainieren

```bash
# Standard-Training (50 Epochen)
python train_model.py

# Mit benutzerdefinierten Parametern
python train_model.py --epochs 100 --batch-size 32

# Nur Verzeichnisstruktur erstellen
python train_model.py --setup
```

### Schritt 3: Trainiertes Modell verwenden

Nach dem Training wird das Modell automatisch unter `models/waste_classifier.h5` gespeichert. Die Anwendung lädt es beim nächsten Start automatisch.

## Konfiguration

Die Konfiguration kann in `src/config/config.py` angepasst werden:

```python
# Kamera-Einstellungen
CAMERA_INDEX = 0              # Kamera-Index (0 für Standard-Webcam)
CAMERA_WIDTH = 640            # Kameraauflösung Breite
CAMERA_HEIGHT = 480           # Kameraauflösung Höhe

# Modell-Einstellungen
MODEL_INPUT_SIZE = (224, 224) # Eingabegröße für das Modell
CONFIDENCE_THRESHOLD = 0.6    # Mindest-Konfidenz für Klassifikation

# Bildverarbeitungs-Parameter
MIN_CONTOUR_AREA = 1000      # Minimale Objektgröße in Pixeln
```

## Technische Details

### Objekterkennung

Die Objekterkennung verwendet mehrere OpenCV-Techniken:

1. **Vorverarbeitung**: Gauß-Filter zur Rauschreduzierung
2. **Kantenerkennung**: Canny-Algorithmus zur Erkennung von Objektkanten
3. **Konturerkennung**: Findet zusammenhängende Objekte
4. **Filterung**: Entfernt zu kleine Objekte

### Klassifikation

Das System bietet zwei Klassifikationsmethoden:

#### 1. Machine Learning (CNN)
- Convolutional Neural Network mit 4 Conv-Blöcken
- Batch Normalization für stabile Training
- Dropout zur Vermeidung von Overfitting
- Softmax-Aktivierung für Wahrscheinlichkeitsverteilung

#### 2. Regel-basiert (Fallback)
- Farbanalyse (HSV-Farbraum)
- Texturanalyse (Kantendichte)
- Heuristische Regeln für jede Kategorie

### Verwendete Technologien

- **OpenCV**: Computer Vision und Bildverarbeitung
- **TensorFlow/Keras**: Deep Learning Framework
- **NumPy**: Numerische Berechnungen
- **Tkinter**: GUI-Framework
- **Pillow**: Bildverarbeitung für GUI
- **scikit-learn**: Machine Learning Utilities

## Troubleshooting

### Kamera wird nicht erkannt

```bash
# Testen Sie verschiedene Kamera-Indizes
# Ändern Sie CAMERA_INDEX in src/config/config.py
CAMERA_INDEX = 1  # oder 2, 3, etc.
```

### Modell lädt nicht

Überprüfen Sie, ob das Modell existiert:
```bash
ls -l models/waste_classifier.h5
```

Falls nicht vorhanden, sammeln Sie Trainingsdaten und trainieren Sie das Modell.

### Schlechte Erkennungsgenauigkeit

1. Sammeln Sie mehr Trainingsdaten (mindestens 200+ Bilder pro Kategorie)
2. Verbessern Sie die Bildqualität (gute Beleuchtung, verschiedene Winkel)
3. Erhöhen Sie die Anzahl der Trainingsepochen
4. Passen Sie die Modellarchitektur an

### Import-Fehler

```bash
# Stellen Sie sicher, dass alle Abhängigkeiten installiert sind
pip install -r requirements.txt --upgrade
```

## Performance-Tipps

1. **Beleuchtung**: Gute, gleichmäßige Beleuchtung verbessert die Erkennung
2. **Hintergrund**: Einfacher, kontrastreicher Hintergrund hilft bei der Objekterkennung
3. **Objektgröße**: Objekte sollten mindestens 10% des Bildschirms einnehmen
4. **Kameraqualität**: Höhere Auflösung verbessert die Klassifikationsgenauigkeit

## Erweiterungsmöglichkeiten

- Integration mit Robotik-Hardware für automatische Mülltrennung
- Mobile App-Version
- Cloud-basierte Modellverbesserung
- Mehrsprachige Unterstützung
- Export von Statistiken und Reports
- Integration mit Smart-Home-Systemen

## Lizenz

Dieses Projekt ist für Bildungszwecke erstellt.

## Kontakt & Support

Bei Fragen oder Problemen erstellen Sie bitte ein Issue im Repository.

## Danksagungen

- OpenCV Community
- TensorFlow/Keras Team
- Python Community

---

**Hinweis**: Dieses System ist für Bildungs- und Demonstrationszwecke konzipiert. Für produktive Anwendungen sollten größere Datensätze und umfangreicheres Training verwendet werden.
