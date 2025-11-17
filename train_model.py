#!/usr/bin/env python3
"""
Skript zum Trainieren des Müll-Klassifikationsmodells
"""
import os
import sys
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from models.waste_classifier import WasteClassifier
from config.config import TRAINING_DIR, WASTE_CATEGORIES


def create_training_structure():
    """
    Erstellt die Verzeichnisstruktur für Trainingsdaten
    """
    print("Erstelle Trainingsverzeichnisse...")

    for category in WASTE_CATEGORIES.values():
        category_dir = os.path.join(TRAINING_DIR, category)
        os.makedirs(category_dir, exist_ok=True)
        print(f"  - {category_dir}")

    print("\nVerzeichnisstruktur erstellt!")
    print("\nBitte fügen Sie Trainingsbilder in die entsprechenden Ordner ein:")
    print(f"  {TRAINING_DIR}/")
    for category in WASTE_CATEGORIES.values():
        print(f"    - {category}/")


def train_model(epochs: int = 50, batch_size: int = 32):
    """
    Trainiert das Modell mit den Trainingsdaten

    Args:
        epochs: Anzahl der Trainingsepochen
        batch_size: Batch-Größe
    """
    print("=" * 60)
    print("Müll-Klassifikationsmodell Training")
    print("=" * 60)

    # Prüfen, ob Trainingsdaten vorhanden sind
    if not os.path.exists(TRAINING_DIR):
        print(f"Fehler: Trainingsverzeichnis nicht gefunden: {TRAINING_DIR}")
        create_training_structure()
        return

    # Prüfen, ob Kategorien vorhanden sind
    categories = [d for d in os.listdir(TRAINING_DIR) if os.path.isdir(os.path.join(TRAINING_DIR, d))]
    if len(categories) == 0:
        print(f"Fehler: Keine Trainingskategorien gefunden in {TRAINING_DIR}")
        create_training_structure()
        return

    print(f"\nGefundene Kategorien: {', '.join(categories)}")

    # Anzahl der Bilder pro Kategorie zählen
    total_images = 0
    for category in categories:
        category_path = os.path.join(TRAINING_DIR, category)
        images = [f for f in os.listdir(category_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        print(f"  - {category}: {len(images)} Bilder")
        total_images += len(images)

    if total_images == 0:
        print("\nFehler: Keine Trainingsbilder gefunden!")
        print("Bitte fügen Sie Bilder in die Kategorieordner ein.")
        return

    print(f"\nGesamtanzahl Bilder: {total_images}")
    print(f"Epochen: {epochs}")
    print(f"Batch-Größe: {batch_size}")
    print("\nStarte Training...\n")

    # Klassifizierer erstellen und trainieren
    classifier = WasteClassifier()
    history = classifier.train(TRAINING_DIR, epochs=epochs, batch_size=batch_size)

    print("\n" + "=" * 60)
    print("Training abgeschlossen!")
    print("=" * 60)

    # Trainingsstatistiken anzeigen
    final_accuracy = history.history['accuracy'][-1]
    final_val_accuracy = history.history['val_accuracy'][-1]

    print(f"\nAbschließende Trainingsgenauigkeit: {final_accuracy:.2%}")
    print(f"Abschließende Validierungsgenauigkeit: {final_val_accuracy:.2%}")


def main():
    """Hauptfunktion"""
    parser = argparse.ArgumentParser(description='Trainiert das Müll-Klassifikationsmodell')
    parser.add_argument('--epochs', type=int, default=50, help='Anzahl der Trainingsepochen (default: 50)')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch-Größe (default: 32)')
    parser.add_argument('--setup', action='store_true', help='Erstellt nur die Verzeichnisstruktur')

    args = parser.parse_args()

    if args.setup:
        create_training_structure()
    else:
        train_model(epochs=args.epochs, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
