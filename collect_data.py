#!/usr/bin/env python3
"""
Skript zum Sammeln von Trainingsdaten mit der Kamera
"""
import cv2
import os
import sys
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from config.config import TRAINING_DIR, WASTE_CATEGORIES, CAMERA_INDEX


def collect_training_data(category: str, num_images: int = 100):
    """
    Sammelt Trainingsbilder mit der Kamera

    Args:
        category: Müllkategorie
        num_images: Anzahl der zu sammelnden Bilder
    """
    # Prüfen, ob Kategorie gültig ist
    if category not in WASTE_CATEGORIES.values():
        print(f"Fehler: Ungültige Kategorie '{category}'")
        print(f"Gültige Kategorien: {', '.join(WASTE_CATEGORIES.values())}")
        return

    # Zielverzeichnis erstellen
    target_dir = os.path.join(TRAINING_DIR, category)
    os.makedirs(target_dir, exist_ok=True)

    # Kamera öffnen
    camera = cv2.VideoCapture(CAMERA_INDEX)
    if not camera.isOpened():
        print("Fehler: Kamera konnte nicht geöffnet werden!")
        return

    print("=" * 60)
    print(f"Sammle Trainingsbilder für Kategorie: {category}")
    print("=" * 60)
    print(f"Zielverzeichnis: {target_dir}")
    print(f"Anzahl Bilder: {num_images}")
    print("\nAnleitung:")
    print("  - Drücken Sie LEERTASTE, um ein Bild zu speichern")
    print("  - Drücken Sie 'q', um zu beenden")
    print("=" * 60)

    collected = 0

    while collected < num_images:
        ret, frame = camera.read()
        if not ret:
            print("Fehler beim Lesen des Frames!")
            break

        # Fortschritt anzeigen
        display_frame = frame.copy()
        text = f"Gesammelt: {collected}/{num_images} - LEERTASTE zum Speichern, 'q' zum Beenden"
        cv2.putText(display_frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                   0.7, (0, 255, 0), 2)

        # Anzeigen
        cv2.imshow(f"Datensammlung - {category}", display_frame)

        # Tasteneingabe
        key = cv2.waitKey(1) & 0xFF

        if key == ord(' '):
            # Bild speichern
            filename = os.path.join(target_dir, f"{category}_{collected:04d}.jpg")
            cv2.imwrite(filename, frame)
            collected += 1
            print(f"Gespeichert: {filename} ({collected}/{num_images})")

        elif key == ord('q'):
            print("\nAbgebrochen durch Benutzer")
            break

    # Aufräumen
    camera.release()
    cv2.destroyAllWindows()

    print("\n" + "=" * 60)
    print(f"Datensammlung abgeschlossen!")
    print(f"Gesammelte Bilder: {collected}")
    print(f"Gespeichert in: {target_dir}")
    print("=" * 60)


def main():
    """Hauptfunktion"""
    parser = argparse.ArgumentParser(description='Sammelt Trainingsbilder mit der Kamera')
    parser.add_argument('category', type=str, help='Müllkategorie (Plastik, Metall, Papier, Glas, Bio, Restmüll)')
    parser.add_argument('--num-images', type=int, default=100, help='Anzahl der zu sammelnden Bilder (default: 100)')
    parser.add_argument('--list-categories', action='store_true', help='Zeigt alle verfügbaren Kategorien an')

    args = parser.parse_args()

    if args.list_categories:
        print("Verfügbare Kategorien:")
        for idx, category in WASTE_CATEGORIES.items():
            print(f"  - {category}")
        return

    collect_training_data(args.category, args.num_images)


if __name__ == "__main__":
    main()
