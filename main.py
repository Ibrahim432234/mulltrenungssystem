#!/usr/bin/env python3
"""
Mülltrennungssystem mit OpenCV
Haupteinstiegspunkt der Anwendung
"""
import tkinter as tk
import sys
import os

# Pfad zum src-Verzeichnis hinzufügen
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from gui.main_window import WasteSortingGUI


def main():
    """
    Hauptfunktion - Startet die GUI-Anwendung
    """
    print("=" * 60)
    print("Mülltrennungssystem mit OpenCV")
    print("=" * 60)
    print("Initialisiere Anwendung...")

    # Tkinter Root-Fenster erstellen
    root = tk.Tk()

    # GUI-Anwendung starten
    app = WasteSortingGUI(root)

    print("Anwendung gestartet!")
    print("=" * 60)

    # Event-Loop starten
    root.mainloop()


if __name__ == "__main__":
    main()
