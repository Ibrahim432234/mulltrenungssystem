"""
Hauptfenster GUI für das Mülltrennungssystem
"""
import tkinter as tk
from tkinter import ttk, messagebox
import cv2
from PIL import Image, ImageTk
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import (WINDOW_TITLE, CAMERA_INDEX, CAMERA_WIDTH, CAMERA_HEIGHT,
                           WASTE_CATEGORIES, CATEGORY_COLORS)
from utils.image_processing import ImageProcessor
from models.waste_classifier import WasteClassifier


class WasteSortingGUI:
    """GUI-Klasse für das Mülltrennungssystem"""

    def __init__(self, root):
        """
        Initialisiert die GUI

        Args:
            root: Tkinter Root-Fenster
        """
        self.root = root
        self.root.title(WINDOW_TITLE)
        self.root.geometry("1200x700")
        self.root.resizable(True, True)

        # Komponenten initialisieren
        self.camera = None
        self.is_running = False
        self.image_processor = ImageProcessor()
        self.classifier = WasteClassifier()

        # Statistiken
        self.stats = {category: 0 for category in WASTE_CATEGORIES.values()}

        # GUI-Elemente erstellen
        self.setup_ui()

        # Protokoll für Fenster schließen
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

    def setup_ui(self):
        """Erstellt die GUI-Elemente"""

        # Hauptframe
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # Video-Frame
        video_frame = ttk.LabelFrame(main_frame, text="Kamera-Feed", padding="5")
        video_frame.grid(row=0, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=5)

        self.video_label = ttk.Label(video_frame)
        self.video_label.pack()

        # Kontroll-Frame
        control_frame = ttk.LabelFrame(main_frame, text="Steuerung", padding="10")
        control_frame.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), pady=5, padx=5)

        # Start/Stop Button
        self.start_button = ttk.Button(control_frame, text="Kamera starten",
                                       command=self.toggle_camera, width=20)
        self.start_button.grid(row=0, column=0, padx=5, pady=5)

        # Screenshot Button
        self.screenshot_button = ttk.Button(control_frame, text="Screenshot",
                                           command=self.take_screenshot, width=20)
        self.screenshot_button.grid(row=0, column=1, padx=5, pady=5)

        # Statistik zurücksetzen
        self.reset_button = ttk.Button(control_frame, text="Statistik zurücksetzen",
                                      command=self.reset_stats, width=20)
        self.reset_button.grid(row=0, column=2, padx=5, pady=5)

        # Info-Frame
        info_frame = ttk.LabelFrame(main_frame, text="Erkennungsinformationen", padding="10")
        info_frame.grid(row=1, column=1, sticky=(tk.W, tk.E, tk.N, tk.S), pady=5, padx=5)

        # Aktuell erkannte Kategorie
        ttk.Label(info_frame, text="Erkannte Kategorie:", font=('Arial', 10, 'bold')).grid(row=0, column=0, sticky=tk.W, pady=2)
        self.category_label = ttk.Label(info_frame, text="Keine", font=('Arial', 12))
        self.category_label.grid(row=0, column=1, sticky=tk.W, pady=2)

        # Konfidenz
        ttk.Label(info_frame, text="Konfidenz:", font=('Arial', 10, 'bold')).grid(row=1, column=0, sticky=tk.W, pady=2)
        self.confidence_label = ttk.Label(info_frame, text="0%", font=('Arial', 12))
        self.confidence_label.grid(row=1, column=1, sticky=tk.W, pady=2)

        # Anzahl erkannter Objekte
        ttk.Label(info_frame, text="Erkannte Objekte:", font=('Arial', 10, 'bold')).grid(row=2, column=0, sticky=tk.W, pady=2)
        self.objects_label = ttk.Label(info_frame, text="0", font=('Arial', 12))
        self.objects_label.grid(row=2, column=1, sticky=tk.W, pady=2)

        # Statistik-Frame
        stats_frame = ttk.LabelFrame(main_frame, text="Statistik", padding="10")
        stats_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=5)

        # Statistik-Labels
        self.stats_labels = {}
        row = 0
        col = 0
        for category in WASTE_CATEGORIES.values():
            frame = ttk.Frame(stats_frame)
            frame.grid(row=row, column=col, padx=10, pady=5, sticky=tk.W)

            ttk.Label(frame, text=f"{category}:", font=('Arial', 9, 'bold')).pack(side=tk.LEFT)
            label = ttk.Label(frame, text="0", font=('Arial', 9))
            label.pack(side=tk.LEFT, padx=5)
            self.stats_labels[category] = label

            col += 1
            if col > 2:
                col = 0
                row += 1

        # Status-Bar
        self.status_bar = ttk.Label(main_frame, text="Bereit", relief=tk.SUNKEN, anchor=tk.W)
        self.status_bar.grid(row=3, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)

        # Grid-Gewichte konfigurieren
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(0, weight=1)

    def toggle_camera(self):
        """Startet oder stoppt die Kamera"""
        if not self.is_running:
            self.start_camera()
        else:
            self.stop_camera()

    def start_camera(self):
        """Startet die Kamera"""
        self.camera = cv2.VideoCapture(CAMERA_INDEX)
        if not self.camera.isOpened():
            messagebox.showerror("Fehler", "Kamera konnte nicht geöffnet werden!")
            return

        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

        self.is_running = True
        self.start_button.config(text="Kamera stoppen")
        self.status_bar.config(text="Kamera läuft...")
        self.update_frame()

    def stop_camera(self):
        """Stoppt die Kamera"""
        self.is_running = False
        if self.camera is not None:
            self.camera.release()
        self.start_button.config(text="Kamera starten")
        self.status_bar.config(text="Kamera gestoppt")

    def update_frame(self):
        """Aktualisiert das Kamera-Bild"""
        if not self.is_running:
            return

        ret, frame = self.camera.read()
        if ret:
            # Frame verarbeiten
            processed_frame = self.process_frame(frame)

            # In PIL-Format konvertieren
            frame_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            img_tk = ImageTk.PhotoImage(image=img)

            # Anzeigen
            self.video_label.img_tk = img_tk
            self.video_label.config(image=img_tk)

        # Nächstes Frame
        self.root.after(10, self.update_frame)

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Verarbeitet einen Frame und erkennt Objekte

        Args:
            frame: Input-Frame

        Returns:
            Verarbeiteter Frame mit Annotationen
        """
        # Bild vorverarbeiten
        preprocessed = self.image_processor.preprocess_image(frame)

        # Objekte erkennen
        detected_objects = self.image_processor.detect_objects(preprocessed, min_area=1000)

        # Anzahl der Objekte aktualisieren
        self.objects_label.config(text=str(len(detected_objects)))

        # Jedes Objekt klassifizieren und zeichnen
        for contour, bbox in detected_objects:
            # ROI extrahieren
            roi = self.image_processor.extract_object_roi(frame, bbox)

            if roi.size > 0:
                # Klassifizieren
                category, confidence = self.classifier.predict(roi)

                # Farbe für Kategorie
                color = CATEGORY_COLORS.get(category, (255, 255, 255))

                # Auf Frame zeichnen
                frame = self.image_processor.draw_detection(frame, bbox, category, color, confidence)

                # Info-Labels aktualisieren (nur für das größte Objekt)
                if len(detected_objects) > 0 and detected_objects[0] == (contour, bbox):
                    self.category_label.config(text=category)
                    self.confidence_label.config(text=f"{confidence:.1%}")

        return frame

    def take_screenshot(self):
        """Macht einen Screenshot des aktuellen Frames"""
        if self.camera is not None and self.is_running:
            ret, frame = self.camera.read()
            if ret:
                # Screenshot speichern
                screenshot_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'screenshots')
                os.makedirs(screenshot_dir, exist_ok=True)

                import time
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                filename = os.path.join(screenshot_dir, f"screenshot_{timestamp}.jpg")

                cv2.imwrite(filename, frame)
                self.status_bar.config(text=f"Screenshot gespeichert: {filename}")
                messagebox.showinfo("Erfolg", f"Screenshot gespeichert:\n{filename}")
        else:
            messagebox.showwarning("Warnung", "Kamera ist nicht aktiv!")

    def reset_stats(self):
        """Setzt die Statistik zurück"""
        self.stats = {category: 0 for category in WASTE_CATEGORIES.values()}
        for category, label in self.stats_labels.items():
            label.config(text="0")
        self.status_bar.config(text="Statistik zurückgesetzt")

    def on_closing(self):
        """Wird aufgerufen, wenn das Fenster geschlossen wird"""
        self.stop_camera()
        self.root.destroy()


def main():
    """Hauptfunktion"""
    root = tk.Tk()
    app = WasteSortingGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
