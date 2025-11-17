"""
Bildverarbeitungs-Utilities für das Mülltrennungssystem
"""
import cv2
import numpy as np
from typing import List, Tuple

class ImageProcessor:
    """Klasse für Bildverarbeitungsoperationen"""

    def __init__(self):
        """Initialisiert den ImageProcessor"""
        pass

    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Vorverarbeitung des Bildes für bessere Objekterkennung

        Args:
            image: Input-Bild

        Returns:
            Vorverarbeitetes Bild
        """
        # Rauschreduzierung
        blurred = cv2.GaussianBlur(image, (5, 5), 0)
        return blurred

    def detect_objects(self, image: np.ndarray, min_area: int = 1000) -> List[Tuple]:
        """
        Erkennt Objekte im Bild mittels Konturerkennung

        Args:
            image: Input-Bild
            min_area: Minimale Konturfläche

        Returns:
            Liste von (Kontur, Bounding Box) Tupeln
        """
        # Graustufen-Konvertierung
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Rauschreduzierung
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Kantenerkennung
        edges = cv2.Canny(blurred, 50, 150)

        # Morphologische Operationen zur Verbesserung der Konturen
        kernel = np.ones((5, 5), np.uint8)
        dilated = cv2.dilate(edges, kernel, iterations=2)
        eroded = cv2.erode(dilated, kernel, iterations=1)

        # Konturen finden
        contours, _ = cv2.findContours(eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Filtern nach Mindestgröße
        detected_objects = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > min_area:
                x, y, w, h = cv2.boundingRect(contour)
                detected_objects.append((contour, (x, y, w, h)))

        return detected_objects

    def extract_object_roi(self, image: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
        """
        Extrahiert den Region of Interest (ROI) eines Objekts

        Args:
            image: Input-Bild
            bbox: Bounding Box (x, y, w, h)

        Returns:
            Ausgeschnittenes Objekt-Bild
        """
        x, y, w, h = bbox
        roi = image[y:y+h, x:x+w]
        return roi

    def resize_image(self, image: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
        """
        Ändert die Größe eines Bildes

        Args:
            image: Input-Bild
            size: Zielgröße (width, height)

        Returns:
            Skaliertes Bild
        """
        return cv2.resize(image, size, interpolation=cv2.INTER_AREA)

    def draw_detection(self, image: np.ndarray, bbox: Tuple[int, int, int, int],
                      label: str, color: Tuple[int, int, int], confidence: float = None) -> np.ndarray:
        """
        Zeichnet eine Erkennung auf das Bild

        Args:
            image: Input-Bild
            bbox: Bounding Box (x, y, w, h)
            label: Klassenbezeichnung
            color: Farbe für die Bounding Box
            confidence: Konfidenzwert (optional)

        Returns:
            Bild mit gezeichneter Erkennung
        """
        x, y, w, h = bbox

        # Bounding Box zeichnen
        cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)

        # Label-Text vorbereiten
        if confidence is not None:
            text = f"{label}: {confidence:.2%}"
        else:
            text = label

        # Hintergrund für Text
        (text_width, text_height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(image, (x, y - text_height - 10), (x + text_width, y), color, -1)

        # Text zeichnen
        cv2.putText(image, text, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        return image

    def analyze_color_features(self, image: np.ndarray) -> dict:
        """
        Analysiert Farbmerkmale eines Bildes

        Args:
            image: Input-Bild

        Returns:
            Dictionary mit Farbmerkmalen
        """
        # Farbhistogramm berechnen
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        hist_h = cv2.calcHist([hsv], [0], None, [180], [0, 180])
        hist_s = cv2.calcHist([hsv], [1], None, [256], [0, 256])
        hist_v = cv2.calcHist([hsv], [2], None, [256], [0, 256])

        # Normalisieren
        hist_h = cv2.normalize(hist_h, hist_h).flatten()
        hist_s = cv2.normalize(hist_s, hist_s).flatten()
        hist_v = cv2.normalize(hist_v, hist_v).flatten()

        # Durchschnittliche Farbe berechnen
        avg_color = cv2.mean(image)[:3]

        return {
            'hue_histogram': hist_h,
            'saturation_histogram': hist_s,
            'value_histogram': hist_v,
            'average_color': avg_color
        }

    def enhance_image(self, image: np.ndarray) -> np.ndarray:
        """
        Verbessert die Bildqualität

        Args:
            image: Input-Bild

        Returns:
            Verbessertes Bild
        """
        # Kontrast und Helligkeit anpassen
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)

        # CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l = clahe.apply(l)

        # Kanäle zusammenführen
        enhanced = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)

        return enhanced
