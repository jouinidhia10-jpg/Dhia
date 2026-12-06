import re
import sqlite3
from datetime import datetime
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

import cv2
from PIL import Image, ImageTk
import pytesseract
from ultralytics import YOLO

# إذا كنت على Windows ولم يجد Tesseract تلقائياً، فك التعليق وصحّح المسار:
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

CAPACITY = 30
FMT = "%Y-%m-%d %H:%M:%S"
CAR_CLASSES = [2, 5, 7]  # car, bus, truck

model = YOLO("yolov8n.pt")

db = sqlite3.connect("parking.db", check_same_thread=False)
db.execute(
    """
    CREATE TABLE IF NOT EXISTS pointage (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        plaque TEXT NOT NULL,
        entree TEXT NOT NULL,
        sortie TEXT,
        duree TEXT
    )
    """
)
db.commit()


def detect_car(frame):
    results = model(frame, verbose=False)[0]
    best_box = None
    best_area = 0
    for box in results.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        if cls_id in CAR_CLASSES and conf >= 0.4:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            area = max(0, x2 - x1) * max(0, y2 - y1)
            if area > best_area:
                best_area = area
                best_box = (x1, y1, x2, y2)
    return best_box


def find_plate(car_img):
    if car_img is None or car_img.size == 0:
        return None

    h_img, w_img = car_img.shape[:2]
    # اللوحة غالباً في النصف السفلي للسيارة
    y_start = int(h_img * 0.35)
    roi = car_img[y_start:h_img, 0:w_img]
    if roi.size == 0:
        roi = car_img

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    filtered = cv2.bilateralFilter(gray, 11, 17, 17)
    edges = cv2.Canny(filtered, 40, 180)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:15]

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        ratio = w / float(h) if h > 0 else 0
        if w >= 65 and h >= 18 and 2.2 <= ratio <= 6.2:
            pad_x = int(w * 0.05)
            pad_y = int(h * 0.12)
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(roi.shape[1], x + w + pad_x)
            y2 = min(roi.shape[0], y + h + pad_y)
            return roi[y1:y2, x1:x2]
    return None


def enhance_plate(plate_img):
    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    upscaled = cv2.resize(gray, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(upscaled)
    _, thresh = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh


def format_tunisian_plate(raw_text):
    nums = re.findall(r"\d+", raw_text)
    if len(nums) >= 2:
        left = nums[0][:3]
        right = nums[-1][:4]
        if left and right:
            return f"{left} تونس {right}"
    if nums:
        return " ".join(nums)
    return ""


def read_plate(plate_img):
    if plate_img is None or plate_img.size == 0:
        return ""
    processed = enhance_plate(plate_img)
    config = "--psm 7 -c tessedit_char_whitelist=0123456789"
    text = pytesseract.image_to_string(processed, config=config)
    return format_tunisian_plate(text)


class ParkingApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Parking Intelligent - Gestion des Entrées / Sorties")
        self.root.geometry("920x700")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.cap = None
        self.after_id = None
        self.current_frame = None
        self.frozen = False
        self.source_mode = "none"  # "camera" | "image" | "none"
        self.last_box = None
        self.plaque = ""
        self.frame_count = 0

        self._build_ui()
        self.refresh_table()

    def _build_ui(self):
        # شريط المؤشرات العلوية
        stats_frame = tk.Frame(self.root, padx=10, pady=8)
        stats_frame.pack(fill="x")

        self.lbl_occ = tk.Label(
            stats_frame,
            text="Véhicules présents : 0",
            font=("Arial", 12, "bold"),
            fg="#1e3a8a",
        )
        self.lbl_occ.pack(side="left", padx=10)

        self.lbl_free = tk.Label(
            stats_frame,
            text=f"Places disponibles : {CAPACITY} / {CAPACITY}",
            font=("Arial", 12, "bold"),
            fg="#15803d",
        )
        self.lbl_free.pack(side="left", padx=10)

        self.lbl_status = tk.Label(
            stats_frame,
            text="État : Prêt",
            font=("Arial", 11),
            fg="#4b5563",
        )
        self.lbl_status.pack(side="right", padx=10)

        # منطقة عرض الفيديو / الصورة
        self.video_label = tk.Label(self.root, bg="#111827", width=640, height=360)
        self.video_label.pack(padx=10, pady=5)

        # عرض اللوحة المكتشفة
        self.lbl_plate = tk.Label(
            self.root,
            text="Plaque : -",
            font=("Arial", 16, "bold"),
            fg="#111827",
        )
        self.lbl_plate.pack(pady=4)

        # أزرار التحكم
        btn_bar = tk.Frame(self.root)
        btn_bar.pack(pady=6)

        tk.Button(
            btn_bar,
            text="Démarrer Caméra",
            bg="#2563eb",
            fg="white",
            font=("Arial", 10, "bold"),
            padx=10,
            pady=4,
            command=self.start_camera,
        ).grid(row=0, column=0, padx=4)

        tk.Button(
            btn_bar,
            text="Charger image",
            bg="#4b5563",
            fg="white",
            font=("Arial", 10, "bold"),
            padx=10,
            pady=4,
            command=self.load_image,
        ).grid(row=0, column=1, padx=4)

        tk.Button(
            btn_bar,
            text="Capturer",
            bg="#0284c7",
            fg="white",
            font=("Arial", 10, "bold"),
            padx=10,
            pady=4,
            command=self.capture_frame,
        ).grid(row=0, column=2, padx=4)

        tk.Button(
            btn_bar,
            text="Pointer Entrée",
            bg="#16a34a",
            fg="white",
            font=("Arial", 10, "bold"),
            padx=10,
            pady=4,
            command=self.pointer_entree,
        ).grid(row=0, column=3, padx=4)

        tk.Button(
            btn_bar,
            text="Pointer Sortie",
            bg="#dc2626",
            fg="white",
            font=("Arial", 10, "bold"),
            padx=10,
            pady=4,
            command=self.pointer_sortie,
        ).grid(row=0, column=4, padx=4)

        # جدول سجل الدخول والخروج
        cols = ("id", "plaque", "entree", "sortie", "duree", "statut")
        self.tree = ttk.Treeview(self.root, columns=cols, show="headings", height=9)
        headings = {
            "id": ("ID", 50),
            "plaque": ("Plaque", 160),
            "entree": ("Entrée", 165),
            "sortie": ("Sortie", 165),
            "duree": ("Durée", 120),
            "statut": ("Statut", 110),
        }
        for col in cols:
            title, width = headings[col]
            self.tree.heading(col, text=title)
            self.tree.column(col, width=width, anchor="center")

        self.tree.pack(padx=10, pady=8, fill="both", expand=True)

    def _release_camera(self):
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def start_camera(self):
        self._release_camera()
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            self.cap = None
            messagebox.showerror("Erreur", "Impossible d'ouvrir la caméra.")
            return

        self.source_mode = "camera"
        self.frozen = False
        self.plaque = ""
        self.last_box = None
        self.lbl_plate.config(text="Plaque : -")
        self.lbl_status.config(text="État : Caméra active")
        self._camera_loop()

    def _camera_loop(self):
        if self.source_mode != "camera" or self.frozen or self.cap is None:
            return

        ok, frame = self.cap.read()
        if ok and frame is not None:
            self.current_frame = frame
            self.frame_count += 1
            if self.frame_count % 5 == 0:
                self.last_box = detect_car(frame)

            display = frame.copy()
            if self.last_box:
                x1, y1, x2, y2 = self.last_box
                cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 3)
            self._show_bgr(display)

        self.after_id = self.root.after(30, self._camera_loop)

    def load_image(self):
        path = filedialog.askopenfilename(
            title="Choisir une image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")],
        )
        if not path:
            return

        img = cv2.imread(path)
        if img is None:
            messagebox.showerror("Erreur", "Impossible de lire l'image sélectionnée.")
            return

        self._release_camera()
        self.source_mode = "image"
        self.current_frame = img
        self.frozen = True
        self.lbl_status.config(text="État : Image chargée")
        self._process_current_frame()

    def capture_frame(self):
        if self.current_frame is None:
            messagebox.showwarning("Info", "Démarrez la caméra ou chargez une image d'abord.")
            return

        self.frozen = True
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None
        self.lbl_status.config(text="État : Image capturée")
        self._process_current_frame()

    def _process_current_frame(self):
        frame = self.current_frame.copy()
        box = detect_car(frame)
        self.last_box = box
        self.plaque = ""

        if box:
            x1, y1, x2, y2 = box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
            car_crop = self.current_frame[y1:y2, x1:x2]
            plate_crop = find_plate(car_crop)
            if plate_crop is not None:
                self.plaque = read_plate(plate_crop)

        self._show_bgr(frame)
        self.lbl_plate.config(text=f"Plaque : {self.plaque or 'Non détectée'}")

    def _show_bgr(self, bgr):
        resized = cv2.resize(bgr, (640, 360))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        img_tk = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.video_label.configure(image=img_tk, width=640, height=360)
        self.video_label.image = img_tk

    def _resolve_plaque(self):
        plaque = self.plaque.strip()
        if not plaque:
            entered = simpledialog.askstring(
                "Saisie manuelle",
                "Plaque non lue automatiquement. Entrez la plaque (ex: 123 تونس 4567) :",
            )
            if not entered or not entered.strip():
                return ""
            plaque = entered.strip()
            self.plaque = plaque
            self.lbl_plate.config(text=f"Plaque : {self.plaque}")
        return plaque

    def _after_pointage(self):
        self.refresh_table()
        if self.source_mode == "camera" and self.cap is not None:
            self.plaque = ""
            self.last_box = None
            self.frozen = False
            self.lbl_plate.config(text="Plaque : -")
            self.lbl_status.config(text="État : Caméra active")
            self._camera_loop()
        else:
            self.lbl_status.config(text="État : Enregistré")

    def _current_occupancy(self):
        row = db.execute("SELECT COUNT(*) FROM pointage WHERE sortie IS NULL").fetchone()
        return row[0] if row else 0

    def pointer_entree(self):
        plaque = self._resolve_plaque()
        if not plaque:
            return

        if self._current_occupancy() >= CAPACITY:
            messagebox.showwarning("Parking complet", "Aucune place disponible dans le parking.")
            return

        existing = db.execute(
            "SELECT id FROM pointage WHERE plaque = ? AND sortie IS NULL",
            (plaque,),
        ).fetchone()
        if existing:
            messagebox.showwarning("Info", "Ce véhicule est déjà enregistré dans le parking.")
            return

        now_str = datetime.now().strftime(FMT)
        db.execute(
            "INSERT INTO pointage (plaque, entree) VALUES (?, ?)",
            (plaque, now_str),
        )
        db.commit()
        messagebox.showinfo("Entrée enregistrée", f"Entrée enregistrée pour {plaque} à {now_str}.")
        self._after_pointage()

    def pointer_sortie(self):
        plaque = self._resolve_plaque()
        if not plaque:
            return

        row = db.execute(
            "SELECT id, entree FROM pointage WHERE plaque = ? AND sortie IS NULL ORDER BY id DESC LIMIT 1",
            (plaque,),
        ).fetchone()
        if not row:
            messagebox.showwarning("Info", "Aucune entrée active trouvée pour cette plaque.")
            return

        pointage_id, entree_str = row
        now = datetime.now()
        entree_dt = datetime.strptime(entree_str, FMT)
        delta = now - entree_dt
        total_minutes = max(0, int(delta.total_seconds() // 60))
        duree_str = f"{total_minutes // 60}h {total_minutes % 60:02d}min"
        sortie_str = now.strftime(FMT)

        db.execute(
            "UPDATE pointage SET sortie = ?, duree = ? WHERE id = ?",
            (sortie_str, duree_str, pointage_id),
        )
        db.commit()
        messagebox.showinfo(
            "Sortie enregistrée",
            f"Sortie enregistrée pour {plaque}.\nDurée de stationnement : {duree_str}",
        )
        self._after_pointage()

    def refresh_table(self):
        for item in self.tree.get_children():
            self.tree.delete(item)

        rows = db.execute(
            "SELECT id, plaque, entree, sortie, duree FROM pointage ORDER BY id DESC"
        ).fetchall()

        active_count = 0
        for r_id, plaque, entree, sortie, duree in rows:
            if sortie is None:
                active_count += 1
                statut = "En cours"
            else:
                statut = "Terminé"
            self.tree.insert(
                "",
                "end",
                values=(r_id, plaque, entree, sortie or "-", duree or "-", statut),
            )

        free_places = max(0, CAPACITY - active_count)
        self.lbl_occ.config(text=f"Véhicules présents : {active_count}")
        self.lbl_free.config(text=f"Places disponibles : {free_places} / {CAPACITY}")

    def on_close(self):
        self._release_camera()
        db.close()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = ParkingApp(root)
    root.mainloop()