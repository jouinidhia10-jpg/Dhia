import cv2, sqlite3, re
import tkinter as tk
from tkinter import ttk, simpledialog, messagebox, filedialog
from datetime import datetime
from PIL import Image, ImageTk
import pytesseract
from ultralytics import YOLO

# إذا Windows وما لقاش tesseract، فك التعليق وبدّل المسار:
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

model = YOLO("yolov8n.pt")  # يتحمّل وحدو أول مرة
CAR_CLASSES = [2, 5, 7]     # car, bus, truck

db = sqlite3.connect("parking.db")
db.execute("""CREATE TABLE IF NOT EXISTS pointage(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    plaque TEXT, entree TEXT, sortie TEXT, duree TEXT)""")
db.commit()

FMT = "%Y-%m-%d %H:%M:%S"


# ---------- Fonctionnalité 1 : détection voiture ----------
def detect_car(frame):
    res = model(frame, verbose=False)[0]
    best = None
    for b in res.boxes:
        if int(b.cls[0]) in CAR_CLASSES and float(b.conf[0]) > 0.4:
            x1, y1, x2, y2 = map(int, b.xyxy[0])
            if best is None or (x2 - x1) * (y2 - y1) > (best[2] - best[0]) * (best[3] - best[1]):
                best = (x1, y1, x2, y2)
    return best


# ---------- Fonctionnalité 2 : lecture plaque ----------
def find_plate(car_img):
    gray = cv2.cvtColor(car_img, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 11, 17, 17)
    edges = cv2.Canny(gray, 30, 200)
    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:15]
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if h > 0 and 2 < w / h < 6 and w > 60:
            return car_img[y:y + h, x:x + w]
    return None


def read_plate(plate_img):
    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    txt = pytesseract.image_to_string(th, config="--psm 7 -c tessedit_char_whitelist=0123456789")
    nums = re.findall(r"\d+", txt)
    if len(nums) >= 2:
        return f"{nums[0]} تونس {nums[-1]}"
    return " ".join(nums)


# ---------- Interface ----------
class App:
    def __init__(self, root):
        self.root = root
        root.title("Parking Intelligent")
        self.cap = None
        self.frame = None      # آخر صورة
        self.frozen = False    # بعد Capturer
        self.plaque = ""
        self.n = 0

        self.video = tk.Label(root, bg="black", width=80, height=22)
        self.video.pack(padx=10, pady=10)

        self.lbl = tk.Label(root, text="Plaque : -", font=("Arial", 16, "bold"))
        self.lbl.pack()

        bar = tk.Frame(root)
        bar.pack(pady=8)
        tk.Button(bar, text="Démarrer Caméra", bg="#2563eb", fg="white", command=self.start_cam).grid(row=0, column=0, padx=4)
        tk.Button(bar, text="Charger image", command=self.load_img).grid(row=0, column=1, padx=4)
        tk.Button(bar, text="Capturer", command=self.capture).grid(row=0, column=2, padx=4)
        tk.Button(bar, text="Pointer Entrée", bg="#16a34a", fg="white", command=self.entree).grid(row=0, column=3, padx=4)
        tk.Button(bar, text="Pointer Sortie", bg="#dc2626", fg="white", command=self.sortie).grid(row=0, column=4, padx=4)

        cols = ("id", "plaque", "entree", "sortie", "duree", "statut")
        self.tree = ttk.Treeview(root, columns=cols, show="headings", height=8)
        for c in cols:
            self.tree.heading(c, text=c.capitalize())
            self.tree.column(c, width=130 if c != "id" else 40)
        self.tree.pack(padx=10, pady=10, fill="x")
        self.refresh()

    # --- caméra ---
    def start_cam(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Erreur", "Caméra introuvable")
            return
        self.frozen = False
        self.loop()

    def loop(self):
        if self.cap is None or self.frozen:
            return
        ok, frame = self.cap.read()
        if ok:
            self.frame = frame
            self.n += 1
            if self.n % 5 == 0:  # كشف كل 5 صور باش ما يتقلش
                self.box = detect_car(frame)
            show = frame.copy()
            box = getattr(self, "box", None)
            if box:
                cv2.rectangle(show, box[:2], box[2:], (0, 255, 0), 3)
            self.show(show)
        self.root.after(30, self.loop)

    def show(self, bgr):
        bgr = cv2.resize(bgr, (640, 360))
        img = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        self.video.configure(image=img, width=640, height=360)
        self.video.image = img

    def load_img(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png")])
        if path:
            self.frame = cv2.imread(path)
            self.frozen = True
            self.process()

    def capture(self):
        if self.frame is None:
            messagebox.showwarning("Info", "Démarre la caméra d'abord")
            return
        self.frozen = True
        self.process()

    def process(self):
        frame = self.frame.copy()
        box = detect_car(frame)
        self.plaque = ""
        if box:
            cv2.rectangle(frame, box[:2], box[2:], (0, 255, 0), 3)
            car = self.frame[box[1]:box[3], box[0]:box[2]]
            plate = find_plate(car)
            if plate is not None:
                self.plaque = read_plate(plate)
        self.show(frame)
        self.lbl.config(text=f"Plaque : {self.plaque or 'non détectée'}")

    def get_plaque(self):
        if not self.plaque:
            self.plaque = simpledialog.askstring("Plaque", "OCR فشل، دخّل النمرة يدوياً (مثال: 123 تونس 4567):") or ""
            self.lbl.config(text=f"Plaque : {self.plaque or '-'}")
        return self.plaque.strip()

    def resume(self):
        self.plaque = ""
        self.lbl.config(text="Plaque : -")
        if self.cap:
            self.frozen = False
            self.loop()

    # --- Fonctionnalité 3 : pointage ---
    def entree(self):
        p = self.get_plaque()
        if not p:
            return
        deja = db.execute("SELECT 1 FROM pointage WHERE plaque=? AND sortie IS NULL", (p,)).fetchone()
        if deja:
            messagebox.showwarning("Info", "Véhicule déjà enregistré dans le parking")
            return
        db.execute("INSERT INTO pointage(plaque, entree) VALUES(?,?)", (p, datetime.now().strftime(FMT)))
        db.commit()
        self.refresh()
        self.resume()

    def sortie(self):
        p = self.get_plaque()
        if not p:
            return
        row = db.execute("SELECT id, entree FROM pointage WHERE plaque=? AND sortie IS NULL ORDER BY id DESC", (p,)).fetchone()
        if not row:
            messagebox.showwarning("Info", "Aucune entrée trouvée pour cette plaque")
            return
        now = datetime.now()
        d = now - datetime.strptime(row[1], FMT)
        m = int(d.total_seconds() // 60)
        duree = f"{m // 60}h {m % 60}min"
        db.execute("UPDATE pointage SET sortie=?, duree=? WHERE id=?", (now.strftime(FMT), duree, row[0]))
        db.commit()
        self.refresh()
        self.resume()

    def refresh(self):
        self.tree.delete(*self.tree.get_children())
        for r in db.execute("SELECT * FROM pointage ORDER BY id DESC"):
            statut = "Terminé" if r[3] else "En cours"
            self.tree.insert("", "end", values=(r[0], r[1], r[2], r[3] or "-", r[4] or "-", statut))


root = tk.Tk()
App(root)
root.mainloop()
