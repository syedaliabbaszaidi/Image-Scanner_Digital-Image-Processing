"""Smart Document Scanner with OCR - desktop application (Tkinter).

Run:  python app.py

1. Open a photo. The page is found automatically (green outline).
2. If the outline is wrong, drag the red corner points. The page is re-straightened.
3. Pick an enhancement mode, click "Extract text" for the page text.
4. Click "Select equation", drag a box around one printed equation on the
   straightened page, then click "Read equation" to get LaTeX.
5. "Save" writes the scan (PNG and PDF), the text and the equations.
"""
import os
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from docscan import DocumentScanner
from docscan.export import save_outputs
from docscan.math_ocr import MathRecognizer, render_latex
from docscan.ocr import extract_text
from docscan.scanner import MODES, draw_overlay

CANVAS_W, CANVAS_H = 760, 700
HANDLE = 14                                   # pixel radius for grabbing a corner


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Smart Document Scanner with OCR")
        self.geometry("1280x780")
        self.scanner, self.math = DocumentScanner(), MathRecognizer()
        self.image = None            # original photo (BGR)
        self.result = None           # ScanResult
        self.path = None
        self.view = tk.StringVar(value="original")
        self.mode = tk.StringVar(value="gray")
        self.scale = 1.0             # canvas pixels per image pixel
        self.selecting = False
        self.selection = None        # (x0, y0, x1, y1) in straightened-page pixels
        self.drag_corner = None
        self.equations = []
        self.tk_image = None
        self.tk_preview = None
        self.jobs = queue.Queue()
        self._build()
        self.after(100, self._poll)

    # ------------------------------------------------------------ layout
    def _build(self):
        bar = ttk.Frame(self, padding=6)
        bar.pack(fill="x")
        ttk.Button(bar, text="Open image", command=self.open_image).pack(side="left")
        ttk.Button(bar, text="Detect page again", command=self.redetect).pack(side="left", padx=4)
        ttk.Label(bar, text="  Mode:").pack(side="left")
        box = ttk.Combobox(bar, textvariable=self.mode, values=MODES, width=9, state="readonly")
        box.pack(side="left")
        box.bind("<<ComboboxSelected>>", lambda e: self.change_mode())
        ttk.Label(bar, text="   View:").pack(side="left")
        for text, val in (("Original + corners", "original"), ("Edges", "edges"), ("Straightened", "scan")):
            ttk.Radiobutton(bar, text=text, value=val, variable=self.view, command=self.show).pack(side="left", padx=2)
        ttk.Button(bar, text="Save", command=self.save).pack(side="right")

        main = ttk.PanedWindow(self, orient="horizontal")
        main.pack(fill="both", expand=True, padx=6, pady=4)
        left = ttk.Frame(main)
        self.canvas = tk.Canvas(left, width=CANVAS_W, height=CANVAS_H, bg="#444")
        self.canvas.pack(fill="both", expand=True)
        for ev, fn in (("<ButtonPress-1>", self.on_press), ("<B1-Motion>", self.on_drag),
                       ("<ButtonRelease-1>", self.on_release)):
            self.canvas.bind(ev, fn)
        main.add(left, weight=3)

        right = ttk.Frame(main, padding=(8, 0))
        main.add(right, weight=2)
        row = ttk.Frame(right)
        row.pack(fill="x")
        ttk.Label(row, text="Page text", font=("", 11, "bold")).pack(side="left")
        ttk.Button(row, text="Extract text", command=self.run_text).pack(side="right")
        self.text = tk.Text(right, height=14, wrap="word")
        self.text.pack(fill="both", expand=True, pady=(2, 8))

        row = ttk.Frame(right)
        row.pack(fill="x")
        ttk.Label(row, text="Equation (LaTeX)", font=("", 11, "bold")).pack(side="left")
        ttk.Button(row, text="Read equation", command=self.run_math).pack(side="right")
        self.select_btn = ttk.Button(row, text="Select equation", command=self.start_select)
        self.select_btn.pack(side="right", padx=4)
        self.latex = tk.StringVar()
        ttk.Entry(right, textvariable=self.latex).pack(fill="x", pady=(2, 4))
        self.preview = ttk.Label(right, text="(preview appears here)", anchor="center", relief="sunken")
        self.preview.pack(fill="x", ipady=18)
        row = ttk.Frame(right)
        row.pack(fill="x", pady=4)
        ttk.Button(row, text="Add to list", command=self.add_equation).pack(side="left")
        ttk.Button(row, text="Copy LaTeX", command=self.copy_latex).pack(side="left", padx=4)
        self.eq_list = tk.Listbox(right, height=4)
        self.eq_list.pack(fill="x")
        ttk.Label(right, text="Always check the LaTeX: the model can make mistakes.",
                  foreground="#555").pack(anchor="w", pady=(4, 0))

        self.status = tk.StringVar(value="Open a photo of a document to start.")
        ttk.Label(self, textvariable=self.status, relief="sunken", anchor="w", padding=3).pack(fill="x", side="bottom")

    # ------------------------------------------------------ background jobs
    def run_async(self, work, done, message):
        self.status.set(message)
        self.config(cursor="watch")

        def target():
            try:
                self.jobs.put((done, work(), None))
            except Exception as e:                      # shown to the user in _poll
                self.jobs.put((done, None, e))
        threading.Thread(target=target, daemon=True).start()

    def _poll(self):
        try:
            while True:
                done, value, error = self.jobs.get_nowait()
                self.config(cursor="")
                if error:
                    self.status.set("Error: " + str(error))
                    messagebox.showerror("Error", str(error))
                else:
                    done(value)
        except queue.Empty:
            pass
        self.after(100, self._poll)

    # ---------------------------------------------------------- actions
    def open_image(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"), ("All", "*.*")])
        if not path:
            return
        img = cv2.imread(path)
        if img is None:
            messagebox.showerror("Error", "This file could not be opened as an image.")
            return
        self.image, self.path, self.selection = img, path, None
        self.text.delete("1.0", "end")
        self.latex.set("")
        self.equations.clear()
        self.eq_list.delete(0, "end")
        self.view.set("original")
        self.process(None)

    def redetect(self):
        if self.image is not None:
            self.process(None)

    def process(self, corners):
        img, mode = self.image, self.mode.get()
        self.run_async(lambda: self.scanner.process(img, corners, mode), self._processed, "Processing...")

    def _processed(self, res):
        self.result = res
        self.selection = None
        if res.detected:
            self.status.set(f"Page found ({res.method}). Drag the red points if the outline is wrong.")
        else:
            self.status.set("Page not found. Drag the four red points onto the page corners.")
        self.show()

    def change_mode(self):
        if self.result is None:
            return
        res, mode = self.result, self.mode.get()
        self.run_async(lambda: self.scanner.re_enhance(res, mode), lambda r: self.show(), "Enhancing...")

    def run_text(self):
        if self.result is None:
            return messagebox.showinfo("Scanner", "Open an image first.")
        page = self.result.enhanced
        self.run_async(lambda: extract_text(page), self._text_done, "Reading text (Tesseract)...")

    def _text_done(self, text):
        self.text.delete("1.0", "end")
        self.text.insert("1.0", text)
        self.status.set(f"Text extracted: {len(text.split())} words.")

    def start_select(self):
        if self.result is None:
            return messagebox.showinfo("Scanner", "Open an image first.")
        self.view.set("scan")
        self.selecting = True
        self.show()
        self.status.set("Drag a box around one equation on the straightened page.")

    def run_math(self):
        if self.result is None or self.selection is None:
            return messagebox.showinfo("Scanner", "Click 'Select equation' and drag a box around an equation first.")
        if not MathRecognizer.available():
            return messagebox.showerror("pix2tex missing", "Install it with:  pip install pix2tex")
        x0, y0, x1, y1 = self.selection
        crop = self.result.enhanced[y0:y1, x0:x1].copy()
        first = self.math._model is None
        msg = "Reading equation (first use downloads about 115 MB of model files)..." if first else "Reading equation..."
        self.run_async(lambda: self.math.recognize(crop), self._math_done, msg)

    def _math_done(self, latex):
        self.latex.set(latex)
        img = render_latex(latex)
        if img is None:
            self.preview.config(image="", text="(preview not available for this expression)")
        else:
            h, w = img.shape[:2]
            f = min(1.0, 70 / h, 420 / w)
            img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            self.tk_preview = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
            self.preview.config(image=self.tk_preview, text="")
        self.status.set("Equation read. Compare the preview with the page and correct the LaTeX if needed.")

    def add_equation(self):
        if self.latex.get().strip():
            self.equations.append(self.latex.get().strip())
            self.eq_list.insert("end", self.equations[-1])

    def copy_latex(self):
        self.clipboard_clear()
        self.clipboard_append(self.latex.get())
        self.status.set("LaTeX copied to the clipboard.")

    def save(self):
        if self.result is None:
            return messagebox.showinfo("Scanner", "Nothing to save yet.")
        folder = filedialog.askdirectory(title="Choose a folder for the results")
        if not folder:
            return
        stem = os.path.splitext(os.path.basename(self.path))[0]
        paths = save_outputs(folder, stem, self.result.enhanced, self.text.get("1.0", "end").strip(), self.equations)
        self.status.set("Saved " + ", ".join(os.path.basename(p) for p in paths.values()))
        messagebox.showinfo("Saved", "Saved in:\n" + folder + "\n\n" + "\n".join(os.path.basename(p) for p in paths.values()))

    # ----------------------------------------------------------- drawing
    def current_image(self):
        r = self.result
        if self.view.get() == "edges" and r.edges is not None:
            return r.edges
        if self.view.get() == "scan":
            return r.enhanced
        return r.original

    def show(self):
        self.canvas.delete("all")
        if self.result is None:
            return
        img = self.current_image()
        h, w = img.shape[:2]
        self.scale = min(CANVAS_W / w, CANVAS_H / h, 1.0) if self.view.get() != "edges" else min(CANVAS_W / w, CANVAS_H / h)
        if self.view.get() == "edges":      # edge map is small; show it at the photo's size ratio
            self.scale = min(CANVAS_W / w, CANVAS_H / h)
        shown = cv2.resize(img, (int(w * self.scale), int(h * self.scale)), interpolation=cv2.INTER_AREA)
        shown = cv2.cvtColor(shown, cv2.COLOR_GRAY2RGB) if shown.ndim == 2 else cv2.cvtColor(shown, cv2.COLOR_BGR2RGB)
        self.tk_image = ImageTk.PhotoImage(Image.fromarray(shown))
        self.canvas.create_image(0, 0, image=self.tk_image, anchor="nw")
        if self.view.get() == "original":
            pts = self.result.corners * self.scale
            self.canvas.create_polygon(*pts.ravel().tolist(), outline="#00cc00", fill="", width=2)
            for x, y in pts:
                self.canvas.create_oval(x - 6, y - 6, x + 6, y + 6, fill="red", outline="white")
        if self.view.get() == "scan" and self.selection:
            x0, y0, x1, y1 = (v * self.scale for v in self.selection)
            self.canvas.create_rectangle(x0, y0, x1, y1, outline="#ff8800", width=2)

    # ------------------------------------------------------ mouse events
    def on_press(self, e):
        if self.result is None:
            return
        if self.view.get() == "original":
            pts = self.result.corners * self.scale
            d = np.hypot(pts[:, 0] - e.x, pts[:, 1] - e.y)
            if d.min() <= HANDLE:
                self.drag_corner = int(d.argmin())
        elif self.view.get() == "scan" and self.selecting:
            self.sel_start = (e.x, e.y)
            self.selection = None

    def on_drag(self, e):
        if self.result is None:
            return
        if self.drag_corner is not None:
            h, w = self.result.original.shape[:2]
            self.result.corners[self.drag_corner] = [min(max(e.x / self.scale, 0), w - 1), min(max(e.y / self.scale, 0), h - 1)]
            self.show()
        elif self.selecting and self.view.get() == "scan":
            x0, y0 = self.sel_start
            self.canvas.delete("sel")
            self.canvas.create_rectangle(x0, y0, e.x, e.y, outline="#ff8800", width=2, tags="sel")

    def on_release(self, e):
        if self.drag_corner is not None:
            self.drag_corner = None
            self.process(self.result.corners.copy())
        elif self.selecting and self.view.get() == "scan":
            h, w = self.result.enhanced.shape[:2]
            x0, y0 = self.sel_start
            xa, xb = sorted((x0, e.x))
            ya, yb = sorted((y0, e.y))
            box = [int(v / self.scale) for v in (xa, ya, xb, yb)]
            box = [max(0, box[0]), max(0, box[1]), min(w, box[2]), min(h, box[3])]
            self.selecting = False
            if box[2] - box[0] < 15 or box[3] - box[1] < 10:
                self.status.set("Selection too small. Click 'Select equation' and try again.")
                self.selection = None
            else:
                self.selection = tuple(box)
                self.status.set("Equation area selected. Click 'Read equation'.")
            self.show()


if __name__ == "__main__":
    App().mainloop()
