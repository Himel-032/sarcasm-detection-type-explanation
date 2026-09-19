import os
import sys
import threading
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext

# Ensure src is in python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.pipeline import ExplainableSarcasmPipeline

class SarcasmDetectionGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Explainable Sarcasm Detection System — 3-Stage Pipeline")
        self.root.geometry("960x780")
        self.root.minsize(850, 650)
        
        # Color Palette & Styling
        self.bg_color = "#f4f6f9"
        self.card_bg = "#ffffff"
        self.primary_color = "#2563eb"  # Modern Royal Blue
        self.accent_green = "#16a34a"
        self.accent_red = "#dc2626"
        self.text_dark = "#1e293b"
        self.text_muted = "#64748b"
        self.border_color = "#e2e8f0"
        
        self.root.configure(bg=self.bg_color)
        
        # Initialize Pipeline holder
        self.pipeline = None
        self.history = []
        
        self._setup_styles()
        self._build_ui()
        
        # Load models in a background thread so UI doesn't freeze on start
        self._load_pipeline_async()

    def _setup_styles(self):
        style = ttk.Style()
        style.theme_use('clam')
        
        style.configure("TLabel", background=self.card_bg, foreground=self.text_dark, font=("Segoe UI", 10))
        style.configure("Header.TLabel", background=self.bg_color, foreground=self.text_dark, font=("Segoe UI", 16, "bold"))
        style.configure("SubHeader.TLabel", background=self.bg_color, foreground=self.text_muted, font=("Segoe UI", 10))
        style.configure("CardTitle.TLabel", background=self.card_bg, foreground=self.text_dark, font=("Segoe UI", 11, "bold"))
        
        style.configure("Primary.TButton", font=("Segoe UI", 11, "bold"), background=self.primary_color, foreground="white", borderwidth=0, padding=8)
        style.map("Primary.TButton", background=[("active", "#1d4ed8"), ("disabled", "#94a3b8")])
        
        style.configure("Secondary.TButton", font=("Segoe UI", 10), background="#f1f5f9", foreground=self.text_dark, borderwidth=1, padding=6)
        style.map("Secondary.TButton", background=[("active", "#e2e8f0")])

    def _build_ui(self):
        # 1. Header Frame
        header_frame = tk.Frame(self.root, bg=self.bg_color, padx=20, pady=12)
        header_frame.pack(fill="x")
        
        title_lbl = ttk.Label(header_frame, text="Three-Stage Explainable Sarcasm Detector", style="Header.TLabel")
        title_lbl.pack(anchor="w")
        
        sub_lbl = ttk.Label(header_frame, text="Stage 1: Binary Detection  |  Stage 2: Type Classification  |  Stage 3: Grounded Explanation", style="SubHeader.TLabel")
        sub_lbl.pack(anchor="w", pady=(2, 0))

        # Main Scrollable / Split Area
        main_container = tk.Frame(self.root, bg=self.bg_color, padx=20, pady=5)
        main_container.pack(fill="both", expand=True)

        # Left Column: Input and Configuration
        left_frame = tk.Frame(main_container, bg=self.card_bg, relief="flat", highlightbackground=self.border_color, highlightthickness=1, padx=16, pady=16)
        left_frame.pack(side="left", fill="both", expand=True, padx=(0, 10))

        input_title = ttk.Label(left_frame, text="Input Social Media Text", style="CardTitle.TLabel")
        input_title.pack(anchor="w", pady=(0, 6))

        self.input_text = scrolledtext.ScrolledText(left_frame, wrap=tk.WORD, font=("Segoe UI", 11), height=5, relief="solid", bd=1)
        self.input_text.pack(fill="x", pady=(0, 10))
        self.input_text.bind("<Return>", self._on_enter_pressed)

        # Quick Example Samples
        sample_frame = tk.Frame(left_frame, bg=self.card_bg)
        sample_frame.pack(fill="x", pady=(0, 12))
        
        ttk.Label(sample_frame, text="Quick Samples:", font=("Segoe UI", 9, "bold")).pack(side="left", padx=(0, 6))
        
        samples = [
            ("Laptop Crash", "Oh wonderful, my laptop crashed right before I submitted my assignment."),
            ("Long Meeting", "Yeah, because another 5-hour meeting is exactly what I wanted today."),
            ("Exam Passed", "I passed my final exam today.")
        ]
        for name, text in samples:
            btn = ttk.Button(sample_frame, text=name, style="Secondary.TButton", command=lambda t=text: self._set_sample(t))
            btn.pack(side="left", padx=3)

        # Threshold Slider & Options
        options_frame = tk.Frame(left_frame, bg=self.card_bg)
        options_frame.pack(fill="x", pady=(0, 14))

        thresh_label_frame = tk.Frame(options_frame, bg=self.card_bg)
        thresh_label_frame.pack(fill="x")
        ttk.Label(thresh_label_frame, text="Detection Threshold:", font=("Segoe UI", 9, "bold")).pack(side="left")
        self.thresh_val_lbl = ttk.Label(thresh_label_frame, text="0.50", font=("Segoe UI", 9, "bold"), foreground=self.primary_color)
        self.thresh_val_lbl.pack(side="right")

        self.thresh_slider = ttk.Scale(options_frame, from_=0.10, to=0.90, value=0.50, command=self._on_slider_moved)
        self.thresh_slider.pack(fill="x", pady=(4, 8))

        # Button Controls
        btn_frame = tk.Frame(left_frame, bg=self.card_bg)
        btn_frame.pack(fill="x", pady=(5, 10))

        self.analyze_btn = ttk.Button(btn_frame, text="🔍 Analyze Sarcasm (Enter)", style="Primary.TButton", command=self._on_analyze)
        self.analyze_btn.pack(side="left", fill="x", expand=True, padx=(0, 6))

        clear_btn = ttk.Button(btn_frame, text="Clear", style="Secondary.TButton", command=self._on_clear)
        clear_btn.pack(side="right")

        # History Section
        hist_title = ttk.Label(left_frame, text="Previous Predictions History", style="CardTitle.TLabel")
        hist_title.pack(anchor="w", pady=(12, 6))

        self.history_listbox = tk.Listbox(left_frame, font=("Segoe UI", 9), relief="solid", bd=1, height=8)
        self.history_listbox.pack(fill="both", expand=True)
        self.history_listbox.bind("<<ListboxSelect>>", self._on_history_select)

        # Right Column: Output Display Cards
        right_frame = tk.Frame(main_container, bg=self.card_bg, relief="flat", highlightbackground=self.border_color, highlightthickness=1, padx=18, pady=16)
        right_frame.pack(side="right", fill="both", expand=True, padx=(10, 0))

        out_title = ttk.Label(right_frame, text="Analysis Results", style="CardTitle.TLabel")
        out_title.pack(anchor="w", pady=(0, 10))

        # Sarcasm Result Badge Card
        self.result_card = tk.Frame(right_frame, bg="#f8fafc", relief="solid", bd=1, padx=14, pady=12)
        self.result_card.pack(fill="x", pady=(0, 12))

        self.badge_lbl = tk.Label(self.result_card, text="STATUS: READY", font=("Segoe UI", 13, "bold"), bg="#f8fafc", fg=self.text_muted)
        self.badge_lbl.pack(anchor="w")

        self.conf_lbl = tk.Label(self.result_card, text="Confidence: --", font=("Segoe UI", 11), bg="#f8fafc", fg=self.text_dark)
        self.conf_lbl.pack(anchor="w", pady=(4, 0))

        # Type Classification Card
        self.type_card = tk.Frame(right_frame, bg="#f8fafc", relief="solid", bd=1, padx=14, pady=10)
        self.type_card.pack(fill="x", pady=(0, 12))

        ttk.Label(self.type_card, text="Sarcasm Type(s):", font=("Segoe UI", 10, "bold"), background="#f8fafc").pack(anchor="w")
        self.type_val_lbl = tk.Label(self.type_card, text="--", font=("Segoe UI", 11, "bold"), bg="#f8fafc", fg=self.primary_color, wraplength=400, justify="left")
        self.type_val_lbl.pack(anchor="w", pady=(4, 0))

        # Grounded Explanation Card
        self.exp_card = tk.Frame(right_frame, bg="#f8fafc", relief="solid", bd=1, padx=14, pady=10)
        self.exp_card.pack(fill="x", pady=(0, 12))

        ttk.Label(self.exp_card, text="Grounded Explanation:", font=("Segoe UI", 10, "bold"), background="#f8fafc").pack(anchor="w")
        self.exp_val_lbl = tk.Label(self.exp_card, text="--", font=("Segoe UI", 10), bg="#f8fafc", fg=self.text_dark, wraplength=400, justify="left")
        self.exp_val_lbl.pack(anchor="w", pady=(4, 0))

        # Exact Formatted Specification Output (Copyable)
        spec_title = ttk.Label(right_frame, text="Exact Output Specification Format", style="CardTitle.TLabel")
        spec_title.pack(anchor="w", pady=(4, 6))

        self.raw_output_text = scrolledtext.ScrolledText(right_frame, wrap=tk.WORD, font=("Consolas", 10), height=7, relief="solid", bd=1)
        self.raw_output_text.pack(fill="both", expand=True)

        # Status Bar
        self.status_bar = tk.Label(self.root, text="Loading models into memory, please wait...", bd=1, relief="sunken", anchor="w", font=("Segoe UI", 9), bg="#e2e8f0", fg=self.text_dark, padx=10, pady=4)
        self.status_bar.pack(side="bottom", fill="x")

    def _load_pipeline_async(self):
        def _target():
            try:
                self.pipeline = ExplainableSarcasmPipeline(threshold=0.50)
                self.root.after(0, self._on_pipeline_ready)
            except Exception as e:
                self.root.after(0, lambda: self.status_bar.config(text=f"Error loading models: {e}", fg="red"))

        self.analyze_btn.config(state="disabled")
        t = threading.Thread(target=_target, daemon=True)
        t.start()

    def _on_pipeline_ready(self):
        self.analyze_btn.config(state="normal")
        self.status_bar.config(text="✓ All 3 Models Loaded in Memory & Ready for Instant Predictions!", fg="#15803d")

    def _on_slider_moved(self, val):
        thresh = float(val)
        self.thresh_val_lbl.config(text=f"{thresh:.2f}")
        if self.pipeline:
            self.pipeline.threshold = thresh

    def _set_sample(self, text):
        self.input_text.delete("1.0", tk.END)
        self.input_text.insert("1.0", text)
        self._on_analyze()

    def _on_clear(self):
        self.input_text.delete("1.0", tk.END)
        self.badge_lbl.config(text="STATUS: READY", fg=self.text_muted)
        self.conf_lbl.config(text="Confidence: --")
        self.type_val_lbl.config(text="--")
        self.exp_val_lbl.config(text="--")
        self.raw_output_text.delete("1.0", tk.END)

    def _on_enter_pressed(self, event):
        # Allow Shift+Enter for newline, Enter for analyze
        if not (event.state & 0x1):  # No Shift pressed
            self._on_analyze()
            return "break"

    def _on_analyze(self):
        text = self.input_text.get("1.0", tk.END).strip()
        if not text:
            messagebox.showwarning("Empty Input", "Please enter a sentence to analyze.")
            return

        if not self.pipeline:
            messagebox.showinfo("Please Wait", "Models are still loading into memory. Please wait a moment.")
            return

        self.status_bar.config(text="Analyzing text with three-stage pipeline...", fg=self.primary_color)
        self.analyze_btn.config(state="disabled")

        def _predict_task():
            try:
                res = self.pipeline.predict(text)
                formatted = self.pipeline.format_output(res)
                self.root.after(0, lambda: self._display_result(res, formatted))
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("Prediction Error", str(e)))
            finally:
                self.root.after(0, lambda: self.analyze_btn.config(state="normal"))
                self.root.after(0, lambda: self.status_bar.config(text="✓ Ready for next input", fg="#15803d"))

        threading.Thread(target=_predict_task, daemon=True).start()

    def _display_result(self, res, formatted_str):
        # 1. Update Result Badge Card
        if res["sarcastic"]:
            self.badge_lbl.config(text="✓ SARCASTIC: YES", fg=self.accent_green)
            self.result_card.config(bg="#f0fdf4", highlightbackground=self.accent_green)
            self.conf_lbl.config(text=f"Confidence: {res['confidence']:.1f}%", bg="#f0fdf4")
            self.badge_lbl.config(bg="#f0fdf4")
            
            types_str = ", ".join(res["types"]) if isinstance(res["types"], list) else str(res["types"])
            self.type_val_lbl.config(text=types_str)
            self.exp_val_lbl.config(text=res["explanation"] or "None generated")
        else:
            self.badge_lbl.config(text="✗ SARCASTIC: NO", fg=self.accent_red)
            self.result_card.config(bg="#fef2f2", highlightbackground=self.accent_red)
            self.conf_lbl.config(text=f"Confidence: {res['confidence']:.1f}% (Non-Sarcastic)", bg="#fef2f2")
            self.badge_lbl.config(bg="#fef2f2")
            
            self.type_val_lbl.config(text="[Omitted — Not Sarcastic]")
            self.exp_val_lbl.config(text="[Omitted — Not Sarcastic]")

        # 2. Update Raw Specification Output Box
        self.raw_output_text.delete("1.0", tk.END)
        self.raw_output_text.insert("1.0", formatted_str)

        # 3. Add to History List
        preview = (res["raw_text"][:40] + "...") if len(res["raw_text"]) > 40 else res["raw_text"]
        tag = "YES" if res["sarcastic"] else "NO"
        hist_entry = f"[{tag}] {preview} ({res['confidence']:.1f}%)"
        self.history.append((res, formatted_str))
        self.history_listbox.insert(0, hist_entry)

    def _on_history_select(self, event):
        selection = self.history_listbox.curselection()
        if not selection:
            return
        idx = len(self.history) - 1 - selection[0]
        if 0 <= idx < len(self.history):
            res, formatted = self.history[idx]
            self.input_text.delete("1.0", tk.END)
            self.input_text.insert("1.0", res["raw_text"])
            self._display_result(res, formatted)

def main():
    root = tk.Tk()
    app = SarcasmDetectionGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()
