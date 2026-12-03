"""Tkinter UI for Krea2 LoRA analysis, SVD resizing and structural stripping.

This module deliberately imports only standalone processing modules. It has
no dependency on Forge Neo, Gradio, or Forge's Python modules.
"""
import os
import queue
import threading
import traceback
import tkinter as tk
from tkinter import filedialog, messagebox

# Match the Merger tab's ttkbootstrap widget layer so nested-tab buttons
# can use the same semantic colour variants.
try:
    import ttkbootstrap as ttk
    HAVE_BOOTSTRAP = True
except ImportError:
    from tkinter import ttk
    HAVE_BOOTSTRAP = False


def bs(style):
    """Return ttkbootstrap button styling, or nothing for plain tkinter ttk."""
    return {"bootstyle": style} if HAVE_BOOTSTRAP else {}

from forge_neo_lora_core import (
    analyze_krea2_lora,
    strip_krea2_lora,
    svd_resize_krea2_lora,
    inspect_svd_krea2_lora,
    KREA2_LORA_PROFILES,
)
from svd_rank_advisor import analyze_svd_rank_profile


class TaskGate:
    """Serialize memory-heavy jobs across all workbench tabs."""
    def __init__(self):
        self.owner = None
        self.listeners = []

    @property
    def busy(self):
        return self.owner is not None

    def subscribe(self, callback):
        self.listeners.append(callback)
        callback(self.owner)

    def acquire(self, owner):
        if self.busy:
            return False
        self.owner = owner
        self._notify()
        return True

    def release(self, owner):
        if self.owner == owner:
            self.owner = None
            self._notify()

    def _notify(self):
        for callback in tuple(self.listeners):
            try:
                callback(self.owner)
            except tk.TclError:
                pass


class LoRAToolsTab:
    def __init__(self, parent, task_gate):
        self.parent = parent
        self.gate = task_gate
        self.owner = "lora-tools"
        self.messages = queue.Queue()
        self.running = False
        self.recommended_rank = None      # set by "Analyze & recommend rank"; applied only on request

        self.input_path = tk.StringVar()
        self.rank = tk.StringVar(value="16")
        self.alpha_mode = tk.StringVar(value="match_rank")
        self.svd_suffix = tk.StringVar(value="")
        self.strip_profile = tk.StringVar(value="Balanced (keep 50% diffusion blocks)")
        self.strip_suffix = tk.StringVar(value="_stripped")
        self.risk_threshold = tk.StringVar(value="10")
        self.dry_run = tk.BooleanVar(value=False)
        self.status = tk.StringVar(value="Ready.")

        self._build()
        self.gate.subscribe(self._on_gate)
        self.input_path.trace_add("write", lambda *_: self._reset_recommendation())
        self.parent.after(80, self._poll)

    def _build(self):
        root = ttk.Frame(self.parent, padding=12)
        root.pack(fill=tk.BOTH, expand=True)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(3, weight=1)

        file_box = ttk.LabelFrame(root, text="Krea2 LoRA file", padding=8)
        file_box.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        file_box.columnconfigure(0, weight=1)
        self.path_entry = ttk.Entry(file_box, textvariable=self.input_path)
        self.path_entry.grid(row=0, column=0, sticky="ew")
        self.browse_button = ttk.Button(file_box, text="Browse…", command=self._browse, **bs("primary"))
        self.browse_button.grid(row=0, column=1, padx=(8, 0))
        ttk.Label(file_box, text="The original file is never selected as an output. Existing output files are protected.",
                  wraplength=760).grid(row=1, column=0, columnspan=2, sticky="w", pady=(6, 0))

        tabs = ttk.Notebook(root)
        tabs.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        svd = ttk.Frame(tabs, padding=10)
        strip = ttk.Frame(tabs, padding=10)
        tabs.add(svd, text="SVD Resize")
        tabs.add(strip, text="Structural Stripper")
        svd.columnconfigure(1, weight=1)
        strip.columnconfigure(1, weight=1)

        ttk.Label(svd, text="Target rank:").grid(row=0, column=0, sticky="w", pady=4)
        ttk.Spinbox(svd, from_=1, to=4096, textvariable=self.rank, width=9).grid(row=0, column=1, sticky="w", padx=8)
        ttk.Label(svd, text="Alpha metadata:").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Combobox(svd, textvariable=self.alpha_mode, values=("match_rank", "keep_ratio", "preserve_alpha"),
                     state="readonly", width=18).grid(row=1, column=1, sticky="w", padx=8)
        ttk.Label(svd, text="Output suffix (optional):").grid(row=2, column=0, sticky="w", pady=4)
        ttk.Entry(svd, textvariable=self.svd_suffix, width=24).grid(row=2, column=1, sticky="w", padx=8)
        ttk.Label(svd, text="Compute device: CPU (fixed default; does not use VRAM).\n"
                            "Alpha: match_rank and keep_ratio keep the LoRA's strength (alpha/rank is carried over); "
                            "preserve_alpha keeps the alpha number but changes the strength.",
                  wraplength=650, justify="left").grid(row=3, column=0, columnspan=2, sticky="w", pady=(6, 2))
        svd_actions = ttk.Frame(svd)
        svd_actions.grid(row=4, column=0, columnspan=2, sticky="w", pady=(8, 0))
        self.inspect_button = ttk.Button(svd_actions, text="Analyze & recommend rank", command=self._analyze_svd, **bs("info"))
        self.inspect_button.pack(side=tk.LEFT)
        self.apply_button = ttk.Button(svd_actions, text="Apply recommended rank", command=self._apply_recommended,
                                       state="disabled", **bs("success"))
        self.apply_button.pack(side=tk.LEFT, padx=(8, 0))
        self.svd_button = ttk.Button(svd_actions, text="Run SVD Resize", command=self._run_svd, **bs("success"))
        self.svd_button.pack(side=tk.LEFT, padx=8)

        ttk.Label(strip, text="Profile:").grid(row=0, column=0, sticky="w", pady=4)
        ttk.Combobox(strip, textvariable=self.strip_profile, values=tuple(KREA2_LORA_PROFILES.keys()),
                     state="readonly", width=43).grid(row=0, column=1, sticky="w", padx=8)
        ttk.Label(strip, text="Output suffix:").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Entry(strip, textvariable=self.strip_suffix, width=24).grid(row=1, column=1, sticky="w", padx=8)
        ttk.Label(strip, text="Risk threshold (% kept bytes):").grid(row=2, column=0, sticky="w", pady=4)
        ttk.Entry(strip, textvariable=self.risk_threshold, width=10).grid(row=2, column=1, sticky="w", padx=8)
        strip_actions = ttk.Frame(strip)
        strip_actions.grid(row=3, column=0, columnspan=2, sticky="w", pady=(8, 0))
        self.strip_button = ttk.Button(strip_actions, text="Run Structural Stripper", command=self._run_strip, **bs("danger"))
        self.strip_button.pack(side=tk.LEFT)
        self.analyze_strip_button = ttk.Button(strip_actions, text="Analyze structure", command=self._analyze_strip, **bs("info-outline"))
        self.analyze_strip_button.pack(side=tk.LEFT, padx=(8, 0))
        ttk.Label(strip, text="Analysis and stripping share the same task lock as the Merger tab.",
                  wraplength=650).grid(row=4, column=0, columnspan=2, sticky="w", pady=(8, 0))

        options = ttk.Frame(root)
        options.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        ttk.Checkbutton(options, text="Dry run (analyze only; do not write output)", variable=self.dry_run).pack(side=tk.LEFT)
        self.progress = ttk.Progressbar(options, mode="indeterminate", length=150)
        self.progress.pack(side=tk.RIGHT, padx=8)
        ttk.Label(options, textvariable=self.status).pack(side=tk.RIGHT)

        log_box = ttk.LabelFrame(root, text="LoRA Tools log", padding=6)
        log_box.grid(row=3, column=0, sticky="nsew")
        log_box.rowconfigure(0, weight=1)
        log_box.columnconfigure(0, weight=1)
        self.log = tk.Text(log_box, wrap="word", height=12, state="disabled")
        self.log.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(log_box, orient="vertical", command=self.log.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.log.configure(yscrollcommand=scroll.set)
        self._style_native_widgets()
        # ttk sends <<ThemeChanged>> to every widget when the theme is switched in the Merger tab;
        # recolour a little later so the new theme's colours are certainly in place.
        self.log.bind("<<ThemeChanged>>", lambda _event: self.parent.after(50, self._style_native_widgets))

    def _style_native_widgets(self):
        """tk.Text is not themed by ttk: colour the log like the Merger tab's "Run log".

        Only applies with ttkbootstrap (the root window then carries ``style.colors``); with plain ttk
        the Merger tab leaves its log untouched as well, so both tabs stay consistent.
        """
        try:
            colors = self.parent.winfo_toplevel().style.colors
            self.log.configure(
                bg=colors.inputbg, fg=colors.inputfg, insertbackground=colors.inputfg,
                relief="flat", borderwidth=0, highlightthickness=1,
                highlightbackground=colors.border, highlightcolor=colors.primary,
                font=("Consolas", 9),
            )
        except Exception:
            pass  # purely cosmetic; never block the GUI

    def _browse(self):
        path = filedialog.askopenfilename(
            parent=self.parent, title="Select Krea2 LoRA",
            filetypes=(("SafeTensors LoRA", "*.safetensors"), ("All files", "*.*")))
        if path:
            self.input_path.set(path)

    def _path(self):
        path = os.path.abspath(self.input_path.get().strip())
        if not path or not os.path.isfile(path):
            raise FileNotFoundError("Choose an existing .safetensors LoRA file first.")
        if not path.lower().endswith(".safetensors"):
            raise ValueError("Only .safetensors files are supported.")
        return path

    def _safe_output(self, source, suffix):
        suffix = (suffix or "").strip() or "_output"
        if any(char in suffix for char in '\\/:*?"<>|'):
            raise ValueError("Output suffix may contain only filename characters, not path separators or reserved symbols.")
        if ".." in suffix:
            raise ValueError("Output suffix must not contain '..'.")
        if not suffix.startswith("_"):
            suffix = "_" + suffix
        output = os.path.splitext(source)[0] + suffix + ".safetensors"
        if os.path.normcase(os.path.abspath(output)) == os.path.normcase(source):
            raise ValueError("Output path must not be the source file.")
        if os.path.exists(output) and not self.dry_run.get():
            raise FileExistsError(f"Output already exists; it will not be overwritten:\n{output}")
        return output

    def _append(self, message):
        self.log.configure(state="normal")
        self.log.insert(tk.END, str(message).rstrip() + "\n")
        self.log.see(tk.END)
        self.log.configure(state="disabled")

    def _start(self, label, worker):
        if self.running:
            return
        if not self.gate.acquire(self.owner):
            messagebox.showinfo("Busy", "Another operation is already running. Wait for it to finish.", parent=self.parent)
            return
        self.running = True
        self.status.set(label + "…")
        self.progress.start(12)
        self._append("\n" + "=" * 64 + "\n" + label)
        threading.Thread(target=self._worker, args=(worker,), daemon=True).start()

    def _worker(self, worker):
        try:
            result = worker(lambda line: self.messages.put(("log", line)))
            self.messages.put(("done", True, result or "Finished."))
        except Exception:
            self.messages.put(("done", False, traceback.format_exc()))

    def _poll(self):
        try:
            while True:
                item = self.messages.get_nowait()
                if item[0] == "log":
                    self._append(item[1])
                elif item[0] == "done":
                    self.running = False
                    self.progress.stop()
                    self.gate.release(self.owner)
                    self.status.set("Finished." if item[1] else "Failed.")
                    result = item[2]
                    if item[1] and isinstance(result, dict) and "recommended_rank" in result:
                        self.recommended_rank = int(result["recommended_rank"])
                        self._append(result["report"])
                        self._on_gate(self.gate.owner)   # enable "Apply recommended rank"
                    else:
                        self._append(result)
        except queue.Empty:
            pass
        except tk.TclError:
            return
        try:
            self.parent.after(80, self._poll)
        except tk.TclError:
            pass   # window closed

    def _analyze_svd(self):
        try:
            path = self._path()
        except Exception as exc:
            messagebox.showerror("Input", str(exc), parent=self.parent)
            return

        def work(log):
            info = analyze_svd_rank_profile(path, device="cpu", log=log)
            energy = info["energy_pct_by_rank"]
            balanced = info["recommendations"]["Balanced"]
            lines = [
                "Krea2 SVD READY", "=" * 72,
                f"Pairs: {info['pairs']}",
                f"Source rank: {info['source_rank']}",
                f"Layout: {info['layout']}",
                f"Compute device: {info['device']}",
                "",
                "Recommended ranks:",
            ]
            for label, rank in (
                ("Aggressive (>=95% energy)", info["recommendations"]["Aggressive"]),
                ("Balanced   (>=98% energy)", balanced),
                ("Conservative (>=99% energy)", info["recommendations"]["Conservative"]),
            ):
                size = info["estimated_sizes"].get(rank, info["original_size"])
                lines.append(f"  {label}: r{rank} — {energy[rank]:.2f}% energy — ~{size / (1024 * 1024):.2f} MiB")
            lines.extend([
                "",
                f"★ Recommended SVD rank: r{balanced}",
                "  Target: >=98% global SVD energy retained.",
                f"  Press 'Apply recommended rank' to put r{balanced} into the Target rank field.",
                "",
                "Rank profile:",
            ])
            for rank in info["ranks"]:
                marker = "  ★" if rank == balanced else "   "
                size = info["estimated_sizes"][rank]
                reduction = 100.0 * (1.0 - size / info["original_size"]) if info["original_size"] else 0.0
                lines.append(
                    f"{marker} r{rank:<2}  {energy[rank]:6.2f}% energy   ~{size / (1024 * 1024):7.2f} MiB   ({reduction:5.1f}% smaller)"
                )
            lines.extend([
                "",
                "Note: energy is a global SVD metric; visual A/B testing still wins.",
                "Aggressive = smaller file, Balanced = default sweet spot, Conservative = safer fidelity.",
            ])
            return {"recommended_rank": balanced, "report": "\n".join(lines)}

        self._start("Analyzing SVD rank profile (CPU)", work)

    def _analyze_strip(self):
        try:
            path = self._path()
        except Exception as exc:
            messagebox.showerror("Input", str(exc), parent=self.parent)
            return
        self._start("Analyzing LoRA structure", lambda log: analyze_krea2_lora(path, log=log))

    def _run_svd(self):
        try:
            path = self._path()
            rank = int(self.rank.get())
            if rank < 1:
                raise ValueError("Target rank must be at least 1.")
            source_rank = inspect_svd_krea2_lora(path)["rank"]   # header only, instant
            if rank > source_rank:
                raise ValueError(f"Target rank {rank} is larger than the source rank {source_rank}.")
            suffix = self.svd_suffix.get().strip() or f"_SVD_r{rank}"
            self._safe_output(path, suffix)
            dry = self.dry_run.get()
            alpha = self.alpha_mode.get()
        except Exception as exc:
            messagebox.showerror("SVD settings", str(exc), parent=self.parent)
            return

        def work(log):
            status, output = svd_resize_krea2_lora(
                path, rank, alpha_mode=alpha, dry_run=dry, output_suffix=suffix,
                log=log, device="cpu")
            return status

        self._start("Running CPU SVD Resize", work)

    def _run_strip(self):
        try:
            path = self._path()
            suffix = self.strip_suffix.get().strip() or "_stripped"
            self._safe_output(path, suffix)
            threshold = float(self.risk_threshold.get())
            if threshold < 0 or threshold > 100:
                raise ValueError("Risk threshold must be between 0 and 100.")
            profile = self.strip_profile.get()
            dry = self.dry_run.get()
        except Exception as exc:
            messagebox.showerror("Stripper settings", str(exc), parent=self.parent)
            return

        def work(log):
            status, output = strip_krea2_lora(
                path, output_suffix=suffix, risk_threshold_pct=threshold,
                dry_run=dry, profile=profile, log=log)
            return status

        self._start("Running Structural Stripper (CPU)", work)

    def _apply_recommended(self):
        if self.recommended_rank:
            self.rank.set(str(self.recommended_rank))

    def _reset_recommendation(self):
        """A recommendation belongs to one file; forget it when another file is chosen."""
        self.recommended_rank = None
        self._on_gate(self.gate.owner)

    def _on_gate(self, owner):
        available = owner is None
        state = "normal" if available else "disabled"
        for widget in (
            self.inspect_button, self.svd_button, self.strip_button,
            self.analyze_strip_button, self.path_entry, self.browse_button,
        ):
            widget.configure(state=state)
        self.apply_button.configure(state="normal" if available and self.recommended_rank else "disabled")
        if owner and owner != self.owner:
            self.status.set(f"Busy: {owner}")
        elif owner is None and str(self.status.get()).startswith("Busy:"):
            self.status.set("Ready.")
