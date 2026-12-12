import tkinter as tk


class Tooltip:
    """
    Small info box that pops up next to a widget while the mouse rests on it.
    Tk has no built-in tooltip, so this is a borderless Toplevel window shown after a short delay
    """
    def __init__(self, widget, text, delay=400, wrap=320):
        self.widget = widget
        self.text = text
        self.delay = delay          # milliseconds the mouse has to rest before the box appears
        self.wrap = wrap            # pixel width the text wraps at
        self.tip = None             # the pop-up window while it's showing
        self.pending = None         # the scheduled "show" call, so leaving early can cancel it
        widget.bind("<Enter>", self.schedule, add="+")
        widget.bind("<Leave>", self.hide, add="+")
        widget.bind("<ButtonPress>", self.hide, add="+")   # clicking the widget dismisses it

    def schedule(self, _=None):
        """
        Mouse entered: show the box after the delay, unless the mouse leaves first
        """
        self.cancel()
        self.pending = self.widget.after(self.delay, self.show)

    def cancel(self):
        if self.pending is not None:
            self.widget.after_cancel(self.pending)
            self.pending = None

    def show(self):
        """
        Open the box just below and right of the mouse
        """
        self.pending = None
        if self.tip is not None:
            return
        mouse_x = self.widget.winfo_pointerx()
        mouse_y = self.widget.winfo_pointery()
        self.tip = tk.Toplevel(self.widget)
        self.tip.wm_overrideredirect(True)          # no title bar or border from Windows
        self.tip.withdraw()                         # hidden until it's measured and placed
        tk.Label(self.tip, text=self.text, justify="left", wraplength=self.wrap,
                 background="#ffffe8", relief="solid", borderwidth=1, padx=6, pady=4).pack()
        self.tip.update_idletasks()
        width, height = self.tip.winfo_reqwidth(), self.tip.winfo_reqheight()

        # below-right of the mouse, but flip above it if it would run off the bottom
        # (the taskbar covers roughly the last 60 pixels) and keep it inside the screen sideways
        x = mouse_x + 12
        y = mouse_y + 16
        if y + height > self.widget.winfo_screenheight() - 60:
            y = mouse_y - height - 10
        x = max(0, min(x, self.widget.winfo_screenwidth() - width - 4))
        self.tip.wm_geometry(f"+{x}+{y}")
        self.tip.deiconify()

    def hide(self, _=None):
        """
        Mouse left or clicked: cancel a pending box and close an open one
        """
        self.cancel()
        if self.tip is not None:
            self.tip.destroy()
            self.tip = None
