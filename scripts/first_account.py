"""Interactive local bootstrap. Never expose account provisioning over HTTP."""
import sqlite3
import tkinter as tk
from tkinter import messagebox

from src.api.identity import create, database


def register(name, password, confirmation):
    if password != confirmation:
        raise ValueError("Passwords do not match. Please repeat your password.")
    create(name.strip(), "legacy", "admin", password, first_only=True)


def main():
    root = tk.Tk()
    root.withdraw()
    root.title("JANE AI - Create first account")
    paper = "#F5F0E6"
    root.configure(bg=paper)
    try:
        with database() as db:
            if db.execute("SELECT 1 FROM users LIMIT 1").fetchone():
                messagebox.showinfo("JANE AI", "An account already exists. Sign in at http://127.0.0.1:3000 or contact the local operator.", parent=root)
                return
    except (OSError, sqlite3.Error, ValueError):
        messagebox.showerror("JANE AI", "Cannot open the local account database. Check the project location and permissions.", parent=root)
        return

    panel = tk.Frame(root, bg=paper, padx=26, pady=20)
    panel.pack(fill="both", expand=True)

    def label(text, size=10, bold=False):
        widget = tk.Label(panel, text=text, bg=paper, fg="#171717", anchor="w",
                          justify="left", wraplength=430,
                          font=("Segoe UI", size, "bold" if bold else "normal"))
        widget.pack(fill="x", pady=(6, 3))
        return widget

    label("JANE AI   /   LOCAL SETUP", 10, True)
    label("Create your first account", 18, True)
    label("This administrator can access all existing cases on this workstation. Continue only if you are authorized.")
    fields = []
    for title in ("Username", "Password", "Repeat password"):
        label(title, 10, True)
        field = tk.Entry(panel, font=("Segoe UI", 12), show="*" if fields else "",
                         width=38, relief="solid", bd=1)
        field.pack(fill="x", ipady=4)
        fields.append(field)
        if title == "Username":
            label("Start with a lowercase letter. Use 2-40 lowercase letters, digits, hyphens or underscores.")
        if title == "Password":
            label("Use 15-256 characters. A long passphrase works well.")
    error = label("")
    error.configure(fg="#962111")

    def submit(event=None):
        try:
            register(*(f.get() for f in fields))
        except ValueError as exc:
            error.configure(text=str(exc))
            return
        except (OSError, sqlite3.Error):
            error.configure(text="Could not save the account. Check storage permissions and retry.")
            return
        for field in fields[1:]:
            field.delete(0, tk.END)
        messagebox.showinfo("JANE AI", "Account created. Sign in at http://127.0.0.1:3000 using your new username and password.", parent=root)
        root.destroy()

    tk.Button(panel, text="Create administrator account", command=submit,
              bg="#FF6B35", fg="#171717", font=("Segoe UI", 11, "bold"),
              pady=6).pack(fill="x", pady=6)
    root.bind("<Return>", submit)
    root.update_idletasks()
    root.geometry("+%d+%d" % (max(0,(root.winfo_screenwidth()-root.winfo_reqwidth())//2),
                               max(0,(root.winfo_screenheight()-root.winfo_reqheight())//2)))
    root.deiconify()
    root.lift()
    fields[0].focus_set()
    root.mainloop()


if __name__ == "__main__":
    main()
