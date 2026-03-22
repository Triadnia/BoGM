import tkinter as tk
from tkinter import ttk
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

def fit_conic_algebraic(x, y):
    M = np.column_stack((x**2, x*y, y**2, x, y))
    rhs = -np.ones(len(x))
    
    coeffs, residuals, rank, s = np.linalg.lstsq(M, rhs, rcond=None)
    A, B, C, D, E = coeffs
    F_val = 1.0
    
    F_err = A*x**2 + B*x*y + C*y**2 + D*x + E*y + F_val
    kns = np.sum(F_err**2)
    
    return [A, B, C, D, E, F_val], kns

def fit_ellipse_fitzgibbon(x, y):
    D = np.column_stack((x**2, x*y, y**2, x, y, np.ones_like(x)))
    S = np.dot(D.T, D)
    
    C_mat = np.zeros((6, 6))
    C_mat[0, 2] = 2
    C_mat[2, 0] = 2
    C_mat[1, 1] = -1
    
    try:
        S_inv = np.linalg.pinv(S)
        eigvals, eigvecs = np.linalg.eig(np.dot(S_inv, C_mat))
        
        pos_idx = np.argmax(np.real(eigvals))
        v = np.real(eigvecs[:, pos_idx])
        
        A, B, C_coef = v[0], v[1], v[2]
        cond = 4 * A * C_coef - B**2
        
        if cond < 0:
            v = -v
            A, B, C_coef = v[0], v[1], v[2]
            cond = 4 * A * C_coef - B**2
            
        if cond > 0:
            v = v / np.sqrt(cond)
        else:
            return None, 0
            
        A, B, C_coef, D, E, F_val = v
        
        F_err = A*x**2 + B*x*y + C_coef*y**2 + D*x + E*y + F_val
        kns = np.sum(F_err**2)
        
        return v, kns
    except np.linalg.LinAlgError:
        return None, 0

class EllipseApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Лабораторна робота ОГМ")
        self.root.geometry("1100x700") 
        
        control_frame = ttk.Frame(root, padding="10", width=380)
        control_frame.pack(side=tk.LEFT, fill=tk.Y)
        control_frame.pack_propagate(False)
        
        ttk.Label(control_frame, text="Кількість точок:", font=("Arial", 10, "bold")).pack(anchor=tk.W, pady=(0, 5))
        self.points_var = tk.IntVar(value=60)
        self.points_slider = ttk.Scale(control_frame, from_=10, to=200, variable=self.points_var, command=self.update_label)
        self.points_slider.pack(fill=tk.X, pady=(0, 5))
        
        self.points_label = ttk.Label(control_frame, text="60")
        self.points_label.pack(anchor=tk.W, pady=(0, 10))
        
        ttk.Label(control_frame, text="Режим даних:", font=("Arial", 10, "bold")).pack(anchor=tk.W, pady=(0, 5))
        self.mode_var = tk.StringVar(value="normal")
        ttk.Radiobutton(control_frame, text="Майже ідеальний еліпс", variable=self.mode_var, value="normal").pack(anchor=tk.W)
        ttk.Radiobutton(control_frame, text="З аномальними точками", variable=self.mode_var, value="outliers").pack(anchor=tk.W, pady=(0, 10))

        ttk.Label(control_frame, text="Метод оптимізації:", font=("Arial", 10, "bold")).pack(anchor=tk.W, pady=(0, 5))
        self.method_var = tk.StringVar(value="algebraic")
        ttk.Radiobutton(control_frame, text="Звичайний МНК (без обмежень)", variable=self.method_var, value="algebraic").pack(anchor=tk.W)
        ttk.Radiobutton(control_frame, text="Метод Фіцгіббона (строгий еліпс)", variable=self.method_var, value="fitzgibbon").pack(anchor=tk.W, pady=(0, 15))
        
        self.calc_btn = ttk.Button(control_frame, text="Згенерувати нові дані", command=self.generate_and_plot)
        self.calc_btn.pack(fill=tk.X, pady=5)
        
        self.recalc_btn = ttk.Button(control_frame, text="Перерахувати поточні дані", command=self.plot_data)
        self.recalc_btn.pack(fill=tk.X, pady=5)
        
        info_frame = ttk.LabelFrame(control_frame, text="Знайдені параметри моделі", padding="10")
        info_frame.pack(fill=tk.X, pady=15)
        
        self.param_labels = {}
        for param in ["A", "B", "C", "D", "E", "F"]:
            frame = ttk.Frame(info_frame)
            frame.pack(fill=tk.X, pady=2)
            ttk.Label(frame, text=f"{param}:", width=5, font=("Arial", 10, "bold")).pack(side=tk.LEFT)
            self.param_labels[param] = ttk.Label(frame, text="0.00000")
            self.param_labels[param].pack(side=tk.LEFT)
            
        ttk.Separator(info_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=10)
        
        kns_frame = ttk.Frame(info_frame)
        kns_frame.pack(fill=tk.X, pady=2)
        ttk.Label(kns_frame, text="КНС:", width=5, font=("Arial", 10, "bold"), foreground="red").pack(side=tk.LEFT)
        self.kns_label = ttk.Label(kns_frame, text="0.00000", font=("Arial", 10, "bold"))
        self.kns_label.pack(side=tk.LEFT)
        
        self.current_x = None
        self.current_y = None
        
        self.fig = Figure(figsize=(8, 6), dpi=100)
        self.ax = self.fig.add_subplot(111)
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=root)
        self.canvas.get_tk_widget().pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        self.generate_and_plot()

    def update_label(self, event):
        self.points_label.config(text=str(int(self.points_var.get())))

    def generate_data(self):
        n_points = int(self.points_var.get())
        t = np.linspace(0, 2*np.pi, n_points)
        
        x_true = 4 * np.cos(t) + 2
        y_true = 2 * np.sin(t) - 1
        
        noise_level = 0.2
        x = x_true + np.random.normal(0, noise_level, n_points)
        y = y_true + np.random.normal(0, noise_level, n_points)
        
        if self.mode_var.get() == "outliers":
            n_outliers = max(1, n_points // 10)
            outlier_indices = np.random.choice(n_points, n_outliers, replace=False)
            
            x[outlier_indices] += np.random.uniform(-8, 8, n_outliers)
            y[outlier_indices] += np.random.uniform(-8, 8, n_outliers)
            
        self.current_x, self.current_y = x, y

    def generate_and_plot(self):
        self.generate_data()
        self.plot_data()

    def plot_data(self):
        if self.current_x is None:
            return
            
        self.ax.clear()
        x, y = self.current_x, self.current_y
        
        if self.method_var.get() == "algebraic":
            coeffs, kns = fit_conic_algebraic(x, y)
            method_name = "МНК"
        else:
            coeffs, kns = fit_ellipse_fitzgibbon(x, y)
            method_name = "Фіцгіббон"
        
        if coeffs is not None:
            A, B, C, D, E, F_val = coeffs
            
            self.param_labels["A"].config(text=f"{A:.5f}")
            self.param_labels["B"].config(text=f"{B:.5f}")
            self.param_labels["C"].config(text=f"{C:.5f}")
            self.param_labels["D"].config(text=f"{D:.5f}")
            self.param_labels["E"].config(text=f"{E:.5f}")
            self.param_labels["F"].config(text=f"{F_val:.5f}")
            self.kns_label.config(text=f"{kns:.5f}")
            
            discriminant = 4 * A * C - B**2
            if discriminant > 0:
                self.ax.set_title(f'[{method_name}] Еліпс (4AC-B² = {discriminant:.4f})', color='green')
            elif discriminant < 0:
                self.ax.set_title(f'[{method_name}] ГІПЕРБОЛА! (4AC-B² = {discriminant:.4f})', color='red')
            else:
                self.ax.set_title(f'[{method_name}] ПАРАБОЛА (4AC-B² = {discriminant:.4f})', color='orange')
            
            x_min, x_max = min(x)-2, max(x)+2
            y_min, y_max = min(y)-2, max(y)+2
            x_grid = np.linspace(x_min, x_max, 400)
            y_grid = np.linspace(y_min, y_max, 400)
            X, Y = np.meshgrid(x_grid, y_grid)
            
            Z = A*X**2 + B*X*Y + C*Y**2 + D*X + E*Y + F_val
            
            self.ax.contour(X, Y, Z, levels=[0], colors='blue', linewidths=2)
            self.ax.plot([], [], color='blue', linewidth=2, label=f'Апроксимація ({method_name})')

        self.ax.scatter(x, y, color='red', marker='x', label='Точки вибірки')
        self.ax.grid(True, linestyle='--', alpha=0.6)
        self.ax.legend()
        self.ax.axis('equal')
        
        self.canvas.draw()

if __name__ == "__main__":
    root = tk.Tk()
    app = EllipseApp(root)
    root.mainloop()