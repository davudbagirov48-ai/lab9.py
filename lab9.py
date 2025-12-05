import numpy as np
import matplotlib.pyplot as plt
import sympy as sp
import math
import sys
            
a = 0.0       
n = 3        
x_min, x_max = -1.0, 1.0   
num_points = 1000  

x = sp.symbols('x')
f_sym = sp.cos(3*x - 1) + x 

T = sp.series(f_sym, x, a, n+1).removeO()  

coeffs = []
for k in range(0, n+1):
    fk = sp.diff(f_sym, (x, k)).subs(x, a) / math.factorial(k)
    coeffs.append(sp.simplify(fk))


T_from_coeffs = sum([coeffs[k] * (x - a)**k for k in range(n+1)])
T_from_coeffs = sp.simplify(T_from_coeffs)

print("=== Символьні результати ===")
print("f(x) =", f_sym)
print(f"Тейлорів многочлен ступеня {n} в точці a = {a}:")
print("T(x) =", sp.expand(T_from_coeffs))
print("\nКоефіцієнти (b_k):")
for k, bk in enumerate(coeffs):
    print(f" b_{k} =", sp.simplify(bk))

f_num = sp.lambdify(x, f_sym, 'numpy')
T_num = sp.lambdify(x, T_from_coeffs, 'numpy')

xs = np.linspace(x_min, x_max, num_points)
f_vals = f_num(xs)
T_vals = T_num(xs)

abs_errors = np.abs(f_vals - T_vals)
max_abs_error = np.max(abs_errors)
x_at_max_err = xs[np.argmax(abs_errors)]

d_n1 = sp.diff(f_sym, (x, n+1))
d_n1_num = sp.lambdify(x, d_n1, 'numpy')

sample_x = np.linspace(x_min, x_max, 5000)
try:
    d_values = np.abs(d_n1_num(sample_x))
    M = np.max(d_values)
except Exception as e:

    M = float(max(abs(d_n1.subs(x, x_min)), abs(d_n1.subs(x, x_max))))
    print("Warning: fallback for M; error:", e)


rem_bound = (M / math.factorial(n+1)) * np.abs(xs - a)**(n+1)
max_rem_bound = np.max(rem_bound)

print("\n=== Помилки та оцінки ===")
print(f"Максимальна абсолютна похибка (на інтервалі [{x_min},{x_max}]): {max_abs_error:.6e} при x = {x_at_max_err:.6f}")
print(f"Оцінка залишкового члена (верхня границя) M = {M:.6e}")
print(f"Максимальна оцінка залишку на цьому інтервалі: {max_rem_bound:.6e}")


points_to_check = [a, x_at_max_err]
print("\nДекілька значень (f, T, abs error):")
for pt in points_to_check:
    print(f" x = {pt:.6f}  f = {float(f_num(pt)):.8f}  T = {float(T_num(pt)):.8f}  |err| = {abs(float(f_num(pt) - T_num(pt))):.3e}")

plt.figure(figsize=(9,6))
plt.plot(xs, f_vals, label='f(x) = cos(3x-1) + x', linewidth=2)
plt.plot(xs, T_vals, '--', label=f'Taylor deg {n} at a={a}')
plt.scatter([a], [float(f_num(a))], color='k', zorder=5, label=f'Expansion point a={a}')
plt.title('Функція та її апроксимація поліномом Тейлора')
plt.xlabel('x')
plt.ylabel('y')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig('lab9_taylor_main_plot.png', dpi=200)
plt.show()

plt.figure(figsize=(9,4))
plt.plot(xs, abs_errors, label='|f(x) - T_n(x)|')
plt.plot(xs, rem_bound, ':', label='Remainder bound (M/(n+1)! * |x-a|^(n+1))')
plt.yscale('log')
plt.xlabel('x')
plt.ylabel('abs error (log scale)')
plt.title('Абсолютна похибка та її оцінка')
plt.grid(True, which='both', ls=':')
plt.legend()
plt.tight_layout()
plt.savefig('lab9_taylor_error_plot.png', dpi=200)
plt.show()

np.savetxt('lab9_taylor_values.csv', np.vstack((xs, f_vals, T_vals, abs_errors)).T,
           header='x,f(x),T(x),abs_error', delimiter=',')

print("\nГрафіки збережені: lab9_taylor_main_plot.png, lab9_taylor_error_plot.png")
print("Збережені дані: lab9_taylor_values.csv")
