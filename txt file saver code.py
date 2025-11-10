import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
import math
import random

# Open log file
log = open("simulation_output.txt", "w")

def logprint(*args, **kwargs):
    """Prints to console and writes to log file."""
    print(*args, **kwargs)
    log.write(" ".join(str(a) for a in args) + "\n")

# Constants
u_not = 4 * np.pi * 10**(-7)

# Storage lists
v_list, density_list, gamma_list, ratio_list = [], [], [], []
pressure_error_list, density_error_list, velocity_error_list = [], [], []

# Root finder function
def rtsafe(F, dFdx, a, b, tol=1e-18, max_iter=100):
    fa, fb = F(a), F(b)
    if fa * fb > 0:
        raise ValueError("Root is not bracketed")

    x = 0.5 * (a + b)
    fx = F(x)

    for i in range(max_iter):
        dfx = dFdx(x)

        if dfx != 0:
            x_new = x - fx / dfx
        else:
            x_new = 0.5 * (a + b)

        if not (a < x_new < b):
            x_new = 0.5 * (a + b)

        fx_new = F(x_new)

        if fa * fx_new < 0:
            b, fb = x_new, fx_new
        else:
            a, fa = x_new, fx_new

        if abs(fx_new) < tol or abs(b - a) < tol:
            logprint(f"Converged in {i+1} iterations.")
            return x_new

        x, fx = x_new, fx_new

    logprint("Warning: RTSafe did not fully converge.")
    return x


# Total simulation count
num_samples = 10**4

for run in range(1, num_samples + 1):
    try:
        v = random.uniform(0.1, 0.99999)
        density = 10**random.uniform(-6, 3)
        gamma = random.choice([1.33, 1.66])
        ratio = 10**random.uniform(-2, 2)
        speed_of_sound = random.uniform(0.01, 0.57)

        logprint("\n" + "=" * 100)
        logprint(f"Run {run}/{num_samples}")
        logprint(f"Case: v={v:.5f}, density={density:.5e}, gamma={gamma}, ratio={ratio:.5f}, speed_of_sound={speed_of_sound:.5f}")
        logprint("=" * 100)

        v_x = v / np.sqrt(3)
        v_array = np.array([v_x, v_x, v_x])

        if speed_of_sound >= 1/np.sqrt(3):
            raise ValueError("Speed of sound exceeds 1/√3. Condition violated.")
        if v**2 >= 1:
            raise ValueError("Velocity must be subluminal (v² < 1).")

        pressure = (density * (speed_of_sound**2) * (gamma - 1)) / (
            gamma * (gamma - 1) - gamma * (speed_of_sound**2)
        )

        B = np.sqrt((1 / ratio) * pressure * 2 * u_not)
        B_x = B / np.sqrt(3)
        B_array = np.array([B_x, B_x, B_x])
        B_square = np.dot(B_array, B_array)
        v_square = np.dot(v_array, v_array)

        tao = 1 / np.sqrt(1 - v**2)
        D = density * tao
        h = 1 + ((gamma / (gamma - 1)) * (pressure / density))

        dot_product_VB = np.dot(v_array, B_array)
        electric = -np.cross(v_array, B_array)
        electric_square = np.dot(electric, electric)
        cross_of_EB = np.cross(electric, B_array)
        S_array = density * h * (tao**2) * v_array + cross_of_EB
        S_square = np.dot(S_array, S_array)
        U = density * h * (tao**2) - pressure + 0.5 * (electric_square + B_square)
        dot_product_SB = float(np.dot(S_array, B_array))

        x = sp.Symbol('x', real=True)
        a = x + (1/gamma)*(1 - x)
        b = ((gamma-1)/gamma)*D*sp.sqrt(1 - x) + 0.5*(1 + x)*B_square - U
        c = -0.5*(dot_product_SB**2)

        p = -(b**2) / (3*a**2)
        q = (2/27)*(b/a)**3 + (c/a)
        delta = (q/2)**2 + (p/3)**3

        y_pre = (-q/2 + sp.sqrt(delta))**(1/3) + (-q/2 - sp.sqrt(delta))**(1/3) - (b/(3*a))

        rhs = (((2*y_pre + B_square)*(dot_product_SB**2)*(y_pre**(-2)) + S_square) / ((y_pre + B_square)**2))
        F_expr = x - rhs

        F = sp.lambdify(x, F_expr, 'numpy')
        dFdx = sp.lambdify(x, sp.diff(F_expr, x), 'numpy')

        root = rtsafe(F, dFdx, a=0.000000, b=0.99999)
        x = root
        logprint(f"Root x = {x}")

        a_num = x + (1 / gamma) * (1 - x)
        b_num = ((gamma - 1) / gamma) * D * math.sqrt(1 - x) + 0.5 * (1 + x) * B_square - U
        c_num = -0.5 * (dot_product_SB ** 2)

        p_num = -(b_num ** 2) / (3 * a_num ** 2)
        q_num = (2 / 27) * (b_num / a_num) ** 3 + (c_num / a_num)
        delta_num = (q_num / 2) ** 2 + (p_num / 3) ** 3

        y_pre = ((-q_num / 2 + math.sqrt(delta_num)) ** (1 / 3) +
                 (-q_num / 2 - math.sqrt(delta_num)) ** (1 / 3) -
                 (b_num / (3 * a_num)))

        density_new = D * math.sqrt(1 - x)
        velocity_new = (S_array + (dot_product_SB / y_pre) * B_array) / (y_pre + B_square)
        Pressure_new = ((gamma - 1) / gamma) * ((1 - x) * y_pre - D * math.sqrt(1 - x))

        pressure_error = abs(pressure - Pressure_new) / pressure
        density_error = abs(density - density_new) / density
        velocity_error = abs(v_array[0] - velocity_new[0]) / v_array[0]

        logprint(f"Relative Pressure Error = {pressure_error}")
        logprint(f"Relative Density Error  = {density_error}")
        logprint(f"Relative Velocity Error = {velocity_error}")

        v_list.append(v)
        density_list.append(density)
        gamma_list.append(gamma)
        ratio_list.append(ratio)
        pressure_error_list.append(pressure_error)
        density_error_list.append(density_error)
        velocity_error_list.append(velocity_error)

    except Exception as e:
        logprint(f"❌ Error in run {run}: {e}")
        continue

# Close log
log.close()

# Plot results
plt.figure(figsize=(12, 8))
index = np.arange(len(pressure_error_list))

plt.subplot(3, 1, 1)
plt.plot(index, pressure_error_list, 'r.')
plt.ylabel('Relative Pressure Error')

plt.subplot(3, 1, 2)
plt.plot(index, density_error_list, 'b.')
plt.ylabel('Relative Density Error')

plt.subplot(3, 1, 3)
plt.plot(index, velocity_error_list, 'g.')
plt.ylabel('Relative Velocity Error')
plt.xlabel('Case Index')

plt.suptitle('Monte Carlo Simulation (10⁴ Random Cases)', fontsize=14)
plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.show()
