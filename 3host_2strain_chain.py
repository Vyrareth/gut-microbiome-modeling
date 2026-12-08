import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def microbiome_dynamics(t, state):
    # Unpacking the four state variables from the tuple
    x1, y1, x2, y2, x3, y3 = state
    m = 0.2

    if 200 <= t <= 600:
        transmission = 1
    else:
        transmission = 0
    
    dx1dt = (x1 * (1 - x1 - y1)) + (transmission * (m * x1 * (x2 - x1)))
    # dy1dt = (y1/4) * (3 - (2*x1) - (4*y1)) + (transmission * (m * y1 * (y2 - y1))) # Stable Host 1
    dy1dt = y1 * (0.5 - (0.75*x1) - (0.25*y1)) + (transmission * (m * y1 * (y2 - y1))) # Unstable Host 1
    dx2dt = x2 * (1 - x2 - y2) + (transmission * ((m * x2 * (x1 - x2)) + (m * x2 * (x3 - x2))))
    dy2dt = y2 * (0.5 - (0.75*x2) - (0.25*y2)) + (transmission * ((m * y2 * (y1 - y2)) + (m * y2 * (y3 - y2))))
    dx3dt = (x3 * (0.8 - x3 - (0.6*y3))) + (transmission * (m * x3 * (x2 - x3)))
    dy3dt = (y3 * (0.7 - (0.5*x3) - y3)) + (transmission * (m * y3 * (y2 - y3)))
    
    return (dx1dt, dy1dt, dx2dt, dy2dt, dx3dt, dy3dt)

timespan = (0, 800)
t_eval = np.linspace(0, 800, 801)
state = (0.2, 0.3, 0.4, 0.1, 0.3, 0.2)
solution = solve_ivp(fun=microbiome_dynamics, t_span=timespan, t_eval=t_eval, y0=state)
plt.plot(solution.t, solution.y[0], label='x1', color='b')
plt.plot(solution.t, solution.y[1], label='y1', color='g')
plt.plot(solution.t, solution.y[2], label='Host 2, strain x', color='r')
plt.plot(solution.t, solution.y[3], label='Host 2, strain y', color='C1')
plt.plot(solution.t, solution.y[4], label='x3', color='c')
plt.plot(solution.t, solution.y[5], label='y3', color='m')
plt.axvline(x=200, color='black', linestyle='dashed')
plt.axvline(x=600, color='black', linestyle='dashed')
plt.xlabel('Time')
plt.ylabel('Strain abundance')
plt.legend()
plt.show()
# plt.savefig("./Flashtalk/UnstableHost1_m0point2_t600.jpg", bbox_inches='tight')