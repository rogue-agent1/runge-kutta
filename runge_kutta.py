#!/usr/bin/env python3
"""runge_kutta - RK4 ODE solver for initial value problems."""
import sys, math

def rk4_step(f, t, y, h):
    k1 = f(t, y)
    k2 = f(t + h/2, y + h/2 * k1)
    k3 = f(t + h/2, y + h/2 * k2)
    k4 = f(t + h, y + h * k3)
    return y + h/6 * (k1 + 2*k2 + 2*k3 + k4)

def solve(f, t0, y0, t_end, h=0.01):
    ts = [t0]
    ys = [y0]
    t, y = t0, y0
    while t < t_end - 1e-12:
        step = min(h, t_end - t)
        y = rk4_step(f, t, y, step)
        t += step
        ts.append(t)
        ys.append(y)
    return ts, ys

def solve_system(f, t0, y0, t_end, h=0.01):
    """f(t, y) -> list of derivatives, y0 is list."""
    n = len(y0)
    ts = [t0]
    ys = [list(y0)]
    t = t0
    y = list(y0)
    while t < t_end - 1e-12:
        step = min(h, t_end - t)
        k1 = f(t, y)
        k2 = f(t + step/2, [y[i] + step/2 * k1[i] for i in range(n)])
        k3 = f(t + step/2, [y[i] + step/2 * k2[i] for i in range(n)])
        k4 = f(t + step, [y[i] + step * k3[i] for i in range(n)])
        y = [y[i] + step/6 * (k1[i] + 2*k2[i] + 2*k3[i] + k4[i]) for i in range(n)]
        t += step
        ts.append(t)
        ys.append(list(y))
    return ts, ys

def test():
    # dy/dt = y, y(0) = 1 => y = e^t
    ts, ys = solve(lambda t, y: y, 0, 1.0, 1.0, h=0.001)
    assert abs(ys[-1] - math.e) < 1e-6
    # dy/dt = -2y, y(0) = 1 => y = e^(-2t)
    ts2, ys2 = solve(lambda t, y: -2*y, 0, 1.0, 1.0, h=0.01)
    assert abs(ys2[-1] - math.exp(-2)) < 1e-6
    # pendulum: theta'' = -sin(theta), as system
    def pendulum(t, y):
        return [y[1], -math.sin(y[0])]
    ts3, ys3 = solve_system(pendulum, 0, [0.1, 0.0], 2*math.pi, h=0.01)
    # should return near initial after one period (small angle)
    assert abs(ys3[-1][0] - 0.1) < 0.01
    print("OK: runge_kutta")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        test()
    else:
        print("Usage: runge_kutta.py test")
