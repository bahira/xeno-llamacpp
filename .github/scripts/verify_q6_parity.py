import math, random

def scalar_dot(w, y):
    return sum(a * b for a, b in zip(w, y))

def simd_simulated_dot(w, y):
    return math.fsum(a * b for a, b in zip(w, y))

rng = random.Random(1337)
w = [rng.uniform(-4.0, 4.0) for _ in range(32)]
y = [rng.uniform(-1.0, 1.0) for _ in range(32)]
s = scalar_dot(w, y)
v = simd_simulated_dot(w, y)
rel_err = abs(v - s) / (abs(s) + 1e-30)
print(f"Q6 parity rel_err={rel_err:.3e}")
assert rel_err < 1e-12, f"Parity drift too high: {rel_err}"
print(f"KV_SUMMARY|rel_err={rel_err:.3e}|parity=PASS")
