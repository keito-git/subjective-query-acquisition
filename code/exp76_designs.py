"""Designs for the unused conditions (same solver and grid as exp62_certified)."""
import sys; src = open("exp62_certified.py").read(); src = src[:src.index("    T_ = [sp.rho_tau")]; exec(compile(src, "exp62_head", "exec")); print("designs saved", ds, q, round(time.time() - t0))
