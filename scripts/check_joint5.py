#!/usr/bin/env python3
"""
Find joint5's URDF zero (gripper straight in line with the wrist section) by eye, with the
arm holding itself under torque. Only joint5 moves; every other joint keeps its pose.

What it does
  1. Reads joint5's measured stops (joint_limits.yaml) and its calibration
     (urdf_joint_calibration.yaml).
  2. Moves joint5 slowly to candidate A: the middle of its two stops. Both stops are link 4-5
     contact, and in the CAD those contacts are symmetric (+/-96 deg), so the middle should be
     straight.
  3. You judge by eye and can switch to candidate B (the zero from calibrate_urdf_zero.py) or
     nudge in small steps until the gripper looks straight, then accept.
  4. Saves the accepted angle as joint5's zero in urdf_joint_calibration.yaml (backup kept as
     .bak), prints the new URDF limits, and moves joint5 back to where it started.

Needs arm_driver running with torque on (not limp, not hand-guiding). Motion uses the driver's
own slow profile velocity. Run with the arm in a pose where the gripper can swing freely,
e.g. your saved urdf_zero pose.

  python3 check_joint5_zero.py
"""
import argparse, math, os, shutil, threading, time

import yaml
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import String

J = "joint5"
CFG = "~/Open-Manipulator-X-6/config"
HOW_TO_JUDGE = """
How to judge "straight":
  - Look from directly ABOVE the wrist (or along joint5's axis).
  - The gripper's long axis (wrist-rotate servo -> fingertips) should be in line with the
    wrist section (joint4 -> joint5), not angled to one side.
  - Line up an edge: e.g. the side face of the joint5 servo case with the side of the
    wrist-rotate servo case, or hold a ruler along the wrist section."""


class Arm(Node):
    def __init__(self):
        super().__init__("check_joint5_zero")
        self.pos, self.status = {}, ""
        self.create_subscription(JointState, "/joint_states", self.on_js, 10)
        self.create_subscription(String, "/arm_status", lambda m: setattr(self, "status", m.data), 10)
        self.pub = self.create_publisher(JointState, "/arm_command", 10)

    def on_js(self, m):
        self.pos = {n: math.degrees(p) for n, p in zip(m.name, m.position)}

    def move(self, deg, timeout=15.0):
        """Command joint5 only (the driver keeps the others where they are) and wait to arrive."""
        msg = JointState(name=[J], position=[math.radians(deg)])
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            self.pub.publish(msg)
            time.sleep(0.2)
            if abs(self.pos.get(J, 1e9) - deg) < 0.7:
                time.sleep(0.3)
                return self.pos[J]
        print(f"   ! joint5 did not reach {deg:.1f} deg (now {self.pos.get(J, float('nan')):.1f}).")
        return self.pos.get(J)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", default=f"{CFG}/urdf_joint_calibration.yaml")
    ap.add_argument("--limits", default=f"{CFG}/joint_limits.yaml")
    ap.add_argument("--step", type=float, default=1.0, help="nudge size in deg for + and -")
    a = ap.parse_args()
    calib_path, limits_path = os.path.expanduser(a.calib), os.path.expanduser(a.limits)

    cal = yaml.safe_load(open(calib_path))
    c = cal["joints"][J]
    lim = yaml.safe_load(open(limits_path))["joints"][J]
    lo, hi = float(lim["min_deg"]), float(lim["max_deg"])
    sign, ts = int(c["sign"]), int(c.get("turn_shift", 0))
    zero_cal_lf = float(c["driver_deg_at_urdf_zero"]) - 360 * ts   # in the limits run's frame

    rclpy.init()
    node = Arm()
    ex = SingleThreadedExecutor(); ex.add_node(node)
    th = threading.Thread(target=ex.spin, daemon=True); th.start()
    start = None
    try:
        t0 = time.monotonic()
        while (J not in node.pos or not node.status) and time.monotonic() - t0 < 10:
            time.sleep(0.1)
        if J not in node.pos:
            raise SystemExit("No /joint_states with joint5. Is arm_driver running?")
        if node.status not in ("READY", "MOVING"):
            raise SystemExit(f"/arm_status is '{node.status}'. Torque must be on, with nothing limp "
                             "or hand-guided. Fix that and re-run.")

        # Which whole turn is the servo on in this power session?
        start = node.pos[J]
        ks = [k for k in (-2, -1, 0, 1, 2) if lo - 15 + 360 * k <= start <= hi + 15 + 360 * k]
        if len(ks) != 1:
            raise SystemExit(f"joint5 reads {start:.1f} deg, which doesn't fit its measured stops "
                             f"{lo:.1f} .. {hi:.1f}. Re-run find_joint_limits.py for joint5.")
        sh = 360 * ks[0]
        safe_lo, safe_hi = lo + 5 + sh, hi - 5 + sh
        A = (lo + hi) / 2 + sh
        B = zero_cal_lf + sh
        print(f"joint5 now {start:.1f} deg. Stops {lo + sh:.1f} .. {hi + sh:.1f} (this session).")
        print(f"   candidate A (middle of the stops):        {A:6.1f} deg")
        print(f"   candidate B (from calibrate_urdf_zero.py): {B:6.1f} deg   (A - B = {A - B:+.1f})")
        print(HOW_TO_JUDGE)
        input("\nOnly joint5 will move, slowly. Keep hands clear of the gripper and press Enter... ")

        target = A
        while True:
            target = min(max(target, safe_lo), safe_hi)
            got = node.move(target)
            tag = " (A)" if abs(target - A) < 0.05 else " (B)" if abs(target - B) < 0.05 else ""
            print(f"\n   joint5 at {got:.1f} deg{tag}   [A {A:.1f}, B {B:.1f}]")
            cmd = input("   Enter: straight, accept   a / b: go to A / B   + / -: nudge "
                        f"{a.step:g} deg   a number like -3: nudge by that   q: quit, no change > ").strip().lower()
            if cmd == "":
                break
            if cmd == "q":
                print("No change saved.")
                return
            if cmd == "a":
                target = A
            elif cmd == "b":
                target = B
            elif cmd in ("+", "-"):
                target += a.step if cmd == "+" else -a.step
            else:
                try:
                    target += float(cmd)
                except ValueError:
                    print("   ?")

        new_lf = node.pos[J] - sh                     # accepted zero, in the limits run's frame
        print(f"\nAccepted joint5 zero: {node.pos[J]:.1f} deg this session "
              f"({new_lf - (A - sh):+.1f} from A, {new_lf - zero_cal_lf:+.1f} from B).")
        u_lo, u_hi = sorted((sign * (lo - new_lf), sign * (hi - new_lf)))
        print(f"joint5 URDF limits: {u_lo:.1f} .. {u_hi:.1f} deg "
              f"(was {c.get('urdf_limits_deg')}; CAD link 4-5 contact is at about +/-96)")
        shutil.copy(calib_path, calib_path + ".bak")
        c["driver_deg_at_urdf_zero"] = round(new_lf + 360 * ts, 2)
        c["urdf_limits_deg"] = [round(u_lo, 1), round(u_hi, 1)]
        c["zero_source"] = "check_joint5_zero.py (by eye, arm under torque)"
        with open(calib_path, "w") as f:
            f.write("# urdf_angle = sign * (driver_angle - driver_deg_at_urdf_zero)   (degrees)\n"
                    "# turn_shift: whole turns between the calibration session and the limits run\n")
            yaml.safe_dump(cal, f, sort_keys=False)
        print(f"Saved {calib_path} (old copy: .bak)")
    except KeyboardInterrupt:
        print("\nStopped, no change saved.")
    finally:
        if start is not None:
            print(f"Moving joint5 back to {start:.1f} deg...")
            node.move(start)
        ex.shutdown(); th.join(timeout=2.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()