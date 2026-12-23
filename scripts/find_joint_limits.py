#!/usr/bin/env python3
"""
Find the mechanical limits of each X6 joint by hand, one joint at a time.

Needs the arm driver with /arm_limp_joint (one joint limp, the others hold).
For each joint:
  1. Press Enter: that joint goes limp (torque off); every other joint keeps holding.
  2. Move it slowly by hand to both ends. The lowest and highest angle reached show live.
  3. Press Enter: torque comes back on, holding where the joint is.
  4. Keep the result (Enter) or redo it (r), then note what stops it at each end (for the shells).
At the end (or on Ctrl-C) every joint gets its torque back and the limits are saved to YAML.

Joints 2-4 carry the arm above them: hold the arm before making one of them limp.

Run:  python3 find_joint_limits.py
      python3 find_joint_limits.py --joints joint2 joint3 --margin-deg 5
"""
import argparse
import math
import os
import select
import sys
import threading
import time
from datetime import datetime

import yaml

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import String

CARRIES_LOAD = {"joint2", "joint3", "joint4"}   # the arm above them drops when they are limp


def gripper_gap_mm(theta):
    """Pad gap from gripper angle (caliper fit, 12 Dec 2026)."""
    return -7.81899192 * theta ** 2 - 57.36749565 * theta - 44.18362120


class LimitNode(Node):
    def __init__(self):
        super().__init__("find_joint_limits")
        self.pos = {}
        self.status = ""
        self.create_subscription(JointState, "/joint_states", self.on_js, 10)
        self.create_subscription(String, "/arm_status", self.on_status, 10)
        self.pub_limp = self.create_publisher(String, "/arm_limp_joint", 10)

    def on_js(self, m):
        self.pos = dict(zip(m.name, m.position))

    def on_status(self, m):
        self.status = m.data

    def limp(self, name):
        """name = joint to make limp, "" = all torque back on. Waits for the driver to confirm."""
        want = f"LIMP:{name}" if name else "READY"
        for _ in range(3):
            self.pub_limp.publish(String(data=name))
            t0 = time.monotonic()
            while time.monotonic() - t0 < 1.5:
                if self.status == want:
                    return True
                time.sleep(0.05)
        return False


def fmt(j, rad):
    s = f"{math.degrees(rad):7.1f} deg"
    if j == "gripper" and -2.9 <= rad <= -1.0:          # the caliper fit only covers this range
        s += f" (gap {gripper_gap_mm(rad):5.1f} mm)"
    return s


def wait_enter_with_display(node, joint):
    """Shows the joint's angle and running min/max until Enter. Returns (min, max)."""
    lo = hi = node.pos[joint]
    while True:
        p = node.pos.get(joint, lo)
        lo, hi = min(lo, p), max(hi, p)
        sys.stdout.write(f"\r   now {fmt(joint, p)}   min {fmt(joint, lo)}   max {fmt(joint, hi)}   ")
        sys.stdout.flush()
        ready, _, _ = select.select([sys.stdin], [], [], 0.1)
        if ready:
            sys.stdin.readline()
            print()
            return lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--joints", nargs="*", default=None,
                    help="joints to sweep, in order (default: every joint in /joint_states)")
    ap.add_argument("--margin-deg", type=float, default=3.0, help="safe limits sit this far inside each end")
    ap.add_argument("--out", default="~/Open-Manipulator-X-6/config/joint_limits.yaml")
    a = ap.parse_args()

    rclpy.init()
    node = LimitNode()
    ex = SingleThreadedExecutor(); ex.add_node(node)
    th = threading.Thread(target=ex.spin, daemon=True); th.start()

    out = os.path.expanduser(a.out)
    results = {}
    try:
        t0 = time.monotonic()
        while not node.pos and time.monotonic() - t0 < 10:
            time.sleep(0.1)
        if not node.pos:
            raise SystemExit("No /joint_states: is the arm driver running?")
        joints = a.joints or list(node.pos)
        unknown = [j for j in joints if j not in node.pos]
        if unknown:
            raise SystemExit(f"Unknown joints {unknown}. Known: {list(node.pos)}")
        print(f"Joints to sweep: {joints}\nResults go to {out}\n")

        i = 0
        while i < len(joints):
            j = joints[i]
            print(f"--- {j}  (now {fmt(j, node.pos[j])}) ---")
            if j in CARRIES_LOAD:
                print("   ! The arm above this joint will drop when it goes limp: hold the arm first.")
            ans = input("   Enter: make it limp   s: skip   q: finish ").strip().lower()
            if ans == "q":
                break
            if ans == "s":
                i += 1
                continue
            if not node.limp(j):
                print("   The driver did not confirm (is it the version with /arm_limp_joint?). Stopping.")
                break
            print(f"   {j} is limp. Move it slowly to both ends, then press Enter.")
            lo, hi = wait_enter_with_display(node, j)
            if not node.limp(""):
                print("   WARNING: torque-on not confirmed. Check /arm_status before going on.")
            print(f"   {j}: {fmt(j, lo)} .. {fmt(j, hi)}  (range {math.degrees(hi - lo):.1f} deg)")
            if input("   Enter: keep   r: redo ").strip().lower() == "r":
                continue
            note_lo = input("   What stops it at the min end? [Enter skip] ").strip()
            note_hi = input("   What stops it at the max end? [Enter skip] ").strip()
            m = math.radians(a.margin_deg)
            results[j] = {
                "min_rad": round(lo, 4), "max_rad": round(hi, 4),
                "min_deg": round(math.degrees(lo), 1), "max_deg": round(math.degrees(hi), 1),
                "range_deg": round(math.degrees(hi - lo), 1),
                "safe_min_rad": round(lo + m, 4), "safe_max_rad": round(hi - m, 4),
                "stop_at_min": note_lo, "stop_at_max": note_hi,
            }
            if j == "gripper" and -2.9 <= lo and hi <= -1.0:
                results[j]["gap_at_min_mm"] = round(gripper_gap_mm(lo), 1)
                results[j]["gap_at_max_mm"] = round(gripper_gap_mm(hi), 1)
            i += 1
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        node.limp("")                       # every joint back on, holding
        if results:
            os.makedirs(os.path.dirname(out), exist_ok=True)
            doc = {"measured": datetime.now().isoformat(timespec="seconds"),
                   "margin_deg": a.margin_deg, "joints": results}
            with open(out, "w") as fh:
                yaml.safe_dump(doc, fh, sort_keys=False)
            print(f"Saved {len(results)} joint(s) to {out}")
            for j, r in results.items():
                print(f"   {j:13s} {r['min_deg']:7.1f} .. {r['max_deg']:7.1f} deg  ({r['range_deg']:.1f})")
        ex.shutdown(); th.join(timeout=2.0); node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()