#!/usr/bin/env python3
"""
Experiment B, part 1: interactive cup squeeze with a manual width measurement at every step.

Before running: the arm is already at sq_cup_paper (teach pendant: Move To, then close the pendant),
gripper open, cup in place, pads and arm driver running.

What it does
  1. Re-zeros the pads, sets cap 20 and closes the gripper until it stops on the cup.
  2. Squeeze: raises the cap 30, 40, ... up to --cap-max. At each step it waits for the jaw to settle,
     shows cap, force estimate, jaw gap (the "along" width) and both pads, then asks for the
     ACROSS width you measured with calipers.
  3. Release: opens the jaw in small steps (--open-step rad, about 1.5 mm) and asks again,
     until both pads are out of contact; then opens fully.

Prompts at each squeeze step
  Across width (mm)?   <number> (e.g. 46.2), Enter to skip, q to stop squeezing now
  Cup state?           Enter = no change, d = deformation visible, c = clear collapse
                       (after "c" it measures 2 more steps, then releases by itself)
Release steps: across width, or o to open fully.

Every step is saved to ~/flexigrasp_logs/<stamp>_<label>_steps_manual.csv and published as JSON on
/expB/step, so it is also in the bag. Ctrl-C at any time opens the gripper.

Run:  python3 cup_squeeze_interactive.py --label cupcrush_02
"""
import argparse
import csv
import json
import os
import sys
import threading
import time
from datetime import datetime

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import Int16, String
from std_srvs.srv import Trigger

try:
    from flexigrasp_msgs.msg import TactileFrame
except ImportError:
    TactileFrame = None

A_PER_CAP = 0.00269          # gripper current per cap unit (XM430)
N_PER_A = 35.2               # load cell calibration, 14 Dec 2026 (loading branch)
GRIPPER = "gripper"
OPEN_RAD = -2.80             # fully open


def gap_mm(theta):
    """Pad gap from gripper angle (caliper fit, 12 Dec 2026)."""
    return -7.81899192 * theta ** 2 - 57.36749565 * theta - 44.18362120


class CupSqueeze(Node):
    def __init__(self):
        super().__init__("cup_squeeze_interactive")
        self.pos, self.eff, self.names = {}, {}, []
        self.pads = {}
        self.create_subscription(JointState, "/joint_states", self.on_js, 10)
        if TactileFrame is not None:
            for side in ("left", "right"):
                self.create_subscription(TactileFrame, f"/flexigrasp/{side}/frame",
                                         lambda m, s=side: self.on_pad(s, m), qos_profile_sensor_data)
        self.pub_cmd = self.create_publisher(JointState, "/arm_command", 10)
        self.pub_cap = self.create_publisher(Int16, "/arm_gripper_current", 10)
        self.pub_step = self.create_publisher(String, "/expB/step", 10)
        self.rezero = self.create_client(Trigger, "/flexigrasp/rezero_all")
        self.hold = None          # arm joint targets, fixed at start so the arm never creeps

    def on_js(self, m):
        self.names = list(m.name)
        self.pos = dict(zip(m.name, m.position))
        if m.effort:
            self.eff = dict(zip(m.name, m.effort))

    def on_pad(self, side, m):
        self.pads[side] = (time.monotonic(), bool(m.in_contact), float(m.total))

    # ---- helpers ---------------------------------------------------------------------------------
    def wait_for_state(self, timeout=10.0):
        t0 = time.monotonic()
        while GRIPPER not in self.pos and time.monotonic() - t0 < timeout:
            time.sleep(0.05)
        if GRIPPER not in self.pos:
            raise RuntimeError("no /joint_states with a gripper: is the arm driver running?")
        self.hold = {n: p for n, p in self.pos.items() if n != GRIPPER}

    def grip(self):
        return self.pos[GRIPPER]

    def command_gripper(self, target):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(self.hold) + [GRIPPER]
        msg.position = [self.hold[n] for n in self.hold] + [float(target)]
        self.pub_cmd.publish(msg)

    def set_cap(self, cap):
        self.pub_cap.publish(Int16(data=int(cap)))

    def settle(self, min_s=2.0, max_s=6.0, tol=0.002):
        """Wait until the gripper has stopped moving (less than tol rad in 0.5 s)."""
        t0 = time.monotonic()
        last = self.grip()
        time.sleep(0.5)
        while time.monotonic() - t0 < max_s:
            now = self.grip()
            if time.monotonic() - t0 >= min_s and abs(now - last) < tol:
                break
            last = now
            time.sleep(0.5)

    def pad_state(self):
        out = {}
        for side in ("left", "right"):
            if side in self.pads and time.monotonic() - self.pads[side][0] < 0.5:
                out[side] = self.pads[side][1:]
            else:
                out[side] = (None, None)
        return out


def ask(prompt, allowed):
    """Returns ('width', value), ('skip', None) or (letter, None)."""
    while True:
        a = input(prompt).strip().lower()
        if a == "":
            return "skip", None
        if a in allowed:
            return a, None
        try:
            return "width", float(a.replace(",", "."))
        except ValueError:
            print(f"   type a number in mm, Enter to skip, or one of: {', '.join(allowed)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, help="e.g. cupcrush_02")
    ap.add_argument("--cap-start", type=int, default=20)
    ap.add_argument("--cap-step", type=int, default=10)
    ap.add_argument("--cap-max", type=int, default=150)
    ap.add_argument("--open-step", type=float, default=0.05, help="rad per release step (~1.5 mm)")
    ap.add_argument("--close-travel", type=float, default=1.6,
                    help="rad beyond the start for the closing target (1.6 from fully open = ~15 mm gap)")
    a = ap.parse_args()

    rclpy.init()
    node = CupSqueeze()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    logdir = os.path.expanduser("~/flexigrasp_logs")
    os.makedirs(logdir, exist_ok=True)
    path = os.path.join(logdir, f"{datetime.now():%Y%m%d_%H%M%S}_{a.label}_steps_manual.csv")
    fields = ["t_wall", "label", "phase", "step", "cap", "current_A", "peak_current_A", "force_est_N",
              "gripper_rad", "gap_mm", "left_total", "right_total", "left_contact", "right_contact",
              "across_mm", "deformed_note", "pause_s"]
    f = open(path, "w", newline="")
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    peak = [0.0]
    start_rad = [None]

    def record(phase, step, cap, across, note, pause):
        cur = abs(node.eff.get(GRIPPER, float("nan")))
        if phase == "squeeze" and cur == cur:
            peak[0] = max(peak[0], cur)
        pads = node.pad_state()
        row = dict(t_wall=f"{time.time():.3f}", label=a.label, phase=phase, step=step, cap=cap,
                   current_A=f"{cur:.4f}", peak_current_A=f"{peak[0]:.4f}",
                   force_est_N=f"{N_PER_A * peak[0]:.2f}", gripper_rad=f"{node.grip():.4f}",
                   gap_mm=f"{gap_mm(node.grip()):.2f}",
                   left_total=pads["left"][1], right_total=pads["right"][1],
                   left_contact=pads["left"][0], right_contact=pads["right"][0],
                   across_mm="" if across is None else across, deformed_note=note, pause_s=f"{pause:.1f}")
        w.writerow(row); f.flush()
        node.pub_step.publish(String(data=json.dumps(row)))

    def show(phase, step, cap):
        cur = abs(node.eff.get(GRIPPER, float("nan")))
        pads = node.pad_state()
        pk = max(peak[0], cur) if phase == "squeeze" else peak[0]
        print(f"\n[{phase} {step}] cap {cap}  current {cur:.3f} A  force ~{N_PER_A * pk:.1f} N  "
              f"jaw gap (along) {gap_mm(node.grip()):.1f} mm")
        print(f"   pads  L {pads['left'][1]}  R {pads['right'][1]}   contact L {pads['left'][0]}  R {pads['right'][0]}")

    try:
        node.wait_for_state()
        start_rad[0] = node.grip()
        print(f"Logging to {path}")
        print(f"Arm held at its current pose. Gripper at {start_rad[0]:+.3f} rad ({gap_mm(start_rad[0]):.1f} mm).")
        input("Cup in place, nothing touching the pads? Press Enter to re-zero and start... ")

        if node.rezero.wait_for_service(timeout_sec=2.0):
            node.rezero.call_async(Trigger.Request()); time.sleep(1.0)
        else:
            print("   (pad re-zero service not found; continuing)")

        # 1. contact
        node.set_cap(a.cap_start); time.sleep(0.2)
        node.command_gripper(start_rad[0] + a.close_travel)
        node.settle(min_s=3.0, max_s=15.0)
        cap, step = a.cap_start, 0
        pads = node.pad_state()
        if not (pads["left"][0] and pads["right"][0]):
            print("   WARNING: not both pads in contact (the cup may be off-centre).")

        # 2. squeeze
        after_collapse = None          # steps still to measure after a collapse
        while True:
            show("squeeze", step, cap)
            t0 = time.monotonic()
            kind, val = ask("   Across width (mm)? [Enter skip, q stop squeezing] ", ("q",))
            state = input("   Cup state? [Enter no change, d deformation visible, c clear collapse] ").strip().lower()[:1]
            state = state if state in ("d", "c") else ""
            note = {"d": "deformed", "c": "collapse"}.get(state, "")
            record("squeeze", step, cap, val if kind == "width" else None, note, time.monotonic() - t0)
            if state == "c" and after_collapse is None:
                after_collapse = 2
                print("   Collapse noted: 2 more steps, then release.")
            elif after_collapse is not None:
                after_collapse -= 1
            if kind == "q" or after_collapse == 0 or cap + a.cap_step > a.cap_max:
                break
            cap += a.cap_step; step += 1
            node.set_cap(cap)
            node.settle()

        # 3. release in small opening steps
        target, rstep = node.grip(), 0
        while True:
            target -= a.open_step
            node.command_gripper(target)
            node.settle(min_s=1.5, max_s=4.0)
            show("release", rstep, cap)
            t0 = time.monotonic()
            kind, val = ask("   Across width (mm)? [Enter skip, o open fully] ", ("o",))
            record("release", rstep, cap, val if kind == "width" else None, "", time.monotonic() - t0)
            pads = node.pad_state()
            if kind == "o" or target <= OPEN_RAD or (pads["left"][0] is False and pads["right"][0] is False):
                break
            rstep += 1

        node.command_gripper(OPEN_RAD)
        time.sleep(1.5)
        kind, val = ask("\nFinal across width after opening (mm)? [Enter skip] ", ())
        record("final", 0, cap, val if kind == "width" else None, "", 0.0)
        print(f"Done. Saved {path}")
    except KeyboardInterrupt:
        print("\nStopped: opening the gripper.")
    finally:
        try:
            node.command_gripper(OPEN_RAD); time.sleep(0.5)
        except Exception:
            pass
        f.close()
        executor.shutdown()
        spin_thread.join(timeout=2.0)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()