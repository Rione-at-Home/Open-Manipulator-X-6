#!/usr/bin/env python3
"""
Experiment B, part 2: safe hold. One cup, one current cap: close, lift, hold, lower, release.

Before running: pads and arm driver running, teach pendant closed, poses sq_cup_paper and
sq_cup_paper_lift (a few cm straight above it) saved in poses.yaml. The script first moves the arm to the
start pose with the gripper open, then asks you to place the cup.

What it does
  1. Re-zeros the pads, sets the cap and closes the gripper straight at that cap (no stepping:
     the friction latch means the highest cap used sets the grip force).
     Logs the jaw gap when both pads first touch and after settling (compression).
     If no pad touches, the gripper stalled before the cup: it opens and stops.
  2. Asks for the ACROSS width while gripped (optional).
  3. Sets a slow profile velocity (--lift-velocity), lifts to the lift pose (arm joints only, the gripper
     keeps squeezing at the cap), holds --hold-s seconds, then asks whether the cup held, slipped or dropped.
  4. Lowers back to the start pose, opens, restores --normal-velocity and asks for the widths after release.

One summary row goes to ~/flexigrasp_logs/<stamp>_<label>_hold.csv; every phase is also published as
JSON on /expB/step so it is in the bag. Ctrl-C at any time opens the gripper.

Run:  python3 cup_hold_interactive.py --label cuphold_up15a --cap 15 --setup upright
"""
import argparse
import csv
import json
import os
import threading
import time
from datetime import datetime

import yaml

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import Int16, Int32, String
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


def load_pose(path, name):
    """Arm joint targets of a saved pose, without the gripper. Accepts the common poses.yaml layouts."""
    with open(os.path.expanduser(path)) as fh:
        data = yaml.safe_load(fh) or {}
    poses = data.get("poses", data) if isinstance(data, dict) else {}
    if name not in poses:
        names = [k for k in poses if k not in ("gripper_open",)]
        raise SystemExit(f"Pose '{name}' not in {path}. Saved poses: {names}")
    p = poses[name]
    if isinstance(p, dict) and "joints" in p:
        p = p["joints"]
    if isinstance(p, dict) and "names" in p and "positions" in p:
        p = dict(zip(p["names"], p["positions"]))
    if not isinstance(p, dict):
        raise SystemExit(f"Could not read pose '{name}': {p!r}")
    return {k: float(v) for k, v in p.items() if k != GRIPPER and isinstance(v, (int, float))}


class CupHold(Node):
    def __init__(self):
        super().__init__("cup_hold_interactive")
        self.pos, self.eff = {}, {}
        self.pads = {}
        self.create_subscription(JointState, "/joint_states", self.on_js, 10)
        if TactileFrame is not None:
            for side in ("left", "right"):
                self.create_subscription(TactileFrame, f"/flexigrasp/{side}/frame",
                                         lambda m, s=side: self.on_pad(s, m), qos_profile_sensor_data)
        self.pub_cmd = self.create_publisher(JointState, "/arm_command", 10)
        self.pub_cap = self.create_publisher(Int16, "/arm_gripper_current", 10)
        self.pub_vel = self.create_publisher(Int32, "/arm_profile_velocity", 10)
        self.pub_step = self.create_publisher(String, "/expB/step", 10)
        self.rezero = self.create_client(Trigger, "/flexigrasp/rezero_all")
        self.arm = None           # current arm joint targets
        self.grip_target = None   # current gripper target

    def on_js(self, m):
        self.pos = dict(zip(m.name, m.position))
        if m.effort:
            self.eff = dict(zip(m.name, m.effort))

    def on_pad(self, side, m):
        self.pads[side] = (time.monotonic(), bool(m.in_contact), float(m.total))

    def wait_for_state(self, timeout=10.0):
        t0 = time.monotonic()
        while GRIPPER not in self.pos and time.monotonic() - t0 < timeout:
            time.sleep(0.05)
        if GRIPPER not in self.pos:
            raise RuntimeError("no /joint_states with a gripper: is the arm driver running?")
        self.arm = {n: p for n, p in self.pos.items() if n != GRIPPER}
        self.grip_target = self.pos[GRIPPER]

    def grip(self):
        return self.pos[GRIPPER]

    def current(self):
        return abs(self.eff.get(GRIPPER, float("nan")))

    def send(self):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(self.arm) + [GRIPPER]
        msg.position = [self.arm[n] for n in self.arm] + [float(self.grip_target)]
        self.pub_cmd.publish(msg)

    def set_velocity(self, v):
        self.pub_vel.publish(Int32(data=int(v)))
        time.sleep(0.3)

    def set_cap(self, cap):
        self.pub_cap.publish(Int16(data=int(cap)))

    def pad_state(self):
        out = {}
        for side in ("left", "right"):
            if side in self.pads and time.monotonic() - self.pads[side][0] < 0.5:
                out[side] = self.pads[side][1:]
            else:
                out[side] = (None, None)
        return out

    def both_contact(self):
        p = self.pad_state()
        return bool(p["left"][0] and p["right"][0])

    def any_contact(self):
        p = self.pad_state()
        return bool(p["left"][0] or p["right"][0])

    def close_and_settle(self, target, min_s=3.0, max_s=15.0, tol=0.002):
        """Close toward target; return the jaw gap when both pads first touched (None if never)."""
        self.grip_target = target
        self.send()
        t0, contact_gap = time.monotonic(), None
        last, t_last = self.grip(), t0
        while time.monotonic() - t0 < max_s:
            time.sleep(0.05)
            if contact_gap is None and self.both_contact():
                contact_gap = gap_mm(self.grip())
            if time.monotonic() - t_last >= 0.5:
                now = self.grip()
                if time.monotonic() - t0 >= min_s and abs(now - last) < tol:
                    break
                last, t_last = now, time.monotonic()
        return contact_gap

    def move_arm(self, targets, tol=0.03, timeout=20.0):
        """Move the arm joints (gripper target unchanged). Returns once every joint is within tol, or once the
        arm has stopped moving after at least 1 s (gravity can leave a small steady error)."""
        self.arm.update(targets)
        self.send()
        t0 = time.monotonic()
        last = {n: self.pos.get(n, 0.0) for n in targets}
        t_last = t0
        while time.monotonic() - t0 < timeout:
            time.sleep(0.05)
            if all(abs(self.pos.get(n, 1e9) - v) < tol for n, v in targets.items()):
                time.sleep(0.5)
                return True
            if time.monotonic() - t_last >= 0.5:
                now = {n: self.pos.get(n, 0.0) for n in targets}
                if time.monotonic() - t0 >= 1.0 and all(abs(now[n] - last[n]) < 0.003 for n in targets):
                    err = max(abs(now[n] - targets[n]) for n in targets)
                    print(f"   (arm stopped {err:.3f} rad from the pose)")
                    return True
                last, t_last = now, time.monotonic()
        return False


def ask_mm(prompt):
    while True:
        a = input(prompt).strip()
        if a == "":
            return None
        try:
            return float(a.replace(",", "."))
        except ValueError:
            print("   type a number in mm, or Enter to skip")


def blank(v):
    return "" if v is None else v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, help="e.g. cuphold_10a")
    ap.add_argument("--cap", type=int, required=True, help="hold cap: 10, 15 or 20")
    ap.add_argument("--start-pose", default="sq_cup_paper")
    ap.add_argument("--lift-pose", default="sq_cup_paper_lift")
    ap.add_argument("--lift-velocity", type=int, default=10, help="profile velocity for lift and lower (driver default 40)")
    ap.add_argument("--normal-velocity", type=int, default=40, help="restored at the end")
    ap.add_argument("--setup", default="inverted", help="logged, e.g. inverted or upright")
    ap.add_argument("--poses-file", default="~/Open-Manipulator-X-6/poses.yaml")
    ap.add_argument("--hold-s", type=float, default=5.0)
    ap.add_argument("--payload-g", type=float, default=22.5, help="5 x 10-yen coins = 22.5 g")
    ap.add_argument("--close-travel", type=float, default=1.6,
                    help="rad beyond the start for the closing target (1.6 from fully open = ~15 mm gap)")
    a = ap.parse_args()

    start_pose = load_pose(a.poses_file, a.start_pose)
    lift = load_pose(a.poses_file, a.lift_pose)

    rclpy.init()
    node = CupHold()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    logdir = os.path.expanduser("~/flexigrasp_logs")
    os.makedirs(logdir, exist_ok=True)
    path = os.path.join(logdir, f"{datetime.now():%Y%m%d_%H%M%S}_{a.label}_hold.csv")
    row = dict(label=a.label, setup=a.setup, lift_velocity=a.lift_velocity, cap=a.cap, cap_force_N=round(N_PER_A * A_PER_CAP * a.cap, 2),
               payload_g=a.payload_g, outcome="", peak_current_A="", force_est_N="",
               gap_contact_mm="", gap_gripped_mm="", compression_mm="",
               left_total="", right_total="", pads_per_N="",
               gap_hold_start_mm="", gap_hold_end_mm="", pads_hold_start="", pads_hold_end="",
               across_gripped_mm="", across_after_mm="", along_after_mm="", note="")
    peak = [0.0]

    def event(phase, **extra):
        cur = node.current()
        if cur == cur:
            peak[0] = max(peak[0], cur)
        p = node.pad_state()
        msg = dict(t_wall=round(time.time(), 3), label=a.label, phase=phase, cap=a.cap,
                   current_A=round(cur, 4), gap_mm=round(gap_mm(node.grip()), 2),
                   left_total=p["left"][1], right_total=p["right"][1],
                   left_contact=p["left"][0], right_contact=p["right"][0], **extra)
        node.pub_step.publish(String(data=json.dumps(msg)))
        return msg

    def pad_sum():
        p = node.pad_state()
        return sum(v for v in (p["left"][1], p["right"][1]) if v is not None)

    try:
        node.wait_for_state()
        print(f"Logging to {path}")
        far = {n for n, v in lift.items() if n in start_pose and abs(v - start_pose[n]) > 0.3}
        print(f"Cap {a.cap} (~{row['cap_force_N']} N). Lift '{a.lift_pose}' vs '{a.start_pose}': "
              + ", ".join(f"{n} {v - start_pose.get(n, v):+.3f}" for n, v in lift.items()) + " rad.")
        if far:
            print(f"   WARNING: the lift moves {sorted(far)} by more than 0.3 rad. A short lift is a few cm.")
            if input("   Continue anyway? [y/N] ").strip().lower() != "y":
                row["note"] = "aborted before closing"
                return
        input(f"Gripper will open and the arm move to '{a.start_pose}'. Area clear? Press Enter... ")
        node.grip_target = OPEN_RAD
        node.set_velocity(a.normal_velocity)
        if not node.move_arm(start_pose):
            print("   (start pose not reached within 20 s)")
        time.sleep(1.0)
        start = dict(start_pose)
        input("Cup (with coins) in place, nothing touching the pads? Press Enter to re-zero and close... ")

        if node.rezero.wait_for_service(timeout_sec=2.0):
            node.rezero.call_async(Trigger.Request()); time.sleep(1.0)
        else:
            print("   (pad re-zero service not found; continuing)")

        # 1. close straight at the hold cap
        node.set_cap(a.cap); time.sleep(0.2)
        contact = node.close_and_settle(node.grip() + a.close_travel)
        ev = event("gripped", contact_gap_mm=contact)
        force = N_PER_A * peak[0]
        row.update(peak_current_A=round(peak[0], 4), force_est_N=round(force, 2),
                   gap_gripped_mm=ev["gap_mm"], left_total=ev["left_total"], right_total=ev["right_total"])
        if not node.any_contact():
            print(f"\nThe pads report no contact, but the jaw stopped at {ev['gap_mm']} mm "
                  f"(current {node.current():.3f} A). The cup may be gripped off the pads.")
            if input("   Is the cup gripped? [y continue / Enter open and stop] ").strip().lower() != "y":
                row.update(outcome="stalled", note="no pad contact; experimenter: not gripped")
                return
            row["note"] = "gripped off the pads (pads report no contact)"
        if contact is None:
            if not row["note"]:
                row["note"] = "only one pad in contact"
                print("   WARNING: only one pad in contact (cup off-centre?).")
        else:
            row.update(gap_contact_mm=round(contact, 2), compression_mm=round(contact - ev["gap_mm"], 2))
        if force > 0:
            row["pads_per_N"] = round(pad_sum() / force, 1)
        print(f"\nGripped: current {node.current():.3f} A, force ~{force:.1f} N, jaw gap {ev['gap_mm']} mm, "
              f"compression {row['compression_mm'] if row['compression_mm'] != '' else '?'} mm, pads L {ev['left_total']} R {ev['right_total']}")
        row["across_gripped_mm"] = blank(ask_mm("   Across width while gripped (mm)? [Enter skip] "))

        # 2. lift and hold
        input("Press Enter to lift... ")
        node.set_velocity(a.lift_velocity)
        if not node.move_arm(lift):
            print("   (lift pose not reached within 20 s; holding where it is)")
        g0, p0 = gap_mm(node.grip()), pad_sum()
        event("hold_start")
        print(f"Holding {a.hold_s:.0f} s ...")
        time.sleep(a.hold_s)
        g1, p1 = gap_mm(node.grip()), pad_sum()
        event("hold_end")
        row.update(gap_hold_start_mm=round(g0, 2), gap_hold_end_mm=round(g1, 2),
                   pads_hold_start=round(p0, 1), pads_hold_end=round(p1, 1))
        hint = ""
        if abs(g1 - g0) > 1.0 or (p0 > 0 and p1 < 0.7 * p0) or not node.any_contact():
            hint = "  (pads or jaw changed: possible slip)"
        print(f"   jaw {g0:.1f} -> {g1:.1f} mm, pads {p0:.0f} -> {p1:.0f}{hint}")
        ans = input("   Held? [Enter yes, s slipped, d dropped] ").strip().lower()[:1]
        row["outcome"] = {"s": "slipped", "d": "dropped"}.get(ans, "held")
        event("outcome", outcome=row["outcome"])

        # 3. lower and release
        input("Press Enter to lower and open... ")
        if not node.move_arm(start):
            print("   (start pose not reached within 20 s)")
        node.grip_target = OPEN_RAD
        node.send(); time.sleep(1.5)
        event("released")
        row["across_after_mm"] = blank(ask_mm("Across width after release (mm)? [Enter skip] "))
        row["along_after_mm"] = blank(ask_mm("Along width after release (mm, measured separately)? [Enter skip] "))
        note = input("Note? [Enter none] ").strip()
        if note:
            row["note"] = (row["note"] + "; " if row["note"] else "") + note
        print(f"Done: {row['outcome']}.")
    except KeyboardInterrupt:
        print("\nStopped: opening the gripper.")
        row["note"] = (row["note"] + "; " if row["note"] else "") + "stopped with Ctrl-C"
    finally:
        try:
            node.grip_target = OPEN_RAD
            node.send(); time.sleep(0.5)
            node.set_velocity(a.normal_velocity)
        except Exception:
            pass
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row))
            w.writeheader(); w.writerow(row)
        print(f"Saved {path}")
        executor.shutdown()
        spin_thread.join(timeout=2.0)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()