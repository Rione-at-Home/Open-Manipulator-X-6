#!/usr/bin/env python3
"""
GRACE grip script. This version has --mode probe (Experiment C); grace and fixed modes come next.

Probe mode (Experiment C, low-cap probe)
  The arm stays where it is (move it to the object with the teach pendant first, then close the pendant),
  or goes to --start-pose. For each object:
    1. Opens the gripper; you place the object and (optionally) enter its width at the grip line.
    2. Re-zeros the pads, takes a 1 s pad baseline.
    3. Closes at the first cap (10). If the jaw reaches the closing target, nothing was gripped: it stops.
    4. Steps through the caps (default 10, 15, 20, 30; --food: 10, 15 only). At every cap it waits until the jaw
       has stopped (at least --settle-s), then logs over the last second: jaw gap (median), current, both pads
       (sum of positive taxels above the baseline), and prints the extra closing per newton (k) and the pad
       counts per newton (p).
    5. Opens fully, asks for the width after and whether there is a visible mark.

  One row per cap goes to ~/flexigrasp_logs/<stamp>_<label>_probe.csv and is published as JSON on /grace/step.
  Ctrl-C opens the gripper.

  Follow-up check for food (30 min later, arm not needed):
      python3 grace_grip.py --followup --label C_banana_1
  appends the mark state to ~/flexigrasp_logs/expC_followup.csv.

Run:
  python3 grace_grip.py --mode probe --label C_block_1 --object block
  python3 grace_grip.py --mode probe --label C_banana_1 --object banana --food --mass-g 118
  python3 grace_grip.py --mode probe --label R_block_1 --object block --reseat-mm 6
"""
import argparse
import collections
import csv
import json
import os
import threading
import time
from datetime import datetime

import numpy as np

A_PER_CAP = 0.00269          # gripper current per cap unit (XM430)
N_PER_A = 35.2               # load cell calibration, 14 Dec 2026 (loading branch)
GRIPPER = "gripper"
OPEN_RAD = -2.80             # fully open
LOG_DIR = os.path.expanduser("~/flexigrasp_logs")


def gap_mm(theta):
    """Pad gap from gripper angle (caliper fit, 12 Dec 2026)."""
    return -7.81899192 * theta ** 2 - 57.36749565 * theta - 44.18362120


def theta_for_gap(gap):
    """Inverse of gap_mm on the gripper's range (-2.8 .. -1.2 rad)."""
    a, b, c = 7.81899192, 57.36749565, 44.18362120 + gap
    return (-b + np.sqrt(b * b - 4 * a * c)) / (2 * a)


def ask_mm(prompt):
    while True:
        a = input(prompt).strip()
        if a == "":
            return ""
        try:
            return float(a.replace(",", "."))
        except ValueError:
            print("   type a number in mm, or Enter to skip")


def ask_mark(prompt):
    a = input(prompt).strip().lower()[:1]
    return {"m": "mark", "c": "crack/crush"}.get(a, "none")


def followup(label):
    os.makedirs(LOG_DIR, exist_ok=True)
    path = os.path.join(LOG_DIR, "expC_followup.csv")
    mark = ask_mark(f"{label}: visible mark now? [Enter none, m mark/bruise/dent, c crack/crush] ")
    note = input("Note? [Enter none] ").strip()
    new = not os.path.exists(path)
    with open(path, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["t_wall", "label", "mark_followup", "note"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), label, mark, note])
    print(f"Appended to {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["probe"], default="probe")
    ap.add_argument("--label", required=True, help="e.g. C_block_1")
    ap.add_argument("--object", default="", help="object name, e.g. block, banana")
    ap.add_argument("--food", action="store_true", help="stop at cap 15 (food does not recover)")
    ap.add_argument("--caps", default=None, help="comma list; default 10,15,20,30 (food: 10,15)")
    ap.add_argument("--mass-g", type=float, default=None)
    ap.add_argument("--settle-s", type=float, default=3.0, help="minimum time at each cap")
    ap.add_argument("--reseat-mm", type=float, default=0.0,
                    help="before each cap after the first, open this many mm, then close again at the new cap "
                         "(a fresh close overcomes the gearbox's static friction); 0 = plain steps")
    ap.add_argument("--open-cap", type=int, default=60, help="current cap used only while backing off (opening)")
    ap.add_argument("--close-travel", type=float, default=1.6,
                    help="rad beyond fully open for the closing target (1.6 = ~15 mm gap)")
    ap.add_argument("--start-pose", default=None, help="saved pose to move to first (default: stay)")
    ap.add_argument("--poses-file", default="~/Open-Manipulator-X-6/poses.yaml")
    ap.add_argument("--followup", action="store_true", help="30-min mark check only, no robot")
    a = ap.parse_args()
    if a.followup:
        followup(a.label)
        return
    caps = [int(c) for c in (a.caps or ("10,15" if a.food else "10,15,20,30")).split(",")]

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
        print("WARNING: flexigrasp_msgs not found (FlexiGrasp workspace not sourced?): no pad data.")

    class Probe(Node):
        def __init__(self):
            super().__init__("grace_probe")
            self.pos, self.eff = {}, {}
            self.js = collections.deque(maxlen=400)          # (t, gripper rad, |current|)
            self.pad = {s: collections.deque(maxlen=200) for s in ("left", "right")}   # (t, values, total)
            self.vals_field = None
            self.base = {"left": None, "right": None}
            self.create_subscription(JointState, "/joint_states", self.on_js, 10)
            if TactileFrame is not None:
                for side in ("left", "right"):
                    self.create_subscription(TactileFrame, f"/flexigrasp/{side}/frame",
                                             lambda m, s=side: self.on_pad(s, m), qos_profile_sensor_data)
            self.pub_cmd = self.create_publisher(JointState, "/arm_command", 10)
            self.pub_cap = self.create_publisher(Int16, "/arm_gripper_current", 10)
            self.pub_step = self.create_publisher(String, "/grace/step", 10)
            self.rezero = self.create_client(Trigger, "/flexigrasp/rezero_all")
            self.arm, self.grip_target = None, None

        def on_js(self, m):
            self.pos = dict(zip(m.name, m.position))
            if m.effort:
                self.eff = dict(zip(m.name, m.effort))
            if GRIPPER in self.pos:
                self.js.append((time.monotonic(), self.pos[GRIPPER], abs(self.eff.get(GRIPPER, np.nan))))

        def on_pad(self, side, m):
            try:
                if self.vals_field is None:      # the 512-value taxel array, whatever its field name
                    for name in m.get_fields_and_field_types():
                        v = getattr(m, name, None)
                        if hasattr(v, "__len__") and not isinstance(v, str) and len(v) >= 256:
                            self.vals_field = name
                            break
                vals = np.asarray(getattr(m, self.vals_field), dtype=float) if self.vals_field else None
                self.pad[side].append((time.monotonic(), vals, float(m.total)))
            except Exception as e:           # never let a pad message stop the executor
                self.get_logger().warn(f"pad message not read: {e}", throttle_duration_sec=5.0)

        def wait_for_state(self, timeout=10.0):
            t0 = time.monotonic()
            while GRIPPER not in self.pos and time.monotonic() - t0 < timeout:
                time.sleep(0.05)
            if GRIPPER not in self.pos:
                raise RuntimeError("no /joint_states with a gripper: is the arm driver running?")
            self.arm = {n: p for n, p in self.pos.items() if n != GRIPPER}
            self.grip_target = self.pos[GRIPPER]

        def send(self):
            msg = JointState()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.name = list(self.arm) + [GRIPPER]
            msg.position = [self.arm[n] for n in self.arm] + [float(self.grip_target)]
            self.pub_cmd.publish(msg)

        def set_cap(self, cap):
            self.pub_cap.publish(Int16(data=int(cap)))

        def move_arm(self, targets, tol=0.03, timeout=20.0):
            self.arm.update(targets)
            self.send()
            t0, t_last = time.monotonic(), time.monotonic()
            last = {n: self.pos.get(n, 0.0) for n in targets}
            while time.monotonic() - t0 < timeout:
                time.sleep(0.05)
                if all(abs(self.pos.get(n, 1e9) - v) < tol for n, v in targets.items()):
                    return True
                if time.monotonic() - t_last >= 0.5:
                    now = {n: self.pos.get(n, 0.0) for n in targets}
                    if time.monotonic() - t0 >= 1.0 and all(abs(now[n] - last[n]) < 0.003 for n in targets):
                        return True
                    last, t_last = now, time.monotonic()
            return False

        def window(self, seconds=1.0):
            """Gripper samples of the last `seconds`."""
            now = time.monotonic()
            return [s for s in list(self.js) if now - s[0] <= seconds]

        def settle(self, min_s, max_s=12.0, tol=0.002):
            """Wait at least min_s, then until the gripper moved less than tol rad over 0.5 s."""
            t0 = time.monotonic()
            time.sleep(min_s)
            last = self.pos[GRIPPER]
            while time.monotonic() - t0 < max_s:
                time.sleep(0.5)
                now = self.pos[GRIPPER]
                if abs(now - last) < tol:
                    break
                last = now

        def take_baseline(self, seconds=1.0):
            time.sleep(seconds)
            for s in self.pad:
                frames = [v for (t, v, _) in list(self.pad[s]) if v is not None]
                self.base[s] = np.median(np.array(frames[-30:]), axis=0) if frames else None

        def pads_now(self, seconds=1.0):
            """Median over the last second: (positive sum above baseline, published total) per side."""
            out, now = {}, time.monotonic()
            for s in self.pad:
                rec = [(v, tot) for (t, v, tot) in list(self.pad[s]) if now - t <= seconds]
                if not rec:
                    out[s] = ("", "")
                    continue
                if self.base[s] is not None and rec[0][0] is not None:
                    pos = float(np.median([np.clip(v - self.base[s], 0, None).sum() for v, _ in rec]))
                else:
                    pos = ""
                out[s] = (pos, float(np.median([tot for _, tot in rec])))
            return out

    rclpy.init()
    node = Probe()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    os.makedirs(LOG_DIR, exist_ok=True)
    path = os.path.join(LOG_DIR, f"{datetime.now():%Y%m%d_%H%M%S}_{a.label}_probe.csv")
    fields = ["t_wall", "label", "object", "food", "mass_g", "step", "cap", "force_est_N", "current_A",
              "peak_current_A", "gap_mm", "dgap_mm", "k_mm_per_N", "left_pos", "right_pos", "left_total",
              "right_total", "p_counts_per_N", "pads_backoff", "gap_backoff_mm", "width_before_mm", "width_after_mm", "mark_now", "note"]
    fh = open(path, "w", newline="")
    w = csv.DictWriter(fh, fieldnames=fields)
    w.writeheader()
    rows = []

    def write(row):
        full = {k: row.get(k, "") for k in fields}
        w.writerow(full); fh.flush()
        node.pub_step.publish(String(data=json.dumps(full)))

    try:
        node.wait_for_state()
        print(f"Logging to {path}")
        if a.start_pose:
            import yaml
            with open(os.path.expanduser(a.poses_file)) as f:
                data = yaml.safe_load(f) or {}
            poses = data.get("poses", data)
            p = poses[a.start_pose]
            p = p.get("joints", p) if isinstance(p, dict) else p
            node.grip_target = OPEN_RAD
            input(f"Gripper opens and the arm moves to '{a.start_pose}'. Area clear? Press Enter... ")
            node.move_arm({k: float(v) for k, v in p.items() if k != GRIPPER})
        else:
            node.grip_target = OPEN_RAD
            node.send()
            print("Arm held where it is; gripper opening.")
        time.sleep(1.5)
        print(f"Object: {a.object or '?'}  caps {caps}  ({'food: stops at the last cap' if a.food else 'non-food'})")
        width_before = ask_mm("Place the object. Width at the grip line before (mm)? [Enter skip] ")
        input("Nothing touching the pads? Press Enter to re-zero and probe... ")
        if node.rezero.wait_for_service(timeout_sec=2.0):
            node.rezero.call_async(Trigger.Request()); time.sleep(1.0)
        else:
            print("   (pad re-zero service not found; continuing)")
        node.take_baseline()

        target = OPEN_RAD + a.close_travel
        peak, prev = 0.0, None
        for i, cap in enumerate(caps):
            backoff = ""
            backoff_gap = ""
            if i > 0 and a.reseat_mm > 0:
                # re-seat: open a little with a higher current (a low cap cannot always overcome the gearbox's
                # friction in the opening direction either), wait until the jaw is really there, read the pads,
                # then set the new cap and close again
                open_gap = gap_mm(node.pos[GRIPPER]) + a.reseat_mm
                node.set_cap(max(a.open_cap, cap)); time.sleep(0.1)
                node.grip_target = float(theta_for_gap(open_gap))
                node.send()
                t0 = time.monotonic()
                while time.monotonic() - t0 < 3.0 and gap_mm(node.pos[GRIPPER]) < open_gap - 0.5:
                    time.sleep(0.05)
                time.sleep(0.4)
                backoff_gap = gap_mm(node.pos[GRIPPER])
                pb = node.pads_now(0.3)
                backoff = sum(v for v in (pb["left"][0], pb["right"][0]) if v != "")
            node.set_cap(cap); time.sleep(0.2)
            if i == 0 or a.reseat_mm > 0:
                node.grip_target = target
                node.send()
            node.settle(a.settle_s)
            win = node.window(1.0)
            g = float(np.median([gap_mm(s[1]) for s in win]))
            cur = float(np.nanmedian([s[2] for s in win]))
            peak = max(peak, float(np.nanmax([s[2] for s in win])))
            F = N_PER_A * peak
            if i == 0 and node.pos[GRIPPER] >= target - 0.05:
                print(f"\nThe jaw closed to the target ({g:.1f} mm) at cap {cap}: nothing gripped. Stopping.")
                write(dict(t_wall=f"{time.time():.3f}", label=a.label, object=a.object, food=a.food,
                           step=i, cap=cap, gap_mm=f"{g:.2f}", note="nothing gripped"))
                return
            pads = node.pads_now()
            lp, rp = pads["left"][0], pads["right"][0]
            psum = (lp or 0) + (rp or 0) if lp != "" or rp != "" else ""
            row = dict(t_wall=f"{time.time():.3f}", label=a.label, object=a.object, food=a.food,
                       mass_g="" if a.mass_g is None else a.mass_g, step=i, cap=cap,
                       force_est_N=f"{F:.2f}", current_A=f"{cur:.4f}", peak_current_A=f"{peak:.4f}",
                       gap_mm=f"{g:.2f}", left_pos=lp if lp == "" else f"{lp:.0f}",
                       right_pos=rp if rp == "" else f"{rp:.0f}", left_total=pads["left"][1] if pads["left"][1] == "" else f"{pads['left'][1]:.0f}",
                       right_total=pads["right"][1] if pads["right"][1] == "" else f"{pads['right'][1]:.0f}", width_before_mm=width_before,
                       p_counts_per_N="" if psum == "" or F <= 0 else f"{psum / F:.0f}",
                       pads_backoff="" if backoff == "" else f"{backoff:.0f}",
                       gap_backoff_mm="" if backoff_gap == "" else f"{backoff_gap:.2f}")
            line = f"[cap {cap:3d}] force ~{F:.2f} N  jaw {g:.2f} mm"
            if prev is not None and F > prev[1]:
                dg = prev[0] - g
                k = dg / (F - prev[1])
                row.update(dgap_mm=f"{dg:.3f}", k_mm_per_N=f"{k:.2f}")
                line += f"  closed {dg:.2f} mm  k {k:.2f} mm/N"
            line += f"  pads L {row['left_pos']} R {row['right_pos']}  p {row['p_counts_per_N']} /N"
            if backoff != "":
                line += f"  (backed off to {backoff_gap:.1f} mm, pads {backoff:.0f})"
            print(line)
            rows.append(row)
            write(row)
            prev = (g, F)

        node.grip_target = OPEN_RAD
        node.send(); time.sleep(1.5)
        width_after = ask_mm("Opened. Width at the grip line after (mm)? [Enter skip] ")
        mark = ask_mark("Visible mark now? [Enter none, m mark/bruise/dent, c crack/crush] ")
        note = input("Note? [Enter none] ").strip()
        write(dict(t_wall=f"{time.time():.3f}", label=a.label, object=a.object, food=a.food,
                   mass_g="" if a.mass_g is None else a.mass_g, step="release",
                   width_before_mm=width_before, width_after_mm=width_after, mark_now=mark, note=note))
        if a.food:
            print(f"Take a photo now. In ~30 min:  python3 grace_grip.py --followup --label {a.label}")
        print(f"Done. Saved {path}")
    except KeyboardInterrupt:
        print("\nStopped: opening the gripper.")
    finally:
        try:
            node.grip_target = OPEN_RAD
            node.send(); time.sleep(0.5)
        except Exception:
            pass
        fh.close()
        executor.shutdown()
        spin_thread.join(timeout=2.0)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()