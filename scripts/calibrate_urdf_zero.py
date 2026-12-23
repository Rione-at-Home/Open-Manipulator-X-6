#!/usr/bin/env python3
"""
Find how the arm driver's joint angles map to the URDF's joint angles, and convert the
joint limits measured by find_joint_limits.py into URDF limits.

The driver publishes raw servo angles (no offset, no sign flip), while the URDF's zero is
the pose the arm had when it was exported from SolidWorks. For each joint this script finds
    urdf_angle = sign * (driver_angle - driver_angle_at_urdf_zero)

READ-ONLY: it only listens to /joint_states. It never commands the arm or changes torque.
Run it with arm_driver running, and make the arm limp yourself when asked, e.g.
    ros2 topic pub --once /arm_hand_guide std_msgs/msg/Bool "{data: true}"
and afterwards
    ros2 topic pub --once /arm_hand_guide std_msgs/msg/Bool "{data: false}"

Output: config/urdf_joint_calibration.yaml (path can be changed with --out)
"""
import argparse, math, os, threading, time
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

# driver name -> URDF name
JOINT_MAP = [("joint1", "joint_1"), ("joint2", "joint_2"), ("joint3", "joint_3"),
             ("joint4", "joint_4"), ("joint5", "joint_5"), ("wrist_rotate", "joint_6")]

# What a POSITIVE URDF rotation looks like, starting from the URDF zero pose.
# "Forward" = the way the gripper points in the zero pose; "left/right" = as seen standing
# behind the arm and looking forward. Worked out from the URDF by forward kinematics.
POSITIVE_MOTION = {
    "joint_1": "turn the whole arm so the gripper swings to the RIGHT (clockwise seen from above)",
    "joint_2": "move the elbow (joint 3) DOWN",
    "joint_3": "tilt the forearm so the wrist moves FORWARD",
    "joint_4": "tilt the wrist so the joint-5 motor moves UP",
    "joint_5": "swing the gripper to the RIGHT",
    "joint_6": "roll the gripper so the LEFT finger moves DOWN (like turning a steering wheel to the left)",
}

ZERO_POSE = """
URDF zero pose (the left panel of urdf_check.png):
  - upper arm (joint 2 -> joint 3) horizontal, pointing BACKWARD, away from the gripper side
  - forearm (joint 3 -> joint 4) pointing straight UP
  - wrist section (joint 4 -> joint 5) horizontal, pointing FORWARD
  - gripper pointing straight FORWARD, in line with the wrist section, fingers side by side
    left/right (not one above the other)
  - whole arm lying in one vertical plane
Match it as closely as you can by eye; a few degrees off is fine for designing the shells."""

# Limits from your find_joint_limits.py run (degrees, driver frame). Edit if you re-run it.
MEASURED_LIMITS_DEG = {
    "joint1": (-328.4, 485.9), "joint2": (-118.4, 118.3), "joint3": (-119.5, 88.1),
    "joint4": (-57.0, 157.7), "joint5": (-86.0, 94.5), "wrist_rotate": (13.3, 267.3),
}


class Listener(Node):
    def __init__(self):
        super().__init__("urdf_zero_calibration")
        self.lock = threading.Lock()
        self.samples = []
        self.create_subscription(JointState, "/joint_states", self.cb, 10)

    def cb(self, msg):
        with self.lock:
            self.samples.append((time.time(), dict(zip(msg.name, msg.position))))
            self.samples = self.samples[-200:]

    def average(self, seconds=0.6):
        time.sleep(seconds)
        now = time.time()
        with self.lock:
            recent = [s for t, s in self.samples if now - t <= seconds]
        if not recent:
            raise RuntimeError("No /joint_states received. Is arm_driver running?")
        return {n: math.degrees(sum(s[n] for s in recent if n in s) / len(recent))
                for n in recent[-1]}


def ask(prompt):
    return input(prompt).strip().lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/Open-Manipulator-X-6/config/urdf_joint_calibration.yaml"))
    args = ap.parse_args()

    rclpy.init()
    node = Listener()
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    time.sleep(1.0)
    node.average()  # fails early if nothing is published

    print("Make the arm joints limp now (hand-guide on), and SUPPORT THE ARM.")
    print(ZERO_POSE)
    ask("\nHold the arm in that pose and press Enter... ")
    zero = node.average(1.0)
    for d, u in JOINT_MAP:
        print(f"   {d:13s} at URDF zero: {zero[d]:8.1f} deg")

    result = {}
    for d, u in JOINT_MAP:
        print(f"\n--- {d}  (URDF {u}) ---")
        print(f"   From the zero pose, {POSITIVE_MOTION[u]}, by about 20-30 deg. Keep the other joints still.")
        if ask("   Enter when done (s: skip this joint) ") == "s":
            continue
        now = node.average()
        delta = now[d] - zero[d]
        if abs(delta) < 8:
            print(f"   Only {delta:.1f} deg of motion seen on {d}; skipped. Re-run and move it further.")
            continue
        sign = 1 if delta > 0 else -1
        print(f"   moved {delta:+.1f} deg on the driver -> sign {sign:+d}")

        # Present Position can shift by whole turns after a power cycle, so check this session
        # against the measured limits by visiting one end stop (not for joint1: cable-limited).
        k = 0
        if d != "joint1":
            print("   Now move it slowly to EITHER end stop (gently, no forcing).")
            if ask("   Enter at the stop (s: skip this check) ") != "s":
                end = node.average()[d]
                lo, hi = MEASURED_LIMITS_DEG[d]
                best = min(((abs(end - (L + 360 * kk)), kk, L) for L in (lo, hi) for kk in (-2, -1, 0, 1, 2)))
                err, k, which = best
                print(f"   stop read {end:.1f} deg, matches measured {which:.1f}"
                      f"{'' if k == 0 else f' shifted by {360*k:+d}'} (off by {err:.1f} deg)")
                if err > 10:
                    print("   WARNING: more than 10 deg from the measured stop. Check this joint's limits.")
        result[d] = dict(urdf=u, sign=sign, driver_deg_at_urdf_zero=round(zero[d], 2), turn_shift=k)
        ask("   Put this joint back to the zero pose and press Enter... ")

    lines = ["# urdf_angle = sign * (driver_angle - driver_deg_at_urdf_zero)   (degrees)",
             "# turn_shift: whole turns between this session's readings and the limits run",
             "# urdf_limits_deg: the measured limits converted to the URDF frame", "joints:"]
    print("\n=== Result ===")
    for d, r in result.items():
        lo, hi = MEASURED_LIMITS_DEG[d]
        z = r["driver_deg_at_urdf_zero"] - 360 * r["turn_shift"]  # zero in the limits run's frame
        a, b = sorted((r["sign"] * (lo - z), r["sign"] * (hi - z)))
        r["urdf_limits_deg"] = [round(a, 1), round(b, 1)]
        print(f"   {d:13s} -> {r['urdf']}: sign {r['sign']:+d}, zero at {r['driver_deg_at_urdf_zero']:.1f}, "
              f"URDF limits {a:7.1f} .. {b:7.1f} deg")
        lines += [f"  {d}:", f"    urdf: {r['urdf']}", f"    sign: {r['sign']}",
                  f"    driver_deg_at_urdf_zero: {r['driver_deg_at_urdf_zero']}",
                  f"    turn_shift: {r['turn_shift']}", f"    urdf_limits_deg: {r['urdf_limits_deg']}"]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nSaved {args.out}")
    print("Turn hand-guide off again so the arm holds its pose.")
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()