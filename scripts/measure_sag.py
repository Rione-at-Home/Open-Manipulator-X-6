#!/usr/bin/env python3
"""
Measure arm sag: command a saved pose, then log how far each arm joint sits from its goal
at 2, 10, 30 and 60 s. Run it once per gain setting and compare.

    ros2 param set /arm_driver arm_position_i_gain 0      # baseline
    python3 measure_sag.py --label I0
    ros2 param set /arm_driver arm_position_i_gain 100
    python3 measure_sag.py --label I100

Error = present - goal, in degrees (negative usually means the joint sits lower under gravity).
One row per checkpoint goes to ~/flexigrasp_logs/sag_<label>.csv (appended).
"""
import argparse
import csv
import math
import os
import threading
import time
from datetime import datetime

import yaml

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Empty, Int32

GRIPPER = "gripper"


def load_pose(path, name):
    with open(os.path.expanduser(path)) as fh:
        data = yaml.safe_load(fh) or {}
    poses = data.get("poses", data) if isinstance(data, dict) else {}
    if name not in poses:
        raise SystemExit(f"Pose '{name}' not in {path}. Saved poses: {list(poses)}")
    p = poses[name]
    if isinstance(p, dict) and "joints" in p:
        p = p["joints"]
    if isinstance(p, dict) and "names" in p and "positions" in p:
        p = dict(zip(p["names"], p["positions"]))
    return {k: float(v) for k, v in p.items() if k != GRIPPER and isinstance(v, (int, float))}


class Sag(Node):
    def __init__(self):
        super().__init__("measure_sag")
        self.pos = {}
        self.create_subscription(JointState, "/joint_states", lambda m: setattr(self, "pos", dict(zip(m.name, m.position))), 10)
        self.pub_cmd = self.create_publisher(JointState, "/arm_command", 10)
        self.pub_vel = self.create_publisher(Int32, "/arm_profile_velocity", 10)
        self.pub_home = self.create_publisher(Empty, "/arm_home", 10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, help="e.g. I0, I100 (the gain setting being tested)")
    ap.add_argument("--pose", default="sq_cup_paper")
    ap.add_argument("--poses-file", default="~/Open-Manipulator-X-6/poses.yaml")
    ap.add_argument("--from-pose", default="", help="saved pose to start from (default: the driver's home), "
                    "so every run arrives the same way")
    ap.add_argument("--checkpoints", default="2,10,30,60", help="seconds after arriving")
    ap.add_argument("--velocity", type=int, default=40)
    a = ap.parse_args()
    goal = load_pose(a.poses_file, a.pose)
    start = load_pose(a.poses_file, a.from_pose) if a.from_pose else None
    marks = [float(x) for x in a.checkpoints.split(",")]

    rclpy.init()
    node = Sag()
    ex = SingleThreadedExecutor(); ex.add_node(node)
    th = threading.Thread(target=ex.spin, daemon=True); th.start()
    path = os.path.expanduser(f"~/flexigrasp_logs/sag_{a.label}.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        t0 = time.monotonic()
        while GRIPPER not in node.pos and time.monotonic() - t0 < 10:
            time.sleep(0.1)
        if GRIPPER not in node.pos:
            raise SystemExit("No /joint_states: is the arm driver running?")
        node.pub_vel.publish(Int32(data=a.velocity)); time.sleep(0.3)

        def send(target):
            m = JointState()
            m.name = list(target)
            m.position = [target[n] for n in target]      # gripper not named: the driver holds it
            node.pub_cmd.publish(m)

        def wait_still(timeout=20.0):
            t, last = time.monotonic(), dict(node.pos)
            while time.monotonic() - t < timeout:
                time.sleep(0.5)
                now = dict(node.pos)
                if all(abs(now.get(n, 0) - last.get(n, 0)) < 0.002 for n in goal):
                    return
                last = now

        input(f"The arm will move to '{a.from_pose or 'home'}', then to '{a.pose}'. Area clear? Press Enter... ")
        if start:
            send(start)
        else:
            node.pub_home.publish(Empty())
        time.sleep(1.0); wait_still()
        send(goal); wait_still()
        t_arrive = time.monotonic()
        print(f"Arrived at '{a.pose}'. Logging errors (present - goal, deg) to {path}")
        new = not os.path.exists(path)
        with open(path, "a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["t_wall", "label", "pose", "seconds"] + [f"{n}_err_deg" for n in goal] + ["max_abs_err_deg"])
            print(f"{'s':>5} " + " ".join(f"{n:>12s}" for n in goal) + f" {'max |err|':>10s}")
            for s in marks:
                while time.monotonic() - t_arrive < s:
                    time.sleep(0.05)
                err = [math.degrees(node.pos[n] - goal[n]) for n in goal]
                mx = max(abs(e) for e in err)
                print(f"{s:5.0f} " + " ".join(f"{e:12.2f}" for e in err) + f" {mx:10.2f}")
                w.writerow([datetime.now().isoformat(timespec="seconds"), a.label, a.pose, s]
                           + [round(e, 3) for e in err] + [round(mx, 3)])
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        ex.shutdown(); th.join(timeout=2.0); node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()