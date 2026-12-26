"""Gazebo Transport I/O for the multi-vehicle moving mission."""
import math
import threading
import time
from collections import deque

import numpy as np
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.image_pb2 import Image
from gz.msgs10.pose_pb2 import Pose
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.msgs10.twist_pb2 import Twist
from gz.msgs10.world_stats_pb2 import WorldStatistics
from gz.transport13 import Node

WORLD = "traffic_mission"
DRONE = "x500_mono_cam_down_0"
VEHICLES = ["carrier_a", "target_b", "car_c", "car_d", "car_e"]
CARRIER = "carrier_a"
TARGET = "target_b"
ROOF_TOP = 0.44


class GzIO:
    def __init__(self, world=WORLD, drone=DRONE):
        self.world = world
        self.drone = drone
        self.node = Node()
        self.lock = threading.Lock()
        self.rgb = None
        self.frame_id = 0
        self.frame_time = 0.0
        self.frame_sim_time = 0.0
        self.poses = {}
        self.pose_hist = deque(maxlen=800)   # (sim_stamp, drone_pose) at 50 Hz
        self.sim_time = None
        self.node.subscribe(Image, f"/world/{world}/model/{drone}/link/camera_link/sensor/imager/image", self._on_image)
        self.node.subscribe(Pose_V, f"/world/{world}/dynamic_pose/info", self._on_pose)
        self.node.subscribe(WorldStatistics, "/stats", self._on_stats)
        self.cmd_pubs = {name: self.node.advertise(f"/model/{name}/cmd_vel", Twist) for name in VEHICLES}

    def _on_image(self, msg):
        w, h, step = msg.width, msg.height, msg.step
        channels = step // w
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((h, step))[:, : w * channels].reshape((h, w, channels))
        rgb = arr[:, :, :3].copy()
        with self.lock:
            self.rgb = rgb
            self.frame_id += 1
            self.frame_time = time.time()
            # Gazebo camera header stamp = simulation time at frame capture.
            # Used to look up the attitude/pose at capture time for tilt
            # compensation and to compensate image-pipeline latency.
            self.frame_sim_time = float(msg.header.stamp.sec) + 1e-9 * float(msg.header.stamp.nsec)

    def _on_pose(self, msg):
        new = {}
        for p in msg.pose:
            new[p.name] = (p.position.x, p.position.y, p.position.z,
                           p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z)
        stamp = float(msg.header.stamp.sec) + 1e-9 * float(msg.header.stamp.nsec)
        if stamp <= 0:
            stamp = self.sim_time if self.sim_time is not None else 0.0
        dp = new.get(self.drone)
        with self.lock:
            self.poses.update(new)
            if dp is not None:
                self.pose_hist.append((stamp, dp))

    def _on_stats(self, msg):
        self.sim_time = msg.sim_time.sec + msg.sim_time.nsec * 1e-9

    def now(self):
        return self.sim_time if self.sim_time is not None else 0.0

    def wait_ready(self, timeout=12.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            with self.lock:
                if self.rgb is not None and self.drone in self.poses and all(v in self.poses for v in VEHICLES):
                    return True
            time.sleep(0.05)
        return False

    def pose(self, name):
        with self.lock:
            return self.poses.get(name)

    def pose_at(self, t_query):
        """Interpolate the drone pose at a Gazebo simulation timestamp (from Pose_V header)."""
        with self.lock:
            hist = list(self.pose_hist)
        if not hist:
            return self.pose(self.drone)
        if t_query <= hist[0][0]:
            return hist[0][1]
        if t_query >= hist[-1][0]:
            return hist[-1][1]
        for i in range(len(hist) - 1, 0, -1):
            t1, p1 = hist[i]
            t0, p0 = hist[i - 1]
            if t0 <= t_query <= t1:
                a = (t_query - t0) / max(t1 - t0, 1e-9)
                p = tuple((1.0 - a) * p0[j] + a * p1[j] for j in range(7))
                qn = math.sqrt(sum(p[j] * p[j] for j in range(3, 7)))
                if qn > 1e-9:
                    p = p[:3] + tuple(p[j] / qn for j in range(3, 7))
                return p
        return hist[-1][1]

    def snapshot(self):
        with self.lock:
            if self.rgb is None:
                return None
            return self.frame_id, self.frame_time, self.rgb.copy()

    def snapshot_with_time(self):
        with self.lock:
            if self.rgb is None:
                return None
            return self.frame_id, self.frame_time, self.frame_sim_time, self.rgb.copy()

    def set_pose(self, name, x, y, z=0.0, yaw_deg=0.0):
        req = Pose()
        req.name = name
        req.position.x = float(x)
        req.position.y = float(y)
        req.position.z = float(z)
        yaw = math.radians(yaw_deg)
        req.orientation.w = math.cos(yaw / 2.0)
        req.orientation.z = math.sin(yaw / 2.0)
        ok, rep = self.node.request(f"/world/{self.world}/set_pose", req, Pose, Boolean, 3000)
        return bool(ok and rep.data)

    def command_vehicle(self, name, vx_east=0.0, vy_north=0.0):
        """Send desired world-frame velocity to a vehicle's VelocityControl plugin."""
        msg = Twist()
        msg.linear.x = float(vx_east)
        msg.linear.y = float(vy_north)
        self.cmd_pubs[name].publish(msg)

    def command_all(self, vx_east=0.0, vy_north=0.0):
        for n in VEHICLES:
            self.command_vehicle(n, vx_east, vy_north)


def quat_to_yaw(qw, qx, qy, qz):
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
