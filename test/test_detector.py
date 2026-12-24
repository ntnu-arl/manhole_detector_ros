"""Check the two installed ROS 2 processes with a synthetic wall and opening."""
from pathlib import Path
import os
import secrets
import signal
import subprocess
import time

from geometry_msgs.msg import TransformStamped
import numpy as np
from planner_msgs.msg import MultipleOpeningDetections
import rclpy
from sensor_msgs.msg import Image, PointCloud2, PointField
from std_srvs.srv import Trigger
from tf2_ros import StaticTransformBroadcaster
import yaml


def test_bwt_configuration():
    config = Path(__file__).resolve().parents[1] / "config"
    ros1 = yaml.safe_load((config / "manhole_detector.yaml").read_text())
    ros2 = yaml.safe_load((config / "bwt.yaml").read_text())["/**"]["ros__parameters"]
    assert {k.split()[-1]: v for k, v in ros1.items()} == ros2


def test_detector(tmp_path, monkeypatch):
    monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
    monkeypatch.setenv("ROS_DOMAIN_ID", str(190 + secrets.randbelow(25)))
    monkeypatch.setenv("ROS_LOG_DIR", str(tmp_path))
    for name in ("ROS_DISCOVERY_SERVER", "ROS_STATIC_PEERS", "ROS_LOCALHOST_ONLY"):
        monkeypatch.delenv(name, raising=False)
    rclpy.init()
    node = rclpy.create_node("detector_check")
    points = node.create_publisher(PointCloud2, "rmf_obelix/velodyne_points", 5)
    images, detections = [], []
    node.create_subscription(Image, "img_node/range_image", images.append, 5)
    node.create_subscription(MultipleOpeningDetections, "stable_detections", detections.append, 5)
    reset = node.create_client(Trigger, "reset_detection_poses")
    static = StaticTransformBroadcaster(node)
    tf = TransformStamped()
    tf.header.frame_id, tf.child_frame_id = "world", "test_laser"
    tf.transform.rotation.w = 1.
    tf.transform.translation.y = 1.
    static.sendTransform(tf)
    process = subprocess.Popen(["ros2", "launch", "manhole_detector", "bwt.launch.py",
                                "use_sim_time:=false"], start_new_session=True)

    def wait(predicate, limit=4):
        end = time.monotonic() + limit
        while not predicate():
            assert process.poll() is None, "Detector exited"
            assert time.monotonic() < end, (len(images), len(detections))
            rclpy.spin_once(node, timeout_sec=.04)

    try:
        wait(lambda: reset.service_is_ready() and points.get_subscription_count() == 2
             and node.count_publishers("img_node/range_image") == 1
             and node.count_publishers("stable_detections") == 1, 12)
        cloud = PointCloud2()
        cloud.header.frame_id = "test_laser"
        cloud.height, cloud.width, cloud.point_step = 64, 96, 12
        cloud.row_step = cloud.width * cloud.point_step
        cloud.fields = [PointField(name=name, offset=i*4, datatype=PointField.FLOAT32, count=1)
                        for i, name in enumerate("xyz")]
        row, col = np.indices((64, 96))
        # Slightly uneven wall at 2 m with a 0.55 by 0.84 m opening.
        xyz = np.stack([2.+.007*np.cos(row+col), (col-47.5)*.025, (row-31.5)*.03], axis=-1).astype("<f4")
        xyz[18:46, 37:59, 0] = 4.
        xyz[0, 0, 0], xyz[0, 1, 0], xyz[0, 2, 0] = np.inf, np.nan, 9.
        cloud.data = xyz.tobytes()
        # Allow DDS endpoints to match before the first best-effort sample.
        start = time.monotonic()
        wait(lambda: time.monotonic() - start > .65)
        cloud.fields[-1].offset = 12
        points.publish(cloud)
        cloud.fields[-1].offset = 8
        cloud.height = 1
        points.publish(cloud)
        cloud.height = 64
        # Exercise the ten-frame nearest-time buffer and the persistence filter.
        for i in range(18):
            cloud.header.stamp = node.get_clock().now().to_msg()
            points.publish(cloud)
            wait(lambda: images and images[-1].header.stamp == cloud.header.stamp)
            wait(lambda: len(detections) >= i+1)
        assert len(images) == 18
        image = images[-1]
        assert image.header == cloud.header and image.encoding == "32FC1"
        actual = np.frombuffer(image.data, dtype="<f4").reshape((64, 96))
        expected = np.nan_to_num(np.linalg.norm(xyz, axis=2), nan=5.).clip(max=5.)
        np.testing.assert_allclose(actual, expected[::-1, ::-1], atol=1e-5)
        poses = [d.pose.position for d in detections[-1].multiple_detections]
        assert any(np.linalg.norm([p.x-2, p.y-1, p.z]) < .08 for p in poses), poses
        future = reset.call_async(Trigger.Request())
        wait(future.done)
        assert future.result().success
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=6)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        node.destroy_node()
        rclpy.shutdown()
