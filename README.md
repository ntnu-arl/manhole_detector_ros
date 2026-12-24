# BWT opening detector on ROS 2 Jazzy

This package provides the two native executables used in the GBPlanner3 ballast water tank simulation on Ubuntu 24.04. Build against the matching ROS 2 `planner_msgs` package with ament, PCL, OpenCV, cv_bridge, pcl_conversions and TF2. Run the installed integration test after building.

```bash
colcon build --packages-select manhole_detector
source install/local_setup.bash
colcon test --packages-select manhole_detector --return-code-on-test-failure
colcon test-result --verbose
ros2 launch manhole_detector bwt.launch.py
```

The launch accepts `pointcloud`, `odometry` and `use_sim_time`. The defaults are `/rmf_obelix/velodyne_points`, `/rmf_obelix/ground_truth/odometry_throttled` and `true`. Supply a TF transform from the cloud frame into `world` at the scan time. For the full inspection simulation use the GBPlanner3 guide in `ci/inspection/README.md`. That launch already starts both nodes.

* `depth_img_publisher` takes an organized, little-endian XYZ float32 cloud. It preserves the header, clips invalid and distant returns at 5 m, flips both axes and publishes a 32FC1 range image on `/img_node/range_image`.
* `manhole_detector_node` pairs the image with the nearest cloud in its ten-scan buffer. It accepts 32FC1, mono16 and 16UC1 images with matching dimensions. The BWT profile uses 64 lidar rows. The filter skips non-finite returns before plane fitting.
* `/stable_detections` carries `planner_msgs/msg/MultipleOpeningDetections`. Inspect the world-frame poses on `/stable_detections_vis`. The Trigger service `/reset_detection_poses` clears the attempt poses. It leaves the persistent detection list intact.

The BWT YAML preserves the Noetic settings, including the original parameter spelling `min_detection_to_be_permenant`. Two type prefixes in the old YAML were removed from key names. The test exercises organized scan validation, range conversion, repeated detection of a synthetic opening, a translated TF and reset. Real detection accuracy and hardware timing remain unverified. The legacy Eagle profile and ROS 1 launch files are retained as references and excluded from installation.
