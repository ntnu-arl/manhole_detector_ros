#include "manhole_detector/organized_cloud.hpp"
#include <cmath>
#include <cv_bridge/cv_bridge.hpp>
#include <pcl_conversions/pcl_conversions.h>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>

int main(int argc, char** argv) {
  using Cloud = sensor_msgs::msg::PointCloud2;
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>("depth_img_publisher");
  auto output = node->create_publisher<sensor_msgs::msg::Image>("depth_img_out", 1);
  auto sub = node->create_subscription<Cloud>("input_cloud", rclcpp::SensorDataQoS().keep_last(1),
      [output](const Cloud& msg) {
        if (!manhole_detector::organizedXYZ(msg)) return;
        pcl::PointCloud<pcl::PointXYZ> cloud;
        pcl::fromROSMsg(msg, cloud);
        cv::Mat ranges(msg.height, msg.width, CV_32F);
        for (size_t i = 0; i < cloud.size(); ++i) {
          const auto& p = cloud.points[i];
          const double distance = std::sqrt(p.x*p.x + p.y*p.y + p.z*p.z);
          ranges.ptr<float>()[i] = std::isfinite(distance) ? std::min(5., distance) : 5.;
        }
        // Noetic flips the range image once vertically and once horizontally.
        cv::flip(ranges, ranges, -1);
        output->publish(*cv_bridge::CvImage(msg.header, "32FC1", ranges).toImageMsg());
      });
  rclcpp::spin(node);
  rclcpp::shutdown();
}
