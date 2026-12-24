#include "manhole_detector/manhole_detector.hpp"

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<ManholeDetector>());
  rclcpp::shutdown();
}
