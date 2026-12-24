#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <sensor_msgs/msg/point_cloud2.hpp>

namespace manhole_detector {
// PCL needs valid float fields and strides before it can index an organized scan.
inline bool organizedXYZ(const sensor_msgs::msg::PointCloud2& cloud) {
  using Field = sensor_msgs::msg::PointField;
  if (cloud.height < 2 || !cloud.width || cloud.is_bigendian ||
      cloud.width > std::numeric_limits<int>::max() ||
      cloud.height > std::numeric_limits<int>::max() ||
      cloud.point_step < 3 * sizeof(float) ||
      uint64_t(cloud.width) * cloud.point_step > cloud.row_step ||
      uint64_t(cloud.row_step) * cloud.height != cloud.data.size()) return false;
  for (const auto* name : {"x", "y", "z"}) {
    auto field = std::find_if(cloud.fields.begin(), cloud.fields.end(),
                              [name](const auto& entry) { return entry.name == name; });
    if (field == cloud.fields.end() || field->datatype != Field::FLOAT32 ||
        field->count != 1 || field->offset > cloud.point_step - sizeof(float)) return false;
  }
  return true;
}
}  // namespace manhole_detector
