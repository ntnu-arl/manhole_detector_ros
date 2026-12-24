#pragma once
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <planner_msgs/msg/multiple_opening_detections.hpp>
#include <tf2_ros/buffer.hpp>
#include <tf2_ros/transform_listener.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <cv_bridge/cv_bridge.hpp>
#include <opencv2/imgproc.hpp>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/sample_consensus/method_types.h>
#include <pcl/sample_consensus/model_types.h>
#include <pcl/segmentation/sac_segmentation.h>
#include <pcl/search/kdtree.h>
#include <pcl/common/pca.h>
#include <pcl/filters/crop_box.h>

struct ManholeDetection
{
	int id;
	bool seen_sufficiently = false;
	std::vector<Eigen::Vector4d> detections;
	std::vector<int> detection_buffer;
	Eigen::Vector3d mean_pos;
	double mean_yaw;
};

class ManholeDetector : public rclcpp::Node
{
private:
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_depth_img_;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_cloud_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr sub_odom_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_contour_pcl_;
    rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr pub_contour_centroid_, pub_detections_vis_, pub_processed_cloud_;
    rclcpp::Publisher<planner_msgs::msg::MultipleOpeningDetections>::SharedPtr pub_detections_;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pub_detection_odom_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_contour_img_, pub_cropped_img_;
    rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr srv_reset_detection_poses_;
    tf2_ros::Buffer tf_buffer_;
    tf2_ros::TransformListener listener_;

	std::vector<ManholeDetection> manhole_detections_;

	bool first_detection_ = false;
	Eigen::Vector3d first_mh_location_;
	geometry_msgs::msg::PoseArray detection_attempt_poses_;

	// Point cloud buffer
	std::vector<sensor_msgs::msg::PointCloud2> pcl_cloud_buffer_;
	std::mutex pcl_msg_queue_mutex_;
	std::vector<std::vector<pcl::PointXYZI>> depth_img_to_pcl_map_;

	int manhole_count_ = 0;

	// Parameters
	Eigen::Vector3d manhole_bounding_box_size_min_, manhole_bounding_box_size_max_;
	int canny_low_thres_;
	int slack_;
	int col_offset_, row_offset_;
	double cluster_radius_;
	int buffer_size_;
	int min_detection_to_be_permenant_;
	double min_manhole_robot_distance_;
	double max_normal_pitch_;
	Eigen::Vector2i indices_to_crop_;
	bool crop_out_rows_;
	Eigen::Vector3d mh_centroid_bbox_;
	int max_points_inside_mh_;
	bool use_px_offsets_;
	int num_laser_beams_;

	std::vector<int> px_offsets_;

	void truncateYaw(double &yaw)
	{
		if (yaw > M_PI)
		{
			yaw -= 2 * M_PI;
		}
		if (yaw < -M_PI)
		{
			yaw += 2 * M_PI;
		}
	}

	void correctDetectionYaw(double &yaw)
	{
		if (yaw > M_PI)
		{
			yaw -= 2 * M_PI;
		}
		if (yaw < -M_PI)
		{
			yaw += 2 * M_PI;
		}

		if (yaw > M_PI / 2.0)
		{
			yaw -= M_PI;
		}
		if (yaw < -M_PI / 2.0)
		{
			yaw += M_PI;
		}
	}

	void correctDetectionYaw(double &yaw, double mean_yaw)
	{
		if (yaw > M_PI)
		{
			yaw -= 2 * M_PI;
		}
		if (yaw < -M_PI)
		{
			yaw += 2 * M_PI;
		}


		double d_yaw = yaw - mean_yaw;
		if (d_yaw > M_PI)
		{
			d_yaw -= 2 * M_PI;
		}
		if (d_yaw < -M_PI)
		{
			d_yaw += 2 * M_PI;
		}

		if (d_yaw > M_PI / 2.0)
		{
			d_yaw -= M_PI;
		}
		if (d_yaw < -M_PI / 2.0)
		{
			d_yaw += M_PI;
		}

		yaw = mean_yaw + d_yaw;
		if (yaw > M_PI)
		{
			yaw -= 2 * M_PI;
		}
		if (yaw < -M_PI)
		{
			yaw += 2 * M_PI;
		}
	}

	Eigen::Vector3d manhole_pos;
	nav_msgs::msg::Odometry current_odom_;

public:
	ManholeDetector();

	// Callbacks
	void depthImgCallback(const sensor_msgs::msg::Image::ConstSharedPtr &img);
	void pclCallback(const sensor_msgs::msg::PointCloud2::ConstSharedPtr &pcl_msg);
	void odomCallback(const nav_msgs::msg::Odometry &odom);
	// Core Detection
	void detectClosedContours(cv::Mat &img, cv::Mat &out_img, std::vector<std::vector<cv::Point>> &closed_contours);
	void filterContours(std::vector<std::vector<cv::Point>> &closed_contours, pcl::PointCloud<pcl::PointXYZ> &cloud, cv::Mat image);
	void filterContours(cv::Mat &contours_img, pcl::PointCloud<pcl::PointXYZ> &cloud);
	void reindexContours(std::vector<std::vector<cv::Point>> &closed_contours, std::vector<std::vector<cv::Point>> &out_contours);

	// Utils
	void findCorrespondingPointCloud(const sensor_msgs::msg::Image::ConstSharedPtr &img, pcl::PointCloud<pcl::PointXYZ> &cloud);
	double getDistance(pcl::PointXYZ pt) { return std::sqrt(pt.x * pt.x + pt.y * pt.y + pt.z * pt.z); }
	void drawContours(cv::Mat &image, std::vector<std::vector<cv::Point>> closed_contours);

	bool getStableManholes(std::vector<ManholeDetection> &detections);
	void reEvaluate(int id);

	// Params
	bool loadParams();
};
