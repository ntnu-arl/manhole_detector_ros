#include "manhole_detector/organized_cloud.hpp"
#include "manhole_detector/manhole_detector.hpp"

ManholeDetector::ManholeDetector()
    : Node("manhole_detector_node"), tf_buffer_(get_clock()), listener_(tf_buffer_, this, true)
{
    if (!loadParams()) throw std::invalid_argument("Invalid detector parameters");
    const auto qos = rclcpp::SensorDataQoS().keep_last(10);
    sub_cloud_ = create_subscription<sensor_msgs::msg::PointCloud2>("pcl_in", qos,
        [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr msg) { pclCallback(msg); });
    sub_depth_img_ = create_subscription<sensor_msgs::msg::Image>("depth_img_in", qos,
        [this](sensor_msgs::msg::Image::ConstSharedPtr msg) { depthImgCallback(msg); });
    sub_odom_ = create_subscription<nav_msgs::msg::Odometry>("odometry", qos,
        [this](const nav_msgs::msg::Odometry& msg) { odomCallback(msg); });
    pub_contour_img_ = create_publisher<sensor_msgs::msg::Image>("contour_img", 1);
    pub_cropped_img_ = create_publisher<sensor_msgs::msg::Image>("cropped_img", 1);
    pub_contour_pcl_ = create_publisher<sensor_msgs::msg::PointCloud2>("contour_pcl", 1);
    pub_contour_centroid_ = create_publisher<geometry_msgs::msg::PoseArray>("contour_centroids", 1);
    pub_detection_odom_ = create_publisher<nav_msgs::msg::Odometry>("detected_locations", 1);
    pub_detections_vis_ = create_publisher<geometry_msgs::msg::PoseArray>("stable_detections_vis", 10);
    pub_detections_ = create_publisher<planner_msgs::msg::MultipleOpeningDetections>("stable_detections", 10);
    pub_processed_cloud_ = create_publisher<geometry_msgs::msg::PoseArray>("detection_attempt", 10);
    srv_reset_detection_poses_ = create_service<std_srvs::srv::Trigger>("reset_detection_poses",
        [this](std_srvs::srv::Trigger::Request::SharedPtr, std_srvs::srv::Trigger::Response::SharedPtr res) {
            detection_attempt_poses_.poses.clear();
            res->success = true;
        });
}

void ManholeDetector::findCorrespondingPointCloud(const sensor_msgs::msg::Image::ConstSharedPtr &img, pcl::PointCloud<pcl::PointXYZ> &cloud)
{
	int closest_pcl = 0;
	int64_t min_time_diff = std::numeric_limits<int64_t>::max();
	for (int i = 0; i < pcl_cloud_buffer_.size(); ++i)
	{
		int64_t diff = std::abs(rclcpp::Time(pcl_cloud_buffer_[i].header.stamp).nanoseconds() - rclcpp::Time(img->header.stamp).nanoseconds());
		if (diff < min_time_diff)
		{
			min_time_diff = diff;
			closest_pcl = i;
		}
	}

	pcl::fromROSMsg(pcl_cloud_buffer_[closest_pcl], cloud);
}

void ManholeDetector::pclCallback(const sensor_msgs::msg::PointCloud2::ConstSharedPtr &pcl_msg)
{
	std::lock_guard<std::mutex> guard(pcl_msg_queue_mutex_);
	if (pcl_msg->height > px_offsets_.size() || !manhole_detector::organizedXYZ(*pcl_msg)) return;
	pcl_cloud_buffer_.insert(pcl_cloud_buffer_.begin(), *pcl_msg);
	if (pcl_cloud_buffer_.size() > 10)
	{
		pcl_cloud_buffer_.pop_back();
	}
}

void ManholeDetector::depthImgCallback(const sensor_msgs::msg::Image::ConstSharedPtr &img)
{
	auto t1 = std::chrono::high_resolution_clock::now();
  	auto t2 = t1;
	depth_img_to_pcl_map_.clear();
	pcl::PointCloud<pcl::PointXYZ> corresponding_pcl;
	if(pcl_cloud_buffer_.empty())
	{
		std::cout << "No point cloud received" << std::endl;
		return;
	}
	findCorrespondingPointCloud(img, corresponding_pcl);
	// std::cout << "Found corresponding cloud" << std::endl;

	cv::Mat img_in;
	cv::Mat depth_img;

	// The original helper publishes floating point metres. Preserve the
    // range values until the same per-frame normalization as mono16 below.
    if (img->width != corresponding_pcl.width || img->height != corresponding_pcl.height ||
        (crop_out_rows_ && indices_to_crop_(1) >= int(img->height) - 1)) return;
    if (img->encoding != "32FC1" && img->encoding != "mono16" && img->encoding != "16UC1") return;
    try {
        img_in = cv_bridge::toCvCopy(img)->image;
    } catch (const cv_bridge::Exception& error) {
        RCLCPP_WARN(get_logger(), "Depth image rejected: %s", error.what());
        return;
    }

	cv::Mat img_div2 = img_in;

	double min = 0.0;
	double max = 99999.0;
	cv::minMaxLoc(img_div2, &min, &max);
	if (min == max)
	{
		min = 0;
		max = 2;
	}
	cv::Mat(img_div2 - min).convertTo(depth_img, CV_8U, 255.0 / (max - min));
	cv::Mat temp;

	cv::Mat contours_img(img_div2.rows, img_div2.cols, CV_8UC3), cropped_contours_img(depth_img.rows - (crop_out_rows_ ? indices_to_crop_(1) - indices_to_crop_(0) + 1 : 0), depth_img.cols, CV_8UC3);
	std::vector<std::vector<cv::Point>> detected_contours;

	cv::Mat cropped_img(depth_img.rows - (crop_out_rows_ ? indices_to_crop_(1) - indices_to_crop_(0) + 1 : 0), depth_img.cols, depth_img.type()); // extreme indices in indices_to_crop_ are to be removed as well
	if(crop_out_rows_)
	{
		cv::Mat i1, i2;
		depth_img(cv::Range(0,indices_to_crop_(0)), cv::Range(0,depth_img.cols)).copyTo(i1);
		depth_img(cv::Range(indices_to_crop_(1) + 1, depth_img.rows), cv::Range(0,depth_img.cols)).copyTo(i2); // extreme indices in indices_to_crop_ are to be removed as well
		cv::vconcat(i1, i2, cropped_img);

		cv::Mat frame_mask;
		cv::inRange(depth_img, 0, 0, frame_mask);
		if (pub_cropped_img_->get_subscription_count() > 0)
		{
			sensor_msgs::msg::Image::SharedPtr img_msg = cv_bridge::CvImage(img->header, "mono8", frame_mask).toImageMsg();
			pub_cropped_img_->publish(*img_msg);
		}
	}


	auto t1_c = std::chrono::high_resolution_clock::now();
  	auto t2_c = t1_c;

	if(crop_out_rows_)
	{
		detectClosedContours(cropped_img, cropped_contours_img, detected_contours);
		cv::Mat reindexed_contour_img;
		cv::cvtColor(depth_img, reindexed_contour_img, cv::COLOR_GRAY2BGR);
		std::vector<std::vector<cv::Point>> reindexed_contours;
		reindexContours(detected_contours, reindexed_contours);
		drawContours(reindexed_contour_img, reindexed_contours);

		filterContours(reindexed_contours, corresponding_pcl, depth_img);
		if (pub_contour_img_->get_subscription_count() > 0)
		{
			std_msgs::msg::Header new_header;
			new_header.frame_id = img->header.frame_id;
			new_header.stamp = img->header.stamp;
			sensor_msgs::msg::Image::SharedPtr img_msg = cv_bridge::CvImage(new_header, "bgr8", reindexed_contour_img).toImageMsg();
			pub_contour_img_->publish(*img_msg);
		}
	}
	else
	{
		detected_contours.clear();
		detectClosedContours(depth_img, contours_img, detected_contours);
		t2_c = std::chrono::high_resolution_clock::now();
		double dt_c = std::chrono::duration<double, std::milli>(t2_c - t1_c).count();

		filterContours(detected_contours, corresponding_pcl, depth_img);

		t2 = std::chrono::high_resolution_clock::now();
		double dt = std::chrono::duration<double, std::milli>(t2 - t1).count();

		if (pub_contour_img_->get_subscription_count() > 0)
		{
			std_msgs::msg::Header new_header;
			new_header.frame_id = img->header.frame_id;
			new_header.stamp = img->header.stamp;
			sensor_msgs::msg::Image::SharedPtr img_msg = cv_bridge::CvImage(new_header, "bgr8", contours_img).toImageMsg();
			pub_contour_img_->publish(*img_msg);
		}
	}


}

void ManholeDetector::drawContours(cv::Mat &image, std::vector<std::vector<cv::Point>> closed_contours)
{
	for (int i = 0; i < closed_contours.size(); ++i)
	{
		cv::Vec3b color(((double)i / closed_contours.size()) * 255, 255, (1 - (double)i / closed_contours.size()) * 255);
		for (auto &p_orig : closed_contours[i])
		{
			image.at<cv::Vec3b>(p_orig) = color;
		}
	}
}

void ManholeDetector::detectClosedContours(cv::Mat &img, cv::Mat &out_img, std::vector<std::vector<cv::Point>> &closed_contours)
{
	cv::Mat edge_extracted_img(img.rows, img.cols, CV_8U);

	int low_thres = canny_low_thres_;
	int ratio = 3;
	int kernel_size = 3;

	cv::Mat temp;
	temp.create(img.size(), img.type());
	temp = img;
	cv::Canny(temp, edge_extracted_img, low_thres, low_thres * ratio, kernel_size);

	cv::cvtColor(img, out_img, cv::COLOR_GRAY2BGR);
	cv::Mat closed_contour_img;
	std::vector<std::vector<cv::Point>> contours; // std::Vector for storing contour
	closed_contours.clear();
	std::vector<cv::Vec4i> hierarchy;
	cv::findContours(edge_extracted_img, contours, hierarchy, cv::RETR_CCOMP, cv::CHAIN_APPROX_NONE);


	for (int i = 0; i < contours.size(); i = hierarchy[i][0]) // iterate through each contour.
	{
		cv::Rect r = cv::boundingRect(contours[i]);
		if (cv::contourArea(contours[i]) > cv::arcLength(contours[i], true))
		{
			closed_contours.push_back(contours[i]);
		}
	}

	cv::Mat contours_only, contours_only_dilated;
	contours_only.create(img.size(), img.type());
	contours_only.setTo(cv::Scalar(0));
	cv::cvtColor(contours_only, contours_only, cv::COLOR_GRAY2BGR);
	for (int i = 0; i < closed_contours.size(); ++i)
	{
		cv::Scalar color = cv::Scalar(((double)i / closed_contours.size()) * 255, 255, (1 - (double)i / closed_contours.size()) * 255);

		cv::drawContours(out_img, closed_contours, i, color, 1, cv::LINE_4, hierarchy, 0);
		cv::drawContours(contours_only, closed_contours, i, color, 1, cv::LINE_4, hierarchy, 0);
	}

}

void ManholeDetector::reindexContours(std::vector<std::vector<cv::Point>> &closed_contours, std::vector<std::vector<cv::Point>> &out_contours)
{
	int index_offset = indices_to_crop_(1) - indices_to_crop_(0) + 1;
	out_contours.clear();
	for (auto &contour : closed_contours)
	{
		std::vector<cv::Point> reindexed_contour;
		for (auto &p_orig : contour)
		{
			cv::Point p_new = p_orig;
			if(p_orig.y >= indices_to_crop_(0))
			{
				p_new.y += index_offset;
			}
			reindexed_contour.push_back(p_new);
		}
		out_contours.push_back(reindexed_contour);
	}
}

void ManholeDetector::filterContours(cv::Mat &contours_img, pcl::PointCloud<pcl::PointXYZ> &cloud)
{
	pcl::PointCloud<pcl::PointXYZ>::Ptr contour_pcl(new pcl::PointCloud<pcl::PointXYZ>);
	cv::Mat contours_img_grey;
	cv::cvtColor(contours_img, contours_img_grey, cv::COLOR_BGR2GRAY);

	int y_offset = 10;

	for (int x = 0; x < contours_img.rows; ++x)
	{
		for (int y = 0; y < contours_img.cols; ++y)
		{
			uchar pxl = contours_img_grey.at<uchar>(x, y);
			// if (pxl > 0)
			// 	std::cout << pxl << " \n";
			if (pxl > 250)
			{
				pcl::PointXYZ pi = cloud.at(std::max(y - y_offset, 0), x);
				contour_pcl->points.push_back(pi);
			}
		}
	}

	sensor_msgs::msg::PointCloud2 cloud_msg;
	contour_pcl->header.frame_id = cloud.header.frame_id;
	pcl::toROSMsg(*contour_pcl, cloud_msg);
	cloud_msg.header.frame_id = cloud.header.frame_id;
	pub_contour_pcl_->publish(cloud_msg);
}

void ManholeDetector::filterContours(std::vector<std::vector<cv::Point>> &closed_contours, pcl::PointCloud<pcl::PointXYZ> &cloud, cv::Mat image)
{
	pcl::PointCloud<pcl::PointXYZ>::Ptr all_contours_pcl(new pcl::PointCloud<pcl::PointXYZ>);
	pcl::PointCloud<pcl::PointXYZI>::Ptr all_contours_pcl_intensity(new pcl::PointCloud<pcl::PointXYZI>);

	int counter = 0;

	geometry_msgs::msg::PoseArray centroids;
	// centroids.header.frame_id = cloud.header.frame_id;
	centroids.header.frame_id = "world";


	int num_manholes = 0;

	std::vector<std::pair<Eigen::Vector3d, double>> detections;

	cv::Mat test_img = cv::Mat::zeros(cloud.height, cloud.width, CV_8U);

	double total_plane_seg_time = 0.0;

	sensor_msgs::msg::PointCloud2 in_cloud;
	pcl::toROSMsg(cloud, in_cloud);

	double dt_t;
	auto t1_t = std::chrono::high_resolution_clock::now();
	auto t2_t = t1_t;
	geometry_msgs::msg::TransformStamped T_W_sensor;
	bool found = true;
	try
	{
		T_W_sensor = tf_buffer_.lookupTransform("world", cloud.header.frame_id,
												in_cloud.header.stamp, rclcpp::Duration::from_seconds(0.1));
	}
	catch (tf2::TransformException &ex)
	{
		// ROS_WARN("%s", ex.what());
		found = false;
		//
	}
	t2_t = std::chrono::high_resolution_clock::now();
	dt_t = std::chrono::duration<double, std::milli>(t2_t - t1_t).count();
	double transform_time = dt_t;
	// std::cout << "Transform time: " << transform_time << "ms" << std::endl;

	if(!found) return;




	for (auto &contour : closed_contours)
	{
		std::vector<Eigen::Vector4d> contour_pts;
		Eigen::Vector3d contour_centroid;
		contour_centroid = Eigen::Vector3d::Zero();
		Eigen::Vector2i contour_centroid_2d;
		contour_centroid_2d = Eigen::Vector2i::Zero();

		pcl::PointCloud<pcl::PointXYZ>::Ptr contour_pcl(new pcl::PointCloud<pcl::PointXYZ>);

		for (auto &p_orig : contour)
		{
			// Eigen::Vector2d new_pix = (Eigen::Vector2d(p.x, p.y) - contour_centroid_2d) *
			cv::Point p = p_orig;

			int p_sel_x, p_sel_y;
			int ring = p.y;
			int col = (p.x + cloud.width - px_offsets_[ring]) % cloud.width;
			pcl::PointXYZ pi_0 = cloud.points[ring * cloud.width + col];

			int new_x, new_y;
			pcl::PointXYZ pi = pi_0;
			float min_dist = getDistance(pi_0);
			if(min_dist <= min_manhole_robot_distance_)
			{
				continue;
			}
			new_y = std::min(p.y + slack_, (int)cloud.height - 1);
			new_x = (p.x + cloud.width - px_offsets_[new_y]) % cloud.width;

			pcl::PointXYZ pi_t = cloud.points[new_y * cloud.width + new_x];
			if (getDistance(pi_t) < min_dist && getDistance(pi_t) > min_manhole_robot_distance_ && std::abs(getDistance(pi_t) - min_dist) > 0.4)
			{
				pi = pi_t;
				min_dist = getDistance(pi_t);
				p_sel_x = p.x;
				p_sel_y = std::min(p.y + slack_, (int)cloud.height - 1);
			}
			new_y =  std::max(p.y - slack_, 0);
			new_x = (p.x + cloud.width - px_offsets_[new_y]) % cloud.width;
			pi_t = cloud.points[new_y * cloud.width + new_x];

			if (getDistance(pi_t) < min_dist && getDistance(pi_t) > min_manhole_robot_distance_ && std::abs(getDistance(pi_t) - min_dist) > 0.4)
			{
				pi = pi_t;
				min_dist = getDistance(pi_t);
				p_sel_x = p.x;
				p_sel_y =  std::max(p.y - slack_, 0);

			}
			new_y =  p.y;
			new_x = (std::min(p.x + slack_, (int)cloud.width - 1) + cloud.width - px_offsets_[new_y]) % cloud.width;
			pi_t = cloud.points[new_y * cloud.width + new_x];

			if (getDistance(pi_t) < min_dist && getDistance(pi_t) > min_manhole_robot_distance_ && std::abs(getDistance(pi_t) - min_dist) > 0.4)
			{
				pi = pi_t;
				min_dist = getDistance(pi_t);
				p_sel_x = std::min(p.x + slack_, (int)cloud.width - 1);
				p_sel_y =  p.y;
			}
			new_y = p.y;
			new_x = (std::max(p.x - slack_, 0) + cloud.width - px_offsets_[new_y]) % cloud.width;
			pi_t = cloud.points[new_y * cloud.width + new_x];

			if (getDistance(pi_t) < min_dist && getDistance(pi_t) > min_manhole_robot_distance_ && std::abs(getDistance(pi_t) - min_dist) > 0.4)
			{
				pi = pi_t;
				min_dist = getDistance(pi_t);
				p_sel_x = std::max(p.x - slack_, 0);
				p_sel_y = p.y;
			}
			new_y = std::max(p.y - slack_, 0);
			new_x = (std::max(p.x - slack_, 0) + cloud.width - px_offsets_[new_y]) % cloud.width;
			pi_t = cloud.points[new_y * cloud.width + new_x];

			if (getDistance(pi_t) < min_dist && getDistance(pi_t) > min_manhole_robot_distance_ && std::abs(getDistance(pi_t) - min_dist) > 0.4)
			{
				pi = pi_t;
				min_dist = getDistance(pi_t);
				p_sel_x = std::max(p.x - slack_, 0);
				p_sel_y = std::max(p.y - slack_, 0);
			}
			new_y = std::max(p.y - slack_, 0);
			new_x = (std::min(p.x + slack_, (int)cloud.width - 1) + cloud.width - px_offsets_[new_y]) % cloud.width;
			pi_t = cloud.points[new_y * cloud.width + new_x];

			if (getDistance(pi_t) < min_dist && getDistance(pi_t) > min_manhole_robot_distance_ && std::abs(getDistance(pi_t) - min_dist) > 0.4)
			{
				pi = pi_t;
				min_dist = getDistance(pi_t);
				p_sel_x = std::min(p.x + slack_, (int)cloud.width - 1);
				p_sel_y = std::max(p.y - slack_, 0);
			}
			new_y = std::min(p.y + slack_, (int)cloud.height - 1);
			new_x = (std::max(p.x - slack_, 0) + cloud.width - px_offsets_[new_y]) % cloud.width;
			pi_t = cloud.points[new_y * cloud.width + new_x];

			if (getDistance(pi_t) < min_dist && getDistance(pi_t) > min_manhole_robot_distance_ && std::abs(getDistance(pi_t) - min_dist) > 0.4)
			{
				pi = pi_t;
				min_dist = getDistance(pi_t);
				p_sel_x = std::max(p.x - slack_, 0);
				p_sel_y = std::min(p.y + slack_, (int)cloud.height - 1);
			}
			new_y = std::min(p.y + slack_, (int)cloud.height - 1);
			new_x = (std::min(p.x + slack_, (int)cloud.width - 1) + cloud.width - px_offsets_[new_y]) % cloud.width;
			pi_t = cloud.points[new_y * cloud.width + new_x];

			if (getDistance(pi_t) < min_dist && getDistance(pi_t) > min_manhole_robot_distance_ && std::abs(getDistance(pi_t) - min_dist) > 0.4)
			{
				pi = pi_t;
				min_dist = getDistance(pi_t);
				p_sel_x = std::min(p.x + slack_, (int)cloud.width - 1);
				p_sel_y = std::min(p.y + slack_, (int)cloud.height - 1);
			}

			// Harmonic represents missing returns with non-finite coordinates.
			if (!std::isfinite(pi.x) || !std::isfinite(pi.y) || !std::isfinite(pi.z)) continue;
			Eigen::Vector4d pv(pi.x, pi.y, pi.z, getDistance(pi));
			contour_pts.push_back(pv);
			// contour_centroid += pv.head(3);
			contour_pcl->points.push_back(pi);
			all_contours_pcl->points.push_back(pi);

			test_img.at<uchar>(p.y, p.x) = 255;
		}

		pcl::PointCloud<pcl::PointXYZ>::Ptr filtered_contour_pcl(new pcl::PointCloud<pcl::PointXYZ>);
		for (auto p : contour_pcl->points)
		{
			double r = p.x * p.x + p.y * p.y + p.z * p.z;
			if ((r >= 0.5))
				filtered_contour_pcl->push_back(p);
		}

		// std::cout << "Contour pcl size: " << contour_pcl->points.size() << std::endl;

		if(contour_pcl->points.size() <= 3)
		{
			continue;
		}

		// Plane fitting
		double dt;
		auto t1 = std::chrono::high_resolution_clock::now();
  		auto t2 = t1;
		int debug_count = 0;
		pcl::ModelCoefficients::Ptr coefficients(new pcl::ModelCoefficients);
		pcl::PointIndices::Ptr inliers(new pcl::PointIndices);

		pcl::SACSegmentation<pcl::PointXYZ> seg;
		seg.setOptimizeCoefficients(true);
		seg.setModelType(pcl::SACMODEL_PLANE);
		seg.setMethodType(pcl::SAC_RANSAC);
		seg.setDistanceThreshold(0.1);
		seg.setInputCloud(contour_pcl);
		bool success = true;
		try
		{
			seg.segment(*inliers, *coefficients);
		}
		catch(...)
		{
			success = false;
		}
		t2 = std::chrono::high_resolution_clock::now();
		dt = std::chrono::duration<double, std::milli>(t2 - t1).count();
		total_plane_seg_time += dt;

		if(!success)
		{
			continue;
		}

		if(inliers->indices.empty())
		{
			continue;
		}

		Eigen::Vector3d plane_normal(coefficients->values[0], coefficients->values[1], coefficients->values[2]);

		Eigen::Quaterniond quat = Eigen::Quaterniond::FromTwoVectors(Eigen::Vector3d(1.0, 0.0, 0.0), plane_normal);

		geometry_msgs::msg::PoseStamped plane_normal_msg, plane_normal_msg_W;
		plane_normal_msg.pose.position.x = plane_normal.x();
		plane_normal_msg.pose.position.y = plane_normal.y();
		plane_normal_msg.pose.position.z = plane_normal.z();
		plane_normal_msg.pose.orientation.x = 0.0;
		plane_normal_msg.pose.orientation.y = 0.0;
		plane_normal_msg.pose.orientation.z = 0.0;
		plane_normal_msg.pose.orientation.w = 1.0;
		geometry_msgs::msg::TransformStamped R_W_sensor = T_W_sensor;
		R_W_sensor.transform.translation.x = 0.0;
		R_W_sensor.transform.translation.y = 0.0;
		R_W_sensor.transform.translation.z = 0.0;
		tf2::doTransform(plane_normal_msg, plane_normal_msg_W, R_W_sensor);
		Eigen::Vector3d plane_normal_W(plane_normal_msg_W.pose.position.x, plane_normal_msg_W.pose.position.y, plane_normal_msg_W.pose.position.z);

		double r = plane_normal_W.head(2).norm();
		double pitch = std::atan2(plane_normal_W(2), r);
		++counter;
		// std::cout << counter << "Pitch: " << pitch << std::endl;
		if(std::abs(pitch) >= max_normal_pitch_)
		{
			continue;
		}

		// std::cout << "Pitch ok " << std::endl;

		pcl::PointCloud<pcl::PointXYZ>::Ptr inlier_cloud(new pcl::PointCloud<pcl::PointXYZ>);
		Eigen::Vector3d max(-9999, -99999, -9999), min(9999, 9999, 9999);
		for (const auto &idx : inliers->indices)
		{
			pcl::PointXYZ inlier_pt = contour_pcl->points[idx];
			inlier_cloud->insert(inlier_cloud->begin(), inlier_pt);
			Eigen::Vector4d pv(inlier_pt.x, inlier_pt.y, inlier_pt.z, getDistance(inlier_pt));
			contour_centroid += pv.head(3);
			Eigen::Vector3d pt_eigen(contour_pcl->points[idx].x, contour_pcl->points[idx].y, contour_pcl->points[idx].z);
			// Eigen::Vector3d pt_tfed = quat.toRotationMatrix() * pt_eigen + contour_centroid;
			Eigen::Vector3d pt_tfed = quat.toRotationMatrix().inverse() * pt_eigen;
			max = max.cwiseMax(pt_tfed);
			min = min.cwiseMin(pt_tfed);
			// inlier_cloud_plane->insert(inlier_cloud_plane->begin(), pcl::PointXYZ(pt_eigen.x(), pt_eigen.y(), pt_eigen.z()));
		}


		contour_centroid /= inlier_cloud->points.size();

		if(contour_centroid.norm() < min_manhole_robot_distance_)
		{
			continue;
		}


		pcl::CropBox<pcl::PointXYZ> crop_box_filter(true);
		pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_ptr(new pcl::PointCloud<pcl::PointXYZ>);
		cloud_ptr->insert(cloud_ptr->begin(), cloud.begin(), cloud.end());
		crop_box_filter.setInputCloud(cloud_ptr);
		Eigen::Vector4f min_lim(-mh_centroid_bbox_.x()/2.0, -mh_centroid_bbox_.y()/2.0, -mh_centroid_bbox_.z()/2.0, 1.0);
		Eigen::Vector4f max_lim(mh_centroid_bbox_.x()/2.0, mh_centroid_bbox_.y()/2.0, mh_centroid_bbox_.z()/2.0, 1.0);
		crop_box_filter.setMin(min_lim);
		crop_box_filter.setMax(max_lim);
		Eigen::Vector3f rpy = quat.toRotationMatrix().eulerAngles(0,1,2).cast<float>();
		crop_box_filter.setRotation(rpy);
		crop_box_filter.setTranslation(contour_centroid.cast<float>());
		pcl::PointCloud<pcl::PointXYZ> out_cloud;
		crop_box_filter.filter(out_cloud);
		*all_contours_pcl += out_cloud;

		if(out_cloud.points.size() > max_points_inside_mh_)
		{
			// ROS_WARN("MH center not free %d", out_cloud.points.size());
			continue;
		}


		/*************************/


		pcl::PointCloud<pcl::PointXYZ>::Ptr inlier_cloud_plane(new pcl::PointCloud<pcl::PointXYZ>);

		geometry_msgs::msg::PoseStamped centroid;
		centroid.pose.position.x = contour_centroid.x();
		centroid.pose.position.y = contour_centroid.y();
		centroid.pose.position.z = contour_centroid.z();
		centroid.pose.orientation.w = quat.w();
		centroid.pose.orientation.x = quat.x();
		centroid.pose.orientation.y = quat.y();
		centroid.pose.orientation.z = quat.z();
		centroid.header.frame_id = cloud.header.frame_id;
		// centroid.header.stamp = ros::Time() cloud.header.stamp;
		centroid.header.stamp = in_cloud.header.stamp;

		Eigen::Vector3d bounding_box = (max - min);
		pcl::PointCloud<pcl::PointXYZ>::Ptr detection_cloud(new pcl::PointCloud<pcl::PointXYZ>);

		if ((bounding_box.array() > manhole_bounding_box_size_min_.array()).all() && (bounding_box.array() < manhole_bounding_box_size_max_.array()).all())
		{
			geometry_msgs::msg::PoseStamped centroid_W;
			tf2::doTransform(centroid, centroid_W, T_W_sensor);
			// tf_buffer_.transform(centroid, centroid_W, "world", ros::Duration(0));
			*detection_cloud += *inlier_cloud;
			++num_manholes;
			Eigen::Vector3d centroid_pos_W(centroid_W.pose.position.x, centroid_W.pose.position.y, centroid_W.pose.position.z);
			Eigen::Quaterniond quat_W;
			quat_W.x() = centroid_W.pose.orientation.x;
			quat_W.y() = centroid_W.pose.orientation.y;
			quat_W.z() = centroid_W.pose.orientation.z;
			quat_W.w() = centroid_W.pose.orientation.w;
			// std::cout << "Detection yaw: " << quat_W.toRotationMatrix().eulerAngles(0, 1, 2)(2) << std::endl;
			detections.push_back(std::make_pair(centroid_pos_W, quat_W.toRotationMatrix().eulerAngles(0, 1, 2)(2)));

			// centroids.poses.push_back(centroid.pose);
			centroids.poses.push_back(centroid_W.pose);
			pub_contour_centroid_->publish(centroids);

			if((manhole_pos - Eigen::Vector3d(centroid_W.pose.position.x, centroid_W.pose.position.y, centroid_W.pose.position.z)).norm() <= 0.4)
			{
				nav_msgs::msg::Odometry detection_odom;
				detection_odom = current_odom_;
				pub_detection_odom_->publish(detection_odom);
			}
		}

		for (auto pt : detection_cloud->points)
		// for (auto pt : inlier_cloud_plane->points)
		// for (auto pt : contour_pcl->points)
		{
			pcl::PointXYZI pti;
			pti.x = pt.x;
			pti.y = pt.y;
			pti.z = pt.z;
			pti.intensity = counter * 100;
			all_contours_pcl_intensity->points.push_back(pti);
		}
	}

	for (auto det : detections)
	{
		// std::cout << det.first.transpose() << " " << det.second << std::endl;
		double closest_manhole_dist = std::numeric_limits<double>::max();
		int closest_manhole_id = -1;
		for (int i = 0; i < manhole_detections_.size(); ++i)
		{
			double dist = (det.first - manhole_detections_[i].mean_pos).norm();
			if (dist < cluster_radius_)
			{
				if (dist < closest_manhole_dist) // New closer manhole found
				{
					closest_manhole_dist = dist;
					closest_manhole_id = i;
				}
			}
		}
		if (closest_manhole_id >= 0) // Part of an existing manhole
		{
			// if (!manhole_detections_[closest_manhole_id].seen_sufficiently ||
			// 	(manhole_detections_[closest_manhole_id].seen_sufficiently &&
			// 		manhole_detections_[closest_manhole_id].detections.size() < min_detection_to_be_permenant_*5))
			manhole_detections_[closest_manhole_id].detection_buffer.insert(manhole_detections_[closest_manhole_id].detection_buffer.begin(), 1);
			manhole_detections_[closest_manhole_id].detections.push_back(Eigen::Vector4d(det.first(0), det.first(1), det.first(2), det.second));
			if(manhole_detections_[closest_manhole_id].detection_buffer.size() > min_detection_to_be_permenant_*5)
			{
				manhole_detections_[closest_manhole_id].detection_buffer.erase(manhole_detections_[closest_manhole_id].detection_buffer.begin());
			}
			if(manhole_detections_[closest_manhole_id].detections.size() > min_detection_to_be_permenant_*5)
			{
				manhole_detections_[closest_manhole_id].detections.erase(manhole_detections_[closest_manhole_id].detections.begin());
			}
			for (int i = 0; i < manhole_detections_.size(); ++i)
			{
				if (i != closest_manhole_id)
				{
					manhole_detections_[i].detection_buffer.insert(manhole_detections_[i].detection_buffer.begin(), 0);
				}
				if (manhole_detections_[i].detection_buffer.size() >= buffer_size_)
				{
					manhole_detections_[i].detection_buffer.pop_back();
				}
			}
		}
		else // New manhole to be created
		{
			for (int i = 0; i < manhole_detections_.size(); ++i)
			{
				manhole_detections_[i].detection_buffer.insert(manhole_detections_[i].detection_buffer.begin(), 0);
				if (manhole_detections_[i].detection_buffer.size() >= buffer_size_)
				{
					manhole_detections_[i].detection_buffer.pop_back();
				}
			}

			ManholeDetection new_manhole;
			new_manhole.id = manhole_count_;
			manhole_count_ += 59;
			new_manhole.detection_buffer.insert(new_manhole.detection_buffer.begin(), 1);
			new_manhole.mean_pos = det.first;
			new_manhole.mean_yaw = det.second;
			new_manhole.detections.push_back(Eigen::Vector4d(det.first(0), det.first(1), det.first(2), det.second));
			manhole_detections_.push_back(new_manhole);
		}
	}

	std::vector<ManholeDetection> detections_copy;
	std::vector<ManholeDetection> new_stable_detections;
	for (auto det : manhole_detections_)
	{
		if (!det.seen_sufficiently)
		{
			bool new_stable_detection = false;
			if (det.detections.size() > min_detection_to_be_permenant_)
			{
				det.seen_sufficiently = true;
				new_stable_detection = true;
			}
			std::vector<int>::iterator it = std::find(det.detection_buffer.begin(), det.detection_buffer.end(), 1);
			if (it != det.detection_buffer.end() || det.seen_sufficiently) // At least one detection of this hole in last `buffer_size_` meansurements
			{
				Eigen::Vector3d new_mean_pos = Eigen::Vector3d::Zero();
				double new_mean_yaw = -5*M_PI;
				// std::cout << "Detection: " << det.id << std::endl;
				for (int di=0; di<det.detections.size(); ++di)
				{
					auto pt = det.detections[di];
					new_mean_pos += pt.head(3);
					double c_yaw = pt(3);
					correctDetectionYaw(c_yaw);
					// std::cout << c_yaw << ", ";
					// new_mean_yaw += c_yaw;
					if(di==0)
					{
						new_mean_yaw = c_yaw;
						// truncateYaw(new_mean_yaw);
					}
					else
					{
						correctDetectionYaw(c_yaw, new_mean_yaw);
						new_mean_yaw *= di;
						new_mean_yaw += c_yaw;
						new_mean_yaw /= (di+1);
					}
					// std::cout << "(" << c_yaw << ", " << new_mean_yaw << ") | ";
				}
				// std::cout << std::endl;
				new_mean_pos /= det.detections.size();
				// new_mean_yaw /= det.detections.size();
				det.mean_pos = new_mean_pos;
				det.mean_yaw = new_mean_yaw;
				detections_copy.push_back(det);
				if (new_stable_detection)
				{
					// std::cout << "New stable detection: ID: " << det.id << std::endl;
					new_stable_detections.push_back(det);
				}
			}
		}
		else
		{
			Eigen::Vector3d new_mean_pos = Eigen::Vector3d::Zero();
			double new_mean_yaw = -5*M_PI;
			// std::cout << "Detection: " << det.id << std::endl;
			for (int di=0; di<det.detections.size(); ++di)
			{
				auto pt = det.detections[di];
				new_mean_pos += pt.head(3);
				double c_yaw = pt(3);
				correctDetectionYaw(c_yaw);
				// std::cout << c_yaw << ", ";
				// new_mean_yaw += c_yaw;
				if(di==0)
				{
					new_mean_yaw = c_yaw;
					// truncateYaw(new_mean_yaw);
				}
				else
				{
					correctDetectionYaw(c_yaw, new_mean_yaw);
					new_mean_yaw *= di;
					new_mean_yaw += c_yaw;
					new_mean_yaw /= (di+1);
				}
				// std::cout << "(" << c_yaw << ", " << new_mean_yaw << ") | ";
			}
			// std::cout << std::endl;
			new_mean_pos /= det.detections.size();
			// new_mean_yaw /= det.detections.size();
			det.mean_pos = new_mean_pos;
			det.mean_yaw = new_mean_yaw;
			detections_copy.push_back(det);
		}
	}

	manhole_detections_ = detections_copy;

	planner_msgs::msg::MultipleOpeningDetections detection_message;
	// std::cout << "Publishing detections:\n";
	for (int i = 0; i < new_stable_detections.size(); ++i)
	{
		planner_msgs::msg::OpeningDetection det;
		det.id = new_stable_detections[i].id;

		tf2::Quaternion quat;
		quat.setEuler(0.0, 0.0, new_stable_detections[i].mean_yaw);
		tf2::Vector3 origin(new_stable_detections[i].mean_pos[0], new_stable_detections[i].mean_pos[1], new_stable_detections[i].mean_pos[2]);

		geometry_msgs::msg::Pose pose;
		pose.position.x = origin.x(); pose.position.y = origin.y(); pose.position.z = origin.z();
		pose.orientation = tf2::toMsg(quat);
		det.pose = pose;
		detection_message.multiple_detections.push_back(det);
	}

	geometry_msgs::msg::PoseArray stable_detections;
	stable_detections.header.stamp = in_cloud.header.stamp;
	stable_detections.header.frame_id = "world";
	planner_msgs::msg::MultipleOpeningDetections stable_detections_msg;
	// std::cout << "Vis: " << std::endl;
	for (auto det : manhole_detections_)
	{
		if (det.seen_sufficiently)
		{
			planner_msgs::msg::OpeningDetection det_msg;
			det_msg.id = det.id;
			geometry_msgs::msg::Pose pose;
			pose.position.x = det.mean_pos.x();
			pose.position.y = det.mean_pos.y();
			pose.position.z = det.mean_pos.z();
			tf2::Quaternion quat;
			quat.setEuler(0.0, 0.0, det.mean_yaw);
			pose.orientation.x = quat.x();
			pose.orientation.y = quat.y();
			pose.orientation.z = quat.z();
			pose.orientation.w = quat.w();
			stable_detections.poses.push_back(pose);
			det_msg.pose = pose;

			stable_detections_msg.multiple_detections.push_back(det_msg);
		}
	}

	// std::cout << "------------" << std::endl;
	pub_detections_vis_->publish(stable_detections);
	pub_detections_->publish(stable_detections_msg);

		if(!first_detection_ && !stable_detections.poses.empty()) {
		first_detection_ = true;
		first_mh_location_ << stable_detections.poses[0].position.x, stable_detections.poses[0].position.y, stable_detections.poses[0].position.z;
		RCLCPP_INFO(get_logger(), "First MH: %f, %f, %f: ", stable_detections.poses[0].position.x, stable_detections.poses[0].position.y, stable_detections.poses[0].position.z);
	}

	if(first_detection_)
	{
		bool det_success = false;
		for(auto c : centroids.poses)
		{
			Eigen::Vector3d det(c.position.x, c.position.y, c.position.z);
			if((first_mh_location_ - det).norm() < 1.0)
			{
				det_success = true;
				break;
			}
		}
		geometry_msgs::msg::PoseArray dummy_pose;
		dummy_pose.header = in_cloud.header;
		if(det_success)
		{
			geometry_msgs::msg::Pose p;
			// p.position.x = 1.0;
			// dummy_pose.poses.push_back(p);
			geometry_msgs::msg::PoseStamped ps, psw;
			ps.pose.orientation.w = 1.0;
			tf2::doTransform(ps, psw, T_W_sensor);
			detection_attempt_poses_.poses.push_back(psw.pose);
		}
		else
		{
			// geometry_msgs::msg::Pose p;
			// p.position.x = -1.0;
			// dummy_pose.poses.push_back(p);
		}
		detection_attempt_poses_.header.frame_id = "world";
		pub_processed_cloud_->publish(detection_attempt_poses_);
	}

	sensor_msgs::msg::PointCloud2 cloud_msg;
	all_contours_pcl->header.frame_id = cloud.header.frame_id;
	pcl::toROSMsg(*all_contours_pcl_intensity, cloud_msg);
	cloud_msg.header.frame_id = cloud.header.frame_id;

	pub_contour_pcl_->publish(cloud_msg);
}

void ManholeDetector::reEvaluate(int id) {
	ManholeDetection test_det;
	test_det.id = id;
	auto it = std::find_if(manhole_detections_.begin(), manhole_detections_.end(),
						[&test_det](const ManholeDetection& x) { return x.id == test_det.id;});
	if(it != manhole_detections_.end()) {
		it->seen_sufficiently = false;
		it->detections.clear();
	}
}

bool ManholeDetector::loadParams()
{
    cluster_radius_ = declare_parameter<double>("cluster_radius", 2.0);
    canny_low_thres_ = declare_parameter<int>("canny_low_thres", 20);
    slack_ = declare_parameter<int>("slack", 2);
    col_offset_ = declare_parameter<int>("col_offset", 20);
    row_offset_ = declare_parameter<int>("row_offset", 10);
    buffer_size_ = declare_parameter<int>("buffer_size", 10);
    min_detection_to_be_permenant_ = declare_parameter<int>("min_detection_to_be_permenant", 4);
    min_manhole_robot_distance_ = declare_parameter<double>("min_manhole_robot_distance", 0.3);
    max_normal_pitch_ = declare_parameter<double>("max_normal_pitch", 0.78);
    crop_out_rows_ = declare_parameter<bool>("crop_out_rows", false);
    max_points_inside_mh_ = declare_parameter<int>("max_points_inside_mh", 2);
    use_px_offsets_ = declare_parameter<bool>("use_px_offsets", false);
    num_laser_beams_ = declare_parameter<int>("num_laser_beams", 64);
    auto vector3 = [this](const char* name, std::vector<double> defaults) {
        auto v = declare_parameter<std::vector<double>>(name, defaults);
        if (v.size() != 3) throw std::invalid_argument(name);
        return Eigen::Vector3d(v[0], v[1], v[2]);
    };
    manhole_bounding_box_size_min_ = vector3("manhole_bounding_box_size_min", {0., .5, .7});
    manhole_bounding_box_size_max_ = vector3("manhole_bounding_box_size_max", {.6, .9, 1.1});
    mh_centroid_bbox_ = vector3("mh_centroid_bbox", {1., .3, .3});
    const auto crop = declare_parameter<std::vector<int64_t>>("indices_to_crop", {0, 0});
    if (crop.size() != 2 || crop[0] < 0 || crop[1] < crop[0] || crop[1] >= num_laser_beams_ ||
        num_laser_beams_ < 2 || num_laser_beams_ > 65536 || slack_ < 0 || buffer_size_ < 1) return false;
    indices_to_crop_ << crop[0], crop[1];
    const auto offsets = declare_parameter<std::vector<int64_t>>("px_offsets", std::vector<int64_t>{});
    px_offsets_.assign(num_laser_beams_, 0);
    if (use_px_offsets_) {
        if (offsets.size() != px_offsets_.size()) return false;
        px_offsets_.assign(offsets.begin(), offsets.end());
    }
    return true;
}

bool ManholeDetector::getStableManholes(std::vector<ManholeDetection> &detections)
{
	detections.clear();

	if(manhole_detections_.empty())
	{
		return false;
	}

	for(auto det : manhole_detections_)
	{
		if(det.seen_sufficiently)
		{
			detections.push_back(det);
		}
	}

	return true;
}

void ManholeDetector::odomCallback(const nav_msgs::msg::Odometry &odom)
{
	current_odom_ = odom;
}
