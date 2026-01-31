#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <sstream>
#include <string>
#include <vector>

bool parse_camera_id(const std::string &line, int &camera_id) {
  return sscanf(line.c_str(), "P%d", &camera_id) > 0;
}

bool parse_calibration_values(const std::string &line, cv::Mat &T) {

  std::size_t pos = line.find(": ");
  std::string numbers = line.substr(pos + 1);
  std::stringstream ss(numbers);

  if (T.empty())
    T = cv::Mat(3, 4, CV_32F);

  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 4; ++j) {
      ss >> T.at<float>(i, j);
    }
  }

  return true;
}

bool read_calibration_file(std::string path, cv::Mat *T, int camera) {
  std::ifstream file(path);
  if (!file.is_open()) {
    std::cerr << "Error opening file: " << path << "\n";
    return false;
  }

  std::string line;
  while (getline(file, line)) {
    int camera_id;
    if (!parse_camera_id(line, camera_id)) {
      std::cerr << "Wrong format for calib file" << "\n";
      return false;
    }

    if (camera_id != camera)
      continue;

    return parse_calibration_values(line, *T);
  }

  std::cerr << "Camera " << camera << " not found in calibration file\n";
  return false;
}

bool load_image(std::string path, cv::Mat &img,
                int flags = cv::IMREAD_GRAYSCALE) {

  img = cv::imread(path, flags);
  if (img.empty()) {
    std::cout << "Could not read the image: " << path << std::endl;
    return false;
  }

  return true;
}

void get_orb_kp_desc(cv::Mat &img, std::vector<cv::KeyPoint> *kp,
                     cv::Mat *descriptors) {
  static cv::Ptr<cv::ORB> detector = cv::ORB::create();

  detector->detectAndCompute(img, NULL, *kp, *descriptors);
}

void get_stereo_images_from_folders(std::filesystem::path left,
                                    std::filesystem::path right,
                                    std::vector<std::string> &left_images,
                                    std::vector<std::string> &right_images) {

  for (auto &item : std::filesystem::directory_iterator(left))
    left_images.push_back(item.path());

  for (auto &item : std::filesystem::directory_iterator(right))
    right_images.push_back(item.path());

  std::sort(left_images.begin(), left_images.end());
  std::sort(right_images.begin(), right_images.end());
}
