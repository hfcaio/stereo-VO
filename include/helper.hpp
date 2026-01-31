#pragma once

#include "opencv2/imgcodecs.hpp"
#include <opencv2/opencv.hpp>
#include <filesystem>

bool read_calibration_file(std::string path, cv::Mat *k, int camera);
bool load_image(std::string path, cv::Mat &img, int flags = cv::IMREAD_GRAYSCALE);
bool get_orb_kp_desc(cv::Mat &img, std::vector<cv::KeyPoint> *kp, cv::Mat *descriptors);
void get_stereo_images_from_folders(std::filesystem::path left,
                                    std::filesystem::path right,
                                    std::vector<std::string> &left_images,
                                    std::vector<std::string> &right_images);
