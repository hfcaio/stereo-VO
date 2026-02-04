#include "helper.hpp"
#include "opencv2/core/mat.hpp"
#include "opencv2/highgui.hpp"
#include <filesystem>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

using namespace std;

int main(int argc, char *argv[])
{
  if (argc != 4)
  {
    cout << "Usage: " << argv[0]
         << " <path_for_left_camera_images> <path_for_right_camera_images> "
            "<path_for_calibration_file>\n";
    return 1;
  }

  string left_dir_path = argv[1];
  string right_dir_path = argv[2];
  string calib_file_path = argv[3];
  bool debug = true;

  cv::Mat P_left, P_right;

  read_calibration_file(calib_file_path, &P_left, 0);
  read_calibration_file(calib_file_path, &P_right, 1);

  filesystem::path left_fs{left_dir_path};
  filesystem::path right_fs{right_dir_path};

  vector<string> left_images;
  vector<string> right_images;

  get_stereo_images_from_folders(left_fs, right_fs, left_images, right_images);

  if (left_images.empty() || right_images.empty())
  {
    cerr << "empty image arrays" << endl;
  }

  for (int i = 0; i < (int)left_images.size(); ++i)
  {
    if (debug)
      cout << "frame: " << i << endl;

    cv::Mat left_image, right_image;
    load_image(left_images[i], left_image);
    load_image(right_images[i], right_image);

    // feature extraction
    vector<cv::KeyPoint> kp_left, kp_right;
    cv::Mat desc_left, desc_right;
    get_orb_kp_desc(left_image, &kp_left, &desc_left);
    get_orb_kp_desc(left_image, &kp_right, &desc_right);

    // stereo  matching

    // time matching

    cv::imshow("left", left_image);
    cv::imshow("right", right_image);

    cv::waitKey(0);
  }

  return 0;
}
