#include <iostream>
#include <string.h>
using namespace std;

int main(int argc, char *argv[])
{
    string left_dir_path, right_dir_path, calib_file_path;
    if (argc > 3)
    {

        cout << "Too much arguments: just need <path_for_left_camera_images> <path_for_right_camera_images> <path_for_calibration_file>";
        exit(0);
    }
    else if (argc < 3)
    {
        cout << "Too few arguments: just need <path_for_left_camera_images> <path_for_right_camera_images> <path_for_calibration_file>";
        exit(0);
    }

    left_dir_path = argv[2];
    right_dir_path = argv[3];
    calib_file_path = argv[4];

        return 0;
}