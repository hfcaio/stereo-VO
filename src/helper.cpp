#include <string.h>
#include <fstream>
#include <opencv2/opencv.hpp>

bool read_calibration_file(std::string path, cv::Mat *k, int baseline)
{
    std::ifstream file(path);
    if (!file.is_open())
    {
        std::cerr << "Error on reading file: " << file << "\n";
        return false;
    }

    string line, camera;
    double T[3][4];

    // read P0
    while ()

        return true;
}
