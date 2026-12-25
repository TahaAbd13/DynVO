// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <opencv2/core.hpp>
#include <vector>

namespace dynvo {

struct FrameStats {
    int extracted = 0;
    int retained = 0;
    int restarts = 0;
    bool feature_fallback = false;
};

// The runner and ORB-SLAM3 execute RGB-D tracking on the same thread.
class FrameScope {
public:
    FrameScope(const cv::Mat& mask, int minimum, int restart_minimum, FrameStats& stats);
    ~FrameScope();
    FrameScope(const FrameScope&) = delete;
    FrameScope& operator=(const FrameScope&) = delete;

private:
    friend void SelectFeatures(std::vector<cv::KeyPoint>&, cv::Mat&);
    friend void RecordRestart();
    const cv::Mat& mask_;
    const int minimum_;
    const int restart_minimum_;
    FrameStats& stats_;
    FrameScope* previous_;
};

void SelectFeatures(std::vector<cv::KeyPoint>& keys, cv::Mat& descriptors);
void RecordRestart();

}  // namespace dynvo
