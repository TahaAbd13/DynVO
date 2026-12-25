// SPDX-License-Identifier: GPL-3.0-or-later
#include "DynVOFrontend.h"
#include "System.h"

#include <opencv2/imgcodecs.hpp>

#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

struct Input {
    double timestamp;
    std::string rgb;
    std::string depth;
    std::string mask;
    double generation_ms;
    std::string mask_status;
};

std::vector<Input> LoadManifest(const std::string& path) {
    std::ifstream stream(path);
    if (!stream)
        throw std::runtime_error("Cannot read manifest " + path);
    std::vector<Input> inputs;
    std::string line;
    while (std::getline(stream, line)) {
        std::istringstream row(line);
        std::array<std::string, 6> field;
        for (auto& value : field) {
            if (!std::getline(row, value, '\t'))
                throw std::runtime_error("Invalid manifest row: " + line);
        }
        if (row.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("Unexpected manifest column: " + line);
        Input input{std::stod(field[0]), field[1], field[2], field[3], std::stod(field[4]), field[5]};
        if (!std::isfinite(input.timestamp) || !std::isfinite(input.generation_ms)
            || input.generation_ms < 0 || (!inputs.empty() && input.timestamp <= inputs.back().timestamp)) {
            throw std::runtime_error("Invalid timestamp or timing in manifest");
        }
        inputs.push_back(std::move(input));
    }
    if (inputs.empty())
        throw std::runtime_error("Empty manifest");
    return inputs;
}

double ElapsedMs(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct ShutdownGuard {
    ORB_SLAM3::System& slam;
    ~ShutdownGuard() {
        slam.Shutdown();
        slam.DynVOJoinWorkers();
    }
};

int Run(char** args) {
    const auto inputs = LoadManifest(args[3]);
    const int minimum = std::stoi(args[4]);
    const int initial_minimum = std::stoi(args[5]);
    const bool pace = std::stoi(args[6]) != 0;
    cv::setRNGSeed(std::stoi(args[7]));
    cv::setNumThreads(1);

    cv::FileStorage settings(args[2], cv::FileStorage::READ);
    if (!settings.isOpened() || settings["loopClosing"].empty()
        || static_cast<int>(settings["loopClosing"]) != 0) {
        throw std::runtime_error("DynVO requires loopClosing: 0");
    }
    const int width = static_cast<int>(settings["Camera.width"]);
    const int height = static_cast<int>(settings["Camera.height"]);
    settings.release();

    std::ofstream frames("frames.csv");
    std::ofstream trajectory("CameraTrajectory.txt");
    if (!frames || !trajectory)
        throw std::runtime_error("Cannot create run output files");
    frames << "timestamp,tracking_state,valid_pose,segment,restarts,extracted,retained,"
              "mask_status,feature_fallback,mask_generation_ms,mask_read_ms,track_ms,total_ms\n";
    frames << std::fixed << std::setprecision(6);
    trajectory << std::fixed << std::setprecision(9);

    ORB_SLAM3::System slam(args[1], args[2], ORB_SLAM3::System::RGBD, false);
    ShutdownGuard shutdown{slam};
    int state = ORB_SLAM3::Tracking::NO_IMAGES_YET;
    int segment = 0;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const auto& input = inputs[i];
        cv::Mat rgb = cv::imread(input.rgb, cv::IMREAD_COLOR);
        cv::Mat depth = cv::imread(input.depth, cv::IMREAD_UNCHANGED);
        if (rgb.empty() || rgb.cols != width || rgb.rows != height
            || depth.type() != CV_16UC1 || rgb.size() != depth.size()) {
            throw std::runtime_error("Expected aligned native-resolution TUM RGB-D images at " + input.rgb);
        }

        const auto frame_start = Clock::now();
        double mask_read_ms = 0.0;
        cv::Mat mask;
        if (!input.mask.empty()) {
            mask = cv::imread(input.mask, cv::IMREAD_GRAYSCALE);
            if (mask.empty() || mask.size() != rgb.size())
                throw std::runtime_error("Missing or mis-sized keep mask " + input.mask);
            mask_read_ms = ElapsedMs(frame_start);
        }

        const bool initializing = state == ORB_SLAM3::Tracking::NO_IMAGES_YET
                              || state == ORB_SLAM3::Tracking::NOT_INITIALIZED;
        dynvo::FrameStats stats;
        const auto tracking_start = Clock::now();
        Sophus::SE3f tcw;
        {
            dynvo::FrameScope frame(mask, initializing ? initial_minimum : minimum, initial_minimum, stats);
            tcw = slam.TrackRGBD(rgb, depth, input.timestamp);
        }
        const double tracking_ms = ElapsedMs(tracking_start);
        state = slam.GetTrackingState();
        segment += stats.restarts;
        const bool valid = state == ORB_SLAM3::Tracking::OK && tcw.matrix().allFinite();
        if (valid) {
            const auto twc = tcw.inverse();
            const auto t = twc.translation();
            const auto q = twc.unit_quaternion();
            trajectory << input.timestamp << ' ' << t.x() << ' ' << t.y() << ' ' << t.z()
                       << ' ' << q.x() << ' ' << q.y() << ' ' << q.z() << ' ' << q.w() << '\n';
        }
        const double total_ms = input.generation_ms + mask_read_ms + tracking_ms;
        frames << input.timestamp << ',' << state << ',' << valid << ',' << segment
               << ',' << stats.restarts << ',' << stats.extracted << ',' << stats.retained
               << ',' << input.mask_status << ',' << stats.feature_fallback << ','
               << input.generation_ms << ',' << mask_read_ms << ',' << tracking_ms << ',' << total_ms << '\n';

        if (pace && i + 1 < inputs.size()) {
            const auto interval = std::chrono::duration<double>(inputs[i + 1].timestamp - input.timestamp);
            std::this_thread::sleep_until(frame_start + std::chrono::duration_cast<Clock::duration>(interval));
        }
    }
    frames.flush();
    trajectory.flush();
    if (!frames || !trajectory)
        throw std::runtime_error("Failed to write run outputs");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 8) {
        std::cerr << "Usage: dynvo_rgbd vocabulary settings manifest min_features min_initial_features pace seed\n";
        return 2;
    }
    try {
        return Run(argv);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
