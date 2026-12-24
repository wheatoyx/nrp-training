
#pragma once

#include <array>
#include <cstddef>
#include <fftw3.h>

namespace robot_navigation
{

constexpr std::size_t MAX_NODES = 100;
constexpr std::size_t MAX_EDGES = 200;
constexpr std::size_t MAX_NEIGHBORS = 4;

constexpr std::size_t FFT_COMPONENTS = 10;
constexpr std::size_t MAX_LIDAR_SAMPLES = 360;
constexpr std::size_t NUM_ANGULAR_BINS = 360;

struct Pose2D
{
    float x = 0.0f;
    float y = 0.0f;
    float yaw = 0.0f;
};

struct FFTFingerprint
{
    std::array<float, FFT_COMPONENTS> real{};
    std::array<float, FFT_COMPONENTS> imaginary{};
};

struct LidarScan
{
    std::array<float, MAX_LIDAR_SAMPLES> ranges;
    std::array<float, MAX_LIDAR_SAMPLES> angles;

    std::size_t sample_count = 0;
};

struct ProcessedScan
{
    std::array<float, NUM_ANGULAR_BINS> ranges{}; // index 0 is 0 degrees, 
    std::array<bool, NUM_ANGLE_BINS> valid{};

    std::size_t sample_count = 0;
};

enum class PlaceType
{
    UNKNOWN,
    JUNCTION,
    INTERSECTION,
    DEAD_END,
    OPEN_AREA
};

struct PlaceObservation
{
    Pose2D pose{};

    PlaceType type = PlaceType::UNKNOWN;

    FFTFingerprint fingerprint{};
};

struct PlannedPath
{
    std::array<int, MAX_NODES> node_ids{};

    std::size_t node_count = 0;

    bool valid = false;
};

}
