
#pragma once

#include <array>
#include <cstddef>

namespace robot_navigation
{

constexpr std::size_t MAX_NODES = 100;
constexpr std::size_t MAX_EDGES = 200;
constexpr std::size_t MAX_NEIGHBORS = 4;

constexpr std::size_t FFT_COMPONENTS = 10;
constexpr std::size_t MAX_LIDAR_SAMPLES = 360;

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
    std::array<float, MAX_LIDAR_SAMPLES> ranges{};

    std::size_t sample_count = 0;

    float angle_min = 0.0f;
    float angle_increment = 0.0f;
};

struct ProcessedScan
{
    std::array<float, MAX_LIDAR_SAMPLES> ranges{};

    std::size_t sample_count = 0;

    FFTFingerprint fingerprint{};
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
