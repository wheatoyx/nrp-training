
#pragma once

#include "robot_navigation/core/types.hpp"

namespace robot_navigation
{

class PlaceDetector
{
public:
    bool detect(
        const ProcessedScan& scan,
        const Pose2D& robot_pose,
        PlaceObservation& observation
    ) const;

private:
    PlaceType classifyPlace(
        const ProcessedScan& scan
    ) const;
};

}
