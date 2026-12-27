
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
    PlaceType classifyPlace(const int open_spaces) const;
    
    int unexplored_spaces(const ProcessedScan& scan) const;
};

}
