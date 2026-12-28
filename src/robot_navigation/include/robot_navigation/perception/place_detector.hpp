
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
    
    int unexplored_spaces(const ProcessedScan& scan) const; // returns 0 if got problem, 1 if terminated, x if need to continue from angle x

private:
    PlaceType classifyPlace(const int open_spaces) const;
    
    int unexplored_spaces(const ProcessedScan& scan) const;
};

}
