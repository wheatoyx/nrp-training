#pragma once
#include "robot_navigation/core/types.hpp"
#include "robot_navigation/mapping/topological_graph.hpp"

namespace robot_navigation
{

class CurrentState
{
public:
	bool updatePose(Pose2D new_pose);
	Pose2D current_pose;
    float distance_from_last = 0.0f;
	int curr_node = 0;

private:
};

}
