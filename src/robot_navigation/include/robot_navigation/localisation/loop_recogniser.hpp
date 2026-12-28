#pragma once

#include "robot_navigation/core/types.hpp"
#include "robot_navigation/mapping/topological_graph.hpp"

namespace robot_navigation
{

class GraphUpdater
{
public:
    bool updateNode(
        TopologicalGraph& graph,
        int node_id,
        const PlaceObservation& observation
    ) const;
    
    bool correctRobotPose( // implement LM algorithm which is a cancer to understand
		const TopologicalGraph& graph,
		int matched_node_id,
		Pose2D& robot_pose
	) const;

private:
};

}
