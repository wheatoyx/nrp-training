#pragma once
#include "robot_navigation/core/current_state.hpp"
#include <cmath>

namespace robot_navigation
{	
	bool CurrentState::updatePose(Pose2D new_pose, int next_id, TopologicalGraph& graph) {
		Node* next_node = graph.getNode(next_node);
		if (next_node == nullptr) return false;
		
		float dx = new_pose.x - next_node.node_info.pose.x;
		float dy = new_pose.y - next_node.node_info.pose.y;
		float dist_sq = dx * dx + dy * dy;
		
		if (dist_sq <= 0.01f) {
			curr_node = next_id;
			distance_from_last = 0.0f;
		}
		
		float add_dist = std::hypot(
			new_pose.x - current_pose.x,
			new_pose.y - current_pose.y
		);
		
		distance_from_last += add_dist;
		return true; 
	}
}
