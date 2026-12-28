#include "robot_navigation/perception/place_detector.hpp"
#include "robot_navigation/perception/scan_processor.hpp"

namespace robot_navigation {
	bool PlaceDetector::detect(const ProcessedScan& scan, const Pose2D& robot_pose, PlaceObservation& observation) const {x
		observation.pose = robot_pose;
		bool success = ScanProcessor::computeFingerprint(scan, observation.fingerprint);
		observation.type = classifyPlace(scan);
		
		return success;
	}
	
	PlaceType PlaceDetector::classifyPlace(const int open_spaces) const {
		PlaceType place;
		if (open_areas == 1) place = PlaceType::DEAD_END;
		else if (open_areas == 2) place = PlaceType::CORRIDOR;
		else if (open_areas > 2) place = PlaceType::JUNCTION;

		return place;
	}
	
	int unexplored_spaces(const ProcessedScan& scan) const {
		
	}
	
	// idea for unexplored spaces function:
	// so like you first need store your prev_nodes angles to ensure they will not intersect (yayy more to include... 
	// so each node keep track of the frontier they were responsible for, for unmarked nodes. 
	// returns coordinates of the frontiers as an array
}
