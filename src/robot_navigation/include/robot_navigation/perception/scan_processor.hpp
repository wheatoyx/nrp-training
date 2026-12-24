#pragma once

#include "robot_navigation/core/types.hpp"

namespace robot_navigation
{

class ScanProcessor
{
public:
    bool process(
        const LidarScan& input,
        ProcessedScan& output
    ) const;

    bool computeFingerprint(
        const ProcessedScan& scan,
        FFTFingerprint& fingerprint
    ) const;

private:
	void interpolateAngles(
		std::size_t start_ind, 
		std::size_t end_ind, 
		ProcessedScan& output
	) const;
};

}
