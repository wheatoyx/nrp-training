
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

private:
    bool computeFingerprint(
        const ProcessedScan& scan,
        FFTFingerprint& fingerprint
    ) const;
};

}
