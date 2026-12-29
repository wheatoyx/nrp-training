#pragma once

#include "robot_navigation/core/types.hpp"
#include "robot_navigation/mapping/topological_graph.hpp"
#include "robot_navigation/localisation/disjoint_set.hpp"
#include "robot_navigation/perception/place_detector.hpp"
#include <cmath>

namespace robot_navigation
{

class LoopRecogniser
{
public:
    bool point_of_inspection
    
    float FFTsimilarity(FFTFingerprint& a, FFTFingerprint& b) { // compares FFT similarity and returns a cosine rule
		float dot = 0.0f;
		float norm_a = 0.0f;
		float norm_b = 0.0f;

		for (int i=0; i<FFT_COMPONENTS; i++) {
			float mag_a = std::sqrt(
				a.real[i] * a.real[i] +
				a.imaginary[i] * a.imaginary[i]
			);

			float mag_b = std::sqrt(
				b.real[i] * b.real[i] +
				b.imaginary[i] * b.imaginary[i]
			);

			dot += mag_a * mag_b;
			norm_a += mag_a * mag_a;
			norm_b += mag_b * mag_b;
		}

		if (norm_a == 0.0f || norm_b == 0.0f)
			return 0.0f;

		return dot / (std::sqrt(norm_a) * std::sqrt(norm_b)); // nearer 1.0 means good
	}

private:
};

}
