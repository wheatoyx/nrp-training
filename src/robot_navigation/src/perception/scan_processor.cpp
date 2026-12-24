#include "robot_navigation/perception/scan_processor.hpp"
#include <cmath>
#include <fftw3.h>

namespace robot_navigation {
	bool ScanProcessor::process(const LidarScan& input, ProcessedScan& output) const {
		output.ranges.fill(0.0f);
		output.valid.fill(false);
		
		// assign point cloud to bins
		for (int i = 0; i<input.sample_count; i++) {
			const float angle = input.angles[i];
			const float range = input.ranges[i];
			
			if (!std::isfinite(angle) || !std::isfinite(range) || range <= 0.0f) continue;
			
			float norm_angle = std::fmod(angle, 360.0f);
			
			if (norm_angle < 0.0f) norm_angle += 360.0f; // make your angle 0 to 359
			
			const std::size_t bin_index = static_cast<std::size_t>(std::round(norm_angle)) % 360;
			if (!output.valid[bin_index] || output.ranges[bin_index] > range) {
				output.ranges[bin_index] = range;
				output.valid[bin_index] = true;
			}
		}
		
		int num_valid = 0;
		for (int i =0; i<360; i++) {
			if (output.valid[i]) num_valid++;
		}
		if (num_valid < 288) return false; // don't accept scans with <80% validity
		
		
		std::size_t start_ind = 0;
		while (!output.valid[start_ind]) start_ind++; // find the first filled bin
		
		std::size_t first_ind = start_ind;
		
		
		// fill missing bins through interpolation
		for (std::size_t i=0; i<360; i++) {
			int ind = (start_ind + i)%360;
			int length = 0;
			while (!output.valid[ind]) {
				ind++;
				i++;
				ind = ind % 360;
				if (output.valid[ind]) {
					interpolateAngles(first_ind, ind, length, output);
					i--;
				}
				length++;
			}
			first_ind = ind;
		}
		return true;
	}
	
	bool ScanProcessor::computeFingerprint(const ProcessedScan& scan, FFTFingerprint& fingerprint) const {
		constexpr int FFT_SIZE = 360;

		// Allocate FFT input and output
		fftwf_complex* input = fftwf_alloc_complex(FFT_SIZE);
		fftwf_complex* output = fftwf_alloc_complex(FFT_SIZE);

		if (!input || !output) {
			fftwf_free(input);
			fftwf_free(output);
			return false;
		}

		// Copy scan ranges into FFT input
		for (int i = 0; i < FFT_SIZE; i++) {
			input[i][0] = scan.ranges[i]; // Real component
			input[i][1] = 0.0f;           // Imaginary component
		}

		// Create FFT plan
		fftwf_plan plan = fftwf_plan_dft_1d(
			FFT_SIZE,
			input,
			output,
			FFTW_FORWARD,
			FFTW_ESTIMATE
		);

		if (!plan) {
			fftwf_free(input);
			fftwf_free(output);
			return false;
		}

		// Execute FFT
		fftwf_execute(plan);

		// Store fingerprint coefficients
		for (int i = 0; i < FFT_COMPONENTS; i++) {
			fingerprint.real[i] = output[i][0];
			fingerprint.imaginary[i] = output[i][1];
		}

		// Cleanup
		fftwf_destroy_plan(plan);
		fftwf_free(input);
		fftwf_free(output);

		return true;
	}
	
	void ScanProcessor::interpolateAngles(const std::size_t start_ind, const std::size_t end_ind, const int length, ProcessedScan& output) const {
		const float increments = (output.ranges[end_ind] - output.ranges[start_ind]) / static_cast<float>(length+1);
		const float start_range = output.ranges[start_ind];
		for (int i = 1; i<=length; i++) {
			int ind = (start_ind + i) % 360;
			output.ranges[ind] = start_range + increments*i;
			output.valid[ind] = true;
		}
		return;
	}
}
