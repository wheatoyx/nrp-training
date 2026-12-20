
#include "robot_navigation/neural_network/native_inference.hpp"

#include <fstream>
#include <iostream>
#include <iomanip>
#include <cmath>

int main()
{
    robot_navigation::NativeInference network;

    std::ifstream states_file("test_states.txt");
    std::ifstream expected_file("expected_actions.txt");

    if (!states_file || !expected_file)
    {
        std::cerr << "Could not open test files.\n";
        return 1;
    }

    float max_error = 0.0f;

    for (int n = 0; n < 100; ++n)
    {
        robot_navigation::NeuralNetwork::State state{};

        for (int i = 0; i < 21; ++i)
        {
            if (!(states_file >> state[i]))
            {
                std::cerr << "Invalid state data.\n";
                return 1;
            }
        }

        float expected[2];

        if (!(expected_file >> expected[0] >> expected[1]))
        {
            std::cerr << "Invalid expected output data.\n";
            return 1;
        }

        auto actual = network.predict(state);

        for (int i = 0; i < 2; ++i)
        {
            float error = std::abs(actual[i] - expected[i]);

            if (error > max_error)
                max_error = error;
        }
    }

    std::cout << std::fixed << std::setprecision(10);
    std::cout << "Maximum error: " << max_error << '\n';

    if (max_error < 0.00001f)
    {
        std::cout << "ALL TESTS PASSED!\n";
    }
    else
    {
        std::cout << "TESTS FAILED!\n";
        return 1;
    }

    return 0;
}

