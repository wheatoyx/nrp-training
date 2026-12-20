#include "robot_navigation/neural_network/native_inference.hpp"
#include "robot_navigation/neural_network/actor_weights.h"

#include <array>
#include <cmath>

namespace robot_navigation
{

float NativeInference::relu(float x)
{
    return x > 0.0f ? x : 0.0f;
}

float NativeInference::tanh_activation(float x)
{
    return std::tanh(x);
}

NeuralNetwork::Action NativeInference::predict(const State& state)
{
    // Layer 1: 21 -> 128
    std::array<float, 128> hidden1{};

    for (int i = 0; i < 128; ++i)
    {
        float sum = network_0_bias[i];

        for (int j = 0; j < 21; ++j)
        {
            sum += network_0_weight[i * 21 + j] * state[j];
        }

        hidden1[i] = relu(sum);
    }

    // Layer 2: 128 -> 128
    std::array<float, 128> hidden2{};

    for (int i = 0; i < 128; ++i)
    {
        float sum = network_2_bias[i];

        for (int j = 0; j < 128; ++j)
        {
            sum += network_2_weight[i * 128 + j] * hidden1[j];
        }

        hidden2[i] = relu(sum);
    }

    // Layer 3: 128 -> 2
    Action output{};

    for (int i = 0; i < 2; ++i)
    {
        float sum = network_4_bias[i];

        for (int j = 0; j < 128; ++j)
        {
            sum += network_4_weight[i * 128 + j] * hidden2[j];
        }

        output[i] = tanh_activation(sum);
    }

    return output;
}

} // namespace robot_navigation

