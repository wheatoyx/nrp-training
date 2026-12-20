#pragma once

#include "robot_navigation/neural_network/nn_interface.hpp"

namespace robot_navigation
{

class NativeInference : public NeuralNetwork
{
public:
    Action predict(const State& state) override;

private:
    static float relu(float x);
    static float tanh_activation(float x);
};

} // namespace robot_navigation

