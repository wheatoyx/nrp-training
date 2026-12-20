#pragma once

#include <array>

namespace robot_navigation
{

class NeuralNetwork
{
public:
    static constexpr int STATE_DIM = 21;
    static constexpr int ACTION_DIM = 2;

    using State = std::array<float, STATE_DIM>;
    using Action = std::array<float, ACTION_DIM>;

    virtual ~NeuralNetwork() = default;

    virtual Action predict(const State& state) = 0;
};

} // namespace robot_navigation
