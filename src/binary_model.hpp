#pragma once
#include <array>
#include <istream>
#include <vector>
namespace sf {
std::array<std::vector<float>,10> read_binary_model(std::istream&);
}
