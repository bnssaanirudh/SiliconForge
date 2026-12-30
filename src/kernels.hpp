#pragma once
#include "optimized.hpp"
namespace sf::micro {
void convolution(Kernel,const float*,const float*,const float*,float*,std::size_t,std::size_t);
float dense(Kernel,const float*,const float*,std::size_t,float);
}
