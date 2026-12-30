#pragma once
#include "engine.hpp"
#include <array>
#include <vector>

namespace sf {
enum class Kernel { arena, tuned, time_major, sse2, avx2, neon };
const char* kernel_name(Kernel) noexcept;
bool kernel_available(Kernel) noexcept;
Kernel parse_kernel(const std::string&);
struct TensorView {
    float* data;
    std::size_t size;
    float& at(std::size_t i) const;
};
class alignas(64) Workspace {
    // Normalized input and deep output never coexist; share one region.
    static constexpr std::size_t large=D*T, encoder=H*T, pooled=D;
    std::array<float,large+encoder+pooled> memory_;
    friend class OptimizedExecutor;
    TensorView view(std::size_t offset,std::size_t count);
public:
    Workspace() noexcept {} // all used elements are overwritten before consumption
    static constexpr std::size_t bytes=(large+encoder+pooled)*sizeof(float);
    static_assert(C*T<=large && H<=pooled && D<=pooled);
    static_assert(large%16==0 && encoder%16==0);
    Workspace(const Workspace&)=delete;
    Workspace& operator=(const Workspace&)=delete;
};
struct BatchItem { Window input; Mode mode=Mode::full; Policy policy{}; };
class OptimizedExecutor {
    const Model model_;
    const Kernel kernel_;
public:
    explicit OptimizedExecutor(Model,Kernel);
    Kernel kernel() const noexcept {return kernel_;}
    std::size_t weight_bytes() const noexcept {return model_.weight_bytes();}
    Result run(const Window&,Mode,Policy,Workspace&,Trace* =nullptr) const;
    // Each worker owns its own arena, outputs preserve input order, bounded size/worker count.
    std::vector<Result> batch(const std::vector<BatchItem>&,std::size_t workers) const;
};
int optimization_main(int,char**);
}
