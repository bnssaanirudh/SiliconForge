#pragma once
#include <array>
#include <cstddef>
#include <istream>
#include <string>
#include <vector>

namespace sf {
inline constexpr std::size_t C=9,T=128,H=16,D=32,K=6;
using Window=std::array<float,C*T>;
using Logits=std::array<float,K>;
enum class Mode { shallow, full, adaptive, conditional_full_diagnostic };
enum class Route { shallow, full, abstain };
enum class Reason { forced_shallow, confident_shallow, forced_full, deep_fallback, below_shallow_budget, below_full_budget, below_remaining_budget, deadline_exceeded, cost_profile_unavailable };
struct Policy {
    double threshold=0, budget_ms=0, shallow_ms=1, full_ms=2, temperature=1;
};
struct Result {
    Route route=Route::abstain;
    Reason reason=Reason::below_shallow_budget;
    Logits logits{};
    std::size_t label=0;
    double confidence=0;
    bool accepted() const noexcept {return route!=Route::abstain;}
};
struct DeadlineInfo {
    double elapsed_ns=0, post_shallow_ns=0, remaining_ns=0, shallow_confidence=0;
    bool shallow_evaluated=false, compute_attempted=false, deadline_miss=false;
    Route attempted_route=Route::abstain;
};
struct Trace {
    double normalization_ns=0, encoder_ns=0, shallow_head_ns=0, deep_ns=0, full_head_ns=0, decision_ns=0;
    std::size_t allocation_calls=0, deallocation_calls=0, allocated_bytes=0, live_bytes=0, peak_live_bytes=0;
};
class Model {
    using Weights=std::vector<float>;
    Weights mean_,scale_,w1_,b1_,ws_,bs_,w2_,b2_,wd_,bd_;
    Model()=default;
    friend class Executor;
    friend class OptimizedExecutor;
public:
    static Model load(const std::string& path);
    std::size_t weight_bytes() const noexcept;
};
class Executor {
    const Model model_;
    Result run_impl(const Window&, Mode, Policy, Trace*, DeadlineInfo*, double) const;
public:
    explicit Executor(Model model);
    std::size_t weight_bytes() const noexcept {return model_.weight_bytes();}
    Result run(const Window& input, Mode mode, Policy policy={}, Trace* trace=nullptr) const;
    Result run_profiled(const Window&, Policy, double deep_increment_ns, DeadlineInfo&) const;
};
Window read_window(std::istream& in);
Window load_window(const std::string& path);
void require_end(std::istream& in);
const char* route_name(Route route) noexcept;
const char* reason_name(Reason reason) noexcept;
}
