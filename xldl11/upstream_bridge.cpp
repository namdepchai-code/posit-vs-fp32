#include <algorithm>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <string>
#include "LeNet5_posit.hpp"

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif

struct Model {
    virtual ~Model() = default;
    virtual double batch(const float*, const uint8_t*, int, bool, float, int64_t*, float*) = 0;
    virtual void save(uint16_t*, uint16_t*, uint8_t*, uint16_t*) = 0;
    virtual void restore(const uint16_t*, const uint16_t*, const uint8_t*, bool) = 0;
};

template<int Bits, int Es, int OptBits, int LossBits>
struct Settings {
    using Forward = sw::unum::posit<Bits, Es>;
    using Backward = Forward;
    using Gradient = Forward;
    using Optimizer = sw::unum::posit<OptBits, Es>;
    using Loss = sw::unum::posit<LossBits, Es>;
};

template<class T>
struct ReferenceModel final : Model {
    using F = typename T::Forward;
    using L = typename T::Loss;
    using O = typename T::Optimizer;
    LeNet5_posit<T> model;
    SGD<O> optimizer;

    explicit ReferenceModel(const float* initial)
        : optimizer(model.parameters(), SGDOptions<O>(1.0f / 16, 0.5f)) {
        for (auto& parameter : model.parameters()) {
            for (size_t i = 0; i < parameter.weight.size(); ++i) {
                parameter.weight[i] = *initial++;
            }
            parameter.update();
        }
    }

    double batch(const float* images, const uint8_t* labels, int count,
                 bool training, float lr, int64_t* predictions, float* logits) override {
        if (training) model.train();
        else model.eval();
        const size_t n = count;
        StdTensor<F> input({n, 1, 28, 28});
        StdTensor<unsigned short> targets(n);
        for (size_t i = 0; i < input.size(); ++i) input[i] = images[i];
        for (size_t i = 0; i < n; ++i) targets[i] = labels[i];
        const auto output = model.forward(input);
        for (int i = 0; i < count; ++i) {
            int best = 0;
            for (int j = 0; j < 10; ++j) {
                if (output[i * 10 + j] > output[i * 10 + best]) best = j;
                if (logits) logits[i * 10 + j] = float(output[i * 10 + j]);
            }
            predictions[i] = best;
        }
        cross_entropy_loss<L> loss(output, targets, Reduction::Sum);
        if (training) {
            optimizer.options().learning_rate = lr;
            optimizer.zero_grad();
            loss.backward(model);
            optimizer.step();
        }
        return loss.template item<float>();
    }

    void save(uint16_t* master, uint16_t* velocity, uint8_t* has_velocity, uint16_t* inference) override {
        auto& velocities = optimizer.checkpoint_velocities();
        size_t layer = 0;
        for (auto& parameter : model.parameters()) {
            auto& momentum = velocities[layer++];
            *has_velocity++ = !momentum.empty();
            for (size_t i = 0; i < parameter.weight.size(); ++i) {
                const O weight = parameter.weight[i];
                *master++ = weight.get().to_ullong();
                *velocity++ = momentum.empty() ? 0 : momentum[i].get().to_ullong();
                *inference++ = F(weight).get().to_ullong();
            }
        }
    }

    void restore(const uint16_t* master, const uint16_t* velocity,
                 const uint8_t* has_velocity, bool inference) override {
        auto& velocities = optimizer.checkpoint_velocities();
        size_t layer = 0;
        for (auto& parameter : model.parameters()) {
            auto& momentum = velocities[layer++];
            const bool has_momentum = has_velocity && *has_velocity++;
            momentum = has_momentum ? StdTensor<O>(parameter.weight.shape()) : StdTensor<O>();
            for (size_t i = 0; i < parameter.weight.size(); ++i) {
                if (inference) {
                    F code;
                    code.set_raw_bits(*master++);
                    parameter.weight[i] = O(code);
                } else {
                    parameter.weight[i].set_raw_bits(*master++);
                }
                if (has_momentum) momentum[i].set_raw_bits(velocity[i]);
            }
            if (velocity) velocity += parameter.weight.size();
            parameter.update();
        }
    }
};

static thread_local std::string last_error;

EXPORT const char* upstream_error() { return last_error.c_str(); }

EXPORT Model* upstream_create(int bits, int es, int optimizer, int loss, const float* initial) {
    try {
        #define CASE(B, E, O, L) \
            if (bits == B && es == E && optimizer == O && loss == L) \
                return new ReferenceModel<Settings<B, E, O, L>>(initial)
        #if QUIRE_MODE == 0
        CASE(16, 1, 16, 16);
        CASE(12, 1, 12, 12);
        CASE(10, 1, 10, 10);
        CASE(8, 0, 8, 8);
        #else
        CASE(10, 1, 10, 10);
        CASE(8, 0, 8, 8);
        CASE(8, 1, 8, 8);
        CASE(8, 2, 8, 8);
        CASE(8, 2, 12, 8);
        CASE(8, 2, 12, 12);
        CASE(8, 2, 12, 10);
        CASE(8, 2, 10, 10);
        #endif
        #undef CASE
        throw std::invalid_argument("Unsupported PositNN configuration");
    } catch (const std::exception& error) {
        last_error = error.what();
        return nullptr;
    }
}

EXPORT void upstream_destroy(Model* model) { delete model; }

EXPORT int upstream_batch(Model* model, const float* images, const uint8_t* labels,
                          int count, int training, float lr, int64_t* predictions,
                          float* logits, double* loss) {
    try {
        *loss = model->batch(images, labels, count, training != 0, lr, predictions, logits);
        return 0;
    } catch (const std::exception& error) {
        last_error = error.what();
        return -1;
    }
}

EXPORT int upstream_state(Model* model, uint16_t* master, uint16_t* velocity,
                          uint8_t* has_velocity, uint16_t* inference) {
    try {
        model->save(master, velocity, has_velocity, inference);
        return 0;
    } catch (const std::exception& error) {
        last_error = error.what();
        return -1;
    }
}

EXPORT int upstream_restore(Model* model, const uint16_t* master,
                            const uint16_t* velocity, const uint8_t* has_velocity, int inference) {
    try {
        model->restore(master, velocity, has_velocity, inference != 0);
        return 0;
    } catch (const std::exception& error) {
        last_error = error.what();
        return -1;
    }
}
