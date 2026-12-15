#pragma once
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

// Rede neural totalmente conectada, no estilo do vídeo do 3Blue1Brown e do
// capítulo 1 do livro "Neural Networks and Deep Learning" (Michael Nielsen):
// ativação sigmoid em todas as camadas, custo de erro quadrático e SGD com
// mini-batches.
namespace nn {

inline float sigmoid(float z) { return 1.0f / (1.0f + std::exp(-z)); }

// Uma camada liga `in` neurônios da camada anterior a `out` neurônios desta.
struct Layer {
    int in = 0, out = 0;
    std::vector<float> w;  // out × in, linha j = pesos que chegam no neurônio j
    std::vector<float> b;  // out, um bias por neurônio

    float& W(int j, int k) { return w[size_t(j) * in + k]; }
    float W(int j, int k) const { return w[size_t(j) * in + k]; }
};

class Network {
public:
    // sizes = {784, 16, 16, 10} cria 3 camadas de pesos.
    Network(const std::vector<int>& sizes, unsigned seed) {
        std::mt19937 rng(seed);
        for (size_t l = 0; l + 1 < sizes.size(); ++l) {
            Layer L;
            L.in = sizes[l];
            L.out = sizes[l + 1];
            // Pesos ~ N(0, 1/sqrt(entradas)): evita que a soma ponderada
            // fique enorme e a sigmoid "sature" logo no começo.
            std::normal_distribution<float> wdist(0.0f, 1.0f / std::sqrt(float(L.in)));
            std::normal_distribution<float> bdist(0.0f, 1.0f);
            L.w.resize(size_t(L.out) * L.in);
            L.b.resize(L.out);
            for (auto& v : L.w) v = wdist(rng);
            for (auto& v : L.b) v = bdist(rng);
            layers.push_back(std::move(L));
        }
    }

    // Forward completo. Devolve a ativação de todas as camadas:
    // acts[0] = entrada, acts.back() = as 10 saídas.
    std::vector<std::vector<float>> forward(const float* x) const {
        std::vector<std::vector<float>> acts(layers.size() + 1);
        acts[0].assign(x, x + layers[0].in);
        for (size_t l = 0; l < layers.size(); ++l) {
            const Layer& L = layers[l];
            const auto& a = acts[l];
            auto& next = acts[l + 1];
            next.resize(L.out);
            for (int j = 0; j < L.out; ++j) {
                float z = L.b[j];
                for (int k = 0; k < L.in; ++k) z += L.W(j, k) * a[k];
                next[j] = sigmoid(z);
            }
        }
        return acts;
    }

    std::vector<float> output(const float* x) const { return forward(x).back(); }

    // O dígito previsto é o neurônio de saída mais ativo.
    int predict(const float* x) const {
        auto out = output(x);
        int best = 0;
        for (int i = 1; i < int(out.size()); ++i)
            if (out[i] > out[best]) best = i;
        return best;
    }

    // Um passo de gradient descent sobre um mini-batch.
    // xs[i] aponta para 784 floats em [0, 1]; ys[i] é o dígito correto.
    // Devolve o custo médio do batch: média de Σ (saída − esperado)².
    float train_batch(const std::vector<const float*>& xs,
                      const std::vector<uint8_t>& ys, float lr) {
        // Gradientes acumulados do batch, com o mesmo formato dos pesos.
        std::vector<Layer> grad = layers;
        for (auto& g : grad) {
            std::fill(g.w.begin(), g.w.end(), 0.0f);
            std::fill(g.b.begin(), g.b.end(), 0.0f);
        }

        float cost = 0.0f;
        for (size_t i = 0; i < xs.size(); ++i) cost += backprop(xs[i], ys[i], grad);

        // w ← w − (lr / m) · ∂C/∂w
        const float step = lr / float(xs.size());
        for (size_t l = 0; l < layers.size(); ++l) {
            for (size_t n = 0; n < layers[l].w.size(); ++n) layers[l].w[n] -= step * grad[l].w[n];
            for (size_t n = 0; n < layers[l].b.size(); ++n) layers[l].b[n] -= step * grad[l].b[n];
        }
        return cost / float(xs.size());
    }

    size_t parameter_count() const {
        size_t n = 0;
        for (const auto& L : layers) n += L.w.size() + L.b.size();
        return n;
    }

private:
    std::vector<Layer> layers;

    // Backpropagation de um exemplo: soma o gradiente dele em `grad` e
    // devolve o custo desse exemplo.
    float backprop(const float* x, int label, std::vector<Layer>& grad) const {
        auto acts = forward(x);
        const auto& out = acts.back();

        // Camada de saída. Com C = Σ (a − y)² e a = σ(z):
        //   ∂C/∂z = 2(a − y) · σ'(z),  e σ'(z) = a(1 − a).
        // (O vídeo usa esse custo; o livro usa ½Σ(a − y)², que só tira o 2.)
        std::vector<float> delta(out.size());
        float cost = 0.0f;
        for (size_t j = 0; j < out.size(); ++j) {
            float y = (int(j) == label) ? 1.0f : 0.0f;
            float diff = out[j] - y;
            cost += diff * diff;
            delta[j] = 2.0f * diff * out[j] * (1.0f - out[j]);
        }

        // Da última camada para a primeira.
        for (size_t l = layers.size(); l-- > 0;) {
            const Layer& L = layers[l];
            const auto& a_prev = acts[l];  // entrada desta camada
            Layer& G = grad[l];

            // ∂C/∂b = delta,   ∂C/∂w[j][k] = delta[j] · a_prev[k]
            for (int j = 0; j < L.out; ++j) {
                G.b[j] += delta[j];
                for (int k = 0; k < L.in; ++k) G.W(j, k) += delta[j] * a_prev[k];
            }

            if (l == 0) break;  // não há o que propagar para a imagem

            // delta da camada anterior: (Wᵀ · delta) ⊙ σ'(z_prev)
            std::vector<float> prev(L.in, 0.0f);
            for (int j = 0; j < L.out; ++j)
                for (int k = 0; k < L.in; ++k) prev[k] += L.W(j, k) * delta[j];
            for (int k = 0; k < L.in; ++k) prev[k] *= a_prev[k] * (1.0f - a_prev[k]);
            delta = std::move(prev);
        }
        return cost;
    }
};

}  // namespace nn
