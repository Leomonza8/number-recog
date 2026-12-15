#include <algorithm>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "mnist.h"
#include "network.h"

// Hiperparâmetros do capítulo 1 do livro do Nielsen, adaptados a 16-16.
constexpr int kEpochs = 30;
constexpr int kBatch = 10;
// O livro usa lr = 3,0 com o custo ½Σ(a − y)²; como usamos Σ(a − y)²
// (gradiente 2x maior), 1,5 dá exatamente o mesmo passo.
constexpr float kLearningRate = 0.1f;
constexpr unsigned kSeed = 42;

// Pixels 0..255 → floats 0..1, uma imagem atrás da outra.
static std::vector<float> normalize(const mnist::Images& img) {
    std::vector<float> out(img.pixels.size());
    for (size_t i = 0; i < out.size(); ++i) out[i] = img.pixels[i] / 255.0f;
    return out;
}

static double accuracy(const nn::Network& net, const std::vector<float>& x,
                       const std::vector<uint8_t>& y, size_t pixels) {
    size_t correct = 0;
    for (size_t i = 0; i < y.size(); ++i)
        if (net.predict(&x[i * pixels]) == y[i]) ++correct;
    return double(correct) / double(y.size());
}

static void show(const mnist::Images& images, size_t idx) {
    const uint8_t* p = images.at(idx);
    for (uint32_t r = 0; r < images.rows; ++r) {
        for (uint32_t c = 0; c < images.cols; ++c) {
            uint8_t v = p[r * images.cols + c];
            std::cout << (v > 128 ? "##" : v > 50 ? ".." : "  ");
        }
        std::cout << "\n";
    }
}

int main() {
    auto train_img = mnist::load_images("data/raw/train-images-idx3-ubyte");
    auto train_lbl = mnist::load_labels("data/raw/train-labels-idx1-ubyte");
    auto test_img = mnist::load_images("data/raw/t10k-images-idx3-ubyte");
    auto test_lbl = mnist::load_labels("data/raw/t10k-labels-idx1-ubyte");

    const size_t pixels = size_t(train_img.rows) * train_img.cols;
    auto train_x = normalize(train_img);
    auto test_x = normalize(test_img);

    nn::Network net({int(pixels), 16, 16, 10}, kSeed);
    std::printf("Rede 784-16-16-10 (sigmoid), %zu parâmetros\n", net.parameter_count());
    std::printf("Treino: %u imagens, teste: %u imagens\n", train_img.count, test_img.count);
    std::printf("Antes de treinar: %.2f%% no teste (chute ≈ 10%%)\n\n",
                100.0 * accuracy(net, test_x, test_lbl, pixels));

    std::mt19937 rng(kSeed);
    std::vector<size_t> order(train_img.count);
    std::iota(order.begin(), order.end(), 0);

    std::vector<const float*> xs;
    std::vector<uint8_t> ys;
    for (int epoch = 1; epoch <= kEpochs; ++epoch) {
        auto t0 = std::chrono::steady_clock::now();
        std::shuffle(order.begin(), order.end(), rng);

        double cost = 0.0;
        size_t batches = 0;
        for (size_t start = 0; start < order.size(); start += kBatch) {
            size_t end = std::min(order.size(), start + kBatch);
            xs.clear();
            ys.clear();
            for (size_t i = start; i < end; ++i) {
                xs.push_back(&train_x[order[i] * pixels]);
                ys.push_back(train_lbl[order[i]]);
            }
            cost += net.train_batch(xs, ys, kLearningRate);
            ++batches;
        }

        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("Época %2d/%d  custo %.4f  teste %.2f%%  (%.1fs)\n", epoch, kEpochs,
                    cost / batches, 100.0 * accuracy(net, test_x, test_lbl, pixels), secs);
    }

    // Mostra algumas imagens de teste com o que a rede "pensa" de cada uma.
    for (size_t idx : {0, 7, 42}) {
        std::cout << "\n";
        show(test_img, idx);
        auto out = net.output(&test_x[idx * pixels]);
        int guess = net.predict(&test_x[idx * pixels]);
        std::printf("Rótulo: %d   Previsão: %d %s\n", test_lbl[idx], guess,
                    guess == test_lbl[idx] ? "(acertou)" : "(errou)");
        for (int d = 0; d < 10; ++d) {
            int bar = int(out[d] * 30 + 0.5f);
            std::printf("  %d %.3f %s\n", d, out[d], std::string(bar, '#').c_str());
        }
    }
}
