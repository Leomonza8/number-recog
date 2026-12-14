#include <iostream>
#include "mnist.h"

int main() {
    auto images = mnist::load_images("data/raw/train-images-idx3-ubyte");
    auto labels = mnist::load_labels("data/raw/train-labels-idx1-ubyte");

    std::cout << "Loaded " << images.count << " images of "
              << images.rows << "x" << images.cols << "\n\n";

    size_t idx = 0;  // troque para ver outros dígitos
    const uint8_t* p = images.at(idx);
    for (uint32_t r = 0; r < images.rows; ++r) {
        for (uint32_t c = 0; c < images.cols; ++c) {
            uint8_t v = p[r * images.cols + c];
            std::cout << (v > 128 ? "##" : v > 50 ? ".." : "  ");
        }
        std::cout << "\n";
    }
    std::cout << "\nLabel: " << int(labels[idx]) << "\n";
}
