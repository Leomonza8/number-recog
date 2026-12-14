#pragma once
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace mnist {

// Os arquivos MNIST guardam inteiros em big-endian
inline uint32_t read_u32(std::ifstream& f) {
    unsigned char b[4];
    f.read(reinterpret_cast<char*>(b), 4);
    return (uint32_t(b[0]) << 24) | (uint32_t(b[1]) << 16) |
           (uint32_t(b[2]) << 8) | uint32_t(b[3]);
}

struct Images {
    uint32_t count = 0, rows = 0, cols = 0;
    std::vector<uint8_t> pixels;  // count * rows * cols, valores 0..255

    const uint8_t* at(size_t i) const { return &pixels[i * rows * cols]; }
};

inline Images load_images(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open " + path);
    if (read_u32(f) != 2051) throw std::runtime_error("Bad magic number in " + path);

    Images img;
    img.count = read_u32(f);
    img.rows = read_u32(f);
    img.cols = read_u32(f);
    img.pixels.resize(size_t(img.count) * img.rows * img.cols);
    f.read(reinterpret_cast<char*>(img.pixels.data()), img.pixels.size());
    return img;
}

inline std::vector<uint8_t> load_labels(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open " + path);
    if (read_u32(f) != 2049) throw std::runtime_error("Bad magic number in " + path);

    uint32_t count = read_u32(f);
    std::vector<uint8_t> labels(count);
    f.read(reinterpret_cast<char*>(labels.data()), count);
    return labels;
}

}  // namespace mnist
