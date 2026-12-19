#include "gradforge/idx.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "gradforge/mnist.hpp"

namespace {

using gradforge::load_mnist;
using gradforge::parse_idx;

using Bytes = std::vector<std::uint8_t>;

Bytes idx(const std::vector<std::uint32_t>& dims, std::size_t payload, std::uint8_t fill = 0) {
    Bytes out{0, 0, 8, static_cast<std::uint8_t>(dims.size())};
    for (const std::uint32_t d : dims) {
        for (const unsigned shift : {24U, 16U, 8U, 0U}) {
            out.push_back(static_cast<std::uint8_t>(d >> shift));
        }
    }
    out.insert(out.end(), payload, fill);
    return out;
}

TEST(Idx, ParsesBigEndianDimensions) {
    const auto r = parse_idx(idx({258, 2}, 516, 7), 2);  // 258 = 0x0102 differs if bytes are swapped
    ASSERT_TRUE(r) << r.error();
    EXPECT_EQ(r.value().dims, (std::vector<std::size_t>{258, 2}));
    EXPECT_EQ(r.value().data, Bytes(516, 7));
}

TEST(Idx, RejectsEveryTruncationAndTrailingBytes) {
    Bytes good = idx({2, 3}, 6);
    for (std::size_t n = 0; n < good.size(); ++n) {
        EXPECT_FALSE(parse_idx(std::span(good).first(n), 2)) << n << " bytes";
    }
    good.push_back(0);
    EXPECT_FALSE(parse_idx(good, 2));
}

TEST(Idx, RejectsWrongMagic) {
    const Bytes good = idx({2}, 2);
    for (std::size_t i = 0; i < 4; ++i) {
        Bytes bad = good;
        bad[i] ^= 1U;
        EXPECT_FALSE(parse_idx(bad, 1)) << "byte " << i;
    }
    EXPECT_FALSE(parse_idx(good, 3));
}

TEST(Idx, RejectsOverflowingAndForgedDimensions) {
    // 65536^4 = 2^64 wraps to 0, which would match the empty payload.
    EXPECT_FALSE(parse_idx(idx({65536, 65536, 65536, 65536}, 0), 4));
    EXPECT_FALSE(parse_idx(idx({0xFFFFFFFF}, 10), 1));
}

class MnistFiles : public testing::Test {
protected:
    void SetUp() override {
        const std::string test = testing::UnitTest::GetInstance()->current_test_info()->name();
        dir_ = std::filesystem::path(testing::TempDir()) / ("gradforge_" + test);
        std::filesystem::create_directories(dir_);
    }
    void TearDown() override { std::filesystem::remove_all(dir_); }

    std::filesystem::path write(const std::string& name, const Bytes& bytes) {
        std::ofstream out(dir_ / name, std::ios::binary);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
        return dir_ / name;
    }

    std::filesystem::path dir_;
};

TEST_F(MnistFiles, LoadsAndBatches) {
    const auto set = load_mnist(write("i", idx({2, 28, 28}, 1568, 255)), write("l", idx({2}, 2, 9)));
    ASSERT_TRUE(set) << set.error();
    const std::array<std::size_t, 1> second{1};
    const auto batch = image_batch(set.value(), second);
    EXPECT_EQ(batch.shape(), (gradforge::Shape{1, 784}));
    EXPECT_EQ(batch.at({0, 783}), 1.0F);
    EXPECT_EQ(label_batch(set.value(), second), (std::vector<std::size_t>{9}));
    const std::array<std::size_t, 1> missing{2};
    EXPECT_THROW((void)image_batch(set.value(), missing), std::out_of_range);
}

TEST_F(MnistFiles, RejectsInconsistentSets) {
    const auto images = write("images", idx({2, 28, 28}, 1568));
    EXPECT_FALSE(load_mnist(images, write("count", idx({3}, 3))));
    EXPECT_FALSE(load_mnist(images, write("range", idx({2}, 2, 10))));
    EXPECT_FALSE(load_mnist(write("size", idx({2, 27, 28}, 1512)), write("ok", idx({2}, 2))));
    EXPECT_FALSE(load_mnist(write("none", idx({0, 28, 28}, 0)), write("none_l", idx({0}, 0))));
    EXPECT_FALSE(load_mnist(dir_ / "absent", dir_ / "absent"));
    EXPECT_FALSE(load_mnist(dir_, dir_));
}

}  // namespace
