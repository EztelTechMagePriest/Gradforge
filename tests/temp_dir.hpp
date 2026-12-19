#pragma once

#include <gtest/gtest.h>
#include <unistd.h>

#include <filesystem>
#include <string>

// A directory of its own for the running test, removed afterwards. The process id keeps test runs
// of different builds apart when they happen at the same time.
class TempDirTest : public testing::Test {
protected:
    void SetUp() override {
        const std::string test = testing::UnitTest::GetInstance()->current_test_info()->name();
        dir_ = std::filesystem::path(testing::TempDir()) /
               ("gradforge_" + test + "_" + std::to_string(getpid()));
        std::filesystem::create_directories(dir_);
    }
    void TearDown() override { std::filesystem::remove_all(dir_); }

    std::filesystem::path dir_;
};
