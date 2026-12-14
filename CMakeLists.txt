cmake_minimum_required(VERSION 3.16)
project(visual_guess CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_executable(visual_guess src/main.cpp)
target_include_directories(visual_guess PRIVATE include)
target_compile_options(visual_guess PRIVATE -Wall -Wextra)
