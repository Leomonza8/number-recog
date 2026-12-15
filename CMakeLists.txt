cmake_minimum_required(VERSION 3.16)
project(number_recog CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_executable(number_recog src/main.cpp)
target_include_directories(number_recog PRIVATE include)
target_compile_options(number_recog PRIVATE -Wall -Wextra)
