cmake_minimum_required(VERSION 3.10)
project(ArmorDetection)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 指定 OpenCV 4.5.4 安装路径
set(OpenCV_DIR "/usr/local/opencv4.5.4/lib/cmake/opencv4")
find_package(OpenCV REQUIRED)
include_directories(${OpenCV_INCLUDE_DIRS})

# 包含头文件目录
include_directories(${PROJECT_SOURCE_DIR}/include)

# 查找源文件
file(GLOB SRC_FILES ${PROJECT_SOURCE_DIR}/src/*.cpp)

# 生成可执行文件
add_executable(armor_detection ${SRC_FILES})

# 链接 OpenCV 库
target_link_libraries(armor_detection ${OpenCV_LIBS})
