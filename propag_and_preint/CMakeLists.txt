cmake_minimum_required(VERSION 3.5.0)
project(propag_and_preint VERSION 1.0.0 LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
if(CMAKE_BUILD_TYPE MATCHES Release)
  add_definitions(-DNDEBUG)
endif()

message(STATUS "Building ${PROJECT_NAME} with ${CMAKE_BUILD_TYPE}")

option(DO_TIMING "Time routines." ON)
if(NOT DO_TIMING)
  add_definitions(-DDEACTIVATE_TIMERS)
  message(STATUS "Deactivating timers.")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall")

# https://github.com/StableCoder/cmake-scripts.git
include(../cmake/sanitizers.cmake)
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/../cmake")

if(${CMAKE_HOST_SYSTEM_PROCESSOR} MATCHES "arm*")
  message(STATUS "ARM processor detected, will attempt to use NEON.")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mfpu=neon")
else()
  message(STATUS "Assuming SSE instructions available.")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mssse3")
endif()

list(APPEND ROS_DEPENDENT_PACKAGES
  rosbag
  roscpp
  sensor_msgs
  csfm_msgs
  image_transport
  cv_bridge
  dynamic_reconfigure
  geometry_msgs
  image_geometry
  tf
  vio_common)

if(($ENV{ROS_DISTRO} STREQUAL "melodic") OR ($ENV{ROS_DISTRO} STREQUAL "noetic"))
  LIST(APPEND ROS_DEPENDENT_PACKAGES
    pcl_conversions
    pcl_ros)
  add_definitions(-DHAVE_PCL)
elseif($ENV{ROS_DISTRO} STREQUAL "kinetic")
  message("Publishing with PCL point cloud is disabled with ROS kinetic because"
      " libpcl-dev on Ubuntu 16 depends on the system-wide Eigen \nwhich"
      " is incompatible with ceres solver 14.0.")
else()
  message("Unknown ROS distro: $ENV{ROS_DISTRO}.")
endif()

find_package(catkin
  COMPONENTS ${ROS_DEPENDENT_PACKAGES}
)

catkin_package(
    DEPENDS
    CATKIN_DEPENDS
    INCLUDE_DIRS
    LIBRARIES
)

# The configure step fails at catkin_package() if this directory
# doesn't exist yet. Create it at configure time!
file(MAKE_DIRECTORY ${CATKIN_DEVEL_PREFIX}/include)

find_package(Eigen3 REQUIRED)
include_directories(${EIGEN3_INCLUDE_DIR})

# require OpenCV
# find_package(OpenCV COMPONENTS core highgui imgproc features2d REQUIRED)
# include_directories(BEFORE ${OpenCV_INCLUDE_DIRS})

# require okvis
find_package(okvis 1.1 REQUIRED)
include_directories(${OKVIS_INCLUDE_DIRS})

# require brisk
find_package(brisk 2 REQUIRED)
include_directories(${BRISK_INCLUDE_DIRS})

# require OpenGV
find_package(opengv REQUIRED)

# Find OpenMP
if(APPLE)
    if(CMAKE_C_COMPILER_ID MATCHES "Clang")
        set(OpenMP_C "${CMAKE_C_COMPILER}")
        set(OpenMP_C_LIB_NAMES "/usr/local/opt/libomp/lib/libomp.dylib")
        set(OpenMP_libomp_LIBRARY ${OpenMP_C_LIB_NAMES})
        set(OpenMP_libgomp_LIBRARY ${OpenMP_C_LIB_NAMES})
        set(OpenMP_libiomp5_LIBRARY ${OpenMP_C_LIB_NAMES})
        set(OpenMP_LIBRARY ${OpenMP_C_LIB_NAMES})
    endif()
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
      set(OpenMP_CXX "${CMAKE_CXX_COMPILER}")
      set(OpenMP_CXX_LIB_NAMES "/usr/local/opt/libomp/lib/libomp.dylib")
      set(OpenMP_libomp_LIBRARY ${OpenMP_CXX_LIB_NAMES})
      set(OpenMP_libgomp_LIBRARY ${OpenMP_CXX_LIB_NAMES})
      set(OpenMP_libiomp5_LIBRARY ${OpenMP_CXX_LIB_NAMES})
      set(OpenMP_LIBRARY ${OpenMP_CXX_LIB_NAMES})
    endif()
    set(OpenMP_FOUND TRUE)
else()
    find_package(OpenMP REQUIRED)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${OpenMP_C_FLAGS}")
    set(CMAKE_CXX_FLAGS_EXTERNAL_PROJECTS "${CMAKE_CXX_FLAGS_EXTERNAL_PROJECTS} ${OpenMP_CXX_FLAGS}")
endif()

FIND_PACKAGE(SUITESPARSE)
include_directories(${SUITESPARSE_INCLUDE_DIRS})

find_package(Ceres REQUIRED)

find_package(Sophus)
include_directories(${Sophus_INCLUDE_DIRS})
find_package(GTest REQUIRED)
find_package(GTSAM)
if(GTSAM_FOUND)
  add_definitions(-DHAVE_GTSAM)
  include_directories(${GTSAM_INCLUDE_DIR})

  list(APPEND LINK_LIBRARIES
    gtsam
    gtsam_unstable)
  message(STATUS "Found GTSAM at ${GTSAM_INCLUDE_DIR}.")
else()
  message(WARNING "GTSAM not found")
endif()

include_directories(
  include
  ${catkin_INCLUDE_DIRS}
)

# https://github.com/Crascit/DownloadProject/blob/master/CMakeLists.txt
if(CMAKE_VERSION VERSION_LESS 3.2)
    set(UPDATE_DISCONNECTED_IF_AVAILABLE "")
else()
    set(UPDATE_DISCONNECTED_IF_AVAILABLE "UPDATE_DISCONNECTED 1")
endif()

# compile the ROS dependent stuff into a library
add_definitions(-fPIC -Wextra -Winit-self -Woverloaded-virtual
                -Wnon-virtual-dtor -Wsign-promo -Wno-long-long)

list(APPEND SOURCEFILES
    propag_by_preint.cpp
)

add_executable(${PROJECT_NAME}
  ${SOURCEFILES}
)

list(APPEND LINK_LIBRARIES
    ${catkin_LIBRARIES}
    ${OKVIS_LIBRARIES}
    ${BRISK_LIBRARIES}
    ${CERES_LIBRARIES}
    ${SUITESPARSE_LIBRARIES}
    ${OpenMP_LIBRARY}
    pthread
    GTest::gtest
)

target_link_libraries(${PROJECT_NAME}  
  ${LINK_LIBRARIES}
)
