cmake_minimum_required(VERSION 3.16)
project(RL_Aim_REAL LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(UNIX AND NOT APPLE)
  # Emit DT_RPATH so isolated dependency prefixes (OpenCV/libgdal/OpenVINO)
  # remain resolvable transitively in offline dev/CI runs.
  add_link_options(-Wl,--disable-new-dtags)
endif()

option(ENABLE_HIK_CAMERA "Enable Hikrobot MVS SDK camera capture" OFF)
option(REAL_VISION_WERROR "Treat warnings as errors" OFF)
set(ONNXRUNTIME_ROOT "" CACHE PATH "Optional ONNXRuntime C++ SDK root (contains include/ and lib/)")
set(OPENVINO_ROOT "" CACHE PATH "Optional OpenVINO runtime root (contains runtime/cmake)")

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs calib3d videoio dnn highgui)
# When OpenCV comes from an isolated prefix (e.g. local tools/env/opencv_root),
# also expose its sibling runtime directory so indirect deps like libgdal are
# found without polluting system library paths.
set(_real_opencv_rpath_dirs "")
foreach(_real_ocv_lib IN LISTS OpenCV_LIBS)
  set(_real_ocv_loc "")
  if(TARGET "${_real_ocv_lib}")
    get_target_property(_real_ocv_loc "${_real_ocv_lib}" IMPORTED_LOCATION_RELEASE)
    if(NOT _real_ocv_loc)
      get_target_property(_real_ocv_loc "${_real_ocv_lib}" IMPORTED_LOCATION)
    endif()
  elseif(IS_ABSOLUTE "${_real_ocv_lib}")
    set(_real_ocv_loc "${_real_ocv_lib}")
  endif()
  if(_real_ocv_loc AND NOT _real_ocv_loc MATCHES "-NOTFOUND$")
    get_filename_component(_real_ocv_dir "${_real_ocv_loc}" DIRECTORY)
    get_filename_component(_real_ocv_parent "${_real_ocv_dir}" DIRECTORY)
    # Standard system dirs are already in ld.so's default search path. Putting
    # them in DT_RPATH ahead of /opt/MVS/lib would shadow MVS's unversioned
    # bundled libswscale.so/libavutil.so with incompatible system copies.
    foreach(_real_rpath_candidate "${_real_ocv_dir}" "${_real_ocv_parent}")
      if(NOT _real_rpath_candidate MATCHES "^/(usr/)?lib(/x86_64-linux-gnu)?$")
        list(APPEND _real_opencv_rpath_dirs "${_real_rpath_candidate}")
      endif()
    endforeach()
  endif()
endforeach()
list(REMOVE_DUPLICATES _real_opencv_rpath_dirs)
if(_real_opencv_rpath_dirs)
  string(REPLACE ";" ":" _real_opencv_rpath_str "${_real_opencv_rpath_dirs}")
  set(CMAKE_BUILD_RPATH "${_real_opencv_rpath_str}")
endif()
find_package(Eigen3 REQUIRED)
find_package(yaml-cpp REQUIRED)
if(OPENVINO_ROOT AND NOT OpenVINO_DIR)
  list(APPEND CMAKE_PREFIX_PATH "${OPENVINO_ROOT}/runtime/cmake")
endif()
find_package(OpenVINO QUIET)
find_package(Threads REQUIRED)

# Optional ONNXRuntime C++ SDK probe. When absent, real_policy builds with a
# clearly-erroring OnnxRuntimeBackend stub so offline module tests still run.
if(ONNXRUNTIME_ROOT)
  find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
    PATHS "${ONNXRUNTIME_ROOT}/include" "${ONNXRUNTIME_ROOT}"
    NO_DEFAULT_PATH)
  find_library(ONNXRUNTIME_LIBRARY NAMES onnxruntime
    PATHS "${ONNXRUNTIME_ROOT}/lib" "${ONNXRUNTIME_ROOT}/lib64" "${ONNXRUNTIME_ROOT}"
    NO_DEFAULT_PATH)
else()
  find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h)
  find_library(ONNXRUNTIME_LIBRARY NAMES onnxruntime)
endif()

if(ONNXRUNTIME_INCLUDE_DIR AND ONNXRUNTIME_LIBRARY)
  set(REAL_HAVE_ONNXRUNTIME TRUE)
  message(STATUS "real_policy: ONNXRuntime found - REAL_HAVE_ONNXRUNTIME enabled")
else()
  set(REAL_HAVE_ONNXRUNTIME FALSE)
  message(STATUS "real_policy: ONNXRuntime C++ SDK not found - OnnxRuntimeBackend compiled as stub")
endif()

# ------------------------------------------------------------------------------
# real_common: pure value types + YAML config loader
# Dependency red line C-02: only stdlib + Eigen3 + yaml-cpp (NO OpenCV/OpenVINO/MVS)
# ------------------------------------------------------------------------------
add_library(real_common STATIC
  src/common/calib_config.cpp
)
target_include_directories(real_common PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(real_common PUBLIC Eigen3::Eigen yaml-cpp)
target_compile_options(real_common PRIVATE -Wall -Wextra -Wpedantic)
if(REAL_VISION_WERROR)
  target_compile_options(real_common PRIVATE -Werror)
endif()

# ------------------------------------------------------------------------------
# real_vision: vision front-end (depends on real_common + OpenCV + optional OpenVINO/MVS)
# ------------------------------------------------------------------------------
set(REAL_VISION_SOURCES
  src/vision/camera_driver.cpp
  src/vision/classifier.cpp
  src/vision/traditional_detector.cpp
  src/vision/yolo_detector.cpp
  src/vision/armor_solver.cpp
  src/vision/target_selector.cpp
  src/vision/vision_pipeline.cpp
)

add_library(real_vision STATIC ${REAL_VISION_SOURCES})
target_include_directories(real_vision PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(real_vision PUBLIC real_common ${OpenCV_LIBS})
target_compile_options(real_vision PRIVATE -Wall -Wextra -Wpedantic)
if(REAL_VISION_WERROR)
  target_compile_options(real_vision PRIVATE -Werror)
endif()

if(OpenVINO_FOUND)
  if(TARGET openvino::runtime)
    target_compile_definitions(real_vision PUBLIC REAL_HAVE_OPENVINO)
    target_link_libraries(real_vision PUBLIC openvino::runtime)
    message(STATUS "real_vision: OpenVINO runtime found - YOLO backend enabled")
  else()
    message(STATUS "real_vision: OpenVINO package found but openvino::runtime target missing - YOLO backend stub")
  endif()
else()
  message(STATUS "real_vision: OpenVINO not found - YOLO backend compiled as stub")
endif()

if(ENABLE_HIK_CAMERA)
  find_path(MVCAMERA_INCLUDE_DIR MvCameraControl.h)
  find_library(MVCAMERA_LIBRARY MvCameraControl)
  if(NOT MVCAMERA_INCLUDE_DIR OR NOT MVCAMERA_LIBRARY)
    message(FATAL_ERROR "ENABLE_HIK_CAMERA=ON but Hikrobot MVS SDK (MvCameraControl.h / libMvCameraControl) not found")
  endif()
  target_compile_definitions(real_vision PRIVATE REAL_ENABLE_HIK_CAMERA)
  # MV_CC_Initialize 仅在较新的 MVS SDK (4.x) 中提供；2.1.x 头文件无此声明
  include(CheckCXXSymbolExists)
  set(CMAKE_REQUIRED_INCLUDES ${MVCAMERA_INCLUDE_DIR})
  check_cxx_symbol_exists(MV_CC_Initialize "MvCameraControl.h" REAL_MVS_HAS_INITIALIZE)
  unset(CMAKE_REQUIRED_INCLUDES)
  if(REAL_MVS_HAS_INITIALIZE)
    target_compile_definitions(real_vision PRIVATE REAL_MVS_HAS_INITIALIZE)
  endif()
  target_include_directories(real_vision PRIVATE ${MVCAMERA_INCLUDE_DIR})
  target_link_libraries(real_vision PRIVATE ${MVCAMERA_LIBRARY})
  # Keep MVS lib dir before any other RPATH entries so the SDK's dlopen'ed
  # helpers (libMediaProcess.so etc.) resolve their bundled FFmpeg libs.
  get_filename_component(MVCAMERA_LIB_DIR "${MVCAMERA_LIBRARY}" DIRECTORY)
  if(CMAKE_BUILD_RPATH)
    set(CMAKE_BUILD_RPATH "${MVCAMERA_LIB_DIR}:${CMAKE_BUILD_RPATH}")
  else()
    set(CMAKE_BUILD_RPATH "${MVCAMERA_LIB_DIR}")
  endif()
else()
  message(STATUS "real_vision: ENABLE_HIK_CAMERA=OFF - CameraDriver stub enabled")
endif()

# ------------------------------------------------------------------------------
# real_comms: MCU protocol, sensor calibration, POSIX serial transport, RX thread
# Dependency red line C-01: only real_common + Threads::Threads.
# ------------------------------------------------------------------------------
add_library(real_comms STATIC
  src/comms/protocol.cpp
  src/comms/sensor_calibrator.cpp
  src/comms/serial_transport.cpp
  src/comms/comms_manager.cpp
)
target_include_directories(real_comms PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(real_comms PUBLIC real_common Threads::Threads)
target_compile_options(real_comms PRIVATE -Wall -Wextra -Wpedantic)
if(REAL_VISION_WERROR)
  target_compile_options(real_comms PRIVATE -Werror)
endif()

# ------------------------------------------------------------------------------
# real_policy: 78-dim observation assembly + backend + runner
# Dependency red line: depends only on real_common (+ optional ONNXRuntime).
# ------------------------------------------------------------------------------
add_library(real_policy STATIC
  src/policy/obs_assembler.cpp
  src/policy/ort_backend.cpp
  src/policy/openvino_backend.cpp
  src/policy/policy_runner.cpp
)
target_include_directories(real_policy PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(real_policy PUBLIC real_common)
target_compile_options(real_policy PRIVATE -Wall -Wextra -Wpedantic)
if(REAL_VISION_WERROR)
  target_compile_options(real_policy PRIVATE -Werror)
endif()
if(REAL_HAVE_ONNXRUNTIME)
  target_compile_definitions(real_policy PUBLIC REAL_HAVE_ONNXRUNTIME)
  target_include_directories(real_policy PRIVATE ${ONNXRUNTIME_INCLUDE_DIR})
  target_link_libraries(real_policy PUBLIC ${ONNXRUNTIME_LIBRARY})
endif()

# ------------------------------------------------------------------------------
# real_control: action decode, safety limits, fire interlocks, degradation
# Dependency red line: depends only on real_common.
# ------------------------------------------------------------------------------
add_library(real_control STATIC
  src/control/safety_guard.cpp
)
target_include_directories(real_control PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(real_control PUBLIC real_common)
target_compile_options(real_control PRIVATE -Wall -Wextra -Wpedantic)
if(REAL_VISION_WERROR)
  target_compile_options(real_control PRIVATE -Werror)
endif()

# ------------------------------------------------------------------------------
# real_telemetry: asynchronous binary black-box logger
# Dependency red line: depends only on real_common + Threads.
# ------------------------------------------------------------------------------
add_library(real_telemetry STATIC
  src/telemetry/blackbox_logger.cpp
  src/telemetry/rerun_bridge.cpp
)
target_include_directories(real_telemetry PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(real_telemetry PUBLIC real_common PRIVATE Threads::Threads)
target_compile_options(real_telemetry PRIVATE -Wall -Wextra -Wpedantic)
if(REAL_VISION_WERROR)
  target_compile_options(real_telemetry PRIVATE -Werror)
endif()

# Unit tests (no Hikrobot hardware dependency)
add_executable(real_vision_tests tests/test_vision_module.cpp)
target_link_libraries(real_vision_tests PRIVATE real_vision)
target_compile_options(real_vision_tests PRIVATE -Wall -Wextra -Wpedantic)
if(REAL_VISION_WERROR)
  target_compile_options(real_vision_tests PRIVATE -Werror)
endif()

# Compile/link self-check: real_common must build without OpenCV headers/libs
add_executable(real_common_standalone_check tests/common_standalone_check.cpp)
target_link_libraries(real_common_standalone_check PRIVATE real_common)
target_compile_options(real_common_standalone_check PRIVATE -Wall -Wextra -Wpedantic)
if(REAL_VISION_WERROR)
  target_compile_options(real_common_standalone_check PRIVATE -Werror)
endif()

add_executable(real_policy_tests tests/test_policy_module.cpp)
target_link_libraries(real_policy_tests PRIVATE real_policy)
target_compile_options(real_policy_tests PRIVATE -Wall -Wextra -Wpedantic)
if(REAL_VISION_WERROR)
  target_compile_options(real_policy_tests PRIVATE -Werror)
endif()

add_executable(real_control_tests tests/test_control_module.cpp)
target_link_libraries(real_control_tests PRIVATE real_control)
target_compile_options(real_control_tests PRIVATE -Wall -Wextra -Wpedantic)
if(REAL_VISION_WERROR)
  target_compile_options(real_control_tests PRIVATE -Werror)
endif()

add_executable(real_telemetry_tests tests/test_telemetry_module.cpp)
target_link_libraries(real_telemetry_tests PRIVATE real_telemetry)
target_compile_options(real_telemetry_tests PRIVATE -Wall -Wextra -Wpedantic)
if(REAL_VISION_WERROR)
  target_compile_options(real_telemetry_tests PRIVATE -Werror)
endif()

add_executable(real_comms_tests tests/test_comms_module.cpp)
target_link_libraries(real_comms_tests PRIVATE real_comms)
target_compile_options(real_comms_tests PRIVATE -Wall -Wextra -Wpedantic)
if(REAL_VISION_WERROR)
  target_compile_options(real_comms_tests PRIVATE -Werror)
endif()

add_executable(real_app_integration_tests tests/test_app_integration.cpp)
target_link_libraries(real_app_integration_tests PRIVATE
  real_vision
  real_comms
  real_policy
  real_control
  real_telemetry
)
target_compile_options(real_app_integration_tests PRIVATE -Wall -Wextra -Wpedantic)
if(REAL_VISION_WERROR)
  target_compile_options(real_app_integration_tests PRIVATE -Werror)
endif()

# Thin 100 Hz orchestrator executable (the only target linking all 5 business libs).
add_executable(real_aim_app src/app/main.cpp)
target_link_libraries(real_aim_app PRIVATE
  real_vision
  real_comms
  real_policy
  real_control
  real_telemetry
)
target_compile_options(real_aim_app PRIVATE -Wall -Wextra -Wpedantic)
if(REAL_VISION_WERROR)
  target_compile_options(real_aim_app PRIVATE -Werror)
endif()

# ------------------------------------------------------------------------------
# Calibration & diagnostic CLI tools (TASK-005)
# Minimal per-tool link sets:
#   calib_preflight_check -> real_common
#   calib_camera           -> real_vision + OpenCV (+ calib_camera_quality)
#   calib_imu_encoders     -> real_comms
#   calib_handeye_verify   -> real_vision
#   blackbox_inspect       -> real_telemetry
#   calib_latency          -> real_telemetry
#   comms_test_tool        -> real_comms
#   calib_handeye          -> real_vision + real_comms + Eigen3 + OpenCV
# ------------------------------------------------------------------------------
add_executable(calib_preflight_check tools/calib/calib_preflight_check.cpp)
target_link_libraries(calib_preflight_check PRIVATE real_common)
target_compile_options(calib_preflight_check PRIVATE -Wall -Wextra -Wpedantic)
if(REAL_VISION_WERROR)
  target_compile_options(calib_preflight_check PRIVATE -Werror)
endif()

add_executable(calib_camera tools/calib/calib_camera.cpp tools/calib/calib_camera_quality.cpp)
target_link_libraries(calib_camera PRIVATE real_vision ${OpenCV_LIBS})
target_compile_options(calib_camera PRIVATE -Wall -Wextra -Wpedantic)
if(REAL_VISION_WERROR)
  target_compile_options(calib_camera PRIVATE -Werror)
endif()

add_executable(calib_imu_encoders tools/calib/calib_imu_encoders.cpp)
target_link_libraries(calib_imu_encoders PRIVATE real_comms)
target_compile_options(calib_imu_encoders PRIVATE -Wall -Wextra -Wpedantic)
if(REAL_VISION_WERROR)
  target_compile_options(calib_imu_encoders PRIVATE -Werror)
endif()

add_executable(calib_handeye_verify tools/calib/calib_handeye_verify.cpp)
target_link_libraries(calib_handeye_verify PRIVATE real_vision)
target_compile_options(calib_handeye_verify PRIVATE -Wall -Wextra -Wpedantic)
if(REAL_VISION_WERROR)
  target_compile_options(calib_handeye_verify PRIVATE -Werror)
endif()

add_executable(blackbox_inspect tools/viz/blackbox_inspect.cpp)
target_link_libraries(blackbox_inspect PRIVATE real_telemetry)
target_compile_options(blackbox_inspect PRIVATE -Wall -Wextra -Wpedantic)
if(REAL_VISION_WERROR)
  target_compile_options(blackbox_inspect PRIVATE -Werror)
endif()

add_executable(calib_latency tools/calib/calib_latency.cpp)
target_link_libraries(calib_latency PRIVATE real_telemetry)
target_compile_options(calib_latency PRIVATE -Wall -Wextra -Wpedantic)
if(REAL_VISION_WERROR)
  target_compile_options(calib_latency PRIVATE -Werror)
endif()

add_executable(comms_test_tool tools/comms/comms_test_tool.cpp)
target_link_libraries(comms_test_tool PRIVATE real_comms)
target_compile_options(comms_test_tool PRIVATE -Wall -Wextra -Wpedantic)
if(REAL_VISION_WERROR)
  target_compile_options(comms_test_tool PRIVATE -Werror)
endif()

add_executable(calib_handeye tools/calib/calib_handeye.cpp tools/calib/calib_handeye_solver.cpp)
target_link_libraries(calib_handeye PRIVATE
  real_vision
  real_comms
  Eigen3::Eigen
  ${OpenCV_LIBS}
)
target_compile_options(calib_handeye PRIVATE -Wall -Wextra -Wpedantic)
if(REAL_VISION_WERROR)
  target_compile_options(calib_handeye PRIVATE -Werror)
endif()

add_executable(sim_closedloop_bridge tools/sim_verify/sim_closedloop_bridge.cpp)
target_link_libraries(sim_closedloop_bridge PRIVATE
  real_common
  real_policy
  real_control
)
target_compile_options(sim_closedloop_bridge PRIVATE -Wall -Wextra -Wpedantic)
if(REAL_VISION_WERROR)
  target_compile_options(sim_closedloop_bridge PRIVATE -Werror)
endif()

add_executable(gimbal_sysid tools/sysid/gimbal_sysid.cpp)
target_link_libraries(gimbal_sysid PRIVATE real_comms real_common Threads::Threads)
target_compile_options(gimbal_sysid PRIVATE -Wall -Wextra -Wpedantic)
if(REAL_VISION_WERROR)
  target_compile_options(gimbal_sysid PRIVATE -Werror)
endif()

add_executable(real_tools_tests tests/test_tools_module.cpp tools/calib/calib_camera_quality.cpp tools/calib/calib_handeye_solver.cpp)
target_include_directories(real_tools_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
target_link_libraries(real_tools_tests PRIVATE real_common ${OpenCV_LIBS} real_telemetry)
target_compile_options(real_tools_tests PRIVATE -Wall -Wextra -Wpedantic)
if(REAL_VISION_WERROR)
  target_compile_options(real_tools_tests PRIVATE -Werror)
endif()
add_dependencies(real_tools_tests
  calib_preflight_check
  calib_camera
  calib_imu_encoders
  calib_handeye_verify
  blackbox_inspect
  calib_latency
  comms_test_tool
  calib_handeye
  sim_closedloop_bridge
  gimbal_sysid
)

enable_testing()
add_test(
  NAME vision_module
  COMMAND real_vision_tests ${CMAKE_CURRENT_SOURCE_DIR}/configs/robot_calib.yaml
)
set_tests_properties(vision_module PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
add_test(
  NAME common_standalone
  COMMAND real_common_standalone_check ${CMAKE_CURRENT_SOURCE_DIR}/configs/robot_calib.yaml
)
set_tests_properties(common_standalone PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
add_test(
  NAME policy_module
  COMMAND real_policy_tests ${CMAKE_CURRENT_SOURCE_DIR}/configs/robot_calib.yaml
)
set_tests_properties(policy_module PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
add_test(
  NAME control_module
  COMMAND real_control_tests ${CMAKE_CURRENT_SOURCE_DIR}/configs/robot_calib.yaml
)
set_tests_properties(control_module PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
add_test(
  NAME telemetry_module
  COMMAND real_telemetry_tests ${CMAKE_CURRENT_SOURCE_DIR}/configs/robot_calib.yaml
)
set_tests_properties(telemetry_module PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
add_test(
  NAME comms_module
  COMMAND real_comms_tests ${CMAKE_CURRENT_SOURCE_DIR}/configs/robot_calib.yaml
)
set_tests_properties(comms_module PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
add_test(
  NAME app_integration
  COMMAND real_app_integration_tests ${CMAKE_CURRENT_SOURCE_DIR}/configs/robot_calib.yaml
)
set_tests_properties(app_integration PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
add_test(
  NAME tools_module
  COMMAND real_tools_tests ${CMAKE_CURRENT_BINARY_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/configs/robot_calib.yaml
)
set_tests_properties(tools_module PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

# Offline visualization / debugging tool
add_executable(vision_debug_viewer tools/viz/vision_debug_viewer.cpp)
target_link_libraries(vision_debug_viewer PRIVATE real_vision)
target_compile_options(vision_debug_viewer PRIVATE -Wall -Wextra -Wpedantic)
if(REAL_VISION_WERROR)
  target_compile_options(vision_debug_viewer PRIVATE -Werror)
endif()
