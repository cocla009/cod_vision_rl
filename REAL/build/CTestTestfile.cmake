# CMake generated Testfile for 
# Source directory: /home/cocla009/workspace/RL_aim/REAL
# Build directory: /home/cocla009/workspace/RL_aim/REAL/build
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test(vision_module "/home/cocla009/workspace/RL_aim/REAL/build/real_vision_tests" "/home/cocla009/workspace/RL_aim/REAL/configs/robot_calib.yaml")
set_tests_properties(vision_module PROPERTIES  WORKING_DIRECTORY "/home/cocla009/workspace/RL_aim/REAL" _BACKTRACE_TRIPLES "/home/cocla009/workspace/RL_aim/REAL/CMakeLists.txt;377;add_test;/home/cocla009/workspace/RL_aim/REAL/CMakeLists.txt;0;")
add_test(common_standalone "/home/cocla009/workspace/RL_aim/REAL/build/real_common_standalone_check" "/home/cocla009/workspace/RL_aim/REAL/configs/robot_calib.yaml")
set_tests_properties(common_standalone PROPERTIES  WORKING_DIRECTORY "/home/cocla009/workspace/RL_aim/REAL" _BACKTRACE_TRIPLES "/home/cocla009/workspace/RL_aim/REAL/CMakeLists.txt;382;add_test;/home/cocla009/workspace/RL_aim/REAL/CMakeLists.txt;0;")
add_test(policy_module "/home/cocla009/workspace/RL_aim/REAL/build/real_policy_tests" "/home/cocla009/workspace/RL_aim/REAL/configs/robot_calib.yaml")
set_tests_properties(policy_module PROPERTIES  WORKING_DIRECTORY "/home/cocla009/workspace/RL_aim/REAL" _BACKTRACE_TRIPLES "/home/cocla009/workspace/RL_aim/REAL/CMakeLists.txt;387;add_test;/home/cocla009/workspace/RL_aim/REAL/CMakeLists.txt;0;")
add_test(control_module "/home/cocla009/workspace/RL_aim/REAL/build/real_control_tests" "/home/cocla009/workspace/RL_aim/REAL/configs/robot_calib.yaml")
set_tests_properties(control_module PROPERTIES  WORKING_DIRECTORY "/home/cocla009/workspace/RL_aim/REAL" _BACKTRACE_TRIPLES "/home/cocla009/workspace/RL_aim/REAL/CMakeLists.txt;392;add_test;/home/cocla009/workspace/RL_aim/REAL/CMakeLists.txt;0;")
add_test(telemetry_module "/home/cocla009/workspace/RL_aim/REAL/build/real_telemetry_tests" "/home/cocla009/workspace/RL_aim/REAL/configs/robot_calib.yaml")
set_tests_properties(telemetry_module PROPERTIES  WORKING_DIRECTORY "/home/cocla009/workspace/RL_aim/REAL" _BACKTRACE_TRIPLES "/home/cocla009/workspace/RL_aim/REAL/CMakeLists.txt;397;add_test;/home/cocla009/workspace/RL_aim/REAL/CMakeLists.txt;0;")
add_test(comms_module "/home/cocla009/workspace/RL_aim/REAL/build/real_comms_tests" "/home/cocla009/workspace/RL_aim/REAL/configs/robot_calib.yaml")
set_tests_properties(comms_module PROPERTIES  WORKING_DIRECTORY "/home/cocla009/workspace/RL_aim/REAL" _BACKTRACE_TRIPLES "/home/cocla009/workspace/RL_aim/REAL/CMakeLists.txt;402;add_test;/home/cocla009/workspace/RL_aim/REAL/CMakeLists.txt;0;")
add_test(app_integration "/home/cocla009/workspace/RL_aim/REAL/build/real_app_integration_tests" "/home/cocla009/workspace/RL_aim/REAL/configs/robot_calib.yaml")
set_tests_properties(app_integration PROPERTIES  WORKING_DIRECTORY "/home/cocla009/workspace/RL_aim/REAL" _BACKTRACE_TRIPLES "/home/cocla009/workspace/RL_aim/REAL/CMakeLists.txt;407;add_test;/home/cocla009/workspace/RL_aim/REAL/CMakeLists.txt;0;")
add_test(tools_module "/home/cocla009/workspace/RL_aim/REAL/build/real_tools_tests" "/home/cocla009/workspace/RL_aim/REAL/build" "/home/cocla009/workspace/RL_aim/REAL/configs/robot_calib.yaml")
set_tests_properties(tools_module PROPERTIES  WORKING_DIRECTORY "/home/cocla009/workspace/RL_aim/REAL" _BACKTRACE_TRIPLES "/home/cocla009/workspace/RL_aim/REAL/CMakeLists.txt;412;add_test;/home/cocla009/workspace/RL_aim/REAL/CMakeLists.txt;0;")
