add_executable(holosoma_cpp_tests
  test_config.cpp
  test_input.cpp
  test_math.cpp
  test_python_parity.cpp)
target_link_libraries(holosoma_cpp_tests PRIVATE
  holosoma_cpp_core nlohmann_json::nlohmann_json ${HOLOSOMA_YAML_TARGET} GTest::gtest_main)
get_filename_component(HOLOSOMA_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
target_compile_definitions(holosoma_cpp_tests PRIVATE
  HOLOSOMA_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/golden"
  HOLOSOMA_TEST_PRESET_DIR="${HOLOSOMA_PRESET_DIR}"
  HOLOSOMA_TEST_REPO_ROOT="${HOLOSOMA_REPO_ROOT}")
set_target_properties(holosoma_cpp_tests PROPERTIES BUILD_RPATH "${ONNXRuntime_LIBRARY_DIR}")

include(GoogleTest)
gtest_discover_tests(holosoma_cpp_tests WORKING_DIRECTORY "${HOLOSOMA_REPO_ROOT}" DISCOVERY_TIMEOUT 60)

find_package(Python COMPONENTS Interpreter REQUIRED)
set(LIVE_FIXTURES "${CMAKE_CURRENT_BINARY_DIR}/live-fixtures")
add_custom_command(OUTPUT "${LIVE_FIXTURES}/stamp"
  COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/gen_live_stub_models.py" --output-dir "${LIVE_FIXTURES}"
  COMMAND ${CMAKE_COMMAND} -E touch "${LIVE_FIXTURES}/stamp"
  DEPENDS gen_live_stub_models.py)
add_custom_target(holosoma_live_fixtures DEPENDS "${LIVE_FIXTURES}/stamp")
add_executable(holosoma_live_tests test_live_policy.cpp)
add_dependencies(holosoma_live_tests holosoma_live_fixtures)
target_link_libraries(holosoma_live_tests PRIVATE holosoma_cpp_core ONNXRuntime::ONNXRuntime GTest::gtest_main)
target_compile_definitions(holosoma_live_tests PRIVATE HOLOSOMA_LIVE_FIXTURE_DIR="${LIVE_FIXTURES}")
gtest_discover_tests(holosoma_live_tests DISCOVERY_TIMEOUT 60)

add_executable(holosoma_backend_tests test_backend.cpp)
add_dependencies(holosoma_backend_tests holosoma_live_fixtures)
target_link_libraries(holosoma_backend_tests PRIVATE holosoma_cpp_core GTest::gtest_main)
target_compile_definitions(holosoma_backend_tests PRIVATE HOLOSOMA_LIVE_FIXTURE_DIR="${LIVE_FIXTURES}")
set_target_properties(holosoma_backend_tests PROPERTIES BUILD_RPATH "${ONNXRuntime_LIBRARY_DIR}")
gtest_discover_tests(holosoma_backend_tests DISCOVERY_TIMEOUT 60)
if(HOLOSOMA_TENSORRT_ENABLED)
  # NVIDIA_TF32_OVERRIDE is read at process start, so the shared-cache check needs separate processes.
  add_test(NAME TrtCache.EachTf32SettingBuildsItsOwnEngine
    COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/trt_cache_precision_check.py"
            "$<TARGET_FILE:holosoma_backend_tests>" "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties(TrtCache.EachTf32SettingBuildsItsOwnEngine PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
endif()
if(HOLOSOMA_EXECUTORCH_ENABLED)
  # Needs a Python with the executorch package, normally the one whose wheel provided the C++ package.
  set(EXECUTORCH_FIXTURES "${CMAKE_CURRENT_BINARY_DIR}/executorch-fixtures")
  set(_executorch_fixture_args --output-dir "${EXECUTORCH_FIXTURES}")
  if(HOLOSOMA_EXECUTORCH_TENSORRT)
    list(APPEND _executorch_fixture_args --tensorrt)
    target_compile_definitions(holosoma_backend_tests PRIVATE HOLOSOMA_EXECUTORCH_TENSORRT=1)
  endif()
  add_custom_command(OUTPUT "${EXECUTORCH_FIXTURES}/stamp"
    COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/gen_executorch_models.py" ${_executorch_fixture_args}
    COMMAND ${CMAKE_COMMAND} -E touch "${EXECUTORCH_FIXTURES}/stamp"
    DEPENDS gen_executorch_models.py)
  add_custom_target(holosoma_executorch_fixtures DEPENDS "${EXECUTORCH_FIXTURES}/stamp")
  add_dependencies(holosoma_backend_tests holosoma_executorch_fixtures)
  target_compile_definitions(holosoma_backend_tests PRIVATE HOLOSOMA_EXECUTORCH_FIXTURE_DIR="${EXECUTORCH_FIXTURES}")
endif()

add_executable(holosoma_api_tests test_api.cpp)
add_dependencies(holosoma_api_tests holosoma_live_fixtures)
target_link_libraries(holosoma_api_tests PRIVATE holosoma_cpp_core ${HOLOSOMA_YAML_TARGET} GTest::gtest_main)
target_compile_definitions(holosoma_api_tests PRIVATE
  HOLOSOMA_LIVE_FIXTURE_DIR="${LIVE_FIXTURES}"
  HOLOSOMA_TEST_PRESET_DIR="${HOLOSOMA_PRESET_DIR}")
gtest_discover_tests(holosoma_api_tests DISCOVERY_TIMEOUT 60)

# Holosoma tracker contracts: their stub models go next to the live fixtures they are compared with.
add_custom_command(OUTPUT "${LIVE_FIXTURES}/tracker-stamp"
  COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/gen_tracker_stub_models.py" --output-dir "${LIVE_FIXTURES}"
  COMMAND ${CMAKE_COMMAND} -E touch "${LIVE_FIXTURES}/tracker-stamp"
  DEPENDS gen_tracker_stub_models.py gen_live_stub_models.py)
add_custom_target(holosoma_tracker_fixtures DEPENDS "${LIVE_FIXTURES}/tracker-stamp")
add_executable(holosoma_tracker_tests test_tracker_policy.cpp)
add_dependencies(holosoma_tracker_tests holosoma_live_fixtures holosoma_tracker_fixtures)
target_link_libraries(holosoma_tracker_tests PRIVATE holosoma_cpp_core ${HOLOSOMA_YAML_TARGET} GTest::gtest_main)
target_compile_definitions(holosoma_tracker_tests PRIVATE
  HOLOSOMA_LIVE_FIXTURE_DIR="${LIVE_FIXTURES}"
  HOLOSOMA_TEST_PRESET_DIR="${HOLOSOMA_PRESET_DIR}")
gtest_discover_tests(holosoma_tracker_tests DISCOVERY_TIMEOUT 60)

set(CONTEXTUAL_FIXTURES "${CMAKE_CURRENT_BINARY_DIR}/contextual-fixtures")
add_custom_command(OUTPUT "${CONTEXTUAL_FIXTURES}/stamp"
  COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/gen_contextual_models.py" --output-dir "${CONTEXTUAL_FIXTURES}"
  COMMAND ${CMAKE_COMMAND} -E touch "${CONTEXTUAL_FIXTURES}/stamp"
  DEPENDS gen_contextual_models.py)
add_custom_target(holosoma_contextual_fixtures DEPENDS "${CONTEXTUAL_FIXTURES}/stamp")
add_executable(holosoma_contextual_tests test_contextual_api.cpp)
add_dependencies(holosoma_contextual_tests holosoma_contextual_fixtures)
target_link_libraries(holosoma_contextual_tests PRIVATE holosoma_cpp_core GTest::gtest_main nlohmann_json::nlohmann_json)
target_compile_definitions(holosoma_contextual_tests PRIVATE HOLOSOMA_CONTEXTUAL_FIXTURE_DIR="${CONTEXTUAL_FIXTURES}")
gtest_discover_tests(holosoma_contextual_tests DISCOVERY_TIMEOUT 60)

add_executable(holosoma_contextual_trace_tests test_contextual_primitive_trace.cpp)
add_dependencies(holosoma_contextual_trace_tests holosoma_contextual_fixtures)
target_link_libraries(holosoma_contextual_trace_tests PRIVATE holosoma_cpp_core GTest::gtest_main nlohmann_json::nlohmann_json)
target_compile_definitions(holosoma_contextual_trace_tests PRIVATE
  HOLOSOMA_CONTEXTUAL_FIXTURE_DIR="${CONTEXTUAL_FIXTURES}"
  HOLOSOMA_CONTEXTUAL_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/golden")
gtest_discover_tests(holosoma_contextual_trace_tests DISCOVERY_TIMEOUT 60)

set(VELOCITY_FIXTURES "${CMAKE_CURRENT_BINARY_DIR}/velocity-fixtures")
add_custom_command(OUTPUT "${VELOCITY_FIXTURES}/stamp"
  COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/gen_velocity_models.py" --output-dir "${VELOCITY_FIXTURES}"
  COMMAND ${CMAKE_COMMAND} -E touch "${VELOCITY_FIXTURES}/stamp"
  DEPENDS gen_velocity_models.py golden/velocity_export_metadata.json)
add_custom_target(holosoma_velocity_fixtures DEPENDS "${VELOCITY_FIXTURES}/stamp")
add_executable(holosoma_contextual_velocity_tests test_contextual_velocity.cpp)
add_dependencies(holosoma_contextual_velocity_tests holosoma_velocity_fixtures)
target_link_libraries(holosoma_contextual_velocity_tests PRIVATE holosoma_cpp_core GTest::gtest_main nlohmann_json::nlohmann_json)
target_compile_definitions(holosoma_contextual_velocity_tests PRIVATE
  HOLOSOMA_VELOCITY_FIXTURE_DIR="${VELOCITY_FIXTURES}"
  HOLOSOMA_CONTEXTUAL_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/golden")
gtest_discover_tests(holosoma_contextual_velocity_tests DISCOVERY_TIMEOUT 60)
