# Third-party dependencies of holosoma_cpp.
#
# Each dependency is taken from the system (find_package) when available and
# otherwise downloaded at a pinned version with a checked SHA-256, unless
# HOLOSOMA_FETCH_DEPENDENCIES is OFF.

include(FetchContent)

if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW)
endif()
if(POLICY CMP0144)
  cmake_policy(SET CMP0144 NEW)  # honor ONNXRUNTIME_ROOT
endif()
# Some pinned dependencies declare cmake_minimum_required(VERSION < 3.5), which CMake 4 rejects.
if(NOT DEFINED CMAKE_POLICY_VERSION_MINIMUM)
  set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
endif()

find_package(Threads REQUIRED)

function(_holosoma_require_fetch name)
  if(NOT HOLOSOMA_FETCH_DEPENDENCIES)
    message(FATAL_ERROR "${name} not found and HOLOSOMA_FETCH_DEPENDENCIES=OFF; install it or point CMake at it.")
  endif()
  message(STATUS "holosoma: downloading ${name}")
endfunction()

find_package(Eigen3 3.3 QUIET NO_MODULE)
if(NOT Eigen3_FOUND)
  _holosoma_require_fetch(Eigen3)
  set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
  set(EIGEN_BUILD_DOC OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(eigen
    URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
    URL_HASH SHA256=8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72)
  FetchContent_MakeAvailable(eigen)
endif()

# --- yaml-cpp ----------------------------------------------------------------
find_package(yaml-cpp 0.6 CONFIG QUIET)
if(NOT yaml-cpp_FOUND)
  _holosoma_require_fetch(yaml-cpp)
  set(YAML_CPP_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(YAML_CPP_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
  set(YAML_CPP_BUILD_CONTRIB OFF CACHE BOOL "" FORCE)
  set(YAML_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(yaml-cpp
    URL https://github.com/jbeder/yaml-cpp/archive/refs/tags/0.8.0.tar.gz
    URL_HASH SHA256=fbe74bbdcee21d656715688706da3c8becfd946d92cd44705cc6098bb23b3a16)
  FetchContent_MakeAvailable(yaml-cpp)
endif()
if(TARGET yaml-cpp::yaml-cpp)
  set(HOLOSOMA_YAML_TARGET yaml-cpp::yaml-cpp)
else()
  set(HOLOSOMA_YAML_TARGET yaml-cpp)
endif()

# --- nlohmann_json -------------------------------------------------------------
find_package(nlohmann_json 3.2 CONFIG QUIET)
if(NOT nlohmann_json_FOUND)
  _holosoma_require_fetch(nlohmann_json)
  FetchContent_Declare(nlohmann_json
    URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
    URL_HASH SHA256=d6c65aca6b1ed68e7a182f4757257b107ae403032760ed6ef121c9d55e81757d)
  FetchContent_MakeAvailable(nlohmann_json)
endif()

# --- tinyxml2 ------------------------------------------------------------------
find_package(tinyxml2 CONFIG QUIET)
if(NOT tinyxml2_FOUND)
  _holosoma_require_fetch(tinyxml2)
  set(tinyxml2_BUILD_TESTING OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(tinyxml2
    URL https://github.com/leethomason/tinyxml2/archive/refs/tags/10.0.0.tar.gz
    URL_HASH SHA256=3bdf15128ba16686e69bce256cc468e76c7b94ff2c7f391cc5ec09e40bff3839)
  FetchContent_MakeAvailable(tinyxml2)
endif()
if(TARGET tinyxml2::tinyxml2)
  set(HOLOSOMA_TINYXML2_TARGET tinyxml2::tinyxml2)
else()
  set(HOLOSOMA_TINYXML2_TARGET tinyxml2)
endif()

# --- ONNX Runtime --------------------------------------------------------------
# GitHub's release assets have returned 404 since 2026-11-17; CI sets
# ONNXRUNTIME_ROOT from scripts/fetch_onnxruntime.sh, which pins the same version.
set(HOLOSOMA_ONNXRUNTIME_VERSION "1.30.0" CACHE STRING "ONNX Runtime release downloaded when none is found")
find_package(ONNXRuntime QUIET)
if(NOT ONNXRuntime_FOUND)
  _holosoma_require_fetch("ONNX Runtime ${HOLOSOMA_ONNXRUNTIME_VERSION}")
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    set(_ort_platform linux-x64)
    set(_ort_nuget_runtime linux-x64)
  elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
    set(_ort_platform linux-aarch64)
    set(_ort_nuget_runtime linux-arm64)
  elseif(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$")
    set(_ort_platform osx-arm64)
    set(_ort_nuget_runtime osx-arm64)
  else()
    message(FATAL_ERROR "No prebuilt ONNX Runtime for ${CMAKE_SYSTEM_NAME}/${CMAKE_SYSTEM_PROCESSOR}; set ONNXRUNTIME_ROOT.")
  endif()
  if(HOLOSOMA_ONNXRUNTIME_VERSION STREQUAL "1.30.0")
    # This release publishes the native SDK through NuGet rather than GitHub tarballs.
    FetchContent_Declare(onnxruntime_prebuilt
      URL https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/1.30.0/microsoft.ml.onnxruntime.1.30.0.nupkg
      DOWNLOAD_NAME onnxruntime-1.30.0.zip
      URL_HASH SHA256=30df119bd9164eaa187666d93147448fdd4a9a1a3caf83f1505daf7af2d1c5d2)
  else()
    FetchContent_Declare(onnxruntime_prebuilt
      URL https://github.com/microsoft/onnxruntime/releases/download/v${HOLOSOMA_ONNXRUNTIME_VERSION}/onnxruntime-${_ort_platform}-${HOLOSOMA_ONNXRUNTIME_VERSION}.tgz)
  endif()
  # The native SDK has no CMakeLists.txt, so this only downloads and unpacks it.
  FetchContent_MakeAvailable(onnxruntime_prebuilt)
  if(HOLOSOMA_ONNXRUNTIME_VERSION STREQUAL "1.30.0")
    # NuGet omits the filename recorded in the library's ABI identity.
    set(_ort_native_dir "${onnxruntime_prebuilt_SOURCE_DIR}/runtimes/${_ort_nuget_runtime}/native")
    if(APPLE)
      file(CREATE_LINK libonnxruntime.dylib "${_ort_native_dir}/libonnxruntime.1.dylib" SYMBOLIC)
    else()
      file(CREATE_LINK libonnxruntime.so "${_ort_native_dir}/libonnxruntime.so.1" SYMBOLIC)
    endif()
  endif()
  set(ONNXRUNTIME_ROOT "${onnxruntime_prebuilt_SOURCE_DIR}" CACHE PATH "ONNX Runtime root" FORCE)
  find_package(ONNXRuntime REQUIRED)
endif()

# --- Unitree SDK2 (robot / simulator bridge transport) -------------------------
set(HOLOSOMA_UNITREE_SDK2_ENABLED OFF)
if(NOT HOLOSOMA_BUILD_RUNNER)
  set(_want_unitree OFF)
elseif(HOLOSOMA_WITH_UNITREE_SDK STREQUAL "AUTO")
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|aarch64|arm64)$")
    set(_want_unitree ON)
  else()
    set(_want_unitree OFF)
    message(STATUS "holosoma: Unitree SDK2 needs Linux x86_64/aarch64; building without the robot interface")
  endif()
else()
  set(_want_unitree ${HOLOSOMA_WITH_UNITREE_SDK})
endif()

if(_want_unitree)
  find_package(unitree_sdk2 CONFIG QUIET PATHS /opt/unitree_robotics)
  if(NOT TARGET unitree_sdk2)
    _holosoma_require_fetch("Unitree SDK2")
    set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(BUILD_PYTHON_BINDING OFF CACHE BOOL "" FORCE)
    # amazon-far/unitree_sdk2 is the source of the far-unitree-sdk binding used by the Python runtime.
    FetchContent_Declare(unitree_sdk2
      URL https://github.com/amazon-far/unitree_sdk2/archive/9cf396bda17485febbacb2fadec27c52e0aff391.tar.gz
      URL_HASH SHA256=ecb231cce66e532ec1bb63e3a94427483421bce4cd9c1a47545f7753995e3c39)
    FetchContent_MakeAvailable(unitree_sdk2)
  endif()
  set(HOLOSOMA_UNITREE_SDK2_ENABLED ON)
endif()

# --- TensorRT (optional inference backend) -------------------------------------
# Never fetched: TensorRT ships with the device's CUDA stack and is not redistributable.
if(HOLOSOMA_WITH_TENSORRT STREQUAL "AUTO")
  find_package(TensorRT QUIET)
elseif(HOLOSOMA_WITH_TENSORRT)
  find_package(TensorRT REQUIRED)
endif()
if(TensorRT_FOUND)
  set(HOLOSOMA_TENSORRT_ENABLED ON)
  message(STATUS "holosoma: TensorRT ${TensorRT_VERSION} backend enabled")
endif()

# --- ExecuTorch (optional inference backend) -----------------------------------
# Never fetched: the C++ package ships inside the executorch pip wheel. Point CMAKE_PREFIX_PATH at
# the installed executorch package (and at torch_tensorrt_executorch_runtime for its TensorRT
# delegate).
if(HOLOSOMA_WITH_EXECUTORCH STREQUAL "AUTO")
  find_package(executorch QUIET)
elseif(HOLOSOMA_WITH_EXECUTORCH)
  find_package(executorch REQUIRED)
  if(NOT TARGET executorch::runtime OR NOT TARGET executorch::threadpool)
    message(FATAL_ERROR "ExecuTorch was found without the executorch::runtime or executorch::threadpool target; "
                        "the backend needs the pip wheel's CMake package and CMake 3.28+")
  endif()
endif()
if(HOLOSOMA_WITH_EXECUTORCH AND TARGET executorch::runtime AND TARGET executorch::threadpool)
  set(HOLOSOMA_EXECUTORCH_ENABLED ON)
  # Delegates register themselves when their library loads, so link the ones export_policy_as_pte
  # targets. Not the TensorRT delegate next to the TensorRT backend: 2 TensorRT libraries in one
  # process clash, and with the same soname each side runs on the other's TensorRT version.
  set(HOLOSOMA_EXECUTORCH_TARGETS executorch::runtime executorch::threadpool)
  foreach(_component kernels_optimized backend_xnnpack backend_cuda)
    if(TARGET executorch::${_component})
      list(APPEND HOLOSOMA_EXECUTORCH_TARGETS executorch::${_component})
    endif()
  endforeach()
  if(HOLOSOMA_TENSORRT_ENABLED)
    message(STATUS "holosoma: ExecuTorch's TensorRT delegate is not linked because the TensorRT backend is enabled; "
                   "configure with -DHOLOSOMA_WITH_TENSORRT=OFF to run TensorRT .pte programs")
  else()
    find_package(executorch_backend_tensorrt QUIET)
    if(TARGET executorch::backend_tensorrt)
      list(APPEND HOLOSOMA_EXECUTORCH_TARGETS executorch::backend_tensorrt)
      set(HOLOSOMA_EXECUTORCH_TENSORRT ON)
    endif()
  endif()
  message(STATUS "holosoma: ExecuTorch ${executorch_VERSION} backend enabled (${HOLOSOMA_EXECUTORCH_TARGETS})")
elseif(executorch_FOUND)
  message(STATUS "holosoma: ExecuTorch found without the targets the backend needs (pip wheel, CMake 3.28+); disabled")
endif()

# --- GoogleTest ----------------------------------------------------------------
if(HOLOSOMA_BUILD_TESTS)
  find_package(GTest 1.10 CONFIG QUIET)
  if(NOT GTest_FOUND)
    _holosoma_require_fetch(GoogleTest)
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(googletest
      URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
      URL_HASH SHA256=7b42b4d6ed48810c5362c265a17faebe90dc2373c885e5216439d37927f02926)
    FetchContent_MakeAvailable(googletest)
  endif()
endif()
