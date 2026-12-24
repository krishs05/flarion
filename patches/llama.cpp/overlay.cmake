# Builds llama.cpp with our copy of ggml-cpu/amx/mmq.cpp. .cargo/config.toml
# passes this file as CMAKE_PROJECT_INCLUDE, so CMake reads it at every
# project() call. The sources in the cargo registry are never changed.
# How to renew it for a new llama.cpp: README.md, "Building".

if(NOT PROJECT_NAME STREQUAL "ggml")
  return()
endif()

# llama-cpp-sys-2's build script links the shared libraries into the directory
# three levels above its OUT_DIR and into deps/ and examples/ in there. Since
# Rust 1.100 cargo creates no deps/, which makes the script fail. It also fails
# on its own links when it runs again, because they dangle (libllama.so points
# to a libllama.so.0 that is not there). This is part of the install step,
# because the script configures CMake only once but installs on every run.
if(BUILD_SHARED_LIBS)
  get_filename_component(link_dir "${CMAKE_BINARY_DIR}/../../../.." ABSOLUTE)
  install(CODE "set(link_dir \"${link_dir}\")")
  install(CODE [[
    file(MAKE_DIRECTORY "${link_dir}/deps")
    file(GLOB links "${link_dir}/lib*" "${link_dir}/deps/lib*" "${link_dir}/examples/lib*")
    foreach(link IN LISTS links)
      if(IS_SYMLINK "${link}" AND NOT EXISTS "${link}")
        file(REMOVE "${link}")
      endif()
    endforeach()
  ]])
endif()

if(CMAKE_VERSION VERSION_LESS 3.19)
  message(WARNING "flarion: CMake ${CMAKE_VERSION} is older than 3.19, building llama.cpp without the AMX patch")
  return()
endif()

set(FLARION_OVERLAY_DIR "${CMAKE_CURRENT_LIST_DIR}")
# SHA256 of the original file that amx-mmq.patch applies to.
set(FLARION_MMQ_SHA256 "0f95c80e0300eca3b3a3df07272042fee708425e19cd5f2c4cba7b253b26d226")

function(flarion_swap_mmq)
  set(src_dir "${CMAKE_CURRENT_SOURCE_DIR}/src")
  get_property(targets DIRECTORY "${src_dir}" PROPERTY BUILDSYSTEM_TARGETS)
  set(count 0)
  foreach(target IN LISTS targets)
    if(NOT target MATCHES "^ggml-cpu")
      continue()
    endif()
    get_target_property(sources ${target} SOURCES)
    if(NOT sources MATCHES "ggml-cpu/amx/mmq\\.cpp")
      continue() # feature detection helpers
    endif()

    get_target_property(dir ${target} SOURCE_DIR)
    file(SHA256 "${dir}/ggml-cpu/amx/mmq.cpp" hash)
    if(NOT hash STREQUAL FLARION_MMQ_SHA256)
      message(FATAL_ERROR "llama.cpp changed, renew patches/llama.cpp (see README)")
    endif()

    string(REGEX REPLACE "[^;]*ggml-cpu/amx/mmq\\.cpp" "${FLARION_OVERLAY_DIR}/mmq.cpp" sources "${sources}")
    set_target_properties(${target} PROPERTIES SOURCES "${sources}")
    # Our copy lies elsewhere, so its #include "amx.h" needs the original place.
    target_include_directories(${target} PRIVATE "${dir}/ggml-cpu/amx" "${dir}/ggml-cpu")
    math(EXPR count "${count} + 1")
  endforeach()

  # The variable is local to ggml/src.
  get_directory_property(arch DIRECTORY "${src_dir}" DEFINITION GGML_SYSTEM_ARCH)
  if(count EQUAL 0 AND GGML_CPU_ALL_VARIANTS AND arch STREQUAL "x86")
    message(FATAL_ERROR "llama.cpp changed, renew patches/llama.cpp (see README): no CPU backend uses amx/mmq.cpp")
  endif()
  message(STATUS "flarion: patched AMX kernels in ${count} targets")
endfunction()

# The targets exist only once all of ggml's CMakeLists.txt has been read.
cmake_language(DEFER CALL flarion_swap_mmq)
