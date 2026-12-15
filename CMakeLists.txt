# CMakeLists.txt  gzstd (hybrid CPU+GPU Zstd) with robust Zstd fallback & RPATH hardening

cmake_minimum_required(VERSION 3.18)
project(gzstd LANGUAGES CXX)

# ---------------- Options ----------------
option(USE_NVCOMP "Enable nvCOMP (CUDA) GPU backend if found" ON)
option(BUILD_STATIC "Link libraries statically for portable binaries" OFF)

# ---------------- Language / warnings ----------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if(MSVC)
  add_compile_options(/W3)
else()
  add_compile_options(-Wall -Wextra -Wno-unused-parameter -Wno-deprecated-declarations)
endif()

# Threads (for std::thread and -pthread on Unix)
find_package(Threads REQUIRED)

# =====================================================
#                      Zstd
# Try, in order:
#   0) -DGZSTD_ZSTD_EXPLICIT=ON with -DZSTD_INCLUDE_DIR and -DZSTD_LIBRARY:
#      use that pair as given.  The opt-in is needed because older build trees
#      can retain both variables from a previous find, even when they are stale;
#      those trees must keep the old FindZSTD/pkg-config priority.
#   1) CMake's FindZSTD (target ZSTD::ZSTD)
#   2) Legacy pkg-config 'zstd', preserving existing configurations
#   3) Manual search of common prefixes (e.g., $CONDA_PREFIX)
#   4) pkg-config 'libzstd' (the name zstd installs)
#
# When BUILD_STATIC is ON, prefer libzstd.a over libzstd.so.  A STATIC libzstd
# must be built multithreaded (zstd's `make libzstd.a-mt`): zstd's Makefile
# builds the static library single-threaded by default, and distributions ship
# it that way -- Ubuntu's libzstd.a is one -- which leaves --sliding-window
# running on one thread.  gzstd --version reports which one was linked.
# =====================================================

# Helper: preferred library name list based on BUILD_STATIC
if(BUILD_STATIC)
  set(_ZSTD_LIB_NAMES zstd_static zstd)      # prefer static archive
  set(_ZSTD_LIB_SUFFIXES lib lib64)
else()
  set(_ZSTD_LIB_NAMES zstd)
  set(_ZSTD_LIB_SUFFIXES lib lib64)
endif()

# 0) Explicit pair.  Cache entries alone do not prove user intent: a previous
# configure may have populated them via find_path/find_library.  Without the
# opt-in, leave the v0.17.92 discovery order intact for existing build trees.
option(GZSTD_ZSTD_EXPLICIT "Use ZSTD_INCLUDE_DIR and ZSTD_LIBRARY before package discovery" OFF)
if(GZSTD_ZSTD_EXPLICIT)
  if(NOT ZSTD_INCLUDE_DIR OR NOT ZSTD_LIBRARY)
    message(FATAL_ERROR "GZSTD_ZSTD_EXPLICIT requires both ZSTD_INCLUDE_DIR and ZSTD_LIBRARY")
  endif()
  add_library(ZSTD::ZSTD INTERFACE IMPORTED)
  target_include_directories(ZSTD::ZSTD INTERFACE ${ZSTD_INCLUDE_DIR})
  target_link_libraries(ZSTD::ZSTD INTERFACE ${ZSTD_LIBRARY})
  message(STATUS "Zstd (explicit): ${ZSTD_LIBRARY}")
endif()

# 1) Built-in finder (provides target ZSTD::ZSTD)
if(NOT TARGET ZSTD::ZSTD)
  find_package(ZSTD QUIET)
endif()

# 2) Preserve the old 'zstd' lookup's priority.  Upstream installs libzstd.pc,
# but an existing custom zstd.pc can work, and must still beat the manual search.
if(NOT TARGET ZSTD::ZSTD AND NOT ZSTD_FOUND)
  find_package(PkgConfig QUIET)
  if(PKG_CONFIG_FOUND)
    pkg_check_modules(ZSTD_PKG QUIET IMPORTED_TARGET zstd)
    if(ZSTD_PKG_FOUND)
      add_library(ZSTD::ZSTD INTERFACE IMPORTED)
      target_include_directories(ZSTD::ZSTD INTERFACE ${ZSTD_PKG_INCLUDE_DIRS})
      if(BUILD_STATIC)
        target_link_libraries(ZSTD::ZSTD INTERFACE ${ZSTD_PKG_STATIC_LIBRARIES})
      else()
        target_link_libraries(ZSTD::ZSTD INTERFACE ${ZSTD_PKG_LINK_LIBRARIES})
      endif()
      message(STATUS "Zstd found via pkg-config (zstd): ${ZSTD_PKG_LINK_LIBRARIES}")
    endif()
  endif()
endif()

# 3) Manual search (works without any .pc file)
# Hints: user-supplied variables, then environment prefixes.
if(NOT TARGET ZSTD::ZSTD)
  # Allow explicit overrides:
  #   -DZSTD_INCLUDE_DIR=/path/include  -DZSTD_LIBRARY=/path/lib/libzstd.so
  if(NOT ZSTD_INCLUDE_DIR)
    find_path(ZSTD_INCLUDE_DIR zstd.h
              HINTS ${ZSTD_ROOT} ${ZSTD_PREFIX}
                    ENV CONDA_PREFIX ENV ZSTD_ROOT ENV ZSTD_PREFIX
              PATH_SUFFIXES include)
  endif()

  if(NOT ZSTD_LIBRARY)
    # When BUILD_STATIC is ON, force find_library to prefer .a over .so so
    # we pick up libzstd.a instead of libzstd.so.  Without this, .so wins and
    # the binary ends up dynamically linked to libzstd.  (Ubuntu's libzstd.a is
    # single-threaded; the release build compiles its own, see above.)
    if(BUILD_STATIC)
      set(_zstd_orig_suffixes "${CMAKE_FIND_LIBRARY_SUFFIXES}")
      set(CMAKE_FIND_LIBRARY_SUFFIXES ".a")
    endif()
    find_library(ZSTD_LIBRARY NAMES ${_ZSTD_LIB_NAMES}
                 HINTS ${ZSTD_ROOT} ${ZSTD_PREFIX}
                       ENV CONDA_PREFIX ENV ZSTD_ROOT ENV ZSTD_PREFIX
                 PATH_SUFFIXES ${_ZSTD_LIB_SUFFIXES})
    if(BUILD_STATIC)
      set(CMAKE_FIND_LIBRARY_SUFFIXES "${_zstd_orig_suffixes}")
    endif()
  endif()

  if(ZSTD_INCLUDE_DIR AND ZSTD_LIBRARY)
    add_library(ZSTD::ZSTD INTERFACE IMPORTED)
    target_include_directories(ZSTD::ZSTD INTERFACE ${ZSTD_INCLUDE_DIR})
    target_link_libraries(ZSTD::ZSTD INTERFACE ${ZSTD_LIBRARY})
    message(STATUS "Zstd found (manual): ${ZSTD_LIBRARY}")
  endif()
endif()

# 4) Upstream's libzstd.pc, last: adding it before the manual search would
# choose a system libzstd over the env named by $CONDA_PREFIX.  The legacy
# 'zstd' spelling was already tried at its original priority above.  Shared
# builds only: pkg-config's --static gives library NAMES, which lose the .pc's
# prefix and can resolve to a .so, so a static build still needs a libzstd.a
# the manual search can find, or the explicit pair (as before this fallback).
if(NOT TARGET ZSTD::ZSTD AND NOT BUILD_STATIC)
  find_package(PkgConfig QUIET)
  if(PKG_CONFIG_FOUND)
    # A separate prefix also keeps the legacy lookup's cached library paths
    # from leaking into this newly supported module on a reused build tree.
    pkg_search_module(ZSTD_UPSTREAM_PKG QUIET IMPORTED_TARGET libzstd)
    if(ZSTD_UPSTREAM_PKG_FOUND)
      add_library(ZSTD::ZSTD INTERFACE IMPORTED)
      target_include_directories(ZSTD::ZSTD INTERFACE ${ZSTD_UPSTREAM_PKG_INCLUDE_DIRS})
      target_compile_options(ZSTD::ZSTD INTERFACE ${ZSTD_UPSTREAM_PKG_CFLAGS_OTHER})
      target_link_libraries(ZSTD::ZSTD INTERFACE ${ZSTD_UPSTREAM_PKG_LINK_LIBRARIES})
      target_link_directories(ZSTD::ZSTD INTERFACE ${ZSTD_UPSTREAM_PKG_LIBRARY_DIRS})
      target_link_options(ZSTD::ZSTD INTERFACE ${ZSTD_UPSTREAM_PKG_LDFLAGS_OTHER})
      message(STATUS "Zstd found via pkg-config (${ZSTD_UPSTREAM_PKG_MODULE_NAME}): ${ZSTD_UPSTREAM_PKG_LINK_LIBRARIES}")
    endif()
  endif()
endif()

# Hard fail if we still don't have Zstd
if(NOT TARGET ZSTD::ZSTD)
  message(FATAL_ERROR
    "Zstd not found. Install headers+libs (e.g., conda-forge:zstd or libzstd-dev) "
    "or pass -DZSTD_INCLUDE_DIR & -DZSTD_LIBRARY.")
endif()

# =====================================================
#                nvCOMP + CUDA (optional)
# When BUILD_STATIC is ON, prefer static nvCOMP and
# static CUDA runtime (cudart_static).
# =====================================================
set(HAVE_NVCOMP FALSE)
if(USE_NVCOMP)
  # CUDA runtime
  find_package(CUDAToolkit QUIET)
  if(CUDAToolkit_FOUND)
    # Hints: NVCOMP_ROOT or CONDA_PREFIX
    # NVCOMP_ROOT can be passed as either a CMake cache variable
    # (-DNVCOMP_ROOT=/path) or an environment variable.  CONDA_PREFIX is
    # checked from the environment as a fallback for conda-installed nvCOMP.
    find_path(NVCOMP_INCLUDE_DIR
      NAMES nvcomp/zstd.h
      HINTS ${NVCOMP_ROOT} $ENV{NVCOMP_ROOT} $ENV{CONDA_PREFIX}
      PATH_SUFFIXES include)

    if(BUILD_STATIC)
      # Prefer libnvcomp_static.a; fall back to shared if user only has
      # conda-forge's package (which is shared-only).  NVIDIA's official
      # tarball at https://developer.download.nvidia.com/compute/nvcomp/redist/
      # ships libnvcomp_static.a.  See BUILD.md for the recipe.
      find_library(NVCOMP_LIBRARY
        NAMES nvcomp_static nvcomp
        HINTS ${NVCOMP_ROOT} $ENV{NVCOMP_ROOT} $ENV{CONDA_PREFIX}
        PATH_SUFFIXES lib lib64)
    else()
      find_library(NVCOMP_LIBRARY
        NAMES nvcomp
        HINTS ${NVCOMP_ROOT} $ENV{NVCOMP_ROOT} $ENV{CONDA_PREFIX}
        PATH_SUFFIXES lib lib64)
    endif()

    if(NVCOMP_INCLUDE_DIR AND NVCOMP_LIBRARY)
      set(HAVE_NVCOMP TRUE)
      message(STATUS "nvCOMP found: ${NVCOMP_LIBRARY}")
      # Warn when BUILD_STATIC requested but only shared nvCOMP was found
      if(BUILD_STATIC AND NVCOMP_LIBRARY MATCHES "\\.(so|dylib)")
        set(NVCOMP_IS_SHARED TRUE)
        message(WARNING
          "BUILD_STATIC is ON but only shared nvCOMP was found (${NVCOMP_LIBRARY}). "
          "The binary will still depend on libnvcomp.so at runtime. "
          "Run 'make install' or 'cmake --install' to bundle the .so next to the binary.")
      endif()
    else()
      message(STATUS "nvCOMP not found; building CPU-only (set NVCOMP_ROOT or CONDA_PREFIX if available)")
    endif()
  else()
    message(STATUS "CUDAToolkit not found; building CPU-only")
  endif()
endif()

# Enable the CUDA compiler only for the GPU build — its own kernels (gpuverify.cu,
# the --verify byte compare and checksums; gzenc.cu, the GPU zstd encoder) are
# compiled by nvcc.  The CPU-only build stays LANGUAGES CXX (no nvcc required).
if(HAVE_NVCOMP)
  # Record whether the user pinned architectures explicitly
  # (-DCMAKE_CUDA_ARCHITECTURES=...).  This MUST be checked BEFORE
  # enable_language(CUDA): that call seeds a cached compiler default, after which
  # the variable always looks "defined" and we could no longer tell a user
  # override from CMake's fallback.  The architecture list itself is applied to
  # the gzstd target further down — once enable_language has told us the nvcc
  # version, which gates the newest -real arches.
  #
  # "Defined" alone was only right on the FIRST configure.  The seed is cached,
  # so every later configure of the same build directory -- including the one
  # CMake runs by itself after any CMakeLists.txt edit -- saw it as a user
  # override and compiled the kernels for the seed alone (sm_52).  So remember
  # the seed, and treat the variable as the user's only when it differs from it.
  if(DEFINED CMAKE_CUDA_ARCHITECTURES
     AND NOT "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "${GZSTD_CUDA_ARCH_SEED}")
    set(GZSTD_CUDA_ARCH_USER_SET TRUE)
  else()
    set(GZSTD_CUDA_ARCH_USER_SET FALSE)
  endif()
  # Record NVCC_PREPEND_FLAGS as the tree's FIRST configure saw it -- the
  # environment CUDA detection below runs in -- for the gzstd target to replay
  # on every CUDA compile (the linker pin by add_executable explains why).
  # Recorded once: CMake re-runs configure by itself during a build after a
  # CMakeLists.txt edit, in the BUILD shell's environment, which must not
  # become the record.  A tree whose CUDA detection already ran (configured
  # before this record existed) gets "unset" -- the environment now is not the
  # one it was configured in.  To change it: -DGZSTD_NVCC_PREPEND_FLAGS=...
  if(NOT DEFINED CACHE{GZSTD_NVCC_PREPEND_FLAGS})
    if(EXISTS "${CMAKE_BINARY_DIR}/CMakeFiles/${CMAKE_VERSION}/CMakeCUDACompiler.cmake")
      set(_gz_prepend "")
      if(NOT "$ENV{NVCC_PREPEND_FLAGS}" STREQUAL "")
        message(STATUS "gzstd: ignoring NVCC_PREPEND_FLAGS from this shell for an already-configured "
                       "tree; set -DGZSTD_NVCC_PREPEND_FLAGS=... to keep it")
      endif()
    else()
      set(_gz_prepend "$ENV{NVCC_PREPEND_FLAGS}")
    endif()
    set(GZSTD_NVCC_PREPEND_FLAGS "${_gz_prepend}" CACHE STRING
        "NVCC_PREPEND_FLAGS for every CUDA compile (default: the first configure's environment; empty = unset)")
  endif()
  enable_language(CUDA)
  if(NOT GZSTD_CUDA_ARCH_USER_SET)
    set(GZSTD_CUDA_ARCH_SEED "${CMAKE_CUDA_ARCHITECTURES}" CACHE INTERNAL
        "CMake's own CMAKE_CUDA_ARCHITECTURES seed, to tell it from a user override")
  endif()
endif()

# =====================================================
#          NVML (GPU utilization monitoring)
# NVML is part of the NVIDIA driver and CANNOT be statically linked.
# Linking even the toolkit's stub writes DT_NEEDED libnvidia-ml.so.1
# into the binary, and the ELF loader requires that library AT STARTUP
# — the portable binary refused to start on driver-less machines.
# Since v0.13.55 gzstd dlopen()s NVML at runtime (loader shim in
# gzstd.cpp): no link-time dependency, graceful fallback to free-VRAM
# ranking / sysfs PCIe probing when the driver is absent.  All it
# needs at build time is <dlfcn.h>.
# =====================================================
set(HAVE_NVML FALSE)
if(HAVE_NVCOMP AND CUDAToolkit_FOUND AND UNIX)
  set(HAVE_NVML TRUE)
  message(STATUS "NVML: runtime dlopen loader enabled (no link-time dependency)")
endif()

# =====================================================
#                     Target
# =====================================================
add_executable(gzstd gzstd.cpp)
target_compile_features(gzstd PRIVATE cxx_std_17)

# A build uses the tools its tree was CONFIGURED with.  Two of them are looked
# up again from the environment on every build step, so a shell that differs
# from the configuring one -- typically a conda env with its own compilers
# activated after `cmake -B build` -- silently swaps them:
#   - the linker: GCC and Clang resolve `ld` on PATH at each link
#     (`c++ -print-prog-name=ld` prints a bare "ld"), so the system c++ linked
#     with conda's ld against conda's old sysroot and failed on
#     `__libc_*@GLIBC_PRIVATE`;
#   - nvcc's host compiler: nvcc reads NVCC_PREPEND_FLAGS on each call, and
#     conda's cuda-nvcc hook puts `-ccbin=<conda c++>` there, so the system
#     nvcc compiled with conda's c++ and failed on `cuda_runtime.h: No such file`.
# Point the compiler driver at the directory of the linker CMake found
# (-B<dir>/: GCC and Clang look there for `ld` before PATH; GCC has no
# --ld-path, that is Clang's), unless the user picked a linker (-fuse-ld /
# CMAKE_LINKER_TYPE) or it is not a GNU-style ld.  Probed, so a compiler that
# rejects it keeps the old behaviour.  A tree configured INSIDE the conda env
# records conda's own ld, so that tree stays consistent too.  MEASURED, py3
# active, the system c++: `-print-prog-name=ld` is "ld" without it and
# /usr/bin/x86_64-linux-gnu-ld with -B/usr/bin/.
include(CheckLinkerFlag)
get_filename_component(_gz_ld_name "${CMAKE_LINKER}" NAME)
get_filename_component(_gz_ld_dir "${CMAKE_LINKER}" DIRECTORY)
if(CMAKE_LINKER AND IS_ABSOLUTE "${CMAKE_LINKER}" AND EXISTS "${CMAKE_LINKER}"
   AND _gz_ld_name MATCHES "^(.*-)?ld$"
   AND NOT DEFINED CMAKE_LINKER_TYPE
   AND NOT "${CMAKE_EXE_LINKER_FLAGS} ${CMAKE_CXX_FLAGS}" MATCHES "-fuse-ld")
  check_linker_flag(CXX "-B${_gz_ld_dir}/" GZSTD_HAVE_LINKER_DIR)
  if(GZSTD_HAVE_LINKER_DIR)
    target_link_options(gzstd PRIVATE "-B${_gz_ld_dir}/")
  endif()
endif()

# Include/defines
if(HAVE_NVCOMP)
  target_compile_definitions(gzstd PRIVATE HAVE_NVCOMP)
  target_include_directories(gzstd PRIVATE ${NVCOMP_INCLUDE_DIR})
  # The GPU-verify byte-compare kernel and gzstd's own GPU zstd encoder (gzenc.cu,
  # v0.18.74) and decoder (gzdec.cu, v0.18.75), which replaced nvCOMP's batched
  # compressor and decompressor; all nvcc-compiled.
  target_sources(gzstd PRIVATE gpuverify.cu gzenc.cu gzdec.cu)
  # gzenc.cu and gzdec.cu are C++17 (as the host code is); nvcc's own default has moved between releases.
  set_property(TARGET gzstd PROPERTY CUDA_STANDARD 17)
  set_property(TARGET gzstd PROPERTY CUDA_STANDARD_REQUIRED ON)

  # nvcc's half of "the tools the tree was configured with" (see the linker pin
  # above, and where GZSTD_NVCC_PREPEND_FLAGS is recorded): replay it on every
  # CUDA compile -- unset if empty -- so a flag set on purpose at configure
  # still applies and one a later shell injects does not.  An explicit -ccbin
  # would also win, but nvcc warns "incompatible redefinition" on every compile.
  if(GZSTD_NVCC_PREPEND_FLAGS STREQUAL "")
    set(_gz_nvcc_env "--unset=NVCC_PREPEND_FLAGS")
  else()
    set(_gz_nvcc_env "NVCC_PREPEND_FLAGS=${GZSTD_NVCC_PREPEND_FLAGS}")
  endif()
  set_property(TARGET gzstd PROPERTY CUDA_COMPILER_LAUNCHER
               "${CMAKE_COMMAND}" -E env "${_gz_nvcc_env}" ${CMAKE_CUDA_COMPILER_LAUNCHER})

  # Goal: the GPU-verify kernel must run on every GPU nvCOMP itself supports,
  # not just the boxes we test on.  Embed native SASS (-real) for the cards
  # people actually run (Turing through Blackwell) AND a low virtual-arch PTX
  # (75-virtual).  PTX is forward-compatible: a compute_75 image JITs onto ANY
  # device with capability >= 7.5 — the in-between parts we don't list
  # (Ampere sm_87, …) and every future architecture beyond Blackwell.  So the
  # virtual entry future-proofs the kernel without re-listing each new arch; the
  # real cubins are just a JIT-skip optimization for known cards.  Applied as a
  # target property (not the CMAKE_ variable) so it overrides the default CMake
  # seeds at enable_language regardless.  Skipped when the user pinned arches.
  #
  # VOLTA (sm_70) since v0.17.77.  The list started at Turing, below the goal
  # stated above: nvCOMP 5.2 carries code for sm_70, so a V100 could compress on
  # the GPU but every GPU decompress would fail its checksum kernel launch.  A
  # 70-real cubin also runs on later 7.x parts, and the compute_75 PTX still
  # serves everything newer than the cubins.  CUDA 13 dropped sm_70, so it is
  # added only for older toolkits.
  if(NOT GZSTD_CUDA_ARCH_USER_SET)
    set(_gz_arches 75-real 80-real 86-real 89-real 90-real)
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13.0)
      list(PREPEND _gz_arches 70-real)
    endif()
    # sm_100 (Blackwell datacenter) and sm_120 (Blackwell consumer) can only be
    # emitted as native cubins by nvcc >= 12.8.  On older toolkits we skip them
    # rather than failing the build — the compute_75 PTX below already JITs onto
    # those parts, so coverage is unchanged, only the one-time launch JIT remains.
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.8)
      list(APPEND _gz_arches 100-real 120-real)
    endif()
    list(APPEND _gz_arches 75-virtual)
    set_target_properties(gzstd PROPERTIES CUDA_ARCHITECTURES "${_gz_arches}")
    message(STATUS "gzstd verify-kernel CUDA architectures: ${_gz_arches}")
  endif()

  # The OLDEST architecture the kernels were compiled for, as a compute
  # capability x10 (70 = 7.0).  gzstd refuses to bring up a GPU older than this
  # or nvCOMP's own floor, whichever is newer; below it every launch fails.
  # The symbolic forms are resolved through the lists CMake itself computed:
  # "native" left this 0 = unknown, so a build for the H100 it was made on
  # passed a V100 whose kernels it did not carry.  Anything still not numeric
  # leaves it 0, and only nvCOMP's floor applies.  The floor is a LOWER bound
  # only: a list of -real entries alone runs on no later major architecture.
  get_target_property(_gz_arch_list gzstd CUDA_ARCHITECTURES)
  set(_gz_arch_resolved "")
  foreach(_a IN LISTS _gz_arch_list)
    if(_a STREQUAL "native" AND DEFINED CMAKE_CUDA_ARCHITECTURES_NATIVE)
      list(APPEND _gz_arch_resolved ${CMAKE_CUDA_ARCHITECTURES_NATIVE})
    elseif(_a STREQUAL "all" AND DEFINED CMAKE_CUDA_ARCHITECTURES_ALL)
      list(APPEND _gz_arch_resolved ${CMAKE_CUDA_ARCHITECTURES_ALL})
    elseif(_a STREQUAL "all-major" AND DEFINED CMAKE_CUDA_ARCHITECTURES_ALL_MAJOR)
      list(APPEND _gz_arch_resolved ${CMAKE_CUDA_ARCHITECTURES_ALL_MAJOR})
    else()
      list(APPEND _gz_arch_resolved ${_a})
    endif()
  endforeach()
  set(_gz_min_cc 0)
  foreach(_a IN LISTS _gz_arch_resolved)
    string(REGEX MATCH "^([0-9]+)(-real|-virtual)?$" _m "${_a}")
    if(NOT _m)
      set(_gz_min_cc 0)
      break()
    endif()
    if(_gz_min_cc EQUAL 0 OR CMAKE_MATCH_1 LESS _gz_min_cc)
      set(_gz_min_cc ${CMAKE_MATCH_1})
    endif()
  endforeach()
  target_compile_definitions(gzstd PRIVATE GZSTD_CUDA_KERNEL_MIN_CC=${_gz_min_cc})
  # nvcc 12.8+ warns that pre-Turing targets will be removed "in a future
  # release".  Known, and handled above for the release that does (13.0); keep
  # the build warning-free.
  if(_gz_min_cc GREATER 0 AND _gz_min_cc LESS 75)
    target_compile_options(gzstd PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Wno-deprecated-gpu-targets>)
  endif()
  message(STATUS "gzstd GPU kernels: oldest compute capability ${_gz_min_cc} (0 = unknown)")
endif()
if(HAVE_NVML)
  target_compile_definitions(gzstd PRIVATE HAVE_NVML)
endif()

# POSIX ACL support for --acls (libacl).  The --xattrs syscalls live in glibc
# and need no library; only ACLs require libacl.  Optional: without it, gzstd
# builds fine and --acls/--xattrs error at runtime.  When BUILD_STATIC, prefer
# the .a archives and also link libattr (libacl's dependency).
if(UNIX AND NOT APPLE)
  if(BUILD_STATIC)
    set(_SAVED_SUFFIXES ${CMAKE_FIND_LIBRARY_SUFFIXES})
    set(CMAKE_FIND_LIBRARY_SUFFIXES ".a")
  endif()
  find_path(ACL_INCLUDE_DIR sys/acl.h)
  find_library(ACL_LIBRARY NAMES acl)
  find_library(ATTR_LIBRARY NAMES attr)
  if(BUILD_STATIC)
    set(CMAKE_FIND_LIBRARY_SUFFIXES ${_SAVED_SUFFIXES})
  endif()
  if(ACL_INCLUDE_DIR AND ACL_LIBRARY)
    target_compile_definitions(gzstd PRIVATE GZSTD_HAVE_ACL=1)
    target_include_directories(gzstd PRIVATE ${ACL_INCLUDE_DIR})
    target_link_libraries(gzstd PRIVATE ${ACL_LIBRARY})
    if(BUILD_STATIC AND ATTR_LIBRARY)
      target_link_libraries(gzstd PRIVATE ${ATTR_LIBRARY})
    endif()
    message(STATUS "ACL/xattr support: enabled (${ACL_LIBRARY})")
  else()
    message(STATUS "ACL/xattr support: disabled (libacl not found; --acls/--xattrs unavailable)")
  endif()
endif()

# =====================================================
#                     Linkage
# =====================================================
if(HAVE_NVCOMP)
  # CUDA runtime: static when BUILD_STATIC, shared otherwise
  if(BUILD_STATIC)
    set(_CUDA_RT CUDA::cudart_static)
  else()
    set(_CUDA_RT CUDA::cudart)
  endif()

  # Core link libraries
  target_link_libraries(gzstd PRIVATE
    ZSTD::ZSTD
    Threads::Threads
    ${_CUDA_RT}
    ${NVCOMP_LIBRARY})

  # dl: the NVML runtime loader (dlopen) and static cudart both need it
  if(UNIX)
    target_link_libraries(gzstd PRIVATE dl)
  endif()
  # Static CUDA runtime additionally needs rt on Linux
  if(BUILD_STATIC AND UNIX)
    target_link_libraries(gzstd PRIVATE rt)
  endif()
else()
  target_link_libraries(gzstd PRIVATE
    ZSTD::ZSTD
    Threads::Threads)
endif()

# GCC 8 (RHEL/Rocky 8's system compiler) keeps std::filesystem in a separate
# library; without it the link fails with undefined std::filesystem symbols.
# GCC 9.1 folded it into libstdc++.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 9.1)
  target_link_libraries(gzstd PRIVATE stdc++fs)
endif()

# Static linking: prefer static libstdc++ and libgcc for maximum portability.
# Runtime glibc requirements follow the linked symbol versions; the portable
# build checks that none needs newer than 2.28 (RHEL/Rocky 8).  The NVIDIA driver
# is optional (CUDA and NVML are discovered at runtime, with CPU fallback).
if(BUILD_STATIC AND NOT MSVC)
  target_link_options(gzstd PRIVATE
    -static-libgcc
    -static-libstdc++)
endif()

# =====================================================
#                     RPATH
# Make ./build/gzstd run cleanly with Conda/system libs.
# When BUILD_STATIC is ON, RPATH is less important since
# most dependencies are linked statically (NVML is dlopen'd
# at runtime, so it needs no RPATH at all).
# =====================================================
if(UNIX AND NOT APPLE)
  # Base RPATH entries near the binary
  set(_RPATH_BASE "$ORIGIN;$ORIGIN/..;$ORIGIN/../lib;$ORIGIN/../lib64;$ORIGIN/lib")

  # Conda awareness (optional)
  if(DEFINED ENV{CONDA_PREFIX})
    list(APPEND _RPATH_BASE "$ENV{CONDA_PREFIX}/lib" "$ENV{CONDA_PREFIX}/lib64")
  endif()

  # The directories of the shared libraries linked here, so a zstd, nvCOMP or
  # CUDA runtime in an unlisted prefix still runs.  BUILD_WITH_INSTALL_RPATH
  # (below) drops the link directories CMake used to add to the build-tree
  # RPATH by itself, and the installed binary never had them.  Not
  # INSTALL_RPATH_USE_LINK_PATH: that runs CMake's conflict check over every
  # library and warns when a conda prefix holds a second libcudart.  The
  # loader's own implicit directories are left to it.
  set(_gz_rt_libs ${NVCOMP_LIBRARY})
  if(TARGET ZSTD::ZSTD)
    get_target_property(_gz_zl ZSTD::ZSTD INTERFACE_LINK_LIBRARIES)
    if(_gz_zl)
      list(APPEND _gz_rt_libs ${_gz_zl})
    endif()
  endif()
  if(HAVE_NVCOMP AND NOT BUILD_STATIC AND TARGET CUDA::cudart)
    get_target_property(_gz_cl CUDA::cudart IMPORTED_LOCATION)
    if(_gz_cl)
      list(APPEND _gz_rt_libs ${_gz_cl})
    endif()
  endif()
  foreach(_gz_l IN LISTS _gz_rt_libs)
    if(IS_ABSOLUTE "${_gz_l}" AND _gz_l MATCHES "\\.so(\\.[0-9.]+)?$")
      get_filename_component(_gz_d "${_gz_l}" DIRECTORY)
      if(NOT _gz_d IN_LIST _RPATH_BASE
         AND NOT _gz_d IN_LIST CMAKE_CXX_IMPLICIT_LINK_DIRECTORIES
         AND NOT _gz_d IN_LIST CMAKE_PLATFORM_IMPLICIT_LINK_DIRECTORIES)
        list(APPEND _RPATH_BASE "${_gz_d}")
      endif()
    endif()
  endforeach()

  # ONE RPATH for the build tree and the install, and no empty element (v0.18.3).
  # With a separate BUILD_RPATH, CMake's generated build-tree RPATH ended in an
  # empty element -- the CURRENT DIRECTORY to the dynamic loader -- so the binary
  # loaded libnvidia-ml.so.1, libcufile.so.0 or libcuda.so.1 out of whatever
  # directory it ran in, ahead of the driver's own.  v0.17.38 left it as a
  # build-tree-only defect; it was not: the release workflow ships the
  # build-tree binary, and every release carried it.
  # scripts/build-portable.sh refuses a binary with an empty or relative element.
  set_target_properties(gzstd PROPERTIES
    INSTALL_RPATH "${_RPATH_BASE}"
    BUILD_WITH_INSTALL_RPATH ON)
endif()

# macOS: use @loader_path to keep the binary relocatable
if(APPLE)
  set_target_properties(gzstd PROPERTIES
    BUILD_RPATH "@loader_path"
    INSTALL_RPATH "@loader_path")
endif()

# =====================================================
#                    Summary
# =====================================================
message(STATUS "\n==== gzstd configure summary ====")
message(STATUS " CMAKE_BUILD_TYPE : ${CMAKE_BUILD_TYPE}")
message(STATUS " BUILD_STATIC     : ${BUILD_STATIC}")
if(HAVE_NVCOMP)
  message(STATUS " GPU backend     : ENABLED (CUDA ${CUDAToolkit_VERSION})")
  message(STATUS " nvCOMP include  : ${NVCOMP_INCLUDE_DIR}")
  message(STATUS " nvCOMP library  : ${NVCOMP_LIBRARY}")
  if(BUILD_STATIC)
    message(STATUS " CUDA runtime    : static (cudart_static)")
  else()
    message(STATUS " CUDA runtime    : shared (cudart)")
  endif()
  if(HAVE_NVML)
    message(STATUS " NVML            : runtime dlopen (driver optional; no DT_NEEDED)")
  else()
    message(STATUS " NVML            : disabled (free-VRAM fallback)")
  endif()
else()
  message(STATUS " GPU backend     : DISABLED")
endif()
message(STATUS " Zstd            : target ZSTD::ZSTD")
message(STATUS " C++ Standard    : ${CMAKE_CXX_STANDARD}")
if(BUILD_STATIC)
  message(STATUS " Linking         : static (portable binary)")
  if(NVCOMP_IS_SHARED)
    message(STATUS " Runtime deps    : glibc, libnvcomp.so (NVIDIA driver optional)")
  else()
    message(STATUS " Runtime deps    : glibc only (NVIDIA driver optional)")
  endif()
else()
  message(STATUS " Linking         : shared (default)")
endif()
if(BUILD_STATIC AND NVCOMP_IS_SHARED)
  message(STATUS " NOTE: nvCOMP is shared; use 'make install' to bundle .so with binary")
endif()
message(STATUS "================================\n")

# =====================================================
#                    Install
# Installs the gzstd binary and bundles any shared libs
# that couldn't be linked statically (nvCOMP).  NVML is
# dlopen'd from the driver at runtime — never bundled.
# Usage: cmake --install build --prefix ./dist
# =====================================================
install(TARGETS gzstd RUNTIME DESTINATION bin)

# Bundle shared libraries that the binary needs at runtime
if(HAVE_NVCOMP AND BUILD_STATIC AND NVCOMP_IS_SHARED)
  # Resolve symlinks to find the real .so file, then install
  # both the real file and the soname symlink
  get_filename_component(_NVCOMP_REAL "${NVCOMP_LIBRARY}" REALPATH)
  get_filename_component(_NVCOMP_DIR  "${NVCOMP_LIBRARY}" DIRECTORY)
  get_filename_component(_NVCOMP_NAME "${NVCOMP_LIBRARY}" NAME)
  install(FILES "${_NVCOMP_REAL}" DESTINATION bin)
  # Create the soname symlink (e.g., libnvcomp.so.5 -> libnvcomp.so.5.0.1)
  get_filename_component(_NVCOMP_REAL_NAME "${_NVCOMP_REAL}" NAME)
  if(NOT _NVCOMP_NAME STREQUAL _NVCOMP_REAL_NAME)
    install(CODE "
      execute_process(COMMAND \${CMAKE_COMMAND} -E create_symlink
        \"${_NVCOMP_REAL_NAME}\"
        \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/bin/${_NVCOMP_NAME}\")
      message(STATUS \"Symlink: ${_NVCOMP_NAME} -> ${_NVCOMP_REAL_NAME}\")
    ")
  endif()
  # Also grab the unversioned .so symlink if it exists
  if(EXISTS "${_NVCOMP_DIR}/libnvcomp.so" AND NOT _NVCOMP_NAME STREQUAL "libnvcomp.so")
    install(CODE "
      execute_process(COMMAND \${CMAKE_COMMAND} -E create_symlink
        \"${_NVCOMP_REAL_NAME}\"
        \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/bin/libnvcomp.so\")
    ")
  endif()
endif()
