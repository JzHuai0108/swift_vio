# Resolve the installed GTSAM pair for SwiftVIO and its Kimera-RPGO build wrapper.
function(swift_check_gtsam_installation)
  get_filename_component(_gtsam_config_parent "${GTSAM_DIR}/.." REALPATH)
  get_filename_component(_unstable_config_parent "${GTSAM_UNSTABLE_DIR}/.." REALPATH)
  if(NOT "${_gtsam_config_parent}" STREQUAL "${_unstable_config_parent}")
    message(FATAL_ERROR
      "GTSAM and GTSAM_UNSTABLE must use the same installation. "
      "Selected GTSAM_DIR=${GTSAM_DIR}, GTSAM_UNSTABLE_DIR=${GTSAM_UNSTABLE_DIR}. "
      "Set both package directories to the matching pair under one lib/cmake directory.")
  endif()
endfunction()

macro(swift_find_gtsam)
  set(SWIFT_HAVE_GTSAM FALSE)
  find_package(GTSAM CONFIG QUIET)
  if(GTSAM_FOUND)
    # Keep automatic discovery beside the selected core package. An explicit
    # GTSAM_UNSTABLE_DIR is checked below, including values from an old cache.
    find_package(GTSAM_UNSTABLE CONFIG QUIET
      PATHS "${GTSAM_DIR}/../GTSAM_UNSTABLE" NO_DEFAULT_PATH)
  endif()
  if(GTSAM_FOUND AND GTSAM_UNSTABLE_FOUND AND TARGET gtsam AND TARGET gtsam_unstable)
    swift_check_gtsam_installation()
    set(SWIFT_HAVE_GTSAM TRUE)
    message(STATUS "Shared GTSAM packages: ${GTSAM_DIR}; ${GTSAM_UNSTABLE_DIR}")
  endif()
endmacro()
