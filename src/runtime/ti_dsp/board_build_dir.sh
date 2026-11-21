# Shared board/ddr (+ optional tidl/mmalib) -> build-directory-suffix
# naming, so build_runtime.sh, firmware/c7x/dsp/build.sh, and
# firmware/c7x/arm/build.sh always agree on where a given board's
# artifacts live. cmake/boards.cmake remains the sole source of truth
# for what actually gets built; this only picks the directory name, so
# nothing here duplicates it independently -- it just needs to keep
# agreeing with it.
#
# Usage: source this file, set TVM_BOARD/TVM_DDR (and, only for the
# firmware dsp build, TVM_TIDL/TVM_TIDL_KERNELS/TVM_MMALIB) as the caller
# already does for its own --board/--ddr/--tidl/--tidl-kernels/--mmalib
# flags, then call `resolve_board_build_dir`. Sets (in the caller's
# scope, not a subshell): BOARD, DDR, BUILD_SUFFIX, and -- only when
# TVM_TIDL is set -- TIDL_KERNELS and MMALIB.

resolve_board_build_dir() {
    BOARD="${TVM_BOARD:-j722s-evm}"
    if [ -n "${TVM_DDR:-}" ]; then
        DDR="$TVM_DDR"
    elif [ "$BOARD" = "beagley-ai" ]; then
        DDR="4gb"
    else
        DDR="8gb"
    fi

    BUILD_SUFFIX=""
    if [ "$BOARD" = "am62d" ]; then
        # DDR size is not a build axis on am62d (see cmake/boards.cmake).
        BUILD_SUFFIX="-am62d"
    elif [ "$BOARD" != "j722s-evm" ] || [ "$DDR" != "8gb" ]; then
        BUILD_SUFFIX="-${BOARD}-${DDR}"
    fi

    # TIDL/MMALIB suffix only applies to the firmware dsp build; callers
    # that never set TVM_TIDL (build_runtime.sh, arm/build.sh) skip this
    # entirely, same as before this was factored out.
    if [ -n "${TVM_TIDL:-}" ]; then
        MMALIB="${TVM_MMALIB:-OFF}"
        [ "$TVM_TIDL" = "ON" ] && MMALIB="ON"
        # TIDL's standalone kernels (USE_TIDL_KERNELS): implied by --tidl ON
        # (USE_TIDL_IMPORT), and on by default for am62d, whose firmware
        # links them from the board's c7x-mma-tidl package without the
        # TIDL runtime.
        if [ "$TVM_TIDL" = "ON" ]; then
            TIDL_KERNELS="ON"
        elif [ -n "${TVM_TIDL_KERNELS:-}" ]; then
            TIDL_KERNELS="$TVM_TIDL_KERNELS"
        elif [ "$BOARD" = "am62d" ]; then
            TIDL_KERNELS="ON"
        else
            TIDL_KERNELS="OFF"
        fi
        if [ "$TVM_TIDL" != "ON" ]; then
            # The kernels component only appears when it is on, so --tidl
            # OFF builds without them keep their existing directory names.
            if [ "$TIDL_KERNELS" = "ON" ]; then
                BUILD_SUFFIX="${BUILD_SUFFIX}-tidl-${TVM_TIDL}-tidlkernels-ON-mmalib-${MMALIB}"
            else
                BUILD_SUFFIX="${BUILD_SUFFIX}-tidl-${TVM_TIDL}-mmalib-${MMALIB}"
            fi
        fi
    fi
}
