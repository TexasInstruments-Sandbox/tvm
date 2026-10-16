# Shared board/ddr (+ optional tidl/mmalib) -> build-directory-suffix
# naming, so build_runtime.sh, firmware/c7x/dsp/build.sh, and
# firmware/c7x/arm/build.sh always agree on where a given board's
# artifacts live. cmake/boards.cmake remains the sole source of truth
# for what actually gets built; this only picks the directory name, so
# nothing here duplicates it independently -- it just needs to keep
# agreeing with it.
#
# The board is always in the name (build-c7x-j722s-8gb, ...); TIDL/MMALIB
# settings other than the default are appended.
#
# Usage: source this file, set TVM_BOARD/TVM_DDR (and, only for the
# firmware dsp build, TVM_TIDL/TVM_TIDL_KERNELS/TVM_MMALIB) as the caller
# already does for its own --board/--ddr/--tidl/--tidl-kernels/--mmalib
# flags, then call `resolve_board_build_dir`. Sets (in the caller's
# scope, not a subshell): BOARD, DDR, BUILD_SUFFIX, and -- only when
# TVM_TIDL is set -- TIDL_KERNELS and MMALIB.

resolve_board_build_dir() {
    BOARD="${TVM_BOARD:-j722s}"
    if [ -n "${TVM_DDR:-}" ]; then
        DDR="$TVM_DDR"
    elif [ "$BOARD" = "beagley-ai" ]; then
        DDR="4gb"
    else
        DDR="8gb"
    fi

    # The board is always part of the name (no unsuffixed default), so a
    # directory says which board it was built for.
    if [ "$BOARD" = "am62d" ]; then
        # DDR size is not a build axis on am62d (see cmake/boards.cmake).
        BUILD_SUFFIX="-am62d"
    else
        BUILD_SUFFIX="-${BOARD}-${DDR}"
    fi

    # TIDL/MMALIB suffix only applies to the firmware dsp build; callers
    # that never set TVM_TIDL (build_runtime.sh, arm/build.sh) skip this
    # entirely, same as before this was factored out.
    if [ -n "${TVM_TIDL:-}" ]; then
        MMALIB="${TVM_MMALIB:-OFF}"
        [ "$TVM_TIDL" = "ON" ] && MMALIB="ON"
        # TIDL's standalone kernels (USE_TIDL_KERNELS): implied by --tidl ON
        # (USE_TIDL_IMPORT). Otherwise an explicit --tidl-kernels wins, and
        # when unset they follow --tidl.
        if [ "$TVM_TIDL" = "ON" ]; then
            TIDL_KERNELS="ON"
        elif [ -n "${TVM_TIDL_KERNELS:-}" ]; then
            TIDL_KERNELS="$TVM_TIDL_KERNELS"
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

# Write a JSON record of how a firmware build was configured, so whoever
# holds a c7x_compute.out can tell which board/ddr/TIDL/MMALIB combination it
# supports. Call after `resolve_board_build_dir` with TVM_TIDL set (so
# TIDL_KERNELS and MMALIB are resolved). Usage: write_firmware_manifest <path>
write_firmware_manifest() {
    local soc="j722s" ddr="\"$DDR\""
    if [ "$BOARD" = "am62d" ]; then
        # DDR size is not a build axis on am62d.
        soc="am62dx"
        ddr="null"
    fi
    local tidl=false tk=false mm=false
    [ "$TVM_TIDL" = "ON" ] && tidl=true
    [ "$TIDL_KERNELS" = "ON" ] && tk=true
    [ "$MMALIB" = "ON" ] && mm=true
    printf '{\n  "schema_version": 1,\n  "board": "%s",\n  "soc": "%s",\n  "ddr": %s,\n  "tidl": %s,\n  "tidl_kernels": %s,\n  "mmalib": %s,\n  "firmware": "c7x_compute.out"\n}\n' \
        "$BOARD" "$soc" "$ddr" "$tidl" "$tk" "$mm" > "$1"
}
